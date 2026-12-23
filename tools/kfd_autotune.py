#!/usr/bin/env python3
"""
kfd_autotune.py — Zero-dependency autotuning & sweep CLI for the ggml-kfd gfx1151 backend.

Inspired by Loom's draft/tune.py:
  1. Runs a GGML_KFD_AUTOTUNE=1 warmup pass to populate ~/.cache/ggml-kfd/autotune.json
     for the model's exact shapes.
  2. Sweeps micro-batch sizes (-ub) for peak prefill throughput.
  3. Sweeps KFD dispatch toggles (GGML_KFD_NO_GDN_WMMA, GGML_KFD_NO_SPARSE_FA,
     GGML_KFD_LM_HEAD_2STAGE) with strict gain/no-regression gating.
  4. Optionally sweeps speculative decoding draft depths (--draft-max / --spec-draft-n-max)
     and computes a context-depth gate when --draft-model or --spec-type is provided.
  5. Saves a structured JSON profile and prints ready-to-paste llama-bench / llama-server
     commands.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_SPEC_PROMPT = (
    "Write a concise, self-contained C++20 implementation of an LRU cache with "
    "O(1) get and put operations, thread safety via std::shared_mutex, and a brief "
    "explanation of its memory layout and edge cases."
)


@dataclass
class BenchPoint:
    test: str
    n_prompt: int
    n_gen: int
    n_depth: int
    n_ubatch: int
    avg_ts: float
    stddev_ts: float = 0.0


@dataclass
class SpecResult:
    draft_max: int
    depth: int
    gen_ts: float
    accept_rate: float | None = None
    ok: bool = True
    error: str = ""


@dataclass
class TuneProfile:
    model: str
    llama_bench: str
    cache_path: str
    timestamp_utc: str
    best_ubatch: int
    best_env: dict[str, str] = field(default_factory=dict)
    ubatch_sweep: list[dict[str, Any]] = field(default_factory=list)
    toggle_sweep: list[dict[str, Any]] = field(default_factory=list)
    spec_sweep: list[dict[str, Any]] = field(default_factory=list)
    best_spec: dict[str, Any] = field(default_factory=dict)
    llama_bench_cmd: str = ""
    llama_server_cmd: str = ""


def _parse_int_csv(raw: str) -> list[int]:
    vals: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        vals.append(int(s))
    if not vals:
        raise ValueError(f"Expected at least one integer in '{raw}'")
    return vals


def _find_binary(explicit: str | None, name: str, sibling_of: str | None = None) -> str | None:
    if explicit:
        return explicit
    if sibling_of:
        cand = Path(sibling_of).resolve().parent / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    for rel in ("build/bin", "build-kfd/bin", "../build/bin"):
        cand = Path(rel) / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _count_cache_entries(cache_path: Path) -> int:
    if not cache_path.is_file():
        return 0
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if "entries" in data and isinstance(data["entries"], dict):
                return len(data["entries"])
            return len(data)
        if isinstance(data, list):
            return len(data)
    except Exception:
        return 0
    return 0


def _format_cmd(cmd: list[str], env_overrides: dict[str, str] | None = None) -> str:
    prefix = ""
    if env_overrides:
        prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env_overrides.items())) + " "
    return prefix + " ".join(shlex.quote(c) for c in cmd)


def _run_cmd(
    cmd: list[str],
    env_overrides: dict[str, str] | None,
    timeout: int,
    dry_run: bool,
    verbose: bool,
) -> tuple[int, str, str]:
    full_cmd_str = _format_cmd(cmd, env_overrides)
    if dry_run:
        print(f"[dry-run] {full_cmd_str}")
        return 0, "", ""
    if verbose:
        print(f"[run] {full_cmd_str}", flush=True)
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        out_str = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return 124, out_str, f"timeout after {timeout}s"


def _parse_llama_bench_output(stdout: str, default_ubatch: int) -> list[BenchPoint]:
    points: list[BenchPoint] = []
    text = stdout.strip()
    if not text:
        return points

    # Primary path: llama-bench -o json (JSON array or NDJSON lines)
    try:
        payload = json.loads(text)
        rows = payload if isinstance(payload, list) else [payload]
    except json.JSONDecodeError:
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if rows:
        for r in rows:
            if not isinstance(r, dict) or "avg_ts" not in r:
                continue
            np_tok = int(r.get("n_prompt", 0))
            ng_tok = int(r.get("n_gen", 0))
            nd_tok = int(r.get("n_depth", 0))
            nub = int(r.get("n_ubatch", default_ubatch))
            test_name = (
                f"pp{np_tok}" if np_tok > 0 and ng_tok == 0
                else f"tg{ng_tok}" if ng_tok > 0 and np_tok == 0
                else f"pp{np_tok}+tg{ng_tok}"
            )
            points.append(BenchPoint(
                test=test_name,
                n_prompt=np_tok,
                n_gen=ng_tok,
                n_depth=nd_tok,
                n_ubatch=nub,
                avg_ts=float(r["avg_ts"]),
                stddev_ts=float(r.get("stddev_ts", 0.0)),
            ))
        if points:
            return points

    # Fallback path: Markdown table output (| ... | pp512 @ d0 | 1234.56 ± 1.23 |)
    row_re = re.compile(
        r"\|\s*(pp(\d+)|tg(\d+))(?:\s*@\s*d(\d+))?\s*\|\s*([0-9.]+)(?:\s*[±+-]+\s*([0-9.]+))?\s*\|"
    )
    for line in text.splitlines():
        m = row_re.search(line)
        if not m:
            continue
        np_tok = int(m.group(2) or 0)
        ng_tok = int(m.group(3) or 0)
        nd_tok = int(m.group(4) or 0)
        points.append(BenchPoint(
            test=m.group(1),
            n_prompt=np_tok,
            n_gen=ng_tok,
            n_depth=nd_tok,
            n_ubatch=default_ubatch,
            avg_ts=float(m.group(5)),
            stddev_ts=float(m.group(6) or 0.0),
        ))
    return points


def _run_llama_bench(
    llama_bench: str,
    model: str,
    n_prompt: str,
    n_gen: str,
    depths: str,
    n_batch: int,
    n_ubatch: int,
    reps: int,
    ngl: int,
    fa: int,
    env_overrides: dict[str, str] | None,
    timeout: int,
    dry_run: bool,
    verbose: bool,
) -> tuple[bool, list[BenchPoint], str]:
    cmd = [
        llama_bench,
        "-m", model,
        "-p", n_prompt,
        "-n", n_gen,
        "-d", depths,
        "-b", str(n_batch),
        "-ub", str(n_ubatch),
        "-r", str(reps),
        "-ngl", str(ngl),
        "-fa", str(fa),
        "-o", "json",
    ]
    rc, out, err = _run_cmd(cmd, env_overrides, timeout, dry_run, verbose)
    if dry_run:
        return True, [], ""
    if rc != 0:
        return False, [], (err or out).strip()[-400:]
    pts = _parse_llama_bench_output(out, default_ubatch=n_ubatch)
    if not pts:
        return False, [], f"failed to parse llama-bench output: {out[:200]}"
    return True, pts, ""


def _score_points(pts: list[BenchPoint]) -> tuple[float, float, float]:
    """Return (avg_pp_ts, avg_tg_ts, combined_geomean)."""
    pp_vals = [p.avg_ts for p in pts if p.n_prompt > 0 and p.n_gen == 0 and p.avg_ts > 0.0]
    tg_vals = [p.avg_ts for p in pts if p.n_gen > 0 and p.n_prompt == 0 and p.avg_ts > 0.0]
    pp = sum(pp_vals) / len(pp_vals) if pp_vals else 0.0
    tg = sum(tg_vals) / len(tg_vals) if tg_vals else 0.0
    if pp > 0.0 and tg > 0.0:
        combined = (pp * tg) ** 0.5
    else:
        combined = pp or tg
    return pp, tg, combined


def _parse_spec_output(stdout: str, stderr: str) -> tuple[float, float | None]:
    """Extract generation tok/s and optional draft acceptance rate from llama-speculative/completion."""
    blob = stdout + "\n" + stderr
    gen_ts = 0.0
    accept_rate: float | None = None

    # llama_perf_context_print: eval time = ... (  123.45 tokens per second)
    m_eval = re.findall(r"(?<!prompt )eval time\s*=.*?([0-9.]+)\s+tokens per second", blob)
    if m_eval:
        gen_ts = float(m_eval[-1])
    else:
        m_gen = re.findall(r"(?:decoded|generated).*?([0-9.]+)\s+t/s", blob, re.IGNORECASE)
        if m_gen:
            gen_ts = float(m_gen[-1])

    m_acc = re.search(r"accept(?:ance)?(?:\s+rate)?\s*[:=]\s*([0-9.]+)\s*%", blob, re.IGNORECASE)
    if m_acc:
        accept_rate = float(m_acc.group(1))
    return gen_ts, accept_rate


def _build_recommended_commands(
    model: str,
    llama_bench: str,
    best_ubatch: int,
    best_env: dict[str, str],
    ngl: int,
    fa: int,
    draft_model: str | None,
    spec_type: str,
    best_spec: dict[str, Any],
) -> tuple[str, str]:
    bench_cmd = [
        llama_bench,
        "-m", model,
        "-b", str(max(2048, best_ubatch)),
        "-ub", str(best_ubatch),
        "-ngl", str(ngl),
        "-fa", str(fa),
        "-p", "512",
        "-n", "128",
    ]
    server_cmd = [
        "llama-server",
        "-m", model,
        "-b", str(max(2048, best_ubatch)),
        "-ub", str(best_ubatch),
        "-ngl", str(ngl),
        "--flash-attn", "on" if fa else "off",
    ]
    if best_spec.get("draft_max"):
        if spec_type not in ("none", "draft"):
            server_cmd.extend(["--spec-type", spec_type])
        if draft_model:
            server_cmd.extend(["-md", draft_model, "-ngld", str(ngl)])
        server_cmd.extend(["--draft-max", str(best_spec["draft_max"])])
    return _format_cmd(bench_cmd, best_env), _format_cmd(server_cmd, best_env)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Autotune ggml-kfd runtime cache, micro-batch size, dispatch toggles, and speculative draft depth."
    )
    ap.add_argument("--model", required=True, help="Path to target GGUF model")
    ap.add_argument("--llama-bench", default=None, help="Path to llama-bench binary (auto-detected if omitted)")
    ap.add_argument("--llama-speculative", default=None, help="Path to llama-speculative/llama-completion binary")
    ap.add_argument("--draft-model", default=None, help="Optional draft GGUF model for speculative decoding sweep")
    ap.add_argument(
        "--spec-type",
        default="none",
        choices=["none", "draft", "draft-mtp", "ngram-simple", "ngram-map-k", "ngram-mod", "ngram-cache"],
        help="Speculative decoding strategy (default: none; auto-set to 'draft' when --draft-model is given)",
    )
    ap.add_argument("--spec-draft-depths", default="2,4,6,8,10,12", help="CSV of --draft-max values to sweep")
    ap.add_argument("--spec-prompt", default=None, help="Prompt string (or @path/to/file) for speculative sweep")
    ap.add_argument("--depths", default="0,4096", help="CSV of context depths (-d) to benchmark (default: 0,4096)")
    ap.add_argument("--ubatch", default="512,1024,2048", help="CSV of -ub micro-batch sizes to sweep")
    ap.add_argument("--prompt-tokens", type=int, default=512, help="Prompt tokens (-p) for toggle sweep (default: 512)")
    ap.add_argument("--gen-tokens", type=int, default=128, help="Generation tokens (-n) for toggle sweep (default: 128)")
    ap.add_argument("--repetitions", "-r", type=int, default=2, help="llama-bench repetitions per point (default: 2)")
    ap.add_argument("--ngl", type=int, default=99, help="GPU layers (-ngl, default: 99)")
    ap.add_argument("--fa", type=int, default=1, choices=[0, 1], help="FlashAttention (-fa 0|1, default: 1)")
    ap.add_argument("--min-gain-pct", type=float, default=0.5, help="Minimum %% gain required to adopt a toggle (default: 0.5)")
    ap.add_argument("--no-sweep-toggles", action="store_true", help="Skip KFD dispatch toggle sweep")
    ap.add_argument("--skip-warmup", action="store_true", help="Skip GGML_KFD_AUTOTUNE=1 cache warmup pass")
    ap.add_argument(
        "--cache-path",
        default=os.environ.get("GGML_KFD_AUTOTUNE_CACHE", str(Path.home() / ".cache/ggml-kfd/autotune.json")),
        help="Path to persistent runtime autotune.json cache",
    )
    ap.add_argument("--out", default=None, help="Output JSON profile path")
    ap.add_argument("--timeout", type=int, default=600, help="Per-command timeout in seconds (default: 600)")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    ap.add_argument("--verbose", "-v", action="store_true", help="Print every subprocess command")
    args = ap.parse_args(argv)

    model_path = Path(args.model)
    if not args.dry_run and not model_path.is_file():
        print(f"error: model not found: {model_path}", file=sys.stderr)
        return 2

    llama_bench = _find_binary(args.llama_bench, "llama-bench")
    if not llama_bench:
        if args.dry_run:
            llama_bench = args.llama_bench or "llama-bench"
        else:
            print("error: llama-bench binary not found; pass --llama-bench <path>", file=sys.stderr)
            return 2

    depths = _parse_int_csv(args.depths)
    ubatches = _parse_int_csv(args.ubatch)
    spec_depths = _parse_int_csv(args.spec_draft_depths)
    depths_csv = ",".join(str(d) for d in depths)
    cache_path = Path(args.cache_path).expanduser()
    out_path = Path(args.out).expanduser() if args.out else (
        Path.home() / ".cache/ggml-kfd" / f"profile_{model_path.stem}.json"
    )

    spec_type = args.spec_type
    if args.draft_model and spec_type == "none":
        spec_type = "draft"

    base_env: dict[str, str] = {"GGML_KFD_AUTOTUNE_CACHE": str(cache_path)}
    best_env: dict[str, str] = {}

    print(f"=== kfd_autotune: {model_path.name} ===")
    print(f"  llama-bench : {llama_bench}")
    print(f"  cache       : {cache_path}")
    print(f"  depths      : {depths} | ubatch: {ubatches} | reps: {args.repetitions}")

    # ------------------------------------------------------------------
    # Stage 1: Runtime GPU Hardware-Timestamp Autotune Warmup
    # ------------------------------------------------------------------
    if not args.skip_warmup:
        before = _count_cache_entries(cache_path)
        print("\n[1/4] Warmup: populating runtime GPU autotune cache (GGML_KFD_AUTOTUNE=1)...")
        warmup_env = {**base_env, "GGML_KFD_AUTOTUNE": "1"}
        max_ub = max(ubatches)
        ok, _, err = _run_llama_bench(
            llama_bench=llama_bench,
            model=str(model_path),
            n_prompt=f"16,{args.prompt_tokens}",
            n_gen="32",
            depths=depths_csv,
            n_batch=max(max_ub, args.prompt_tokens),
            n_ubatch=max_ub,
            reps=1,
            ngl=args.ngl,
            fa=args.fa,
            env_overrides=warmup_env,
            timeout=args.timeout,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
        if not ok:
            print(f"  warning: warmup failed (continuing): {err}", file=sys.stderr)
        elif not args.dry_run:
            after = _count_cache_entries(cache_path)
            print(f"  cache entries: {before} -> {after} (+{max(0, after - before)})")
    else:
        print("\n[1/4] Warmup: skipped (--skip-warmup)")

    # ------------------------------------------------------------------
    # Stage 2: Micro-Batch (-ub) Prefill Sweep
    # ------------------------------------------------------------------
    print("\n[2/4] Sweeping micro-batch sizes (-ub)...")
    ubatch_results: list[dict[str, Any]] = []
    best_ubatch = ubatches[0]
    best_ub_ts = -1.0
    sweep_depth = str(min(depths))
    prefill_len = max(max(ubatches), args.prompt_tokens)
    for ub in ubatches:
        ok, pts, err = _run_llama_bench(
            llama_bench=llama_bench,
            model=str(model_path),
            n_prompt=str(prefill_len),
            n_gen="0",
            depths=sweep_depth,
            n_batch=prefill_len,
            n_ubatch=ub,
            reps=args.repetitions,
            ngl=args.ngl,
            fa=args.fa,
            env_overrides=base_env,
            timeout=args.timeout,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
        if args.dry_run:
            ubatch_results.append({"ubatch": ub, "pp_ts": 0.0, "ok": True})
            continue
        pp_ts, _, _ = _score_points(pts)
        ubatch_results.append({"ubatch": ub, "pp_ts": round(pp_ts, 2), "ok": ok, "error": err})
        status = f"{pp_ts:8.2f} t/s" if ok else f"FAIL ({err})"
        print(f"  -ub {ub:<5d} (pp{prefill_len} @ d={sweep_depth}): {status}")
        if ok and pp_ts > best_ub_ts:
            best_ub_ts = pp_ts
            best_ubatch = ub
    print(f"  -> best -ub: {best_ubatch}" + (f" ({best_ub_ts:.2f} t/s)" if best_ub_ts > 0 else ""))

    # ------------------------------------------------------------------
    # Stage 3: KFD Dispatch Toggle Sweep (Coordinate Descent)
    # ------------------------------------------------------------------
    toggle_results: list[dict[str, Any]] = []
    base_tg_by_depth: dict[int, float] = {}
    if not args.no_sweep_toggles:
        print("\n[3/4] Sweeping KFD dispatch toggles...")
        ok_b, pts_b, err_b = _run_llama_bench(
            llama_bench=llama_bench,
            model=str(model_path),
            n_prompt=str(args.prompt_tokens),
            n_gen=str(args.gen_tokens),
            depths=depths_csv,
            n_batch=max(best_ubatch, args.prompt_tokens),
            n_ubatch=best_ubatch,
            reps=args.repetitions,
            ngl=args.ngl,
            fa=args.fa,
            env_overrides=base_env,
            timeout=args.timeout,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
        cur_pp, cur_tg, cur_score = _score_points(pts_b)
        for p in pts_b:
            if p.n_gen > 0 and p.n_prompt == 0:
                base_tg_by_depth[p.n_depth] = p.avg_ts
        toggle_results.append({
            "label": "baseline",
            "env": {},
            "pp_ts": round(cur_pp, 2),
            "tg_ts": round(cur_tg, 2),
            "score": round(cur_score, 2),
            "adopted": True,
            "ok": ok_b,
            "error": err_b,
        })
        if not args.dry_run:
            if not ok_b:
                print(f"  error: baseline benchmark failed: {err_b}", file=sys.stderr)
                return 1
            print(f"  baseline: pp={cur_pp:.2f} t/s, tg={cur_tg:.2f} t/s (score={cur_score:.2f})")

        candidates = [
            ("GGML_KFD_NO_GDN_WMMA", "1"),
            ("GGML_KFD_NO_SPARSE_FA", "1"),
            ("GGML_KFD_LM_HEAD_2STAGE", "0"),
            ("GGML_KFD_LM_HEAD_2STAGE", "1"),
        ]
        for key, val in candidates:
            trial_env = {**base_env, **best_env, key: val}
            ok, pts, err = _run_llama_bench(
                llama_bench=llama_bench,
                model=str(model_path),
                n_prompt=str(args.prompt_tokens),
                n_gen=str(args.gen_tokens),
                depths=depths_csv,
                n_batch=max(best_ubatch, args.prompt_tokens),
                n_ubatch=best_ubatch,
                reps=args.repetitions,
                ngl=args.ngl,
                fa=args.fa,
                env_overrides=trial_env,
                timeout=args.timeout,
                dry_run=args.dry_run,
                verbose=args.verbose,
            )
            if args.dry_run:
                toggle_results.append({"label": f"{key}={val}", "env": {key: val}, "adopted": False, "ok": True})
                continue
            pp, tg, score = _score_points(pts)
            gain_pct = ((score - cur_score) / cur_score * 100.0) if cur_score > 0 else 0.0
            no_reg = (
                (cur_pp == 0.0 or pp >= cur_pp * 0.99)
                and (cur_tg == 0.0 or tg >= cur_tg * 0.99)
            )
            adopted = bool(ok and gain_pct >= args.min_gain_pct and no_reg)
            if adopted:
                best_env[key] = val
                cur_pp, cur_tg, cur_score = pp, tg, score
                for p in pts:
                    if p.n_gen > 0 and p.n_prompt == 0:
                        base_tg_by_depth[p.n_depth] = p.avg_ts
            toggle_results.append({
                "label": f"{key}={val}",
                "env": {key: val},
                "pp_ts": round(pp, 2),
                "tg_ts": round(tg, 2),
                "score": round(score, 2),
                "gain_pct": round(gain_pct, 2),
                "adopted": adopted,
                "ok": ok,
                "error": err,
            })
            tag = "ADOPT" if adopted else "skip "
            print(f"  [{tag}] {key}={val:<2s}: pp={pp:8.2f}, tg={tg:6.2f} ({gain_pct:+.2f}%)")
    else:
        print("\n[3/4] Toggle sweep: skipped (--no-sweep-toggles)")

    # ------------------------------------------------------------------
    # Stage 4: Optional Speculative Draft-Depth & Context-Gate Sweep
    # ------------------------------------------------------------------
    spec_results: list[SpecResult] = []
    best_spec: dict[str, Any] = {}
    if spec_type != "none" or args.draft_model:
        print(f"\n[4/4] Sweeping speculative draft depth (type={spec_type}, depths={spec_depths})...")
        spec_bin = (
            _find_binary(args.llama_speculative, "llama-speculative", sibling_of=llama_bench)
            or _find_binary(None, "llama-completion", sibling_of=llama_bench)
        )
        if not spec_bin and not args.dry_run:
            print("  warning: llama-speculative/llama-completion not found; skipping stage 4", file=sys.stderr)
        else:
            spec_bin = spec_bin or "llama-speculative"
            prompt_text = DEFAULT_SPEC_PROMPT
            if args.spec_prompt:
                if args.spec_prompt.startswith("@"):
                    prompt_text = Path(args.spec_prompt[1:]).read_text(encoding="utf-8")
                else:
                    prompt_text = args.spec_prompt

            spec_env = {**base_env, **best_env}
            best_dmax = 0
            best_spec_ts = -1.0
            max_beneficial_depth: int | None = None

            for d_ctx in depths:
                # Pad prompt lightly if a non-zero context depth gate is requested
                eff_prompt = prompt_text if d_ctx == 0 else (prompt_text + ("\n// pad\n" * max(1, d_ctx // 16)))
                depth_best_ts = -1.0
                for dmax in spec_depths:
                    cmd = [
                        spec_bin,
                        "-m", str(model_path),
                        "-dev", "KFD0",
                        "-ngl", str(args.ngl),
                        "-fa", "on" if args.fa else "off",
                        "-b", str(max(2048, best_ubatch)),
                        "-ub", str(best_ubatch),
                        "-n", str(args.gen_tokens),
                        "-c", str(max(4096, d_ctx + args.gen_tokens + 512)),
                        "--temp", "0",
                        "--draft-max", str(dmax),
                        "-p", eff_prompt,
                    ]
                    if Path(spec_bin).name.startswith("llama-completion"):
                        cmd.append("-no-cnv")
                    if spec_type not in ("none", "draft"):
                        cmd.extend(["--spec-type", spec_type])
                    if args.draft_model:
                        cmd.extend(["-devd", "KFD0", "-md", str(args.draft_model), "-ngld", str(args.ngl)])
                    rc, out, err = _run_cmd(cmd, spec_env, args.timeout, args.dry_run, args.verbose)
                    if args.dry_run:
                        spec_results.append(SpecResult(draft_max=dmax, depth=d_ctx, gen_ts=0.0, ok=True))
                        continue
                    ts, acc = _parse_spec_output(out, err)
                    ok = (rc == 0 and ts > 0.0)
                    sr = SpecResult(
                        draft_max=dmax,
                        depth=d_ctx,
                        gen_ts=round(ts, 2),
                        accept_rate=round(acc, 2) if acc is not None else None,
                        ok=ok,
                        error="" if ok else (err or out).strip()[-300:],
                    )
                    spec_results.append(sr)
                    acc_s = f", accept={acc:.1f}%" if acc is not None else ""
                    print(f"  d={d_ctx:<5d} --draft-max {dmax:<2d}: {ts:6.2f} t/s{acc_s}" + ("" if ok else f" [FAIL]"))
                    if ok and ts > depth_best_ts:
                        depth_best_ts = ts
                    if ok and d_ctx == min(depths) and ts > best_spec_ts:
                        best_spec_ts = ts
                        best_dmax = dmax
                base_tg = base_tg_by_depth.get(d_ctx, 0.0)
                if depth_best_ts > base_tg and depth_best_ts > 0.0:
                    max_beneficial_depth = d_ctx

            if best_dmax > 0:
                best_spec = {
                    "spec_type": spec_type,
                    "draft_model": args.draft_model,
                    "draft_max": best_dmax,
                    "best_gen_ts": round(best_spec_ts, 2),
                    "context_gate_max_depth": max_beneficial_depth,
                }
                print(
                    f"  -> best --draft-max: {best_dmax} ({best_spec_ts:.2f} t/s), "
                    f"context_gate_max_depth={max_beneficial_depth}"
                )
    else:
        print("\n[4/4] Speculative sweep: skipped (pass --draft-model or --spec-type to enable)")

    # ------------------------------------------------------------------
    # Save Profile & Print Ready-to-Paste Commands
    # ------------------------------------------------------------------
    bench_cmd_str, server_cmd_str = _build_recommended_commands(
        model=str(model_path),
        llama_bench=llama_bench,
        best_ubatch=best_ubatch,
        best_env=best_env,
        ngl=args.ngl,
        fa=args.fa,
        draft_model=args.draft_model,
        spec_type=spec_type,
        best_spec=best_spec,
    )
    profile = TuneProfile(
        model=str(model_path),
        llama_bench=llama_bench,
        cache_path=str(cache_path),
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        best_ubatch=best_ubatch,
        best_env=best_env,
        ubatch_sweep=ubatch_results,
        toggle_sweep=toggle_results,
        spec_sweep=[asdict(r) for r in spec_results],
        best_spec=best_spec,
        llama_bench_cmd=bench_cmd_str,
        llama_server_cmd=server_cmd_str,
    )

    if not args.dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(profile), indent=2) + "\n", encoding="utf-8")

    print("\n=== Recommended Commands ===")
    print(f"  Profile JSON : {out_path}" + (" (dry-run, not written)" if args.dry_run else ""))
    print(f"  llama-bench  : {bench_cmd_str}")
    print(f"  llama-server : {server_cmd_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
