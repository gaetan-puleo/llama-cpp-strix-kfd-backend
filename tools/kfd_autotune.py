#!/usr/bin/env python3
"""
kfd_autotune.py — Zero-dependency autotuning & sweep CLI for the ggml-kfd gfx1151 backend.

Inspired by Loom's draft/tune.py:
  1. Runs a GGML_KFD_AUTOTUNE=1 warmup pass to populate ~/.cache/ggml-kfd/autotune.json
     for the model's exact shapes.
  2. Sweeps micro-batch sizes (-ub) for peak prefill throughput.
  3. Sweeps KFD dispatch toggles (GGML_KFD_NO_GDN_WMMA, GGML_KFD_NO_SPARSE_FA)
     with strict gain/no-regression gating.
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
import threading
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
    whole_tune: dict[str, Any] = field(default_factory=dict)


_WHOLE_DISCOVER_RE = re.compile(
    r"\[kfd-whole-tune\]\s+DISCOVER\s+sig=([0-9a-fA-F]+)\s+\((prefill|decode)\s+n=(\d+)\s+in=(-?\d+)\)\s+n_sites=(\d+)\s+n_trials=(\d+)"
)
_WHOLE_BASE_RE = re.compile(
    r"\[kfd-whole-tune\]\s+BASE\s+sig=([0-9a-fA-F]+)\s+base=([0-9.]+)ms\s+\(W=(\d+)\s+S=(\d+)\)"
)
_WHOLE_TRY_RE = re.compile(
    r"\[kfd-whole-tune\]\s+TRY\s+sig=([0-9a-fA-F]+)\s+op=(\d+)\s+dt=(\d+)\s+m=(\d+)\s+n=(\d+)\s+k=(\d+)\s+knob=(-?\d+)\s+med=([0-9.]+)ms\s+\(best=([0-9.]+)ms\)"
)
_WHOLE_KEEP_RE = re.compile(
    r"\[kfd-whole-tune\]\s+KEEP\s+sig=([0-9a-fA-F]+)\s+op=(\d+)\s+dt=(\d+)\s+m=(\d+)\s+n=(\d+)\s+k=(\d+)\s+knob=(-?\d+)\s+\(([0-9.]+)ms\s*->\s*([0-9.]+)ms\)"
)
_WHOLE_DONE_RE = re.compile(
    r"\[kfd-whole-tune\]\s+DONE\s+sig=([0-9a-fA-F]+)\s+(?:best=([0-9.]+)ms\s+base=([0-9.]+)ms|\((prefill|decode)\s+n=(\d+)\s+in=(-?\d+)\))\s+n_sites=(\d+)\s+n_kept=(\d+)"
)


def _parse_whole_tune_line(line: str) -> dict[str, Any] | None:
    if "[kfd-whole-tune]" not in line:
        return None
    if m := _WHOLE_DISCOVER_RE.search(line):
        return {
            "event": "DISCOVER",
            "sig": m.group(1),
            "kind": m.group(2),
            "n_nodes": int(m.group(3)),
            "n_in": int(m.group(4)),
            "n_sites": int(m.group(5)),
            "n_trials": int(m.group(6)),
        }
    if m := _WHOLE_BASE_RE.search(line):
        return {
            "event": "BASE",
            "sig": m.group(1),
            "base_ms": float(m.group(2)),
            "warmup": int(m.group(3)),
            "samples": int(m.group(4)),
        }
    if m := _WHOLE_KEEP_RE.search(line):
        return {
            "event": "KEEP",
            "sig": m.group(1),
            "op": int(m.group(2)),
            "dt": int(m.group(3)),
            "m": int(m.group(4)),
            "n": int(m.group(5)),
            "k": int(m.group(6)),
            "knob": int(m.group(7)),
            "prev_ms": float(m.group(8)),
            "best_ms": float(m.group(9)),
        }
    if m := _WHOLE_TRY_RE.search(line):
        return {
            "event": "TRY",
            "sig": m.group(1),
            "op": int(m.group(2)),
            "dt": int(m.group(3)),
            "m": int(m.group(4)),
            "n": int(m.group(5)),
            "k": int(m.group(6)),
            "knob": int(m.group(7)),
            "med_ms": float(m.group(8)),
            "best_ms": float(m.group(9)),
        }
    if m := _WHOLE_DONE_RE.search(line):
        ev: dict[str, Any] = {
            "event": "DONE",
            "sig": m.group(1),
            "n_sites": int(m.group(7)),
            "n_kept": int(m.group(8)),
        }
        if m.group(2) is not None:
            ev["best_ms"] = float(m.group(2))
            ev["base_ms"] = float(m.group(3))
        else:
            ev["kind"] = m.group(4)
            ev["n_nodes"] = int(m.group(5))
            ev["n_in"] = int(m.group(6))
        return ev
    return None


def _run_whole_tune_cmd(
    cmd: list[str],
    env_overrides: dict[str, str],
    target_kind: str,
    timeout: int,
    dry_run: bool,
    verbose: bool,
) -> tuple[int, list[dict[str, Any]], bool, str]:
    """Run GGML_KFD_AUTOTUNE=whole pass, streaming stderr to stop cleanly once DONE is seen."""
    full_cmd_str = _format_cmd(cmd, env_overrides)
    if dry_run:
        print(f"[dry-run] {full_cmd_str}")
        return 0, [], False, ""
    if verbose:
        print(f"[run] {full_cmd_str}", flush=True)

    env = os.environ.copy()
    env.update(env_overrides)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    stdout_chunks: list[str] = []
    stderr_lines: list[str] = []
    events: list[dict[str, Any]] = []
    ev_lock = threading.Lock()
    done_event = threading.Event()
    target_sigs: set[str] = set()
    done_sigs: set[str] = set()

    def _drain_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            stdout_chunks.append(line)

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_lines.append(line)
            ev = _parse_whole_tune_line(line)
            if ev is None:
                continue
            with ev_lock:
                events.append(ev)
                if ev["event"] == "DISCOVER" and ev.get("kind") == target_kind:
                    target_sigs.add(ev["sig"])
                elif ev["event"] == "DONE":
                    done_sigs.add(ev["sig"])
                    if target_sigs and target_sigs.issubset(done_sigs):
                        done_event.set()
            if verbose:
                print(f"  {line.rstrip()}", flush=True)

    t_out = threading.Thread(target=_drain_stdout, daemon=True)
    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_out.start()
    t_err.start()

    stopped_early = False
    timed_out = False
    deadline = time.monotonic() + timeout
    while proc.poll() is None:
        if done_event.is_set():
            stopped_early = True
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            timed_out = True
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
            break
        done_event.wait(timeout=min(0.1, remaining))

    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)
    if timed_out:
        return 124, events, False, f"timeout after {timeout}s"
    rc = 0 if stopped_early else (proc.returncode if proc.returncode is not None else 1)
    err_tail = "".join(stderr_lines[-8:]).strip() if rc != 0 else ""
    return rc, events, stopped_early, err_tail


def _summarize_whole_tune_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    sigs: dict[str, dict[str, Any]] = {}
    keeps: list[dict[str, Any]] = []
    for ev in events:
        sig = ev.get("sig", "")
        if not sig:
            continue
        rec = sigs.setdefault(sig, {
            "sig": sig,
            "kind": "",
            "n_nodes": 0,
            "n_in": 0,
            "n_sites": 0,
            "n_trials": 0,
            "base_ms": None,
            "best_ms": None,
            "n_kept": 0,
            "done": False,
        })
        kind = ev["event"]
        if kind == "DISCOVER":
            rec["kind"] = ev["kind"]
            rec["n_nodes"] = ev["n_nodes"]
            rec["n_in"] = ev["n_in"]
            rec["n_sites"] = ev["n_sites"]
            rec["n_trials"] = ev["n_trials"]
        elif kind == "BASE":
            rec["base_ms"] = ev["base_ms"]
        elif kind == "KEEP":
            rec["best_ms"] = ev["best_ms"]
            rec["n_kept"] += 1
            keeps.append(ev)
        elif kind == "DONE":
            rec["done"] = True
            rec["n_sites"] = ev["n_sites"]
            rec["n_kept"] = ev["n_kept"]
            if "best_ms" in ev:
                rec["best_ms"] = ev["best_ms"]
            if "base_ms" in ev:
                rec["base_ms"] = ev["base_ms"]
            if "kind" in ev and not rec["kind"]:
                rec["kind"] = ev["kind"]
                rec["n_nodes"] = ev["n_nodes"]
                rec["n_in"] = ev["n_in"]
    return {
        "signatures": list(sigs.values()),
        "keeps": keeps,
        "events": events,
    }


def _print_whole_tune_summary(summary: dict[str, Any]) -> None:
    sigs = summary.get("signatures", [])
    keeps = summary.get("keeps", [])
    if not sigs:
        print("  (no [kfd-whole-tune] events captured)")
        return
    print("\n  Whole-Graph Tune Summary:")
    print(f"  {'sig':<16s}  {'kind':<7s}  {'sites':>5s}  {'trials':>6s}  {'base_ms':>9s}  {'best_ms':>9s}  {'delta':>8s}  {'kept':>4s}  status")
    for s in sigs:
        base_s = f"{s['base_ms']:9.3f}" if s.get("base_ms") is not None else f"{'-':>9s}"
        best_s = f"{s['best_ms']:9.3f}" if s.get("best_ms") is not None else f"{'-':>9s}"
        if s.get("base_ms") and s.get("best_ms") is not None:
            pct = (s["best_ms"] - s["base_ms"]) / s["base_ms"] * 100.0
            delta_s = f"{pct:+7.2f}%"
        else:
            delta_s = f"{'-':>8s}"
        status = "DONE" if s.get("done") else "PARTIAL"
        print(
            f"  {s['sig']:<16s}  {s.get('kind', '') or '-':<7s}  {s['n_sites']:5d}  {s['n_trials']:6d}  "
            f"{base_s}  {best_s}  {delta_s}  {s['n_kept']:4d}  {status}"
        )
    if keeps:
        print("\n  Kept winners:")
        print(f"  {'sig':<16s}  {'op':>3s}  {'dt':>3s}  {'m':>5s}  {'n':>6s}  {'k':>5s}  {'knob':>4s}  {'prev_ms':>9s}  {'best_ms':>9s}")
        for k in keeps:
            print(
                f"  {k['sig']:<16s}  {k['op']:3d}  {k['dt']:3d}  {k['m']:5d}  {k['n']:6d}  {k['k']:5d}  "
                f"{k['knob']:4d}  {k['prev_ms']:9.3f}  {k['best_ms']:9.3f}"
            )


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
    env_unset: tuple[str, ...] = (),
) -> tuple[int, str, str]:
    full_cmd_str = _format_cmd(cmd, env_overrides)
    if env_unset:
        full_cmd_str = f"env -u {' -u '.join(env_unset)} " + full_cmd_str
    if dry_run:
        print(f"[dry-run] {full_cmd_str}")
        return 0, "", ""
    if verbose:
        print(f"[run] {full_cmd_str}", flush=True)
    env = os.environ.copy()
    for k in env_unset:
        env.pop(k, None)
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
    env_unset: tuple[str, ...] = (),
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
    rc, out, err = _run_cmd(cmd, env_overrides, timeout, dry_run, verbose, env_unset=env_unset)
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
        "--whole-graph",
        action="store_true",
        help="Use GGML_KFD_AUTOTUNE=whole coordinate-descent autotuning instead of legacy micro-probe warmup",
    )
    ap.add_argument("--whole-pp", type=int, default=2048, help="Prompt length (-p) for --whole-graph prefill sweep (default: 2048)")
    ap.add_argument("--whole-timeout", type=int, default=120, help="Per-phase timeout in seconds for --whole-graph (default: 120)")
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

    base_env: dict[str, str] = {
        "GGML_KFD_AUTOTUNE_CACHE": str(cache_path),
        "GGML_KFD_AUTOTUNE": "readonly",
    }
    best_env: dict[str, str] = {}
    ubatch_results: list[dict[str, Any]] = []
    toggle_results: list[dict[str, Any]] = []
    base_tg_by_depth: dict[int, float] = {}
    whole_tune_summary: dict[str, Any] = {}
    best_ubatch = ubatches[0]

    print(f"=== kfd_autotune: {model_path.name} ===")
    print(f"  llama-bench : {llama_bench}")
    print(f"  cache       : {cache_path}")
    print(f"  depths      : {depths} | ubatch: {ubatches} | reps: {args.repetitions}")
    if args.whole_graph:
        print(f"  mode        : whole-graph (whole_pp={args.whole_pp}, timeout={args.whole_timeout}s)")

    if args.whole_graph:
        # ------------------------------------------------------------------
        # Whole-Graph Mode: GGML_KFD_AUTOTUNE=whole (decode + prefill) + verify
        # ------------------------------------------------------------------
        argv_list = list(sys.argv[1:] if argv is None else argv)
        prompt_explicit = any(a == "--prompt-tokens" or a.startswith("--prompt-tokens=") for a in argv_list)
        reps_explicit = any(a in ("--repetitions", "-r") or a.startswith("--repetitions=") for a in argv_list)
        ubatch_explicit = any(a == "--ubatch" or a.startswith("--ubatch=") for a in argv_list)
        verify_pp = args.prompt_tokens if prompt_explicit else args.whole_pp
        verify_reps = args.repetitions if reps_explicit else 3
        best_ubatch = max(ubatches) if ubatch_explicit else max(max(ubatches), args.whole_pp)
        whole_batch = max(2048, best_ubatch, verify_pp)
        whole_env = {**base_env, "GGML_KFD_AUTOTUNE": "whole"}
        all_events: list[dict[str, Any]] = []
        sweep_depth = str(min(depths))

        if not args.skip_warmup:
            before = _count_cache_entries(cache_path)
            dec_cmd = [
                llama_bench,
                "-m", str(model_path),
                "-p", "0",
                "-n", str(args.gen_tokens),
                "-d", sweep_depth,
                "-b", str(whole_batch),
                "-ub", str(best_ubatch),
                "-r", "3",
                "-ngl", str(args.ngl),
                "-fa", str(args.fa),
                "-o", "json",
            ]
            print(f"\n[1/3] Whole-graph decode sweep (GGML_KFD_AUTOTUNE=whole, -p 0 -n {args.gen_tokens} -r 3)...")
            rc_d, ev_d, early_d, err_d = _run_whole_tune_cmd(
                dec_cmd, whole_env, "decode", args.whole_timeout, args.dry_run, args.verbose
            )
            all_events.extend(ev_d)
            if not args.dry_run:
                note_d = " (stopped cleanly at DONE)" if early_d else (f" [rc={rc_d}: {err_d}]" if rc_d != 0 else "")
                print(f"  decode events: {len(ev_d)}{note_d}")

            pp_cmd = [
                llama_bench,
                "-m", str(model_path),
                "-p", str(args.whole_pp),
                "-n", "0",
                "-d", sweep_depth,
                "-b", str(whole_batch),
                "-ub", str(best_ubatch),
                "-r", "160",
                "-ngl", str(args.ngl),
                "-fa", str(args.fa),
                "-o", "json",
            ]
            print(f"\n[2/3] Whole-graph prefill sweep (GGML_KFD_AUTOTUNE=whole, -p {args.whole_pp} -n 0 -r 160)...")
            rc_p, ev_p, early_p, err_p = _run_whole_tune_cmd(
                pp_cmd, whole_env, "prefill", args.whole_timeout, args.dry_run, args.verbose
            )
            all_events.extend(ev_p)
            if not args.dry_run:
                after = _count_cache_entries(cache_path)
                note_p = " (stopped cleanly at DONE)" if early_p else (f" [rc={rc_p}: {err_p}]" if rc_p != 0 else "")
                print(f"  prefill events: {len(ev_p)}{note_p}")
                print(f"  cache entries: {before} -> {after} (+{max(0, after - before)})")
                whole_tune_summary = _summarize_whole_tune_events(all_events)
                _print_whole_tune_summary(whole_tune_summary)
            else:
                whole_tune_summary = {"signatures": [], "keeps": [], "events": []}
        else:
            print("\n[1/3] Whole-graph decode sweep: skipped (--skip-warmup)")
            print("[2/3] Whole-graph prefill sweep: skipped (--skip-warmup)")
            whole_tune_summary = {"signatures": [], "keeps": [], "events": []}

        print(f"\n[3/3] Read-only verify (GGML_KFD_AUTOTUNE=readonly, -p {verify_pp} -n {args.gen_tokens} -r {verify_reps})...")
        ok_v, pts_v, err_v = _run_llama_bench(
            llama_bench=llama_bench,
            model=str(model_path),
            n_prompt=str(verify_pp),
            n_gen=str(args.gen_tokens),
            depths=sweep_depth,
            n_batch=whole_batch,
            n_ubatch=best_ubatch,
            reps=verify_reps,
            ngl=args.ngl,
            fa=args.fa,
            env_overrides={**base_env, "GGML_KFD_AUTOTUNE": "readonly"},
            timeout=args.timeout,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
        if not args.dry_run:
            if not ok_v:
                print(f"  error: read-only verify failed: {err_v}", file=sys.stderr)
                return 1
            pp_v, tg_v, score_v = _score_points(pts_v)
            for p in pts_v:
                if p.n_gen > 0 and p.n_prompt == 0:
                    base_tg_by_depth[p.n_depth] = p.avg_ts
            whole_tune_summary["verify"] = {
                "n_prompt": verify_pp,
                "n_gen": args.gen_tokens,
                "reps": verify_reps,
                "pp_ts": round(pp_v, 2),
                "tg_ts": round(tg_v, 2),
                "score": round(score_v, 2),
                "points": [asdict(p) for p in pts_v],
            }
            print(f"  verify: pp{verify_pp}={pp_v:.2f} t/s, tg{args.gen_tokens}={tg_v:.2f} t/s (score={score_v:.2f})")
    else:
        # ------------------------------------------------------------------
        # Stage 1: Runtime GPU Hardware-Timestamp Autotune Warmup
        # ------------------------------------------------------------------
        if not args.skip_warmup:
            before = _count_cache_entries(cache_path)
            print("\n[1/4] Warmup: populating runtime GPU autotune cache (GGML_KFD_AUTOTUNE=1)...")
            warmup_env = {**base_env, "GGML_KFD_AUTOTUNE": "1"}
            max_ub = max(ubatches)
            sweep_depth = str(min(depths))
            warm_batch = max(2048, max_ub, args.prompt_tokens)
            dec_cmd = [
                llama_bench,
                "-m", str(model_path),
                "-p", "0",
                "-n", "32",
                "-d", sweep_depth,
                "-b", str(warm_batch),
                "-ub", str(max_ub),
                "-r", "3",
                "-ngl", str(args.ngl),
                "-fa", str(args.fa),
                "-o", "json",
            ]
            rc_d, _, _, err_d = _run_whole_tune_cmd(
                dec_cmd, warmup_env, "decode", args.whole_timeout, args.dry_run, args.verbose
            )
            pp_cmd = [
                llama_bench,
                "-m", str(model_path),
                "-p", str(args.prompt_tokens),
                "-n", "0",
                "-d", sweep_depth,
                "-b", str(warm_batch),
                "-ub", str(max_ub),
                "-r", "160",
                "-ngl", str(args.ngl),
                "-fa", str(args.fa),
                "-o", "json",
            ]
            rc_p, _, _, err_p = _run_whole_tune_cmd(
                pp_cmd, warmup_env, "prefill", args.whole_timeout, args.dry_run, args.verbose
            )
            if rc_d != 0 or rc_p != 0:
                print(f"  warning: warmup failed (continuing): dec={err_d} pp={err_p}", file=sys.stderr)
            elif not args.dry_run:
                after = _count_cache_entries(cache_path)
                print(f"  cache entries: {before} -> {after} (+{max(0, after - before)})")
        else:
            print("\n[1/4] Warmup: skipped (--skip-warmup)")

        # ------------------------------------------------------------------
        # Stage 2: Micro-Batch (-ub) Prefill Sweep
        # ------------------------------------------------------------------
        print("\n[2/4] Sweeping micro-batch sizes (-ub)...")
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
                # GGML_KFD_LM_HEAD_2STAGE is left out: it trades accuracy for speed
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
        whole_tune=whole_tune_summary,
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
