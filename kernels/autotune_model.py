#!/usr/bin/env python3
"""kfd-v2 end-to-end whole-graph autotuner (`base` / `mall_pin` / `stream_cold` x `swiglu`).

1. Runs `scanner.py` + `kfd_scan_runner` to find optimal per-shape `(waves, pipe, rpw, coop)`.
2. Generates `winners_mall_pin_<key>.tsv` (`aux=2`) and `winners_stream_cold_<key>.tsv` (`aux=6`).
3. Runs live `llama-bench -p 0 -n 128 -r 5` A/B on the REAL model graph across
   `{base, mall_pin, stream_cold} x {swiglu=0, swiglu=1}` so hybrid GDN/SSM models
   keep `MALL 32 MiB` clean (`aux=6`), weight-bound models keep `GL2` header coalescing
   (`aux=2`), and `SwiGLU` fusion is only enabled when it actually wins.
Zero heuristics, zero `if model` / `if fmt` branches!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def rewrite_role_tsv(manifest_path: Path, src_tsv: Path, dst_tsv: Path, role: str) -> None:
    manifest = json.loads(manifest_path.read_text("utf-8"))
    avail = {c["symbol"] for s in manifest["shapes"] for c in s["candidates"]}
    lines = src_tsv.read_text("utf-8").splitlines()
    out = [lines[0]]
    for ln in lines[1:]:
        p = ln.split("\t")
        if len(p) < 9:
            out.append(ln)
            continue
        ns = p[1].replace("_mall_pin_", f"_{role}_").replace("_stream_cold_", f"_{role}_")
        if ns in avail:
            p[1] = ns
            p[5] = role.upper()
        out.append("\t".join(p))
    dst_tsv.write_text("\n".join(out) + "\n", encoding="utf-8")


def bench_tg(
    llama_bench: str,
    backend_so: str,
    model: str,
    winners_tsv: Path,
    n_gen: int = 128,
    reps: int = 5,
    swiglu: bool = False,
) -> float:
    env = os.environ.copy()
    env.update({
        "GGML_BACKEND_PATH": backend_so,
        "GGML_KFD_V2_DISPATCH": "1",
        "GGML_KFD_V2_REPACK": "1",
        "GGML_KFD_V2_WINNERS": str(winners_tsv),
    })
    if swiglu:
        env["GGML_KFD_V2_SWIGLU"] = "1"
    else:
        env.pop("GGML_KFD_V2_SWIGLU", None)
    out = subprocess.check_output(
        [llama_bench, "-m", model, "-ngl", "99", "-fa", "1", "-p", "0", "-n", str(n_gen), "-r", str(reps), "-o", "json"],
        env=env,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    return float(json.loads(out)[0]["avg_ts"])


def main() -> int:
    if len(sys.argv) < 6:
        raise SystemExit(
            "Usage: autotune_model.py <model.gguf> <spec.json> <cache_dir> <kfd_scan_runner> <llama-bench> <libggml-kfd.so> [reps]"
        )
    model, spec_p, cache_dir_s, runner, llama_bench, backend_so = sys.argv[1:7]
    reps = int(sys.argv[7]) if len(sys.argv) >= 8 else 5
    cache_dir = Path(cache_dir_s)
    cache_dir.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(spec_p).read_text("utf-8"))
    mk = spec["model_key"]

    scanner_py = str(Path(__file__).resolve().parent / "scanner.py")
    manifest = cache_dir / f"scan_manifest_{mk}.json"
    base_tsv = cache_dir / f"winners_base_{mk}.tsv"
    if not manifest.is_file() or not base_tsv.is_file():
        subprocess.check_call([sys.executable, scanner_py, spec_p, str(cache_dir)])
        subprocess.check_call([runner, str(manifest), str(base_tsv)])

    role_tsvs: list[tuple[str, Path]] = [("base", base_tsv)]
    for role in ("mall_pin", "stream_cold"):
        tsv = cache_dir / f"winners_{role}_{mk}.tsv"
        rewrite_role_tsv(manifest, base_tsv, tsv, role)
        role_tsvs.append((role, tsv))

    best_label, best_ts, best_tsv, best_sw = "base", -1.0, base_tsv, False
    for role, tsv in role_tsvs:
        for sw in (False, True):
            lbl = f"{role}{'+swiglu' if sw else ''}"
            ts = bench_tg(llama_bench, backend_so, model, tsv, n_gen=128, reps=reps, swiglu=sw)
            print(f"[autotune] model={mk} cfg={lbl:18s} (-n 128 -r {reps}) -> {ts:7.2f} t/s")
            if ts > best_ts:
                best_label, best_ts, best_tsv, best_sw = lbl, ts, tsv, sw

    final_tsv = cache_dir / f"winners_{mk}.tsv"
    final_tsv.write_text(best_tsv.read_text("utf-8"), encoding="utf-8")
    meta_out = cache_dir / f"best_cfg_{mk}.json"
    meta_out.write_text(
        json.dumps({"model_key": mk, "cfg": best_label, "swiglu": best_sw, "avg_ts": round(best_ts, 2), "reps": reps}, indent=2),
        encoding="utf-8",
    )
    print(f"[autotune] WINNER model={mk} cfg={best_label} swiglu={int(best_sw)} ({best_ts:.2f} t/s) -> {final_tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
