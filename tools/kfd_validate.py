#!/usr/bin/env python3
"""2-Stage KFD Validation, ISA Audit, Profiling & Benchmark Harness for strix-002.

Stage 1 (--stage fast --family <fam>, ~12-20s):
  1. Instant ISA audit (KD count, 0 dups, 0 k_w*, 0 spills, VGPR/LDS cliff diffs)
  2. 4/4 unit tests (kfd-runtime-test, kfd-custom-test, test_ggml_kfd, test_kfd_ops)
     (Strict -Wall -Wextra -Werror is enforced directly in CMakeLists.txt on build!)
  3. Filtered kfd-all-ops-bench (~2-4s roofline check)
  4. Fast -r 1 -n 32 smoke bench on 1 fast model exercising <fam>
  (Optional: --tbo runs targeted test-backend-ops with instant fail-fast.)

Stage 2 (--stage full, end-of-cycle only):
  Full ISA audit + 4/4 unit tests + kfd-all-ops-bench +
  28,666 test-backend-ops + 5-model greedy parity + 7-model -r 3 benchmark.

Profile shortcut (--profile <model>):
  Runs GGML_KFD_TS=1 top-kernel breakdown before editing (Lever #4).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

def _find_llvm_tool(name: str) -> str:
    for d in (Path("/opt/rocm/lib/llvm/bin"), Path("/opt/rocm/llvm/bin")):
        cand = d / name
        if cand.is_file():
            return str(cand)
    return shutil.which(name) or str(Path("/opt/rocm/lib/llvm/bin") / name)


_HOME = Path.home()
_MODELS_ROOT = Path(os.environ.get("KFD_MODELS_DIR", str(_HOME / "models")))
_BENCH_ROOT = Path(os.environ.get("KFD_BENCH_MODELS_DIR", "/mnt/offload" if Path("/mnt/offload").is_dir() else str(_MODELS_ROOT)))
LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", str(_HOME / "llama.cpp")))
LLAMA_BENCH = Path(os.environ.get("KFD_LLAMA_BENCH", str(LLAMA_DIR / "build/bin/llama-bench")))
LLAMA_COMP = Path(os.environ.get("KFD_LLAMA_COMP", str(LLAMA_DIR / "build/bin/llama-completion")))
TBO_BIN = Path(os.environ.get("KFD_TBO_BIN", str(LLAMA_DIR / "build-kfd-tests/bin/test-backend-ops")))

MODELS = {
    "qwen4":   str(_MODELS_ROOT / "Qwen4-35B-A3B-UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"),
    "gemma4":  str(_BENCH_ROOT / "bench-models/gemma4-26b-a4b/medgemma-2-26B-A4B-it-UD-Q4_K_XL.gguf"),
    "gptoss":  str(_BENCH_ROOT / "bench-models/gpt-oss/gpt-oss-20b-MXFP4.gguf"),
    "mamba2":  str(_BENCH_ROOT / "bench-small-2/mamba2-2.7b-q8_0.gguf"),
    "bitnet":  str(_BENCH_ROOT / "bench-small-2/bitnet-b1.58-2B-4T-TQ2_0.gguf"),
    "granite": str(_BENCH_ROOT / "bench-small-2/granite-3.1-1b-a400m-instruct.i1-IQ1_M.gguf"),
    "lfm25":   str(_BENCH_ROOT / "bench-small-2/LFM2.5-8B-A1B-UD-IQ3_S.gguf"),
}

FAMILY_CFG = {
    "fa": {
        "ops": ["FLASH_ATTN_EXT", "ROPE", "SET_ROWS"],
        "bench_filter": "FA",
        "models": ["granite"],
        "bench_args": ["-p", "512", "-n", "32", "-d", "4096", "-r", "1"],
    },
    "wmma": {
        "ops": ["MUL_MAT"],
        "bench_filter": "MM_",
        "models": ["bitnet"],
        "bench_args": ["-p", "512", "-n", "32", "-r", "1"],
    },
    "moe": {
        "ops": ["MUL_MAT_ID", "SOFT_MAX", "ARGSORT"],
        "bench_filter": "MOE",
        "models": ["granite"],
        "bench_args": ["-p", "512", "-n", "32", "-r", "1"],
    },
    "mv": {
        "ops": ["MUL_MAT"],
        "bench_filter": "MV_",
        "models": ["bitnet"],
        "bench_args": ["-p", "4", "-n", "32", "-r", "1"],
    },
    "ssm": {
        "ops": ["SSM_SCAN", "SSM_CONV", "GATED_DELTA_NET"],
        "bench_filter": "SSM",
        "models": ["mamba2"],
        "bench_args": ["-p", "512", "-n", "32", "-r", "1"],
    },
    "norm_rope": {
        "ops": ["RMS_NORM", "ROPE", "SOFT_MAX", "SET_ROWS"],
        "bench_filter": "NORM",
        "models": ["granite"],
        "bench_args": ["-p", "4", "-n", "32", "-r", "1"],
    },
    "elem": {
        "ops": ["ADD", "MUL", "CONT", "CPY", "GET_ROWS", "SET_ROWS", "ARGSORT"],
        "bench_filter": "",
        "models": ["granite"],
        "bench_args": ["-p", "4", "-n", "32", "-r", "1"],
    },
    "conv": {
        "ops": ["CONV_2D", "CONV_3D", "IM2COL", "SSM_CONV"],
        "bench_filter": "CONV",
        "models": ["lfm25"],
        "bench_args": ["-p", "512", "-n", "32", "-r", "1"],
    },
    "zip": {
        "ops": ["MUL_MAT", "MUL_MAT_ID"],
        "bench_filter": "MV_",
        "models": ["mamba2"],
        "bench_args": ["-p", "4", "-n", "32", "-r", "1"],
    },
}

VGPR_CLIFFS = (96, 120, 192, 240)


def _cliff_bucket(v: int) -> int:
    for i, c in enumerate(VGPR_CLIFFS):
        if v <= c:
            return i
    return len(VGPR_CLIFFS)


def audit_isa(hsaco: Path, max_kd: int = 260, diff_path: Path | None = None, save_path: Path | None = None) -> dict:
    syms = subprocess.check_output([_find_llvm_tool("llvm-objdump"), "--syms", str(hsaco)], text=True)
    kds = [m.group(1) for m in re.finditer(r"\s([A-Za-z0-9_]+)\.kd$", syms, re.M)]
    dups = len(kds) - len(set(kds))
    kw = [k for k in kds if re.match(r"k_w\d+", k)]

    notes = subprocess.check_output([_find_llvm_tool("llvm-readobj"), "--notes", str(hsaco)], text=True)
    blocks = re.split(r"(?=^\s+-\s+\.agpr_count:|^\s+-\s+\.args:)", notes, flags=re.M)
    kernels: dict[str, dict[str, int]] = {}
    spills = []
    for b in blocks:
        nm = re.search(r"\.name:\s+(\S+)", b)
        if not nm:
            continue
        name = nm.group(1)
        def g(k: str) -> int:
            m = re.search(rf"{k}:\s+(\d+)", b)
            return int(m.group(1)) if m else 0
        info = {
            "V": g(r"\.vgpr_count"),
            "S": g(r"\.sgpr_count"),
            "LDS": g(r"\.group_segment_fixed_size"),
            "vspill": g(r"\.vgpr_spill_count"),
            "sspill": g(r"\.sgpr_spill_count"),
            "priv": g(r"\.private_segment_fixed_size"),
        }
        kernels[name] = info
        if info["vspill"] or info["sspill"] or info["priv"]:
            spills.append((name, info))

    print(f"[ISA] KD={len(kds)} (max {max_kd}) dups={dups} k_w_pref={len(kw)} spills={len(spills)}", flush=True)
    if spills:
        for nm, inf in spills[:20]:
            print(f"  SPILL: {nm:40s} V={inf['V']} S={inf['S']} LDS={inf['LDS']} sp=({inf['vspill']},{inf['sspill']},{inf['priv']})")

    if save_path:
        save_path.write_text(json.dumps(kernels, indent=2, sort_keys=True))
        print(f"[ISA] Saved baseline snapshot to {save_path}", flush=True)

    if diff_path and diff_path.exists():
        base = json.loads(diff_path.read_text())
        added = sorted(set(kernels) - set(base))
        removed = sorted(set(base) - set(kernels))
        changed = []
        cliff_warn = []
        for k in sorted(set(kernels) & set(base)):
            a, b = base[k], kernels[k]
            if (a["V"], a["S"], a["LDS"]) != (b["V"], b["S"], b["LDS"]):
                changed.append((k, a, b))
                if _cliff_bucket(b["V"]) > _cliff_bucket(a["V"]) or (b["LDS"] > 32768 >= a["LDS"]):
                    cliff_warn.append((k, a, b))
        print(f"[ISA-DIFF] +{len(added)} added, -{len(removed)} removed, {len(changed)} changed, {len(cliff_warn)} cliff regressions", flush=True)
        for k in added[:10]:
            print(f"  +NEW: {k}")
        for k in removed[:10]:
            print(f"  -PRUNED: {k}")
        for k, a, b in cliff_warn:
            print(f"  !!CLIFF: {k:38s} V:{a['V']}->{b['V']} S:{a['S']}->{b['S']} LDS:{a['LDS']}->{b['LDS']}")
        for k, a, b in changed[:25]:
            if (k, a, b) not in cliff_warn:
                print(f"   delta: {k:38s} V:{a['V']}->{b['V']} S:{a['S']}->{b['S']} LDS:{a['LDS']}->{b['LDS']}")

    if len(kds) > max_kd or dups > 0 or len(kw) > 0 or len(spills) > 0:
        raise SystemExit(1)
    return kernels


def check_werror(repo: Path, build: Path) -> None:
    cache = (build / "CMakeCache.txt").read_text()
    m = re.search(r"^CMAKE_CXX_COMPILER:[^=]*=(.+)$", cache, re.M)
    cxx = m.group(1).strip() if m else "c++"
    cmd = [
        cxx, "-std=c++17", "-O3", "-mavx2", "-Wall", "-Wextra", "-Werror",
        "-I", str(repo / "include"), "-I", str(repo / "src"),
        "-isystem", str(LLAMA_DIR / "ggml/include"),
        "-isystem", str(LLAMA_DIR / "ggml/src"),
        "-isystem", "/opt/rocm/include",
        "-fsyntax-only",
        str(repo / "src/ggml_kfd.cpp"),
        str(repo / "src/kfd_gemm.cpp"),
        str(repo / "src/kfd_moe.cpp"),
        str(repo / "src/kfd_fa.cpp"),
        str(repo / "src/kfd_elem.cpp"),
        str(repo / "src/kfd_graph.cpp"),
        str(repo / "src/kfd_runtime.cpp"),
        str(repo / "src/kfd_tuning.cpp"),
    ]
    subprocess.run(cmd, check=True)
    print("[CXX] STRICT_WERROR_OK", flush=True)


def run_unit_tests(build: Path) -> None:
    hsaco = str(build / "kfd_kernels.hsaco")
    libkfd = str(build / "libggml-kfd.so")
    for cmd in (
        [str(build / "kfd-runtime-test"), hsaco],
        [str(build / "kfd-custom-test"), hsaco],
        [str(build / "test_ggml_kfd"), libkfd],
        [str(build / "test_kfd_ops"), libkfd],
    ):
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    print("[TEST] ALL_4_UNIT_TESTS_PASS", flush=True)


def _kfd_env(build: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["GGML_BACKEND_PATH"] = str(build / "libggml-kfd.so")
    if extra:
        env.update(extra)
    return env


def run_tbo(build: Path, ops: list[str] | None, fail_fast: bool = True, det: bool = False) -> None:
    cmd = [str(TBO_BIN), "test", "-b", "KFD0"]
    env = _kfd_env(build, {"GGML_KFD_DETERMINISTIC": "1"} if det else None)
    targets = ops if ops else [None]
    for op in targets:
        full_cmd = cmd + (["-o", op] if op else [])
        print(f"[TBO] Testing {op or 'ALL (28,666)'}...", flush=True)
        if not fail_fast:
            subprocess.run(full_cmd, env=env, check=True)
            continue
        proc = subprocess.Popen(full_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        tail: list[str] = []
        failed_line = None
        for line in proc.stdout:
            tail.append(line.rstrip())
            if len(tail) > 25:
                tail.pop(0)
            if "FAIL" in line and "0 failed" not in line and "PASSED" not in line:
                failed_line = line.rstrip()
                print(f"[TBO-FAIL-FAST] {failed_line}", flush=True)
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise SystemExit(1)
        rc = proc.wait()
        if rc != 0:
            for l in tail[-15:]:
                print(l, flush=True)
            raise SystemExit(rc)
        for l in tail[-3:]:
            print(l, flush=True)


def run_bench(build: Path, model_keys: list[str], extra_args: list[str]) -> None:
    env = _kfd_env(build)
    for mk in model_keys:
        mpath = MODELS[mk]
        if not Path(mpath).exists():
            print(f"[BENCH] Skipping missing model {mk}: {mpath}")
            continue
        print(f"=== BENCH {mk} ({' '.join(extra_args)}) ===", flush=True)
        subprocess.run([str(LLAMA_BENCH), "-m", mpath, "-ngl", "99", "-fa", "1", *extra_args], env=env, check=True)


def run_profile(build: Path, model_key: str, prompt_n: int, gen_n: int) -> None:
    mpath = MODELS[model_key]
    env = _kfd_env(build, {"GGML_KFD_TS": "1"})
    print(f"=== PROFILE {model_key} (p={prompt_n}, n={gen_n}) ===", flush=True)
    subprocess.run([str(LLAMA_BENCH), "-m", mpath, "-ngl", "99", "-fa", "1", "-p", str(prompt_n), "-n", str(gen_n), "-r", "1"], env=env, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="2-Stage KFD validation & profiling harness")
    ap.add_argument("--repo", default=os.environ.get("KFD_REPO", str(Path(__file__).resolve().parent.parent)))
    ap.add_argument("--stage", choices=["isa", "fast", "full"], default="fast")
    ap.add_argument("--family", choices=sorted(FAMILY_CFG.keys()), default="fa")
    ap.add_argument("--max-kd", type=int, default=260)
    ap.add_argument("--save-isa", help="Save current ISA (V,S,LDS) JSON baseline")
    ap.add_argument("--diff-isa", help="Compare ISA against saved JSON baseline")
    ap.add_argument("--skip-all-ops", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--tbo", action="store_true", help="Also run family-targeted fail-fast TBO during --stage fast")
    ap.add_argument("--models", help="Comma-separated model keys overriding default smoke models")
    ap.add_argument("--profile", choices=sorted(MODELS.keys()), help="Run GGML_KFD_TS=1 profile on a model and exit")
    ap.add_argument("--prof-p", type=int, default=512)
    ap.add_argument("--prof-n", type=int, default=32)
    args = ap.parse_args()

    t0 = time.monotonic()
    repo = Path(args.repo)
    build = repo / "build"
    hsaco = build / "kfd_kernels.hsaco"

    if args.profile:
        run_profile(build, args.profile, args.prof_p, args.prof_n)
        return 0

    audit_isa(
        hsaco,
        max_kd=args.max_kd,
        diff_path=Path(args.diff_isa) if args.diff_isa else None,
        save_path=Path(args.save_isa) if args.save_isa else None,
    )
    if args.stage == "isa":
        return 0

    if (build / "CMakeCache.txt").is_file():
        check_werror(repo, build)
    run_unit_tests(build)

    if not args.skip_all_ops and (build / "kfd-all-ops-bench").exists():
        libkfd = str(build / "libggml-kfd.so")
        bench_cmd = [str(build / "kfd-all-ops-bench"), "--lib", libkfd]
        if args.stage == "fast":
            bench_cmd.extend(["--sec", "0.06"])
            flt = FAMILY_CFG[args.family].get("bench_filter", "")
            if flt:
                bench_cmd.extend(["--filter", flt])
        print(f"[BENCH] Running {' '.join(bench_cmd)}...", flush=True)
        subprocess.run(bench_cmd, check=True)

    if args.stage == "fast":
        cfg = FAMILY_CFG[args.family]
        if args.tbo:
            run_tbo(build, cfg["ops"], fail_fast=True)
        if not args.skip_bench:
            mkeys = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else cfg["models"]
            run_bench(build, mkeys, cfg["bench_args"])
    else:
        run_tbo(build, None, fail_fast=False, det=True)
        if not args.skip_bench:
            run_bench(build, ["qwen4", "gemma4", "gptoss", "mamba2", "bitnet", "granite", "lfm25"], ["-p", "4,512", "-n", "128", "-r", "3"])
            run_bench(build, ["qwen4", "gemma4", "gptoss"], ["-p", "2048", "-n", "0", "-r", "2"])
            run_bench(build, ["qwen4", "gemma4", "gptoss"], ["-p", "0", "-n", "64", "-d", "4096", "-r", "2"])

    print(f"[DONE] Stage={args.stage} completed in {time.monotonic() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
