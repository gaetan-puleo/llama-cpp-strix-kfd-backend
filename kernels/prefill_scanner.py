#!/usr/bin/env python3
"""kfd-v2 dynamic prefill kernel compiler & candidate scanner.

Compiles parameterized prefill templates (WMMA 128x256 dbA64, HC_PRE TT=1/2,
HC_POST sig+rms+pack) on demand via compiler.compile_overlay() with strict
vsp=0 / priv=0 / ssp=0 / LDS-budget gates and hw_fingerprint caching.

Links all passing candidates into a single prefill overlay .hsaco and emits
a JSON manifest describing every candidate axis (grp_sz, k_off_mode, tt,
slc_mode, nt_pad_mode, unroll_s) and register usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_KERNELS_DIR = Path(__file__).resolve().parent
if str(_KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(_KERNELS_DIR))

import compiler as kc  # noqa: E402
from templates.gemm_wmma import emit_wmma_128x256_dba64  # noqa: E402
from templates.hc_prefill import (  # noqa: E402
    emit_hc_post_persistent_1bar,
    emit_hc_post_sig_rms_pack,
    emit_wmma_hc_pre_pack,
)
from templates.moe_wmma import emit_moe_wmma_128_down_db64, emit_moe_wmma_128_glu_db64  # noqa: E402

DEFAULT_WMMA_GRP_SZ = (8, 12, 16, 20)
DEFAULT_WMMA_KOFF = ("none", "m7")
DEFAULT_WMMA_AUX_PAIRS = ((0, 0), (0, 2), (2, 2), (4, 0), (4, 2), (6, 2))
DEFAULT_HC_PRE_TT = (1, 2)
DEFAULT_SLC_MODES = ("auto", "cached", "slc")
DEFAULT_LD_AUX = (0, 2, 4, 6)
DEFAULT_ST_MODES = ("norm", "slc")


def build_prefill_overlay(
    cache_dir: Path,
    hw_fingerprint: str = "gfx1151:cu40:mall32m",
    wmma_fmts: tuple[str, ...] = ("f16", "bf16", "q8_0", "mxfp4"),
    grp_sizes: tuple[int, ...] = DEFAULT_WMMA_GRP_SZ,
    k_off_modes: tuple[str, ...] = DEFAULT_WMMA_KOFF,
    aux_pairs: tuple[tuple[int, int], ...] = DEFAULT_WMMA_AUX_PAIRS,
    hc_pre_fmts: tuple[str, ...] = ("q8_0", "bf16"),
    hc_pre_tts: tuple[int, ...] = DEFAULT_HC_PRE_TT,
    slc_modes: tuple[str, ...] = DEFAULT_SLC_MODES,
    ld_aux_modes: tuple[int, ...] = DEFAULT_LD_AUX,
    st_modes: tuple[str, ...] = DEFAULT_ST_MODES,
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    clang = kc.find_tool("clang")
    readelf = kc.find_tool("llvm-readelf")

    chunks = ['#include "mem_contract.h"\n']
    entries: dict[str, list[dict[str, Any]]] = {
        "wmma_dba64": [],
        "hc_pre_pack": [],
        "hc_post_pack": [],
        "hc_post_p1bar": [],
        "moe_glu_db64": [],
        "moe_down_db64": [],
    }
    skipped: list[dict[str, str]] = []

    def _compile_one(kind: str, sym: str, spec: dict[str, Any], code: str) -> None:
        try:
            _, meta, hit = kc.compile_overlay(
                name=sym,
                source='#include "mem_contract.h"\n' + code,
                spec=spec,
                hw_fingerprint=hw_fingerprint,
                cache_dir=cache_dir / "cands",
                clang_path=clang,
                readelf_path=readelf,
            )
        except (kc.GateError, kc.ContractError, RuntimeError) as exc:
            skipped.append({"symbol": sym, "reason": str(exc)})
            return
        regs = meta["kernels"][sym]
        entries[kind].append({"symbol": sym, "spec": spec, "regs": regs, "cache_hit": hit})
        chunks.append(code)

    # 1. WMMA 128x256 dbA64: full (fmt x grp_sz x k_off) at aux=(0,0) + full (aux_a x aux_b) at grp_sz=16
    for fmt in wmma_fmts:
        for grp_sz in grp_sizes:
            for k_off in k_off_modes:
                sym = f"k2p_wmma128x256_dba64_{fmt}_g{grp_sz}_{k_off}"
                spec = {"op": "wmma_dba64", "quant_fmt": fmt, "grp_sz": grp_sz, "k_off_mode": k_off, "aux_a": 0, "aux_b": 0}
                _compile_one("wmma_dba64", sym, spec, emit_wmma_128x256_dba64(sym, spec))
        for aux_a, aux_b in aux_pairs:
            if aux_a == 0 and aux_b == 0:
                continue
            k_off_def = "m7" if fmt in ("f16", "bf16") else "none"
            sym = f"k2p_wmma128x256_dba64_{fmt}_g16_{k_off_def}_aa{aux_a}_ab{aux_b}"
            spec = {"op": "wmma_dba64", "quant_fmt": fmt, "grp_sz": 16, "k_off_mode": k_off_def, "aux_a": aux_a, "aux_b": aux_b}
            _compile_one("wmma_dba64", sym, spec, emit_wmma_128x256_dba64(sym, spec))

    # 2. HC_PRE WMMA: full (fmt x tt x slc_mode)
    for fmt in hc_pre_fmts:
        for tt in hc_pre_tts:
            for slc in slc_modes:
                sym = f"k2p_hc_pre_{fmt}_tt{tt}_{slc}"
                spec = {"op": "hc_pre_pack", "quant_fmt": fmt, "tt": tt, "slc_mode": slc}
                _compile_one("hc_pre_pack", sym, spec, emit_wmma_hc_pre_pack(sym, spec))

    # 3. HC_POST sig+rms+pack: base (slc x nt_pad) + full (ld_aux x st_mode x unroll_s)
    for slc in slc_modes:
        for nt_pad in ("auto", "cached", "slc"):
            sym = f"k2p_hc_post_pack_{slc}_p{nt_pad}"
            spec = {"op": "hc_post_pack", "slc_mode": slc, "nt_pad_mode": nt_pad, "unroll_s": 0, "ld_aux": 2, "st_mode": "slc"}
            _compile_one("hc_post_pack", sym, spec, emit_hc_post_sig_rms_pack(sym, spec))
    for ld_aux in ld_aux_modes:
        for st_mode in st_modes:
            for unroll_s in (0, 1):
                sym = f"k2p_hc_post_pack_ld{ld_aux}_st{st_mode}_u{unroll_s}"
                spec = {"op": "hc_post_pack", "slc_mode": "slc", "nt_pad_mode": "cached", "unroll_s": unroll_s, "ld_aux": ld_aux, "st_mode": st_mode}
                _compile_one("hc_post_pack", sym, spec, emit_hc_post_sig_rms_pack(sym, spec))

    # 4. HC_POST persistent 1-barrier FP32: full (ld_aux x st_mode x nt_pad)
    for ld_aux in ld_aux_modes:
        for st_mode in st_modes:
            for nt_pad in ("cached", "slc"):
                sym = f"k2p_hc_post_p1bar_ld{ld_aux}_st{st_mode}_p{nt_pad}"
                spec = {"op": "hc_post_p1bar", "ld_aux": ld_aux, "st_mode": st_mode, "nt_pad_mode": nt_pad}
                _compile_one("hc_post_p1bar", sym, spec, emit_hc_post_persistent_1bar(sym, spec))

    # 5. MoE WMMA 128 db64 (q8_0): full (k_off x sched_b)
    for k_off in ("none", "exp11"):
        for sched_b in (0, 1):
            sym_g = f"k2p_moe128_glu_db64_q8_0_{k_off}_sb{sched_b}"
            spec_g = {"op": "moe_glu_db64", "quant_fmt": "q8_0", "k_off_mode": k_off, "sched_b": sched_b}
            _compile_one("moe_glu_db64", sym_g, spec_g, emit_moe_wmma_128_glu_db64(sym_g, spec_g))
            sym_d = f"k2p_moe128_down_db64_q8_0_{k_off}_sb{sched_b}"
            spec_d = {"op": "moe_down_db64", "quant_fmt": "q8_0", "k_off_mode": k_off, "sched_b": sched_b}
            _compile_one("moe_down_db64", sym_d, spec_d, emit_moe_wmma_128_down_db64(sym_d, spec_d))

    full_src = "\n".join(chunks)
    hsaco, meta, hit = kc.compile_overlay(
        name="prefill_v2_overlay",
        source=full_src,
        spec={"hw_fingerprint": hw_fingerprint, "counts": {k: len(v) for k, v in entries.items()}},
        hw_fingerprint=hw_fingerprint,
        cache_dir=cache_dir,
        clang_path=clang,
        readelf_path=readelf,
    )
    manifest = {
        "hw_fingerprint": hw_fingerprint,
        "hsaco": str(hsaco),
        "cache_hit": hit,
        "candidates": entries,
        "skipped": skipped,
        "total_compiled": sum(len(v) for v in entries.values()),
    }
    mpath = cache_dir / "prefill_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile dynamic kfd-v2 prefill candidate overlay")
    ap.add_argument("cache_dir", help="Output directory for candidate .hsaco and prefill_manifest.json")
    ap.add_argument("--hw-fp", default="gfx1151:cu40:mall32m", help="Hardware fingerprint key")
    args = ap.parse_args()
    manifest = build_prefill_overlay(Path(args.cache_dir).resolve(), hw_fingerprint=args.hw_fp)
    print(json.dumps({
        "hsaco": manifest["hsaco"],
        "cache_hit": manifest["cache_hit"],
        "counts": {k: len(v) for k, v in manifest["candidates"].items()},
        "skipped": len(manifest["skipped"]),
    }, indent=2))
    if manifest["skipped"]:
        for s in manifest["skipped"]:
            print(f"  [SKIP] {s['symbol']}: {s['reason']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
