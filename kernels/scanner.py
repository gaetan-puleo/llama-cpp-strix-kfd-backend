#!/usr/bin/env python3
"""kfd-v2 Automated Shape Scanner (Scan v2).

Locks `mem_role` from ResidencyPlanner (NEVER scans MALL_PIN on cold weights!),
sweeps pure physical schedule axes (waves, unroll/pipe, rpw) on DRAM-sized probes
(W >= 64 MiB), gates every candidate individually (vsp=0, priv=0, ssp=0), and
emits a single combined scan_<model_key>.hsaco + manifest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_KERNELS_DIR = Path(__file__).resolve().parent
if str(_KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(_KERNELS_DIR))

import compiler as kc  # noqa: E402
from quant_decoders import IQ_TABLE_FMTS, emit_common_quant_helpers, emit_iq_quant_helpers, get_decoder  # noqa: E402
from templates.gemv import _DEFAULT_LANES, emit_gemv  # noqa: E402
from templates.gemv_swiglu import emit_gemv_swiglu  # noqa: E402
from templates.gemm_wmma import emit_gemm_multi_m  # noqa: E402
from templates.moe_fused import emit_moe_down_wsum_m1, emit_moe_glu_m1  # noqa: E402

SCAN_WAVES = (1, 2, 4, 8)
SCAN_CONFIGS = (
    # (unroll/pipe, rpw, coop)
    (1, 1, 0),
    (4, 1, 0),
    (8, 1, 0),
    (1, 2, 0),
    (1, 4, 0),
    (1, 1, 1),
    (4, 1, 1),
)
# Scan aux=2 (slc), aux=4 (dlc, preserves GL2/MALL coalescing!), and aux=6 (slc|dlc)
# on TRUE DRAM-sized probes (>= 128 MiB, 4x MALL -> impossible to cheat via 32 MiB MALL!).
SCAN_ROLES = ("MALL_PIN", "STREAM_DLC", "STREAM_COLD")
MIN_PROBE_BYTES = 128 * 1024 * 1024


def make_cand_symbol(spec: dict[str, Any], waves: int, unroll: int, rpw: int, role: str, coop: int = 0) -> str:
    sfx = "_c1" if coop else ""
    return (
        f"k2s_{spec['op']}_{spec['quant_fmt']}_{role.lower()}"
        f"_k{spec['K']}_s{spec['row_stride_b']}_w{waves}_u{unroll}_r{rpw}{sfx}"
    )


def build_scan_overlay(
    model_spec: dict[str, Any],
    cache_dir: Path,
    probe_n_default: int = 0,
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    hw_fp = model_spec["hw_fingerprint"]
    model_key = model_spec["model_key"]

    # Deduplicate shapes strictly by (fmt, K, row_stride_b); hardware scan picks best aux/waves/pipe/rpw
    # on >= 128 MiB pure DRAM probes so no stale role heuristic can sabotage GL2 header coalescing!
    seen_shapes: dict[tuple[str, int, int], dict[str, Any]] = {}
    seen_moe_shapes: dict[tuple[str, int, int], dict[str, Any]] = {}
    for s in model_spec["specs"]:
        op = s.get("op")
        if op == "gemv":
            key = (s["quant_fmt"], int(s["K"]), int(s["row_stride_b"]))
            if key not in seen_shapes:
                seen_shapes[key] = s
        elif op in ("moe_glu", "moe_down"):
            key = (s["quant_fmt"], int(s["K"]), int(s["row_stride_b"]))
            if key not in seen_moe_shapes:
                seen_moe_shapes[key] = s

    clang = kc.find_tool("clang")
    readelf = kc.find_tool("llvm-readelf")

    need_iq = any(fmt in IQ_TABLE_FMTS for (fmt, _, _) in list(seen_shapes) + list(seen_moe_shapes))
    iq_hdr = emit_iq_quant_helpers() if need_iq else ""
    chunks = ['#include "mem_contract.h"\n', emit_common_quant_helpers(), iq_hdr]
    shape_entries: list[dict[str, Any]] = []
    swiglu_entries: list[dict[str, Any]] = []
    moe_entries: list[dict[str, Any]] = []
    skipped = 0

    for (fmt, K, stride_b), base in sorted(seen_shapes.items()):
        cand_iq = emit_iq_quant_helpers() if fmt in IQ_TABLE_FMTS else ""
        # Use exact real N from model spec when available (real-N cold-ring scanning in kfd_scan_runner!);
        # fall back to >= 128 MiB probe only when spec has N=0.
        real_n = int(base.get("N") or 0)
        if stride_b <= 0:
            raise ValueError(f"scanner: invalid row_stride_b={stride_b} for fmt={fmt} K={K}")
        n_dram = ((MIN_PROBE_BYTES + stride_b - 1) // stride_b + 127) & ~127
        probe_n = probe_n_default if probe_n_default > 0 else (real_n if real_n > 0 else max(4096, min(262144, n_dram)))

        cands: list[dict[str, Any]] = []
        seen_code: set[str] = set()
        dec = get_decoder(fmt)
        lanes_per_grp = _DEFAULT_LANES.get(fmt, (1, ""))[0]
        n_groups = K // dec.block_elems
        lanes_per_row = n_groups * lanes_per_grp
        for role in SCAN_ROLES:
            for w in SCAN_WAVES:
                for u, rpw, coop in SCAN_CONFIGS:
                    # Keep w=8 coop=1 in scan space: on RDNA3 (gfx1151), larger coop WGs act as a
                    # hardware CU row-throttle (fewer concurrent rows/CU -> fewer DRAM/GL0 conflicts).
                    # For non-coop subwave shapes (lanes_per_row in {8, 16}), rpw = 32 // lanes_per_row hits 100% util
                    if not coop and rpw in (2, 4) and lanes_per_row in (8, 16) and lanes_per_row * rpw != 32:
                        continue
                    sym = make_cand_symbol(base, w, u, rpw, role, coop)
                    cspec = dict(base, mem_role=role, tile=w, unroll=u, rpw=rpw, coop=coop)
                    code = emit_gemv(sym, cspec)
                    # Deduplicate identical generated bodies (e.g. formats without rpw>1 path)
                    norm = code.replace(sym, "__SYM__")
                    if norm in seen_code:
                        continue
                    seen_code.add(norm)
                    try:
                        _, meta, _ = kc.compile_overlay(
                            name=sym,
                            source='#include "mem_contract.h"\n' + emit_common_quant_helpers() + cand_iq + "\n" + code,
                            spec=cspec,
                            hw_fingerprint=hw_fp,
                            cache_dir=cache_dir / "cands",
                            clang_path=clang,
                            readelf_path=readelf,
                        )
                    except (kc.GateError, kc.ContractError, RuntimeError):
                        skipped += 1
                        continue
                    cands.append({
                        "symbol": sym,
                        "role": role,
                        "waves": w,
                        "unroll": u,
                        "rpw": rpw,
                        "coop": coop,
                        "regs": meta["kernels"][sym],
                    })
                    chunks.append(code)
        # Also scan branch-free fused gate+up+SwiGLU across (role, waves in {1,2,4,8}).
        sw_cands: list[dict[str, Any]] = []
        sw_seen: set[str] = set()
        for sw_role in SCAN_ROLES:
            for sw_w in (1, 2, 4, 8):
                sw_sym = f"k2s_swiglu_{fmt}_{sw_role.lower()}_k{K}_s{stride_b}_w{sw_w}"
                sw_spec = dict(base, op="gemv_swiglu", mem_role=sw_role, tile=sw_w)
                sw_code = emit_gemv_swiglu(sw_sym, sw_spec)
                # Extract effective wave count after geometric collapse inside emit_gemv_swiglu
                import re as _re
                if "4 rows/WG, 0 LDS" in sw_code:
                    eff_w = 1
                else:
                    _m = _re.search(r"amdgpu_flat_work_group_size\((\d+),", sw_code)
                    eff_w = int(_m.group(1)) // 32 if _m else sw_w
                sw_norm = sw_code.replace(sw_sym, "__SYM__")
                if sw_norm in sw_seen:
                    continue
                sw_seen.add(sw_norm)
                try:
                    _, sw_meta, _ = kc.compile_overlay(
                        name=sw_sym,
                        source='#include "mem_contract.h"\n' + emit_common_quant_helpers() + cand_iq + "\n" + sw_code,
                        spec=sw_spec,
                        hw_fingerprint=hw_fp,
                        cache_dir=cache_dir / "cands",
                        clang_path=clang,
                        readelf_path=readelf,
                    )
                except (kc.GateError, kc.ContractError, RuntimeError):
                    skipped += 1
                    continue
                sw_cands.append({
                    "symbol": sw_sym,
                    "role": sw_role,
                    "waves": eff_w,
                    "unroll": 1,
                    "rpw": 1,
                    "coop": 1,
                    "regs": sw_meta["kernels"][sw_sym],
                })
                chunks.append(sw_code)
        if sw_cands:
            sw_n = probe_n if real_n > 0 else max(1024, min(16384, probe_n // 2))
            swiglu_entries.append({
                "shape_key": f"swiglu|{fmt}|K={K}|S={stride_b}",
                "fmt": fmt,
                "K": K,
                "row_stride_b": stride_b,
                "probe_N": sw_n,
                "candidates": sw_cands,
            })
        if cands:
            shape_entries.append({
                "shape_key": f"gemv|{fmt}|K={K}|S={stride_b}",
                "fmt": fmt,
                "K": K,
                "row_stride_b": stride_b,
                "probe_N": probe_n,
                "candidates": cands,
            })
        # Also emit 1 branch-free multi-M (M_tile=4, STREAM_DLC, w=4) kernel per shape
        # for MTP / DFlash speculative verification (single weight read per 4 tokens).
        mm_sym = f"k2s_mm4_{fmt}_stream_dlc_k{K}_s{stride_b}_w4"
        mm_spec = dict(base, mem_role="STREAM_DLC", tile=4, batch_m=4)
        try:
            mm_code = emit_gemm_multi_m(mm_sym, mm_spec)
            kc.compile_overlay(
                name=mm_sym,
                source='#include "mem_contract.h"\n' + emit_common_quant_helpers() + cand_iq + "\n" + mm_code,
                spec=mm_spec,
                hw_fingerprint=hw_fp,
                cache_dir=cache_dir / "cands",
                clang_path=clang,
                readelf_path=readelf,
            )
            chunks.append(mm_code)
        except (kc.GateError, kc.ContractError, RuntimeError, ValueError):
            pass

    # Also emit fused MoE M=1 kernels (moe_glu + moe_down) for every MoE shape in spec
    # using the winning (role, waves) from zero-branch moe_fused.py (all 30 GGUF decoders!).
    for (fmt, K, stride_b), base in sorted(seen_moe_shapes.items()):
        cand_iq = emit_iq_quant_helpers() if fmt in IQ_TABLE_FMTS else ""
        for mop, mfn in (("moe_glu", emit_moe_glu_m1), ("moe_down", emit_moe_down_wsum_m1)):
            mcands: list[dict[str, Any]] = []
            if mop == "moe_glu":
                rpws = (1, 2)
            else:
                dec_m = get_decoder(fmt)
                lpg_m, _ = _DEFAULT_LANES.get(fmt, (1, ""))
                lpr_m = (K // dec_m.block_elems) * lpg_m
                rpws = (1, 32 // lpr_m) if lpr_m in (8, 16) else (1,)
            for mrole in SCAN_ROLES:
                for mw in (2, 4, 8):
                    for mrpw in rpws:
                        sfx = f"_r{mrpw}" if mrpw > 1 else ""
                        msym = f"k2s_{mop}_{fmt}_{mrole.lower()}_k{K}_s{stride_b}_w{mw}{sfx}"
                        mspec = dict(base, op=mop, mem_role=mrole, tile=mw, rpw=mrpw)
                        mcode = mfn(msym, mspec)
                        try:
                            _, mmeta, _ = kc.compile_overlay(
                                name=msym,
                                source='#include "mem_contract.h"\n' + emit_common_quant_helpers() + cand_iq + "\n" + mcode,
                                spec=mspec,
                                hw_fingerprint=hw_fp,
                                cache_dir=cache_dir / "cands",
                                clang_path=clang,
                                readelf_path=readelf,
                            )
                        except (kc.GateError, kc.ContractError, RuntimeError):
                            skipped += 1
                            continue
                        mcands.append({
                            "symbol": msym,
                            "role": mrole,
                            "waves": mw,
                            "unroll": 1,
                            "rpw": mrpw,
                            "coop": 0,
                            "regs": mmeta["kernels"][msym],
                        })
                        chunks.append(mcode)
            if mcands:
                moe_n = int(base.get("N") or 0) or 1024
                moe_slots = int(base.get("n_used") or 0) or 8
                moe_entries.append({
                    "shape_key": f"{mop}|{fmt}|K={K}|S={stride_b}",
                    "fmt": fmt,
                    "K": K,
                    "row_stride_b": stride_b,
                    "probe_N": moe_n,
                    "n_slots": moe_slots,
                    "op": mop,
                    "candidates": mcands,
                })

    full_src = "\n".join(chunks)
    hsaco, _, hit = kc.compile_overlay(
        name=f"scan2_{model_key}",
        source=full_src,
        spec={
            "model_key": model_key,
            "shapes": [e["shape_key"] for e in shape_entries],
            "moe_shapes": [e["shape_key"] for e in moe_entries],
        },
        hw_fingerprint=hw_fp,
        cache_dir=cache_dir,
        clang_path=clang,
        readelf_path=readelf,
    )
    manifest = {
        "model_key": model_key,
        "hw_fingerprint": hw_fp,
        "hsaco": str(hsaco),
        "cache_hit": hit,
        "skipped_unsafe": skipped,
        "shapes": shape_entries,
        "swiglu_shapes": swiglu_entries,
        "moe_shapes": moe_entries,
    }
    mpath = cache_dir / f"scan_manifest_{model_key}.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: scanner.py <model_spec.json> <cache_dir> [probe_N]")
    ms = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    cdir = Path(sys.argv[2])
    pn = int(sys.argv[3]) if len(sys.argv) >= 4 else 0
    res = build_scan_overlay(ms, cdir, pn)
    total = sum(len(s["candidates"]) for s in res["shapes"])
    print(f"[scan2] model_key={res['model_key']} shapes={len(res['shapes'])} safe_cands={total} skipped_unsafe={res['skipped_unsafe']} hsaco={res['hsaco']}")
