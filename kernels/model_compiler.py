#!/usr/bin/env python3
"""kfd-v2 unified model overlay compiler.

Takes a model specification JSON (produced by KfdModelSpec) and compiles ONE
ultra-specialized <model_key>.hsaco containing ONLY the exact kernel variants
needed by that model — gated for zero VGPR spill / private / SGPR spill and
cached atomically on disk keyed by (hw_fingerprint, model_key, template_hash).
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
from quant_decoders import IQ_TABLE_FMTS, emit_common_quant_helpers, emit_iq_quant_helpers  # noqa: E402
from templates.elem import emit_elem_copy, emit_elem_read_bw  # noqa: E402
from templates.fa import emit_fa_decode  # noqa: E402
from templates.gemv import emit_gemv  # noqa: E402
from templates.gemv_swiglu import emit_gemv_swiglu  # noqa: E402
from templates.gemm_wmma import emit_wmma_128x256_dba64  # noqa: E402
from templates.hc_prefill import emit_hc_post_sig_rms_pack, emit_wmma_hc_pre_pack  # noqa: E402
from templates.moe_bf16 import emit_moe_bf16  # noqa: E402
from templates.moe_wmma import emit_moe_wmma_128_down_db64, emit_moe_wmma_128_glu_db64  # noqa: E402
from templates.moe_fused import emit_moe_glu_m1  # noqa: E402
from templates.moe_gemv import emit_moe_gemv  # noqa: E402

_EMITTERS = {
    "gemv": emit_gemv,
    "gemv_swiglu": emit_gemv_swiglu,
    "moe_gemv": emit_moe_gemv,
    "moe_glu": emit_moe_glu_m1,
    "moe_bf16": emit_moe_bf16,
    "fa": emit_fa_decode,
    "elem_copy": emit_elem_copy,
    "elem_read_bw": emit_elem_read_bw,
    "wmma_dba64": emit_wmma_128x256_dba64,
    "hc_pre_pack": emit_wmma_hc_pre_pack,
    "hc_post_pack": emit_hc_post_sig_rms_pack,
    "moe_glu_db64": emit_moe_wmma_128_glu_db64,
    "moe_down_db64": emit_moe_wmma_128_down_db64,
}


def make_symbol_name(spec: dict[str, Any]) -> str:
    parts = [
        "k2",
        spec["op"],
        spec.get("quant_fmt", "x"),
        spec.get("mem_role", "NORMAL").lower(),
        f"k{spec.get('K', 0)}",
        f"s{spec.get('row_stride_b', 0)}",
        f"m{spec.get('masked', 0)}",
        spec.get("stride_mode", "sr").lower().replace("_row", "r"),
    ]
    for k, tag in (
        ("tile", "w"),
        ("unroll", "u"),
        ("rpw", "r"),
        ("coop", "c"),
        ("grp_sz", "g"),
        ("grp_sz_le2", "gl"),
        ("k_off_mode", "ko"),
        ("aux_a", "aa"),
        ("aux_b", "ab"),
        ("tt", "tt"),
        ("slc_mode", "sl"),
        ("nt_pad_mode", "np"),
        ("unroll_s", "us"),
        ("ld_aux", "la"),
        ("st_mode", "st"),
        ("sched_b", "sb"),
        ("batch_m", "bm"),
    ):
        val = spec.get(k)
        if val is not None:
            sval = str(val).lower().replace("-", "m").replace(".", "p")
            parts.append(f"{tag}{sval}")
    return "_".join(parts)


def generate_model_source(model_spec: dict[str, Any]) -> tuple[str, dict[str, str]]:
    need_iq = any(s.get("quant_fmt") in IQ_TABLE_FMTS for s in model_spec["specs"])
    chunks = ['#include "mem_contract.h"\n', emit_common_quant_helpers(), emit_iq_quant_helpers() if need_iq else ""]
    symbol_map: dict[str, str] = {}
    used_syms: dict[str, str] = {}
    for spec in model_spec["specs"]:
        op = spec["op"]
        if op == "fa":
            sys.stderr.write("[kfd-v2] model_compiler: skipping unimplemented 'fa' template spec\n")
            continue
        if op not in _EMITTERS:
            raise ValueError(f"Unknown template op: {op}")
        sym = make_symbol_name(spec)
        key = json.dumps(spec, sort_keys=True)
        prev_key = used_syms.get(sym)
        if prev_key is not None and prev_key != key:
            raise ValueError(f"Symbol collision for {sym}: {prev_key} vs {key}")
        used_syms[sym] = key
        symbol_map[key] = sym
        chunks.append(_EMITTERS[op](sym, spec))
    return "\n".join(chunks), symbol_map


def compile_model_overlay(
    model_spec: dict[str, Any],
    cache_dir: Path | None = None,
    clang_path: str | None = None,
    readelf_path: str | None = None,
) -> tuple[Path, dict[str, Any], bool]:
    source, symbol_map = generate_model_source(model_spec)
    model_key = model_spec.get("model_key", "adhoc")
    hw_fp = model_spec["hw_fingerprint"]
    hsaco, meta, hit = kc.compile_overlay(
        name=f"model_{model_key}",
        source=source,
        spec={"model_spec": model_spec, "symbol_map": symbol_map},
        hw_fingerprint=hw_fp,
        cache_dir=cache_dir,
        clang_path=clang_path,
        readelf_path=readelf_path,
    )
    meta["symbol_map"] = symbol_map
    return hsaco, meta, hit


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: model_compiler.py <model_spec.json> [cache_dir]")
    ms = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    cdir = Path(sys.argv[2]) if len(sys.argv) >= 3 else None
    out_hsaco, out_meta, was_hit = compile_model_overlay(ms, cache_dir=cdir)
    print(json.dumps({"hsaco": str(out_hsaco), "cache_hit": was_hit, "kernels": list(out_meta["kernels"])}, indent=2))
