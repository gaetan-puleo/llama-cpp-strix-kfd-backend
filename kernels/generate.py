#!/usr/bin/env python3
"""Generate gfx1151 (RDNA 3.5 / Strix Halo) KFD kernels from modular family files.

Supports both:
  - Legacy monolithic output:  python3 kernels/generate.py <out.c>
  - Modular family collection: imported by kernels/build_kernels.py for parallel
    sharded compilation (~35 balanced .c shards compiled across all CPU threads).
"""

from __future__ import annotations

import sys
from pathlib import Path

_KERNELS_DIR = Path(__file__).resolve().parent
if str(_KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(_KERNELS_DIR))

from gen.common import PRELUDE, emit_dequant_funcs
from gen import conv, elem, fa, moe, mv, norm_rope, ssm_gdn, wmma, zip_mall

# Exact canonical emitter order (preserves byte-identical monolithic output).
MONOLITHIC_EMITTERS = [
    elem.emit_basic_kernels,
    elem.emit_unary_ops,
    elem.emit_strided_generic_kernels,
    elem.emit_glu_kernels,
    elem.emit_binary_generic,
    norm_rope.emit_norm_kernels,
    norm_rope.emit_fused_decode_kernels,
    norm_rope.emit_rope_kernels,
    norm_rope.emit_softmax_kernel,
    ssm_gdn.emit_wave6_mega_gdn_kernels,
    fa.emit_flash_attn_generic_kernel,
    elem.emit_get_rows_kernels,
    mv.emit_fast_mm_kernels,
    wmma.emit_wmma_gemm_kernels,
    mv.emit_mul_mat_kernels,
    moe.emit_mul_mat_id_kernels,
    elem.emit_misc_kernels,
    elem.emit_layout_kernels,
    conv.emit_conv_pool_kernels,
    ssm_gdn.emit_recurrent_kernels,
    ssm_gdn.emit_gdn_fast_kernel,
    ssm_gdn.emit_gdn_kernel,
    fa.emit_attn_misc_kernels,
    elem.emit_copy_quant_kernels,
    elem.emit_training_math_kernels,
    fa.emit_flash_attn_back_kernel,
    norm_rope.emit_wave7b_kernels,
    wmma.emit_wave8b_kernels,
    fa.emit_wave8a_kernels,
    fa.emit_wave9b_kernels,
    moe.emit_wave9a_kernels,
    moe.emit_wave11a_large_ubatch_kernels,
    fa.emit_wave11b_f16_kv_kernels,
    conv.emit_w12_conv_im2col_kernels,
    moe.emit_w12_decode_moe_q8_and_lmhead_kernels,
    mv.emit_w12_mvq_kernels,
    wmma.emit_w12_pack_b_and_gather_kernels,
    elem.emit_w12_argsort_kernels,
    conv.emit_w12_conv_2d_3d_wmma_kernels,
    fa.emit_w12_lightning_indexer_and_topk_kernels,
    elem.emit_w12_quant_q4k_q6k_iq4xs_kernels,
    norm_rope.emit_w12_hc_post_kernels,
    elem.emit_w12_23_layout_transpose_repeat_norms_kernels,
    moe.emit_w12_04_moe_large_ubatch_kernels,
    fa.emit_w12_09_fa_prefill_d256_and_qkv_kernels,
    mv.emit_w12_14_spec_m2_m8_dense_and_moe_kernels,
    norm_rope.emit_w12_runtime_fusions_kernels,
    zip_mall.emit_w12_mall_peak_kernels,
    fa.emit_w13b_fa_d512_kernels,
    elem.emit_w13f_elem_replay_kernels,
    moe.emit_w13c_mxfp4_moe_kernels,
    mv.emit_w13e_q8_mv_lmhead_kernels,
    ssm_gdn.emit_w14b_ssm_kernels,
    norm_rope.emit_w14a_kernels,
    fa.emit_w14e_fa_universal_kernels,
    moe.emit_moe_universal_kernels,
    mv.emit_w14d_mm_mv_allquants_kernels,
]

# Emitters whose non-kernel helper chunks are referenced across family boundaries.
# Each is written to its own tiny h_shared_<tag>.h header so editing unrelated
# families never invalidates other shards.
SHARED_HELPER_EMITTERS = {
    "emit_flash_attn_generic_kernel": "flash_dq",
    "emit_wave8b_kernels": "w8b",
    "emit_wave11a_large_ubatch_kernels": "w11",
    "emit_w12_23_layout_transpose_repeat_norms_kernels": "w12_23",
    "emit_w12_mall_peak_kernels": "w12_mall",
    "emit_w13e_q8_mv_lmhead_kernels": "w13e",
}

# Family build plan: (family_name, n_shards, shared_header_deps, emitters_in_order)
# 38 balanced shards (~200-450 KB each) for optimal 32-thread Strix Halo compile speed.
FAMILY_SPECS = [
    (
        "elem",
        2,
        ["flash_dq", "w12_23"],
        [
            elem.emit_basic_kernels,
            elem.emit_unary_ops,
            elem.emit_strided_generic_kernels,
            elem.emit_glu_kernels,
            elem.emit_binary_generic,
            elem.emit_get_rows_kernels,
            elem.emit_misc_kernels,
            elem.emit_layout_kernels,
            elem.emit_training_math_kernels,
            elem.emit_w12_argsort_kernels,
            elem.emit_w12_23_layout_transpose_repeat_norms_kernels,
            elem.emit_w13f_elem_replay_kernels,
        ],
    ),
    (
        "elem_quant",
        1,
        ["flash_dq"],
        [
            elem.emit_copy_quant_kernels,
            elem.emit_w12_quant_q4k_q6k_iq4xs_kernels,
        ],
    ),
    (
        "norm_rope",
        2,
        ["w8b", "w11", "w12_23"],
        [
            norm_rope.emit_norm_kernels,
            norm_rope.emit_fused_decode_kernels,
            norm_rope.emit_rope_kernels,
            norm_rope.emit_softmax_kernel,
            norm_rope.emit_wave7b_kernels,
            norm_rope.emit_w12_hc_post_kernels,
            norm_rope.emit_w12_runtime_fusions_kernels,
            norm_rope.emit_w14a_kernels,
        ],
    ),
    (
        "conv",
        1,
        [],
        [
            conv.emit_conv_pool_kernels,
            conv.emit_w12_conv_im2col_kernels,
            conv.emit_w12_conv_2d_3d_wmma_kernels,
        ],
    ),
    (
        "ssm_gdn",
        1,
        ["w8b", "w13e"],
        [
            ssm_gdn.emit_wave6_mega_gdn_kernels,
            ssm_gdn.emit_recurrent_kernels,
            ssm_gdn.emit_gdn_fast_kernel,
            ssm_gdn.emit_gdn_kernel,
            ssm_gdn.emit_w14b_ssm_kernels,
        ],
    ),
    (
        "zip_mall",
        1,
        ["w12_mall"],
        [
            zip_mall.emit_w12_mall_peak_kernels,
        ],
    ),
    (
        "fa",
        6,
        ["flash_dq", "w8b", "w11"],
        [
            fa.emit_flash_attn_generic_kernel,
            fa.emit_attn_misc_kernels,
            fa.emit_flash_attn_back_kernel,
            fa.emit_wave8a_kernels,
            fa.emit_wave9b_kernels,
            fa.emit_wave11b_f16_kv_kernels,
            fa.emit_w12_09_fa_prefill_d256_and_qkv_kernels,
            fa.emit_w12_lightning_indexer_and_topk_kernels,
            fa.emit_w13b_fa_d512_kernels,
            fa.emit_w14e_fa_universal_kernels,
        ],
    ),
    (
        "wmma",
        6,
        ["w8b"],
        [
            wmma.emit_wmma_gemm_kernels,
            wmma.emit_wave8b_kernels,
            wmma.emit_w12_pack_b_and_gather_kernels,
        ],
    ),
    (
        "moe",
        8,
        ["flash_dq", "w11", "w12_mall"],
        [
            moe.emit_mul_mat_id_kernels,
            moe.emit_wave9a_kernels,
            moe.emit_wave11a_large_ubatch_kernels,
            moe.emit_w12_decode_moe_q8_and_lmhead_kernels,
            moe.emit_w12_04_moe_large_ubatch_kernels,
            moe.emit_w13c_mxfp4_moe_kernels,
            moe.emit_moe_universal_kernels,
        ],
    ),
    (
        "mv",
        10,
        ["flash_dq", "w13e"],
        [
            mv.emit_fast_mm_kernels,
            mv.emit_mul_mat_kernels,
            mv.emit_w12_mvq_kernels,
            mv.emit_w12_14_spec_m2_m8_dense_and_moe_kernels,
            mv.emit_w13e_q8_mv_lmhead_kernels,
            mv.emit_w14d_mm_mv_allquants_kernels,
        ],
    ),
]


def build_prelude_text() -> str:
    parts = [PRELUDE]
    tables_path = _KERNELS_DIR / "iq_tables.inc"
    if not tables_path.exists():
        raise FileNotFoundError(f"Missing required kernel include: {tables_path}")
    parts.append(tables_path.read_text(encoding="utf-8"))
    dq_text, _ = emit_dequant_funcs()
    parts.append(dq_text)
    qpath = _KERNELS_DIR / "quant_funcs.inc"
    if not qpath.exists():
        raise FileNotFoundError(f"Missing required kernel include: {qpath}")
    parts.append(qpath.read_text(encoding="utf-8"))
    parts.append("#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")
    return "".join(parts)


def generate(path: str | Path) -> None:
    parts = [build_prelude_text()]
    for fn in MONOLITHIC_EMITTERS:
        res = fn()
        if isinstance(res, str):
            parts.append(res)
        else:
            parts.extend(res)
    Path(path).write_text("".join(parts))


def emit_abi_header(path: str | Path) -> int:
    import re
    def _param_size_align(decl: str, ptr_typedefs: set[str]) -> tuple[int, int]:
        d = decl.strip()
        if "*" in d:
            return (8, 8)
        toks = d.split()
        ty_toks = [t for t in toks[:-1] if t not in ("const", "restrict", "__restrict__", "volatile")]
        if any(t in ptr_typedefs for t in ty_toks):
            return (8, 8)
        ty = " ".join(ty_toks) if ty_toks else d
        if any(t in ty for t in ("u64", "i64", "uint64", "int64", "double", "size_t")):
            return (8, 8)
        if any(t in ty for t in ("u16", "i16", "f16", "short", "uint16", "int16")):
            return (2, 2)
        if any(t in ty for t in ("u8", "i8", "char", "uint8", "int8")):
            return (1, 1)
        return (4, 4)

    entries: list[tuple[str, int, int]] = []
    seen: set[str] = set()
    ptr_td_rx = re.compile(r"\btypedef\b[^;]*\*[^;]*?\b([a-zA-Z_][a-zA-Z0-9_]*)\s*;")
    sig_hdr_rx = re.compile(r"__attribute__\s*\(\((?:[^()]|\([^()]*\))*amdgpu_kernel(?:[^()]|\([^()]*\))*\)\)\s*void\s+(k_[a-zA-Z0-9_]+)\s*\(", re.S)
    all_txts: list[str] = []
    ptr_typedefs: set[str] = set()
    for fn in MONOLITHIC_EMITTERS:
        res = fn()
        txt = res if isinstance(res, str) else "".join(res)
        all_txts.append(txt)
        for tm in ptr_td_rx.finditer(txt):
            ptr_typedefs.add(tm.group(1))
    for txt in all_txts:
        for m in sig_hdr_rx.finditer(txt):
            kn = m.group(1)
            if kn in seen:
                continue
            depth = 1
            pos = m.end()
            while pos < len(txt) and depth > 0:
                ch = txt[pos]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                pos += 1
            if depth != 0:
                continue
            args_str = txt[m.end():pos - 1]
            seen.add(kn)
            plist = [p.strip() for p in args_str.split(",") if p.strip() and p.strip() != "void"]
            off = 0
            for p in plist:
                sz, al = _param_size_align(p, ptr_typedefs)
                off = (off + al - 1) & ~(al - 1)
                off += sz
            entries.append((kn, len(plist), off))
    entries.sort()
    lines = [
        "#pragma once",
        "// Auto-generated by kernels/generate.py --emit-abi-header. Do not edit by hand.",
        "#include <cstdint>",
        "",
        "namespace kfd_abi {",
        "",
    ]
    for kn, nargs, nbytes in entries:
        lines.append(f"inline constexpr uint32_t {kn}_nargs = {nargs}u;")
        lines.append(f"inline constexpr uint32_t {kn}_bytes = {nbytes}u;")
    lines.extend(["", "} // namespace kfd_abi", ""])
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return len(entries)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--emit-abi-header":
        abi_out = sys.argv[2] if len(sys.argv) > 2 else "src/kfd_kernel_abi.h"
        n = emit_abi_header(abi_out)
        print(f"wrote {n} kernel ABIs to {abi_out}")
    else:
        out = sys.argv[1] if len(sys.argv) > 1 else "kfd_kernels.c"
        generate(out)
