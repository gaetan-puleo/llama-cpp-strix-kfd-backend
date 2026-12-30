#!/usr/bin/env python3
"""End-to-end test of kfd-v2 dynamic overlay compiler + memory contract + ISA gate."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

KERNELS_DIR = Path(__file__).resolve().parent.parent / "kernels"
sys.path.insert(0, str(KERNELS_DIR))

import compiler as kc  # noqa: E402


VALID_MALL_KERNEL = r"""
#include "mem_contract.h"

__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void k_v2_mall_copy(const kfd_u32 * src, kfd_u32 * dst, kfd_u32 n_v4) {
    KFD_ASSERT_L0V_BUDGET(16384u);
    KFD_ASSERT_LDS_BUDGET(32768u);
    const kfd_u32 i = __builtin_amdgcn_workgroup_id_x() * 64u + __builtin_amdgcn_workitem_id_x();
    if (i < n_v4) {
        __amdgpu_buffer_rsrc_t r = kfd_mk_rsrc(src, n_v4 * 16u);
        kfd_u32x4 v = kfd_load_mall_b128(r, i * 16u, 0u);
        kfd_store_stream_b128(((kfd_u32x4 *)dst) + i, v);
    }
}
"""


def expect_clang_fail(name: str, body: str) -> None:
    clang = kc.find_tool("clang")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"{name}.c"
        out = Path(td) / f"{name}.hsaco"
        src.write_text(body, encoding="utf-8")
        p = subprocess.run(
            [clang, *kc.CLANG_FLAGS, f"-I{KERNELS_DIR}", "-o", str(out), str(src)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert p.returncode != 0, f"Expected compile-time rejection for {name}, but clang succeeded!"
        print(f"  [OK] compile-time reject: {name}")


def main() -> int:
    # 1. Python static pre-compile contract audit
    try:
        kc.audit_source_contract("__builtin_amdgcn_raw_buffer_load_b128(r, o, 0, 4);")
        raise AssertionError("bare aux=4 must be rejected")
    except kc.ContractError:
        print("  [OK] static reject: bare aux=4")

    try:
        kc.audit_source_contract("/* MALL_PIN */ __builtin_amdgcn_raw_buffer_load_b128(r, o, 0, 6);")
        raise AssertionError("MALL_PIN + aux=6 must be rejected")
    except kc.ContractError:
        print("  [OK] static reject: MALL_PIN + aux=6")

    # 1b. Forbid bare __builtin_amdgcn_s_barrier in templates (gfx1151 needs s_waitcnt lgkmcnt(0) first!)
    tpl_dir = KERNELS_DIR / "templates"
    for pyf in sorted(tpl_dir.glob("*.py")):
        txt = pyf.read_text(encoding="utf-8")
        assert "__builtin_amdgcn_s_barrier(" not in txt, (
            f"{pyf.name} uses bare __builtin_amdgcn_s_barrier(); use KFD_LDS_BARRIER()!"
        )
    print("  [OK] static reject: zero bare __builtin_amdgcn_s_barrier in templates")

    # 2. C _Static_assert contract checks via real AMDGPU clang
    expect_clang_fail("mall_pin_with_dlc", '#include "mem_contract.h"\nKFD_ASSERT_MALL_AUX_SAFE(KFD_ROLE_MALL_PIN, 6u);\n')
    expect_clang_fail("mall_pin_with_aux4", '#include "mem_contract.h"\nKFD_ASSERT_MALL_AUX_SAFE(KFD_ROLE_MALL_PIN, 4u);\n')
    expect_clang_fail("l0v_overflow", '#include "mem_contract.h"\nKFD_ASSERT_L0V_BUDGET(65536u);\n')
    expect_clang_fail("lds_overflow", '#include "mem_contract.h"\nKFD_ASSERT_LDS_BUDGET(131072u);\n')

    # 3. Compile valid overlay, verify ISA emits `slc` (NOT `dlc`), cache hit & invalidation
    with tempfile.TemporaryDirectory(prefix="kfdv2_cache_") as cdir:
        cpath = Path(cdir)
        hsaco1, meta1, hit1 = kc.compile_overlay(
            "mall_copy", VALID_MALL_KERNEL, {"role": "MALL_PIN"}, "hw_aaa", cache_dir=cpath
        )
        assert not hit1 and hsaco1.is_file()
        kinfo = meta1["kernels"]["k_v2_mall_copy"]
        assert kinfo["vsp"] == 0 and kinfo["priv"] == 0 and kinfo["ssp"] == 0
        print(f"  [OK] compiled & gated: {hsaco1.name} (vgpr={kinfo['vgpr']} sgpr={kinfo['sgpr']} vsp=0 priv=0 ssp=0)")

        # Verify actual emitted ISA instruction modifier is `slc` and NOT `dlc`!
        objdump = kc.find_tool("llvm-objdump")
        dis = subprocess.check_output([objdump, "-d", str(hsaco1)], text=True)
        loads = [ln.strip() for ln in dis.splitlines() if "buffer_load_b128" in ln]
        assert loads and all("slc" in ln and "dlc" not in ln for ln in loads), f"Bad ISA: {loads}"
        print(f"  [OK] ISA verified: {loads[0].split('//')[0].strip()}")

        # 2nd call MUST be a cache hit
        hsaco2, _, hit2 = kc.compile_overlay(
            "mall_copy", VALID_MALL_KERNEL, {"role": "MALL_PIN"}, "hw_aaa", cache_dir=cpath
        )
        assert hit2 and hsaco2 == hsaco1
        print("  [OK] cache hit on identical key")

        # Changing hw_fingerprint MUST invalidate automatically
        hsaco3, _, hit3 = kc.compile_overlay(
            "mall_copy", VALID_MALL_KERNEL, {"role": "MALL_PIN"}, "hw_bbb", cache_dir=cpath
        )
        assert not hit3 and hsaco3 != hsaco1
        print("  [OK] automatic invalidation on hw_fingerprint change")

        # Verify runtime execution if /dev/kfd is present & flag passed
        if "--print-hsaco" in sys.argv:
            print(f"HSACO={hsaco1}")

    print("PASS test_v2_compiler")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
