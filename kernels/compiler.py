#!/usr/bin/env python3
"""kfd-v2 dynamic overlay compiler with static memory-contract audit,
ISA register/spill/LDS gate, and self-invalidating SHA-256 disk cache.

Zero runtime cost on cache hit; rejects unsafe kernels before they can enter cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

CLANG_FLAGS = [
    "-target", "amdgcn-amd-amdhsa",
    "-mcpu=gfx1151",
    "-nostdlib",
    "-O3",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-fno-signed-zeros",
    "-freciprocal-math",
    "-ffp-contract=fast",
]

# Matches raw_buffer_load_* calls with a literal final aux argument.
_RAW_BUF_AUX_RE = re.compile(
    r"__builtin_amdgcn_raw_buffer_load_[a-z0-9_]+\s*\([^;]*?,\s*([0-7])\s*\)"
)
# Matches explicit kfd_load_role_b128(KFD_ROLE_MALL_PIN, ...) vs forbidden bare aux=4/6.
_BARE_DLC_IN_MALL_RE = re.compile(
    r"/\*\s*MALL_PIN\s*\*/[^;\n]*raw_buffer_load_[a-z0-9_]+\s*\([^;]*?,\s*([46])\s*\)"
)
_READELF_FIELDS = {
    ".vgpr_count": "vgpr",
    ".sgpr_count": "sgpr",
    ".vgpr_spill_count": "vsp",
    ".sgpr_spill_count": "ssp",
    ".private_segment_fixed_size": "priv",
    ".group_segment_fixed_size": "lds",
}


class ContractError(ValueError):
    """Raised when generated kernel source violates the gfx1151 memory contract."""


class GateError(RuntimeError):
    """Raised when a compiled overlay fails ISA safety checks."""


@dataclass
class KernelGateResult:
    name: str
    vgpr: int = 0
    sgpr: int = 0
    vsp: int = 0
    ssp: int = 0
    priv: int = 0
    lds: int = 0


def find_tool(name: str) -> str:
    for prefix in ("/opt/rocm/llvm/bin", "/opt/rocm/lib/llvm/bin"):
        p = Path(prefix) / name
        if p.is_file():
            return str(p)
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(f"Required tool not found: {name}")
    return found


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def audit_source_contract(source: str, allow_bare_dlc: bool = False) -> None:
    """Static pre-compile guard against measured gfx1151 memory pitfalls."""
    if not allow_bare_dlc:
        for m in _RAW_BUF_AUX_RE.finditer(source):
            if m.group(1) == "4":
                raise ContractError(
                    "Bare aux=4 (dlc) detected in raw_buffer_load: bypasses MALL (-5.2x). "
                    "Use KFD_AUX_MALL (2) or KFD_AUX_STREAM (6) via mem_contract.h."
                )
    m_mall = _BARE_DLC_IN_MALL_RE.search(source)
    if m_mall:
        raise ContractError(
            f"MALL_PIN region uses aux={m_mall.group(1)} (DLC bit): bypasses MALL (-4.6x)!"
        )


def parse_readelf_notes(hsaco: Path, readelf: str) -> dict[str, KernelGateResult]:
    txt = subprocess.check_output([readelf, "--notes", str(hsaco)], text=True, errors="replace")
    out: dict[str, KernelGateResult] = {}
    for block in re.split(r"(?=^\s*-\s+\.(?:args|agpr_count):)", txt, flags=re.M):
        nm = re.search(r"^\s*\.name:\s+(\S+)", block, flags=re.M)
        if not nm:
            continue
        cur = KernelGateResult(name=nm.group(1))
        for line in block.splitlines():
            s = line.strip()
            for key, attr in _READELF_FIELDS.items():
                if s.startswith(key + ":"):
                    setattr(cur, attr, int(s.split(":", 1)[1].strip()))
        out[cur.name] = cur
    return out


def gate_hsaco(
    hsaco: Path,
    readelf: str,
    max_vsp: int = 0,
    max_priv: int = 0,
    max_ssp: int = 0,
    max_lds_bytes: int = 64 * 1024,
) -> dict[str, KernelGateResult]:
    kernels = parse_readelf_notes(hsaco, readelf)
    if not kernels:
        raise GateError(f"No AMDGPU kernels found in {hsaco}")
    for nm, k in kernels.items():
        if k.vsp > max_vsp:
            raise GateError(f"FAIL {nm}: vgpr_spill={k.vsp} > {max_vsp}")
        if k.priv > max_priv:
            raise GateError(f"FAIL {nm}: private_size={k.priv} > {max_priv}")
        if k.ssp > max_ssp:
            raise GateError(f"FAIL {nm}: sgpr_spill={k.ssp} > {max_ssp}")
        if k.lds > max_lds_bytes:
            raise GateError(f"FAIL {nm}: lds={k.lds} > {max_lds_bytes}")
    return kernels


def compute_cache_key(
    hw_fingerprint: str,
    clang_version: str,
    source: str,
    spec: dict[str, Any],
    contract_hash: str,
    iq_tables_hash: str = "",
) -> str:
    payload = json.dumps(
        {
            "hw": hw_fingerprint,
            "clang": clang_version,
            "flags": CLANG_FLAGS,
            "contract": contract_hash,
            "iq_tables": iq_tables_hash,
            "spec": spec,
            "src_sha256": sha256_text(source),
        },
        sort_keys=True,
    )
    return sha256_text(payload)[:24]


def compile_overlay(
    name: str,
    source: str,
    spec: dict[str, Any],
    hw_fingerprint: str,
    cache_dir: Path | None = None,
    clang_path: str | None = None,
    readelf_path: str | None = None,
    max_ssp: int = 0,
    max_lds_bytes: int = 64 * 1024,
) -> tuple[Path, dict[str, Any], bool]:
    """Compile (or reuse cached) overlay HSACO after contract + ISA safety gates.

    Returns (hsaco_path, metadata_dict, cache_hit).
    """
    audit_source_contract(source)

    clang = clang_path or find_tool("clang")
    readelf = readelf_path or find_tool("llvm-readelf")
    clang_ver = subprocess.check_output([clang, "--version"], text=True).splitlines()[0].strip()

    contract_h = Path(__file__).resolve().parent / "mem_contract.h"
    contract_hash = sha256_text(contract_h.read_text("utf-8")) if contract_h.is_file() else "none"
    iq_hash = ""
    if "iq_tables.inc" in source:
        iq_inc = Path(__file__).resolve().parent / "iq_tables.inc"
        iq_hash = sha256_text(iq_inc.read_text("utf-8")) if iq_inc.is_file() else "missing"

    key = compute_cache_key(hw_fingerprint, clang_ver, source, spec, contract_hash, iq_hash)
    cdir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "ggml-kfd" / "v2_overlays"
    cdir.mkdir(parents=True, exist_ok=True)
    hsaco_path = cdir / f"{name}_{key}.hsaco"
    meta_path = cdir / f"{name}_{key}.meta.json"

    if hsaco_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text("utf-8"))
        if meta.get("cache_key") == key:
            return hsaco_path, meta, True

    inc_dir = str(Path(__file__).resolve().parent)
    with tempfile.TemporaryDirectory(prefix="kfdv2_") as td:
        src_file = Path(td) / f"{name}.c"
        tmp_hsaco = Path(td) / f"{name}.hsaco"
        src_file.write_text(source, encoding="utf-8")
        cmd = [clang, *CLANG_FLAGS, f"-I{inc_dir}", "-o", str(tmp_hsaco), str(src_file)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"clang failed for {name}:\n{proc.stdout}")

        kernels = gate_hsaco(
            tmp_hsaco,
            readelf,
            max_vsp=0,
            max_priv=0,
            max_ssp=max_ssp,
            max_lds_bytes=max_lds_bytes,
        )
        # Atomic install into disk cache so partial overlays can never be loaded.
        tmp_dest = cdir / f".{name}_{key}.{os.getpid()}.tmp"
        shutil.copy2(tmp_hsaco, tmp_dest)
        os.replace(tmp_dest, hsaco_path)

    meta = {
        "name": name,
        "cache_key": key,
        "hw_fingerprint": hw_fingerprint,
        "clang_version": clang_ver,
        "contract_hash": contract_hash,
        "spec": spec,
        "kernels": {k: asdict(v) for k, v in kernels.items()},
    }
    tmp_meta = cdir / f".{name}_{key}.{os.getpid()}.meta.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return hsaco_path, meta, False


if __name__ == "__main__":
    print("kfd-v2 overlay compiler ready. Import compile_overlay() from Python or tests.")
