#!/usr/bin/env python3
"""Parallel sharded gfx1151 KFD kernel builder with SHA-256 incremental cache.

Splits all 219 kernels into 38 balanced per-family .c translation units,
precompiles the shared prelude header (kfd_prelude.pch), compiles only modified
shards in parallel across all CPU threads, and links into kfd_kernels.hsaco.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path

_KERNELS_DIR = Path(__file__).resolve().parent
if str(_KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(_KERNELS_DIR))

import generate as kgen

CLANG_COMPILE_FLAGS = [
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

CLANG_LINK_FLAGS = [
    "-target", "amdgcn-amd-amdhsa",
    "-mcpu=gfx1151",
    "-nostdlib",
]

# Kernels that spill at -O3 with upstream clang: compiled alone, with these extra flags.
UPSTREAM_KERNEL_FLAGS = {
    "k_moe_down_wsum_m4_q4_k": ["-O1"],
}

# Upstream clang wants unsigned vectors in the raw_buffer builtins, and loader_uninitialized
# on static LDS variables. Not applied with AMD's clang.
UPSTREAM_CLANG_COMPAT = """
typedef int kfdc_i2 __attribute__((ext_vector_type(2)));
typedef int kfdc_i4 __attribute__((ext_vector_type(4)));
typedef unsigned kfdc_u2 __attribute__((ext_vector_type(2)));
typedef unsigned kfdc_u4 __attribute__((ext_vector_type(4)));
#define __builtin_amdgcn_raw_buffer_load_b64(r,o,s,f) ((kfdc_i2)__builtin_amdgcn_raw_buffer_load_b64(r,o,s,f))
#define __builtin_amdgcn_raw_buffer_load_b128(r,o,s,f) ((kfdc_i4)__builtin_amdgcn_raw_buffer_load_b128(r,o,s,f))
#define __builtin_amdgcn_raw_buffer_store_b64(v,r,o,s,f) __builtin_amdgcn_raw_buffer_store_b64((kfdc_u2)(v),r,o,s,f)
#define __builtin_amdgcn_raw_buffer_store_b128(v,r,o,s,f) __builtin_amdgcn_raw_buffer_store_b128((kfdc_u4)(v),r,o,s,f)
"""
_LDS_STATIC_RE = re.compile(r"__attribute__\(\(address_space\(3\)((?:, aligned\(\d+\))?)\)\)(\s+static\b)")


def _is_upstream_clang(clang: str) -> tuple[bool, str]:
    v = subprocess.run([clang, "--version"], stdout=subprocess.PIPE, text=True, check=True).stdout
    return ("AMD clang" not in v and "roc-" not in v), v.strip()


def _lds_uninitialized(text: str) -> str:
    return _LDS_STATIC_RE.sub(r"__attribute__((address_space(3), loader_uninitialized\1))\2", text)


_KERNEL_NAME_RE = re.compile(r"\bvoid\s+(k_[A-Za-z0-9_]+)\s*\(")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_if_changed(path: Path, content: str) -> bool:
    if path.exists():
        try:
            if path.read_text("utf-8") == content:
                return False
        except OSError:
            pass
    path.write_text(content, encoding="utf-8")
    return True


def _run_cmd(cmd: list[str]) -> tuple[float, str]:
    t0 = time.monotonic()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout}")
    return dt, p.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description="Build gfx1151 KFD HSACO using parallel sharded compilation.")
    ap.add_argument("--clang", required=True, help="Path to AMDGPU clang executable")
    ap.add_argument("--out-hsaco", required=True, help="Output HSACO path")
    ap.add_argument("--shard-dir", required=True, help="Directory for generated shards, headers, and .o cache")
    ap.add_argument("--jobs", type=int, default=0, help="Parallel compile workers (0 = os.cpu_count())")
    ap.add_argument("--no-pch", action="store_true", help="Disable precompiled header for kfd_prelude.h")
    ap.add_argument("--verbose", action="store_true", help="Print per-shard timing breakdown")
    args = ap.parse_args()

    t_all = time.monotonic()
    jobs = args.jobs if args.jobs > 0 else (os.cpu_count() or 8)
    clang = args.clang
    out_hsaco = Path(args.out_hsaco).resolve()
    shard_dir = Path(args.shard_dir).resolve()
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_hsaco.parent.mkdir(parents=True, exist_ok=True)

    # 1) Generate prelude header + per-family headers + balanced .c shards
    t_gen0 = time.monotonic()
    upstream, clang_version = _is_upstream_clang(clang)
    fix = _lds_uninitialized if upstream else (lambda text: text)
    prelude_text = fix((UPSTREAM_CLANG_COMPAT if upstream else "") + kgen.build_prelude_text())
    prelude_h = shard_dir / "kfd_prelude.h"
    _write_if_changed(prelude_h, prelude_text)
    prelude_hash = _sha256(prelude_text)

    flags_sig = _sha256(
        clang + "\0" + clang_version + "\0" + "\0".join(CLANG_COMPILE_FLAGS) + ("\0nopch" if args.no_pch else "\0pch")
    )

    shared_chunks: dict[str, list[str]] = {tag: [] for tag in kgen.SHARED_HELPER_EMITTERS.values()}
    family_helpers: dict[str, list[str]] = {}
    family_buckets: dict[str, list[list[str]]] = {}
    family_shared_deps: dict[str, list[str]] = {}

    for fam_name, n_shards, shared_deps, emitters in kgen.FAMILY_SPECS:
        fam_h: list[str] = []
        buckets: list[list[str]] = [[] for _ in range(n_shards)]
        family_shared_deps[fam_name] = list(shared_deps)
        for fn in emitters:
            res = fn()
            parts = [res] if isinstance(res, str) else list(res)
            shared_tag = kgen.SHARED_HELPER_EMITTERS.get(fn.__name__)
            for p in parts:
                if "amdgpu_kernel" not in p:
                    if shared_tag is not None:
                        shared_chunks[shared_tag].append(p)
                    else:
                        fam_h.append(p)
                else:
                    if n_shards == 1:
                        buckets[0].append(p)
                    else:
                        m = _KERNEL_NAME_RE.search(p)
                        key = m.group(1) if m else p[:128]
                        bidx = zlib.crc32(key.encode("utf-8")) % n_shards
                        buckets[bidx].append(p)
        family_helpers[fam_name] = fam_h
        family_buckets[fam_name] = buckets

    # Write shared helper headers (h_shared_<tag>.h)
    shared_hashes: dict[str, str] = {}
    expected_files: set[str] = {"kfd_prelude.h", "kfd_prelude.pch", "kfd_prelude.pch.sha256"}
    for tag, chunks in shared_chunks.items():
        text = fix("".join(chunks))
        hname = f"h_shared_{tag}.h"
        expected_files.add(hname)
        _write_if_changed(shard_dir / hname, text)
        shared_hashes[tag] = _sha256(text)

    # Write per-family headers and shard .c files
    shards: list[tuple[str, Path, Path, Path, str]] = []  # (name, c_path, o_path, hash_path, eff_hash)
    extra_flags: dict[str, list[str]] = {}  # shard name -> flags added after CLANG_COMPILE_FLAGS
    for fam_name, n_shards, shared_deps, _ in kgen.FAMILY_SPECS:
        fam_h_text = fix("".join(family_helpers[fam_name]))
        fam_h_name = f"h_fam_{fam_name}.h"
        expected_files.add(fam_h_name)
        _write_if_changed(shard_dir / fam_h_name, fam_h_text)
        fam_h_hash = _sha256(fam_h_text)

        inc_lines = [
            "#pragma clang fp contract(fast)",
            "#pragma clang fp reciprocal(on)",
        ]
        dep_hash_parts = [flags_sig, prelude_hash, fam_h_hash]
        for tag in shared_deps:
            inc_lines.append(f'#include "h_shared_{tag}.h"')
            dep_hash_parts.append(shared_hashes[tag])
        if fam_h_text:
            inc_lines.append(f'#include "{fam_h_name}"')
        inc_prefix = "\n".join(inc_lines) + "\n"

        units: list[tuple[str, list[str], list[str]]] = []  # (shard name, chunks, extra flags)
        for bidx, chunks in enumerate(family_buckets[fam_name]):
            sname = f"shard_{fam_name}_{bidx:02d}"
            rest = []
            for p in chunks:
                m = _KERNEL_NAME_RE.search(p)
                fl = UPSTREAM_KERNEL_FLAGS.get(m.group(1)) if upstream and m else None
                if fl:
                    units.append((f"{sname}_{m.group(1)}", [p], fl))
                else:
                    rest.append(p)
            units.append((sname, rest, []))

        for sname, chunks, fl in units:
            if not chunks:
                continue
            extra_flags[sname] = fl
            c_name = f"{sname}.c"
            o_name = f"{sname}.o"
            h_name = f"{sname}.sha256"
            expected_files.update((c_name, o_name, h_name))

            c_text = fix(inc_prefix + "".join(chunks))
            c_path = shard_dir / c_name
            o_path = shard_dir / o_name
            hash_path = shard_dir / h_name
            _write_if_changed(c_path, c_text)
            eff_hash = _sha256("\0".join(dep_hash_parts + fl) + "\0" + _sha256(c_text))
            shards.append((sname, c_path, o_path, hash_path, eff_hash))

    # Clean stale shard artifacts (e.g. if a shard count decreased)
    link_hash_path = shard_dir / "kfd_kernels.link.sha256"
    expected_files.add(link_hash_path.name)
    for p in shard_dir.iterdir():
        if p.name not in expected_files and p.is_file():
            try:
                p.unlink()
            except OSError:
                pass
    t_gen = time.monotonic() - t_gen0

    # 2) Build or reuse kfd_prelude.pch
    t_pch = 0.0
    pch_path = shard_dir / "kfd_prelude.pch"
    pch_hash_path = shard_dir / "kfd_prelude.pch.sha256"
    use_pch = not args.no_pch
    if use_pch:
        pch_sig = _sha256(flags_sig + "\0" + prelude_hash)
        cur_pch_sig = pch_hash_path.read_text("utf-8").strip() if pch_hash_path.exists() else ""
        if not pch_path.exists() or cur_pch_sig != pch_sig:
            t_pch0 = time.monotonic()
            tmp_pch = shard_dir / "kfd_prelude.pch.tmp"
            cmd = [clang, *CLANG_COMPILE_FLAGS, "-x", "c-header", str(prelude_h), "-o", str(tmp_pch)]
            _, out = _run_cmd(cmd)
            if out.strip():
                sys.stderr.write(out)
            tmp_pch.replace(pch_path)
            pch_hash_path.write_text(pch_sig + "\n", encoding="utf-8")
            t_pch = time.monotonic() - t_pch0

    # 3) Compile only dirty shards in parallel
    dirty: list[tuple[str, Path, Path, Path, str]] = []
    for item in shards:
        sname, c_path, o_path, hash_path, eff_hash = item
        cur_h = hash_path.read_text("utf-8").strip() if hash_path.exists() else ""
        if not o_path.exists() or cur_h != eff_hash:
            dirty.append(item)

    def _compile_one(item: tuple[str, Path, Path, Path, str]) -> tuple[str, float, str]:
        sname, c_path, o_path, hash_path, eff_hash = item
        tmp_o = shard_dir / f"{sname}.o.tmp"
        # the precompiled header does not fit other flags
        inc_opt = ["-include-pch", str(pch_path)] if use_pch and not extra_flags[sname] else ["-include", str(prelude_h)]
        cmd = [
            clang,
            *CLANG_COMPILE_FLAGS,
            *extra_flags[sname],
            "-I", str(shard_dir),
            *inc_opt,
            "-c", "-x", "c", str(c_path),
            "-o", str(tmp_o),
        ]
        dt, out = _run_cmd(cmd)
        tmp_o.replace(o_path)
        hash_path.write_text(eff_hash + "\n", encoding="utf-8")
        return sname, dt, out

    t_cmp0 = time.monotonic()
    timings: list[tuple[float, str]] = []
    if dirty:
        workers = min(jobs, len(dirty))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_compile_one, it) for it in dirty]
            for fut in concurrent.futures.as_completed(futs):
                sname, dt, out = fut.result()
                timings.append((dt, sname))
                if out.strip():
                    sys.stderr.write(out)
    t_cmp = time.monotonic() - t_cmp0

    # 4) Link all .o shards into final HSACO if any shard, link flag, or shard list changed
    o_files = [str(o_path) for _, _, o_path, _, _ in shards]
    link_sig = _sha256(
        "\0".join([clang_version, *CLANG_LINK_FLAGS, *(f"{sname}:{eff_hash}" for sname, _, _, _, eff_hash in shards)])
    )
    cur_link_sig = link_hash_path.read_text("utf-8").strip() if link_hash_path.exists() else ""
    need_link = bool(dirty) or (not out_hsaco.exists()) or (cur_link_sig != link_sig)
    if not need_link:
        hsaco_mtime = out_hsaco.stat().st_mtime
        if any(o_path.stat().st_mtime > hsaco_mtime for _, _, o_path, _, _ in shards):
            need_link = True

    t_link = 0.0
    if need_link:
        tmp_hsaco = out_hsaco.with_suffix(".hsaco.tmp")
        cmd = [clang, *CLANG_LINK_FLAGS, *o_files, "-o", str(tmp_hsaco)]
        t_link, out = _run_cmd(cmd)
        if out.strip():
            sys.stderr.write(out)
        tmp_hsaco.replace(out_hsaco)
        link_hash_path.write_text(link_sig + "\n", encoding="utf-8")

    t_total = time.monotonic() - t_all
    slow_str = ""
    if timings:
        timings.sort(reverse=True)
        slow_dt, slow_nm = timings[0]
        slow_str = f" (slowest: {slow_nm} {slow_dt:.2f}s)"
    print(
        f"[kfd-kernels] {len(shards)} shards: {len(dirty)} compiled, {len(shards) - len(dirty)} cached"
        f"{slow_str} | gen={t_gen:.2f}s pch={t_pch:.2f}s cmp={t_cmp:.2f}s link={t_link:.2f}s | total={t_total:.2f}s",
        flush=True,
    )
    if args.verbose and timings:
        print("  Top 10 slowest shards:", flush=True)
        for dt, nm in timings[:10]:
            print(f"    {nm:24s} {dt:5.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
