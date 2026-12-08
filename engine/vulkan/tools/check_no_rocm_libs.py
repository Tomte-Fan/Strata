#!/usr/bin/env python3
"""engine/vulkan/tools/check_no_rocm_libs.py - the cheapest check: nothing shipped touches ROCm.

The Vulkan backend exists so a Strata host can run on a machine with no ROCm install and no /dev/kfd
access.  This gate reads each shipped binary's dynamic section (readelf -d, objdump -p as
fallback - static inspection, nothing is executed) and FAILS if

  * any DT_NEEDED entry names a ROCm userspace library (libroc*, libhsa*, libamdhip*, libhip*, librocr,
    anything mentioning kfd), or
  * DT_RPATH / DT_RUNPATH points into a ROCm install.

A missing readelf/objdump is a gate FAILURE, not a pass: a check that silently skips is not a check.
"not found" dependencies (a dev box without the system loader path) are reported and do NOT fail this
gate - it asks "is ROCm named", not "does every library resolve".

Usage: check_no_rocm_libs.py FILE [FILE...]      (exit 0 = clean, 1 = ROCm named or gate could not run)
"""
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN = re.compile(r"(?i)\b(lib)?(roc|hsa|amdhip|hip|rocr|kfd)")


def dynamic_entries(path: Path):
    """(needed, rpath) from readelf -d, falling back to objdump -p; None when neither tool exists."""
    for tool, args in (("readelf", ["-d"]), ("objdump", ["-p"])):
        try:
            p = subprocess.run([tool, *args, str(path)], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if p.returncode != 0 and not p.stdout:
            continue
        needed, rpath = [], []
        for line in p.stdout.splitlines():
            for m in re.finditer(r"\((NEEDED|RPATH|RUNPATH)\)\s+.*?:?\s*(\S+)", line):
                (needed if m.group(1) == "NEEDED" else rpath).append(m.group(2))
        return needed, rpath
    return None


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    bad = 0
    for arg in sys.argv[1:]:
        path = Path(arg)
        if not path.is_file():
            print(f"no_kfd_libs: MISSING file: {path}")
            bad += 1
            continue
        if path.read_bytes()[:4] != b"\x7fELF":
            print(f"no_kfd_libs: not an ELF binary: {path}")
            bad += 1
            continue
        got = dynamic_entries(path)
        if got is None:
            print("no_kfd_libs: neither readelf nor objdump exists - the gate cannot run (install binutils)")
            return 1
        needed, rpath = got
        hits = [n for n in needed if FORBIDDEN.search(n)] + [r for r in rpath if "rocm" in r.lower() or "hip" in r.lower()]
        if hits:
            print(f"no_kfd_libs: {path.name} NAMES ROCm:")
            for h in hits:
                print(f"  {h}")
            bad += 1
        else:
            print(f"no_kfd_libs: {path.name} clean ({len(needed)} NEEDED entries, none ROCm)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
