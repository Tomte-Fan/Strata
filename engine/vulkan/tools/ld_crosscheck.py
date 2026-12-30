#!/usr/bin/env python3
"""engine/vulkan/tools/ld_crosscheck.py - prove the committed stub set covers exactly ld's demand list.

Dev-time (and CI-time, with a kept link.log) check behind the stub layer: the snapshot committed under
src/engine/stubs_*.inc must contain a stub for EVERY symbol GNU ld reported undefined for the `strata`
link (missing -> the binary will not link), and should contain none that the link no longer demands
(extra -> a seam got ported and its stale stub should go, before it collides with the real definition).

    ninja -C build-vulkan strata 2> link.log        # the failing link (a succeeding link means: no demands)
    python3 engine/vulkan/tools/ld_crosscheck.py --link-log link.log --src-dir engine/vulkan

A link.log of a SUCCESSFUL link demands nothing: the check then only reports extras.  Exit 0 when the
sets agree, 1 otherwise.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_stubs import parse_demands, parse_committed, LEGAL_IDENT_RE  # the same parser, one source of truth


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--link-log", required=True, type=Path)
    ap.add_argument("--src-dir", required=True, type=Path)
    args = ap.parse_args()

    demands = {n for n in parse_demands(args.link_log) if n.startswith("_Z") and LEGAL_IDENT_RE.match(n)}
    committed = set(parse_committed(args.src_dir))

    missing = sorted(demands - committed)
    extra = sorted(committed - demands)
    for m in missing:
        print(f"ld_crosscheck: MISSING stub (ld demanded it): {m}")
    for x in extra:
        print(f"ld_crosscheck: extra stub (not demanded by this link): {x}")
    if missing or extra:
        print(f"ld_crosscheck: {len(missing)} missing, {len(extra)} extra")
        return 1
    print(f"ld_crosscheck: stub set matches the link ({len(committed)} stubs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
