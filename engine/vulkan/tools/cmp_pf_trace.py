#!/usr/bin/env python3
"""cmp_pf_trace.py REF_DIR TEST_DIR [WIDTH] - compare two engines' STRATA_PF_TRACE dumps point by point.

Each file is {int64 count} + count float32.  Points are listed in the order the prompt reaches them (embedding, then
per layer and half: R_in, mixed).  For each: relative L2 error, cosine, and (with WIDTH, the row length - n_embd for
emb/mixed, n_embd*hc for R) the first row whose relative error passes 1e-2.  The first point that parts is where
the bisect goes next.
"""
import os
import re
import sys

import numpy as np


def load(path):
    with open(path, "rb") as f:
        n = int(np.frombuffer(f.read(8), dtype=np.int64)[0])
        return np.frombuffer(f.read(4 * n), dtype=np.float32)


def order(name):
    m = re.match(r"L(\d+)h(\d)_(.*)\.bin", name)
    if not m:
        return (-1, 0, 0, name)
    stages = ["R_in", "mixed", "gdn_qkv", "gdn_z", "gdn_ab", "gdn_gate", "gdn_beta", "gdn_hbuf", "gdn_y", "gdn_bo"]
    stage = stages.index(m.group(3)) if m.group(3) in stages else len(stages)
    return (int(m.group(1)), int(m.group(2)), stage, name)


def main():
    ref, test = sys.argv[1], sys.argv[2]
    names = sorted(set(os.listdir(ref)) & set(os.listdir(test)), key=order)
    for nm in names:
        a, b = load(os.path.join(ref, nm)), load(os.path.join(test, nm))
        if a.shape != b.shape:
            print(f"{nm:28s} size {a.size} vs {b.size}")
            continue
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        rel = np.linalg.norm(a - b) / max(na, 1e-30)
        cos = float(a @ b) / max(na * nb, 1e-30)
        width = 0
        if nm.endswith("_R_in.bin") or nm == "R_broadcast.bin":
            width = 4 * 2560
        elif nm.endswith("_mixed.bin") or nm.endswith("_bo.bin") or nm == "emb.bin":
            width = 2560
        rows = ""
        if width and a.size % width == 0:
            ra, rb = a.reshape(-1, width), b.reshape(-1, width)
            rr = np.linalg.norm(ra - rb, axis=1) / np.maximum(np.linalg.norm(ra, axis=1), 1e-30)
            bad = np.nonzero(rr > 1e-2)[0]
            zero = np.nonzero(np.linalg.norm(rb, axis=1) == 0)[0]
            rows = f"  rows {ra.shape[0]}: first bad {bad[0] if bad.size else '-'}, zero rows in test {zero.tolist()[:8]}"
        print(f"{nm:28s} rel {rel:.3e}  cos {cos:+.6f}  |ref| {na:.3e} |test| {nb:.3e}  nan {int(np.isnan(b).sum())}{rows}")


if __name__ == "__main__":
    main()
