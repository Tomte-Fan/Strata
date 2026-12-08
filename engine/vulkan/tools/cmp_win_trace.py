#!/usr/bin/env python3
"""cmp_win_trace.py REF_DIR TEST_DIR - compare two engines' STRATA_WIN_TRACE dumps row by row.

Files are p<pos0>_T<T>_L<layer>_<tag>.bin = {int64 count} + count float32 (T rows).  Printed in window order, then
layer, then the order the window computes the buffers; each row's relative L2 error against the reference.
"""
import os
import re
import sys

import numpy as np

ORDER = ["xm", "gdn_qkv", "gdn_hbuf", "gdn_gate", "gdn_beta", "gdn_z", "gdn_y", "gdn_bo",
         "moe_xm", "moe_logits", "moe_ids", "moe_w", "moe_shared", "moe_parts", "moe_out"]


def load(path):
    with open(path, "rb") as f:
        n = int(np.frombuffer(f.read(8), dtype=np.int64)[0])
        return np.frombuffer(f.read(4 * n), dtype=np.float32)


def key(name):
    m = re.match(r"p(\d+)_T(\d+)_L(\d+)_(.*)\.bin", name)
    tag = m.group(4)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), ORDER.index(tag) if tag in ORDER else len(ORDER), tag)


ref, test = sys.argv[1], sys.argv[2]
for nm in sorted(set(os.listdir(ref)) & set(os.listdir(test)), key=key):
    T = key(nm)[1]
    a, b = load(os.path.join(ref, nm)).reshape(T, -1), load(os.path.join(test, nm)).reshape(T, -1)
    if "_ids" in nm:   # int32 expert ids: the set each row routes to
        ia, ib = a.view(np.int32), b.view(np.int32)
        print(f"{nm:28s} " + " ".join(f"row{t} same {len(set(ia[t]) & set(ib[t]))}/{ia.shape[1]} ref {sorted(ia[t].tolist())} test {sorted(ib[t].tolist())}" for t in range(T)))
        continue
    rows = " ".join(f"row{t} {np.linalg.norm(a[t] - b[t]) / max(np.linalg.norm(a[t]), 1e-30):.1e}" for t in range(T))
    print(f"{nm:28s} {rows}")
