#!/usr/bin/env python3
"""cmp_taps.py REF.tap TEST.tap [REF.logits TEST.logits] - compare two engines' decode windows row by row.

REF/TEST.tap are STRATA_TAP_FILE dumps ({'STAP', 1, n_embd, n_taps} + n_taps layer ids, then per window row
{int32 position, int32 input token} + n_taps x n_embd floats).  Rows are paired in file order; a row whose position
or input token differs between the two runs is flagged (the runs have already parted there).  With the
STRATA_LOGITS_DUMP files, each window's per-row argmax and the logits' relative error are printed too.
"""
import sys

import numpy as np


def taps(path):
    with open(path, "rb") as f:
        magic, ver, n, nt = np.frombuffer(f.read(16), dtype=np.int32)
        layers = np.frombuffer(f.read(4 * nt), dtype=np.int32).tolist()
        rows = []
        while True:
            h = f.read(8)
            if len(h) < 8:
                break
            pos, tok = np.frombuffer(h, dtype=np.int32)
            x = np.frombuffer(f.read(4 * nt * n), dtype=np.float32).reshape(nt, n)
            rows.append((int(pos), int(tok), x))
    return layers, rows


def logits(path):
    out = []
    with open(path, "rb") as f:
        while True:
            h = f.read(24)
            if len(h) < 24:
                break
            magic, T, V, rec = np.frombuffer(h[:16], dtype=np.int32)
            pos = int(np.frombuffer(h[16:], dtype=np.int64)[0])
            x = np.frombuffer(f.read(4 * T * V), dtype=np.float32).reshape(T, V)
            out.append((pos, x))
    return out


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))


la, ra = taps(sys.argv[1])
lb, rb = taps(sys.argv[2])
assert la == lb, (la, lb)
print("layers", la)
for i, ((pa, ta, xa), (pb, tb, xb)) in enumerate(zip(ra, rb)):
    flag = "" if (pa, ta) == (pb, tb) else f"   PARTED: test pos {pb} tok {tb}"
    errs = " ".join(f"{rel(xa[k], xb[k]):.1e}" for k in range(len(la)))
    print(f"row {i:2d} pos {pa} tok {ta:6d}: {errs}{flag}")
if len(sys.argv) > 4:
    ga, gb = logits(sys.argv[3]), logits(sys.argv[4])
    for w, ((pa, xa), (pb, xb)) in enumerate(zip(ga, gb)):
        if xa.shape != xb.shape:
            print(f"window {w}: shape {xa.shape} vs {xb.shape}")
            continue
        for t in range(xa.shape[0]):
            print(f"window {w} pos {pa}+{t}: argmax ref {int(xa[t].argmax())} test {int(xb[t].argmax())}  rel {rel(xa[t], xb[t]):.2e}")
