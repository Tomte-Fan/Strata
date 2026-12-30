"""cmp_moe.py A_PREFIX B_PREFIX - compare per-layer MoE input dumps (<prefix>.L<l>) of two engines."""
import sys, os
import numpy as np

def load(p):
    with open(p, "rb") as f:
        T, N, K = np.frombuffer(f.read(24), dtype=np.int64)
        x = np.frombuffer(f.read(4 * T * N), dtype=np.float32).reshape(T, N)
        ids = np.frombuffer(f.read(4 * T * K), dtype=np.int32).reshape(T, K)
    return x, ids

a, b = sys.argv[1], sys.argv[2]
for l in range(200):
    pa, pb = f"{a}.L{l}", f"{b}.L{l}"
    if not (os.path.exists(pa) and os.path.exists(pb)):
        break
    xa, ia = load(pa)
    xb, ib = load(pb)
    if xa.shape != xb.shape:
        print(f"L{l}: shape {xa.shape} vs {xb.shape}"); continue
    rel = np.linalg.norm(xa - xb, axis=1) / np.maximum(np.linalg.norm(xa, axis=1), 1e-30)
    cos = np.sum(xa * xb, axis=1) / np.maximum(np.linalg.norm(xa, axis=1) * np.linalg.norm(xb, axis=1), 1e-30)
    same = np.mean([len(set(ia[t]) & set(ib[t])) / ia.shape[1] for t in range(ia.shape[0])])
    nan = int(np.isnan(xb).sum())
    print(f"L{l:2d}: rel L2 max {rel.max():.3e} mean {rel.mean():.3e}  cos min {cos.min():.6f}  worst pos {int(rel.argmax())}"
          f"  experts shared {same:.2f}  nan(B) {nan}")
