"""Two-region 2D RFA data (tumour semicircle + normal tissue) for the Bhutta et al. (2024) Phase 2 test.
Finite differences in Python. ASSUMED (not in the paper): 6 x 6 cm domain; tumour = semicircle of 1.5 cm radius at the
top centre; 1 cm needle from the top centre; 22 V; sigma 0.3 (tissue) and 0.4 (tumour); parameter levels below;
medium = 0.5 W/mK and 0.0064 1/s; low/high as in data.py."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

N, W, V0, dt, times = 101, 0.06, 22.0, 5.0, 121
h = W / (N - 1)
rho, cp, rho_b, cp_b = 1060.0, 3600.0, 1000.0, 4180.0
yy, xx = np.mgrid[0:N, 0:N] * h
tumour = (xx - W / 2)**2 + yy**2 <= 0.015**2
needle = (np.abs(xx - W / 2) < h / 2) & (yy <= 0.01 + 1e-9)
edge = np.zeros((N, N), bool); edge[-1, :] = edge[:, 0] = edge[:, -1] = True
SIG_TIS, SIG_TUM = 0.3, 0.4
K, WB = [0.3, 0.5, 0.7], [0.003, 0.0064, 0.010]

def operator(c):
    """Matrix of -div(c grad .) with harmonic-mean face values, top edge insulated."""
    idx = np.arange(N * N).reshape(N, N)
    rows, cols, vals = [], [], []
    for a, b in ((idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :])):
        a, b = a.ravel(), b.ravel()
        f = 2 * c.ravel()[a] * c.ravel()[b] / (c.ravel()[a] + c.ravel()[b]) / h**2
        rows += [a, b, a, b]; cols += [a, b, b, a]; vals += [f, f, -f, -f]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N * N, N * N))

def simulate(ktis, ktum, wtis, wtum, sub=5):
    sig = np.where(tumour, SIG_TUM, SIG_TIS)
    k = np.where(tumour, ktum, ktis)
    wb = np.where(tumour, wtum, wtis).ravel()
    fixed = (needle | edge).ravel(); free = ~fixed
    A = operator(sig)
    value = np.where(needle, V0, 0.0).ravel()
    V = value.copy()
    V[free] = sp.linalg.spsolve(A[free][:, free].tocsc(), -A[free][:, fixed] @ value[fixed])
    gy, gx = np.gradient(V.reshape(N, N), h)
    q = (sig * (gx**2 + gy**2)).ravel()
    step = dt / sub
    fx = edge.ravel(); fr = ~fx
    A = sp.diags(rho * cp / step + rho_b * cp_b * wb) + operator(k)
    lu = splu(A[fr][:, fr].tocsc())
    bfix = A[fr][:, fx] @ np.full(fx.sum(), 37.0)
    src = q + rho_b * cp_b * wb * 37.0
    T = np.full(N * N, 37.0); out = [T.copy()]
    for _ in range(times - 1):
        for _ in range(sub):
            T[fr] = lu.solve(rho * cp / step * T[fr] + src[fr] - bfix)
        out.append(T.copy())
    return np.array(out, dtype=np.float32).reshape(times, N, N)

M = (0.5, 0.5, 0.0064, 0.0064)      # (k tissue, k tumour, w tissue, w tumour), all medium
TRAIN = [(0.3, 0.5, 0.0064, 0.0064), (0.7, 0.5, 0.0064, 0.0064),
         (0.5, 0.3, 0.0064, 0.0064), (0.5, 0.7, 0.0064, 0.0064),
         (0.5, 0.5, 0.003, 0.0064), (0.5, 0.5, 0.010, 0.0064),
         (0.5, 0.5, 0.0064, 0.003), (0.5, 0.5, 0.0064, 0.010)]
TEST = {"medium_k_and_w": M, "mixed_unseen": (0.3, 0.7, 0.010, 0.003)}

def code_maps(p):
    """Per-pixel codes (k, perfusion, sigma), the 1, 2, 3 encoding of the paper, as a (1, 3, 101, 101) array."""
    ktis, ktum, wtis, wtum = p
    kc = np.where(tumour, K.index(ktum) + 1, K.index(ktis) + 1)
    wc = np.where(tumour, WB.index(wtum) + 1, WB.index(wtis) + 1)
    sc = np.where(tumour, 2, 1)
    return np.stack([kc, wc, sc]).astype(np.float32)[None]

if __name__ == "__main__":
    out = {}
    for i, p in enumerate(TRAIN):
        out[f"train{i}"] = simulate(*p); print("train", p, "max T", round(float(out[f"train{i}"].max()), 1), flush=True)
    for name, p in TEST.items():
        out[name] = simulate(*p); print(name, p, "max T", round(float(out[name].max()), 1), flush=True)
    np.savez_compressed("data2.npz", **out)
