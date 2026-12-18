"""2D RFA training data for the Bhutta et al. (2024) surrogate, Phase 1 (one region).
Finite differences in Python (the paper used FEM).
ASSUMED (not stated in the paper): 6 x 6 cm domain; needle = 1 cm vertical electrode from the top centre;
22 V; top edge insulated, other edges 0 V and 37 C; the lists of parameter values below."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve, splu

N, W, V0, dt = 101, 0.06, 22.0, 5.0
h = W / (N - 1)
rho, cp, rho_b, cp_b = 1060.0, 3600.0, 1000.0, 4180.0
times = 121                                   # 0..600 s every 5 s

yy, xx = np.mgrid[0:N, 0:N] * h               # row 0 is the top edge
needle = (np.abs(xx - W / 2) < h / 2) & (yy <= 0.01 + 1e-9)
edge = np.zeros((N, N), bool); edge[-1, :] = edge[:, 0] = edge[:, -1] = True

def laplacian():                              # five-point, zero-flux at the boundary
    d = sp.diags([1, -2, 1], [-1, 0, 1], (N, N)).tolil()
    d[0, 0] = d[-1, -1] = -1
    d = d.tocsr()
    I = sp.identity(N)
    return (sp.kron(d, I) + sp.kron(I, d)).tocsr() / h**2

Lap = laplacian()
fixed = (needle | edge).ravel()
value = np.where(needle, V0, 0.0).ravel()
free = ~fixed
V = value.copy()
V[free] = spsolve((-Lap[free][:, free]).tocsc(), Lap[free][:, fixed] @ value[fixed])
gy, gx = np.gradient(V.reshape(N, N), h)
grad2 = (gx**2 + gy**2).ravel()

def simulate(sig, k, wb, sub=5):
    """Temperature (C) at every 5 s, shape (121, 101, 101)."""
    step = dt / sub
    fx = (edge).ravel()
    fr = ~fx
    A = sp.identity(N * N) * (rho * cp / step + rho_b * cp_b * wb) - k * Lap
    Aff = splu(A[fr][:, fr].tocsc())
    bfix = A[fr][:, fx] @ np.full(fx.sum(), 37.0)
    T = np.full(N * N, 37.0)
    out = [T.copy()]
    src = sig * grad2 + rho_b * cp_b * wb * 37.0
    for _ in range(times - 1):
        for _ in range(sub):
            T[fr] = Aff.solve(rho * cp / step * T[fr] + src[fr] - bfix)
        out.append(T.copy())
    return np.array(out, dtype=np.float32).reshape(times, N, N)

# (sigma, k, perfusion); codes are the 1, 2, 3... encoding described in the paper
SIG, K, WB = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [0.3, 0.5, 0.7], [0.003, 0.0064, 0.010]
def codes(sig, k, wb):
    return (round(sig * 10) - 1, K.index(k) + 1, WB.index(wb) + 1)

TRAIN = [(s, 0.5, 0.0064) for s in (0.2, 0.3, 0.5, 0.6)] + \
        [(0.3, k, 0.0064) for k in (0.3, 0.7)] + [(0.3, 0.5, w) for w in (0.003, 0.010)]
TEST = {"medium_heat_sigma0.4": (0.4, 0.5, 0.0064), "high_heat_sigma0.7": (0.7, 0.5, 0.0064)}

if __name__ == "__main__":
    import time
    out = {}
    for i, p in enumerate(TRAIN):
        out[f"train{i}"] = simulate(*p)
        print("train", p, "max T", round(float(out[f'train{i}'].max()), 1), flush=True)
    t0 = time.time()
    for name, p in TEST.items():
        out[name] = simulate(*p)
        print(name, "max T", round(float(out[name].max()), 1), flush=True)
    print("seconds per reference simulation:", round((time.time() - t0) / 2, 1))
    np.savez_compressed("data.npz", **out)
