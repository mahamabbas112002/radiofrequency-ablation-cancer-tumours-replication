"""3D RFA reference data for a reduced reproduction of Fezovich, Liao and Ooi (ISBI 2026).
Own finite-difference solver (the paper used FEM in DOLFINx on a 5 mm mesh, resampled to 41^3).
From the paper: 0.12 m cube liver, spherical tumour r = 0.03 m, straight internally cooled probe along +z
(diameter 1.8 mm, 0.05 m shaft, 0.02 m tip), 0-600 s every 5 s, quasi-static electric problem + Pennes bioheat with
sigma(T), k(T) and phase change smoothed over 99-100 C, probe-tip Robin cooling, T = 37 C and 0 V on the outer faces,
50 Sobol-sampled parameter sets over liver/tumour electrical conductivity, thermal conductivity and perfusion.
ASSUMED (not in the paper): grid 41^3 with 3 mm spacing used for the solve itself, tumour centred in the block, probe tip
centred on the tumour, applied voltage V_APP, parameter ranges, k(T) slope, cooling coefficient 5646 W/m2K at 2 C.
Usage: python data3d.py test | gen <first> <last>"""
import sys, os, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from scipy.stats import qmc

N, W = 41, 0.12
h = W / (N - 1)
V_APP = float(os.environ.get("V_APP", 20.0))
rho, cp, rcv, rho_b, cp_b = 1060.0, 3600.0, 6e5, 1000.0, 4180.0
latent = 1000 * 2.26e6 * 0.71
H_COOL, T_COOL, D_PROBE = 5646.0, 2.0, 1.8e-3
DT, STEPS, EVERY = 2.5, 240, 2                         # 2.5 s solver step, saved every 5 s

c = (N - 1) // 2
ii, jj, kk = np.meshgrid(*(np.arange(N),) * 3, indexing="ij")
x, y, z = ii * h, jj * h, kk * h
tumour = ((x - W / 2)**2 + (y - W / 2)**2 + (z - W / 2)**2) <= 0.03**2
on_axis = (ii == c) & (jj == c)
tip = on_axis & (z >= 0.05 - 1e-9) & (z <= 0.07 + 1e-9)
shaft = on_axis & (z > 0.07 + 1e-9)
boundary = (ii == 0) | (ii == N - 1) | (jj == 0) | (jj == N - 1) | (kk == 0) | (kk == N - 1)
removed = shaft
probe_mask = tip | shaft
U = ~boundary & ~removed                                 # unknown temperature nodes
E = U & ~tip                                             # unknown potential nodes
idx = np.arange(N**3).reshape(N, N, N)

ea, eb = [], []
for ax in range(3):
    sa = [slice(None)] * 3; sb = [slice(None)] * 3
    sa[ax] = slice(0, N - 1); sb[ax] = slice(1, N)
    a, b = idx[tuple(sa)].ravel(), idx[tuple(sb)].ravel()
    ra, rb = removed.ravel()[a], removed.ravel()[b]
    bb = boundary.ravel()[a] & boundary.ravel()[b]
    keep = ~ra & ~rb & ~bb
    ea.append(a[keep]); eb.append(b[keep])
ea, eb = np.concatenate(ea), np.concatenate(eb)
Uf, Ef, tipf, bndf = U.ravel(), E.ravel(), tip.ravel(), boundary.ravel()
Ui, Ei = np.where(Uf)[0], np.where(Ef)[0]

def fac(T):
    return np.where(T < 99, np.exp(0.015 * (np.minimum(T, 99) - 37)),
           np.where(T < 100, 2.5345, np.where(T < 105, 2.5345 - 0.50183 * (T - 100), 0.025345)))
c_lo, c_mid = rho * cp, 0.5 * (rho * cp + rcv) + latent
def enthalpy(T): return c_lo * np.minimum(T - 37, 62) + c_mid * np.clip(T - 99, 0, 1) + rcv * np.maximum(T - 100, 0)
def capacity(T): return np.where(T < 99, c_lo, np.where(T < 100, c_mid, rcv))

def laplace(coef):
    g = h * 2 * coef[ea] * coef[eb] / (coef[ea] + coef[eb])
    n = N**3
    A = sp.coo_matrix((np.concatenate([-g, -g, g, g]), (np.concatenate([ea, eb, ea, eb]), np.concatenate([eb, ea, ea, eb]))), shape=(n, n)).tocsr()
    return A, g

def pcg(A, b, x0):
    d = A.diagonal()
    Mi = sp.diags(1 / d)
    try:
        x, info = cg(A, b, x0=x0, rtol=1e-9, M=Mi, maxiter=2000)
    except TypeError:
        x, info = cg(A, b, x0=x0, tol=1e-9, M=Mi, maxiter=2000)
    return x

def simulate(p, V=None, verbose=False):
    """p = (sigma_liver, sigma_tumour, k_liver, k_tumour, perf_liver, perf_tumour). Returns (121, N, N, N) float32."""
    V = V_APP if V is None else V
    s0 = np.where(tumour, p[1], p[0]).ravel(); k0 = np.where(tumour, p[3], p[2]).ravel(); wb = np.where(tumour, p[5], p[4]).ravel()
    T = np.full(N**3, 37.0); phi = np.zeros(N**3); phi[tipf] = V
    vol = h**3
    seg_area = np.pi * D_PROBE * h
    out = [T.copy()]
    for step in range(1, STEPS + 1):
        # electric problem with the previous temperature
        s = s0 * fac(T)
        L, g = laplace(s)
        rhs = -(L[Ei][:, np.where(~Ef)[0]] @ phi[~Ef])
        phi[Ei] = pcg(L[Ei][:, Ei], rhs, phi[Ei])
        pw = g * (phi[ea] - phi[eb])**2
        q = 0.5 * (np.bincount(ea, pw, N**3) + np.bincount(eb, pw, N**3))   # W per node
        # heat problem, secant heat capacity iterations
        kT = k0 * (1 + 0.0025 * (np.minimum(T, 100) - 37))
        Kmat, _ = laplace(kT)
        sink = np.where(tipf, H_COOL * seg_area, 0.0)
        perf = rho_b * cp_b * wb * vol
        H0 = enthalpy(T); Tn = T.copy()
        for it in range(3):
            dT = Tn - T
            Ce = np.where(np.abs(dT) > 1e-6, (enthalpy(Tn) - H0) / np.where(np.abs(dT) > 1e-6, dT, 1), capacity(T))
            Ce = np.maximum(Ce, c_lo)
            diag = Ce * vol / DT + perf + sink
            M = (Kmat + sp.diags(diag)).tocsr()
            b = Ce * vol / DT * T + q + perf * 37.0 + sink * T_COOL
            Tfix = np.where(bndf, 37.0, 0.0)
            b = b - Kmat @ Tfix * 0  # boundary contribution handled below
            Mu = M[Ui][:, Ui]
            Bn = M[Ui][:, np.where(~Uf)[0]]
            Tn_u = pcg(Mu, b[Ui] - Bn @ np.full(Bn.shape[1], 37.0) * 0 - Bn @ np.where(bndf[~Uf], 37.0, 0.0), Tn[Ui])
            Tn = T.copy(); Tn[Ui] = Tn_u; Tn[bndf] = 37.0
        T = Tn
        if step % EVERY == 0: out.append(T.copy())
        if verbose and step % 40 == 0:
            print(f"t={step * DT:5.0f}s maxT={T.max():.1f} P={q.sum():.1f} W", flush=True)
    return np.array(out, dtype=np.float32).reshape(-1, N, N, N)

def sobol_params(n=50):
    lo = np.array([0.15, 0.25, 0.45, 0.40, 0.002, 0.001]); hi = np.array([0.45, 0.75, 0.65, 0.60, 0.010, 0.008])
    s = qmc.Sobol(6, scramble=True, seed=0).random_base2(6)[:n]
    return lo + s * (hi - lo)

if __name__ == "__main__":
    P = sobol_params()
    if sys.argv[1] == "test":
        p = P[0]; print("params", np.round(p, 4), "V", V_APP)
        t0 = time.time(); T = simulate(p, verbose=True)
        r50 = np.sqrt(np.sum((T[-1] >= 50) & ~probe_mask) * h**3 * 3 / (4 * np.pi)) ** (2 / 3) if False else (np.sum((T[-1] >= 50) & ~probe_mask) * h**3 * 3 / (4 * np.pi)) ** (1 / 3)
        print(f"seconds {time.time() - t0:.0f}; 50C-equivalent radius {r50 * 100:.1f} cm; max T {T.max():.1f}")
    else:
        os.makedirs("runs", exist_ok=True)
        for i in range(int(sys.argv[2]), int(sys.argv[3])):
            f = f"runs/run_{i:02d}.npz"
            if os.path.exists(f): continue
            t0 = time.time(); T = simulate(P[i])
            np.savez_compressed(f, T=T, params=P[i], probe=probe_mask, tumour=tumour)
            print(f"run {i} done in {time.time() - t0:.0f}s max T {T.max():.1f}", flush=True)
