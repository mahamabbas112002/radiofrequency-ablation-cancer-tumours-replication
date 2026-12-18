"""2D axisymmetric finite-volume version of the verification case in Ooi et al. (2019), Section 2.7.
Python (not COMSOL). Usage: python rfa2d.py [refinement]  (1 = default grid, 1.5 = finer)
Assumed, not stated in the paper: tissue radius 6 cm, duration 720 s, cooling coefficient 5646 W/m2K,
constant thermal conductivity, water density 1000 kg/m3."""
import sys, json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

ref = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
a, L, R = 0.65e-3, 0.03, 0.06
s0, k, rho, cp, rcv = 0.33, 0.512, 1060.0, 3600.0, 6e5
latent = 1000 * 2.26e6 * 0.71
h_cool, T_cool, T_body = 5646.0, 0.0, 37.0
A_f, E_a, Rg = 7.39e39, 2.5775e5, 8.314

def graded(start, stop, h0, growth, hmax):
    x, h = [start], h0
    while x[-1] < stop - 1e-12:
        x.append(x[-1] + min(h, stop - x[-1]))
        h = min(h * growth, hmax)
    if len(x) > 2 and x[-1] - x[-2] < 0.3 * (x[-2] - x[-3]):
        del x[-2]
    return np.array(x)

h0, g, hmax = 0.15e-3 / ref, 1 + 0.08 / ref, 2.5e-3 / ref
re = np.concatenate([np.linspace(0, a, 3)[:-1], graded(a, R, h0, g, hmax)])
half = graded(0, L / 2, h0 * 2, g, 1.0e-3 / ref)                   # from a probe end towards the middle
inner = np.unique(np.round(np.concatenate([-L / 2 + half, L / 2 - half]), 9))
below = -L / 2 - graded(0, R - L / 2, h0 * 2, g, hmax)[::-1]
above = L / 2 + graded(0, R - L / 2, h0 * 2, g, hmax)
ze = np.unique(np.round(np.concatenate([below, inner, above]), 9))
rc, zc = 0.5 * (re[1:] + re[:-1]), 0.5 * (ze[1:] + ze[:-1])
dr, dz = np.diff(re), np.diff(ze)
nr, nz = len(rc), len(zc)
RR, ZZ = np.meshgrid(rc, zc, indexing="ij")
probe = (RR < a) & (ZZ > -L / 2)                                    # probe and shaft: not tissue
outer = (RR**2 + ZZ**2 > R**2) & ~probe                             # held at 0 V and 37 C
free = ~probe & ~outer
idx = -np.ones((nr, nz), int)
idx[free] = np.arange(free.sum())
n = free.sum()
vol = (np.pi * (re[1:]**2 - re[:-1]**2))[:, None] * dz[None, :]

# faces between neighbouring cells: cells p, q, area, half-distances
P, Q, AR, D1, D2 = [], [], [], [], []
ids = np.arange(nr * nz).reshape(nr, nz)
# radial neighbours
P.append(ids[:-1, :].ravel()); Q.append(ids[1:, :].ravel())
AR.append((2 * np.pi * re[1:-1][:, None] * dz[None, :]).ravel())
D1.append(np.repeat(dr[:-1] / 2, nz)); D2.append(np.repeat(dr[1:] / 2, nz))
# axial neighbours
P.append(ids[:, :-1].ravel()); Q.append(ids[:, 1:].ravel())
AR.append(np.repeat(np.pi * (re[1:]**2 - re[:-1]**2), nz - 1))
D1.append(np.tile(dz[:-1] / 2, nr)); D2.append(np.tile(dz[1:] / 2, nr))
P, Q, AR, D1, D2 = map(np.concatenate, (P, Q, AR, D1, D2))
fp, pr, ot, fr = idx.ravel(), probe.ravel(), outer.ravel(), free.ravel()
zflat = ZZ.ravel()

ii = fr[P] & fr[Q]                                                  # tissue-tissue faces
io_p, io_q = fr[P] & ot[Q], ot[P] & fr[Q]                           # tissue-outer faces
# active-probe faces (side and tip); shaft faces are insulated
ap = pr[P] & fr[Q] & (np.abs(zflat[P]) < L / 2)                     # probe on the p side (side wall)
aq = fr[P] & pr[Q] & (zflat[P] < -L / 2)                            # tip face, tissue below the probe
act_cell = np.concatenate([Q[ap], P[aq]])
act_area = np.concatenate([AR[ap], AR[aq]])
act_dist = np.concatenate([D2[ap], D1[aq]])
out_cell = np.concatenate([P[io_p], Q[io_q]])
out_area = np.concatenate([AR[io_p], AR[io_q]])
out_dist = np.concatenate([D1[io_p], D2[io_q]])
ip, iq = fp[P[ii]], fp[Q[ii]]
ai, d1i, d2i = AR[ii], D1[ii], D2[ii]
ac, oc = fp[act_cell], fp[out_cell]
V_cell = vol.ravel()[fr]

def matrix(G, diag):
    d = diag + np.bincount(ip, G, n) + np.bincount(iq, G, n)
    r = np.concatenate([ip, iq, np.arange(n)]); c = np.concatenate([iq, ip, np.arange(n)])
    return sp.csc_matrix((np.concatenate([-G, -G, d]), (r, c)), shape=(n, n))

def sigma(T):
    return np.where(T < 99, s0 * np.exp(0.015 * (np.minimum(T, 99) - 37)),
           np.where(T < 100, 2.5345 * s0,
           np.where(T < 105, s0 * (2.5345 - 0.50183 * (T - 100)), 0.025345 * s0)))

c_lo = rho * cp
c_mid = 0.5 * (rho * cp + rcv) + latent
def enthalpy(T):
    return (c_lo * np.minimum(T - 37, 62) + c_mid * np.clip(T - 99, 0, 1) + rcv * np.maximum(T - 100, 0))
def capacity(T):
    return np.where(T < 99, c_lo, np.where(T < 100, c_mid, rcv))
def temperature(H):
    H1 = c_lo * 62; H2 = H1 + c_mid
    return np.where(H < H1, 37 + H / c_lo, np.where(H < H2, 99 + (H - H1) / c_mid, 100 + (H - H2) / rcv))

def electric(T, V):
    s = sigma(T)
    G = ai / (d1i / s[ip] + d2i / s[iq])
    Ga = act_area * s[ac] / act_dist
    Go = out_area * s[oc] / out_dist
    diag = np.bincount(ac, Ga, n) + np.bincount(oc, Go, n)
    phi = spsolve(matrix(G, diag), np.bincount(ac, Ga * V, n))
    # joule heat, split between the two cells in proportion to their half resistance
    pw = G * (phi[ip] - phi[iq])**2
    f = (d1i / s[ip]) / (d1i / s[ip] + d2i / s[iq])
    q = np.bincount(ip, pw * f, n) + np.bincount(iq, pw * (1 - f), n)
    q += np.bincount(ac, Ga * (V - phi[ac])**2, n) + np.bincount(oc, Go * phi[oc]**2, n)
    return q, q.sum()

Kg = k * ai / (d1i + d2i)
Ka = act_area / (act_dist / k + 1 / h_cool)
Ko = out_area * k / out_dist
kdiag = np.bincount(ac, Ka, n) + np.bincount(oc, Ko, n)
K = matrix(Kg, kdiag)
bK = np.bincount(ac, Ka * T_cool, n) + np.bincount(oc, Ko * T_body, n)

def heat(T, q, dt):
    H0 = enthalpy(T); T_new = T.copy()
    for it in range(40):
        C = capacity(T_new)
        res = V_cell * (enthalpy(T_new) - H0) / dt + K @ T_new - bK - q
        if np.abs(res).sum() < 1e-5 * max(q.sum(), 1.0):
            return T_new, True
        d = spsolve(K + sp.diags(V_cell * C / dt), -res)
        trial = T_new + d
        for edge in (99.0, 100.0):                                  # stop at a kink before crossing it
            trial = np.where((T_new < edge - 1e-9) & (trial > edge), edge + 1e-9, trial)
            trial = np.where((T_new > edge + 1e-9) & (trial < edge), edge - 1e-9, trial)
        T_new = trial
    return T_new, False

T = np.full(n, T_body); Om = np.zeros(n); Tmax = T.copy()
V, on, t, t_on, t_off = 85.0, True, 0.0, 0.0, 0.0
q, Ptot = electric(T, V)
Z0 = V**2 / Ptot
print(f"cells {n}, starting impedance {Z0:.1f} ohm", flush=True)
hist, pulses, first_rolloff, dt, snaps = [(0.0, Z0, V, 1)], 1, None, 0.05, {}
next_report = 60
while t < 720 - 1e-9:
    if on:
        q, Ptot = electric(T, V)
        dTmax = np.max(q / (V_cell * capacity(T))) * dt
        dt = float(np.clip(dt * min(1.3, 2.0 / ref / max(dTmax, 1e-9)), 0.005, 0.25 / ref))
    else:
        q = np.zeros(n)
        dt = min(dt * 1.25, 1.0 / ref, t_off + 20 - t)
    dt = max(min(dt, 720 - t), 1e-4)
    T, ok = heat(T, q, dt)
    if not ok:
        print("warning: heat step not fully converged at t =", t, flush=True)
    t += dt
    Om += dt * A_f * np.exp(-E_a / (Rg * (T + 273.15)))
    Tmax = np.maximum(Tmax, T)
    Z = V**2 / Ptot if on else np.nan
    hist.append((t, Z, V if on else 0.0, int(on)))
    if on and Z > Z0 + 30:
        first_rolloff = first_rolloff or t
        if t - t_on < 10:
            V -= 5
        on, t_off, dt = False, t, 0.02
        snaps.setdefault("first_rolloff", T.copy())
    elif not on and t >= t_off + 20 - 1e-9:
        on, t_on, dt = True, t, 0.02
        pulses += 1
    if t >= next_report:
        print(f"t={t:6.1f}s pulses={pulses} V={V} maxT={T.max():.1f}", flush=True)
        next_report += 60

def full(v):
    out = np.full(nr * nz, np.nan); out[fr] = v; out[ot] = v.min() * 0 + (T_body if v.max() > 30 else 0)
    return out.reshape(nr, nz)

Tg, Og, Mg = full(T), full(Om), full(Tmax)
j = np.argmin(np.abs(zc))                                           # mid-probe plane
rows = idx[:, j] >= 0
temps = {mm: float(np.interp(mm / 1000, rc[rows], Tmax[idx[rows, j]])) for mm in (5, 10, 15, 20)}
dmg = rc[rows][Om[idx[rows, j]] >= 4.6]
result = dict(refinement=ref, cells=int(n), starting_impedance=float(Z0), pulses=pulses,
              first_rolloff_s=first_rolloff, final_voltage=V,
              coagulation_diameter_cm=float(2 * dmg.max() * 100) if dmg.size else 0.0,
              max_temp_at_mm=temps)
print(json.dumps(result, indent=1))
tag = f"ref{ref:g}"
json.dump(result, open(f"result_{tag}.json", "w"), indent=1)
h = np.array(hist)
np.savetxt(f"history_{tag}.csv", h, delimiter=",", header="time_s,impedance_ohm,voltage_V,power_on", comments="")
np.savez(f"fields_{tag}.npz", re=re, ze=ze, T=Tg, Om=Og, Tmax=Mg)
