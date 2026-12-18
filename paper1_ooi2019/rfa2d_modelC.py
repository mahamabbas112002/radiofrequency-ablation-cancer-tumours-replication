"""Approximate version of 'Model C' of Ooi et al. (2019): tumour far from the liver boundary, so the domain is a sphere
of 4.5 cm radius around the tumour. Solved here as 2D AXISYMMETRIC around the probe axis (Python, not COMSOL).
Usage: python rfa2d_modelC.py <case 1-4> [seconds] [active length in mm, default 11]
Case 1: ground + T=37 | 2: ground + insulated | 3: Robin + T=37 | 4: Robin + insulated.
Paper (Table 4) damage volumes, cm3: 33.556, 33.225, 34.280, 34.293.
ASSUMED (not stated in the paper text I read): tumour treated as an equal-volume spheroid (axial semi-axis 1.5 cm,
radial 1.118 cm) centred in the sphere; probe along the axis, active length 11 mm centred on the tumour;
70 V start; Robin condition simplified to a conductance sigma/R at the outer faces."""
import sys, json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

case = int(sys.argv[1]); tend = float(sys.argv[2]) if len(sys.argv) > 2 else 600.0
robin, insulated = case in (3, 4), case in (2, 4)
ref = 1.0
LEN_MM = float(sys.argv[3]) if len(sys.argv) > 3 else 11.0       # active probe length in mm (paper value for Model C not found)
SUF = "" if LEN_MM == 11.0 else f"_L{LEN_MM:g}"
a, L, R = 0.74e-3, LEN_MM / 1000, 0.045
rho, cp, rcv, rho_b, cp_b = 1060.0, 3600.0, 6e5, 1000.0, 4180.0
latent = 1000 * 2.26e6 * 0.71
h_cool, T_cool, T_body, Rg = 5646.0, 2.0, 37.0, 8.314

def graded(start, stop, h0, growth, hmax):
    x, h = [start], h0
    while x[-1] < stop - 1e-12:
        x.append(x[-1] + min(h, stop - x[-1])); h = min(h * growth, hmax)
    if len(x) > 2 and x[-1] - x[-2] < 0.3 * (x[-2] - x[-3]): del x[-2]
    return np.array(x)

h0, g, hmax = 0.15e-3, 1.08, 2.5e-3
re = np.concatenate([np.linspace(0, a, 3)[:-1], graded(a, R, h0, g, hmax)])
half = graded(0, L / 2, h0 * 2, g, 1.0e-3)
inner = np.unique(np.round(np.concatenate([-L / 2 + half, L / 2 - half]), 9))
below = -L / 2 - graded(0, R - L / 2, h0 * 2, g, hmax)[::-1]
above = L / 2 + graded(0, R - L / 2, h0 * 2, g, hmax)
ze = np.unique(np.round(np.concatenate([below, inner, above]), 9))
rc, zc = 0.5 * (re[1:] + re[:-1]), 0.5 * (ze[1:] + ze[:-1])
dr, dz = np.diff(re), np.diff(ze)
nr, nz = len(rc), len(zc)
RR, ZZ = np.meshgrid(rc, zc, indexing="ij")
probe = (RR < a) & (ZZ > -L / 2)
outer = (RR**2 + ZZ**2 > R**2) & ~probe
free = ~probe & ~outer
idx = -np.ones((nr, nz), int); idx[free] = np.arange(free.sum()); n = free.sum()
vol = (np.pi * (re[1:]**2 - re[:-1]**2))[:, None] * dz[None, :]

P, Q, AR, D1, D2 = [], [], [], [], []
ids = np.arange(nr * nz).reshape(nr, nz)
P.append(ids[:-1, :].ravel()); Q.append(ids[1:, :].ravel())
AR.append((2 * np.pi * re[1:-1][:, None] * dz[None, :]).ravel())
D1.append(np.repeat(dr[:-1] / 2, nz)); D2.append(np.repeat(dr[1:] / 2, nz))
P.append(ids[:, :-1].ravel()); Q.append(ids[:, 1:].ravel())
AR.append(np.repeat(np.pi * (re[1:]**2 - re[:-1]**2), nz - 1))
D1.append(np.tile(dz[:-1] / 2, nr)); D2.append(np.tile(dz[1:] / 2, nr))
P, Q, AR, D1, D2 = map(np.concatenate, (P, Q, AR, D1, D2))
fp, pr, ot, fr = idx.ravel(), probe.ravel(), outer.ravel(), free.ravel()
zflat = ZZ.ravel()
ii = fr[P] & fr[Q]
io_p, io_q = fr[P] & ot[Q], ot[P] & fr[Q]
ap = pr[P] & fr[Q] & (np.abs(zflat[P]) < L / 2)
aq = fr[P] & pr[Q] & (zflat[P] < -L / 2)
act_cell = np.concatenate([Q[ap], P[aq]]); act_area = np.concatenate([AR[ap], AR[aq]]); act_dist = np.concatenate([D2[ap], D1[aq]])
out_cell = np.concatenate([P[io_p], Q[io_q]]); out_area = np.concatenate([AR[io_p], AR[io_q]]); out_dist = np.concatenate([D1[io_p], D2[io_q]])
ip, iq = fp[P[ii]], fp[Q[ii]]
ai, d1i, d2i = AR[ii], D1[ii], D2[ii]
ac, oc = fp[act_cell], fp[out_cell]
V_cell = vol.ravel()[fr]

tum = ((RR / 0.01118)**2 + (ZZ / 0.015)**2 <= 1).ravel()[fr]          # equal-volume spheroid
s0 = np.where(tum, 0.45, 0.33); kc = np.where(tum, 0.511, 0.512); wb0 = np.where(tum, 0.0042, 0.0064)
A_c = np.where(tum, 3.247e43, 7.39e39); E_c = np.where(tum, 2.814e5, 2.5775e5)

def matrix(G, diag):
    d = diag + np.bincount(ip, G, n) + np.bincount(iq, G, n)
    r = np.concatenate([ip, iq, np.arange(n)]); c = np.concatenate([iq, ip, np.arange(n)])
    return sp.csc_matrix((np.concatenate([-G, -G, d]), (r, c)), shape=(n, n))

def sigfac(T):
    return np.where(T < 99, np.exp(0.015 * (np.minimum(T, 99) - 37)),
           np.where(T < 100, 2.5345, np.where(T < 105, 2.5345 - 0.50183 * (T - 100), 0.025345)))
c_lo = rho * cp; c_mid = 0.5 * (rho * cp + rcv) + latent
def enthalpy(T): return c_lo * np.minimum(T - 37, 62) + c_mid * np.clip(T - 99, 0, 1) + rcv * np.maximum(T - 100, 0)
def capacity(T): return np.where(T < 99, c_lo, np.where(T < 100, c_mid, rcv))

def electric(T, V):
    s = s0 * sigfac(T)
    G = ai / (d1i / s[ip] + d2i / s[iq])
    Ga = act_area * s[ac] / act_dist
    Go = out_area / (out_dist / s[oc] + (R if robin else 0.0) / s[oc])
    diag = np.bincount(ac, Ga, n) + np.bincount(oc, Go, n)
    phi = spsolve(matrix(G, diag), np.bincount(ac, Ga * V, n))
    pw = G * (phi[ip] - phi[iq])**2
    f = (d1i / s[ip]) / (d1i / s[ip] + d2i / s[iq])
    q = np.bincount(ip, pw * f, n) + np.bincount(iq, pw * (1 - f), n)
    q += np.bincount(ac, Ga * (V - phi[ac])**2, n)
    return q, q.sum() + (Go * phi[oc]**2).sum()

Kg = ai / (d1i / kc[ip] + d2i / kc[iq])
Ka = act_area / (act_dist / kc[ac] + 1 / h_cool)
Ko = np.zeros(len(oc)) if insulated else out_area * kc[oc] / out_dist
kdiag = np.bincount(ac, Ka, n) + np.bincount(oc, Ko, n)
bK = np.bincount(ac, Ka * T_cool, n) + np.bincount(oc, Ko * T_body, n)

def heat(T, q, dt, wb):
    perf = V_cell * rho_b * cp_b * wb
    K = matrix(Kg, kdiag + perf / V_cell * 0 + perf * 0 + 0) if False else matrix(Kg, kdiag)
    K = K + sp.diags(perf)
    rhs0 = bK + perf * T_body + q
    H0 = enthalpy(T); T_new = T.copy()
    for it in range(40):
        C = capacity(T_new)
        res = V_cell * (enthalpy(T_new) - H0) / dt + K @ T_new - rhs0
        if np.abs(res).sum() < 1e-5 * max(q.sum(), 1.0): return T_new, True
        d = spsolve(K + sp.diags(V_cell * C / dt), -res)
        trial = T_new + d
        for edge in (99.0, 100.0):
            trial = np.where((T_new < edge - 1e-9) & (trial > edge), edge + 1e-9, trial)
            trial = np.where((T_new > edge + 1e-9) & (trial < edge), edge - 1e-9, trial)
        T_new = trial
    return T_new, False

T = np.full(n, T_body); Om = np.zeros(n)
V, on, t, t_on, t_off = 70.0, True, 0.0, 0.0, 0.0
q, Ptot = electric(T, V); Z0 = V**2 / Ptot
print(f"case {case}: cells {n}, starting impedance {Z0:.1f} ohm", flush=True)
hist, pulses, first_rolloff, dt = [(0.0, Z0, V, 1)], 1, None, 0.05
next_report = 60
while t < tend - 1e-9:
    wb = np.where(Om >= 4.6, 0.0, wb0)
    if on:
        q, Ptot = electric(T, V)
        dTmax = np.max(q / (V_cell * capacity(T))) * dt
        dt = float(np.clip(dt * min(1.3, 2.0 / max(dTmax, 1e-9)), 0.005, 0.25))
    else:
        q = np.zeros(n); dt = min(dt * 1.25, 1.0, t_off + 20 - t)
    dt = max(min(dt, tend - t), 1e-4)
    T, ok = heat(T, q, dt, wb)
    t += dt
    Om += dt * A_c * np.exp(-E_c / (Rg * (T + 273.15)))
    Z = V**2 / Ptot if on else np.nan
    hist.append((t, Z, V if on else 0.0, int(on)))
    if on and Z > Z0 + 30:
        first_rolloff = first_rolloff or t
        if t - t_on < 10: V -= 5
        on, t_off, dt = False, t, 0.02
    elif not on and t >= t_off + 20 - 1e-9:
        on, t_on, dt = True, t, 0.02; pulses += 1
    if t >= next_report:
        print(f"t={t:6.1f}s pulses={pulses} V={V} maxT={T.max():.1f}", flush=True); next_report += 60

damage_cm3 = float(V_cell[Om >= 4.6].sum() * 1e6)
result = dict(case=case, cells=int(n), starting_impedance=float(Z0), pulses=pulses, first_rolloff_s=first_rolloff,
              final_voltage=V, damage_volume_cm3=damage_cm3, seconds_simulated=tend, active_length_mm=LEN_MM)
print(json.dumps(result, indent=1))
json.dump(result, open(f"modelC_case{case}{SUF}.json", "w"), indent=1)
np.savetxt(f"modelC_history_case{case}{SUF}.csv", np.array(hist), delimiter=",", header="time_s,impedance_ohm,voltage_V,power_on", comments="")
def full(v):
    o = np.full(nr * nz, np.nan); o[fr] = v; return o.reshape(nr, nz)
np.savez(f"modelC_fields_case{case}{SUF}.npz", re=re, ze=ze, T=full(T), Om=full(Om))
