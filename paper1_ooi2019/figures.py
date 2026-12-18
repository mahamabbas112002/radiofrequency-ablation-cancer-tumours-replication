import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = json.load(open("result_ref1.4.json"))
h = np.genfromtxt("history_ref1.4.csv", delimiter=",", skip_header=1)
d = np.load("fields_ref1.4.npz"); re, ze = d["re"] * 100, d["ze"] * 100

plt.figure(figsize=(9, 3.5))
plt.plot(h[:, 0], h[:, 1], "k", lw=1)
plt.xlabel("Time (s)"); plt.ylabel("Impedance (ohm)")
plt.title("Tissue impedance, 2D verification case (Python model; compare with paper Fig. 3a)")
plt.tight_layout(); plt.savefig("fig_impedance.png", dpi=200); plt.close()

def mirrored(field):
    x = np.concatenate([-re[::-1], re[1:]])
    f = np.concatenate([field[::-1], field], axis=0)
    return x, f

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for a, field, title, kw in [
    (ax[0], d["Tmax"], "Maximum temperature reached (C)", dict(cmap="jet", vmin=37, vmax=100)),
    (ax[1], (d["Om"] >= 4.6).astype(float), "Thermal damage after 12 min (red = damaged)",
     dict(cmap=matplotlib.colors.ListedColormap(["#1f3fbf", "#d62020"]), vmin=0, vmax=1))]:
    f = np.where(np.isnan(field), np.nan, field)
    if field.max() <= 1: f = np.where(np.isnan(d["T"]), np.nan, field)
    x, m = mirrored(f)
    im = a.pcolormesh(x, ze, m.T, **kw)
    a.set_aspect("equal"); a.set_xlim(-4, 4); a.set_ylim(-4, 4)
    a.set_xlabel("r (cm)"); a.set_ylabel("z (cm)"); a.set_title(title, fontsize=10)
    if a is ax[0]: fig.colorbar(im, ax=a, shrink=0.85)
plt.tight_layout(); plt.savefig("fig_temperature_damage.png", dpi=200)
