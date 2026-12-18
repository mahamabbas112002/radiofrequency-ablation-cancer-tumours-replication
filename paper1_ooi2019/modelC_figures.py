import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
names = {1: "Case 1: ground, 37 C", 2: "Case 2: ground, insulated", 3: "Case 3: Robin, 37 C", 4: "Case 4: Robin, insulated"}
fig, ax = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
for c in range(1, 5):
    h = np.genfromtxt(f"modelC_history_case{c}.csv", delimiter=",", skip_header=1)
    ax[c - 1].plot(h[:, 0], h[:, 1], "k", lw=0.8); ax[c - 1].set_ylabel("ohm"); ax[c - 1].set_title(names[c], fontsize=9, loc="left")
ax[-1].set_xlabel("Time (s)"); plt.tight_layout(); plt.savefig("fig_modelC_impedance.png", dpi=200); plt.close()
fig, ax = plt.subplots(1, 4, figsize=(14, 4.2))
for c in range(1, 5):
    d = np.load(f"modelC_fields_case{c}.npz"); re, ze = d["re"] * 100, d["ze"] * 100
    f = (d["Om"] >= 4.6).astype(float); f[np.isnan(d["Om"])] = np.nan
    x = np.concatenate([-re[::-1], re[1:]]); m = np.concatenate([f[::-1], f], axis=0)
    ax[c - 1].pcolormesh(x, ze, m.T, cmap=matplotlib.colors.ListedColormap(["#1f3fbf", "#d62020"]), vmin=0, vmax=1)
    ax[c - 1].set_aspect("equal"); ax[c - 1].set_xlim(-4.5, 4.5); ax[c - 1].set_ylim(-4.5, 4.5)
    ax[c - 1].set_title(names[c] + "\n" + format(json.load(open(f"modelC_case{c}.json"))["damage_volume_cm3"], ".1f") + " cm3", fontsize=8)
    ax[c - 1].set_xlabel("r (cm)")
ax[0].set_ylabel("z (cm)"); plt.tight_layout(); plt.savefig("fig_modelC_damage.png", dpi=200)
