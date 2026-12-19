"""Figures in the style of the paper's Fig. 3-5: nested isotherm shells, prediction | ground truth | difference."""
import sys, os, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

os.environ.update(WIDTH="16", MODES="8", BATCH="8")
sys.argv = ["x", "eval"]
exec(open("tafno.py", encoding="utf8").read().split("# ---------------- data")[0])      # class definitions only
files = sorted(glob.glob("runs/run_*.npz"))
perm = np.random.RandomState(0).permutation(len(files)); test_cfg = np.array_split(perm, 5)[0]   # same split as the training script
d0 = np.load(files[0]); probe, tumour = d0["probe"], d0["tumour"]
T_t, P_t = {}, {}
for c in test_cfg:
    d = np.load(files[c]); T_t[c] = torch.from_numpy(d["T"]); P_t[c] = d["params"]
tissue = torch.from_numpy(~probe).float()[None, None]
g = torch.linspace(0, 1, N); X_, Y_, Z_ = torch.meshgrid(g, g, g, indexing="ij")
geom = torch.stack([X_, Y_, Z_, torch.from_numpy(probe).float()])
lo = np.array([0.15, 0.25, 0.45, 0.40, 0.002, 0.001]); hi = np.array([0.45, 0.75, 0.65, 0.60, 0.010, 0.008]); tum = torch.from_numpy(tumour)
def fields_for(p):
    q = (p - lo) / (hi - lo)
    return torch.stack([torch.where(tum, torch.tensor(float(q[b])), torch.tensor(float(q[a]))) for a, b in ((0, 1), (2, 3), (4, 5))]).float()
def make_in(c, ti):
    T0 = (T_t[c][0] - 37) / SCALE; tc = torch.full((N, N, N), ti * 5.0 / 600.0)
    return torch.cat([T0[None], tc[None], geom, fields_for(P_t[c])], 0)[None]
nets = {}
for tag, fsm in (("full", True), ("nofsm", False)):
    n = TimeAwareFNO(fsm=fsm); n.load_state_dict(torch.load(f"best_{tag}.pt")); n.eval(); nets[tag] = n
def predict(tag, c, ti):
    tt = torch.tensor([ti * 5.0], dtype=torch.float32)
    with torch.no_grad(): d = nets[tag](make_in(c, ti), tt / 600.0, fields_for(P_t[c])[None])[0, 0] * SCALE
    return (T_t[c][0] + d).numpy()
pm = probe
c0 = test_cfg[0]
CM = plt.get_cmap("viridis"); LV = [40, 50, 60, 70, 80, 90]
def style(ax):
    for a in (ax.xaxis, ax.yaxis, ax.zaxis): a.set_pane_color((0.9, 0.93, 0.98, 1)); a.line.set_color((1, 1, 1, 0)); a.set_ticklabels([])
    ax.grid(False); ax.set_box_aspect((1, 1, 1)); ax.view_init(22, -55)
    ax.set_xlim(0, N); ax.set_ylim(0, N); ax.set_zlim(0, N)
    ax.tick_params(length=0)
def shells(ax, T, cutaway=True):
    style(ax)
    for L in LV:
        if T.max() < L: continue
        v, f, _, _ = marching_cubes(np.where(pm, 37, T), L)
        if cutaway:  # remove the half with y > centre so the inner shells are visible
            keep = v[f].mean(1)[:, 1] <= N / 2 + 0.5; f = f[keep]
        pc = Poly3DCollection(v[f], alpha=0.35 if L < 80 else 0.7, linewidths=0)
        pc.set_facecolor(CM((L - 30) / 70)); ax.add_collection3d(pc)
def diffplot(ax, D):
    style(ax)
    ii = np.argwhere((np.abs(D) > 0.25) & ~pm)
    if len(ii): ax.scatter(ii[:, 0], ii[:, 1], ii[:, 2], c=D[tuple(ii.T)], cmap="RdBu_r", vmin=-15, vmax=15, s=8, alpha=0.6, linewidths=0)
import gc
# Fig 3 style: RMSE vs time, mean +- spread over the 10 held-out cases
res = {}
for tag in ("full", "nofsm"):
    M = np.zeros((len(test_cfg), 120)); m = tissue[0, 0].bool().numpy()
    for a, c in enumerate(test_cfg):
        for ti in range(1, 121):
            M[a, ti - 1] = ((predict(tag, c, ti) - T_t[c][ti].numpy())[m] ** 2).mean() ** 0.5
    res[tag] = M
fig, ax = plt.subplots(figsize=(6, 4)); tt = np.arange(1, 121) * 5
for tag, l, col in (("full", "With modulator", "tab:blue"), ("nofsm", "Without modulator", "tab:orange")):
    mu, sd = res[tag].mean(0), res[tag].std(0); ax.plot(tt, mu, label=l, color=col); ax.fill_between(tt, mu - sd, mu + sd, alpha=0.2, color=col)
ax.set_xlabel("Prediction Time Point (s)"); ax.set_ylabel("RMSE (°C)"); ax.set_title("RMSE vs. Prediction Time Point (mean ± SD across 10 held-out cases)", fontsize=9); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig3_style_rmse.png", dpi=150)
print({t: (res[t][:, -1].mean(), res[t][:, -1].std()) for t in res})
