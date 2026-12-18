"""VERSION 4 (two-region tumour test; per-pixel parameter maps). Based on version 3 (predicts the temperature change each step AND gets x, y and a needle mask as inputs; both are changes from
my reading of the paper).
Fourier neural operator surrogate, following the training description in Bhutta et al. (2024).
From the paper: inputs T(t), k, perfusion, sigma; 64 hidden channels; sequential (recursive) training;
backpropagation after each prediction; Adam 2e-5; linear LR factor 1.0 -> 0.01; 200 epochs; 86 x 86.
ASSUMED: 4 Fourier layers, 12 modes, temperature scaled as (T-37)/scale.
Usage: python fno.py time | train | eval"""
import sys, time, json, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from data2 import TRAIN, TEST, code_maps

RES, WIDTH, MODES, EPOCHS, STEPS = 86, 64, 12, 10, 100   # EPOCHS 40 (paper: 200), lr 1e-3 (paper: 2e-5)
torch.manual_seed(0)

class Spectral(nn.Module):
    def __init__(self):
        super().__init__()
        s = 1 / WIDTH**2
        self.w1 = nn.Parameter(s * torch.rand(WIDTH, WIDTH, MODES, MODES, dtype=torch.cfloat))
        self.w2 = nn.Parameter(s * torch.rand(WIDTH, WIDTH, MODES, MODES, dtype=torch.cfloat))
    def forward(self, x):
        f = torch.fft.rfft2(x)
        o = torch.zeros_like(f)
        m = MODES
        o[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", f[:, :, :m, :m], self.w1)
        o[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", f[:, :, -m:, :m], self.w2)
        return torch.fft.irfft2(o, s=x.shape[-2:])

class FNO(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift = nn.Conv2d(7, WIDTH, 1)
        self.spec = nn.ModuleList(Spectral() for _ in range(4))
        self.skip = nn.ModuleList(nn.Conv2d(WIDTH, WIDTH, 1) for _ in range(4))
        self.proj = nn.Sequential(nn.Conv2d(WIDTH, 128, 1), nn.GELU(), nn.Conv2d(128, 1, 1))
    def forward(self, x):
        x = self.lift(x)
        for i, (s, w) in enumerate(zip(self.spec, self.skip)):
            x = s(x) + w(x)
            if i < 3:
                x = F.gelu(x)
        return self.proj(x) * 0.1          # small output: step = previous field + change

def resize(a):
    return F.interpolate(torch.from_numpy(a)[:, None], size=(RES, RES), mode="bilinear", align_corners=True)

_g = torch.linspace(0, 1, RES)
_Y, _X = torch.meshgrid(_g, _g, indexing="ij")                      # row 0 = top edge, as in the data
_needle = ((_X - 0.5).abs() < 0.012) & (_Y <= 1 / 6)                  # ASSUMED 1 cm needle in a 6 cm domain
GEOM = torch.stack([_X, _Y, _needle.float()])[None]
def params(p):
    c = F.interpolate(torch.from_numpy(code_maps(p)), size=(RES, RES), mode="nearest")
    return torch.cat([c, GEOM], 1)

d = np.load("data2.npz")
scale = float(max(d[f"train{i}"].max() for i in range(len(TRAIN))) - 37)
seqs = [(resize((d[f"train{i}"] - 37) / scale), params(p)) for i, p in enumerate(TRAIN)]

def rollout(net, start, c, n):
    out, x = [start], start
    with torch.no_grad():
        for _ in range(n):
            x = x + net(torch.cat([x, c], 1)); out.append(x)
    return torch.cat(out)

def evaluate(net, name, p):
    true = d[name]
    start = resize((true[:1] - 37) / scale)
    t0 = time.time()
    pred = rollout(net, start, params(p), 120)
    secs = time.time() - t0
    full = F.interpolate(pred, size=(101, 101), mode="bilinear", align_corners=True)[:, 0].numpy() * scale + 37
    err = np.sqrt(((full - true)**2).mean(axis=(1, 2)))
    return dict(rmse_C=float(np.sqrt(((full - true)**2).mean())), seconds=secs, rmse_by_step=err.tolist()), full

mode = sys.argv[1]
net = FNO()
if mode in ("time", "train"):
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.01, total_iters=EPOCHS)
    start_epoch = 0
    if mode == "train" and os.path.exists("checkpoint_v4.pt"):
        ck = torch.load("checkpoint_v4.pt")
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        start_epoch = ck["epoch"]
    for ep in range(start_epoch, EPOCHS):
        t0, total = time.time(), 0.0
        for j in torch.randperm(len(seqs)).tolist():
            seq, c = seqs[j]
            x = seq[:1]
            for n in range(1, 11 if mode == "time" else STEPS + 1):
                opt.zero_grad()
                y = x + net(torch.cat([x, c], 1))
                loss = F.mse_loss(y, seq[n:n + 1])
                loss.backward(); opt.step()
                total += loss.item()
                x = y.detach()
            if mode == "time":
                print("seconds per training step:", (time.time() - t0) / 10)
                sys.exit()
        sch.step()
        rmse = (total / (len(seqs) * STEPS))**0.5 * scale
        print(f"epoch {ep + 1} train_rmse_C {rmse:.3f} seconds {time.time() - t0:.0f}", flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), epoch=ep + 1),
                   "checkpoint_v4.tmp")
        os.replace("checkpoint_v4.tmp", "checkpoint_v4.pt")

ck = torch.load("checkpoint_v4.pt")
net.load_state_dict(ck["net"]); net.eval()
results, preds = {"epochs": ck["epoch"]}, {}
for name, p in TEST.items():
    results[name], preds[name] = evaluate(net, name, p)
    print(name, "RMSE (C)", round(results[name]["rmse_C"], 2), "seconds", round(results[name]["seconds"], 1))
json.dump(results, open("results_v4.json", "w"), indent=1)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(len(TEST), 3, figsize=(10, 6.5))
for row, name in enumerate(TEST):
    true, pred = d[name][-1], preds[name][-1]
    for a, img, title in zip(ax[row], (true, pred, np.abs(true - pred)), ("Reference", "FNO", "Absolute error")):
        im = a.imshow(img, cmap="jet"); a.set_title(f"{name}: {title} at 600 s", fontsize=8); a.axis("off")
        fig.colorbar(im, ax=a, shrink=0.8)
plt.tight_layout(); plt.savefig("fig_predictions_v4.png", dpi=200); plt.close()
plt.figure(figsize=(8, 3.5))
for name in TEST:
    plt.plot(np.arange(121) * 5, results[name]["rmse_by_step"], label=name)
plt.xlabel("Time (s)"); plt.ylabel("RMSE (C)"); plt.legend(); plt.tight_layout(); plt.savefig("fig_rmse_v4.png", dpi=200)
