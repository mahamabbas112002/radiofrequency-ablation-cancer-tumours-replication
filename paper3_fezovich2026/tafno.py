"""Time-aware 3D Fourier neural operator with a factorised spatial modulator (FSM), after Fezovich, Liao and Ooi (ISBI 2026).
From the paper: 3D FNO trunk, Fourier-encoded target time -> Time-FiLM, 1x1x1 lift to 32 channels + GroupNorm, FSM (per-field
2 x (Conv3D + GELU) branches giving gamma(x), beta(x); merged by multiplying gamma and summing beta), three FNO blocks with
16^3 modes, 1x1x1 projection to the residual dT, T_pred = T_in + dT; AdamW lr 1e-3, ReduceLROnPlateau (0.5, patience 3),
batch 12, 50 epochs, tissue-masked MSE on dT; metrics MSE, RMSE and Dice at 50 C at t = 600 s.
ASSUMED: modulator branches use a 3x3x3 then a 1x1x1 convolution (to keep CPU cost low), number of Fourier time features, MLP size, loss scaling, one 'epoch' = 400 batches of random (configuration, time) pairs.
Usage: python tafno.py train [nofsm] [epochs] | eval [nofsm]"""
import sys, os, glob, time, json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0); np.random.seed(0)
USE_FSM = "nofsm" not in sys.argv
TAG = "nofsm" if not USE_FSM else "full"
EPOCHS = int([a for a in sys.argv if a.isdigit()][0]) if any(a.isdigit() for a in sys.argv) else 50
BATCH, BPE, WIDTH, MODES, NT = int(os.environ.get("BATCH", 12)), int(os.environ.get("BPE", 400)), int(os.environ.get("WIDTH", 32)), int(os.environ.get("MODES", 16)), 121
N = 41
SCALE = 20.0                                                  # temperature-rise scale used inside the network

class Spectral3d(nn.Module):
    def __init__(self):
        super().__init__()
        s = 1 / (WIDTH * WIDTH)
        self.w = nn.ParameterList([nn.Parameter(s * torch.rand(WIDTH, WIDTH, MODES, MODES, MODES, dtype=torch.cfloat)) for _ in range(4)])
    def forward(self, x):
        f = torch.fft.rfftn(x, dim=(-3, -2, -1))
        o = torch.zeros_like(f); m = MODES
        for n, (a, b) in enumerate([(slice(0, m), slice(0, m)), (slice(-m, None), slice(0, m)), (slice(0, m), slice(-m, None)), (slice(-m, None), slice(-m, None))]):
            xs = f[:, :, a, b, :m]                                   # (B, I, m, m, m)
            B_ = xs.shape[0]
            xm = xs.reshape(B_, WIDTH, -1).permute(2, 0, 1).contiguous()           # (modes, B, I)
            wm = self.w[n].reshape(WIDTH, WIDTH, -1).permute(2, 0, 1).contiguous() # (modes, I, O)
            xr, xi, wr, wi = xm.real.contiguous(), xm.imag.contiguous(), wm.real.contiguous(), wm.imag.contiguous()
            orr = torch.bmm(xr, wr) - torch.bmm(xi, wi); oi = torch.bmm(xr, wi) + torch.bmm(xi, wr)
            o[:, :, a, b, :m] = torch.complex(orr, oi).permute(1, 2, 0).reshape(B_, WIDTH, m, m, m)
        return torch.fft.irfftn(o, s=x.shape[-3:], dim=(-3, -2, -1))

class TimeAwareFNO(nn.Module):
    def __init__(self, cin=9, n_fields=3, fsm=True):
        super().__init__()
        self.fsm = fsm
        self.freqs = nn.Parameter(torch.tensor([1., 2., 4., 8., 16.]) * np.pi, requires_grad=False)
        self.time_mlp = nn.Sequential(nn.Linear(10, 64), nn.GELU(), nn.Linear(64, 2 * WIDTH))
        self.lift = nn.Conv3d(cin, WIDTH, 1)
        self.norm = nn.GroupNorm(8, WIDTH)
        if fsm:
            self.branches = nn.ModuleList(nn.Sequential(nn.Conv3d(1, 8, 3, padding=1), nn.GELU(), nn.Conv3d(8, 2 * WIDTH, 1), nn.GELU()) for _ in range(n_fields))
        self.spec = nn.ModuleList(Spectral3d() for _ in range(3))
        self.skip = nn.ModuleList(nn.Conv3d(WIDTH, WIDTH, 1) for _ in range(3))
        self.proj = nn.Conv3d(WIDTH, 1, 1)
    def forward(self, x, t, fields):
        t = t.float(); e = torch.cat([torch.sin(t[:, None] * self.freqs), torch.cos(t[:, None] * self.freqs)], 1)
        gb = self.time_mlp(e)[:, :, None, None, None]
        gamma, beta = 1 + gb[:, :WIDTH], gb[:, WIDTH:]
        if self.fsm:
            for br, f in zip(self.branches, fields.split(1, dim=1)):
                o = br(f)
                gamma = gamma * (1 + 0.1 * o[:, :WIDTH]); beta = beta + 0.1 * o[:, WIDTH:]
        h = self.norm(self.lift(x)) * gamma + beta
        h = F.pad(h, (0, 7, 0, 7, 0, 7))                          # 41 -> 48: a size the FFT handles quickly
        for i, (s, w) in enumerate(zip(self.spec, self.skip)):
            h = F.gelu(s(h) + w(h))
        return self.proj(h[..., :N, :N, :N])

# ---------------- data
files = sorted(glob.glob("runs/run_*.npz"))
P_all = []
T_all = torch.empty(len(files), 121, 41, 41, 41, dtype=torch.float32)       # filled run by run to keep memory use low
for i, f in enumerate(files):
    d = np.load(f); T_all[i] = torch.from_numpy(d["T"]); P_all.append(d["params"]); probe, tumour = d["probe"], d["tumour"]
P_all = np.stack(P_all)
n_cfg, N = T_all.shape[0], T_all.shape[-1]
tissue = torch.from_numpy(~probe).float()[None, None]
g = torch.linspace(0, 1, N); X, Y, Z = torch.meshgrid(g, g, g, indexing="ij")
geom = torch.stack([X, Y, Z, torch.from_numpy(probe).float()])        # coordinates + probe mask
lo = np.array([0.15, 0.25, 0.45, 0.40, 0.002, 0.001]); hi = np.array([0.45, 0.75, 0.65, 0.60, 0.010, 0.008])
tum = torch.from_numpy(tumour)
def fields_for(p):
    q = (p - lo) / (hi - lo)                                          # scaled 0-1 per parameter
    out = []
    for a, b in ((0, 1), (2, 3), (4, 5)):
        out.append(torch.where(tum, torch.tensor(float(q[b])), torch.tensor(float(q[a]))))
    return torch.stack(out)
FIELDS = torch.stack([fields_for(p) for p in P_all]).float()          # (cfg, 3, N, N, N)
rng = np.random.RandomState(0)
perm = rng.permutation(n_cfg); folds = np.array_split(perm, 5)
test_cfg = folds[0]; val_cfg = folds[1]; train_cfg = np.concatenate(folds[2:])
print("configs train/val/test", len(train_cfg), len(val_cfg), len(test_cfg), "grid", N, flush=True)

def make_input(cfg, tt):
    """Input stack: initial temperature, target time, coordinates, probe mask, three scaled property fields (9 channels)."""
    B = len(cfg)
    T0 = (T_all[cfg, 0] - 37) / SCALE
    tc = (tt.float() / 600.0)[:, None, None, None].expand(B, N, N, N)
    return torch.cat([T0[:, None], tc[:, None], geom[None].expand(B, -1, -1, -1, -1), FIELDS[cfg]], 1)

def target(cfg, ti):
    return (T_all[cfg, ti] - T_all[cfg, 0]) / SCALE

net = TimeAwareFNO(fsm=USE_FSM)
print("parameters", sum(p.numel() for p in net.parameters() if p.requires_grad), "FSM", USE_FSM, flush=True)

def evaluate(cfgs, times):
    net.eval(); res = {t: [] for t in times}
    with torch.no_grad():
        for c in cfgs:
            for ti in times:
                cfg = np.array([c]); tt = torch.tensor([ti * 5.0], dtype=torch.float32)
                dT = net(make_input(cfg, tt), tt / 600.0, FIELDS[cfg])[:, 0] * SCALE
                pred = T_all[cfg, 0] + dT
                res[ti].append((pred[0], T_all[c, ti]))
    return res

def metrics(pairs):
    m = tissue[0, 0].bool()
    mse = np.mean([((p - t)[m]**2).mean().item() for p, t in pairs])
    dice = np.mean([(2 * ((p >= 50) & (t >= 50) & m).sum() / (((p >= 50) & m).sum() + ((t >= 50) & m).sum()).clamp(min=1)).item() for p, t in pairs])
    return mse, mse**0.5, dice

if sys.argv[1] == "train":
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, ep0 = 1e9, 0
    if os.path.exists(f"ckpt_{TAG}.pt"):
        ck = torch.load(f"ckpt_{TAG}.pt"); net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"]); best, ep0 = ck["best"], ck["epoch"]
    for ep in range(ep0, EPOCHS):
        net.train(); t0, tot = time.time(), 0.0
        for bi in range(BPE):
            if ep == ep0 and bi == 20: print("seconds per batch", (time.time() - t0) / 20, flush=True)
            cfg = rng.choice(train_cfg, BATCH); ti = rng.randint(1, NT, BATCH)
            tt = torch.tensor(ti * 5.0, dtype=torch.float32)
            x = make_input(cfg, tt)
            y = torch.stack([target(cfg[i:i + 1], ti[i])[0] for i in range(BATCH)])
            out = net(x, tt / 600.0, FIELDS[cfg])[:, 0]
            loss = (((out - y)**2) * tissue[:, 0]).sum() / (tissue.sum() * BATCH)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        res = evaluate(val_cfg, [120])
        vm = metrics(res[120])[0]
        sch.step(vm)
        print(f"epoch {ep + 1} train_mse_C2 {tot / BPE * SCALE**2:.4f} val_mse_600s {vm:.4f} lr {opt.param_groups[0]['lr']:.1e} seconds {time.time() - t0:.0f}", flush=True)
        if vm < best:
            best = vm; torch.save(net.state_dict(), f"best_{TAG}.pt")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), best=best, epoch=ep + 1), f"ckpt_{TAG}.tmp"); os.replace(f"ckpt_{TAG}.tmp", f"ckpt_{TAG}.pt")

net.load_state_dict(torch.load(f"best_{TAG}.pt")); net.eval()
times = list(range(1, NT))
res = evaluate(test_cfg, [120, 30, 60])
mse, rmse, dice = metrics(res[120])
cfg = np.array([test_cfg[0]]); tt = torch.tensor([600.0])
t0 = time.time()
for _ in range(20):
    with torch.no_grad(): net(make_input(cfg, tt), tt / 600.0, FIELDS[cfg])
ms = (time.time() - t0) / 20 * 1000
per_time = []
for ti in range(5, 121, 5):
    r = evaluate(test_cfg, [ti]); per_time.append((ti * 5, metrics(r[ti])[1]))
out = dict(model=TAG, test_configs=len(test_cfg), mse_C2=mse, rmse_C=rmse, dice_50C=dice, inference_ms=ms, rmse_by_time=per_time,
           mse_150s=metrics(res[30])[0], mse_300s=metrics(res[60])[0])
json.dump(out, open(f"results_{TAG}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rmse_by_time"}, indent=1))
torch.save({"pred": res[120][0][0].numpy(), "true": res[120][0][1].numpy()}, f"example_{TAG}.pt")
