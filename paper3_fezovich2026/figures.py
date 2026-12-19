import json, torch, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R={t:json.load(open(f"results_{t}.json")) for t in("full","nofsm")}
fig,ax=plt.subplots(figsize=(6,4))
for t,l,c in(("full","With modulator","tab:blue"),("nofsm","Without modulator","tab:orange")):
    a=np.array(R[t]["rmse_by_time"]); ax.plot(a[:,0],a[:,1],"o-",label=l,color=c)
ax.set_xlabel("Target time (s)"); ax.set_ylabel("RMSE (°C)"); ax.set_title("Error against time, 10 held-out cases"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig_rmse_time.png",dpi=150)
for t in("full","nofsm"):
    e=torch.load(f"example_{t}.pt",weights_only=False); p,tr=e["pred"].copy(),e["true"].copy(); pm=np.load("runs/run_00.npz")["probe"]; p[pm]=np.nan; tr[pm]=np.nan
    # slice through probe axis (y = middle), x-z plane
    j=p.shape[1]//2
    P,T=p[:,j,:],tr[:,j,:]; D=P-T
    fig,axs=plt.subplots(1,3,figsize=(11,3.6))
    for a,d,ti,cm,lim in((axs[0],T,"Simulated (reference)","hot",(37,max(np.nanmax(T),np.nanmax(P)))),(axs[1],P,"Network prediction","hot",(37,max(np.nanmax(T),np.nanmax(P)))),(axs[2],D,"Difference","coolwarm",(-np.nanmax(abs(D)),np.nanmax(abs(D))))):
        im=a.imshow(d.T,origin="lower",cmap=cm,vmin=lim[0],vmax=lim[1],extent=[0,12,0,12]); a.set_title(ti); a.set_xlabel("x (cm)"); a.set_ylabel("z (cm)"); plt.colorbar(im,ax=a,label="°C")
    fig.suptitle(f"Temperature at 600 s, plane through the probe, probe voxels left blank ({'with' if t=='full' else 'without'} modulator)"); fig.tight_layout(); fig.savefig(f"fig_slice_{t}.png",dpi=150)
