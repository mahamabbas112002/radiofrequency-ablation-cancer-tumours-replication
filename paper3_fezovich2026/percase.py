import re
s=open('fig3_only.py',encoding='utf8').read()
s=s[:s.index('# Fig 3 style')]
exec(s)
m=tissue[0,0].bool().numpy()
print("case  maxT(ref)  | RMSE with / without | Dice with / without")
rows=[]
for c in test_cfg:
    G=T_t[c][120].numpy(); r=[]
    for tag in ("full","nofsm"):
        P=predict(tag,c,120); e=((P-G)[m]**2).mean()**.5; a=(P>=50)&m; b=(G>=50)&m; d=2*(a&b).sum()/max(a.sum()+b.sum(),1); r+= [e,d]
    rows.append(r); print(f"{c:3d}  {G.max():7.1f}  | {r[0]:.3f} / {r[2]:.3f} | {r[1]:.3f} / {r[3]:.3f}")
R=np.array(rows)
print("mean+-sd RMSE with %.3f+-%.3f without %.3f+-%.3f"%(R[:,0].mean(),R[:,0].std(),R[:,2].mean(),R[:,2].std()))
print("mean+-sd MSE  with %.3f+-%.3f without %.3f+-%.3f"%((R[:,0]**2).mean(),(R[:,0]**2).std(),(R[:,2]**2).mean(),(R[:,2]**2).std()))
print("mean+-sd Dice with %.3f+-%.3f without %.3f+-%.3f"%(R[:,1].mean(),R[:,1].std(),R[:,3].mean(),R[:,3].std()))
