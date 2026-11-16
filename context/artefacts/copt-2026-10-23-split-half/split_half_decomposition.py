import csv, glob, sys, numpy as np
rng=np.random.default_rng(0)
B={"thigh_length_scale":(0.75,1.25),"shank_length_scale":(0.75,1.25),"thigh_bend_offset":(-0.1,0.1),"knee_bend_offset":(-0.25,0.25)}
K=list(B)
def r2(X,y):
    X=(X-X.mean(0))/np.where(X.std(0)>0,X.std(0),1)
    A=np.c_[np.ones(len(y)),X,X**2]
    b=np.linalg.lstsq(A,y,rcond=None)[0]; e=y-A@b
    return 1-e.var()/y.var()
for run in sys.argv[1:]:
    hist={int(r["generation"]):r for r in csv.DictReader(open(run+"/designs/cmaes_history.csv"))}
    print("==",run)
    print("gen  sh   rhoF  Fsd  sig_d sig_n | R2   p    | nstd(th sh tb kn) | atbnd(th sh kn) | c_surv c_lin c_yaw | sigma")
    for f in sorted(glob.glob(run+"/designs/cmaes_generation_*.csv")):
        g=int(f[-8:-4]); rows=list(csv.DictReader(open(f)))
        y=np.array([float(r["fitness"]) for r in rows])
        X=np.array([[float(r[k]) for k in K] for r in rows])
        ok=y>np.median(y)-20*np.std(y[np.abs(y-np.median(y))<5])  # drop catastrophic outlier
        y,X,rows2=y[ok],X[ok],[r for r,o in zip(rows,ok) if o]
        sh=float(hist[g]["split_half_rank_correlation"]); rf=2*sh/(1+sh)
        v=y.var(ddof=1); sd=np.sqrt(max(rf,0)*v); sn=np.sqrt((1-max(rf,0))*v)
        R=r2(X,y); p=np.mean([r2(X,rng.permutation(y))>=R for _ in range(300)])
        nstd=[X[:,i].std()/(B[k][1]-B[k][0]) for i,k in enumerate(K)]
        at=[np.mean(np.abs(X[:,i]-B[k][0])<0.01*(B[k][1]-B[k][0])) for i,k in enumerate(K)]
        c=lambda col: np.corrcoef(y,[float(r[col]) for r in rows2])[0,1]
        print(f"{g:3d} {sh:5.2f} {rf:5.2f} {np.sqrt(v):5.2f} {sd:5.2f} {sn:5.2f} | {R:4.2f} {p:4.2f} | {nstd[0]:.3f} {nstd[1]:.3f} {nstd[2]:.3f} {nstd[3]:.3f} | {at[0]:.2f} {at[1]:.2f} {at[3]:.2f} | {c('eval_survival'):5.2f} {c('eval_lin_vel_error'):5.2f} {c('eval_yaw_rate_error'):5.2f} | {float(hist[g]['sigma']):.2f}  n={ok.sum()}")
