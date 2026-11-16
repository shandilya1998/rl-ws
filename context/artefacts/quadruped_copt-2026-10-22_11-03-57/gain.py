import numpy as np, sys
import os; sys_path_dir = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, sys_path_dir)
from ptread import load
elu=lambda x: np.where(x>0,x,np.exp(np.minimum(x,0))-1)
def mlp(sd,pre,x):
    ids=sorted({int(k.split('.')[1]) for k in sd if k.startswith(pre+'.') and k.endswith('weight')})
    for j,i in enumerate(ids):
        x=x@sd[f'{pre}.{i}.weight'].T+sd[f'{pre}.{i}.bias']
        if j<len(ids)-1: x=elu(x)
    return x
def obs0():
    # term-major history of 10 frames: lin3 ang3 grav3 jpos12 jvel12 act12 cmd3
    o=np.zeros(480); o[60:90]=np.tile([0,0,-1],10); o[450:480]=np.tile([0.5,0,0],10); return o
LA=slice(330+108,330+120)  # newest frame of last_action
def policy(sd,o,copt):
    if copt: return mlp(sd,'actor',np.concatenate([o,mlp(sd,'estimator',o)]))
    return mlp(sd,'actor',o)
def jac(sd,o,copt,path='both'):
    J=np.zeros((12,12)); eps=1e-3
    for k in range(12):
        op=o.copy(); om=o.copy(); idx=LA.start+k; op[idx]+=eps; om[idx]-=eps
        if path=='both': J[:,k]=(policy(sd,op,copt)-policy(sd,om,copt))/(2*eps)
        elif path=='direct':
            e=mlp(sd,'estimator',o); J[:,k]=(mlp(sd,'actor',np.concatenate([op,e]))-mlp(sd,'actor',np.concatenate([om,e])))/(2*eps)
    return J
for name,R,copt in [('flat','/ws/IsaacLab/logs/rsl_rl/quadruped_flat/2026-10-21_05-03-23',False),('flatLC','/ws/IsaacLab/logs/rsl_rl/quadruped_flat/2026-10-21_11-13-05',False),('copt','/ws/IsaacLab/logs/rsl_rl/quadruped_copt/2026-10-22_11-03-57',True)]:
    for it in [1000,2000,5000,7000]:
        try: sd=load(f'{R}/model_{it}.pt')['model_state_dict']
        except Exception as e: continue
        if sd['actor.0.weight'].shape[1]!=(696 if copt else 480): print(name,'unexpected width',sd['actor.0.weight'].shape); break
        o=obs0(); J=jac(sd,o,copt); s=np.linalg.svd(J,compute_uv=False)[0]; rho=max(abs(np.linalg.eigvals(J)))
        line=f'{name:7s} it{it:5d}  |da/da_prev| sigma_max {s:6.3f}  spectral radius {rho:6.3f}'
        if copt:
            Jd=jac(sd,o,True,'direct'); line+=f'   direct path sigma {np.linalg.svd(Jd,compute_uv=False)[0]:6.3f}  via estimator sigma {np.linalg.svd(J-Jd,compute_uv=False)[0]:6.3f}'
            e=mlp(sd,'estimator',o); line+=f'  |est out| rms {np.sqrt((e**2).mean()):.3f}'
            # large last_action probe
            o2=o.copy(); o2[330:450]=10.0; e2=mlp(sd,'estimator',o2); line+=f'  rms@la=10 {np.sqrt((e2**2).mean()):.2f}'
        print(line)
