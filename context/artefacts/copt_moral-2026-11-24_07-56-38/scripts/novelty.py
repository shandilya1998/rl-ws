import sys; sys.path.insert(0,'.')
from designs import gens
from lib import win
import numpy as np
def run(run, tb, groups, gmax):
    G=gens(run)
    seen={(j,k):set() for j in groups for k in ('effort_limit','velocity_limit')}
    lo={};hi={}
    print('=====',run)
    print('gen  new_vals  share_designs_outside_seen_range  max_rel_excursion  reward(it 400g+5..+49) / prev gen end   eplen')
    for g in sorted(G):
        if g>gmax: break
        d=G[g]; out=np.zeros(len(d),bool); exc=0.0; newv=[]
        for j in groups:
            for k in ('effort_limit','velocity_limit'):
                v=d[f'{j}_actuator_{k}'].astype(float).values
                if (j,k) in lo:
                    o=(v<lo[(j,k)]-1e-9)|(v>hi[(j,k)]+1e-9); out|=o
                    if o.any():
                        e=np.maximum(lo[(j,k)]-v, v-hi[(j,k)]).max()/max(hi[(j,k)],1e-9); exc=max(exc,e)
                        newv.append(f'{j}.{k[:3]}')
                lo[(j,k)]=min(lo.get((j,k),np.inf),v.min()); hi[(j,k)]=max(hi.get((j,k),-np.inf),v.max())
        r0=win(tb,'Train/mean_reward',400*g+5,400*g+49); rp=win(tb,'Train/mean_reward',400*g-50,400*g-1)
        el=win(tb,'Train/mean_episode_length',400*g+5,400*g+49)
        print(f'{g:3d}  {",".join(newv)[:40]:40s} {out.mean():.2f}  {exc:5.2f}   {r0:7.1f} / {rp:7.1f}   {el:6.0f}')
if __name__ == '__main__':
    run('copt_moral/2026-11-24_07-56-38','copt_moral_2026-11-24_07-56-38',['abad','hip','knee','ankle'],19)
    run('copt_moral/2026-11-19_07-34-34','copt_moral_2026-11-19_07-34-34',['abad','hip','knee','ankle'],15)
    run('quadruped_copt/2026-11-24_07-35-34','quadruped_copt_2026-11-24_07-35-34',['abad','hip','knee'],9)
    run('quadruped_copt/2026-11-23_10-24-16','quadruped_copt_2026-11-23_10-24-16',['abad','hip','knee'],15)
