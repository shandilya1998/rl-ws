import numpy as np
runs={'LL_1023':'tb_2026-10-23_08-31-17.npz','LL_1026':'tb_2026-10-26_04-55-55.npz','ALL_1119':'tb_2026-11-19_07-34-34.npz'}
D={k:np.load(v) for k,v in runs.items()}
def at(a,it,w=50):
    m=(a[:,0]>=it-w)&(a[:,0]<=it+w); return a[m,1].mean() if m.any() else np.nan
for k,d in D.items(): print(k, 'iters', d['Train|mean_reward'][0,0], d['Train|mean_reward'][-1,0])
its=[200,1000,2000,3000,4000,5000,6200,8000,10000,14000,18000]
tags=['Train|mean_reward','Train|mean_episode_length','Loss|value_function','Policy|mean_noise_std','Episode_Reward|rew_lin_vel_xy','Episode_Termination|base_contact','Episode_Reward|pen_flat_orientation','Episode_Reward|feet_air_time','Loss|learning_rate']
common=set.intersection(*[set(d.files) for d in D.values()])
print('%-40s'%'tag', *['%8d'%i for i in its])
for t in tags:
    if t not in common: print('missing',t); continue
    for k,d in D.items(): print('%-34s %-8s'%(t[:34],k), *['%8.3g'%at(d[t],i) for i in its])
