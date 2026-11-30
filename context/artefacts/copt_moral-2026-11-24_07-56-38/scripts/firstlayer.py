import sys; sys.path.insert(0,'.')
from ptload import load
from designs import gens
import numpy as np
L='/ws/IsaacLab/logs/rsl_rl/'
def actobs(row, order=('abad','hip','knee','ankle')):
    # term-major (effort, velocity, mass, radius, length), joint order assumed group-major pairs
    out=[]
    for k in ['effort_limit','velocity_limit','housing_mass','housing_radius','housing_length']:
        for j in order:
            out += [row[f'{j}_actuator_{k}']]*2
    return np.array(out, dtype=float)
def report(run, its, P=360, A=40):
    G=gens(run)
    for it in its:
        sd=load(f'{L}{run}/model_{it}.pt')['model_state_dict']
        W=sd['actor.0.weight']; Wp=W[:,:P]; Wa=W[:,P:P+A]; We=W[:,P+A:]
        g=(it+1)//400-1
        d0=G[0].iloc[0]; x0=actobs(d0)
        pre_a = Wa@x0
        # proprio contribution with unit-variance inputs: std = row norm
        print(f'{run} it{it}: |W_proprio| row-norm median {np.median(np.linalg.norm(Wp,axis=1)):.3f}, '
              f'|W_act| row-norm median {np.median(np.linalg.norm(Wa,axis=1)):.3f}, |W_est| {np.median(np.linalg.norm(We,axis=1)):.3f}; '
              f'act preact at donor: median |.| {np.median(np.abs(pre_a)):.2f}, 95% {np.percentile(np.abs(pre_a),95):.2f}; bias median |.| {np.median(np.abs(sd["actor.0.bias"])):.3f}')
        # shift for gen g+1 designs (the next generation it meets)
        if g+1 in G:
            X=np.stack([actobs(r) for _,r in G[g+1].iterrows()])
            dX=X-x0
            shift=np.abs(dX@Wa.T)  # (designs, units)
            nondonor=(np.abs(dX).sum(1)>1e-9)
            if nondonor.any():
                print(f'      next gen {g+1}: {nondonor.mean():.2f} of designs carry a non-donor pick; first-layer shift on them, median over units {np.median(shift[nondonor]):.2f}, mean over units of max design {shift[nondonor].max(0).mean():.2f}')
        # ratio proprio
        print(f'      std of first-layer preact from proprio (unit-var inputs) median {np.median(np.linalg.norm(Wp,axis=1)):.2f}')
if __name__ == "__main__":
    report("copt_moral/2026-11-24_07-56-38",[399,799,3599,3999,7599])
if __name__ == "__main__":
    sd=load(f"{L}copt_moral/2026-11-19_07-34-34/model_399.pt")['model_state_dict']; print('11-19 actor in', sd['actor.0.weight'].shape, 'proprio row norm', np.median(np.linalg.norm(sd['actor.0.weight'][:,:360],axis=1)))
