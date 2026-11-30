"""Reproduces every number quoted in /ws/plans/copt_improvement.md sections 3 and 4.

Run from this directory, with PYTHONPATH carrying pandas (e.g. /ws/scratch/pylib) for the design tables:
    python3 scripts/report.py > tables/report.txt
Reads tb/<run>/<tag>.csv (scalar dumps made by scripts/tb_dump.py), the design CSVs and checkpoints under
/ws/IsaacLab/logs/rsl_rl/ while those exist. The checkpoint and design sections are skipped if the runs are gone.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))
import numpy as np
from lib import S, win
BN, BO, BL = 'copt_moral_2026-11-24_07-56-38', 'copt_moral_2026-11-19_07-34-34', 'copt_moral_2026-10-26_04-55-55'
QN, QA, QR = 'quadruped_copt_2026-11-24_07-35-34', 'quadruped_copt_2026-11-23_10-24-16', 'quadruped_copt_2026-10-23_10-36-49'
def row(vals): return ' '.join(f'{v:9.3g}' for v in vals)
def hdr(tags): return ' '.join(t.split('/')[-1][:9].rjust(9) for t in tags)

print('## R1 biped, per-iteration record around the first swap')
tags = ['Train/mean_reward', 'Train/mean_episode_length', 'Loss/value_function', 'Loss/surrogate', 'Loss/symmetry',
        'Loss/learning_rate', 'Episode_Termination/base_height', 'Episode_Termination/time_out', 'Curriculum/modify_push_force']
for r in (BN, BO):
    print('#', r); print('it    ' + hdr(tags))
    for it in [380, 385, 389, 395, 399, 400, 401, 402, 403, 405, 410, 420]:
        print(f'{it:<5d} ' + row([win(r, t, it, it) for t in tags]))

print('\n## R2 biped, per-generation means over iterations 400g+50 to 400g+399 (learning rate as median)')
tags = ['Train/mean_reward', 'Train/mean_episode_length', 'Loss/value_function', 'Loss/model_estimation_loss',
        'Loss/entropy', 'Policy/mean_noise_std', 'Loss/learning_rate', 'Episode_Termination/time_out']
for r in (BN, BO, BL):
    print('#', r); print('gen   ' + hdr(tags))
    for g in range(0, 25):
        print(f'{g:<5d} ' + row([win(r, t, 400*g+50, 400*g+399, np.median if 'learning' in t else np.mean) for t in tags]))

print('\n## R3 biped, the first update after a swap')
tags = ['Loss/surrogate', 'Loss/symmetry', 'Loss/value_function', 'Loss/learning_rate', 'Train/mean_episode_length']
for r in (BN, BO):
    print('#', r)
    for s in [400, 800, 2000, 2400, 3600]:
        pre = [win(r, t, s-10, s-1) for t in tags]; post = [win(r, t, s, s) for t in tags]
        print(f' swap {s}: surrogate {pre[0]:.4f} -> {post[0]:.4f}, mirror {pre[1]:.4f} -> {post[1]:.4f}, '
              f'value {pre[2]:.2f} -> {post[2]:.2f}, lr after update {post[3]:.2e}, '
              f'episode length 5 to 49 its after {win(r, tags[4], s+5, s+49):.0f}')

print('\n## R4 value loss spikes in the random phase')
for r, lim in [(BN, 7600), (BO, 6000), (BL, 6000), (QN, 3600), (QR, 3600)]:
    s, v = S(r, 'Loss/value_function'); m = s < lim; s, v = s[m], v[m]
    post = (s % 400) < 5
    print(f'{r} it<{lim}: median {np.median(v):.2f}, p99 {np.percentile(v, 99):.1f}, max {v.max():.0f}, '
          f'its>50 {(v > 50).sum()}, of which within 5 its after a swap {(v[post] > 50).sum()}')

print('\n## R5 quadruped, the opening of generation 0')
tags = ['Train/mean_reward', 'Policy/mean_noise_std', 'Loss/learning_rate', 'Loss/value_function',
        'Episode_Reward/feet_air_time', 'Episode_Reward/rew_lin_vel_xy']
for r in (QN, QA, QR):
    print('#', r); print('its        ' + hdr(tags))
    for a, b in [(0, 9), (10, 49), (50, 99), (100, 199), (200, 299), (300, 399)]:
        print(f'{a:>4d}-{b:<5d} ' + row([win(r, t, a, b, np.median if 'learning' in t else np.mean) for t in tags]))

print('\n## R6 quadruped, per generation')
tags = ['Train/mean_reward', 'Loss/value_function', 'Loss/model_estimation_loss', 'Loss/entropy',
        'Policy/mean_noise_std', 'Loss/learning_rate', 'Episode_Termination/base_contact', 'Episode_Reward/rew_lin_vel_xy']
for r in (QN, QA, QR):
    print('#', r); print('gen   ' + hdr(tags))
    for g in range(0, 10):
        print(f'{g:<5d} ' + row([win(r, t, 400*g+50, 400*g+399, np.median if 'learning' in t else np.mean) for t in tags]))

print('\n## R7 quadruped, swap shock ratios (first update over the ten before)')
for r in (QN, QR):
    for s in [400, 800, 1200, 1600, 2000]:
        print(f'{r} swap {s}: surrogate x{win(r,"Loss/surrogate",s,s)/win(r,"Loss/surrogate",s-10,s-1):.1f}, '
              f'mirror x{win(r,"Loss/symmetry",s,s)/win(r,"Loss/symmetry",s-10,s-1):.1f}')

print('\n## R8 filter refusals per sampling')
for r, tags in [(BN, ['CMAES/filter/refused/ActuatorAdequacyFilter', 'CMAES/filter/refused/StandingFilter', 'CMAES/filter/rounds']),
                (QN, ['CMAES/filter/refused/ActuatorAdequacyFilter', 'CMAES/filter/rounds'])]:
    print('#', r)
    s0, _ = S(r, tags[0])
    for st in s0:
        print(f' {int(st):6d} ' + ' '.join(f'{t.split("/")[-1]}={win(r, t, st, st):.0f}' for t in tags))

L = '/ws/IsaacLab/logs/rsl_rl/'
if os.path.isdir(L + 'copt_moral/2026-11-24_07-56-38'):
    from designs import gens
    from ptload import load
    print('\n## R9 design boxes per generation, min and max of each geometry parameter')
    geo = ['thigh_length_scale', 'shank_length_scale', 'thigh_bend_offset', 'knee_bend_offset']
    for run in ['copt_moral/2026-11-19_07-34-34', 'copt_moral/2026-11-24_07-56-38',
                'quadruped_copt/2026-10-23_10-36-49', 'quadruped_copt/2026-11-24_07-35-34']:
        G = gens(run); print('#', run)
        for g in [0, 1, 2, 5, 8, 14]:
            if g in G:
                d = G[g]
                print(f' g{g:2d} ' + ' '.join(f'{c}[{d[c].min():.3f},{d[c].max():.3f}]' for c in geo) + ' picks '
                      + ' '.join(f"{j}:{d[j+'_actuator'].nunique()}" for j in ['abad', 'hip', 'knee', 'ankle'] if j+'_actuator' in d))
    print('\n## R10 actuator values outside every earlier generation, and the reward after the swap')
    from novelty import run as novelty_run
    novelty_run('copt_moral/2026-11-24_07-56-38', BN, ['abad', 'hip', 'knee', 'ankle'], 19)
    novelty_run('copt_moral/2026-11-19_07-34-34', BO, ['abad', 'hip', 'knee', 'ankle'], 15)
    novelty_run('quadruped_copt/2026-11-24_07-35-34', QN, ['abad', 'hip', 'knee'], 9)
    print('\n## R11 the actor first layer, actuator columns')
    from firstlayer import report as fl_report
    fl_report('copt_moral/2026-11-24_07-56-38', [399, 799, 3599, 7599])
    sd = load(L + 'quadruped_copt/2026-11-24_07-35-34/model_399.pt')['model_state_dict']
    W = sd['actor.0.weight']; P = W.shape[1] - 60 - sd['estimator.6.weight'].shape[0]; Wa = W[:, P:P+60]
    d0 = gens('quadruped_copt/2026-11-24_07-35-34')[0].iloc[0]
    x = np.array([d0[f'{j}_actuator_{k}'] for k in ['effort_limit', 'velocity_limit', 'housing_mass', 'housing_radius', 'housing_length']
                  for j in ['abad', 'hip', 'knee'] for _ in range(4)], float)
    print(f'quadruped it399: actor in {W.shape[1]}, actuator row norm median {np.median(np.linalg.norm(Wa, axis=1)):.3f} '
          f'(uniform init expects {np.sqrt(60/(3*W.shape[1])):.3f}), donor preact median {np.median(np.abs(Wa@x)):.2f}, '
          f'p95 {np.percentile(np.abs(Wa@x), 95):.2f}, bias median {np.median(np.abs(sd["actor.0.bias"])):.3f}, sum|x| {x.sum():.0f}')
    print('\n## R12 first layer units held in the ELU flat region by the actuator offset at the donor')
    for run, groups, per, P, its in [('quadruped_copt/2026-11-24_07-35-34', ['abad', 'hip', 'knee'], 4, 480, [399, 799, 1199, 1599]),
                                     ('copt_moral/2026-11-24_07-56-38', ['abad', 'hip', 'knee', 'ankle'], 2, 360, [399, 799])]:
        d0 = gens(run)[0].iloc[0]
        x = np.array([d0[f'{j}_actuator_{k}'] for k in ['effort_limit', 'velocity_limit', 'housing_mass', 'housing_radius', 'housing_length']
                      for j in groups for _ in range(per)], float)
        for it in its:
            sd = load(f'{L}{run}/model_{it}.pt')['model_state_dict']; W = sd['actor.0.weight']
            off = W[:, P:P+len(x)] @ x + sd['actor.0.bias']; spread = np.linalg.norm(W[:, :P], axis=1)
            print(f'{run} it{it}: offset < -2 in {(off < -2).mean():.2f} of units, below -1 even at +2 sigma of the '
                  f'proprioceptive pre-activation in {((off + 2*spread) < -1).mean():.2f}')
    print('\n## R13 the critic first layer, column norms over the initial norm, actuator columns against the rest')
    for run, A_, its in [('copt_moral/2026-11-24_07-56-38', 40, [399, 3999]), ('quadruped_copt/2026-11-24_07-35-34', 60, [399, 1599])]:
        for it in its:
            W = load(f'{L}{run}/model_{it}.pt')['model_state_dict']['critic.0.weight']
            n = W.shape[1]; c = np.linalg.norm(W, axis=0) / np.sqrt(W.shape[0] / (3 * n))
            print(f'{run} it{it}: actuator columns median {np.median(c[n-A_:]):.2f}, other columns median '
                  f'{np.median(c[:n-A_]):.2f}, 90th percentile {np.percentile(c[:n-A_], 90):.2f}')
