"""Consolidated factor analysis of quadruped_copt/2026-11-20_05-23-07 against 2026-10-26_04-55-55.

Reads the products of static_analysis.py, standing_filter_check.py, dynamic_analysis.py (2 Hz and 3 Hz),
dynamic_sagnorm.py, tb_dump.py and designs_hist.py from the working directory and prints every table that
plans/quadruped_copt_improvement2.md quotes. Run with PYTHONPATH holding numpy and pandas.
"""
import numpy as np, pandas as pd, math
pd.set_option('display.width', 250)
A = pd.read_csv('new_designs_all.csv')
S = pd.read_csv('static_all.csv')
S['phase'] = np.where(((S.run == 'actuator') & (S.generation <= 22)) | ((S.run == 'baseline') & (S.generation <= 14)), 'random', 'cmaes')
Fpk = math.pi / (8 * 0.5) * S.mass * 9.81
S['hip_dx_max'] = S.hip_limit / Fpk
print('== 1. static, by run and phase')
for (run, ph), g in S.groupby(['run', 'phase']):
    over = (g[['hip_load_trot', 'knee_load_trot', 'abad_load_trot']] > 1)
    print(run, ph, len(g), g[['mass', 'knee_sag_rad', 'hip_sag_rad', 'knee_load_trot', 'hip_dx_max']].quantile([.05, .5, .95, 1]).round(3).to_dict('list'),
          'over hip %.3f knee %.3f any_hip_knee %.3f' % (over.hip_load_trot.mean(), over.knee_load_trot.mean(), over[['hip_load_trot', 'knee_load_trot']].any(axis=1).mean()),
          'hip_dx<0.15 %.3f' % (g.hip_dx_max < 0.15).mean())
print('\n== 2. StandingFilter split')
for tag in ('actuator', 'baseline'):
    d = pd.read_csv(f'sf_{tag}_split.csv'); d = d[d.generation <= (22 if tag == 'actuator' else 14)]
    print(tag, len(d), 'refused', int(d.refused.sum()), 'geometry', int(d.refused_geom_only.sum()), 'torque', int(d.refused_by_torque.sum()))
print('\n== 3. dynamic, stand and trot 2 Hz, and trot 3 Hz')
for f in ('dyn_all.csv', 'dyn3_all.csv'):
    D = pd.read_csv(f); D = D[D.generation <= D.run.map({'actuator': 22, 'baseline': 14})]
    print(f, D.groupby(['run', 'test']).agg(n=('fell', 'size'), fell=('fell', 'mean'), h_sd=('h_ratio_mean', 'std'), h_p05=('h_ratio_mean', lambda x: x.quantile(.05)), h_p95=('h_ratio_mean', lambda x: x.quantile(.95)),
          pitch_sd=('pitch_mean_deg', 'std'), pitch_p05=('pitch_mean_deg', lambda x: x.quantile(.05)), pitch_p95=('pitch_mean_deg', lambda x: x.quantile(.95))).round(3).to_string(), sep='\n')
M3 = pd.read_csv('dyn3_actuator_merged.csv'); t3 = M3[M3.test == 'trot']
print(t3.groupby('knee_actuator').agg(n=('fell', 'size'), err=('knee_err_mean', 'median'), sat=('knee_sat_frac', 'median'), overv=('knee_over_vlim_frac', 'median'), qd95=('knee_qd_p95', 'median')).round(3).to_string())
print('\n== 4. per generation and Spearman')
T = pd.read_csv('per_generation_actuator.csv'); print(T.round(3).to_string(index=False))
print(T.drop(columns='gen').corr(method='spearman').loc[['reward', 'ep_len', 'lin_track'], ['frac_overload', 'stand_fall', 'stand_h_sd', 'mass_sd']].round(2).to_string())
print('\n== 5. within generation CMA-ES fitness')
C = pd.read_csv('cmaes_fitness_static.csv')
for grp in ('abad', 'hip', 'knee'):
    print(grp, C.groupby(f'{grp}_actuator').agg(n=('fit_z', 'size'), fit_z=('fit_z', 'mean')).sort_values('fit_z').round(2).T.to_string())
print(C.groupby(pd.cut(C.overload, [0, 0.5, 0.75, 1, 1.5, 10])).agg(n=('fit_z', 'size'), fit_z=('fit_z', 'mean')).round(3).to_string())
print('\n== 6. geometry box against admissibility, random phase stand test')
m = pd.read_csv('random_phase_factors.csv')
print(m.groupby(['in_box', 'admissible']).agg(n=('fell', 'size'), fell=('fell', 'mean'), h_sd=('h_ratio_mean', 'std'), pitch_sd=('pitch_mean_deg', 'std')).round(3).to_string())
s = pd.read_csv('sf_actuator_split.csv'); mm = m.merge(s[['generation', 'individual', 'refused']], on=['generation', 'individual'])
c = mm[mm.fell]
print('collapsers', len(c), 'caught StandingFilter %.2f adequacy %.2f either %.2f' % (c.refused.mean(), (~c.admissible).mean(), (c.refused | ~c.admissible).mean()))
k = mm[~mm.refused & mm.admissible]; print('pass both n %d fell %.3f h_sd %.3f pitch_sd %.2f' % (len(k), k.fell.mean(), k.h_ratio_mean.std(), k.pitch_mean_deg.std()))
print('\n== 7. sag normalised gains, stand test')
N = pd.read_csv('dynsn_all.csv')
N = N.merge(mm[['generation', 'individual', 'admissible', 'refused']], on=['generation', 'individual'], how='left')
for run, g in N.groupby('run'): print(run, 'fell %.3f h_sd %.3f pitch_sd %.2f' % (g.fell.mean(), g.h_ratio_mean.std(), g.pitch_mean_deg.std()))
kk = N[(N.run == 'actuator') & N.admissible.fillna(False).astype(bool) & ~N.refused.fillna(True).astype(bool)]
print('actuator both filters, sag normalised: n %d fell %.3f h_sd %.3f' % (len(kk), kk.fell.mean(), kk.h_ratio_mean.std()))
print(N[N.run == 'actuator'][['kp_ratio_hip', 'kp_ratio_knee']].quantile([.5, .9, 1]).round(2).to_string())
