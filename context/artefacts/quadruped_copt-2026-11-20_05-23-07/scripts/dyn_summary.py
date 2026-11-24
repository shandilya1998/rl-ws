import pandas as pd, numpy as np, glob, re, sys
tag = sys.argv[1] if len(sys.argv) > 1 else ''
D = pd.concat([pd.read_csv(f) for f in glob.glob(f'dyn{tag}_ch_*.csv')])
D['run'] = np.where(D.path.str.contains('2026-11-20'), 'actuator', 'baseline')
D['generation'] = D.path.str.extract(r'gen_(\d+)').astype(int)
D['individual'] = D.path.str.extract(r'individual_(\d+)\.xml').astype(int)
D.to_csv(f'dyn{tag}_all.csv', index=False)
cols = ['fell', 'h_ratio_mean', 'pitch_mean_deg', 'pitch_absmax_deg', 'roll_absmax_deg', 'hip_err_mean', 'knee_err_mean',
        'hip_sat_frac', 'knee_sat_frac', 'abad_sat_frac', 'hip_over_vlim_frac', 'knee_over_vlim_frac']
for (run, test), g in D.groupby(['run', 'test']):
    print(f'\n== {run} {test} n={len(g)} fell={g.fell.mean():.3f}')
    print(g[cols[1:]].quantile([0.05, 0.5, 0.95]).round(3).to_string())
    print('spread (p95-p5) h_ratio %.3f pitch %.2f deg' % (g.h_ratio_mean.quantile(.95) - g.h_ratio_mean.quantile(.05), g.pitch_mean_deg.quantile(.95) - g.pitch_mean_deg.quantile(.05)))
A = pd.read_csv('new_designs_all.csv')
a = D[D.run == 'actuator'].copy(); a['iteration'] = 400 * (a.generation + 1) - 1
m = a.merge(A[['iteration', 'individual', 'abad_actuator', 'hip_actuator', 'knee_actuator', 'total_mass']], on=['iteration', 'individual'])
m.to_csv(f'dyn{tag}_actuator_merged.csv', index=False)
t = m[m.test == 'trot']
for g in ('hip', 'knee'):
    print(f'\n trot by {g} pick')
    print(t.groupby(f'{g}_actuator').agg(n=('fell', 'size'), fell=('fell', 'mean'), h=('h_ratio_mean', 'median'), pitch=('pitch_mean_deg', 'median'),
          err=(f'{g}_err_mean', 'median'), sat=(f'{g}_sat_frac', 'median'), overv=(f'{g}_over_vlim_frac', 'median')).sort_values('fell').round(3).to_string())
print('\n trot fell / h by generation'); print(t.groupby('generation').agg(fell=('fell', 'mean'), h_p05=('h_ratio_mean', lambda x: x.quantile(.05)), h_med=('h_ratio_mean', 'median'),
      pitch_sd=('pitch_mean_deg', 'std')).round(3).T.to_string())
b = D[(D.run == 'baseline') & (D.test == 'trot')]
print(b.groupby('generation').agg(fell=('fell', 'mean'), h_p05=('h_ratio_mean', lambda x: x.quantile(.05)), h_med=('h_ratio_mean', 'median'), pitch_sd=('pitch_mean_deg', 'std')).round(3).T.to_string())
