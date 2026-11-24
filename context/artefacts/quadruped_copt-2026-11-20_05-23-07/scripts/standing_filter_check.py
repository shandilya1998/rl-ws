"""Apply co_optimisation.utils.filters.StandingFilter, at the BipedCMAESCfg defaults, to every emitted
generation of a run, and report per generation how many designs it would refuse and why.
Usage: python standing_filter_check.py <run_dir> <tag> <out_csv>
"""
import sys, glob, re, numpy as np, pandas as pd
sys.path.insert(0, '/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/utils')
import filters as F
run, tag, out = sys.argv[1:4]
flt = F.StandingFilter('quadruped', num_positions=16, num_torques=16, max_failure_fraction=0.25,
                       position_fraction=0.25, torque_fraction=(0.5, 1.0), soft_limit_factor=0.9, seed=0)
rows = []
for gdir in sorted(glob.glob(f'{run}/copt_usds/gen_*')):
    files = sorted(glob.glob(f'{gdir}/individual_*.xml'))
    r = flt.evaluate(files)
    posed = r['posed']                                   # (D, S)
    held_any = (r['load'].max(-1)[..., None] <= flt.ceilings)  # (D, S, T)
    for d, f in enumerate(files):
        rows.append({'run': tag, 'generation': int(gdir[-4:]), 'individual': int(re.findall(r'individual_(\d+)', f)[0]),
                     'failure_fraction': r['failure_fraction'][d], 'refused': r['failure_fraction'][d] > flt.max_failure_fraction,
                     'posed_fraction': posed[d].mean(), 'max_load_any_stance': r['load'][d].max(),
                     'median_peak_load': np.median(r['load'][d].max(-1))})
df = pd.DataFrame(rows); df.to_csv(out, index=False)
s = df.groupby('generation').agg(n=('refused', 'size'), refused=('refused', 'sum'), ff_mean=('failure_fraction', 'mean'),
                                 ff_max=('failure_fraction', 'max'), posed_min=('posed_fraction', 'min'))
print(tag); print(s.round(3).to_string())
