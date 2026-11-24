import sys, math, glob, re, numpy as np, pandas as pd
sys.path.insert(0, '/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/utils')
from filters import FilterBase, MjcfStatics, standing_statics, _stack
QP = dict(stiffness={'abad': 40.0, 'hip': 40.0, 'knee': 50.0}, peak_factor=math.pi / (8 * 0.5) / 0.25, max_peak_load={'hip': 1.0, 'knee': 1.0}, max_sag_rad={'hip': 0.10, 'knee': 0.16}, min_velocity={'hip': 8.5, 'knee': 15.0})
exec(open('actuator_filter_snippet.py').read())
f = ActuatorAdequacyFilter('quadruped', **QP)
for run, tag, lastgen in [('/ws/IsaacLab/logs/rsl_rl/quadruped_copt/2026-11-20_05-23-07', 'actuator', 22), ('/ws/IsaacLab/logs/rsl_rl/quadruped_copt/2026-10-26_04-55-55', 'baseline', 14)]:
    tot = ref = 0
    for g in range(0, 67):
        files = sorted(glob.glob(f'{run}/copt_usds/gen_{g:04d}/individual_*.xml'))
        if tag == 'actuator' and g > 65: continue
        if not files: continue
        recs = None
        if tag == 'actuator':
            csvf = f'{run}/designs/design_parameters_{400*(g+1)-1}.csv' if g <= 22 else f'{run}/designs/cmaes_generation_{g:04d}.csv'
            d = pd.read_csv(csvf).set_index('individual'); recs = [d.loc[int(re.findall(r'individual_(\d+)', p)[0])].to_dict() for p in files]
        r = f.filter(files, recs); tot += len(files); ref += len(r)
        if g == lastgen: print(tag, 'random phase refused', ref, 'of', tot, f'{ref/tot:.3f}')
    print(tag, 'all generations refused', ref, 'of', tot)
d = MjcfStatics('/ws/IsaacLab/logs/rsl_rl/quadruped_copt/2026-11-20_05-23-07/designs/base_design.xml')
p = '/ws/IsaacLab/logs/rsl_rl/quadruped_copt/2026-11-20_05-23-07/designs/base_design.xml'
print('donor refused', f.filter([p], [{'hip_actuator_velocity_limit': 30.0, 'knee_actuator_velocity_limit': 20.0}]))
bp = sorted(glob.glob('/ws/IsaacLab/logs/leg_contact_1199/copt_usds/gen_0003/individual_*.xml'))
fb = ActuatorAdequacyFilter('biped')            # no thresholds, scores only
sc = fb.scores(bp); print('biped documents', len(bp), {k: (round(min(v), 3), round(max(v), 3)) for k, v in sc.items()})
