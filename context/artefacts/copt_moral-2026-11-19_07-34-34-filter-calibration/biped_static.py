"""Static scores of every emitted biped design of the three copt_moral runs, through the applied
ActuatorAdequacyFilter at the biped's stiffness and peak_factor 1, so that actuator_peak_load_<class> is the
static load ratio tau / forcerange on the all contact stance and actuator_sag_rad_<class> is tau / Kp."""
import sys, glob, re, numpy as np, pandas as pd
sys.path.insert(0, '/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/utils')
import filters as F
KP = {"abad": 55.0, "hip": 80.0, "knee": 60.0, "ankle": 10.0}   # environments/assets/config/solefoot_identified_cfg.py
f = F.ActuatorAdequacyFilter("biped", stiffness=KP)
R = '/ws/IsaacLab/logs/rsl_rl/copt_moral'
rows = []
for run in ('2026-10-23_08-31-17', '2026-10-26_04-55-55', '2026-11-19_07-34-34'):
    for gdir in sorted(glob.glob(f'{R}/{run}/copt_usds/gen_*')):
        files = sorted(glob.glob(f'{gdir}/individual_*.xml'))
        if not files: continue
        sc = f.scores(files)
        m = [F.MjcfStatics(p) for p in files]
        for d, p in enumerate(files):
            r = {'run': run, 'generation': int(gdir[-4:]), 'individual': int(re.findall(r'individual_(\d+)', p)[0]), 'mass': float(m[d].mass.sum())}
            r.update({k: v[d] for k, v in sc.items()})
            for k, cls in enumerate(('abad', 'hip', 'knee', 'ankle')):
                cols = [j for j, c in enumerate(m[d].joint_classes) if c == cls]
                r[f'limit_{cls}'] = float(m[d].limit[cols].max())
            rows.append(r)
pd.DataFrame(rows).to_csv('biped_static.csv', index=False)
print(len(rows))
