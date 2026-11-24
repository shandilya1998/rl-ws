"""Static load analysis of every emitted design of two quadruped co-optimisation runs.

For each MJCF document the workspace's own vectorised statics (co_optimisation/utils/filters.py,
MjcfStatics and standing_statics) give the joint torques of a four foot stance at the nominal pose
(q = 0). From them we derive, per joint group, the static load ratio against the effort limit, the
trot peak load ratio under a half sine ground reaction of duty factor beta, and the steady state PD
sag tau / Kp in radians and in action units at the action scale of 0.25.
Usage: python static_analysis.py <run_dir> <tag> [<run_dir> <tag> ...]
"""
import sys, glob, os, re, math, numpy as np, pandas as pd
sys.path.insert(0, '/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/utils')
import filters as F

KP = {'abad': 40.0, 'hip': 40.0, 'knee': 50.0}      # quadruped_identified_cfg.py, unchanged by any pick
ACTION_SCALE = 0.25
BETA = 0.5                                            # trot duty factor
TROT_FACTOR = (math.pi / (8 * BETA)) / 0.25           # half sine peak per leg over the four foot share

def analyse(run, tag):
    rows = []
    gens = sorted(glob.glob(f'{run}/copt_usds/gen_*'))
    for gdir in gens:
        g = int(gdir[-4:])
        files = sorted(glob.glob(f'{gdir}/individual_*.xml'))
        if not files: continue
        models = [F.MjcfStatics(f) for f in files]
        st = F.standing_statics(models, np.zeros((len(models), 1, 12)))
        tau = np.abs(st['torque'][:, 0])                     # (D, 12)
        lim = np.stack([m.limit for m in models])            # (D, 12)
        G = st['ground_rotation'][:, 0]; p0 = st['body_position'][:, 0, 0] - st['ground_origin'][:, 0]
        h = np.einsum('dij,dj->di', G, p0)[:, 2]
        for d, f in enumerate(files):
            r = {'run': tag, 'generation': g, 'iteration_start': 400 * g, 'individual': int(re.findall(r'individual_(\d+)', f)[0]),
                 'mass': st['mass'][d], 'root_height': h[d], 'supported': bool(st['supported'][d, 0])}
            for k, grp in enumerate(('abad', 'hip', 'knee')):
                t = tau[d, k::3].max(); L = lim[d, k]
                r[f'{grp}_limit'] = L
                r[f'{grp}_tau_static'] = t
                r[f'{grp}_load_static'] = t / L
                r[f'{grp}_load_trot'] = TROT_FACTOR * t / L
                r[f'{grp}_sag_rad'] = t / KP[grp]
                r[f'{grp}_sag_action'] = t / KP[grp] / ACTION_SCALE
                r[f'{grp}_trot_sag_rad'] = TROT_FACTOR * t / KP[grp]
                r[f'{grp}_trot_pd_error_to_saturate'] = L / KP[grp]
            rows.append(r)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    args = sys.argv[1:]
    out = pd.concat([analyse(args[i], args[i + 1]) for i in range(0, len(args), 2)])
    out.to_csv('static_all.csv', index=False)
    print('trot factor', TROT_FACTOR)
