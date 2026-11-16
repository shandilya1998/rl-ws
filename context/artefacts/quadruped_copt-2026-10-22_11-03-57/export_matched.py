"""Matched iteration scalar table for quadruped_flat/2026-10-21_05-03-23, quadruped_flat/2026-10-21_11-13-05 and quadruped_copt/2026-10-22_11-03-57.
Each cell is the mean of the logged points within +-3 iterations of the stated iteration."""
import sys, csv, numpy as np
sys.path.insert(0, '/ws/scratch/tron1_ft/pylib')
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
L = '/ws/IsaacLab/logs/rsl_rl/'
runs = {'flat_2026-10-21_05-03-23': L + 'quadruped_flat/2026-10-21_05-03-23',
        'flat_leg_contact_2026-10-21_11-13-05': L + 'quadruped_flat/2026-10-21_11-13-05',
        'copt_2026-10-22_11-03-57': L + 'quadruped_copt/2026-10-22_11-03-57'}
its = [10, 50, 100, 200, 399, 400, 401, 800, 1500, 3000, 4500, 5000, 6000, 7000]
out = csv.writer(open(sys.argv[1], 'w', newline=''))
out.writerow(['run', 'tag'] + [f'it_{i}' for i in its])
for name, path in runs.items():
    ea = EventAccumulator(path, size_guidance={'scalars': 0}); ea.Reload()
    for t in sorted(ea.Tags()['scalars']):
        if t.startswith('Perf/'): continue
        a = np.array([[e.step, e.value] for e in ea.Scalars(t)])
        row = []
        for i in its:
            m = (a[:, 0] >= i - 3) & (a[:, 0] <= i + 3)
            row.append(f'{a[m, 1].mean():.6g}' if m.any() else '')
        out.writerow([name, t] + row)
