"""Whether the fitness penalty of a high knee load in runs B and G holds for the donor knee as for other picks."""
import sys, glob
sys.path.insert(0, '/ws/scratch/pylib')
import pandas as pd, numpy as np
rows = []
for run in ("2026-11-25_07-05-46", "2026-11-26_07-40-23"):
    for f in sorted(glob.glob(f"/ws/IsaacLab/logs/rsl_rl/copt_moral/{run}/designs/cmaes_generation_*.csv")):
        g = pd.read_csv(f)
        g = g.assign(z=(g.fitness - g.fitness.mean()) / (g.fitness.std() + 1e-9), gen=int(f[-8:-4]), run=run[:10])
        rows.append(g)
R = pd.concat(rows, ignore_index=True)
R["band"] = pd.cut(R.actuator_peak_load_knee, [0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6])
print(R.pivot_table(index="band", columns="knee_actuator", values="z", aggfunc=["count", "mean"], observed=True).round(2).to_string())
hi = R[R.actuator_peak_load_knee > 0.4]
print("\nknee load > 0.4 by run and generation span:", hi.groupby("run").gen.agg(["count", "min", "max"]).to_string())
print("\nsurvival of the bands:", R.groupby("band", observed=True).eval_survival.mean().round(3).to_dict())
