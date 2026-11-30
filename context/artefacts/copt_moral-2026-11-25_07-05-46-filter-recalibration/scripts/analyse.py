"""Calibration evidence for BipedALLCMAESCfg's ActuatorAdequacyFilter on the widened box.

Part 1 reads the four samples of sample.py, part 2 the CMA-ES records of runs copt_moral/2026-11-25_07-05-46 and
2026-11-26_07-40-23, whose every evaluated design carries its filter scores at peak_factor 2 and its fitness."""
import sys, glob
sys.path.insert(0, '/ws/scratch/pylib')
import numpy as np, pandas as pd
CUR = {"abad": 0.10, "hip": 0.10, "knee": 0.60}
C = ["abad", "hip", "knee", "ankle"]
def refused(d, load):
    r = np.zeros(len(d), bool)
    for c, t in load.items():
        r |= (d[f"actuator_peak_load_{c}"] > t).values
    return r
print("PART 1, sampled designs that pass StandingFilter, loads at peak_factor 2")
S = {}
for b in ("launch", "widened"):
    for m in ("donor", "shelf"):
        d = pd.read_csv(f"{b}_{m}.csv"); d = d[d.emitted & d.stands].copy(); S[b, m] = d
        q = {c: d[f"actuator_peak_load_{c}"].quantile([.5, .9, .99, 1.0]).round(3).tolist() for c in C}
        print(f" {b:8s} {m:6s} n={len(d):4d} refused by current {refused(d, CUR).mean():.3f}  "
              + "  ".join(f"{c} q50/90/99/max {q[c]}" for c in C))
print("\n donor designs refused by the current knee 0.60, by geometry, widened box")
d = S["widened", "donor"]; r = d.actuator_peak_load_knee > 0.60
print(f"  refused {r.sum()} of {len(d)}; their shank scale {d.shank_length_scale[r].describe().round(3).to_dict() if r.any() else '-'}")
for col in ("thigh_length_scale", "shank_length_scale", "knee_bend_offset", "thigh_bend_offset"):
    print(f"  knee load vs {col}: corr {np.corrcoef(d[col], d.actuator_peak_load_knee)[0,1]:+.2f}")
print("\n knee load of standing donor designs by shank scale bin, widened box")
d["sb"] = pd.cut(d.shank_length_scale, [0.5, 0.65, 0.85, 1.15, 1.35, 1.5])
print(d.groupby("sb", observed=True).actuator_peak_load_knee.describe()[["count", "50%", "max"]].round(3).to_string())
print("\n candidate knee thresholds, share refused of standing designs")
for t in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
    L = {**CUR, "knee": t}
    print(f"  knee {t:.2f}: " + "  ".join(f"{b}/{m} {refused(S[b, m], L).mean():.3f}" for b, m in S))
print("\nPART 2, CMA-ES designs of runs B and G, within generation fitness z")
rows = []
for run in ("2026-11-25_07-05-46", "2026-11-26_07-40-23"):
    for f in sorted(glob.glob(f"/ws/IsaacLab/logs/rsl_rl/copt_moral/{run}/designs/cmaes_generation_*.csv")):
        g = pd.read_csv(f)
        g["z"] = (g.fitness - g.fitness.mean()) / (g.fitness.std() + 1e-9); g["run"] = run[:10]
        rows.append(g)
R = pd.concat(rows, ignore_index=True)
print(f" {len(R)} designs; knee load range {R.actuator_peak_load_knee.min():.3f} to {R.actuator_peak_load_knee.max():.3f}")
for c in ("knee", "ankle", "hip", "abad"):
    R["bin"] = pd.qcut(R[f"actuator_peak_load_{c}"], 5, duplicates="drop")
    t = R.groupby("bin", observed=True).z.agg(["count", "mean"]).round(3)
    print(f" {c} load quintiles vs fitness z:", "  ".join(f"{iv.right:.3f}:{m:+.2f}" for iv, m in zip(t.index, t["mean"])))
print("\n knee load against fitness z, the designs nearest the current threshold")
for lo, hi in ((0.0, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6)):
    s = R[(R.actuator_peak_load_knee > lo) & (R.actuator_peak_load_knee <= hi)]
    print(f"  ({lo:.1f}, {hi:.1f}] n={len(s):5d} z={s.z.mean():+.2f}")
