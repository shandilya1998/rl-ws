"""Per generation population composition against the training scalars of the generation it trained.
Usage: python3 scripts/generations.py <run dir> [<tb tag of the run, new by default>]  (design_parameters_<400g+399>.csv is generation g, trained over
iterations 400g to 400g+399). A pick is weak where its effort limit over the design's total mass is below half the
donor's for that joint, 1.49 N m/kg at abduction and hip and 2.22 at the knee, and slow where its velocity limit is
below 15 rad/s."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from lib import win
DONOR = {"abad": 23.62 / 15.85, "hip": 23.62 / 15.85, "knee": 35.24 / 15.85}
run = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "new"
print("gen,iters,mass_min,mass_mean,mass_max,share_weak,share_slow,share_heavy_gt16kg,reward,vloss,fall,air,linz,entropy")
for g in range(0, 40):
    p = os.path.join(run, "designs", f"design_parameters_{400 * g + 399}.csv")
    if not os.path.exists(p):
        break
    r = list(csv.DictReader(open(p)))
    m = np.array([float(x["total_mass"]) for x in r])
    weak = np.array([any(float(x[f"{j}_actuator_effort_limit"]) / float(x["total_mass"]) < 0.5 * DONOR[j] for j in DONOR) for x in r])
    slow = np.array([any(float(x[f"{j}_actuator_velocity_limit"]) < 15.0 for j in DONOR) for x in r])
    a, b = 400 * g + 50, 400 * g + 399
    sc = [win(tag, t, a, b) for t in ("Train/mean_reward", "Loss/value_function", "Episode_Termination/base_contact",
                                        "Episode_Reward/feet_air_time", "Episode_Reward/pen_lin_vel_z", "Loss/entropy")]
    print(f"{g},{400*g}-{400*g+399},{m.min():.1f},{m.mean():.1f},{m.max():.1f},{weak.mean():.2f},{slow.mean():.2f},{(m > 16).mean():.2f}," + ",".join(f"{v:.3g}" for v in sc))
