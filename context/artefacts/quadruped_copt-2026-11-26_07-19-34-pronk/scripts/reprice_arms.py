"""Reprice the donor replays under the reward weights of the phase 1 arms, plans/quadruped_copt_improvement3.md 4.4.

Every term of rewards.npy is a rate per second linear in its weight, so a weight multiplied by f adds (f - 1) times
the term's dumped rate. The base is the total under the new run's weights, the last column of reprice.txt, and the
dumped rates are the reward_rate of replays.jsonl, both from the run's own weights for the four terms changed here,
which are the same in the three runs (envdiff_base_new.txt, envdiff_prev_new.txt).
Usage: python3 reprice_arms.py  (from the artefact directory) -> reprice_arms.txt on stdout.
"""
import json

REPLAYS = {"R6": "base2000_donorown", "R7": "base8000_donorown", "R11": "prev799_donor", "R15": "prev2399_donor",
           "R18": "new2399_donor", "R2": "new7599_donor"}
ARMS = {
    "new weights": {},
    "pen_ang_vel_xy x4": {"pen_ang_vel_xy": 4},
    "pen_lin_vel_z x2": {"pen_lin_vel_z": 2},
    "pen_foot_landing_vel x2": {"pen_foot_landing_vel": 2},
    "feet_air_time x1.5": {"feet_air_time": 1.5},
    "pen_joint_accel x2": {"pen_joint_accel": 2},
    "P1a": {"pen_ang_vel_xy": 4, "pen_lin_vel_z": 2, "pen_foot_landing_vel": 2, "feet_air_time": 1.5},
    "P1b": {"pen_ang_vel_xy": 4, "pen_foot_landing_vel": 2, "feet_air_time": 1.5},
}

rows = {r["replay"]: r for r in map(json.loads, open("replays.jsonl"))}
base = {line.split()[0]: float(line.split()[-1].rstrip("/s")) for line in open("reprice.txt")}
print("arm".ljust(26) + "".join(k.rjust(8) for k in REPLAYS) + "   R6-R18  R6-R15 R15-R18")
for arm, factors in ARMS.items():
    t = {k: base[v] + sum((f - 1) * rows[v]["reward_rate"][n] for n, f in factors.items()) for k, v in REPLAYS.items()}
    print(arm.ljust(26) + "".join(f"{t[k]:8.2f}" for k in REPLAYS)
          + f"  {t['R6'] - t['R18']:7.2f} {t['R6'] - t['R15']:7.2f} {t['R15'] - t['R18']:7.2f}")
print("\nper term rate per second at the run's own weight")
for n in ("pen_ang_vel_xy", "pen_lin_vel_z", "pen_foot_landing_vel", "feet_air_time", "pen_joint_accel"):
    print(n.ljust(26) + "".join(f"{rows[v]['reward_rate'][n]:8.3f}" for v in REPLAYS.values()))
