"""Reprice a replay under both weight sets of the abduction, action rate and smoothness terms, section 3.6.

The three terms are recomputed from the dumped joint angles and raw actions, the abduction as the L1 sum (weight
-0.5, the baseline's RewardsCfg) or the squared sum (weight -5.0, CoptRewardsCfg C3b), the action rate as the
sum of squared first differences (-0.01 or -0.05) and the smoothness as the sum of squared second differences
(-0.01 or -0.075), each a rate per second as rewards.npy stores them. Every other term is taken as dumped, its
weight being the same in both runs. Valid steps as in replay_stats.py.
Usage: python3 reprice.py <eval root> <replay> [...]"""
import glob, os, sys
import numpy as np
for name in sys.argv[2:]:
    ddir = glob.glob(os.path.join(sys.argv[1], name, "baseline_design", "model_*", "data", "42"))[0]
    d = np.load(os.path.join(ddir, "dump.npy"), allow_pickle=True).item()
    r = np.load(os.path.join(ddir, "rewards.npy"), allow_pickle=True).item()
    dt = d["step_dt"]; T, N, _ = d["joint_positions"].shape
    dones = d["episode_dones"].astype(bool); term = d["episode_terminated"].astype(bool)
    valid = np.ones((T, N), bool); since = np.zeros(N)
    for t in range(T):
        since = np.where(dones[t], 0, since + 1); valid[t] = since * dt >= 1.0
    valid[: int(1.0 / dt)] = False; valid &= ~term.any(0)[None]; valid[:2] = False
    q0 = np.array(d["default_joint_pos"]); q0 = q0[0] if q0.ndim == 2 else q0
    dev = d["joint_positions"][..., 0:4] - q0[0:4]
    a = d["joint_action_raw"]
    rate = np.zeros((T, N)); smooth = np.zeros((T, N))
    rate[1:] = ((a[1:] - a[:-1]) ** 2).sum(-1); smooth[2:] = ((a[2:] - 2 * a[1:-1] + a[:-2]) ** 2).sum(-1)
    raw = {"abad_l1": np.abs(dev).sum(-1), "abad_l2": (dev ** 2).sum(-1), "rate": rate, "smooth": smooth}
    others = sum(v for k, v in r.items() if k not in ("_weights", "total_reward", "pen_abad_deviation", "pen_action_rate", "pen_action_smoothness"))
    base_w = -0.5 * raw["abad_l1"] - 0.01 * rate - 0.01 * smooth
    new_w = -5.0 * raw["abad_l2"] - 0.05 * rate - 0.075 * smooth
    print(f"{name:22s} others {others[valid].mean():7.3f}/s  three terms, baseline weights {base_w[valid].mean():7.3f}/s, "
          f"new weights {new_w[valid].mean():7.3f}/s  total, baseline weights {(others + base_w)[valid].mean():7.3f}/s, new weights {(others + new_w)[valid].mean():7.3f}/s")
