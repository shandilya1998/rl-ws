"""Gait, actuation, value and estimator statistics of the replays of plans/quadruped_copt_improvement3.md 3.5.

Usage: python3 replay_stats.py <eval root> <replay name> [...]  -> one JSON object per replay on stdout.

Each replay directory holds baseline_design/model_<n>/data/42/{dump,rewards}.npy written by play.py with
--dump_policy_io. Contact is a foot force norm above 1 N. Steps within 1 s of any reset and environments that
terminate are excluded from the gait statistics. The contact correlation of a leg pair is the Pearson correlation
of the two contact indicators over the valid steps, +1 for feet that land and lift together and -1 for feet in
antiphase, so a trot reads +1 on the diagonals and -1 on the lateral pairs, a pronk +1 everywhere, a bound +1 on
the lateral pairs and -1 on the diagonals and fore and aft pairs. The realised return is the discounted sum of
the per step reward total_reward (rewards.npy stores total_reward per step and every term as a rate per second) with gamma 0.99, computed only
where 300 further steps of the same episode exist, the remainder 0.99^300 = 0.05 of the tail being ignored.
"""
import glob, json, os, sys
import numpy as np

LEGS = ["FR", "FL", "RR", "RL"]
PAIRS = {"lateral_front": (0, 1), "lateral_rear": (2, 3), "diagonal_FR_RL": (0, 3), "diagonal_FL_RR": (1, 2),
         "ipsi_right": (0, 2), "ipsi_left": (1, 3)}
GAMMA, HORIZON = 0.99, 300


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def stats(root, name):
    # A replay name, or a path relative to root of a data directory holding dump.npy directly.
    direct = os.path.join(root, name)
    ddir = direct if os.path.exists(os.path.join(direct, "dump.npy")) else \
        glob.glob(os.path.join(root, name, "baseline_design", "model_*", "data", "42"))[0]
    d = np.load(os.path.join(ddir, "dump.npy"), allow_pickle=True).item()
    r = np.load(os.path.join(ddir, "rewards.npy"), allow_pickle=True).item()
    dt = d["step_dt"]
    T, N, J = d["joint_positions"].shape
    dones = d["episode_dones"].astype(bool); term = d["episode_terminated"].astype(bool)
    valid = np.ones((T, N), bool); since = np.zeros(N)
    for t in range(T):
        since = np.where(dones[t], 0, since + 1)
        valid[t] = since * dt >= 1.0
    valid[: int(1.0 / dt)] = False
    good = ~term.any(axis=0)
    vg = valid & good[None]
    order = [d["feet_names"].index(f"foot_{l}_Link") for l in LEGS]
    contact = np.linalg.norm(d["feet_contact_forces"], axis=-1)[:, :, order] > 1.0  # (T, N, 4)
    out = {"replay": name, "terminated_envs": int((~good).sum()), "falls_per_env_minute": float(term.sum() / N / (T * dt / 60))}
    # gait
    td = (~contact[:-1] & contact[1:]) & vg[1:, :, None]
    out["touchdowns_per_s_per_foot"] = float(td.sum() / (vg[1:].sum() * 4) / dt)
    out["duty_factor"] = float(contact[vg].mean())
    out["all_airborne"] = float((~contact).all(-1)[vg].mean())
    out["all_four_down"] = float(contact.all(-1)[vg].mean())
    out["contact_corr"] = {k: corr(contact[..., i][vg].astype(float), contact[..., j][vg].astype(float)) for k, (i, j) in PAIRS.items()}
    # swing durations
    swings = []
    for e in np.where(good)[0]:
        for f in range(4):
            s = contact[:, e, f]; t0 = None
            for t in range(1, T):
                if s[t - 1] and not s[t]: t0 = t
                elif not s[t - 1] and s[t] and t0 is not None:
                    if valid[t0, e]: swings.append((t - t0) * dt)
                    t0 = None
    out["median_swing_s"] = float(np.median(swings)) if swings else float("nan")
    # base motion
    v = d["base_linear_velocity"]; w = d["base_angular_velocity"]
    out["forward_speed"] = float(v[..., 0][vg].mean())
    out["vz_rms"] = float(np.sqrt((v[..., 2] ** 2)[vg].mean()))
    # Phase 0 of plans/quadruped_copt_improvement3.md 4.3, over every environment from 1 s after each reset.
    out["vz_above_2_share"] = float((np.abs(v[..., 2]) > 2.0)[valid].mean())
    out["roll_pitch_rate_rms"] = float(np.sqrt((w[..., :2] ** 2).sum(-1)[vg].mean()))
    z = d["base_com_position"][..., 2]
    out["height_mean"] = float(z[vg].mean())
    # height oscillation at the gait frequency, peak to peak within 0.5 s windows
    out["height_p2p_0p5s"] = float(np.nanmean([np.ptp(z[t:t + 25, e]) for e in np.where(good)[0] for t in range(50, T - 25, 25)]))
    # actuation, the computed torque against the envelope the pick sets, available torque (T, N, 12, 2) = (min, max)
    tau = d["joint_computed_torque"]; av = d["joint_available_torque"]
    sat = (tau <= av[..., 0] + 1e-3) | (tau >= av[..., 1] - 1e-3)
    out["torque_saturated"] = {k: float(sat[..., s][vg].mean()) for k, s in (("abad", slice(0, 4)), ("hip", slice(4, 8)), ("knee", slice(8, 12)))}
    out["torque_abs_mean"] = {k: float(np.abs(d["joint_torques"][..., s])[vg].mean()) for k, s in (("abad", slice(0, 4)), ("hip", slice(4, 8)), ("knee", slice(8, 12)))}
    out["available_torque_max"] = {k: float(av[..., s, 1][vg].mean()) for k, s in (("abad", slice(0, 4)), ("hip", slice(4, 8)), ("knee", slice(8, 12)))}
    out["power_abs_W"] = float(np.abs(d["joint_powers"]).sum(-1)[vg].mean())
    a = d["joint_action_raw"]
    out["action_rms"] = float(np.sqrt((a ** 2)[vg].mean()))
    out["action_rate_rms"] = float(np.sqrt(((a[1:] - a[:-1]) ** 2)[vg[1:] & vg[:-1]].mean()))
    # abduction, signed outward, the right legs' positive angle being inward under the Unitree convention
    q = d["joint_positions"]; q0 = np.array(d["default_joint_pos"]); q0 = q0[0] if q0.ndim == 2 else q0
    sign = np.array([-1, 1, -1, 1])
    out["abad_outward_mean"] = [float(x) for x in ((q[..., 0:4] - q0[0:4]) * sign)[vg].mean(0)]
    # value against the realised return
    rew = r["total_reward"]  # (T, N), per step
    out["check_terms_dt_over_total"] = float(sum(v for k, v in r.items() if k not in ("_weights", "total_reward"))[vg].mean() * dt / rew[vg].mean())
    if "policy_value" in d:
        V = d["policy_value"][..., 0]
        G = np.full((T, N), np.nan)
        for e in range(N):
            for t in range(T - HORIZON):
                seg = dones[t:t + HORIZON, e]
                if seg[:-1].any():
                    continue
                G[t, e] = float((rew[t:t + HORIZON, e] * GAMMA ** np.arange(HORIZON)).sum())
        m = ~np.isnan(G) & good[None]
        out["value_mean"] = float(V[m].mean()); out["return_mean"] = float(G[m].mean())
        out["value_minus_return_mean"] = float((V - G)[m].mean())
        out["value_minus_return_rms"] = float(np.sqrt(((V - G)[m] ** 2).mean()))
        out["value_std_in_episode"] = float(np.mean([V[m[:, e], e].std() for e in range(N) if m[:, e].sum() > 10]))
        out["return_std_in_episode"] = float(np.mean([G[m[:, e], e].std() for e in range(N) if m[:, e].sum() > 10]))
    if "estimator_output" in d:
        err = d["estimator_output"] - d["estimator_target"]
        blocks = {"link_lengths": slice(0, 8), "mass": slice(8, 28), "inertia": slice(28, 208), "nominal_pose": slice(208, 216)}
        out["estimator_mse"] = {k: float((err[..., s] ** 2)[vg].mean()) for k, s in blocks.items()}
        out["estimator_target_var"] = {k: float(d["estimator_target"][..., s][vg].var(0).mean()) for k, s in blocks.items()}
    if "obs_actuatorRatioObs" in d:
        out["actuator_ratio_obs_env0"] = [round(float(x), 3) for x in d["obs_actuatorRatioObs"][-1, 0]]
    # per second reward budget over valid steps
    out["reward_rate"] = {k: float(v[vg].mean()) for k, v in r.items() if k != "_weights" and k != "total_reward"}
    out["total_reward_per_step"] = float(r["total_reward"][vg].mean())
    return out


if __name__ == "__main__":
    for n in sys.argv[2:]:
        try:
            print(json.dumps(stats(sys.argv[1], n)))
        except Exception as error:  # noqa: BLE001
            print(json.dumps({"replay": n, "error": repr(error)}))
