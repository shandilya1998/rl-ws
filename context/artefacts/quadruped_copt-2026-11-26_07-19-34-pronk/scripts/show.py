"""Compact print of replay_stats.py output. Usage: python3 scripts/show.py <jsonl>"""
import json, sys
for l in open(sys.argv[1]):
    d = json.loads(l)
    if "error" in d: print(d); continue
    c = d["contact_corr"]
    print(f"{d['replay'][-34:]:34s} td/s {d['touchdowns_per_s_per_foot']:.2f} duty {d['duty_factor']:.2f} air4 {d['all_airborne']:.2f} "
          f"front {c['lateral_front']:+.2f} rear {c['lateral_rear']:+.2f} diag {(c['diagonal_FR_RL']+c['diagonal_FL_RR'])/2:+.2f} "
          f"side {(c['ipsi_right']+c['ipsi_left'])/2:+.2f} vx {d['forward_speed']:.2f} vz {d['vz_rms']:.3f} rp {d['roll_pitch_rate_rms']:.2f} "
          f"P {d['power_abs_W']:.0f} da {d['action_rate_rms']:.2f} falls/min {d['falls_per_env_minute']:.2f}")
    print(f"{'':34s} sat {({k: round(v, 3) for k, v in d['torque_saturated'].items()})} abad_out {[round(x, 2) for x in d['abad_outward_mean']]} "
          f"V {d.get('value_mean', float('nan')):.1f} G {d.get('return_mean', float('nan')):.1f} "
          f"est_mass {d.get('estimator_mse', {}).get('mass', float('nan')):.4f} r/step {d['total_reward_per_step']:.3f}")
