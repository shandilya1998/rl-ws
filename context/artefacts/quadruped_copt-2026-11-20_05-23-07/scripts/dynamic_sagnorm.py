"""Stand test of dynamic_analysis.py with sag normalised gains: Kp_g = Kp_donor_g * tau_static_g / tau_donor_g,
clipped to [1, kp_max_ratio] times the donor's, and Kd scaled by the square root of the same ratio so the damping
ratio is kept. Usage: python dynamic_sagnorm.py <out_csv> --list <file>"""
import sys, numpy as np, csv
import dynamic_analysis as DA
import filters as F
TAU_DONOR = None
def kp_ratio(path, cap):
    m = F.MjcfStatics(path); st = F.standing_statics([m], np.zeros((1, 1, 12)))
    tau = np.abs(st['torque'][0, 0]).reshape(4, 3).max(axis=0)
    return np.clip(tau / TAU_DONOR, 1.0, cap)
if __name__ == '__main__':
    donor = F.MjcfStatics('/ws/IsaacLab/logs/rsl_rl/quadruped_copt/2026-11-20_05-23-07/designs/base_design.xml')
    TAU_DONOR = np.abs(F.standing_statics([donor], np.zeros((1, 1, 12)))['torque'][0, 0]).reshape(4, 3).max(axis=0)
    out, paths = sys.argv[1], open(sys.argv[3]).read().split()
    KP0, KD0 = DA.KP.copy(), DA.KD.copy()
    rows = []
    for p in paths:
        r = np.tile(kp_ratio(p, 2.0), 4)
        DA.KP, DA.KD = KP0 * r, KD0 * np.sqrt(r)
        try:
            row = DA.run(p, 'stand', 0.0); row['kp_ratio_hip'] = r[1]; row['kp_ratio_knee'] = r[2]; rows.append(row)
        except Exception as e: print('fail', p, e, file=sys.stderr)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
