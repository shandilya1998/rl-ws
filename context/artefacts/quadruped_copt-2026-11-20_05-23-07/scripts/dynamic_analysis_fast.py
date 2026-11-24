"""Dynamic analysis of emitted quadruped designs under the simulator's own actuator model.

Each MJCF is simulated in MuJoCo with a floor, a 5 ms step and the 50 Hz target rate of the training task
(params/env.yaml, sim.dt 0.005 and decimation 4). The joint torque is computed in Python exactly as
environments/actuators/actuator_pd.py IdentifiedActuator does on top of Isaac Lab's DCMotor: the PD law at the
configuration gains, which no actuator pick changes (Kp 40, 40, 50 and Kd 1.2, 1.1, 0.9), the DC motor torque
speed envelope of the picked motor, and its static and viscous friction. The MJCF's own joint damping,
frictionloss and armature are replaced by the simulator's (armature 0.01, the value every catalogue entry carries).

Two design blind tests are run, the same joint targets being sent to every design as a policy that cannot see the
actuator would send them.
  stand : hold the nominal pose (all targets zero) for 2 s from a drop of 1 cm.
  trot  : a diagonal trot pattern about the nominal pose at a fixed frequency for 4 s, thigh swing amplitude A_h
          and knee flexion A_k during the swing half of each leg's cycle.
Usage: python dynamic_analysis.py <out_csv> <freq_hz> <xml> [<xml> ...]   or   --list <file_of_xml_paths>
"""
import sys, math, numpy as np, mujoco, xml.etree.ElementTree as ET
sys.path.insert(0, '/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/utils')
import filters as F

KP = np.array([40.0, 40.0, 50.0] * 4); KD = np.array([1.2, 1.1, 0.9] * 4)
ARMATURE, FS, FD, ACT_V = 0.01, 0.2, 0.02, 0.1
DT, DECIM = 0.005, 4
SAT_RATIO = 6.7                       # saturation_effort / effort_limit, every catalogue entry (actuator_sim_params.csv)
# velocity_limit by effort_limit, the effort limit identifying the pick uniquely (A1-ABAD and A1-HIP share all values)
VLIM = {5.0: 200.0, 7.0: 110.0, 12.0: 50.0, 23.622511: 30.0, 24.0: 38.0, 33.5: 21.0, 34.0: 25.0, 35.238: 20.0,
        38.0: 7.5, 40.0: 12.0, 48.0: 30.0, 50.0: 15.0, 360.0: 22.0}
SAT = {23.622511: 158.0, 35.238: 236.0}
A_H, A_K = 0.45, 0.90

def lookup(table, e):
    k = min(table, key=lambda x: abs(x - e)); return table[k] if abs(k - e) < 1e-3 else None

def load(path):
    root = ET.parse(path).getroot()
    opt = root.find('option'); opt.set('timestep', str(DT)); opt.set('iterations', '50')
    wb = root.find('worldbody')
    ET.SubElement(wb, 'geom', {'name': 'floor', 'type': 'plane', 'size': '20 20 0.1', 'friction': '0.8 0.005 0.0001'})
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    model.dof_armature[6:] = ARMATURE; model.dof_damping[6:] = 0.0; model.dof_frictionloss[6:] = 0.0
    model.actuator_forcerange[:] = [-1e6, 1e6]; model.actuator_ctrlrange[:] = [-1e6, 1e6]
    model.actuator_forcelimited[:] = 0; model.actuator_ctrllimited[:] = 0
    return model

def actuator_arrays(path):
    m = F.MjcfStatics(path)
    eff = m.limit.copy()
    vlim = np.array([lookup(VLIM, e) for e in eff]); sat = np.array([lookup(SAT, e) or SAT_RATIO * e for e in eff])
    st = F.standing_statics([m], np.zeros((1, 1, 12)))
    G = st['ground_rotation'][0, 0]; h = (G @ (st['body_position'][0, 0, 0] - st['ground_origin'][0, 0]))[2]
    return eff, vlim, sat, h, st['mass'][0]

def torque(q_t, q, qd, eff, vlim, sat):
    tau = KP * (q_t - q) - KD * qd
    v = np.clip(qd, -vlim * (1 + eff / sat), vlim * (1 + eff / sat))
    hi = np.minimum(sat * (1 - v / vlim), eff); lo = np.maximum(sat * (-1 - v / vlim), -eff)
    tc = np.clip(tau, lo, hi)
    sat_flag = np.abs(tc - tau) > 1e-6
    return tc - (FS * np.tanh(qd / ACT_V) + FD * qd), sat_flag

def run(path, test, freq):
    model = load(path); data = mujoco.MjData(model)
    eff, vlim, sat, h, mass = actuator_arrays(path)
    data.qpos[2] = h + 0.01; mujoco.mj_forward(model, data)
    T = 2.0 if test == 'stand' else 4.0
    n = int(T / DT); grp = np.arange(12) % 3
    rec = {k: [] for k in ('h', 'err', 'sat', 'over_v', 'pitch', 'roll', 'qd')}
    q_t = np.zeros(12)
    trunk_ids = [i for i in range(model.ngeom) if model.geom_bodyid[i] != 0 and model.body_rootid[model.geom_bodyid[i]] == 1]
    foot_bodies = {model.body(i).id for i in range(model.nbody) if model.body(i).name.startswith('foot')}
    fell = False
    for k in range(n):
        t = k * DT
        if test == 'trot' and k % DECIM == 0 and t > 0.5:
            for leg in range(4):
                phi = 0.0 if leg in (0, 3) else math.pi      # FR, RL and FL, RR
                s = math.sin(2 * math.pi * freq * (t - 0.5) + phi)
                q_t[3 * leg + 1] = A_H * s
                q_t[3 * leg + 2] = -A_K * max(0.0, math.cos(2 * math.pi * freq * (t - 0.5) + phi))
        q, qd = data.qpos[7:19].copy(), data.qvel[6:18].copy()
        tau, sf = torque(q_t, q, qd, eff, vlim, sat)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        w, x, y, z = data.qpos[3:7]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)); pitch = math.asin(max(-1, min(1, 2 * (w * y - z * x))))
        rec['h'].append(data.qpos[2]); rec['err'].append(np.abs(q_t - q)); rec['sat'].append(sf)
        rec['over_v'].append(np.abs(qd) > vlim); rec['pitch'].append(pitch); rec['roll'].append(roll); rec['qd'].append(np.abs(qd))
        if data.qpos[2] < 0.4 * h or abs(roll) > 1.0 or abs(pitch) > 1.0:
            fell = True; break
        for c in data.contact[:data.ncon]:
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            other = b2 if b1 == 0 else (b1 if b2 == 0 else None)
            if other is not None and other not in foot_bodies and model.body(other).name.startswith(('base', 'trunk')):
                fell = True
        if fell: break
    s0 = int(1.0 / DT)                                      # statistics after the first second
    E = np.array(rec['err'][s0:]) if len(rec['err']) > s0 else np.array(rec['err'])
    S = np.array(rec['sat'][s0:]) if len(rec['sat']) > s0 else np.array(rec['sat'])
    V = np.array(rec['over_v'][s0:]) if len(rec['over_v']) > s0 else np.array(rec['over_v'])
    QD = np.array(rec['qd'][s0:]) if len(rec['qd']) > s0 else np.array(rec['qd'])
    H = np.array(rec['h'][s0:]) if len(rec['h']) > s0 else np.array(rec['h'])
    P = np.array(rec['pitch'][s0:]) if len(rec['pitch']) > s0 else np.array(rec['pitch'])
    Rl = np.array(rec['roll'][s0:]) if len(rec['roll']) > s0 else np.array(rec['roll'])
    out = {'path': path, 'test': test, 'freq': freq, 'mass': mass, 'nominal_h': h, 'fell': fell,
           'h_ratio_mean': float(H.mean() / h), 'h_ratio_min': float(H.min() / h),
           'pitch_mean_deg': float(np.degrees(P.mean())), 'pitch_absmax_deg': float(np.degrees(np.abs(P).max())),
           'roll_absmax_deg': float(np.degrees(np.abs(Rl).max()))}
    for gi, g in enumerate(('abad', 'hip', 'knee')):
        cols = grp == gi
        out[f'{g}_err_mean'] = float(E[:, cols].mean()); out[f'{g}_sat_frac'] = float(S[:, cols].mean())
        out[f'{g}_over_vlim_frac'] = float(V[:, cols].mean()); out[f'{g}_qd_p95'] = float(np.quantile(QD[:, cols], 0.95))
        out[f'{g}_effort'] = float(eff[gi]); out[f'{g}_vlim'] = float(vlim[gi])
    return out

if __name__ == '__main__':
    import csv
    out, freq = sys.argv[1], float(sys.argv[2])
    paths = open(sys.argv[4]).read().split() if sys.argv[3] == '--list' else sys.argv[3:]
    rows = []
    for p in paths:
        for test in ('stand', 'trot'):
            try: rows.append(run(p, test, freq))
            except Exception as e: print('fail', p, test, e, file=sys.stderr)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
