"""Joint space inertia of every emitted design, investigation 1 of plans/quadruped_copt_improvement3.md.

For each MJCF under <run>/copt_usds/gen_<g>/ the diagonal of MuJoCo's mass matrix at zero joint angles, the
nominal pose the generator builds, is the inertia of the subtree beyond each joint about its axis plus the
armature. The armature is set to 0.01 kg m^2, the value Isaac Lab writes for every catalogue pick
(params/env.yaml actuators.*.armature, catalogs/actuators.json armature_value), in place of the MJCF's 0.05.
The natural frequency and damping ratio follow from the run's gains Kp 40/40/50, Kd 1.2/1.1/0.9.
Usage: python3 inertia.py <run dir> <generation> [<generation> ...]  -> CSV rows on stdout.
"""
import sys, glob, csv, os
import numpy as np, mujoco
KP = {"abad": 40.0, "hip": 40.0, "knee": 50.0}; KD = {"abad": 1.2, "hip": 1.1, "knee": 0.9}
JN = {"abad": "_hip_joint", "hip": "_thigh_joint", "knee": "_calf_joint"}
run = sys.argv[1]
w = csv.writer(sys.stdout)
w.writerow(["generation", "individual", "total_mass", "leg_mass"] + [f"{k}_{c}" for c in ("M", "Mlink", "wn", "zeta") for k in KP])
for g in sys.argv[2:]:
    for xml in sorted(glob.glob(os.path.join(run, "copt_usds", f"gen_{int(g):04d}", "individual_*.xml"))):
        m = mujoco.MjModel.from_xml_path(xml); m.dof_armature[6:] = 0.01
        d = mujoco.MjData(m); d.qpos[:] = 0; d.qpos[3] = 1.0
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M)
        row = {}
        for k, suf in JN.items():
            ii = [M[i, i] for i in [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, l + suf)] for l in ("FR", "FL", "RR", "RL")]]
            row[k] = float(np.mean(ii))
        trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        total = float(m.body_mass.sum()); leg = (total - float(m.body_mass[trunk])) / 4  # per leg, housings included
        w.writerow([g, os.path.basename(xml)[11:15], f"{total:.3f}", f"{leg:.3f}"]
                   + [f"{row[k]:.5f}" for k in KP] + [f"{row[k] - 0.01:.5f}" for k in KP]
                   + [f"{np.sqrt(KP[k] / row[k]):.2f}" for k in KP] + [f"{KD[k] / (2 * np.sqrt(KP[k] * row[k])):.3f}" for k in KP])
