import math, torch
VEC = (1.0, -1.0, 1.0)

PVEC = (-1.0, 1.0, -1.0)

CMD = (1.0, -1.0, -1.0)

GAIT = (-1.0, -1.0)

INERTIA9 = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0)

ROOT_VEL_W = (1.0, 1.0, 1.0, 1.0, 1.0, -1.0)

_CONSTANT_KINDS = {"vec": VEC, "pvec": PVEC, "cmd": CMD, "gait": GAIT, "root_vel_w": ROOT_VEL_W}

TERM_KINDS = {
    "base_lin_vel": "vec", "base_ang_vel": "pvec", "proj_gravity": "vec",
    "joint_pos": "joint", "joint_vel": "joint", "last_action": "joint",
    "velocity_commands": "cmd", "gait_phase": "gait", "heights": "heights",
    "robot_joint_torque": "joint", "robot_joint_acc": "joint", "robot_joint_pos": "joint",
    "robot_joint_stiffness": "joint_nosign", "robot_joint_damping": "joint_nosign",
    "actuator_effort_limit": "joint_nosign", "actuator_velocity_limit": "joint_nosign",
    "actuator_mass": "joint_nosign", "actuator_radius": "joint_nosign", "actuator_length": "joint_nosign",
    "robot_mass": "body_scalar", "robot_inertia": "body_inertia", "nominal_pose": "body_scalar",
    "link_lengths": "body_pair_scalar", "robot_material_properties": "material",
    "feet_lin_vel": "body_vec_w", "feet_contact_force": "body_vec_w",
    "robot_pos": "identity", "robot_vel": "root_vel_w",
}

_SWAP = {"L": "R", "R": "L", "l": "r", "r": "l", "left": "right", "right": "left"}

def _frame_map(kind, w, term_cfg, ctx):
    """(index, sign) of length w for one frame of a term."""
    if kind == "identity":
        return list(range(w)), [1.0] * w
    if kind in _CONSTANT_KINDS:
        sign = list(_CONSTANT_KINDS[kind])
        assert w == len(sign), f"{kind} expects a frame of {len(sign)}, got {w}"
        return list(range(w)), sign
    if kind in ("joint", "joint_nosign"):
        jperm, jsign = ctx["jperm"].tolist(), ctx["jsign"].tolist()
        assert w == len(jperm), f"{kind} expects {len(jperm)} joints, got {w}"
        return jperm, jsign if kind == "joint" else [1.0] * w
    if kind in ("body_scalar", "body_inertia", "body_vec_w"):
        names = _term_bodies(ctx["env"], ctx["robot"], term_cfg)
        perm = build_perm(names, ctx["spec"].body_partner)
        block, sign = {"body_scalar": (1, (1.0,)), "body_inertia": (9, INERTIA9), "body_vec_w": (3, (1.0,) * 3)}[kind]
        assert w == block * len(names), f"{kind} expects {block} x {len(names)}, got {w}"
        return [block * p + k for p in perm for k in range(block)], list(sign) * len(names)
    if kind == "body_pair_scalar":
        partner = ctx["spec"].body_partner
        pairs = list(zip(term_cfg.params["parent_body_names"], term_cfg.params["child_body_names"]))
        assert w == len(pairs), f"{kind} expects {len(pairs)} pairs, got {w}"
        return [pairs.index((partner(a), partner(b))) for a, b in pairs], [1.0] * w
    if kind == "heights":
        perm = ray_mirror_perm(ctx["env"].scene.sensors[term_cfg.params["sensor_cfg"].name])
        assert w == len(perm), f"heights expects {len(perm)} rays, got {w}"
        return perm, [1.0] * w
    if kind == "material":
        if ctx["mat_perm"] is None:
            ctx["mat_perm"] = build_material_perm(count_shapes_per_body(ctx["robot"]), ctx["body_perm"])
        assert w == 3 * len(ctx["mat_perm"]), f"material expects 3 x {len(ctx['mat_perm'])}, got {w}"
        return [3 * p + k for p in ctx["mat_perm"] for k in range(3)], [1.0] * w
    raise ValueError(f"unknown mirror kind {kind}")
TERMS=["actuator_effort_limit","actuator_velocity_limit","actuator_mass","actuator_radius","actuator_length"]
assert all(TERM_KINDS[t]=="joint_nosign" for t in TERMS), {t:TERM_KINDS.get(t) for t in TERMS}
jperm=torch.tensor([1,0,3,2, 5,4,7,6, 9,8,11,10]); jsign=torch.tensor([1.,1,1,1, -1,-1,-1,-1, 1,1,1,1])
ctx={"jperm":jperm,"jsign":jsign}
obs=torch.tensor([0.3,-0.2,1.1,-1.4, 2.7,-0.6,0.0,0.9, -1.9,0.4,1.6,-0.1])
for kind in ("joint_nosign","joint"):
    idx,sign=_frame_map(kind,12,None,ctx)
    print(kind, "mirrored", [round(x,2) for x in (obs[torch.tensor(idx)]*torch.tensor(sign)).tolist()])
idx,sign=_frame_map("joint_nosign",12,None,ctx)
m=obs[torch.tensor(idx)]*torch.tensor(sign)
assert torch.equal(m, obs[jperm]) and all(s==1.0 for s in sign), "actuator terms must be permuted only"
assert torch.equal(m[jperm], obs), "mirroring twice must return the original"
print("MIRROR OK, actuator terms permuted only, no sign change, involutive")

