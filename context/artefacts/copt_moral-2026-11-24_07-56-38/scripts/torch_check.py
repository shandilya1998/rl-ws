import math, torch
ManagerBasedEnv=ManagerBasedRLEnv=Articulation=object
class SceneEntityCfg:
    def __init__(self, name, joint_ids=slice(None)): self.name=name; self.joint_ids=joint_ids

_ENVELOPE_SCALARS = ("saturation_effort",)

_SIM_WRITE_THROUGH = {
    "armature": "write_joint_armature_to_sim",
    "velocity_limit_sim": "write_joint_velocity_limit_to_sim",
}

_RECORD_ONLY = ("housing_mass", "housing_radius", "housing_length")

_REFERENCE_PREFIX = "reference_"

def _record_tensor(actuator, attr_name: str) -> torch.Tensor:
    """The record attribute as a per environment tensor shaped like effort_limit, created on first use."""
    value = getattr(actuator, attr_name, None)
    if not isinstance(value, torch.Tensor):
        value = torch.full_like(actuator.effort_limit, float("nan"))
        setattr(actuator, attr_name, value)
    return value

def apply_actuator_params(
    env: ManagerBasedRLEnv,
    actuator_params_list: list[dict[str, dict]],
) -> None:
    """Patch ``IdentifiedActuator`` attributes per environment.

    Each environment is assigned an individual round-robin; its actuator
    tensor rows are overwritten with the corresponding design's parameter
    values.

    Three kinds of parameter are handled, because three reach the simulation by
    different routes.  A per-environment tensor attribute is written row by
    row, as before.  A scalar of the DC-motor envelope is first promoted to a
    tensor of the same shape, so that it can carry one value per environment at
    all, and the corner velocity that ``DCMotor.__init__`` derived from it once
    is then recomputed, without which the envelope would clip at the previous
    generation's numbers.  An attribute the actuator model never reads is
    pushed into the simulation explicitly.

    Args:
        env: The unwrapped ``ManagerBasedRLEnv``.
        actuator_params_list: List of actuator-param dicts, one per individual.
            Each dict maps actuator group name to scalar overrides, keyed as
            ``design_generator.common.actuator_catalog.SIM_PARAM_KEYS`` names
            them.
    """
    num_envs: int = env.num_envs
    num_individuals = len(actuator_params_list)
    articulation = env.scene.articulations["robot"]

    for group_name, actuator in articulation.actuators.items():
        touched: set[str] = set()
        for env_idx in range(num_envs):
            individual_idx = env_idx % num_individuals
            overrides = actuator_params_list[individual_idx].get(group_name, {})

            for attr_name, value in overrides.items():
                tensor_attr = getattr(actuator, attr_name, None)
                if isinstance(tensor_attr, torch.Tensor):
                    # tensor_attr shape: (num_envs, num_joints_in_group)
                    tensor_attr[env_idx, :] = value
                    touched.add(attr_name)
                elif attr_name in _ENVELOPE_SCALARS:
                    _promote_envelope_scalar(actuator, attr_name)[env_idx, :] = value
                    touched.add(attr_name)
                elif attr_name in _RECORD_ONLY or attr_name.startswith(_REFERENCE_PREFIX):
                    # The round robin reaches every environment, so no NaN of the initial fill survives the call.
                    _record_tensor(actuator, attr_name)[env_idx, :] = value
                    touched.add(attr_name)

        if not touched:
            continue
        # The corner velocity is a cached product of three quantities any of
        # which may have just moved, so it is recomputed whenever the group was
        # touched at all rather than only when saturation_effort was.
        if hasattr(actuator, "_vel_at_effort_lim") and hasattr(actuator, "_saturation_effort"):
            actuator._vel_at_effort_lim = actuator.velocity_limit * (
                1.0 + actuator.effort_limit / actuator._saturation_effort
            )
        for attr_name, writer in _SIM_WRITE_THROUGH.items():
            if attr_name in touched:
                getattr(articulation, writer)(
                    getattr(actuator, attr_name), joint_ids=actuator.joint_indices
                )

def _promote_envelope_scalar(actuator, attr_name: str) -> torch.Tensor:
    """Return the envelope attribute as a per-environment tensor, promoting once.

    ``DCMotor`` stores the stall torque under a leading underscore and as a
    Python float, which makes it both invisible to a ``getattr`` on the public
    name and incapable of holding one value per design.  Promoting it to a
    tensor shaped like ``effort_limit`` leaves ``_clip_effort`` correct, its
    arithmetic being elementwise either way, and lets each environment carry
    its own individual's stall torque.
    """
    private = f"_{attr_name}"
    value = getattr(actuator, private)
    if not isinstance(value, torch.Tensor):
        value = torch.full_like(actuator.effort_limit, float(value))
        setattr(actuator, private, value)
    return value
def robot_actuator_property(
    env: ManagerBasedEnv,
    attr: str,
    default: dict[str, float] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    log_reference: bool = False,
) -> torch.Tensor:
    """Per joint absolute value of an actuator property, in the unit the actuator model or the catalogue states it.

    Robot agnostic, the joint groups being the articulation's actuator groups. *attr* is an attribute of the
    actuator model, effort_limit and velocity_limit being its own, housing_mass, housing_radius and housing_length
    those co_optimisation/utils/respawn.py apply_actuator_params writes from the pick's catalogue entry. A group whose
    actuator carries no such attribute, no design having been applied yet, reads *default*[group], the donor's
    catalogue value, and a group *default* does not name raises rather than read a value no actuator has. See
    /ws/plans/quadruped_copt_improvement2.md section 6.4.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    out = torch.zeros(env.num_envs, asset.num_joints, device=env.device)
    for group, actuator in asset.actuators.items():
        value = getattr(actuator, attr, None)
        if isinstance(value, torch.Tensor):
            out[:, actuator.joint_indices] = value.to(env.device)
        elif default is not None and group in default:
            out[:, actuator.joint_indices] = float(default[group])
        else:
            raise KeyError(f"actuator group {group!r} carries no {attr} and the term gives no default for it")
    if log_reference:
        # The natural log of the value over the reference actuator's, "reference_<attr>" as apply_actuator_params
        # writes it from CMAESCfg.reference_actuators. A group with no reference reads as its own, 0. False, the
        # default, returns the absolute value as before. See /ws/plans/copt_improvement.md section 7.3.
        ref = out.clone()
        for actuator in asset.actuators.values():
            value = getattr(actuator, f"reference_{attr}", None)
            if isinstance(value, torch.Tensor):
                ref[:, actuator.joint_indices] = value.to(env.device)
        out = torch.log(out.clamp_min(1e-9) / ref.clamp_min(1e-9))
    return out[:, asset_cfg.joint_ids]

N=6
class Act:
    def __init__(self, idx, eff, vel):
        self.joint_indices=idx; n=len(idx)
        self.effort_limit=torch.full((N,n),eff); self.velocity_limit=torch.full((N,n),vel)
class Art:
    def __init__(self):
        self.actuators={"hip":Act([0,1],60.0,20.0),"knee":Act([2,3],90.0,14.0)}; self.num_joints=4
class Scene(dict):
    pass
class Env:
    device="cpu"; num_envs=N
    def __init__(self): a=Art(); self.scene=Scene(robot=a); self.scene.articulations={"robot":a}
env=Env()
cfg=SceneEntityCfg("robot")
# before any design is applied, absolute reads and log reads
print("absolute before apply", robot_actuator_property(env,"effort_limit",asset_cfg=cfg)[0].tolist())
print("log before apply (no reference, reads 0)", robot_actuator_property(env,"effort_limit",asset_cfg=cfg,log_reference=True)[0].tolist())
ref={"hip":{"effort_limit":60.0,"reference_effort_limit":60.0,"velocity_limit":20.0,"reference_velocity_limit":20.0},
     "knee":{"effort_limit":90.0,"reference_effort_limit":90.0,"velocity_limit":14.0,"reference_velocity_limit":14.0}}
strong={"hip":{"effort_limit":120.0,"reference_effort_limit":60.0,"velocity_limit":10.0,"reference_velocity_limit":20.0},
        "knee":{"effort_limit":45.0,"reference_effort_limit":90.0,"velocity_limit":28.0,"reference_velocity_limit":14.0}}
apply_actuator_params(env,[ref,strong])
e=robot_actuator_property(env,"effort_limit",asset_cfg=cfg,log_reference=True)
v=robot_actuator_property(env,"velocity_limit",asset_cfg=cfg,log_reference=True)
a=robot_actuator_property(env,"effort_limit",asset_cfg=cfg)
print("env0 donor log effort", e[0].tolist(), "env1 log effort", [round(x,4) for x in e[1].tolist()], "expected", [round(math.log(2),4)]*2+[round(math.log(0.5),4)]*2)
print("env1 log velocity", [round(x,4) for x in v[1].tolist()], "env1 absolute effort unchanged path", a[1].tolist())
assert torch.allclose(e[0],torch.zeros(4)) and torch.allclose(e[1],torch.tensor([math.log(2)]*2+[math.log(0.5)]*2))
assert torch.allclose(a[1],torch.tensor([120.,120.,45.,45.]))
print("ALL OK")

