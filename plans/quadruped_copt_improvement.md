# Quadruped Co-optimisation Gait Failure, Root Causes and Ablation Plan

> Status, ARM A1 APPLIED 2026-10-23 and its early gates PASSED, root cause A confirmed. The remaining arms are not run and root cause B is open. The outcome is recorded in section 6. Written 2026-10-23 against the working tree of that date and against runs `quadruped_copt/2026-10-22_11-03-57`, `quadruped_flat/2026-10-21_05-03-23` and `quadruped_flat/2026-10-21_11-13-05`. Paths are relative to `/ws/tron1-rl-isaaclab-cozum/` unless they begin with `/ws/`. The tree was being edited while this plan was written, section 4 of `tron1-rl-isaaclab-cozum/plans/copt_improvement.md` landing during the investigation, so every code site is named by its symbol and the line numbers are those of the moment of writing. No phase below has been run.

## 1. Introduction

The single design quadruped task trains to a natural trot, while the co-optimisation task trained from the same reward weights and curriculum settles into a stiff legged pronk, and does so from the first iterations rather than after the design search has spread. This plan asks why. The co-optimisation task differs from the single design task in its policy, which carries a morphology estimator, in its observations, which give the critic the link lengths and the nominal pose, in its runner, which swaps designs and resets the population every 400 iterations, and in several environment terms. Any of these could in principle bend the gait, and the user intends to test the estimator by removing it.

The evidence assembled below separates two failures that the run's curves superpose. The first acts from iteration zero, is not caused by co-optimisation at all, and reproduces exactly in a single design run. The second is particular to co-optimisation, begins at the first design swap, and by iteration 1500 has frozen the policy's learning altogether. Section 2 states the evidence, section 3 the findings, section 4 the ablation programme that confirms them and pinpoints what the evidence leaves open, and section 5 the code each arm requires.

## 2. Evidence

### 2.1 Sources read

Four surfaces were read for each of the three runs, the dumped `params/env.yaml` and `params/agent.yaml` (and `copt_agent.yaml` for the co-optimisation run), the complete TensorBoard scalar record, the training videos, and the checkpoints. The configurations were compared semantically rather than textually, each YAML being parsed into a flat key to value map, since a text diff of these files is dominated by anchor renumbering. The checkpoints were read without PyTorch through a minimal unpickler over their zip storage. Every derived table, the scripts that produced it, and three cropped frame sequences are preserved at `../context/artefacts/quadruped_copt-2026-10-22_11-03-57/`, because the log tree is transient.

The third run, `quadruped_flat/2026-10-21_11-13-05`, was not named in the request and proves to be the most informative of the three. It is a single design run of the plain task launched after the shared `TerminationsCfg` acquired its `leg_contact` term, so it carries that termination without any co-optimisation machinery. It also carries a `rew_energy_cot` term at weight 2.5 that neither of the other two runs has, so it is a control on the termination and not a single variable one.

### 2.2 What the two configurations differ in

The semantic diff of the two `env.yaml` files ([env_yaml_diff_flat_vs_copt.txt](../context/artefacts/quadruped_copt-2026-10-22_11-03-57/env_yaml_diff_flat_vs_copt.txt)) and of the two agent files ([agent_yaml_diff_flat_vs_copt.txt](../context/artefacts/quadruped_copt-2026-10-22_11-03-57/agent_yaml_diff_flat_vs_copt.txt)) reduces to the rows below. Every reward weight, every curriculum parameter, every event, the actuator configuration and the asset path are identical, which agrees with the record that the co-optimisation rewards and curriculum were restored from the flat run on 2026-10-22 (`context/quadruped.md` section 14).

| Item | Flat 2026-10-21_05-03-23 | Copt 2026-10-22_11-03-57 |
|---|---|---|
| `terminations.leg_contact` | absent | `illegal_contact` on `thigh_.*`, `shank_.*` at 1.0 N |
| `pen_base_height` | `base_height_rough_l2`, target 0.35 m | `base_height_rough_l2_v2`, target the design's standing height |
| `feet_air_time` | `feet_air_time_v2` | `feet_air_time_v3`, thresholds scaled by the square root of standing height over 0.35 m |
| `rew_foot_clearance` | `foot_clearance_reward_v4`, 0.10 m | `foot_clearance_reward_v6`, 0.10 / 0.35 of standing height |
| Critic observations | base set | base set plus `link_lengths` and `nominal_pose` |
| Policy | `DebugActorCritic` | `CoptActorCritic` of that date, now `CoptMorALActorCritic`, an estimator from the policy history to the 216 channel `morphologyObs` feeding the actor |
| Algorithm | `PPO` | `CoptPPO`, estimator loss coefficient 1.0 |
| Scene | 4096 environments, `replicate_physics` true, terrain 6 by 64 | 6400 environments, `replicate_physics` false, terrain 5 by 80 |
| Runner | none | swap every 400 iterations, `randomise_before_late_start` true, `reinit_lr_each_generation` true, CMA-ES from 6000 |

### 2.3 What the runs did

The table gives the co-optimisation run and both flat runs at matched iterations, drawn from [matched_iterations.csv](../context/artefacts/quadruped_copt-2026-10-22_11-03-57/matched_iterations.csv), each cell the mean of the points within three iterations of the stated one. The leg contact row of the plain flat run is empty because the term did not exist for it.

| Quantity | Run | it 10 | it 50 | it 100 | it 200 | it 400 | it 800 | it 1500 | it 3000 |
|---|---|---|---|---|---|---|---|---|---|
| Termination by `leg_contact` | flat | | | | | | | | |
| | flat with leg contact | 0.94 | 0.72 | 0.27 | 0.27 | 0.30 | 0.26 | 0.25 | 0.27 |
| | copt | 0.95 | 0.59 | 0.25 | 0.27 | 0.25 | 0.24 | 0.28 | 0.69 |
| Termination by `time_out` | flat | 0.05 | 0.05 | 0.92 | 0.97 | 0.98 | 0.99 | 0.97 | 0.97 |
| | flat with leg contact | 0.01 | 0.05 | 0.65 | 0.70 | 0.69 | 0.74 | 0.75 | 0.73 |
| | copt | 0.01 | 0.18 | 0.68 | 0.71 | 0.73 | 0.76 | 0.72 | 0.28 |
| Mean episode length (steps) | flat | 134 | 708 | 969 | 985 | 993 | 994 | 989 | 985 |
| | flat with leg contact | 87 | 293 | 492 | 486 | 531 | 676 | 773 | 788 |
| | copt | 81 | 467 | 523 | 545 | 306 | 335 | 773 | 325 |
| Mean reward | flat | -43 | -21 | 56 | 203 | 242 | 261 | 250 | 253 |
| | flat with leg contact | -37 | -17 | 19 | 24 | 99 | 156 | 198 | 196 |
| | copt | -39 | -7 | 18 | 23 | 28 | 60 | 136 | 32 |

Three rows of the co-optimisation run carry the second failure and have no counterpart in either flat run. `Loss/value_function` reaches 3.3e6 at exactly iteration 400, the first update after the first design swap, against 8 to 11 on either side of it. It exceeds 1e3 persistently from about iteration 1540, and reaches 4.5e11 by iteration 6400. `Loss/learning_rate`, under the adaptive schedule's floor of 1e-5 (`co_optimisation/co_optimisation/algorithms/copt_ppo.py:223`), sits on that floor from iteration 3000 onward. `Loss/model_estimation_loss` stays between 1e-4 and 1e-3 to iteration 3000, then rises to 1.96 by 5000 and to 13 to 17 thereafter, while `Episode_Reward/pen_action_rate` falls from -0.08 to between -6e3 and -3.6e4 over the same span. The control run with leg contact shows none of this, its value loss never exceeding 176 and its action rate term never falling below -0.17.

### 2.4 The videos

The crops at [flat_2026-10-21_05-03-23_step170000_crop.png](../context/artefacts/quadruped_copt-2026-10-22_11-03-57/flat_2026-10-21_05-03-23_step170000_crop.png), [copt_2026-10-22_11-03-57_step170000_crop.png](../context/artefacts/quadruped_copt-2026-10-22_11-03-57/copt_2026-10-22_11-03-57_step170000_crop.png) and [flat_leg_contact_2026-10-21_11-13-05_step120000_crop.png](../context/artefacts/quadruped_copt-2026-10-22_11-03-57/flat_leg_contact_2026-10-21_11-13-05_step120000_crop.png) are twelve consecutive frames at 25 Hz around the tracked robot, the video step counter advancing 25 per iteration so that step 170000 is iteration 6800. The flat policy walks with its knees carried low and wide of the body and its shanks raking back to the feet. The co-optimisation policy holds every leg near vertical beneath a high trunk, which is the stilted posture of the pronk the user observed. The single design run with leg contact is unnatural in a third way, its rear thighs lifted and stretched behind it. The two runs that carry the termination have both abandoned the posture the unconstrained policy chose, which is the qualitative counterpart of the termination rows above.

## 3. Findings

### 3.1 Root cause A, the leg contact termination, acting from iteration zero

The shared `TerminationsCfg` (`environments/environments/tasks/locomotion/cfg/quadruped/base_env_cfg.py:1275-1296`) carries a `leg_contact` term that ends the episode whenever any thigh or shank reports a contact force above 1.0 N, and every termination is priced at -2000 by `termination_penalty` (`base_env_cfg.py:1091`). The term reads Isaac Lab's `illegal_contact`, which takes the maximum over the sensor history of the norm of `net_forces_w_history` (`/ws/IsaacLab/source/isaaclab/isaaclab/envs/mdp/terminations.py:154-162`). A net force carries no record of what the body touched, so a shank struck by another leg is indistinguishable from a shank striking the terrain.

This workspace has already measured that the healthy flat gait produces exactly such strikes. The replay of `quadruped_flat/2026-10-20_10-59-00` found that of 3734 loaded foot samples standing more than 10 mm clear of the ground, outside resets, 93 per cent fell on the rear feet with a 98 per cent horizontal force, which reads as a rear foot swinging forward into a front lower leg, the asset permitting self collision and the sensor being unfiltered (`/ws/context/gait_metrics.md`, addition of 2026-10-21). Under `leg_contact` the equal and opposite force on the front shank ends the episode. A trot interleaves front and rear legs on each side, while a pronk moves them in phase and keeps them parallel, so the termination prices the trot's characteristic near miss at -2000 and leaves the pronk untouched. The pronk is the policy's correct answer to the constraint it was given.

The evidence that this is the dominant cause of the early failure is the control run. Through iteration 1500 the co-optimisation run and the single design run with leg contact are indistinguishable on every termination and length row of section 2.3, both opening with about 95 per cent of episodes ended by leg contact, both settling to about a quarter, both holding the timeout fraction near 0.7 against the flat run's 0.97 and the episode length near 500 against 990. Neither run's figures at that stage depend on whether the population carries one design or a hundred, which is what a cause internal to co-optimisation would require. The term was staged into the shared configuration without a recorded rationale, and `context/quadruped.md` section 14 had already noted that the co-optimisation task terminates on leg contact where its reference run did not, without testing the consequence.

The design of the term departs from the reference it would most naturally follow. Isaac Lab's velocity template terminates only on base contact and treats thigh contact at 1.0 N as a penalty rather than a termination (`/ws/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py:256-272`), which is the legged_gym arrangement it descends from [1]. The literature that does use termination as a constraint does so deliberately and probabilistically, CaT replacing a hard end with a probability of terminating future reward that grows with the violation [2], and the DeepMimic ablation finds early termination nearly immaterial for plain walking, 0.974 against 0.980 [3]. A hard termination at a threshold of one newton on an unfiltered sensor is therefore not a style choice with precedent but a constraint far stronger than intended, and its reach into self collision is very likely unintended.

### 3.2 Root cause B, a co-optimisation specific divergence that freezes learning

The second failure begins at the first design swap. At the end of iteration 399 the runner edits the link lengths in place, resets every environment, re-randomises the episode counters and, because `reinit_lr_each_generation` is true, resets the learning rate to 1e-3 (`co_optimisation/co_optimisation/runners/copt_on_policy_runner.py`, `_update_morphology`, the `elif self._reinit_lr_each_generation` branch at line 723). The first update after it records a value loss of 3.3e6 and the learning rate collapses to its floor of 1e-5 in the same iteration. Smaller spikes follow at the second swap and at scattered iterations from 965, and from about 1540 the value loss stays above 1e3 for good.

The adaptive schedule then completes the failure. It divides the learning rate by 1.5 whenever the measured relative entropy exceeds twice the target of 0.01 (`copt_ppo.py:203-233`), the schedule PPO's adaptive variant motivates [4], and a batch carrying enormous advantages produces exactly that. The checkpoints show the outcome directly ([loop_gain.txt](../context/artefacts/quadruped_copt-2026-10-22_11-03-57/loop_gain.txt) and its scripts). The norms of the actor's first layer and of all four estimator layers are unchanged to two decimal places from iteration 2000 to 7000, and the policy noise is fixed at 0.40. The co-optimisation policy has not learned since about iteration 2000, and the curves after that point describe a frozen policy meeting a design population that keeps widening.

The rise of the estimator loss and of the action rate penalty after the weights froze shows that the inputs are growing, not the network, and that the estimator loss is a symptom rather than a cause. The natural suspect, that the estimator offers a second unnormalised path from `last_action` back to the action and so a feedback loop, was tested and refuted. At a standing input the Jacobian of the action with respect to the newest `last_action` frame has a largest singular value of 0.51 at iteration 1000 and 0.38 at 7000, of which the path through the estimator contributes 0.008 and 0.067, and the estimator's output stays at 0.36 to 0.46 RMS even with `last_action` driven to ten. The source of the out of distribution inputs is therefore not identified by the evidence available offline. The leading candidates are a minority of environments left in a violent state by the in place edit and population wide reset of a swap, whose transitions then enter the batch at the moment the learning rate has just been raised to 1e-3, and the unclipped action interface, `clip_actions` being unset (`/ws/IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py:181`), which lets a policy that has once produced a large action feed it back through `last_action` up to that term's clip of 100. Section 4.2 is designed to decide between them.

Two observations bound the role of the estimator in this failure without exonerating it. Its output is concatenated into the actor input undetached and unnormalised, `CoptMorALActorCritic._actor_input` applying no `detach` and the `output_detach` key of `EncoderCfg` being read by nothing, so the surrogate and mirror losses do shape the estimator. And the estimator loss, the surrogate, the value loss and the mirror loss share one gradient norm clip of 1.0 (`copt_ppo.py:316`), so a value loss of 1e6 starves every other loss of its step. The user's experiment without the estimator is therefore a valid test of root cause B, provided root cause A is removed from it first.

### 3.3 Factors examined and found not to explain the early failure

The design population cannot explain a failure present from the start. The population in force from iteration 400 lies within plus or minus 2.8 per cent of the donor in every scale parameter and widens by about 1.5 per cent per generation (`designs/design_parameters_*.csv` of the run). The hundred documents of generation 0 carry link lengths of 0.21 or 0.22 m against the donor's 0.213, the two decimal rounding of the generator quantising every length, and folds within 1.6 degrees of the donor's 39.65 at the thigh and 0.7 degrees of its 79.30 at the knee (`copt_usds/gen_0000/` of the run). The donor MJCF was regenerated for the 0.35 m crouch at 04:20 on 2026-10-21, before the flat run started at 05:03, so both runs trained the same robot.

The per design reward terms are identical to their originals at the donor by construction, each scaling its target by the design's standing height over the donor's 0.35 m (`environments/environments/tasks/locomotion/mdp/rewards.py`, `feet_air_time_v3`, `foot_clearance_reward_v6`, `base_height_rough_l2_v2`), so at plus or minus 3 per cent they move each target by about as much. The actuator parameters the runner writes after every reset (`co_optimisation/co_optimisation/utils/respawn.py`, `apply_actuator_params`) are the A1 catalogue values, equal to the donor configuration in every gain, limit and friction, and their only effect is to overwrite the startup randomisation of stiffness, damping and armature with nominal values, which makes the co-optimisation task easier rather than harder. The symmetry augmentation compiles a mirror for every term of every group and raises on a term it does not know (`environments/environments/tasks/locomotion/mdp/symmetry/common.py:51-61`, `:252-254`), and `link_lengths`, `robot_mass`, `robot_inertia` and `nominal_pose` all carry kinds. The estimator's training loss was 1.5e-4 at iteration 100, a root mean square error near 0.012 against targets of order 0.1 to 1, which agrees with the user's observation that the morphology information is accurate early. The larger population, the 5 by 80 terrain and `replicate_physics` false are throughput and layout choices with no mechanism that would select a pronk.

### 3.4 Consequence for the experiment without the estimator

The estimator free task that section 4 of `plans/copt_improvement.md` registers, `Isaac-Quadruped-Copt-Rough-v0` with `PFQuadrupedCoptPPORunnerCfg`, inherits the same `TerminationsCfg` and therefore the same `leg_contact` term, as does the renamed estimator task `Isaac-Quadruped-Copt-MoRAL-Rough-v0`. Launched as they stand, both will pronk from iteration zero for the reason of section 3.1, and the experiment will appear to exonerate or implicate the estimator on evidence that concerns neither. It should be run as arm B1 of section 4.2, on top of arm A1.

## 4. Ablation programme

### 4.1 Principles

Each arm changes one thing against a named baseline and is read at matched iterations against the flat run, since the tracking curriculum moves under all of them and a tracking figure is comparable only at matched iterations with the curriculum values verified equal (`/ws/context/brs_gait.md`, twenty second pass). The early gates are read at iterations 100, 200 and 400, which the flat run passes and the co-optimisation run fails, so most arms can be stopped at 3000 iterations. Every arm keeps seed 42 and 6400 environments. The gait itself is judged from a play dump through the gait statistics pipeline, the contact schedule panel showing whether the diagonal pairs or all four feet share a phase (`/ws/context/gait_metrics.md`, closing addition of 2026-10-21).

### 4.2 Arms

| Arm | Change | Baseline | Question answered |
|---|---|---|---|
| D1 | No training. Replay `quadruped_flat/2026-10-21_05-03-23/model_7000.pt` with eight ground filtered contact sensors on the thighs and shanks beside the existing unfiltered one, `leg_contact` disabled, counting per body the steps and episodes on which the net force and the ground force each exceed 1 N | none | Whether the healthy trot would trigger `leg_contact`, and whether through self collision or through the terrain |
| A1 | `leg_contact` removed from the co-optimisation task, everything else as the run | copt run | Whether root cause A alone produces the early failure and the pronk |
| A0 | `leg_contact` and `rew_energy_cot` both absent in the plain task, that is the flat run's configuration on today's tree | flat run | That the tree has not drifted from the flat run, so that A1 compares against a reproducible reference. Optional |
| A2 | `leg_contact` replaced by a ground filtered termination at a threshold set from D1 | A1 | A guard against kneeling that does not see self collision, if one is wanted |
| D2 | Instrumentation only, on A1. Log per iteration the maximum absolute value of each policy observation term, the maximum absolute action, the number of environments whose action exceeds ten, and their design indices, and dump the first 25 steps after each swap | A1 | Which environments and which channels carry root cause B, and whether they follow a swap |
| B1 | Estimator free policy, `Isaac-Quadruped-Copt-Rough-v0`, on A1 | A1 | The user's question, whether the estimator contributes to root cause B |
| B2 | No design swaps, generation 0 held for the whole run, on A1 | A1 | Whether the swap machinery itself, rather than the policy, starts the divergence |
| B3 | `reinit_lr_each_generation` false, on A1 | A1 | Whether the learning rate reset at a swap is what lets a transient batch blow the value function |
| B4 | `clip_actions` set to 15, on A1 | A1 | Whether bounding the action interface removes the feedback through `last_action` |

### 4.3 Order, gates and expected outcomes

D1 runs first, because it costs one replay and decides whether A2 needs to exist and what threshold it would take. The forecast is that the flat policy triggers `leg_contact` on a large share of its episodes, predominantly through front shank self collision. A replay showing it never triggers would refute section 3.1 and send the investigation back to the factors of section 3.3.

A1 runs next, and it is the arm on which the rest depend. Its gates are those the flat run meets. The timeout fraction should exceed 0.9 by iteration 100, the mean episode length should exceed 950 by iteration 200, and the mean reward should exceed 200 by iteration 200, against 0.92, 985 and 203 for the flat run and 0.68, 545 and 23 for the co-optimisation run. The play dump at iteration 3000 should show a diagonal contact schedule. A1 passing these gates while still diverging after its first swap is the expected outcome, since nothing in A1 touches root cause B, and its curves will separate the two failures cleanly for the first time.

D2 rides on A1 at no extra training cost and should be enabled in the same launch. The B arms then run in parallel, each to 3000 iterations, which covers seven swaps and the onset of the divergence at about 1500. Their common gates are a value loss below 1e3 at every logged iteration after 400, a learning rate off its floor for all but isolated iterations, and an action rate term above -1. Section 3.2 forecasts that B2 passes, since without swaps the run is a single design run with a different scene, that B3 passes or delays the divergence substantially, and that B1 fails alone, the estimator having been shown to be no amplifying path at nominal inputs. B4 is a mitigation, and should be adopted only if D2 locates the divergence in the action channel and B3 does not remove it.

The remedy that follows from a passing set is A1 or A2 together with whichever of B3 and B4 passed, and only then a full 45000 iteration run with CMA-ES, whose fitness under a frozen policy, as in the run studied here, measures nothing.

## 5. Code required by each arm

### 5.1 Caller enumeration

`TerminationsCfg` is read by every quadruped environment configuration, `QuadrupedPFEnvCfg`, `QuadrupedPFHIMEnvCfg` and `QuadrupedPFCoptEnvCfg` (`base_env_cfg.py:1511-1610`), and through them by the plain, HIM, Go1 asset ablation and co-optimisation tasks. An edit to it would change all of them, so every arm below acts in a subclass and a new registration, leaving the shared class and every existing task id untouched. The `copt` block of the runner configuration is assembled in `scripts/rsl_rl/train.py:310-318` and its two booleans are literals there, so the arms that move them add command line flags whose defaults reproduce the literals exactly.

### 5.2 Arm A1, the co-optimisation task without leg contact

In `environments/environments/tasks/locomotion/robots/quadruped_pointfoot_env_cfg.py`, after `QuadrupedPFCoptBlindRoughEnvCfg_PLAY`, add

```python
@configclass
class QuadrupedPFCoptBlindRoughNoLegContactEnvCfg(QuadrupedPFCoptBlindRoughEnvCfg):
    """Arm A1 of /ws/plans/quadruped_copt_improvement.md, the shared leg_contact termination removed."""

    def __post_init__(self):
        super().__post_init__()
        self.terminations.leg_contact = None
```

and in `environments/environments/tasks/locomotion/robots/__init__.py`, after the `Isaac-Quadruped-Copt-Rough-Play-v0` registration, add one registration per architecture so that B1 needs no further code

```python
gym.register(
    id="Isaac-Quadruped-Copt-MoRAL-Rough-NoLegContact-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": quadruped_pointfoot_env_cfg.QuadrupedPFCoptBlindRoughNoLegContactEnvCfg,
        "rsl_rl_cfg_entry_point": quadruped_copt_moral_runner_cfg,
    },
)

gym.register(
    id="Isaac-Quadruped-Copt-Rough-NoLegContact-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": quadruped_pointfoot_env_cfg.QuadrupedPFCoptBlindRoughNoLegContactEnvCfg,
        "rsl_rl_cfg_entry_point": quadruped_copt_runner_cfg,
    },
)
```

`_FAMILY_BY_TASK` in `train.py` matches the substring `Isaac-Quadruped-Copt` (`scripts/rsl_rl/train.py:246-249`), so both new ids resolve to the quadruped design family without further change. The absence of the term is recorded in the run's dumped `params/env.yaml`, which is the record rule 4 of `/ws/CLAUDE.md` asks for.

### 5.3 Arm D1 and arm A2, the ground filtered leg contact

PhysX reports filtered contact one to many only, so each of the eight leg bodies needs its own sensor, as the KScale foot pair sensors already do (`environments/environments/tasks/locomotion/cfg/SF/kscale_base_env_cfg.py:107-122`, read by `filtered_contacts` at `environments/environments/tasks/locomotion/mdp/rewards.py:1950`). For D1 the sensors are added in a play time configuration subclass of the plain rough play task, filtered against `/World/ground`, with `leg_contact` set to None so the episodes run on, and the replay records the per body maximum of `net_forces_w_history` and of `force_matrix_w_history`. For A2 a new termination function reads the filtered sensors in the same way `filtered_contacts` does and returns a boolean per environment, leaving `illegal_contact` unchanged. Its threshold is set from the D1 ground force distribution rather than assumed, and the existing record already fixes no foot level floor that would transfer to a shank.

### 5.4 Arm D2, instrumentation

The logging is confined to `CoptOnPolicyRunner.learn`, after the rollout loop, behind a new optional runner configuration key `log_outlier_diagnostics`, default false, so that every existing run logs exactly as before. It writes `Diagnostics/max_abs_obs/<term>`, `Diagnostics/max_abs_action`, `Diagnostics/num_envs_action_gt_10` and, on any iteration where that count is nonzero, a CSV of the offending environment indices with their individual indices taken from `_env_to_individual`. The post swap dump writes the policy observation, the action and the reward of every environment for the 25 steps of the first rollout after `_update_morphology` returns.

### 5.5 Arms B2, B3 and B4

B3 adds `--reinit_lr_each_generation`, a boolean flag defaulting to true, to the argument parser of `scripts/rsl_rl/train.py` and passes it into the `copt` dictionary in place of the literal. B2 adds `--randomise_before_late_start` in the same manner, default true, and is launched with that flag false and with `--ea_late_start` above `--max_iterations`, which leaves `is_morph_update_time` false on every iteration. Under that launch `max_cma_iter` in `train.py` becomes negative, and whether the CMA-ES generator constructor accepts it must be checked before launch, the random search generator being the fallback since it carries no such argument. B4 subclasses `PFQuadrupedCoptMorALPPORunnerCfg` with `clip_actions = 15.0`, the value chosen because the farthest stop from the zero nominal, the hip pitch's upper limit of 3.497 rad (`context/quadruped.md` section 12), lies 14.0 action units away at the scale of 0.25, so that 15 bounds the interface without removing a reachable target, and registers it under a task id of its own.

### 5.6 Defects left standing

The `leg_contact` term remains in the shared `TerminationsCfg`, and the plain, HIM and co-optimisation tasks registered before this plan continue to terminate on any thigh or shank contact, self collision included. Whether to remove it there is a decision for the user once D1 and A1 report, since every run launched since 2026-10-21 11:13 has trained under it. The `output_detach` key of `EncoderCfg` continues to be read by nothing, and `CoptMorALActorCritic` continues to pass gradients from the policy losses into its estimator. Honouring that key would change the behaviour of every existing configuration, all of which set it to true, so a remedy must arrive as a new optional argument whose default reproduces the undetached behaviour. Both are recorded here so that a later implementation may opt in deliberately.

## 6. Outcome of arm A1, recorded 2026-10-23

Arm A1 was applied by a route other than section 5.2. The `leg_contact` term was commented out of the shared `TerminationsCfg` (`environments/environments/tasks/locomotion/cfg/quadruped/base_env_cfg.py:1288`) rather than removed in a co-optimisation subclass, so the plain, HIM and co-optimisation quadruped tasks all lose it together. This returns the plain tasks to the configuration of the reference run `quadruped_flat/2026-10-21_05-03-23`, and it departs from rule 2 of `/ws/CLAUDE.md` for every quadruped task launched since 2026-10-21 11:13, which the defect recorded in section 5.6 had left as the user's decision. No new task id was registered.

The run is `quadruped_copt/2026-10-23_08-30-31`, the estimator architecture `CoptMorALActorCritic` under the co-optimisation runner, read at about 108 iterations. At iteration 100 its timeout fraction is 0.943, its mean episode length 992 steps and its linear tracking term 4.24, against 0.915, 969 and 4.08 for the flat run and 0.68, 523 and 2.29 for run `2026-10-22_11-03-57`, so it clears the timeout and length gates of section 4.3 and tracks as the flat run does. Its base contact termination opens at 0.80 and falls to 0.057, the profile of the flat run rather than of the two runs carrying the term. The user reports that the pronk is gone. The estimator was present throughout, which confirms that root cause A, not the estimator, produced the early failure, and that D1 is no longer needed to establish it.

Three matters remain open. The reward gate at iteration 200 had not been reached when the run was read. Root cause B cannot yet be judged, the first design swap falling at iteration 400 and the old run freezing at about 1500, so the value loss, the learning rate floor and the action rate term of this run must be read past those points before arms D2 and B1 to B4 are scheduled or withdrawn. And the learning rate already stood at its floor of 1e-5 on 22 of the first 108 logged iterations, which the flat run's early iterations should be checked against before it is read as an early sign of root cause B.

## References

[1] Rudin, N., Hoeller, D., Reist, P., Hutter, M. Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning. Conference on Robot Learning, PMLR 164, pages 91 to 100, 2021 (the register carries this entry under both 2021 and 2022). arXiv:2109.11978.

[2] Chane-Sane, E., Leziart, P.-A., Flayols, T., Stasse, O., Souères, P., Mansard, N. CaT, Constraints as Terminations for Legged Locomotion Reinforcement Learning. IEEE/RSJ International Conference on Intelligent Robots and Systems, pages 13303 to 13310, 2024. DOI 10.1109/IROS58592.2024.10802334. arXiv:2403.18765.

[3] Peng, X. B., Abbeel, P., Levine, S., van de Panne, M. DeepMimic. arXiv:1804.02717. The register records the authors and the arXiv identifier only, and the venue and year are not expanded from recall. The figures quoted are those of the 2026-10-19 correction in cluster 34 of `../context/literature.md`.

[4] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.
