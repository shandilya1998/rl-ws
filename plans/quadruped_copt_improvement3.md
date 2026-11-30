# The Bound of the Quadruped Actuator Co-optimisation, Its Causes and a Phased Remedy

Status. WRITTEN 2026-11-27, revised the same day to carry the predecessor run `quadruped_copt/2026-11-25_07-05-47` through every analysis at the user's request, and revised again the same day at the user's feedback so that phase 1 carries every reweighting the investigation identified, every phase carries the complete code it needs, and two phases are added, input normalisation and a window widened on performance, EXECUTED 2026-11-27 to 2026-11-29 as an ablation, results in each phase's subsections, winners carried as `--cfg_override` and not yet landed in the classes, previously NOT IMPLEMENTED. The only change made to the working tree is the opt-in replay flag `--dump_policy_io` of section 3.6. No arm of section 4 has been run and none of its code has been applied. Evidence is preserved at `../context/artefacts/quadruped_copt-2026-11-26_07-19-34-pronk/`, every figure below regenerating from the scripts held there.

## 1. Introduction

Run `quadruped_copt/2026-11-26_07-19-34` searches the actuator of every joint group together with the four leg geometry parameters, `--design_search actuator_leg_geometry`, and was read at iteration 7823 while still in its random phase. Its policy began well, but its `feet_air_time` term never rose above zero and its robots were seen to hop with both legs of a pair together. The link length only run `quadruped_copt/2026-10-26_04-55-55`, which keeps the A1 actuators of the donor, learned a stepping gait within its first 400 iterations under the same rewards. The run of 2026-11-25, `quadruped_copt/2026-11-25_07-05-47`, whose narrow stance was the subject of `../tron1-rl-isaaclab-cozum/context/quadruped_copt_gait_improvement.md`, is the run's immediate predecessor and the third member of every comparison below. It searched the same actuators under the reward of the link length run, stopped at iteration 2639, and the user observed it emerging into a trot. Because it differs from the new run only in the reward change of 2026-11-26 and the population, it is the control that separates what the actuator search does from what the reward change does, and every investigation below carries it, its five checkpoints from 799 to 2399 replayed in section 3.6.

The user proposed four causes, the servo gains against the spread of leg inertia, a learning rate that collapses and traps the policy, the error of the morphology estimator, and the actuator variation itself, present from the first episode and leaving the critic unable to distinguish designs. Six investigations were requested to test them, the armature and inertia of the designs, a scalar by scalar comparison of the runs, a reward budget, a reading of the observations of the actor and the critic, replays of both policies across designs, and a literature search. This document reports those investigations and three more that the evidence called for, the configuration difference between the runs, the composition of each generation, and the learning rate within a generation.

One correction of vocabulary precedes everything else. The gait the replays of section 3.6 measure is a bound, the two front feet landing together and the two rear feet together with the pairs in alternation, and not a pronk, in which all four land together. The distinction is Raibert's, who classed the trot, the pace and the bound as the gaits using the legs in pairs, diagonal, lateral and front and rear respectively [1]. The word bound is used below, with the caveat that its high cadence and short swing make it look like hopping in the training video.

## 2. Hypotheses

### 2.1 H1, servo gains unsuited to the spread of inertia

All twelve servos carry fixed gains, Kp of 40, 40 and 50 N m/rad and Kd of 1.2, 1.1 and 0.9 N m s/rad at the abduction, hip and knee (`params/env.yaml` of the run), whatever actuator a design picks. If the picks moved the leg's inertia far, a fixed gain would give each design a different servo bandwidth and damping. The user noted that the catalogue states one armature for every actuator, so any such spread must come from the housing masses rather than from the rotors. GenLoco, the nearest published precedent for one controller across many quadrupeds, scales the PD gains of each randomised robot with its mass [2].

### 2.2 H2, the learning rate collapses and the policy is trapped

The adaptive schedule divides the learning rate by 1.5 whenever an update's mean KL divergence exceeds twice its target of 0.01, down to a floor of 1e-5 (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/algorithms/copt_ppo.py:222-225`), a trust region on the KL divergence between successive policies in the manner of PPO [3]. A rate held at the floor bounds every Adam step [4], so a policy that has settled into a poor gait cannot leave it. The reset at each design swap (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/runners/copt_on_policy_runner.py:803-804`) was meant to prevent that.

### 2.3 H3, the morphology estimate is poor and the gait cannot adapt to it

The MoRAL actor reads no true morphology but an estimate regressed from its proprioceptive history (`../tron1-rl-isaaclab-cozum/environments/environments/tasks/locomotion/agents/quadruped_rsl_rl_ppo_cfg.py:119-130`). An actor that cannot recover the design it drives faces a partially observed problem, which makes generalisation across contexts strictly harder [5]. The estimation loss of the run is an order of magnitude above the link length run's.

### 2.4 H4, actuator variation from the first episode and a critic that cannot separate designs

Generation 0 of the run already draws three actuators per joint (`params/cmaes.yaml`, `pick_start_count: 3`), where the link length run's generation 0 is the donor alone. The user read the larger oscillation of the value loss, and the rising entropy, as a critic unable to tell one combination of actuators and geometry from another, its poor advantages then collapsing the policy.

### 2.5 H5, the reward change of 2026-11-26 flattened the gradient toward a trot

Discovered by the investigation. The run differs from its predecessor in the action rate and smoothness prices raised to -0.05 and -0.075 and in the abduction deviation squared at -5.0, arms C2 and C3b of the predecessor's study (`../tron1-rl-isaaclab-cozum/environments/environments/tasks/locomotion/cfg/quadruped/base_env_cfg.py:1333-1342`). Both price motion that a trot needs and a bound does not, lateral foot placement and frequent change of the action, so they may have flattened the reward landscape between an early bound and a trot.

### 2.6 H6, the actuator shelf widens into picks too weak or too slow for the design

Discovered by the investigation. The actuator window widens on a timetable from the reference actuators to every admissible rank (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/runners/usd_generator.py:1572-1582`), and `ActuatorAdequacyFilter` carries no threshold at the abduction (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/config/cmaes_cfg.py:262-270`). A pick of 5 or 7 N m, or of 7.5 rad/s, may therefore reach a joint of a design it cannot serve.

### 2.7 H7, episodes of violent vertical motion inflate the critic's targets

Discovered by the investigation. A minority of episodes carry vertical velocity costs a hundred times the median, which would widen the distribution of returns the critic must fit and explain a large value loss without any failure to distinguish designs.

### 2.8 H8, the population and the batch were also changed

Discovered by the investigation. The run trains 64 designs over 4096 environments where the predecessor trained 100 over 6400 (`base_env_cfg.py:1657`, `params/env.yaml` of both runs), so each update averages 102400 transitions instead of 160000. The random phase population is the environment count over `late_start_prior_divisor`, 64 in both runs (`../tron1-rl-isaaclab-cozum/scripts/rsl_rl/train.py:344`), so each design keeps 64 environments in both and the 80 of the predecessor's `params/cmaes.yaml` applies only to its CMA-ES phase, which it never reached. This is a confound of every comparison with the predecessor.

## 3. Investigation

### 3.1 What differs between the three runs

Motivation. Every comparison rests on knowing which variables changed. Methodology. The dumped `params/env.yaml`, `agent.yaml` and `cmaes.yaml` of the three runs were compared key by key with `scripts/envdiff.py`, outputs `envdiff_base_new.txt` and `envdiff_prev_new.txt`.

Results. The new run differs from its predecessor in exactly four entries, the three reward weights of H5 and the environment count of H8, with the CMA-ES population that follows it. It differs from the link length run in those, in the `actuatorRatioObs` group read by the actor and the critic, in the velocity caps of 36, 36 and 24 rad/s that the link length run did not carry, and in the seed, 42 against 24. The geometry boxes of the two searches agree at matched iterations, thigh scales of 0.89 to 1.10 against 0.91 to 1.09 at iteration 2399 (`designs/design_parameters_2399.csv` of each run), so geometry is not a confound.

| Quantity | Link length run | Predecessor | New run |
|---|---|---|---|
| Design search | geometry, A1 actuators | geometry and actuators | geometry and actuators |
| Abduction deviation | L1, -0.5 | L1, -0.5 | squared, -5.0 |
| Action rate, smoothness | -0.01, -0.01 | -0.01, -0.01 | -0.05, -0.075 |
| Designs in the random phase, environments | 100, 6400 | 100, 6400 | 64, 4096 |
| Random phase ends | iteration 6000 | iteration 9000 | iteration 9000 |
| Iterations logged | 18676 | 2639 | 7823 |

### 3.2 Armature and the spread of inertia, H1

Motivation. To measure how far the picks move what each servo drives. Methodology. Every catalogue entry states an armature of 0.01 kg m^2 (`../tron1-rl-isaaclab-cozum/design_generator/quadruped/catalogs/actuators.json:65` and its thirteen siblings), copied from the identified A1 assemblies pending identification, and the runner writes it into the simulation as a joint property (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/utils/respawn.py:254-257`). `scripts/inertia.py` loads every MJCF a generation emitted, sets the armature to that 0.01 in place of the document's 0.05, and reads the diagonal of MuJoCo's joint space mass matrix M at zero joint angles, which is the inertia of everything beyond a joint about its axis plus the armature. With the run's gains it gives the natural frequency ω_n = sqrt(Kp / M_jj) and the damping ratio ζ = Kd / (2 sqrt(Kp M_jj)) of each servo. Outputs `inertia_new.csv` and `inertia_base.csv`.

Results. The armature is identical across picks, as the user said, and the spread of joint inertia comes from the housing masses and the link lengths together. That spread is no wider than the link length run's, while the total mass is.

| Generation | Total mass, kg | M at abduction, hip, knee, kg m^2 | ω_n, rad/s | ζ |
|---|---|---|---|---|
| Link length run, 14 | 15.6 to 16.0 | 0.021 to 0.034, 0.017 to 0.030, 0.011 to 0.014 | 34 to 67 | 0.50 to 0.67 |
| Predecessor, 0 | 9.5 to 15.8 | 0.027 to 0.029, 0.022 to 0.024, 0.012 | 37 to 64 | 0.55 to 0.59 |
| Predecessor, 5 | 7.7 to 20.5 | 0.022 to 0.041, 0.020 to 0.028, 0.012 to 0.013 | 31 to 65 | 0.47 to 0.64 |
| New run, 0 | 9.5 to 15.8 | 0.027 to 0.029, 0.022 to 0.024, 0.012 | 37 to 64 | 0.55 to 0.59 |
| New run, 10 | 8.0 to 20.5 | 0.021 to 0.051, 0.019 to 0.030, 0.012 to 0.014 | 28 to 66 | 0.42 to 0.65 |
| New run, 18 | 7.1 to 18.7 | 0.019 to 0.042, 0.015 to 0.031, 0.011 to 0.014 | 31 to 68 | 0.46 to 0.71 |

What the gains do not follow is the load. The total mass spans a factor of 2.6, and the effort limit over total mass, the torque per kilogram the design carries, spans 0.43 to 5.3 N m/kg at the abduction, 0.44 to 22 at the hip and 1.1 to 26 at the knee in generation 18, against the donor's 1.49, 1.49 and 2.22 (`scripts/generations.py`). In generation 5, the last the predecessor trained in full, the two actuator runs carried the same spread, 0.72 to 4.3, 0.82 to 4.4 and 1.8 to 24.6 N m/kg in the predecessor against 0.72 to 4.1, 0.82 to 4.4 and 2.5 to 24.6 in the new run, over the same 7.7 to 20.5 kg (`inertia_prev.csv`, `generations_prev.csv`). A fixed stiffness on a design of 7 kg is 2.6 times stiffer per kilogram of body than on one of 18.7 kg. The uniform armature is itself a modelling defect, since a real high ratio drive such as the HEBI X8-16 at a ratio of 1500 would reflect a far larger rotor inertia, but it narrows rather than widens the spread the policy meets.

Relation to the hypotheses. H1 is not supported in the form stated, the servo dynamics of the swinging leg being as uniform as in the link length run. It is supported in a revised form, that the gains ignore a 2.6 fold spread of the mass the stance legs carry, which is the quantity GenLoco scales them by [2]. Since the predecessor met that same spread in its first six generations and trotted, the spread is a condition of both runs and cannot alone explain why only the new run bounds.

### 3.3 Scalar comparison of the three runs, H2, H3, H4

Motivation. To place every reward term and loss of the three runs side by side at matched points of training. Methodology. The complete scalar record of each run was dumped with `scripts/tb_dump.py` rather than read from the TensorBoard interface, which samples. Each term was averaged over iterations 50 to 399 of a generation, excluding the swap transient (`scripts/gen_compare.py`, output `gen_compare.csv`). The CMA-ES scalars cannot be compared metric by metric, because the new run has not left its random phase and so has no fitness, sigma or evaluation record, while the link length run logged no population statistics in its random phase. The comparable design side record is the population itself, section 3.8.

Results, selected rows of `gen_compare.csv`, rates per second at the configured weight.

| Term | Run | Gen 0 | Gen 1 | Gen 3 | Gen 6 | Gen 10 | Gen 18 |
|---|---|---|---|---|---|---|---|
| `feet_air_time` | link length | -0.231 | +0.094 | +0.144 | +0.179 | +0.186 | +0.202 |
| | predecessor | -0.254 | -0.102 | -0.121 | -0.132 | | |
| | new | -0.222 | -0.033 | -0.011 | -0.026 | -0.033 | -0.042 |
| `pen_ang_vel_xy` | link length | -0.203 | -0.060 | -0.069 | -0.058 | -0.050 | -0.042 |
| | predecessor | -0.256 | -0.145 | -0.090 | -0.141 | | |
| | new | -0.252 | -0.337 | -0.372 | -0.383 | -0.363 | -0.368 |
| `pen_lin_vel_z` | link length | -0.106 | -0.119 | -0.198 | -0.238 | -0.232 | -0.174 |
| | predecessor | -0.119 | -0.105 | -0.434 | -1.134 | | |
| | new | -0.176 | -0.268 | -0.805 | -1.699 | -2.203 | -2.852 |
| `rew_lin_vel_xy` | link length | 8.23 | 9.48 | 8.97 | 8.82 | 8.70 | 8.40 |
| | new | 7.42 | 9.02 | 8.65 | 7.65 | 4.62 | 6.01 |
| Mean episode return | link length | 202 | 280 | 266 | 266 | 262 | 255 |
| | predecessor | 157 | 234 | 223 | 172 | | |
| | new | 152 | 237 | 211 | 165 | 13 | 53 |

Three things stand out. The air time term turns positive within the first generation of the link length run and in no generation of either actuator run, so the shortfall of swing time is a property of the actuator search, older than the reward change. The roll and pitch rate cost of the new run is six times the link length run's from generation 1 onward, and more than twice the predecessor's, the first trace of the bound. And the vertical velocity cost of both actuator runs grows from generation 3, eightfold by generation 6, while the link length run's stays flat.

The first thousand iterations show where the two actuator runs part, in means over consecutive 200 iteration windows (`scripts/trend.py`, output `trend.csv`).

| Iterations | `pen_ang_vel_xy`, link length, predecessor, new | `feet_air_time`, link length, predecessor, new | `pen_abad_deviation`, link length, predecessor, new |
|---|---|---|---|
| 0 to 199 | -0.231, -0.274, -0.233 | -0.333, -0.290, -0.261 | -0.162, -0.206, -0.260 |
| 200 to 399 | -0.159, -0.216, -0.244 | -0.106, -0.193, -0.162 | -0.189, -0.599, -0.192 |
| 400 to 599 | -0.071, -0.157, -0.270 | +0.073, -0.112, -0.064 | -0.228, -0.511, -0.150 |
| 600 to 799 | -0.051, -0.123, -0.355 | +0.100, -0.093, -0.011 | -0.274, -0.450, -0.117 |
| 800 to 999 | -0.047, -0.089, -0.342 | +0.108, -0.110, -0.057 | -0.255, -0.366, -0.288 |
| 2200 to 2399 | -0.064, -0.121, -0.395 | +0.175, -0.136, -0.021 | -0.142, -0.341, -0.206 |

The roll and pitch rate cost falls in the link length run and in the predecessor over iterations 200 to 800 while it rises in the new run, so the bound forms there, in generations 0 and 1. In the same window the predecessor's abduction cost under its L1 price is three times the link length run's, the inward rear stance of section 3.6 forming as early. The predecessor's air time rises from -0.29 to about -0.10 by iteration 600 and then stalls, neither run of the actuator search reaching the positive air time the link length run reaches at iteration 400.

The losses, medians over the same windows (`scripts/critic.py`, output `critic.csv`), read as follows.

| Generation | Run | Value loss | Explained variance | Implied target variance | Estimation loss | Noise std | Learning rate |
|---|---|---|---|---|---|---|---|
| 1 | link length | 0.43 | 0.975 | 17 | 9.4e-5 | 0.22 | 5.1e-5 |
| 1 | predecessor | 1.29 | 0.956 | 29 | 1.8e-3 | 0.32 | 5.1e-5 |
| 1 | new | 2.85 | 0.962 | 75 | 1.4e-3 | 0.25 | 1.0e-5 |
| 3 | predecessor | 19 | 0.979 | 915 | 2.2e-3 | 0.26 | 1.0e-5 |
| 6 | link length | 1.23 | 0.967 | 37 | 1.9e-4 | 0.23 | 5.1e-5 |
| 6 | predecessor | 97 | 0.992 | 1.2e4 | 4.2e-3 | 0.28 | 1.0e-5 |
| 6 | new | 120 | 0.986 | 8.5e3 | 2.9e-3 | 0.26 | 1.0e-5 |
| 16 | link length | 0.60 | 0.970 | 20 | 4.1e-4 | 0.16 | 2.3e-5 |
| 16 | new | 388 | 0.996 | 1.0e5 | 5.4e-3 | 0.37 | 1.0e-5 |

The implied target variance is the value loss over one minus the explained variance, since the explained variance is one minus the residual variance over the target variance. The critic of the new run explains a larger share of its targets than the link length run's does, 0.986 to 0.996 against 0.97, so its value loss is large because its targets have spread a thousandfold, not because it fails to separate designs. The predecessor's critic follows the same course a generation later, its target variance rising from 29 in generation 1 to 915 in generation 3 and 1.2e4 in generation 6 at an explained variance of 0.96 to 0.99, so the spread belongs to the actuator search and not to the reward change. Section 3.9 traces the spread.

Relation to the hypotheses. H4 is refuted in the form that the critic cannot separate designs and supported in the form that the actuator search changes learning from generation 0, the air time deficit appearing in the first generation of both actuator runs. The learning rate and the estimator are taken up in sections 3.7 and 3.5.

### 3.4 Reward budget, H5

Motivation. To find which priced quantities distinguish the gaits, and whether the reward of the new run prefers the bound. Methodology. The per second budget of each run over iterations 2300 to 2399 was read from the full resolution record (`scripts/budget.py`, output `budget.csv`). Then each replay of section 3.6 was repriced under both weight sets of the three changed terms, recomputing the abduction, action rate and smoothness terms from the dumped joint angles and raw actions and keeping every other term as dumped (`scripts/reprice.py`). The repricing reproduces the dumped total of the new policy's donor replay to 0.01 per second.

Results of the training budget. At iterations 2300 to 2399 the positive budget is 14.4 per second in the link length run, 11.7 in the predecessor and 12.3 in the new run, and the penalties 1.17, 2.62 and 3.15. The new run's largest penalties are the vertical velocity at 1.03, the action smoothness at 0.40, the roll and pitch rate at 0.38 and the foot landing velocity at 0.30. The roll and pitch rate and the vertical velocity stand at -0.05 and -2.0 (`base_env_cfg.py:1179-1180`), both tenfold below their canonical ratio to tracking, though only the first prices the bound on flat ground, where the vertical velocity costs the flying trot more than the bound (section 4.4).

Results of the repricing, rates per second on the donor at a held forward command of 0.6 m/s on flat ground.

| Replay of section 3.6 | Gait | Other terms | Three terms, old weights | Three terms, new weights | Total, old weights | Total, new weights |
|---|---|---|---|---|---|---|
| R6, link length policy, iteration 2000 | flying trot | 15.51 | -0.23 | -0.55 | 15.28 | 14.96 |
| R7, link length policy, iteration 8000 | flying trot | 15.47 | -0.36 | -1.14 | 15.11 | 14.33 |
| R11, predecessor, iteration 799 | narrow trot | 14.71 | -0.41 | -1.29 | 14.31 | 13.43 |
| R14, predecessor, iteration 1999 | narrow trot | 14.30 | -0.37 | -1.07 | 13.94 | 13.24 |
| R15, predecessor, iteration 2399 | narrow trot | 14.23 | -0.32 | -0.86 | 13.91 | 13.37 |
| R1, new policy, iteration 1999 | bound | 14.45 | -0.14 | -0.26 | 14.30 | 14.19 |
| R18, new policy, iteration 2399 | bound | 14.48 | -0.16 | -0.29 | 14.32 | 14.19 |
| R2, new policy, iteration 7599 | bound | 13.74 | -0.32 | -0.89 | 13.42 | 12.84 |

The replays rank three gaits, and the ranking is the same under both weight sets. The flying trot of the link length run is best, the new run's bound second and the predecessor's narrow trot, its rear feet drawn beneath their abduction axes, last. Both actuator runs therefore settled in local optima of a reward whose better solution, the flying trot, neither reached, of the kind a shaping term can leave a policy in [6]. At matched iterations, the bound of R18 against the narrow trot of R15, the bound leads by 0.41 per second under the old weights and by 0.82 under the new, the squared abduction price of C3b alone charging the narrow trot 0.65 per second against the bound's 0.10, where the L1 price it replaced charged them 0.28 and 0.13. Against the flying trot of R6 the early bound trails by 0.98 per second under the old weights and 0.77 under the new.

The reward change thus did not make the bound the best gait. It doubled the bound's lead over the narrow trot, the gait the actuator search had produced in the predecessor, at the moment the policy chose between them. The flying trot pays more for abduction and action change than the bound, which C2 and C3b price, and also more for the vertical velocity and, at matched iterations, the joint acceleration, and it wins on the roll and pitch rate, the landing velocity and the air time (`reprice_arms.txt`, section 4.4). The roll and pitch rate term alone costs the bound of R18 0.42 per second against 0.06 for the narrow trot of R15 and 0.007 for the flying trot of R6, at a weight of -0.05 that the predecessor's study found tenfold below the canonical ratio to tracking.

Relation to the hypotheses. H5 is supported in a narrower form than first stated. The reward change did not flatten the slope toward the flying trot so much as reorder the two local optima the actuator search made reachable, raising the bound above the narrow trot by twice the margin it held before. Whether that reordering decided the outcome is for P1b and P1c of section 4.3. The firmer finding is that the term which separates the bound from either trot most is priced lowest.

### 3.5 Observations of the actor and the critic, H3, H4

Motivation. To ask what the networks can see of the variation that distinguishes the designs. Methodology. A reading of the observation groups (`base_env_cfg.py:370-732`) and the agent configuration (`quadruped_rsl_rl_ppo_cfg.py:119-130`), with the estimator's error and the actuator group's values measured in the replays of section 3.6.

Results. The actor reads `policy`, ten frames of base velocity, gravity, joint state, last action and command, 480 values, then `actuatorRatioObs`, the effort and velocity limits and housing mass, radius and length of every joint as the log ratio to the A1 reference, 60 values (`base_env_cfg.py:503-512`), and the estimator's prediction of `morphologyObs`, the link lengths, the masses and inertias of the twenty moved bodies and the nominal pose, 216 values (`base_env_cfg.py:430-476`). The critic reads the privileged `critic` group, 669 values over ten frames, 6690 in all, which includes the mass of all 25 bodies, and `actuatorRatioObs`. In generation 18 the log ratios span -1.55 to +2.72 for effort, -1.39 to +1.90 for velocity and -1.08 to +0.76 for housing mass. No input of either network is normalised (`empirical_normalization: false` in both runs' `agent.yaml`), and both runs share that, so it does not separate them, though input scaling of this order is what the predecessor's study showed can pin the schedule [7][8].

Three readings bear on the hypotheses. The critic receives the true mass of every body and the actuator's limits, so it is not blind to the variation, which agrees with its explained variance of 0.99 in section 3.3. The actor receives the actuator's housing masses directly through `actuatorRatioObs`, so the mass block of the estimator duplicates information the actor already has. And the estimator's error on that block is large and grows, its mean squared error on the donor rising from 0.009 at iteration 1999 to 0.080 at iteration 7599, and reaching 0.25 on the heaviest design of generation 18, about 0.5 kg per body against housings of 0.4 to 2.2 kg, where the link length policy's estimator errs by 1e-4. No input carries a phase, a contact schedule or the servo gains, in any of the runs.

Relation to the hypotheses. H3 is supported as a degradation and not supported as a cause of the bound, since the predecessor shared the estimator's error and trotted, and since the actor reads the masses it misestimates from another group. H4's critic is not blind to the designs.

### 3.6 Replays of both policies across designs, H1, H5, H6

Motivation. The logs carry only means. A replay measures the gait itself, the value the critic assigns, the estimator's error and the actuation, per step and per design. Methodology. `play.py` dumped joint, base and contact data but neither the critic's value nor the observations. One opt-in flag was added (`../tron1-rl-isaaclab-cozum/scripts/rsl_rl/play.py:96-103` and `:1428-1438`), the whole change to the working tree being the two hunks below. Off, the default, the dump is unchanged.

```python
parser.add_argument(
    "--dump_policy_io",
    action="store_true",
    help="Also dump, per step, the critic's value, the estimator's output and target where the policy has an "
    "estimator, and every observation group the actor and estimator read and every critic group but the "
    "history laden critic itself, under policy_value, "
    "estimator_output, estimator_target and obs_<group>. Off, the default, leaves the dump as it was.",
)
```

```python
            if args_cli.dump_policy_io:
                # The observation the actions were computed from, before the step replaces it.
                ac = ppo_runner.alg.policy
                d = data_logger.data
                d.setdefault("policy_value", []).append(ac.evaluate(obs).cpu().numpy())
                if hasattr(ac, "estimator"):
                    d.setdefault("estimator_output", []).append(ac.estimator(ac._get_estimator_input(obs)).cpu().numpy())
                    d.setdefault("estimator_target", []).append(ac.get_estimator_target(obs).cpu().numpy())
                # The critic group, ten frames of the full privileged state, is left out for its size.
                for group in sorted({g for groups in ac.obs_groups.values() for g in groups} & set(obs.keys()) - {"critic"}):
                    d.setdefault(f"obs_{group}", []).append(obs[group].cpu().numpy())
```

Every replay ran 32 environments for 1000 steps on flat ground at a held forward command of 0.6 m/s, on `isaac-lab-base-shreyas-gpu1` with the source tree on `PYTHONPATH`, through the existing flags `--copt_baseline_design`, `--copt_design_xml` and `--copt_run_obs_groups` (`scripts/run_replays.sh`, `scripts/run_replays2.sh` and, for the predecessor, `scripts/run_replays3.sh`). A design other than a run's base was replayed by a directory under `IsaacLab/logs/rsl_rl/quadruped_copt_eval3/` that links the run's `params/` and one checkpoint and holds a one row `designs/base_design.csv`, so that no run directory was modified. Two defects of the replay pathway were met. The new run's `designs/base_design.xml` fails the nominal pose check of `apply_standing_height` by 4.6 mm, so the donor was emitted by the builder from its parameters instead. And the link length policy terminates on base contact at almost every step on any document today's builder emits, repeating the thigh and trunk penetration that section 8.1 of the predecessor's study recorded, so it was replayed on its own generation 0 individual 9, the document nearest the donor it trained on, with the donor's actuators or with those a generation 18 design picked. `scripts/replay_stats.py` computes, over steps at least 1 s after a reset in environments that never terminate, the contact correlation ρ of each leg pair, the Pearson correlation of the two feet's contact indicators, contact being a foot force above 1 N. A trot reads ρ near +1 on the diagonals and negative on the front and rear pairs, and a bound the reverse. Outputs `replays.jsonl`.

Results.

| Replay | Policy | Design, actuators | Mass, kg | ρ front, rear pair | ρ diagonals | All feet airborne | Touchdowns per s | Roll and pitch rate, rad/s | Hip saturated | Value, return |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | new, 1999 | donor, A1 | 15.8 | +0.97, +0.96 | -0.78 | 0.10 | 4.50 | 2.88 | 0.00 | 22, 27 |
| R2 | new, 7599 | donor, A1 | 15.8 | +0.96, +0.94 | -0.56 | 0.26 | 5.06 | 3.04 | 0.00 | 15, 24 |
| R3 | new, 7599 | gen 18 ind 28, MD80, MD80, A1 | 7.1 | +0.93, +0.95 | -0.37 | 0.44 | 5.36 | 3.04 | 0.01 | 14, 24 |
| R4 | new, 7599 | gen 18 ind 0, D5065, D5065, AK80-9 | 7.3 | +0.91, +0.95 | -0.37 | 0.43 | 5.22 | 2.57 | 0.06 | 14, 23 |
| R5 | new, 7599 | gen 18 ind 1, A1, B1, Bota-50 | 18.7 | +0.96, +0.95 | -0.78 | 0.10 | 4.94 | 2.73 | 0.00 | 15, 25 |
| R6 | link length, 2000 | own donor, A1 | 15.8 | -0.33, -0.35 | +0.95 | 0.48 | 3.25 | 0.37 | 0.00 | 28, 29 |
| R7 | link length, 8000 | own donor, A1 | 15.8 | -0.40, -0.35 | +0.88 | 0.41 | 3.44 | 0.60 | 0.04 | 27, 29 |
| R8 | link length, 8000 | own donor, picks of ind 28 | 15.8 | -0.52, -0.34 | +0.81 | 0.31 | 3.50 | 0.92 | 0.39 | 26, 23 |
| R9 | link length, 8000 | own donor, picks of ind 0 | 15.8 | -0.55, -0.47 | +0.79 | 0.20 | 3.42 | 0.83 | 0.43 | 24, 20 |
| R10 | link length, 8000 | own donor, picks of ind 1 | 15.8 | -0.39, -0.34 | +0.87 | 0.41 | 3.45 | 0.61 | 0.00 | 27, 29 |
| R11 | predecessor, 799 | donor, A1 | 15.8 | -0.61, -0.57 | +0.75 | 0.14 | 4.55 | 0.67 | 0.00 | 26, 27 |
| R12 | predecessor, 1199 | donor, A1 | 15.8 | -0.57, -0.89 | +0.79 | 0.05 | 4.68 | 0.58 | 0.00 | 26, 27 |
| R13 | predecessor, 1599 | donor, A1 | 15.8 | -0.53, -0.94 | +0.73 | 0.02 | 4.78 | 0.78 | 0.00 | 25, 27 |
| R14 | predecessor, 1999 | donor, A1 | 15.8 | -0.48, -0.90 | +0.73 | 0.05 | 4.81 | 0.86 | 0.00 | 24, 27 |
| R15 | predecessor, 2399 | donor, A1 | 15.8 | -0.52, -0.92 | +0.71 | 0.02 | 4.79 | 1.08 | 0.00 | 23, 26 |
| R16 | predecessor, 2399 | gen 5 ind 75, AK80-6, AK80-6, Cheetah-3 | 7.7 | -0.27, -0.90 | +0.51 | 0.04 | 5.11 | 1.15 | 0.00 | 22, 25 |
| R17 | predecessor, 2399 | gen 5 ind 42, A1-KNEE, A1-ABAD, B1 | 20.5 | -0.78, -0.58 | +0.68 | 0.00 | 4.79 | 1.52 | 0.00 | 23, 25 |
| R18 | new, 2399 | donor, A1 | 15.8 | +0.97, +0.96 | -0.72 | 0.14 | 4.47 | 2.88 | 0.00 | 21, 27 |

The mass of R8 to R10 is the donor document's, since that document carries the A1 housings whatever actuator parameters are applied to it, so these three vary the torque and speed envelope alone. The abduction saturates on 10 and 18 per cent of the steps of R3 and R4 and on 4 per cent of R8 and R9, and only R9 falls, 0.56 times per environment minute.

The new policy bounds on every design it was replayed on, the front and rear pairs each landing together, ρ of +0.93 to +0.97, the two pairs in antiphase, and its roll and pitch rate is 2.7 to 3.0 rad/s against the link length policy's 0.60. The bound is already complete at iteration 1999, and the roll and pitch rate record of section 3.3 places its formation over iterations 200 to 800, in generations 0 and 1. The link length policy, at the matched iteration 8000, runs a flying trot, the diagonals at +0.88 and 41 per cent of its time with all four feet off the ground. The replays of 2026-11-26, read with the same script, give the predecessor at iteration 2399 diagonals of +0.74 and +0.69 and a rear pair of -0.92, a trot with a dragging rear, and the link length run's best design at iteration 18000 gives diagonals of +0.99 (`replays_c0.jsonl`).

The link length policy trots under every actuator envelope it was given. With the weakest picks of generation 18 at its abduction and hip, the 7 N m MAB MD80 of R8 and the 5 N m ODrive D5065 of R9, its hips saturate on 39 and 43 per cent of steps and its roll and pitch rate rises to 0.8 and 0.9 rad/s, yet its diagonals stay at +0.79 and +0.81. With the strong picks of R10 it is indistinguishable from R7, because a servo at Kp 40 asks for 40 N m only at an error of one radian, so an effort limit above the donor's never binds. A policy that never met the actuator search therefore keeps its trot when the actuator envelope changes, and the new policy bounds even on the donor with the donor's actuators. The actuator envelope does not force the bound. What the link length policy was never given is the mass spread, which no replay on its own document can supply, since today's documents carry the new housings it collides with.

The critic's value against the realised discounted return of the next 300 steps is 15 against 24 for the new policy on the donor at iteration 7599, 21 against 27 at 2399, 23 against 26 for the predecessor at 2399 and 27 against 29 for the link length policy. Both actuator critics are pessimistic on easy ground, the new one more so as training proceeds, which agrees with targets that include the rare violent episodes of section 3.9. The estimator's error on the mass block is 0.005 to 0.027 on the predecessor's donor and 0.12 and 0.13 on its two extremes, the same order as the new run's, so the predecessor trotted with an estimator no better.

The predecessor, R11 to R17, trots at every checkpoint and on its lightest and heaviest designs, its diagonals at +0.71 to +0.79 on the donor and +0.51 and +0.68 at 7.7 and 20.5 kg, with a roll and pitch rate of 0.58 to 1.52 rad/s against the new run's 2.6 to 3.0. Its trot was in place by iteration 799, so what the user saw emerging was a trot already chosen, and over the next 1600 iterations it changed in character rather than in kind. At iteration 799 it still had a flight phase, all four feet airborne 14 per cent of the time, and air time near zero, +0.003 per second in the replay. By iteration 2399 the flight phase was down to 2 per cent, the rear pair had moved from -0.57 to -0.92, the air time had fallen to -0.17 per second with every swing at 0.12 s, and the roll and pitch rate had risen from 0.67 to 1.08 rad/s, a walking trot on a narrowing rear base. Its rear abduction stood 0.33 rad inward at iteration 799 and 0.25 at 2399, so the torque free stance of `../tron1-rl-isaaclab-cozum/context/quadruped_copt_gait_improvement.md` section 8 was taken in the first two generations. It spent 47 to 75 W, under half the link length run's 143. The new run at the matched iteration 2399, R18, bounds exactly as at 1999.

Relation to the hypotheses. The replays establish the new run's gait as a bound, place its formation in the first two generations, and show it on light, heavy and donor designs alike, so it is a property of the policy rather than of any one design. The predecessor, meeting the same actuator variation, settled instead on a narrow trot that slowly lost its flight phase, and the actuator variation is therefore common to two different outcomes. With section 3.4 the replays establish that a flying trot is available and better paid on the donor under either reward, and that neither actuator run found it.

### 3.7 The learning rate within a generation, H2

Motivation. To test whether the reset at each swap restores the learning rate. Methodology. The full resolution `Loss/learning_rate` record was read per iteration around swaps, and its median per generation after the first 50 iterations.

Results. The median learning rate of the new run is 7.6e-5 in generation 0 and 1.0e-5, the floor, in every generation from 1 to 18. The predecessor reaches the floor from generation 3 and the link length run holds 5.1e-5 to 7.6e-5 through its random phase, reaching 1e-5 to 2.3e-5 only in its CMA-ES phase. The reset is undone within the first iteration of each generation. It restores 1e-3, and since each of the twenty mini-batch updates of an iteration (`num_learning_epochs: 5`, `num_mini_batches: 4`) divides the rate by 1.5 while the KL exceeds 0.02, twelve such updates return it to the floor. At the floor the schedule can no longer act, so a rate there while the KL still exceeds twice its target means every update overshoots the trust region it was meant to keep.

Relation to the hypotheses. H2 is supported as an amplifier. The predecessor also sat at the floor and trotted, and the link length run's CMA-ES phase sat near it and kept its gait, so the low rate is not by itself the cause of the bound. It explains why the policy, once bounding, does not leave the bound, and why its noise rises from 0.25 to 0.38 after generation 6, the entropy bonus acting at full strength while the policy gradient is throttled.

### 3.8 The composition of each generation, H4, H6

Motivation. To date the collapse of the new run against what entered its population. Methodology. `scripts/generations.py` reads each `designs/design_parameters_<400g+399>.csv`, the population of generation g, and counts the designs with a weak pick, an effort limit per kilogram of total mass below half the donor's at some joint, or a slow pick, a velocity limit below 15 rad/s, beside the generation's training scalars. Output `generations.csv`.

Results.

| Generation | Mass, kg | Weak | Slow | Return | Value loss | Falls | `pen_lin_vel_z` | Entropy |
|---|---|---|---|---|---|---|---|---|
| 0 | 9.5 to 15.8 | 0.00 | 0.00 | 151 | 4 | 0.088 | -0.18 | 6.4 |
| 1 | 7.7 to 17.2 | 0.00 | 0.00 | 237 | 11 | 0.030 | -0.27 | 0.6 |
| 3 | 7.7 to 17.2 | 0.03 | 0.00 | 211 | 100 | 0.044 | -0.81 | -0.5 |
| 6 | 7.7 to 19.1 | 0.02 | 0.00 | 165 | 231 | 0.100 | -1.70 | 0.7 |
| 7 | 7.6 to 22.1 | 0.00 | 0.12 | 121 | 514 | 0.082 | -3.41 | 0.9 |
| 9 | 7.2 to 17.4 | 0.19 | 0.23 | 91 | 307 | 0.106 | -2.20 | 1.9 |
| 10 | 8.0 to 20.5 | 0.17 | 0.23 | 13 | 336 | 0.111 | -2.20 | 2.7 |
| 16 | 7.1 to 20.6 | 0.31 | 0.36 | 13 | 765 | 0.075 | -5.00 | 5.1 |
| 18 | 7.1 to 18.7 | 0.22 | 0.20 | 53 | 490 | 0.097 | -2.85 | 5.5 |

The failure has two stages. Through generation 6 the population carries no slow picks and at most three per cent weak ones, but its mass already spans 7.7 to 20.5 kg, and in these generations the bound forms, the air time stays negative and the vertical velocity cost grows nearly tenfold. From generation 7 the widening window admits the HEBI X8-16 at 7.5 rad/s, from generation 9 the MAB MD80 at 7 N m and from generation 15 the ODrive D5065 at 5 N m, at the abduction above all, where the filter has no threshold. A fifth to a third of the designs then carry such a pick, the return falls from 165 in generation 6 to 13 in generation 10, and the entropy climbs without pause. The filter's own record agrees, the largest abduction peak load of a generation, its peak torque over its effort limit, staying below 0.98 through generation 6 and reaching 1.18 to 3.06 from generation 8 (`CMAES/population/actuator_peak_load_abad/max`).

The predecessor's six generations, read by the same script (`generations_prev.csv`), carry the same population as the new run's, a mass of 7.7 to 20.5 kg, at most three per cent weak picks and no slow ones.

| Generation | Mass, kg | Weak | Slow | Return | Value loss | Falls | `pen_lin_vel_z` | Entropy |
|---|---|---|---|---|---|---|---|---|
| 0 | 9.5 to 15.8 | 0.00 | 0.00 | 157 | 2 | 0.093 | -0.12 | 10.4 |
| 1 | 7.7 to 18.9 | 0.01 | 0.00 | 234 | 3 | 0.031 | -0.11 | 3.2 |
| 3 | 7.7 to 17.2 | 0.03 | 0.00 | 223 | 43 | 0.044 | -0.43 | 0.5 |
| 5 | 7.7 to 20.5 | 0.02 | 0.00 | 187 | 89 | 0.092 | -0.64 | 1.2 |

It declines in the same way and at a similar pace, its return falling from 239 in generation 2 to 187 in generation 5, its value loss and vertical velocity cost rising from generation 3 and its entropy rising from generation 4, before any weak or slow pick could reach it. The first stage of the failure is therefore the actuator search itself, present under either reward, and the reward change decides only which gait the first stage settles on.

Relation to the hypotheses. H6 is supported for the collapse after generation 7. The bound itself predates every weak and slow pick and so belongs to the earlier stage, in which the actuators varied the mass and the torque per kilogram, the revised H1, and the reward had changed, H5.

### 3.9 Violent vertical episodes and the critic's targets, H7

Motivation. Section 3.3 found the critic's targets spread a thousandfold. Methodology. The distribution over iterations of each penalty's per second rate was read from the full resolution record.

Results. Over iterations 2000 to 7600 the new run's `pen_lin_vel_z` has a median of -0.44 per second, a fifth percentile of -11.8 and a minimum of -227, where the link length run's fifth percentile is -0.38. A rate of -11.8 is a mean squared vertical velocity of 5.9 m^2/s^2 sustained over the episodes ending in that iteration, the robot being thrown upward at over 2 m/s. The share of iterations with a rate below -5 is zero in generation 0, three per cent in generation 3 and 10 to 29 per cent from generation 7, and the predecessor shows the same onset, five per cent by generation 6. The joint acceleration and torque terms carry far smaller tails, their fifth percentiles being 2.4 and 7.5 times their medians, and the replays on flat ground carry none, their vertical velocity being 0.12 to 0.24 m/s RMS.

Relation to the hypotheses. H7 is supported. The episodes are specific to the actuator search and begin in generation 3, before any weak or slow pick and while the population's mass and torque per kilogram already spread widely. Which designs and which terrains produce them is not yet measured, since the replays held flat ground, and section 4 places that measurement first.

### 3.10 Literature

Motivation. To ground the mechanism and the remedies, beginning from `/ws/context/literature.md`. Results. Raibert's classification of paired gaits fixes the vocabulary and the observation that each pair acts as one virtual leg [1], which makes the bound a gait balanced in pitch by alternation and in roll by the width of each pair, and the trot one balanced in both by foot placement. That a trot lost its reward margin when abduction and action change were priced is this document's synthesis of that classification with section 3.4, and no surveyed source states it of a learned quadruped. A velocity tracking objective leaves the gait unconstrained and an energy term supplies a preference over it [9], and without enough energy regularisation a learned quadruped bounces across its velocity range [10], which is the precedent closest to this run. The abduction term follows Extreme Parkour's squared hip term [11] and the action terms follow CAPS [12]. Symmetry augmentation, which every run here uses together with a mirror loss, gave the highest return of the combinations tested by Mittal and colleagues, the loss alone slowing convergence [13]. A bound is invariant under the left and right mirror at every instant while a trot is invariant only with a half period shift, a property of the definitions rather than a result of any source, so the mirror neither forbids the bound nor favours the trot. The scale of an input sets the size of an Adam step through the first layer [4][7], and observation normalisation is the standing recommendation for on-policy learning [8]. A shaping term too large or too small can leave a policy in a local minimum it does not escape [6]. The widening of a randomised distribution on measured performance rather than a timetable is automatic domain randomisation [14], and gait commands that make the bound and the trot explicit choices are the alternative of Walk These Ways [15]. GenLoco scales PD gains with the mass of each randomised quadruped [2].

## 4. Proposal

### 4.1 What the evidence establishes

| Hypothesis | Investigation | Outcome | Change proposed |
|---|---|---|---|
| H1 gains against inertia | 3.2 | Not supported for inertia, supported for a 2.6 fold mass and up to tenfold torque per kilogram that the gains ignore | Phase 4, gains scaled by mass |
| H2 learning rate | 3.7 | Supported as an amplifier, the rate at its floor from generation 1 and the reset undone within an iteration | Phase 3, the KL logged, the reset off, fewer epochs |
| H3 estimator | 3.5, 3.6 | Degrades, not a cause of the bound, the actor reading the masses directly | Phase 5, inputs normalised |
| H4 variation and critic | 3.3, 3.6, 3.8 | Variation from generation 0 keeps both actuator runs from the flying trot and degrades both from generation 3, the critic separates designs | Phases 1, 5 and 6 |
| H5 reward change | 3.1, 3.3, 3.4, 3.6 | Supported in a narrower form, the bound's lead over the predecessor's narrow trot doubled from 0.41 to 0.82 per second while both stay below the flying trot, every penalty copied from `legged_gym` standing tenfold below its ratio to tracking | Phase 1, every reweighting together |
| H6 weak and slow picks | 3.8 | Supported for the collapse from generation 7 | Phases 2 and 6 |
| H7 violent vertical episodes | 3.3, 3.9 | Supported as the source of the critic's target spread | Phase 0 measurement, then phases 1, 2 and 6 |
| H8 population and batch | 3.1 | Untested confound | Attribution arm A2 of section 4.11 |

Every arm starts from iteration zero with seed 42 unless its phase says it resumes. It is read against the new run at matched iterations, by the generation means of `scripts/gen_compare.py` and `scripts/trend.py` over its full scalar record dumped by `scripts/tb_dump.py`, and by replays of its `model_1999.pt` and `model_2399.pt` on the donor through a copy of `scripts/run_replays3.sh`, set beside R6, R11 to R15 and R18. The gate of every phase is the same trot, both diagonal ρ above +0.5 and both front and rear pair ρ below zero on the donor replay, with `feet_air_time` positive in generation 1 as the link length run achieves, so that a narrow trot, whose air time is -0.17 per second in R15, is not mistaken for the flying trot, +0.24 in R6. Phases 2 to 6 also read the return, the falls and `pen_lin_vel_z` per generation through `scripts/generations.py` to iteration 4800, twelve generations, which spans the entry of slow picks in generation 7 and the collapse of generation 10 (section 3.8). The GPU named for the study has two slots, so every phase is a pair of arms. The new run took 6.3 hours from `model_399.pt` to `model_2399.pt` beside one other training, about 11 s an iteration, so an arm needs about 7.5 hours to iteration 2400 and 15 hours to 4800.

### 4.2 The launch, the one code change every phase shares

Motivation. Two arms that differ in a weight must run at once from one source tree, yet `train.py` builds every configuration from its registered classes at launch and admits no override, its Hydra decorator standing commented out (`../tron1-rl-isaaclab-cozum/scripts/rsl_rl/train.py:246`). Editing `CoptRewardsCfg` for each arm would change the class beneath a sibling that resumes, and would record the arm nowhere but the dumped yaml. Two opt-in additions remove the need, after which no phase below edits a class until its winner is landed.

The first gives the shared argument parser of `train.py` and `play.py`, `cli_args.add_rsl_rl_args` (`../tron1-rl-isaaclab-cozum/scripts/rsl_rl/cli_args.py:10-69`), one argument, `--cfg_override`, a list of assignments to the environment, agent or CMA-ES configuration. `train.py` applies them once the design search has chosen its classes and before anything reads them, so that `params/env.yaml`, `agent.yaml` and `cmaes.yaml`, dumped at `train.py:472-480`, record the arm. A field of a configclass must already exist, so a misspelt name fails at launch, while a key of a dictionary may be added, which `filter_params` needs. A value is a Python literal, or a function named as `@module:name`, the form the dumped yaml uses for a reward's `func`. Absent, the default, the argument changes nothing, and `record_command.py`, the third caller of the parser, accepts and ignores it.

```python
# scripts/rsl_rl/cli_args.py, beside the imports at :3-4
import ast
import importlib
```

```python
# scripts/rsl_rl/cli_args.py, in add_rsl_rl_args after --policy-type at :60-69
    arg_group.add_argument(
        "--cfg_override",
        type=str,
        nargs="+",
        default=None,
        help="Assignments to the run's configurations, each <env|agent|cmaes>.<dotted path>=<value>, the value a "
        "Python literal or @module:name, such as env.rewards.pen_ang_vel_xy.weight=-0.2. A configclass field must "
        "exist, a dictionary key may be added. train.py records them in params/, play.py applies them to the replay. "
        "None, the default, changes nothing.",
    )
```

```python
# scripts/rsl_rl/cli_args.py, after parse_rsl_rl_cfg
def apply_cfg_overrides(overrides: list[str] | None, **roots) -> None:
    """Apply each <root>.<path>=<value> of --cfg_override to the configuration *roots* names root.

    The value is a Python literal, or @module:name for a function such as a reward's func. A configclass field must
    already exist, so that a misspelt name fails rather than adds a field nothing reads, while a dictionary may gain
    a key. None or an empty list changes nothing.
    """
    known = "|".join(name for name, cfg in roots.items() if cfg is not None)
    for item in overrides or []:
        target, _, literal = item.partition("=")
        root, *path = target.split(".")
        if not path or not literal or roots.get(root) is None:
            raise ValueError(f"--cfg_override {item!r} is not <{known}>.<path>=<value>")
        node = roots[root]
        for name in path[:-1]:
            node = node[name] if isinstance(node, dict) else getattr(node, name)
        if literal.startswith("@"):
            module, _, attr = literal[1:].partition(":")
            value = getattr(importlib.import_module(module), attr)
        else:
            value = ast.literal_eval(literal)
        if isinstance(node, dict):
            node[path[-1]] = value
        elif hasattr(node, path[-1]):
            setattr(node, path[-1], value)
        else:
            raise AttributeError(f"--cfg_override {item!r}, {type(node).__name__} has no field {path[-1]!r}")
        print(f"[INFO] --cfg_override {target} = {value!r}")
```

```python
# scripts/rsl_rl/train.py, in main after the co-optimisation block that ends at :266
    cli_args.apply_cfg_overrides(args_cli.cfg_override, env=env_cfg, agent=agent_cfg, cmaes=cmaes_cfg)
```

```python
# scripts/rsl_rl/play.py, in main after agent_cfg is parsed at :1128-1130. The rewards are restored from the run's
# params/env.yaml further down, which already carry an arm's reward overrides, so a replay needs only the agent's.
    cli_args.apply_cfg_overrides(args_cli.cfg_override, env=env_cfg, agent=agent_cfg)
```

The second passes an opt-in tail of arguments through `djinn start-copt train` (`/ws/djinn:83-152`), read from the environment so that the positional arguments keep their meaning. Unset, the command is as before.

```bash
# djinn, the train branch of start-copt, replacing the launch at :152
            # Extra train.py arguments, such as --run_name and --cfg_override, from COPT_TRAIN_ARGS so that the
            # positional arguments keep their meaning. Unset, the default, the command is as before.
            iexec "$container" "./isaaclab.sh -p biped/scripts/rsl_rl/train.py --task $task-v0 --video --video_length 2000 --video_interval 10000 --save_interval 400 --seed 42 --headless --device $device --policy-type $policy_type --design_search $design_search $checkpoint_args ${COPT_TRAIN_ARGS:-}"
```

Every arm below is then one command from its own terminal, since `iexec` holds the terminal (`/ws/djinn:27-29`). `--run_name` suffixes the run directory with the arm's name (`cli_args.py:28`, `:113-114`). `--max_iterations` stops the arm, and since the CMA-ES generation cap is derived from it where `max_cma_iter` is unset (`train.py:387-388`), every arm sets `cmaes.max_cma_iter=90`, the cap the new run held, (45000 − 9000) / 400. Nothing else reads the iteration count before the late start, the velocity curriculum that did being commented out (`../tron1-rl-isaaclab-cozum/environments/environments/tasks/locomotion/cfg/quadruped/base_env_cfg.py:1459-1463`). A resume continues for `--max_iterations` further iterations from its checkpoint (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/runners/copt_on_policy_runner.py:373-376`). The defect left standing is the disabled Hydra decorator, which the override replaces only for the paths named.

### 4.3 Phase 0, measure the violent episodes, no training

Replay the new run's `model_7599.pt` on all 64 designs of generation 18 on the task's rough terrain under its sampled commands, 32 environments for 1000 steps each, and record per design the share of steps with a vertical base speed above 2 m/s and the falls. It answers whether the episodes of section 3.9 belong to the light and strong designs, to the weak ones, or to the terrain, which decides whether the `pen_lin_vel_z` price of phase 1 acts on the policy or on the simulator, and whether phase 2 must also bound the torque per kilogram from above. The change is one statistic added to `scripts/replay_stats.py` and one launcher, run as two queues in the two slots, about 1.5 hours together. The policy dump flag is left off, since neither the value nor the observations are needed, and the dumps are deleted once read.

```python
# context/artefacts/quadruped_copt-2026-11-26_07-19-34-pronk/scripts/replay_stats.py, after vz_rms at :70. Over every
# environment, terminated or not, from 1 s after each reset, since a violent episode may end in a fall.
    out["vz_above_2_share"] = float((np.abs(v[..., 2]) > 2.0)[valid].mean())
```

```bash
#!/bin/bash
# context/artefacts/quadruped_copt-2026-11-26_07-19-34-pronk/scripts/run_phase0.sh <queue 0|1>, inside
# isaac-lab-base-shreyas-gpu1, plans/quadruped_copt_improvement3.md section 4.3. Replays model_7599.pt of the new run
# on every design of generation 18 on rough terrain under sampled commands, the even individuals in queue 0 and the
# odd in queue 1. Each design is one directory linking the run's params and checkpoint, holding the design's row of
# designs/design_parameters_7599.csv as its designs/base_design.csv, as in section 3.6.
set -u
cd /workspace/isaaclab
mkdir -p /tmp/c3path && ln -sfn /workspace/isaaclab/biped/design_generator /tmp/c3path/design_generator
export PYTHONPATH=/workspace/isaaclab/biped/co_optimisation:/tmp/c3path
RUN=/workspace/isaaclab/logs/rsl_rl/quadruped_copt/2026-11-26_07-19-34
E=/workspace/isaaclab/logs/rsl_rl/quadruped_copt_eval3
CSV=$RUN/designs/design_parameters_7599.csv
BASE="--task Isaac-Quadruped-Copt-MoRAL-Rough-Play-v0 --seed 42 --headless --device cuda:0 --policy-type COPT-MORAL --num_envs 32 --copt_run_obs_groups --copt_baseline_design --video_length 1000"
for i in $(seq "$1" 2 63); do
  n=$(printf %04d "$i"); d=$E/p0_g18i$i
  mkdir -p $d/designs && ln -sfn $RUN/params $d/params && ln -sfn $RUN/model_7599.pt $d/model_7599.pt
  { head -1 $CSV; awk -F, -v i="$i" 'NR > 1 && $1 == i' $CSV; } > $d/designs/base_design.csv
  ./isaaclab.sh -p biped/scripts/rsl_rl/play.py $BASE --checkpoint_path $d/model_7599.pt \
    --copt_design_xml $RUN/copt_usds/gen_0018/individual_$n.xml > $d/play.log 2>&1
  echo "=== p0_g18i$i exit $? $(date -u +%H:%M:%S)"
done
```

```bash
# Launch from the host, one queue per slot, then read every design on the host and delete the dumps.
docker exec -d isaac-lab-base-shreyas-gpu1 bash -c "/workspace/isaaclab/logs/rsl_rl/quadruped_copt_eval3/run_phase0.sh 0 > /workspace/isaaclab/logs/rsl_rl/quadruped_copt_eval3/phase0_q0.log 2>&1"
docker exec -d isaac-lab-base-shreyas-gpu1 bash -c "/workspace/isaaclab/logs/rsl_rl/quadruped_copt_eval3/run_phase0.sh 1 > /workspace/isaaclab/logs/rsl_rl/quadruped_copt_eval3/phase0_q1.log 2>&1"
cd /ws/context/artefacts/quadruped_copt-2026-11-26_07-19-34-pronk
python3 scripts/replay_stats.py /ws/IsaacLab/logs/rsl_rl/quadruped_copt_eval3 $(printf 'p0_g18i%d ' $(seq 0 63)) > phase0.jsonl
```

The launcher is copied to `IsaacLab/logs/rsl_rl/quadruped_copt_eval3/`, which the container sees, as the earlier launchers were. `phase0.jsonl` is joined to the design's mass and torque per kilogram by its `individual` column through `scripts/generations.py`.

### 4.4 Phase 1, every reweighting the investigation identified, H5 and H7

Motivation. Section 3.4 found the bound ahead of the narrow trot and both below the flying trot, so the reward must be steepened toward the flying trot rather than moved between the two local optima. A canonical comparison shows why the slope is shallow. `legged_gym` prices the vertical velocity at -2.0, the roll and pitch rate at -0.05 and the joint acceleration at -2.5e-7 against a linear tracking weight of 1.0 (`/ws/external/legged_gym/legged_gym/envs/base/legged_robot_config.py:133-140`), Isaac Lab's velocity task the same (`/ws/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py:235-245`), and both multiply every weight by the step (`/ws/external/legged_gym/legged_gym/envs/base/legged_robot.py:554`, `/ws/IsaacLab/source/isaaclab/isaaclab/managers/reward_manager.py:150`), so their ratios compare directly with this repository's. `RewardsCfg` copied those three penalties verbatim while raising the tracking weight to 10 (`base_env_cfg.py:1156-1182`), so each stands tenfold below its canonical ratio, the observation the predecessor's study made of the roll and pitch rate alone.

Methodology. Every term of `rewards.npy` is a rate per second linear in its weight, so a weight multiplied by f moves a replay's total by (f − 1) times the term's dumped rate. `scripts/reprice_arms.py` applies each candidate to the donor replays under the new run's weights, output `reprice_arms.txt`.

| Term | Weight now | Canonical at a tracking weight of 10 | R6, flying trot | R15, narrow trot | R18, bound | Proposed |
|---|---|---|---|---|---|---|
| `pen_ang_vel_xy` | -0.05 | -0.5 | -0.007 | -0.059 | -0.415 | -0.2 |
| `pen_lin_vel_z` | -2.0 | -20 | -0.140 | -0.038 | -0.042 | -4.0 |
| `pen_foot_landing_vel` | -0.3 | none, a function of this repository | -0.149 | -0.210 | -0.230 | -0.6 |
| `feet_air_time` | 12 | 10, at `legged_gym`'s 1.0, another kernel | +0.237 | -0.174 | -0.017 | 18 |
| `pen_joint_accel` | -2.5e-7 | -2.5e-6 | -0.153 | -0.125 | -0.076 | -2.5e-7, unchanged |

The roll and pitch rate separates the bound from either trot more than any other term, and at -0.2, a step of four toward the canonical -0.5, it costs the bound 1.24 per second more and the flying trot 0.02. The landing velocity is lowest for the flying trot, and doubling it adds 0.08 to that trot's lead over the bound. The air time is the one term that separates the flying trot from the narrow trot, +0.24 against -0.17 per second, and a half step to 18 adds 0.21 to that lead, the half step because the term is negative in generation 0 of every run, -0.22 to -0.25 per second (section 3.3), and a larger weight raises that early cost in the same proportion. The vertical velocity is the exception. On flat ground it costs the flying trot more than the bound, its flight phase moving the trunk at 0.27 m/s RMS against the bound's 0.14, so doubling it narrows the flying trot's lead by 0.10. It is included for H7, its rate in training reaching -2.85 per second by generation 18 against -0.04 on flat ground, the violent episodes of section 3.9 then costing their policy twice as much. The joint acceleration is left unchanged, since at matched iterations the bound pays half what the flying trot pays, 0.076 against 0.153, the flying trot paying less only at iteration 8000, so raising it would favour the bound when the gait is chosen.

| Weights | R6, flying trot | R15, narrow trot | R18, bound | R6 over R18 | R6 over R15 | R15 over R18 |
|---|---|---|---|---|---|---|
| New run's | 14.96 | 13.37 | 14.19 | 0.77 | 1.59 | -0.82 |
| P1a | 14.77 | 12.85 | 12.66 | 2.10 | 1.91 | 0.19 |
| P1b | 14.91 | 12.89 | 12.71 | 2.20 | 2.01 | 0.19 |

| Arm | Change from the new run | Question |
|---|---|---|
| P1a | `pen_ang_vel_xy` -0.2, `pen_lin_vel_z` -4.0, `pen_foot_landing_vel` -0.6, `feet_air_time` 18, C2 and C3b kept | Whether every identified reweighting together restores the flying trot |
| P1b | P1a less the vertical velocity price, `pen_lin_vel_z` -2.0 | Whether the vertical velocity price, the only change that taxes the flying trot on flat ground, helps through the violent episodes or hurts through the flight phase |

Both arms nearly triple the flying trot's lead over the bound and put the narrow trot ahead of the bound by 0.19 per second, reversing the ordering that section 3.4 found the reward change to have set, while keeping the abduction and action prices the user chose.

```bash
# Slot 1, arm P1a, to iteration 2400.
COPT_TRAIN_ARGS="--run_name P1a --max_iterations 2400 --cfg_override cmaes.max_cma_iter=90 env.rewards.pen_ang_vel_xy.weight=-0.2 env.rewards.pen_lin_vel_z.weight=-4.0 env.rewards.pen_foot_landing_vel.weight=-0.6 env.rewards.feet_air_time.weight=18.0" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
# Slot 2, arm P1b, to iteration 2400.
COPT_TRAIN_ARGS="--run_name P1b --max_iterations 2400 --cfg_override cmaes.max_cma_iter=90 env.rewards.pen_ang_vel_xy.weight=-0.2 env.rewards.pen_foot_landing_vel.weight=-0.6 env.rewards.feet_air_time.weight=18.0" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
```

The arm that passes the gate is landed in `CoptRewardsCfg` after `pen_action_smoothness` (`base_env_cfg.py:1342`), the block below being P1a's, P1b's omitting `pen_lin_vel_z`. The shared `RewardsCfg` keeps its weights for the plain and HIM tasks, which is the defect left standing, and the overrides are then dropped from the later phases' commands.

```python
    # Phase 1 of plans/quadruped_copt_improvement3.md section 4.4. RewardsCfg copied legged_gym's penalties while
    # raising the tracking weight to 10, so each stood tenfold below its canonical ratio. The roll and pitch rate
    # moves a step of four toward it, the vertical velocity a step of two, and the landing velocity and air time,
    # which separate the flying trot from the bound and the narrow trot, rise by two and by one half. RewardsCfg
    # keeps -0.05, -2.0, -0.3 and 12 for the plain and HIM tasks.
    pen_ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.2)
    pen_lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-4.0)
    pen_foot_landing_vel = RewTerm(
        func=mdp.foot_landing_vel_v3,
        weight=-0.6,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="foot_.*_Link"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="foot_.*_Link"),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "foot_radius": 0.022,
            "about_landing_threshold": 0.04,
            "force_threshold": 1.0,
        },
    )
```

The air time is raised on the `feet_air_time` term `CoptRewardsCfg` already defines (`base_env_cfg.py:1305-1315`), its weight alone changing.

```python
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_v3,
        weight=18.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="foot_.*_Link"),
            "command_name": "base_velocity",
            "threshold_min": 0.15,
            "threshold_max": 0.45,
            "reference_height": 0.35,
        },
    )
```

If neither arm passes, the next step is the canonical roll and pitch rate, `env.rewards.pen_ang_vel_xy.weight=-0.5`, on the better of the two, before phase 2.

#### 4.4.1 Results of arm P1a, executed 2026-11-27

P1a ran 2400 iterations on GPU 1. Its air time stayed negative in every generation, -0.16 per second in generation 1, and its vertical velocity cost grew from -0.34 to -2.56 per second by generation 4, the doubled price growing with the violent episodes rather than suppressing them. On the donor its `model_1999.pt` and `model_2399.pt` are a clean narrow trot, ρ +0.89 to +0.91 on the diagonals and -0.77 to -0.89 front and rear, duty 0.45, air -0.03 to -0.06, so it fails the air time half of the gate, as the repricing of this section predicted for the vertical velocity price on flat ground. Full record in `../context/quadruped_copt_improvement.md` section 1.

#### 4.4.2 Results of arm P1b, executed 2026-11-27

P1b ran 2400 iterations on GPU 0 and is the first actuator run to pass the gate. Its air time was positive from generation 1, +0.040 rising to +0.068 by generation 4, and its `model_1999.pt` on the donor is a flying trot, ρ +0.90 and +0.89 on the diagonals, -0.49 and -0.60 front and rear, duty 0.35, air +0.135. The trot loosened by `model_2399.pt`, ρ +0.73 and +0.70, duty 0.43, air +0.045, while the return fell from 212 in generation 1 to 133 in generation 4, so the reweighting restores the trot but not the decline from generation 3. P1b won phase 1 and its overrides were carried into every later arm.

### 4.5 Phase 2, keep the shelf within what a design can carry, H6 and H7

With the winner of phase 1, add abduction thresholds to `ActuatorAdequacyFilter` in `QuadrupedALLCMAESCfg`, the configuration that calls it (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/config/cmaes_cfg.py:262-270`), so that the slow and weak abduction picks of section 3.8 are refused as the hip and knee picks already are. The filter reads its thresholds per joint class and refuses a design whose class is named (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/utils/filters.py:476-490`), and `min_velocity` also removes a pick from the actuator window through `admits_actuator` (`filters.py:493-498`, `usd_generator.py:1550-1554`), so no code changes. The abduction values repeat the hip's, the two joints sharing the A1 assembly. A peak load of 1.0 refuses none of the designs of generations 0 to 6, whose largest abduction peak load was 0.98, and the outliers of 1.18 to 3.06 thereafter, and a velocity floor of 8.5 rad/s refuses the HEBI X8-16. No abduction sag threshold is proposed, the largest abduction sag of generation 5 already being 0.111 rad on admissible picks.

| Arm | Change | Question |
|---|---|---|
| P2a | Phase 1's winner with the abduction thresholds, from iteration 0 to 4800 | Whether the collapse of generation 10 and the violent episodes disappear |
| P2b | Phase 1's winner resumed from its `model_2399.pt` to 4800, no threshold | The control, the same reward meeting the shelf as it stands |

```bash
# Slot 1, P2a. The phase 1 overrides are kept until the winner is landed in CoptRewardsCfg.
COPT_TRAIN_ARGS="--run_name P2a --max_iterations 4800 --cfg_override cmaes.max_cma_iter=90 cmaes.filter_params.ActuatorAdequacyFilter.max_peak_load.abad=1.0 cmaes.filter_params.ActuatorAdequacyFilter.min_velocity.abad=8.5" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
# Slot 2, P2b, the winner's run directory under logs/rsl_rl, 2400 further iterations.
COPT_TRAIN_ARGS="--run_name P2b --max_iterations 2400 --cfg_override cmaes.max_cma_iter=90" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1 quadruped_copt/<P1 winner> model_2399.pt resume
```

The thresholds are landed in `QuadrupedALLCMAESCfg.filter_params` if P2a passes the gate and keeps its return through generation 11.

```python
    filter_params: dict = {
        "ActuatorAdequacyFilter": {
            "stiffness": {"abad": 40.0, "hip": 40.0, "knee": 50.0},
            "peak_factor": 3.141592653589793,  # pi / (8 beta) / 0.25 at a trot duty factor beta of 0.5
            # The abduction repeats the hip, the two sharing the A1 assembly, refusing the weak and slow abduction
            # picks that entered from generation 7. plans/quadruped_copt_improvement3.md section 4.5.
            "max_peak_load": {"abad": 1.0, "hip": 1.0, "knee": 1.0},
            "max_sag_rad": {"hip": 0.10, "knee": 0.16},
            "min_velocity": {"abad": 8.5, "hip": 8.5, "knee": 15.0},
        },
    }
```

The defect this leaves standing is that the window still widens on a timetable, which phase 6 addresses. Should phase 0 show the violent episodes on light designs with strong picks, an upper bound on the torque per kilogram follows, its threshold read from `phase0.jsonl`.

#### 4.5.1 Results of arm P2a, executed 2026-11-27

Both arms resumed P1b's `model_2399.pt` to 4398, the thresholds refusing nothing before generation 7 by this section's count, which saved ten hours. P2a held a return of about 104 through generations 7 to 10 with air time +0.09 to +0.14, and its `model_4398.pt` is the cleanest flying trot of the study, ρ +0.94 and +0.94, -0.48 and -0.50 front and rear, duty 0.33, air +0.182. Phase 2 verdict, the thresholds win. Run from iteration zero together with other changes, the thresholds coincided with a crash at the first swap, a foot measured 30 m from its hip in `apply_standing_height` (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/utils/update.py:565`), which section 4.11 attributes more likely to the run length.

#### 4.5.2 Results of arm P2b, executed 2026-11-27

The control declined from generation 7, return 88.6 to 69.4 and air time +0.086 to +0.026 by generation 10, and its `model_4398.pt` still trots but loosely, ρ +0.68 and +0.72, duty 0.43, air +0.097, with the largest roll and pitch rate of any replay, 0.97 rad/s. Phase 0, replaying the new run's `model_7599.pt` on all 64 designs of generation 18, found no step above 2 m/s of vertical speed on any design, so the violent episodes belong to training, its sampled actions and randomisation, rather than to a design class, and no upper bound on the torque per kilogram is needed.

### 4.6 Phase 3, the trust region, H2

Motivation. Section 3.7 inferred from the learning rate alone that updates overshoot the trust region, since the KL the schedule reads is never logged. Phase 3 first logs it and then tests the two remedies the inference implies. Methodology. `CoptPPO.update` already computes the mean KL of every mini batch for its schedule (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/algorithms/copt_ppo.py:203-225`). The change accumulates it and the share of updates above twice the target into the returned losses, which the runner writes as `Loss/kl_mean` and `Loss/kl_over_target` with every other loss (`/ws/rsl_rl/rsl_rl/runners/on_policy_runner.py:211-212`). It adds two scalars and changes no update, so it lands before the arms and stays.

```python
# co_optimisation/algorithms/copt_ppo.py, update, beside the other accumulators at :142-147
        mean_model_estimation_loss = 0
        # The mean KL of the updates and the share above twice its target, which the schedule reads and never
        # logged, so that a rate at its floor can be told from updates that overshoot the trust region.
        mean_kl = 0.0
        kl_over_target = 0
```

```python
# co_optimisation/algorithms/copt_ppo.py, update, inside the adaptive block after the all_reduce at :217-219
                    mean_kl += kl_mean.item()
                    kl_over_target += int(kl_mean > self.desired_kl * 2.0)
```

```python
# co_optimisation/algorithms/copt_ppo.py, update, after loss_dict is built at :342-348
        if self.desired_kl is not None and self.schedule == "adaptive":
            loss_dict["kl_mean"] = mean_kl / num_updates
            loss_dict["kl_over_target"] = kl_over_target / num_updates
```

| Arm | Change from the best configuration so far | Question |
|---|---|---|
| P3a | `reinit_lr_each_generation` false, arm Q5 of `/ws/plans/copt_improvement.md` section 8.1 | Whether the reset, undone within an iteration, only perturbs |
| P3b | `num_learning_epochs` 3 in place of 5 | Whether twelve updates an iteration instead of twenty keep the KL within its target at a usable rate |

```bash
COPT_TRAIN_ARGS="--run_name P3a --max_iterations 4800 --cfg_override cmaes.max_cma_iter=90 cmaes.reinit_lr_each_generation=False" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
COPT_TRAIN_ARGS="--run_name P3b --max_iterations 4800 --cfg_override cmaes.max_cma_iter=90 agent.algorithm.num_learning_epochs=3" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
```

The arm read is `Loss/kl_over_target` per generation beside `Loss/learning_rate`, a share near zero at a rate above the floor being the aim. A winner is landed in the actuator search's own classes, `QuadrupedALLCMAESCfg` and `PFQuadrupedCoptMorALALLPPORunnerCfg` (`../tron1-rl-isaaclab-cozum/environments/environments/tasks/locomotion/agents/quadruped_rsl_rl_ppo_cfg.py:119-130`), so that the link length search and the plain tasks keep theirs.

```python
# co_optimisation/config/cmaes_cfg.py, QuadrupedALLCMAESCfg, P3a
    # The reset to 1e-3 at each swap is undone within one iteration. plans/quadruped_copt_improvement3.md 4.6.
    reinit_lr_each_generation: bool = False
```

```python
# agents/quadruped_rsl_rl_ppo_cfg.py, PFQuadrupedCoptMorALALLPPORunnerCfg, P3b
    # Twelve updates an iteration rather than twenty, the KL having exceeded twice its target at the floor of the
    # learning rate. plans/quadruped_copt_improvement3.md section 4.6.
    algorithm = PFQuadrupedPPORunnerCfg().algorithm.replace(num_learning_epochs=3)
```

#### 4.6.1 Results of arm P3a, executed 2026-11-27

P3a, the reset off, ran 1600 iterations and was the first arm whose return did not decline at generation 3, 230, 225 and 214, but its `model_1599.pt` pronks on the donor, ρ +0.75 on the diagonals and +0.95 and +0.88 front and rear, so it fails the gate. The reset acts as the perturbation that let P1b leave the pronk. P3a ran on packages installed before the KL logging, a launcher defect described in `../context/quadruped_copt_improvement.md` section 3.3, so its KL is not recorded.

#### 4.6.2 Results of arm P3b, executed 2026-11-28

The KL, logged from P3b on, confirms section 3.7. At five epochs a fifth to nearly a half of updates exceed twice the target at the floor of the rate, 0.21 in generation 0 to 0.46 by generation 3 (P4a), and three epochs lower that share to 0.21 and 0.32 in generations 1 and 2, at twice the rate. P3b's `model_1599.pt` is a bounding pronk with flight, ρ +0.65 on the diagonals and +0.92 and +0.95 front and rear, air +0.217, so it fails the gate, and a positive air time in training does not by itself signal a trot. Neither arm wins phase 3.

### 4.7 Phase 4, gains that follow the mass, H1

Motivation. The fixed gains of section 3.2 make a design of 7 kg 2.6 times stiffer per kilogram than one of 18.7 kg. GenLoco scales the PD gains of each randomised quadruped with its mass [2], and the vendored MorAL clone multiplies Kp and Kd each by the robot's total mass over 12 kg, raised to an exponent it writes out as 1.0 (`../tron1-rl-isaaclab-cozum/MorAL/legged_gym/legged_gym/envs/base/legged_robot.py:570-580`). With both gains proportional to the mass, the body's vertical natural frequency on its legs and its damping ratio are the donor's whatever the picks. Methodology. An optional field of `CMAESCfg`, `gain_mass_exponent` p, sets each group's stiffness and damping to the baseline's times (m_d / m_0)^p, m_d being the design's total mass and m_0 the baseline's, both summed from the emitted documents by `_document_mass` (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/runners/usd_generator.py:503-507`). A group whose gain scale the search names keeps it, and None, the default, writes no gain, as before. The gains reach the simulation through the path the gain search already uses, `apply_actuator_params` writing `stiffness` and `damping` per environment (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/utils/respawn.py:278`), which also replaces the environment's startup gain randomisation for these runs, as a gain search does. The cost is one more emission of each design's document at each swap.

```python
# co_optimisation/config/cmaes_cfg.py, CMAESCfg, after shank_foot_gap at :134
    gain_mass_exponent: float | None = None
    """Each joint group's stiffness and damping set to the baseline's times (m_d / m_0) ** gain_mass_exponent, m_d the
    design's total mass and m_0 the baseline's, as GenLoco scales its PD gains, a group whose gain scale the search
    names keeping it. None, the default, writes no gain, the environment's own staying."""
```

```python
# co_optimisation/runners/usd_generator.py, DesignGeneratorBase, beside builder_kwargs at :673
    # CMAESCfg.gain_mass_exponent, set by the caller after construction. None, the default, writes no gain.
    gain_mass_exponent: float | None = None
```

```python
# co_optimisation/runners/usd_generator.py, DesignGeneratorBase, before _actuator_params at :938
    def _gain_mass_scale(self, spec) -> float | None:
        """(m_d / m_0) ** gain_mass_exponent of *spec*, the masses of the emitted documents, None when unset."""
        if self.gain_mass_exponent is None:
            return None
        if getattr(self, "_baseline_mass", None) is None:
            self._baseline_mass = _document_mass(
                self.family.build_xml(self._spec_from_parameters({}), **self.builder_kwargs))
        mass = _document_mass(self.family.build_xml(spec, **self.builder_kwargs))
        return (mass / self._baseline_mass) ** float(self.gain_mass_exponent)
```

```python
# co_optimisation/runners/usd_generator.py, _actuator_params, the scale before the loop at :945 and the gains at
# the end of the loop body, before out[group] at :962
        mass_scale = self._gain_mass_scale(spec)
        for group, actuator in zip(self.family.groups, spec.actuators()):
            ...
            if mass_scale is not None:
                for gain in ("stiffness", "damping"):
                    if gain not in params and hasattr(self.baseline, f"{group}_{gain}"):
                        params[gain] = getattr(self.baseline, f"{group}_{gain}") * mass_scale
            out[group] = {k: float(v) for k, v in params.items()}
```

```python
# scripts/rsl_rl/train.py, after the shank_foot_gap wiring at :397-398
        if getattr(cmaes_cfg, "gain_mass_exponent", None) is not None:
            design_generator.gain_mass_exponent = float(cmaes_cfg.gain_mass_exponent)
```

| Arm | Change from the best configuration so far | Question |
|---|---|---|
| P4a | `cmaes.gain_mass_exponent=1.0`, GenLoco's proportion | Whether gains that follow the mass remove the decline from generation 3 |
| P4b | `cmaes.gain_mass_exponent=0.5` | Whether a half proportion suffices, the light designs keeping more of their stiffness |

```bash
COPT_TRAIN_ARGS="--run_name P4a --max_iterations 4800 --cfg_override cmaes.max_cma_iter=90 cmaes.gain_mass_exponent=1.0" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
COPT_TRAIN_ARGS="--run_name P4b --max_iterations 4800 --cfg_override cmaes.max_cma_iter=90 cmaes.gain_mass_exponent=0.5" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
```

Two defects are left standing. The filter's `stiffness` of 40, 40 and 50 (`cmaes_cfg.py:265`) still prices the sag at the baseline's gains, overstating it for heavy designs and understating it for light ones under P4, and no observation carries the gains, `actuatorGainObs` reading only a searched scale. A heavy design with a weak pick saturates sooner under a raised Kp, which the hip and knee peak load thresholds and those of phase 2 already bound.

#### 4.7.1 Results of arm P4a, executed 2026-11-28

P4a, gains scaled by the full mass ratio, returned 232 and 201 in generations 1 and 3 but its `model_1599.pt` pronks, ρ +0.80 on the diagonals and +0.98 and +0.96 front and rear, with the fastest growing vertical velocity cost, -0.45 to -1.22 per second, so it fails the gate.

#### 4.7.2 Results of arm P4b, executed 2026-11-28

P4b, the half proportion, passes the gate, air +0.143 in generation 1 and its `model_1599.pt` a flying trot, ρ +0.84 and +0.83 on the diagonals, -0.53 and -0.37 front and rear, duty 0.31, air +0.308, the most of any trot, its return peaking at 244 in generation 2. Phase 4 verdict, the half proportion.

### 4.8 Phase 5, inputs on one scale, H3 and H4

Motivation. No input of either network is normalised, while the actuator log ratios span -1.55 to +2.72 and the critic reads the masses of 25 bodies in kilograms (section 3.5). The scale of an input sets the size of every Adam step through the first layer [4][7], observation normalisation is the standing recommendation for on-policy learning [8], and each design swap moves the input distribution the networks see. Methodology. The actor critic already carries running mean and variance normalisers for the actor's and the critic's inputs, the estimator's output included in the actor's (`../tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/modules/copt_actor_critic.py:86-87`, `:209-219`), updated at every step by PPO (`/ws/rsl_rl/rsl_rl/algorithms/ppo.py:160`). They are off in every run, and not only by choice. The runner falls back to `empirical_normalization` only when the policy's own fields are None (`copt_on_policy_runner.py:560-573`), and those fields reach it as empty dictionaries from their unset configclass default (`params/copt_agent.yaml:33-34` of the new run), so the agent's `empirical_normalization` never takes effect. That defect is recorded and left standing, both arms setting the policy's fields directly.

| Arm | Change from the best configuration so far | Question |
|---|---|---|
| P5a | `actor_obs_normalization` and `critic_obs_normalization` true | Whether inputs on one scale let the actor separate designs and hold the trot as the population widens |
| P5b | `critic_obs_normalization` true alone | Whether the critic's scale alone accounts for the effect, the actor's inputs staying as trained |

```bash
COPT_TRAIN_ARGS="--run_name P5a --max_iterations 4800 --cfg_override cmaes.max_cma_iter=90 agent.policy.actor_obs_normalization=True agent.policy.critic_obs_normalization=True" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
COPT_TRAIN_ARGS="--run_name P5b --max_iterations 4800 --cfg_override cmaes.max_cma_iter=90 agent.policy.actor_obs_normalization=False agent.policy.critic_obs_normalization=True" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
```

A replay of a normalised arm passes the same agent overrides to `play.py`, since its normalisers are part of the checkpoint the replay loads. A winner is landed in `PFQuadrupedCoptMorALALLPPORunnerCfg`.

```python
# agents/quadruped_rsl_rl_ppo_cfg.py, PFQuadrupedCoptMorALALLPPORunnerCfg
    # Running mean and variance normalisation of the actor's and the critic's inputs, set on the policy because the
    # runner's fallback to empirical_normalization never fires. plans/quadruped_copt_improvement3.md section 4.8.
    policy = PFQuadrupedPPORunnerCfg().policy.replace(actor_obs_normalization=True, critic_obs_normalization=True)
```

#### 4.8.1 Results of arm P5a, executed 2026-11-28

P5a, both normalisers, is the strongest arm. Its return held from generation 1 to 3, 213, 208 and 211, with no decline, its air time rose every generation to +0.173, and its `model_1599.pt`, replayed with the same agent overrides, is a flying trot closer to the link length run's than any other, ρ +0.94 and +0.92 on the diagonals, -0.56 and -0.51 front and rear, duty 0.35, air +0.221 against R6's +0.237, and the lowest roll and pitch rate of any trot, 0.29 rad/s. Its KL overshoot is the largest, 0.47 to 0.49 of updates. A repeat with seed 43, P5r, gave positive air time from generation 1 and a return of 215 to 195, and its `model_1599.pt` is also a flying trot, ρ +0.86 and +0.82 on the diagonals, -0.14 and -0.37 front and rear, duty 0.29, air +0.317, so P5a's trot survives a change of seed, the only result of the study replicated.

#### 4.8.2 Results of arm P5b, executed 2026-11-28

P5b, the critic normaliser alone, returned 237, 226 and 219 with air rising to +0.153, and its `model_1599.pt` is a flying trot, ρ +0.85 and +0.86, -0.58 and -0.48 front and rear, duty 0.35, air +0.205. The critic's scale accounts for most of the effect. Phase 5 verdict, normalisation wins, both arms passing the gate without the decline of generation 3.

### 4.9 Phase 6, widen the shelf on performance rather than on a timetable, H6 and H7

Motivation. The actuator window widens linearly with the generation index whatever the policy does (`usd_generator.py:1572-1582`), so the weak and slow picks of generation 7 arrived while the return was already falling. Automatic domain randomisation widens a distribution only when performance at its boundary clears a threshold [14]. Methodology. An optional field of `CMAESCfg`, `window_gate` κ, makes the window advance one generation's step only when the generation just trained reached κ times the best generation mean return so far, R̄_g ≥ κ max R̄, and hold otherwise. R̄_g is the mean of the last 100 completed episodes when the swap begins, the buffer the runner already keeps for `Train/mean_reward` (`copt_on_policy_runner.py:347`). The geometry box keeps its timetable, and None, the default, keeps the window's. Returns are positive in every generation of the three runs, 13 to 280 (section 3.3), which the ratio test requires.

```python
# co_optimisation/config/cmaes_cfg.py, CMAESCfg, after gain_mass_exponent
    window_gate: float | None = None
    """pick_schedule "window_from_reference" only, the share of the best generation mean return so far that a
    generation must reach for the actuator window to widen by one generation's step, as automatic domain
    randomisation widens on performance. None, the default, widens it on the timetable of the generation index."""
```

```python
# co_optimisation/runners/usd_generator.py, CatCMAESDesignGenerator, class attributes after the docstring at :1469
    # CMAESCfg.window_gate, set by the caller after construction. None, the default, keeps the timetable.
    window_gate: float | None = None
    _window_generation: int = 0
    _best_generation_return: float | None = None

    def record_generation_return(self, mean_return: float) -> None:
        """Advance the actuator window one generation's step when *mean_return* reaches window_gate times the best
        generation mean so far, the first generation always advancing. A no-op when window_gate is None."""
        if self.window_gate is None:
            return
        best = self._best_generation_return
        if best is None or mean_return >= self.window_gate * best:
            self._window_generation += 1
        self._best_generation_return = mean_return if best is None else max(best, mean_return)
```

```python
# co_optimisation/runners/usd_generator.py, _random_phase_picks at :1592-1595, the window's generation
            for group in self.cat_groups:
                window = generation if self.window_gate is None else self._window_generation
                support = self._window_support(group, window)
```

```python
# co_optimisation/runners/usd_generator.py, CatCMAESDesignGenerator.get_state and load_state at :1653-1664, so that a
# resume keeps the gated window, a state pickled before the field reading the timetable's start
        return {**super().get_state(), ..., "window_generation": self._window_generation,
                "best_generation_return": self._best_generation_return}
    ...
        self._window_generation = int(state.get("window_generation", 0))
        self._best_generation_return = state.get("best_generation_return")
```

```python
# co_optimisation/runners/copt_on_policy_runner.py, learn, inside the swap's inference block at :492-495, the random phase alone
                    if not self._copt_started and rewbuffer and hasattr(self._design_generator, "record_generation_return"):
                        self._design_generator.record_generation_return(sum(rewbuffer) / len(rewbuffer))
                        if self.writer is not None and self._design_generator.window_gate is not None:
                            self.writer.add_scalar("CMAES/window_generation", self._design_generator._window_generation, it)
```

```python
# scripts/rsl_rl/train.py, after the gain_mass_exponent wiring of section 4.7
        if getattr(cmaes_cfg, "window_gate", None) is not None:
            design_generator.window_gate = float(cmaes_cfg.window_gate)
```

| Arm | Change from the best configuration so far | Question |
|---|---|---|
| P6a | `cmaes.window_gate=0.9` | Whether a window that waits for the return keeps the population within what the policy can carry |
| P6b | `cmaes.window_gate=0.8` | Whether a looser gate widens as far by iteration 4800 without the collapse |

On the new run's record the two gates part company early. Generation 3 returned 211 against generation 1's 237, 0.89 of the best, so κ of 0.9 would have held the window there and κ of 0.8 would have let it pass until generation 6's 165, 0.70 (section 3.8).

```bash
COPT_TRAIN_ARGS="--run_name P6a --max_iterations 4800 --cfg_override cmaes.max_cma_iter=90 cmaes.window_gate=0.9" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
COPT_TRAIN_ARGS="--run_name P6b --max_iterations 4800 --cfg_override cmaes.max_cma_iter=90 cmaes.window_gate=0.8" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
```

The defect left standing is that a gated window may not reach the whole shelf by the late start of iteration 9000, so the CMA-ES phase then begins on a narrower prior than the timetable gives, which `CMAES/window_generation` records.

#### 4.9.1 Results of arm P6a, executed 2026-11-28

Within 1600 iterations neither gate bound, the return staying within 0.88 of its best, so `CMAES/window_generation` advanced every swap exactly as the timetable and both arms repeat P1b's configuration. P6a's `model_1599.pt` pronks, ρ +0.88 on the diagonals and +0.98 and +0.93 front and rear, air -0.030.

#### 4.9.2 Results of arm P6b, executed 2026-11-29

P6b's `model_1599.pt` is a diagonal gait with uncoupled pairs, ρ +0.82 on the diagonals, -0.10 and +0.08 front and rear, air -0.043, failing the gate. Phase 6 is undecided at this length. Its lasting result is that one configuration, P1b's, run three times gave a flying trot, a pronk and an uncoupled diagonal gait, seed 42 not making a run reproducible on the GPU, so a single arm's gait is weak evidence, whereas the return, air time and KL trends shared across arms are robust.

### 4.10 Order and expected outcome

| Step | Slot 1 | Slot 2 | Iterations | Hours |
|---|---|---|---|---|
| Phase 0 | queue 0 | queue 1 | none | 1.5 |
| Phase 1 | P1a | P1b | 0 to 2400 | 7.5 |
| Phase 2 | P2a | P2b | 0 to 4800, and 2400 to 4800 | 15 |
| Phase 3 | P3a | P3b | 0 to 4800 | 15 |
| Phase 4 | P4a | P4b | 0 to 4800 | 15 |
| Phase 5 | P5a | P5b | 0 to 4800 | 15 |
| Phase 6 | P6a | P6b | 0 to 4800 | 15 |

Each phase starts from the best configuration so far, its winner landed by the snippet of its section before the next begins, so that the later commands carry only their own overrides. If P1a or P1b trots, it carries into phases 2 to 6 and the final configuration is run to iteration 9000 and through the CMA-ES phase. If neither trots at -0.2 nor at the canonical -0.5, the bound is a property of the actuator variation under any of these rewards, and phase 4 moves ahead of phase 2. The decision rules of each phase are the gate of section 4.1, a generation 6 to 11 return within a tenth of generation 2's, and, for phases 2 and 6, no generation with more than five per cent of iterations below -5 per second in `pen_lin_vel_z` (section 3.9).

### 4.11 Attribution arms, when a slot is idle

The arms first proposed in phase 1 attribute the bound rather than remedy it, and run only when a slot is idle. The function override of section 4.2 lets them run from the same tree.

| Arm | Change from the new run | Question |
|---|---|---|
| A1 | C3b reverted, the abduction L1 at -0.5 | Whether the abduction price selected the bound |
| A2 | C2 and C3b both reverted at 64 designs over 4096 environments, the predecessor's reward at the new run's batch | Whether the population change alone yields the bound, H8 |
| A3 | The link length search with C2 and C3b | Whether the reward change bounds without actuator variation |

```bash
COPT_TRAIN_ARGS="--run_name A1 --max_iterations 2400 --cfg_override cmaes.max_cma_iter=90 env.rewards.pen_abad_deviation.func=@environments.tasks.locomotion.mdp:joint_deviation_l1 env.rewards.pen_abad_deviation.weight=-0.5" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
COPT_TRAIN_ARGS="--run_name A2 --max_iterations 2400 --cfg_override cmaes.max_cma_iter=90 env.rewards.pen_abad_deviation.func=@environments.tasks.locomotion.mdp:joint_deviation_l1 env.rewards.pen_abad_deviation.weight=-0.5 env.rewards.pen_action_rate.weight=-0.01 env.rewards.pen_action_smoothness.weight=-0.01" \
  /ws/djinn start-copt train quadruped moral actuator_leg_geometry 1
COPT_TRAIN_ARGS="--run_name A3 --max_iterations 2400" /ws/djinn start-copt train quadruped moral leg_geometry 1
```

A3 keeps the link length search's own late start of 6000 and its own `max_cma_iter`, so it needs no CMA-ES override.

#### 4.11.1 Appended combined arms, executed 2026-11-28 to 2026-11-29

The attribution arms were not run, the slot time going instead to combining the winners. C1, P1b with P2a's thresholds and P5a's normalisers to 4400 iterations, C1s44, the same with seed 44 to 3600, and C2, P1b with P5a's normalisers and P4b's half gain proportion to 3600, each crashed at the first swap, iteration 398 or 399, with the same error, a foot 30 m from its hip in `apply_standing_height`, and each hung holding the GPU until killed. No single change arm crashed, and no source file changed between them, so the trigger lay in the launch, the one setting shared by the three crashes and by no passing arm being a `--max_iterations` above 2400. C2b, C2 at 2400 iterations, passed the swaps at 399 and 799, which supports that reading, but collapsed at the swap of iteration 1200, a KL of 3.8 and a return of -38 to -46 with tracking 1.23 per second through generation 3, after returning 226 and 227 with air +0.12 and +0.15 in generations 1 and 2, so the normalisers and the half gain proportion, each passing alone, diverge together. The combined configuration over the wider distribution therefore remains untested past generation 3, and the crash, with the hang it leaves, is a defect to repair before the final configuration is run to iteration 9000.

## 5. Conclusion

The run bounds, and it does so from its first two generations on every design, while the link length run and the predecessor, under the reward the predecessor trained on, trot. The predecessor's trot was in place by iteration 799 and lost its flight phase and its rear width over the following 1600 iterations, so what looked like a trot emerging was a narrow trot settling. The three gaits rank the same under either reward, the link length run's flying trot first, the bound second and the narrow trot last, so both actuator runs settled in local optima below a solution neither found. The reward change of 2026-11-26 doubled the bound's lead over the narrow trot, the squared abduction price falling heavily on its inward rear stance, and the term that most separates the bound from either trot, the roll and pitch rate, stood tenfold below its canonical weight. The actuator search contributed the conditions common to both runs, a population whose mass spans a factor of 2.6 under fixed gains, an air time that never rose above zero and a decline from generation 3, and later the weak and slow picks that collapsed the new run from generation 7. The actuator envelope alone does not force the bound, the link length policy keeping its trot under the weakest picks of generation 18. The leg inertia, the critic's power to separate designs and the estimator are not the cause, the inertia spreading no wider than in the link length run, both actuator critics explaining 96 to 99 per cent of their targets, whose variance violent vertical episodes inflated, and the estimator's error being shared with a predecessor that trotted. The learning rate, held at its floor from generation 1 with a reset undone within an iteration, explains why the bound, once learned, was kept. Every penalty this reward copied from `legged_gym` stands tenfold below its canonical ratio to tracking. The remedy therefore begins with every reweighting the investigation identified together, the roll and pitch rate, the vertical velocity, the landing velocity and the air time, with one arm leaving out the vertical velocity, the only one that taxes the flying trot on flat ground. It proceeds through the abduction thresholds of the filter, the trust region, gains that follow the mass, inputs on one scale and a window that widens on performance, each a pair of arms on the two slots, each launched through one opt-in override so that no class is edited while an arm runs.

## Notation

| Symbol | Meaning | Unit | Section |
|---|---|---|---|
| Kp | Proportional gain of a joint servo | N m/rad | 2.1 |
| Kd | Derivative gain of a joint servo | N m s/rad | 2.1 |
| M | Joint space mass matrix of a design, M_jj its diagonal entry for joint j, the inertia beyond the joint about its axis plus the armature | kg m^2 | 3.2 |
| ω_n | Natural frequency of a servo on its joint inertia, sqrt(Kp / M_jj) | rad/s | 3.2 |
| ζ | Damping ratio of a servo, Kd / (2 sqrt(Kp M_jj)) | dimensionless | 3.2 |
| ρ | Pearson correlation of the contact indicators of two feet over valid steps | dimensionless | 3.6 |
| f | Factor multiplying a reward weight in a repricing | dimensionless | 4.4 |
| m_d, m_0 | Total mass of design d and of the baseline, summed from the emitted documents | kg | 4.7 |
| p | Exponent of the mass ratio that scales a design's stiffness and damping, `gain_mass_exponent` | dimensionless | 4.7 |
| R̄_g | Mean return of the last 100 completed episodes when generation g's swap begins | dimensionless | 4.9 |
| κ | Share of the best generation mean return a generation must reach for the actuator window to widen, `window_gate` | dimensionless | 4.9 |

## Bibliography

Author lists, venues and years are those registered in `/ws/context/literature.md`, the short form being kept where the register keeps it.

1. Raibert, M. H. Trotting, pacing and bounding by a quadruped robot. Journal of Biomechanics 23 Suppl. 1, pages 79 to 98, 1990. DOI 10.1016/0021-9290(90)90043-3.
2. Feng, G., Zhang, H., Li, Z., Peng, X. B., Basireddy, B., Yue, L., Song, Z., Yang, L., Liu, Y., Sreenath, K., Levine, S. GenLoco, Generalized Locomotion Controllers for Quadrupedal Robots. CoRL 2022. arXiv:2209.05309.
3. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.
4. Kingma, D. P., Ba, J. Adam, A Method for Stochastic Optimization. ICLR 2015. arXiv:1412.6980.
5. Ghosh, D., Rahme, J., Kumar, A., Zhang, A., Adams, R. P., Levine, S. Why Generalization in RL is Difficult, Epistemic POMDPs and Implicit Partial Observability. NeurIPS 2021. arXiv:2107.06277.
6. Reda, Tao, van de Panne. Learning to Locomote, Understanding How Environment Design Matters for Deep Reinforcement Learning. Motion, Interaction and Games 2020. arXiv:2010.04304.
7. LeCun, Y., Bottou, L., Orr, G. B., Müller, K.-R. Efficient BackProp. In Neural Networks, Tricks of the Trade, Springer, 1998. DOI 10.1007/3-540-49430-8_2.
8. Andrychowicz, M., Raichuk, A., Stańczyk, P., Orsini, M., Girgin, S., Marinier, R., Hussenot, L., Geist, M., Pietquin, O., Michalski, M., Gelly, S., Bachem, O. What Matters In On-Policy Reinforcement Learning, A Large-Scale Empirical Study. arXiv:2006.05990, the venue not stated by the registered record.
9. Fu, Kumar, Malik, Pathak. Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots. CoRL 2021. arXiv:2111.01674.
10. Liang, Sun, Zhu, Zhang, Xiong, Wang, Li, Sreenath, Tomizuka. Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion. arXiv:2403.20001, no peer reviewed venue stated by the registered record.
11. Cheng, Shi, Agarwal, Pathak. Extreme Parkour with Legged Robots. ICRA 2024. arXiv:2309.14341.
12. Mysore, Mabsout, Mancuso, Saenko. Regularizing Action Policies for Smooth Control with Reinforcement Learning. ICRA 2021. arXiv:2012.06644.
13. Mittal, M., Rudin, N., Klemm, V., Allshire, A., Hutter, M. Symmetry Considerations for Learning Task Symmetric Robot Policies. ICRA 2024. arXiv:2403.04359.
14. OpenAI, Akkaya, I., Andrychowicz, M., Chociej, M., Litwin, M., and others. Solving Rubik's Cube with a Robot Hand. arXiv:1910.07113, 2019.
15. Margolis, G. B., Agrawal, P. Walk These Ways, Tuning Robot Control for Generalization with Multiplicity of Behavior. CoRL 2022. arXiv:2212.03238.
