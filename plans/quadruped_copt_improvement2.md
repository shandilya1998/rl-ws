# Quadruped Actuator Co-optimisation, Gait Degeneration in Pretraining, Root Causes and Remedy

> Status, IMPLEMENTED 2026-11-24 in the working tree, sections 6.1 to 6.4 and 6.6, except the arms of section 7, which are not yet run. Revised the same day after the user's review. The revision adds the arms that test the wide geometry box on its own, refactors the CMA-ES configurations into link length and actuator chains for both robots selected by `--design_search`, and moves the actuator observations into a new observation group read through the agent configurations. Written against the working tree of that date and against runs `quadruped_copt/2026-11-20_05-23-07`, the actuator and link length search, and `quadruped_copt/2026-10-26_04-55-55`, the link length only search that serves as its baseline. Paths are relative to `/ws/tron1-rl-isaaclab-cozum/` unless they begin with `/ws/`. Every derived table, every script and every cited video frame is preserved at `../context/artefacts/quadruped_copt-2026-11-20_05-23-07/`, since the log tree is transient. The numbers quoted below are printed by `scripts/factor_analysis.py` of that directory into `tables/factor_analysis_report.txt`. No literature is drawn upon, so every claim is attributed to the source tree or to a preserved artefact.

## 1. Introduction

The link length only co-optimisation of the quadruped pretrains to a competent gait, while the run that searches the actuator of every joint group alongside the link lengths pretrains to a gait the user describes by five defects, knees carried nearly straight, front feet placed too close or too far apart, a large backward swing of the rear legs, a trunk that is not parallel to the ground, and a sag that grows as the actuator catalogue widens. Because the final co-optimisation inherits the pretrained policy, the degradation of the pretraining is the problem to be solved first.

The question this document answers is why pretraining under actuator randomisation is worse than the baseline, and whether the cause is bad actuator choice. It proceeds from the training record, through the configuration and the code that differ between the two runs, to a static and a dynamic analysis of every one of the 9100 designs the two runs emitted, and to a within generation test of the CMA-ES fitness. It closes with the remedy, given as code to be applied, and with an ablation programme that confirms it, including whether the widened geometry box is trainable on its own.

The answer is that the actuator choices are part of the cause but not the whole of it. Two things were widened at once, the actuator shelf and the geometry box, and the policy and critic can observe neither the torque nor the speed of the actuator a design carries. Section 4 separates the contributions and section 5 states the findings.

## 2. The two runs and what differs between them

### 2.1 The configurations

The semantic diff of the two dumped `params/env.yaml` files (`tables/env_yaml_diff_baseline_vs_actuator.txt`) reduces to five rows. The orientation penalty `pen_flat_orientation` carries a weight of -3.0 in the actuator run against -1.0 in the baseline, `pen_undesired_contacts` carries -5.0 against -2.5, and `velocity_limit_sim` is set at 33, 33 and 22 rad/s on the abduction, hip and knee groups against unset in the baseline. The working tree has since returned both reward weights to the baseline's values and moved the caps to 36, 36 and 24 rad/s (`environments/environments/assets/config/quadruped_identified_cfg.py:34`, `:52`, `:71`). Every other environment parameter is identical, including the PD gains, the startup randomisation of masses by a factor of 0.9 to 1.1 and of gains by 0.85 to 1.15, and the action scale of 0.25.

The agent and co-optimisation configurations differ in three respects. The actuator run searches `actuator_leg_geometry` with `CatCMAESDesignGenerator`, late starts CMA-ES at iteration 9000 rather than 6000, and searches a much wider geometry box. Its `param_ranges` are thigh and shank scales of 0.5 to 1.5 and bend offsets of plus or minus 0.5 rad (`co_optimisation/co_optimisation/config/cmaes_cfg.py:147-153`). The baseline searched scales of 0.75 to 1.25, the range recorded in `scripts/rsl_rl/train.py` of commit `d791215`, and its design records show the bend offsets reaching plus or minus 0.10 rad at the thigh and plus or minus 0.25 rad at the knee by the end of its random phase (`designs/design_parameters_5999.csv` of the baseline), the configured bend ranges being recorded nowhere since the baseline predates `params/cmaes.yaml`. By the last random phase generation the actuator run's box reached scales of 0.59 to 1.44 and bends of plus or minus 0.42 rad, so its geometry spread is about twice the baseline's in scale, four times in thigh bend and nearly twice in knee bend.

The actuator run is moreover a resume. Its `agent.yaml` names `load_run: logs/rsl_rl/quadruped_copt/2026-11-19_07-34-38/`, a run that crashed with non-finite parameters in iteration 3104, and the event file of the run studied here begins at iteration 2799. The record of that crash already shows the run unhealthy before the resume, its median value loss standing at 103 over iterations 2000 to 2399 and 121 over 2400 to 2799 (`context/isaaclab_diagnostics.md` section 7a, addition of 2026-11-20). The resume redraws the startup gain randomisation and the episode counters, so iterations 0 to 2798 of the pretraining are not in the record, and the run cannot be read as a clean pretraining from scratch.

### 2.2 How an actuator pick reaches the simulation

A pick reaches the simulation through `apply_actuator_params` (`co_optimisation/co_optimisation/utils/respawn.py:260`), which writes only the keys of `SIM_PARAM_KEYS`, the effort limit, the velocity limit, the saturation effort, the armature and the friction triple (`design_generator/common/actuator_catalog.py:283`). The stiffness and damping are not among them, and `_actuator_params` adds a gain only where `param_ranges` names a gain scale (`co_optimisation/co_optimisation/runners/usd_generator.py:905`), which the run does not. Every design therefore runs under the donor's Kp of 40, 40 and 50 and Kd of 1.2, 1.1 and 0.9 (`quadruped_identified_cfg.py:36`, `:54`, `:73`), the respawn reapplying the startup gain randomisation to them (`respawn.py:214`). The torque law is the PD law clipped by the DC motor envelope of Isaac Lab's `DCMotor._clip_effort` less the static and viscous friction of `IdentifiedActuator` (`environments/environments/actuators/actuator_pd.py:34`).

The pick also sets the mass of three housings per leg. The trunk of the donor weighs 0.67 kg of its 15.84 kg, and its twelve housings 13.97 kg, so the actuator mass is 88 per cent of the robot and an actuator pick moves the total mass more than any link length does (`copt_usds/gen_0015/individual_0000.xml` and `designs/base_design.csv` of the actuator run).

The shelf holds fourteen entries spanning a peak torque of 5 to 360 N m, a velocity limit of 7.5 to 200 rad/s and a housing mass of 0.38 to 2.2 kg (`tables/actuator_sim_params.csv`, read from `design_generator/quadruped/catalogs/actuators.json`). Every entry carries the same armature of 0.01 kg m^2 whatever its gear ratio, and a saturation effort of 6.7 times its effort limit. Before the late start each group draws uniformly from the nearest share of the shelf to the donor's pick, the share growing linearly from 0.05 at generation 0 to the whole shelf at the last random generation (`usd_generator.py:1403`, `:1413`). Nearness is `actuator_distance`, a Euclidean distance in log peak torque, log peak speed and log mass (`usd_generator.py:494`), which is symmetric in strength, blind to the load a joint carries, and drawn independently per group, so a 12 N m hip may be paired with a 2.2 kg knee, as the first individual of generation 8 shows.

### 2.3 What the policy and critic can see

The estimator target `morphologyObs` carries the link lengths, the masses and inertias of the moved bodies and the nominal pose (`environments/environments/tasks/locomotion/cfg/quadruped/base_env_cfg.py:430-477`), and the co-optimisation critic carries the same together with `robot_joint_stiffness` and `robot_joint_damping` (`base_env_cfg.py:500-610`). Neither carries an effort limit, a velocity limit or a saturation effort. The housing mass betrays some picks, but the 12 N m `TMotor-AK80-6` and the 24 N m `TMotor-AK80-9` weigh the same 0.485 kg, and the 38 N m, 7.5 rad/s `HEBI-X8-16` weighs less than either. Neither network can therefore distinguish a design that will collapse from one that will not.

## 3. The training record

### 3.1 Matched scalars

The table gives both runs at matched iterations, each cell the mean of the points within 50 iterations (`tables/matched_scalars.txt`). The actuator run has no record before 2799.

| Quantity | Run | it 3000 | it 4000 | it 6000 | it 9000 | it 12000 |
|---|---|---|---|---|---|---|
| Mean reward | baseline | 261 | 212 | 153 | 254 | 205 |
| | actuator | 65 | 85 | 93 | 12 | 163 |
| `Loss/value_function` | baseline | 3.9 | 1.2 | 1.2 | 0.59 | 0.69 |
| | actuator | 464 | 121 | 165 | 217 | 21 |
| `Policy/mean_noise_std` | baseline | 0.226 | 0.204 | 0.178 | 0.119 | 0.100 |
| | actuator | 0.427 | 0.483 | 0.466 | 0.537 | 0.390 |
| `rew_lin_vel_xy` | baseline | 8.73 | 7.02 | 5.16 | 8.26 | 6.60 |
| | actuator | 5.48 | 4.79 | 5.17 | 2.90 | 6.66 |
| `pen_flat_orientation` | baseline | -0.010 | -0.007 | -0.012 | -0.006 | -0.005 |
| | actuator | -0.098 | -0.060 | -0.037 | -0.050 | -0.026 |
| `feet_air_time` | baseline | 0.183 | 0.145 | 0.134 | 0.217 | 0.174 |
| | actuator | -0.047 | -0.009 | -0.040 | -0.092 | -0.098 |
| `base_contact` termination | baseline | 0.035 | 0.027 | 0.030 | 0.033 | 0.027 |
| | actuator | 0.191 | 0.087 | 0.095 | 0.166 | 0.059 |

Four rows carry the failure. The value loss of the actuator run is two orders of magnitude above the baseline's while its explained variance stays near 0.95, which is the signature of returns whose variance the critic cannot attribute to anything it observes. The policy noise rises from 0.43 to 0.54 through the pretraining where the baseline's falls from 0.23 to 0.12, so the policy never commits to a gait. The orientation term is ten times the baseline's although its weight is three times stronger, which excludes the reward as the cause of the tilted trunk and points to the physics. And `feet_air_time` stays negative throughout where the baseline's is positive, so the feet never attain the air time the term rewards.

### 3.2 The trend over the random phase

Taking each generation's window of iterations from 50 after its swap to its end, the per generation means of the training scalars fall as the shelf widens (`tables/per_generation_actuator.csv`). The mean reward is 73 to 137 over generations 7 to 13, 32 to 108 over 14 to 18, and -28 to -31 over 19 to 21, when the mean episode length collapses to 82 steps. That length is computed over completed episodes only, and the runner redraws `episode_length_buf` at every swap (`co_optimisation/co_optimisation/runners/copt_on_policy_runner.py:502`), so a minority of environments that fail within a few steps of every reset completes many short episodes and dominates the mean. Section 4 identifies that minority.

### 3.3 The videos

The training videos run at 50 frames per second for 40 s, and the video step counter of the resumed run advances 25 per iteration from iteration 2799, so the requested steps 20000, 60000, 90000 and 190000 are iterations 3600, 5200, 6400 and 10400, the last already within CMA-ES. The baseline's frames at the same iterations are its steps 90000, 130000, 160000 and 260000. The first 10 s of each were cropped about the tracked robot and tiled as 25 consecutive frames every fourth frame, 80 ms apart, five sheets per video, of which the seven cited are preserved under `frames/`. The baseline's step 160000 is not cited, its sheets carrying a rendering smear that hides the robot.

At iteration 3600 the actuator run's robot walks squat with its legs splayed and its thighs swept behind it (`frames/act_s20000_sheet2.png`), while the baseline's robot carries long legs folded into a Z beneath a level trunk (`frames/base_s90000_sheet2.png`). At 5200 the actuator run's feet gather close beneath the trunk in some frames and spread wide in others (`frames/act_s60000_sheet1.png`), against the baseline's wide, regular stance (`frames/base_s130000_sheet1.png`). At 6400 the actuator run walks on nearly straight shanks beneath a tall trunk, the legs hanging almost vertical (`frames/act_s90000_sheet3.png`). At 10400 it walks stilted with straight legs and lifts one hind leg high behind the body for several consecutive frames (`frames/act_s190000_sheet1.png`), while the baseline, whose CMA-ES had by then converged on a short legged design, walks low with bent knees (`frames/base_s260000_sheet1.png`). The design changes between the two runs and between sheets, so these observations are qualitative and are weighed against the measurements of section 4 rather than in place of them.

## 4. Analysis of the designs

### 4.1 The design history

Every emitted MJCF of both runs was read, 5040 of the actuator run from generation 7 to 66 and 4060 of the baseline from generation 0 to 46. Generation k trains over iterations 400 k to 400 k + 399, and its record is `design_parameters_<400(k+1)-1>.csv`, which the statics reproduce to 1e-14 kg in total mass. Over the random phase, generations 7 to 22 of the actuator run, the total mass spans 8.1 to 16.4 kg between its 5th and 95th percentiles with a maximum of 25.4 kg, against 15.7 to 15.9 kg for the baseline, the startup mass randomisation adding plus or minus ten per cent to both. Low torque entries enter the shelf late, `MAB-MD80` from generation 17, `ODrive-D5065-DD` from generation 18 at the abduction and hip, and `Unitree-B1` at the knee from generation 17 (`tables/new_designs_all.csv`).

### 4.2 Static analysis

The workspace's own vectorised statics, `MjcfStatics` and `standing_statics` (`co_optimisation/co_optimisation/utils/filters.py:61`, `:171`), give each design's joint torques in a four foot stance at the nominal pose, the joint configuration q = 0 of the emitted document, about which the training targets are offset. Let tau_j be the largest static torque magnitude of joint class j over the four legs, in N m, and tau_e,j the effort limit of the class's pick. A trot of duty factor beta carries each leg's share of the weight m g over a stance of beta of the stride, so that a half sine vertical force peaks at F_pk = pi m g / (8 beta) per leg, which at beta = 0.5 is 0.785 m g, or kappa = 3.14 times the four foot static share of m g / 4. The peak load ratio of class j is then kappa tau_j / tau_e,j, the steady state PD deflection, or sag, is Delta q_j = tau_j / K_p,j in rad, and the action offset that cancels it is Delta q_j / s in action units at the action scale s = 0.25.

| Random phase | Baseline | Actuator run |
|---|---|---|
| Designs | 1500 | 1600 |
| Knee sag, 5th, 50th, 95th percentile and maximum, rad | 0.092, 0.107, 0.130, 0.156 | 0.042, 0.092, 0.182, 0.493 |
| Knee action offset, 5th to 95th percentile | 0.37 to 0.52 | 0.17 to 0.73 |
| Designs with a hip or knee above its effort limit at trot peak | 0 | 0.15 |
| Largest knee peak load ratio | 0.70 | 7.07 |

The hypothesis that the hip cannot hold the foot beneath it was tested as the largest fore and aft offset of the foot from the hip axis that the hip's effort limit can sustain at the trot peak force, d_max = tau_e,hip / F_pk. It is 0.192 m for every baseline design. In the actuator run its median is 0.327 m, larger than the baseline's because the median design is lighter, but it falls to 0.065 m with an `ODrive-D5065-DD` hip and 0.095 m with a `MAB-MD80`, and 6.7 per cent of random phase designs cannot hold the foot 0.15 m from beneath the hip. The hypothesis therefore holds for the weak tail of the shelf and not for the population at large.

### 4.3 Dynamic analysis

Each design was simulated in MuJoCo 3.16 with a floor, a step of 5 ms and targets at 50 Hz, matching `sim.dt` 0.005 and `decimation` 4 of the run, the torque being computed exactly as section 2.2 describes, at the fixed gains, through the DC motor envelope of the pick and its friction, with the document's own joint damping, friction loss and armature replaced by the simulator's (`scripts/dynamic_analysis.py`). Two design blind tests send every design the same targets, as a policy that cannot see the actuator would. The stand test holds all targets at zero for 2 s from a drop of 1 cm, and the trot test drives a diagonal pattern of thigh amplitude 0.30 rad and knee flexion 0.60 rad at 2 Hz for 4 s, repeated at 0.45 and 0.90 rad and 3 Hz as a stress case (`scripts/dynamic_analysis_fast.py`). A design counts as collapsed when its trunk falls below 0.4 of its nominal height, tilts beyond 1 rad or touches the ground. The donor itself, given zero action, settles to 0.80 of its nominal height and pitches 14 degrees, which is the gravity offset any policy must learn to cancel under these gains.

| Stand test, random phase | Baseline | Actuator run |
|---|---|---|
| Collapsed | 0.000 | 0.099 |
| Height ratio, 5th to 95th percentile | 0.755 to 0.905 | 0.628 to 0.934 |
| Height ratio, standard deviation | 0.050 | 0.101 |
| Mean pitch, 5th to 95th percentile, degrees | -23.3 to -0.6 | -25.6 to 28.2 |
| Mean pitch, standard deviation, degrees | 7.2 | 15.2 |

The open loop trot collapses about as often in both runs, 30.6 per cent of baseline designs and 23.5 per cent of actuator run designs at 2 Hz, so a collapse under an unbalanced open loop pattern does not discriminate, but the spread of the response does. The standard deviation of the mean pitch within a generation grows from 5 to 20 degrees over generations 7 to 21 of the actuator run and stays between 1 and 6 degrees in the baseline. At 3 Hz the joint speed reaches 14.8 rad/s at the knee and 8.5 rad/s at the hip in the 95th percentile, and a `HEBI-X8-16` knee then spends 20 per cent of the cycle above its velocity limit and 21.5 per cent saturated, its tracking error 0.27 rad against 0.15 for an adequate pick, while an `ANYdrive-3` knee exceeds its limit 9 per cent of the time. The speed limit is a failure axis that a torque test cannot see. The run's knee cap of 22 rad/s lies above these speeds, so the cap does not confound the test.

### 4.4 Correlation with the training record

Over the sixteen random phase generations, the share of designs whose hip or knee exceeds its effort limit at the trot peak correlates with the generation's mean reward at a Spearman rho of -0.86, with its episode length at -0.93 and with its linear tracking reward at -0.90. The share of designs collapsing on zero action correlates at -0.61, -0.64 and -0.65 (`tables/per_generation_actuator.csv`). These statistics all widen with time, so the correlation alone cannot separate them from any other trend of the run.

The CMA-ES generations supply a test free of that confound, every individual of a generation carrying its own fitness against the same policy. Standardising the fitness within each of the 43 generations into a score z, the mean z of a knee pick is -2.28 for `ODrive-D5065-DD`, -1.50 for `HEBI-X8-16`, -1.00 for `ANYdrive-3` and -0.59 for `Unitree-B1`, and of a hip pick -1.24 for `Unitree-B1`, -1.06 for `MAB-MD80`, -1.00 for `ODrive-D5065-DD` and -0.76 for `HEBI-X8-16`, against scores between -0.15 and +0.23 for the entries near the donor. Designs above 1.5 times their effort limit at the trot peak score -0.73, and designs between 1.0 and 1.5 times score -0.04 (`tables/cmaes_fitness_static.csv`). Three failure modes are therefore distinct, too little torque at the hip and knee, too little speed at the knee and hip, and too much housing mass anywhere. At the abduction, CMA-ES converged on the 5 N m, 0.41 kg `ODrive-D5065-DD` in 1925 of 3440 picks with a score of +0.23, while the heavy picks there score worst of all, -1.71 for `Unitree-B1` and -1.64 for `A1-KNEE`, so that joint needs lightness rather than torque.

### 4.5 Separating the geometry box from the actuators

The random phase designs of the actuator run were divided by two attributes, whether the geometry lies inside the baseline's box of section 2.1 and whether the actuators are admissible under the three tests of section 6.1. Only 329 of the 1600 designs lie inside the baseline's box.

| Random phase designs | n | Collapsed on zero action | Height ratio, standard deviation | Pitch, standard deviation, degrees |
|---|---|---|---|---|
| Inside the box, admissible actuators | 274 | 0.004 | 0.058 | 9.2 |
| Inside the box, inadmissible actuators | 55 | 0.000 | 0.075 | 10.8 |
| Outside the box, admissible actuators | 744 | 0.078 | 0.084 | 14.1 |
| Outside the box, inadmissible actuators | 527 | 0.188 | 0.118 | 18.9 |
| Baseline, every design | 1500 | 0.000 | 0.050 | 7.2 |

Inside the baseline's box with admissible actuators, the population behaves almost as the baseline does. The wider geometry box contributes at least as much as the actuators to the collapses, and the two compound, since a longer leg lengthens the lever arm that a weak motor must resist.

### 4.6 What the existing standing filter would have done

`StandingFilter` (`filters.py:283`) is enabled for the biped (`cmaes_cfg.py:119`) but not for the quadruped, whose `filters` is empty. Applied at the biped's parameters to every generation of the actuator run (`scripts/standing_filter_check.py`), it refuses 424 of the 1600 random phase designs, of which 313 fail on the stance geometry alone, an unsupported or ground touching pose, and 111 need the torque test to fail. It refuses 53 of the baseline's 1500 random phase designs, 37 of them through torque. It is nevertheless the more effective of the two filters against the collapses. Of the 158 random phase designs that collapse on zero action, it catches 91 per cent, the actuator tests of section 6.1 catch 63 per cent, and the two together 96 per cent. The 829 designs that pass both collapse 0.8 per cent of the time.

## 5. Findings

### 5.1 The root cause

The pretraining degrades because the population the policy meets is far more heterogeneous in its mechanics than the baseline's, along axes the policy and critic cannot observe. Three mechanisms combine. First, the shelf admits picks that cannot carry the design they drive, too weak at the hip and knee, too slow at the knee, or too heavy, and the within generation fitness of section 4.4 shows each of the three costing the policy. Second, the gains are fixed while the load is not, so the action offset that cancels the gravity sag varies over a range four times the baseline's, and since no observation carries the actuator, the policy must infer it from its history or settle on one posture for all. Third, the geometry box was widened at the same time, by about a factor of two to four, which on its own produces collapses among designs with adequate actuators (section 4.5).

The critic's value loss of two orders of magnitude above the baseline's follows from the first two. A design that collapses within a few steps pays the termination penalty of -2000 (`params/env.yaml` of the run), and a critic that cannot see the actuator cannot predict which designs do, so it carries that variance as error. The policy noise that rises rather than anneals is the policy's response to advantages dominated by that error.

### 5.2 The user's defects

| Defect | Verdict | Evidence |
|---|---|---|
| 1, knees not bent much | Confirmed in the frames at 6400 and 10400 | A straight leg shortens the lever from knee to foot and so lowers the knee torque. The fifth percentile of the knee lever the effort limit can sustain at the trot peak force is 0.146 m in the actuator run against 0.287 m in the baseline, so a policy that cannot tell a weak knee from a strong one is driven towards the straight leg that every design can carry (section 4.2) |
| 2, front feet too close or too far apart | Seen at 5200 and 6400, cause not established | The abduction's static peak load ratio stays below 0.95 for 95 per cent of random phase designs, so abduction torque does not explain it in pretraining. The widened bend offsets move every nominal foot position, and the pitch spread of section 4.3 changes the load each foot carries, but neither was isolated |
| 3, large backward swing of the rear legs | Seen at 10400, within CMA-ES | The zero action pitch spans -25.6 to +28.2 degrees across the population, against -23.3 to -0.6 in the baseline. A rear hip extended behind the body is one way to level a trunk that pitches, but the mechanism was not isolated |
| 4, trunk not parallel to the ground | Confirmed | The orientation term is ten times the baseline's under a weight three times stronger (section 3.1), and the zero action pitch spread is 53.7 degrees against 22.7 (section 4.3) |
| 5, sag growing as the catalogue widens | Confirmed | The 5th percentile height ratio of the trot test falls from 0.762 at generation 7 to between 0.550 and 0.639 over generations 17 to 22, and the 95th percentile knee sag rises from 0.166 to 0.275 rad, while the baseline's stays between 0.731 and 0.800 and below 0.16 rad (section 4.3, `tables/static_all.csv`) |

### 5.3 Further defects found

The run is a resume of a crashed run that was already unhealthy before the resume, so its first 2799 iterations are missing and its comparison with a pretraining from scratch is not clean (section 2.1). The feet never attain positive `feet_air_time`, which the baseline attains from iteration 500 onward, so the gait shuffles rather than steps. The mean episode length collapses to 82 steps in generations 19 to 21, carried by the minority of designs that fail near every reset (section 3.2). The joint limit penalty `pen_joint_pos_limits` stands about a hundred times above the baseline's after iteration 9000 and the vertical velocity penalty `pen_lin_vel_z` is ten times the baseline's throughout. In the CMA-ES phase the search drives the thigh scale to its bound of 0.5 and the knee bend offset to its bound of -0.5 rad, the knee bend by generation 35 and the thigh scale by generation 43, a convergence onto the boundary of the box that is outside the scope of this document but is recorded here.

### 5.4 On the gains

The gains are not the defect in themselves. The donor sags to 0.80 of its nominal height under them, and the baseline and the single design runs train well because the offset that cancels the sag is a single constant, the mass varying only by the plus or minus ten per cent of the startup randomisation. The gains were chosen for a closed loop bandwidth of 6.54 Hz and a damping ratio of 0.62 against the donor's effective inertia, not for a gravity load (`quadruped_identified_cfg.py:14-20`, and `context/joint_control_analysis_quadruped.md` section 5.3 of the simulation repository). What fails under actuator randomisation is the spread of the sag tau_j / K_p,j, not the magnitude of K_p,j.

A deterministic gain rule was nevertheless tested, scaling each design's K_p,j by tau_j over the donor's tau_j, clipped to between 1 and 2 times the donor's, and its K_d,j by the square root of the same ratio to keep the damping ratio (`scripts/dynamic_sagnorm.py`). Over the whole actuator population it halves the collapses on zero action, 0.099 to 0.055, and the height spread, 0.101 to 0.062. On the population that passes both filters, however, collapses rise from 0.008 to 0.025, and at the hip the rule is ill posed, the donor's static hip torque being near zero with the foot beneath the hip, so the median design's hip ratio sits at its cap of 2. The evidence does not support raising the gains, and section 6 changes none. A knee only rule is recorded as an optional arm, to be run only if the filtered arms leave a sag the policy cannot absorb.

## 6. Remedy

### 6.1 A robot agnostic actuator adequacy filter

The filter admits a design only where each of its picks can carry the body it drives under the task's fixed gains. It reads every quantity per joint class from the emitted MJCF, the classes being whatever the family's builder sets on its joints, `abad`, `hip` and `knee` for the quadruped and `abad`, `hip`, `knee` and `ankle` for the biped, so no family is named anywhere in its code and it carries no built in thresholds. It applies three tests, each keyed by joint class, a class a dictionary does not name being left untested. The torque test bounds the peak load ratio kappa tau_j / tau_e,j, the sag test bounds Delta q_j, and the speed test bounds the pick's velocity limit from below, read from the design record because the MJCF does not carry it.

The quadruped's thresholds come from section 4. A peak load of 1.0 at the hip and knee removes the designs that score -0.73 in section 4.4 with a margin, the bands between 1.0 and 1.5 being neutral in the evidence. A knee sag of 0.16 rad is the baseline's own maximum, so every baseline design passes, and a hip sag of 0.10 rad refuses the designs whose CMA-ES score is lowest, the refused designs of the CMA-ES phase scoring -0.535 against +0.124 for those kept. Velocity limits of 8.5 rad/s at the hip and 15 rad/s at the knee are the 95th percentile joint speeds of the 3 Hz test, and they refuse exactly the entries that section 4.4 penalises on speed, `HEBI-X8-16` at the hip and `HEBI-X8-16` and `ANYdrive-3` at the knee, while admitting `Bota-Roboticer-50` at 15 rad/s, whose knee scores +0.03. The abduction is left untested, since CMA-ES prefers its weakest, lightest pick.

At these thresholds the filter refuses 582 of the 1600 random phase designs of the actuator run, none of the baseline's 1500 random phase designs, one of its 4060 designs overall, and not the donor, whose knee peak load is 0.48 and knee sag 0.107 rad (`scripts/test_filter.py`, run against the preserved documents). It was also run unchanged on the 100 biped documents of `/ws/IsaacLab/logs/leg_contact_1199/copt_usds/gen_0003/`, scoring all four biped joint classes. The biped's thresholds and peak factor are deliberately left unset, since a biped's single support peak against its two foot static share is a different gait quantity. `BipedALLCMAESCfg` of section 6.2 enables the filter at the biped's stiffness with no threshold, so it records the biped's scores and refuses nothing until the same scripts have been run against a biped run. The analysis scripts of the artefact directory index the three quadruped classes and would need generalising for that purpose, whereas the filter itself does not.

Addition of 2026-11-24, the biped's thresholds calibrated and not yet applied. Three biped runs were read, the link length searches `copt_moral/2026-10-23_08-31-17` and `2026-10-26_04-55-55` and the actuator and link length search `2026-11-19_07-34-34`, which searched the same geometry box as the first two, scales of 0.75 to 1.25 and bends of plus or minus 0.10 and 0.25 rad (its `params/cmaes.yaml`), so that unlike the quadruped's its comparison carries no geometry confound. Its training record follows the link length runs to iteration 4000, falls behind them over the last generations of the random phase, a mean reward of 261 against 384 at iteration 5000, a value loss of 10.6 against 6.1 and a policy noise of 0.78 against 0.66, and recovers once CMA-ES begins at 6000 (`../context/artefacts/copt_moral-2026-11-19_07-34-34-filter-calibration/matched_scalars.txt`). The filter, run at the biped's stiffness over all 13221 emitted designs, and the within generation fitness of the 3120 CMA-ES designs then establish four facts. The abduction and hip need torque, the 5 N m `ODrive-D5065-DD` scoring -4.40 and -3.72 there and the 12 N m entries between -2.25 and -0.88, unlike the quadruped's abduction. The knee's fitness falls with its static load ratio, which is at most 0.221 in the link length runs, the designs between 0.25 and 0.30 scoring -0.14 and those above 0.30 scoring -1.61. The 1.57 rad/s `HEBI-X8-16` scores between -2.5 and -5.0 at every joint, and ankle picks slower than the donor's 20 rad/s score between -0.30 and -0.90. And the sag does not separate the runs, the actuator run's knee sag lying within the link length runs' range, while the ankle's static torque is not physical under the least norm contact forces of `standing_statics`, which fix the centre of pressure that a real ankle moves, so the ankle is tested on speed alone. A peak factor of 2.0 is the single support stance, the whole weight on one foot against the two foot static share, and the abduction and hip thresholds of 0.10 act on a static torque of order one per cent of the donor's limit, a proxy for the single support demand that the two foot stance does not carry rather than a physical load ratio. The setting below refuses none of the 8600 link length designs, 51.5 per cent of the actuator run's random phase designs, and in the CMA-ES phase designs of mean fitness z -1.90 against +0.24 for those it keeps (`calibration_report.txt` of the same directory).

```python
        "ActuatorAdequacyFilter": {
            "stiffness": {"abad": 55.0, "hip": 80.0, "knee": 60.0, "ankle": 10.0},
            "peak_factor": 2.0,                     # single support, the whole weight on one foot
            "max_peak_load": {"abad": 0.10, "hip": 0.10, "knee": 0.60},
            "min_velocity": {"abad": 10.0, "hip": 10.0, "knee": 12.0, "ankle": 20.0},
        },
```

In `co_optimisation/co_optimisation/utils/filters.py`, add a class attribute to `FilterBase`, after its docstring at line 18, so that a filter declares whether it reads the design records.

```python
    # True for a filter whose filter() also takes the design records, one dict per document, as
    # DesignGeneratorBase.design_record writes them. False, the default, keeps filter(xml_files).
    uses_records: bool = False
```

After `StandingFilter`, before `FILTERS` at line 400, add the filter.

```python
import math  # at the top of the module, beside the existing imports


class ActuatorAdequacyFilter(FilterBase):
    """Refuse a design whose picked actuators cannot carry the body they drive under the task's fixed gains.

    Robot agnostic. Every quantity is read per joint class from the emitted MJCF, the classes being whatever the
    family's builder sets on its joints (abad, hip, knee for the quadruped, abad, hip, knee, ankle for the biped),
    and every threshold is a dictionary keyed by joint class, a class it does not name being left untested. No
    family's numbers are built in, each family's CMAESCfg.filter_params supplying its own.

    Three tests per joint class, each read at the nominal pose q = 0, where standing_statics balances the weight on
    every ground contact of the document.
      torque: the static torque times peak_factor, the gait's peak foot force over the all contact static share,
              against the motor's forcerange.
      sag:    the static torque over the class's stiffness, the steady state PD deflection the policy must cancel
              with an action offset, the gains being the environment's and not the pick's.
      speed:  the picked velocity_limit, read from the design record key "<class>_actuator_velocity_limit",
              against min_velocity. A record without the key passes, so the test needs the design record.
    See /ws/plans/quadruped_copt_improvement2.md section 6.1.

    Args:
        family: The design generator family, unused by the tests.
        stiffness: Kp of each joint class as the environment configures it, required by max_sag_rad.
        peak_factor: Peak foot force of the gait the policy is expected to learn over the static share.
        max_peak_load: Largest peak torque as a fraction of forcerange, per joint class.
        max_sag_rad: Largest static PD deflection in radians, per joint class.
        min_velocity: Smallest velocity_limit in rad/s, per joint class.
    """

    uses_records = True

    def __init__(
        self,
        family: str,
        stiffness: dict | None = None,
        peak_factor: float = 1.0,
        max_peak_load: dict | None = None,
        max_sag_rad: dict | None = None,
        min_velocity: dict | None = None,
    ) -> None:
        super().__init__(family)
        self.stiffness = {k: float(v) for k, v in (stiffness or {}).items()}
        self.peak_factor = float(peak_factor)
        self.max_peak_load = {k: float(v) for k, v in (max_peak_load or {}).items()}
        self.max_sag_rad = {k: float(v) for k, v in (max_sag_rad or {}).items()}
        self.min_velocity = {k: float(v) for k, v in (min_velocity or {}).items()}
        missing = sorted(set(self.max_sag_rad) - set(self.stiffness))
        if missing:
            raise ValueError(f"max_sag_rad names joint classes {missing} that stiffness does not give a Kp for")

    def evaluate(self, xml_files: list[str], records: list[dict] | None = None) -> dict:
        """Every quantity the filter decides on, per design and joint class."""
        models = [MjcfStatics(path) for path in xml_files]
        if any(m.topology() != models[0].topology() for m in models[1:]):
            raise ValueError("the documents of one population must share one topology")
        stance = standing_statics(models, np.zeros((len(models), 1, len(models[0].joint_names))))
        tau = np.abs(stance["torque"][:, 0])                                            # (D, J)
        limit = _stack(models, "limit")                                                 # (D, J)
        classes = np.array(models[0].joint_classes)
        out, failed = {}, np.zeros(len(models), dtype=bool)
        for name in sorted(set(classes)):
            cols = classes == name
            load = (self.peak_factor * tau[:, cols] / np.maximum(limit[:, cols], 1e-9)).max(axis=1)
            out[f"actuator_peak_load_{name}"] = load
            if name in self.max_peak_load:
                failed |= load > self.max_peak_load[name]
            if name in self.stiffness:
                sag = tau[:, cols].max(axis=1) / self.stiffness[name]
                out[f"actuator_sag_rad_{name}"] = sag
                if name in self.max_sag_rad:
                    failed |= sag > self.max_sag_rad[name]
            if name in self.min_velocity and records is not None:
                speed = np.array([float(r.get(f"{name}_actuator_velocity_limit") or np.inf) for r in records])
                out[f"actuator_velocity_limit_{name}"] = speed
                failed |= speed < self.min_velocity[name]
        out["failed"] = failed
        return out

    def filter(self, xml_files: list[str], records: list[dict] | None = None) -> list[int]:
        if not xml_files:
            return []
        result = self.evaluate(xml_files, records)
        refused = np.flatnonzero(result["failed"])
        self.statistics = {"designs": len(xml_files), "refused": int(refused.size)}
        return refused.tolist()

    def scores(self, xml_files: list[str]) -> dict[str, list[float]]:
        if not xml_files:
            return {}
        result = self.evaluate(xml_files)
        return {k: np.asarray(v, dtype=float).tolist() for k, v in result.items() if k != "failed"}
```

and extend the registry at line 400.

```python
FILTERS: dict[str, type[FilterBase]] = {
    "StandingFilter": StandingFilter,
    "ActuatorAdequacyFilter": ActuatorAdequacyFilter,
}
```

In `co_optimisation/co_optimisation/runners/usd_generator.py`, `filter_population`, replace the loop at line 813 so that a filter declaring `uses_records` receives the records of the pending designs, every other filter being called exactly as before.

```python
                records = [population.get_parameters()[k] for k in pending]
                for f in self.filters:
                    hits = f.filter(xml_files, records) if getattr(f, "uses_records", False) else f.filter(xml_files)
                    record["refused"][f.name] = record["refused"].get(f.name, 0) + len(hits)
                    refused.update(hits)
```

The records are those `_individual` writes into the population's parameters before filtering (`usd_generator.py:779`), which carry `<group>_actuator_velocity_limit` for every group through `actuator_record`, as the design CSVs of the run show. The pick is redrawn on refusal through the existing `_redraw`, so in the CMA-ES phase a refused genotype is resampled from the search distribution as `StandingFilter` refusals already are.

### 6.2 The co-optimisation configurations, one chain per design search

The configurations are refactored so that each class names one kind of search and the kinds form inheritance chains. The existing classes become the link length searches, `QuadrupedLLCMAESCfg` and `BipedLLCMAESCfg`, with `design_search` set to `leg_geometry`. The actuator and link length searches, `QuadrupedALLCMAESCfg` and `BipedALLCMAESCfg`, inherit from them, set `design_search` to `actuator_leg_geometry` and add `ActuatorAdequacyFilter`, so the filter reaches both robots. Two further pairs are reserved and not written now, `QuadrupedGLLCMAESCfg` and `BipedGLLCMAESCfg` for the control gain and link length search, inheriting from the link length classes, and `QuadrupedGALLCMAESCfg` and `BipedGALLCMAESCfg` for the gain, actuator and link length search, inheriting from the actuator classes. Each pair will add its gain scale keys of `GAIN_PARAM_KEYS` (`co_optimisation/co_optimisation/runners/usd_generator.py:518`) to `param_ranges` and a `design_search` value of its own, `gain_leg_geometry` and `gain_actuator_leg_geometry`, which the generator table of `train.py` will then map.

| Class | Parent | `design_search` | Filters |
|---|---|---|---|
| `QuadrupedLLCMAESCfg` | `CMAESCfg` | `leg_geometry` | none, pending arm W1 |
| `QuadrupedALLCMAESCfg` | `QuadrupedLLCMAESCfg` | `actuator_leg_geometry` | `ActuatorAdequacyFilter` at the thresholds of section 6.1 |
| `BipedLLCMAESCfg` | `CMAESCfg` | `leg_geometry` | `StandingFilter` |
| `BipedALLCMAESCfg` | `BipedLLCMAESCfg` | `actuator_leg_geometry` | `StandingFilter`, `ActuatorAdequacyFilter` scoring only until calibrated |
| `QuadrupedGLLCMAESCfg`, `BipedGLLCMAESCfg` | the LL class | `gain_leg_geometry` | reserved |
| `QuadrupedGALLCMAESCfg`, `BipedGALLCMAESCfg` | the ALL class | `gain_actuator_leg_geometry` | reserved |

The biped's `BipedALLCMAESCfg` gives the filter the biped's stiffness, 55, 80, 60 and 10 N m/rad at the abduction, hip, knee and ankle (`environments/environments/assets/config/solefoot_identified_cfg.py:19`, `:33`, `:47`, `:61`), and no threshold, so the filter writes the biped's peak loads and sags into the design logs and refuses nothing until a biped run has been analysed as section 4 analyses this one.

In `co_optimisation/co_optimisation/config/cmaes_cfg.py`, replace `BipedCMAESCfg`, `QuadrupedCMAESCfg` and `CMAES_CFG_BY_FAMILY`, lines 108 to 163, with

```python
# StandingFilter at the defaults of plans/design_filtering.md section 2.5, written out so that params/cmaes.yaml
# records them.
_STANDING_FILTER_PARAMS: dict = {
    "num_positions": 16,
    "num_torques": 16,
    "max_failure_fraction": 0.25,
    "position_fraction": 0.25,
    "torque_fraction": [0.5, 1.0],
    "soft_limit_factor": 0.9,
    "seed": 0,
}


@configclass
class BipedLLCMAESCfg(CMAESCfg):
    """The TRON1 solefoot biped's link length search, tasks Isaac-Limx-SF-Copt-*. Tolerances of
    plans/copt_training_refinement.md section 3.9 and the standing filter."""

    tolx: float | None = 0.02
    tolfun: float | None = 0.8
    tolfunhist: float | None = 0.8
    finetune_iterations: int | None = 400
    tolcat: float | None = 0.05
    filters: list = ["StandingFilter"]
    filter_params: dict = {"StandingFilter": dict(_STANDING_FILTER_PARAMS)}
    design_search: str = "leg_geometry"
    num_individuals: int = 80


@configclass
class BipedALLCMAESCfg(BipedLLCMAESCfg):
    """The biped's actuator and link length search. ActuatorAdequacyFilter scores the four joint classes against the
    environment's stiffness, environments/assets/config/solefoot_identified_cfg.py, and refuses nothing until its
    thresholds are calibrated, /ws/plans/quadruped_copt_improvement2.md section 6.1."""

    filters: list = ["StandingFilter", "ActuatorAdequacyFilter"]
    filter_params: dict = {
        "StandingFilter": dict(_STANDING_FILTER_PARAMS),
        "ActuatorAdequacyFilter": {"stiffness": {"abad": 55.0, "hip": 80.0, "knee": 60.0, "ankle": 10.0}},
    }
    design_search: str = "actuator_leg_geometry"


@configclass
class QuadrupedLLCMAESCfg(CMAESCfg):
    """The quadruped's link length search, tasks Isaac-Quadruped-Copt-*. Tolerances of
    plans/copt_training_refinement.md section 3.9."""

    tolx: float | None = 0.035
    tolfun: float | None = 0.15
    tolfunhist: float | None = 0.15
    finetune_iterations: int | None = 400
    tolcat: float | None = 0.05
    shank_foot_gap: float | None = 0.001
    param_ranges: dict = {
        "thigh_length_scale": ("scale", (0.5, 1.50)),
        "shank_length_scale": ("scale", (0.5, 1.50)),
        "thigh_bend_offset": ("offset", (-0.50, 0.50)),
        "knee_bend_offset": ("offset", (-0.5, 0.5)),
    }
    ea_late_start: int = 9000
    design_search: str = "leg_geometry"


@configclass
class QuadrupedALLCMAESCfg(QuadrupedLLCMAESCfg):
    """The quadruped's actuator and link length search, with ActuatorAdequacyFilter at the thresholds of
    /ws/plans/quadruped_copt_improvement2.md section 6.1. The stiffness is the environment's,
    environments/assets/config/quadruped_identified_cfg.py, and must follow it."""

    filters: list = ["ActuatorAdequacyFilter"]
    filter_params: dict = {
        "ActuatorAdequacyFilter": {
            "stiffness": {"abad": 40.0, "hip": 40.0, "knee": 50.0},
            "peak_factor": 3.141592653589793,       # pi / (8 beta) / 0.25 at a trot duty factor beta of 0.5
            "max_peak_load": {"hip": 1.0, "knee": 1.0},
            "max_sag_rad": {"hip": 0.10, "knee": 0.16},
            "min_velocity": {"hip": 8.5, "knee": 15.0},
        },
    }
    design_search: str = "actuator_leg_geometry"


# The configuration of every design search of each family, as scripts/rsl_rl/train.py selects it by --design_search.
CMAES_CFG_BY_DESIGN_SEARCH: dict[str, dict[str, type[CMAESCfg]]] = {
    "biped": {"leg_geometry": BipedLLCMAESCfg, "actuator_leg_geometry": BipedALLCMAESCfg},
    "quadruped": {"leg_geometry": QuadrupedLLCMAESCfg, "actuator_leg_geometry": QuadrupedALLCMAESCfg},
}

# The design search a launch without --design_search takes, the default of both families before the refactor.
DEFAULT_DESIGN_SEARCH: str = "actuator_leg_geometry"

# Each family's configuration under DEFAULT_DESIGN_SEARCH, kept for co_optimisation/tests/sim_filter_data_check.py.
CMAES_CFG_BY_FAMILY: dict[str, type[CMAESCfg]] = {
    family: by_search[DEFAULT_DESIGN_SEARCH] for family, by_search in CMAES_CFG_BY_DESIGN_SEARCH.items()
}

# The names before the refactor, kept so that params/cmaes.pkl of a run begun under them still unpickles. A pickled
# instance restores its own field values, so the alias decides no value of a resumed run.
BipedCMAESCfg = BipedALLCMAESCfg
QuadrupedCMAESCfg = QuadrupedALLCMAESCfg
```

and in `co_optimisation/co_optimisation/config/__init__.py` export the new names beside the old.

```python
from .cmaes_cfg import (
    CMAES_CFG_BY_DESIGN_SEARCH,
    CMAES_CFG_BY_FAMILY,
    DEFAULT_DESIGN_SEARCH,
    BipedALLCMAESCfg,
    BipedCMAESCfg,
    BipedLLCMAESCfg,
    CMAESCfg,
    QuadrupedALLCMAESCfg,
    QuadrupedCMAESCfg,
    QuadrupedLLCMAESCfg,
    without_termination,
)
```

The filter dictionaries are written out per class rather than composed from the parent's, because a `configclass` turns a mutable default into a default factory (`/ws/IsaacLab/source/isaaclab/isaaclab/utils/configclass.py:303`) and the parent's class attribute is then not a value to extend. Two behaviours change by design, at the user's direction. A launch without `--design_search` now takes `QuadrupedALLCMAESCfg`, whose filter refuses designs that `QuadrupedCMAESCfg` admitted, and `BipedALLCMAESCfg`, which differs from `BipedCMAESCfg` only by the scores the filter adds to the design logs. A resumed run is untouched, `_cmaes_cfg` restoring its pickled configuration with its own filters.

### 6.3 `--design_search` selects the configuration and the agent

The training script takes the design search as its argument and resolves from it both the `CMAESCfg` of section 6.2 and the agent configuration of section 6.4, so no configuration class is named on the command line. Both are resolved immediately after the agent configuration is parsed, because the agent configuration fixes the experiment's log path and its iteration counts. A resumed run keeps the design search of its `params/cmaes.pkl` and the observation groups of its `params/agent.pkl`, so a checkpoint is never reloaded into networks of another width. A run resumed from before this change, such as `2026-11-20_05-23-07`, therefore keeps the observation groups it was trained with.

In `scripts/rsl_rl/train.py`, add the argument after `--init_checkpoint_path` at line 64.

```python
parser.add_argument(
    "--design_search",
    type=str,
    default=None,
    help="The co-optimisation type, leg_geometry or actuator_leg_geometry, which selects the family's CMAESCfg "
    "(co_optimisation.config.CMAES_CFG_BY_DESIGN_SEARCH) and the agent configuration "
    "(COPT_RUNNER_CFG_BY_DESIGN_SEARCH of the agents modules). None takes DEFAULT_DESIGN_SEARCH on a fresh run and "
    "the run's own on --resume, which refuses a different one.",
)
```

Extend the imports at lines 106 and 116 to

```python
from co_optimisation.config import (
    CMAES_CFG_BY_DESIGN_SEARCH,
    DEFAULT_DESIGN_SEARCH,
    CMAESCfg,
    without_termination,
)
from environments.tasks.locomotion.agents.limx_rsl_rl_ppo_cfg import (
    COPT_RUNNER_CFG_BY_DESIGN_SEARCH as _SF_COPT_RUNNERS,
)
from environments.tasks.locomotion.agents.quadruped_rsl_rl_ppo_cfg import (
    COPT_RUNNER_CFG_BY_DESIGN_SEARCH as _QUADRUPED_COPT_RUNNERS,
)
```

and replace `_cmaes_cfg`, lines 139 to 155, with the following, which also moves the two task tables out of `main` so that they are read before the runner is built.

```python
_COPT_ACTOR_CRITIC = {"COPT": "CoptActorCritic", "COPT-MORAL": "CoptMorALActorCritic"}

# The family selects which of the vendored generator's two packages supplies the geometry, the mass model and the
# actuator catalogue. Its own variable_params.json is the baseline, and it reproduces the donor robot. An unknown task
# is refused here, its failure otherwise being an unresolvable articulation root deep in the importer's output.
_FAMILY_BY_TASK = {
    "Isaac-Quadruped-Copt": "quadruped",
    "Isaac-Limx-SF-Copt": "biped",
}

# Every co-optimisation agent configuration a task registers, keyed by its class, to the class of each design search.
COPT_RUNNER_CFG_BY_DESIGN_SEARCH = {**_SF_COPT_RUNNERS, **_QUADRUPED_COPT_RUNNERS}


def _copt_family(task: str) -> str:
    family = next((fam for key, fam in _FAMILY_BY_TASK.items() if key in task), None)
    if family is None:
        raise ValueError(f"Task {task!r} maps to no design generator family. Known keys: {sorted(_FAMILY_BY_TASK)}.")
    return family


def _resume_dir(agent_cfg, log_root_path: str) -> str | None:
    """The run directory a resume loads from, None on a fresh run."""
    if not agent_cfg.resume:
        return None
    resume_path = args_cli.checkpoint_path or get_checkpoint_path(
        log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint
    )
    return os.path.dirname(resume_path)


def _cmaes_cfg(family: str, agent_cfg, log_root_path: str) -> CMAESCfg:
    """The run's co-optimisation configuration, the --design_search class of the family, or on a resume the run's own.

    A resumed run is restored from params/cmaes.pkl and refuses a --design_search it was not launched with. A resumed
    run begun before params/cmaes.pkl existed continues with the configuration of its design search less the
    tolerances and the fine-tune, which those runs never had.
    """
    by_search = CMAES_CFG_BY_DESIGN_SEARCH[family]
    design_search = args_cli.design_search or DEFAULT_DESIGN_SEARCH
    if design_search not in by_search:
        raise ValueError(f"--design_search {design_search!r} has no configuration for the {family}, "
                         f"known {sorted(by_search)}")
    resume_dir = _resume_dir(agent_cfg, log_root_path)
    if resume_dir is not None:
        saved = os.path.join(resume_dir, "params", "cmaes.pkl")
        if os.path.exists(saved):
            with open(saved, "rb") as f:
                cfg = pickle.load(f)
            if args_cli.design_search not in (None, cfg.design_search):
                raise ValueError(f"--design_search {args_cli.design_search!r} differs from the resumed run's "
                                 f"{cfg.design_search!r}")
            return cfg
        print(f"[WARNING] No params/cmaes.pkl in {resume_dir}, resuming without CMA-ES tolerances or fine-tune.")
        return without_termination(by_search[design_search]())
    return by_search[design_search]()


def _copt_agent_cfg(agent_cfg, design_search: str, resume_dir: str | None):
    """The agent configuration of *design_search*, the command line applied to it again.

    The task's registered class is looked up in COPT_RUNNER_CFG_BY_DESIGN_SEARCH, a class the table does not name
    being kept. A resume keeps the registered class with the observation groups of the run's params/agent.pkl, so
    that the checkpoint's networks are rebuilt at the widths they were trained at.
    """
    if resume_dir is not None:
        saved = os.path.join(resume_dir, "params", "agent.pkl")
        if os.path.exists(saved):
            with open(saved, "rb") as f:
                agent_cfg.obs_groups = pickle.load(f).obs_groups
        return agent_cfg
    variants = COPT_RUNNER_CFG_BY_DESIGN_SEARCH.get(type(agent_cfg))
    if variants is None:
        return agent_cfg
    if design_search not in variants:
        raise ValueError(f"{type(agent_cfg).__name__} has no agent configuration for design search "
                         f"{design_search!r}, known {sorted(variants)}")
    return cli_args.update_rsl_rl_cfg(variants[design_search](), args_cli)
```

In `main`, insert after the agent configuration is parsed at line 171

```python
    copt_family = cmaes_cfg = None
    if args_cli.policy_type in _COPT_ACTOR_CRITIC:
        copt_family = _copt_family(args_cli.task)
        copt_log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        cmaes_cfg = _cmaes_cfg(copt_family, agent_cfg, copt_log_root)
        agent_cfg = _copt_agent_cfg(agent_cfg, cmaes_cfg.design_search, _resume_dir(agent_cfg, copt_log_root))
```

delete the local `_COPT_ACTOR_CRITIC` at line 234, and replace the family block and the configuration call of the co-optimisation branch, lines 237 to 254, with

```python
        _family = copt_family
```

The agent configurations of section 6.4 inherit their parent's `experiment_name`, so the log path computed before the swap is the log path after it. The existing `design_search` check of `train.py:281-286` and the generator table of `train.py:271-275` are unchanged, and `actuator`, the gain only search on the donor's geometry, stays unreachable without a configuration class, exactly as it is today, the family classes naming geometry keys that the check refuses.

### 6.4 The actuator made observable through a new observation group

The critic cannot predict a collapse whose cause it cannot see, and the estimator cannot recover a quantity absent from its target. The actuator of every joint is therefore described by five per joint quantities, its effort limit and velocity limit, which set its torque and speed envelope, and the mass, radius and length of its housing, which set what it adds to the limb. Each is given as its absolute value in SI units, the effort limit in N m, the velocity limit in rad/s, the mass in kg and the radius and length in m, so that the critic and the networks that read the group see the actuator itself rather than its distance from the donor. The housing quantities are the pick's catalogue values. Over the quadruped's shelf they span 5 to 360 N m, 7.5 to 200 rad/s, 0.38 to 2.2 kg, 0.025 to 0.0535 m in radius and 0.0385 to 0.095 m in length (`tables/actuator_sim_params.csv` and `design_generator/quadruped/catalogs/actuators.json`). The mass is already in the simulation through the housing bodies and their startup randomisation, and it is repeated here as the catalogue mass, a label of the pick rather than a measurement of the body.

The observations follow the rule the user has set for this workspace. A new kind of observation is added as a new `ObsGroup` class beside `MorphologyCfg` in the existing co-optimisation observation configuration, and it reaches a network only through the `obs_groups` of an agent configuration, never through a new environment configuration or a new task id. The group is called `actuatorObs`. The agent configurations of the actuator search read it into the critic and the estimator target, and the true morphology agent also reads it into the actor, as it already reads `morphologyObs`. The link length agents do not read it, so their networks and every checkpoint trained under them are unchanged.

Three pieces of plumbing carry the housing values from the catalogue to the observation. In `co_optimisation/co_optimisation/runners/usd_generator.py`, before `_actuator_params` at line 905, add

```python
# Catalogue specifications of a pick that reach the observations rather than the simulation, each a (catalogue
# attribute, factor) pair, the radius being half the diameter. Written per environment by
# co_optimisation/utils/respawn.py apply_actuator_params and read by mdp.robot_actuator_property.
HOUSING_PARAM_KEYS: dict[str, tuple[str, float]] = {
    "housing_mass": ("mass", 1.0),
    "housing_radius": ("diameter", 0.5),
    "housing_length": ("length", 1.0),
}
```

and in `_actuator_params`, after the line that sets `velocity_limit_sim`, add

```python
            for key, (attr, factor) in HOUSING_PARAM_KEYS.items():
                value = getattr(actuator, attr, None)
                if value is not None:
                    params[key] = factor * float(value)
```

The keys then enter the design records as `<group>_actuator_housing_*` columns, and a link length search writes the donor's values for every design, since `_actuator_params` resolves the baseline's picks there. In `co_optimisation/co_optimisation/utils/respawn.py`, after `_SIM_WRITE_THROUGH` at line 254, add

```python
# Catalogue specifications the actuator model never reads, kept on it as per environment tensors for the
# observations. Created on first write, so an actuator no design has written carries none and its observation
# reads the donor's value.
_RECORD_ONLY = ("housing_mass", "housing_radius", "housing_length")


def _record_tensor(actuator, attr_name: str) -> torch.Tensor:
    """The record attribute as a per environment tensor shaped like effort_limit, created on first use."""
    value = getattr(actuator, attr_name, None)
    if not isinstance(value, torch.Tensor):
        value = torch.full_like(actuator.effort_limit, float("nan"))
        setattr(actuator, attr_name, value)
    return value
```

and in `apply_actuator_params`, after the `_ENVELOPE_SCALARS` branch, add

```python
                elif attr_name in _RECORD_ONLY:
                    _record_tensor(actuator, attr_name)[env_idx, :] = value
                    touched.add(attr_name)
```

The round robin assigns every environment an individual, so no NaN of the initial fill survives the call. All three paths that place a population call `apply_actuator_params`, the respawn (`co_optimisation/co_optimisation/runners/copt_on_policy_runner.py:697`), the checkpoint reload (`:741`) and the in place swap (`:852`), so the records follow every design on every path. A run whose design records carry no housing keys writes none, and its observation reads the donor's catalogue value that the term's `default` gives.

In `environments/environments/tasks/locomotion/mdp/observations.py`, after `robot_joint_damping` at line 92, add a single robot agnostic function, the joint groups being the articulation's own actuator groups.

```python
def robot_actuator_property(
    env: ManagerBasedEnv,
    attr: str,
    default: dict[str, float] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Per joint absolute value of an actuator property, in the unit the actuator model or the catalogue states it.

    Robot agnostic, the joint groups being the articulation's actuator groups. *attr* is an attribute of the
    actuator model, effort_limit and velocity_limit being its own, housing_mass, housing_radius and housing_length
    those co_optimisation/utils/respawn.py apply_actuator_params writes from the pick's catalogue entry. A group whose
    actuator carries no such attribute, no design having been applied yet, reads *default*[group], the donor's
    catalogue value, and a group *default* does not name raises rather than read a value no actuator has.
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
    return out[:, asset_cfg.joint_ids]
```

In `environments/environments/tasks/locomotion/cfg/quadruped/base_env_cfg.py`, inside `CoptObservationsCfg`, add the group class after `MorphologyCfg` at line 476, its defaults the donor's catalogue entries `A1-ABAD`, `A1-HIP` and `A1-KNEE` (`design_generator/quadruped/catalogs/actuators.json`),

```python
    @configclass
    class ActuatorCfg(ObsGroup):
        """P_2, the actuator of every joint in absolute SI units, its torque and speed ceilings and the mass, radius
        and length of its housing. Read through obs_groups by the actuator search's agent configurations."""

        actuator_effort_limit = ObsTerm(func=mdp.robot_actuator_property, params={"attr": "effort_limit"})
        actuator_velocity_limit = ObsTerm(func=mdp.robot_actuator_property, params={"attr": "velocity_limit"})
        actuator_mass = ObsTerm(
            func=mdp.robot_actuator_property,
            params={"attr": "housing_mass", "default": {"abad": 1.028375, "hip": 1.028375, "knee": 1.434746}},
        )
        actuator_radius = ObsTerm(
            func=mdp.robot_actuator_property,
            params={"attr": "housing_radius", "default": {"abad": 0.046, "hip": 0.046, "knee": 0.046}},
        )
        actuator_length = ObsTerm(
            func=mdp.robot_actuator_property,
            params={"attr": "housing_length", "default": {"abad": 0.04, "hip": 0.04, "knee": 0.04}},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
```

and the member beside `morphologyObs` at line 674.

```python
    actuatorObs: ActuatorCfg = ActuatorCfg()
```

In `environments/environments/tasks/locomotion/cfg/SF/limx_base_env_cfg.py`, inside the biped's `ObservationsCfg`, add the same class with the defaults of the TRON1 entries, `TRON1-ABAD`, `TRON1-HIP`, `TRON1-KNEE` and `TRON1-ANKLE` (`design_generator/biped/catalogs/actuators.json`),

```python
    @configclass
    class ActuatorCfg(ObsGroup):
        """P_2, the actuator of every joint in absolute SI units, its torque and speed ceilings and the mass, radius
        and length of its housing. Read through obs_groups by the actuator search's agent configurations."""

        actuator_effort_limit = ObsTerm(func=mdp.robot_actuator_property, params={"attr": "effort_limit"})
        actuator_velocity_limit = ObsTerm(func=mdp.robot_actuator_property, params={"attr": "velocity_limit"})
        actuator_mass = ObsTerm(
            func=mdp.robot_actuator_property,
            params={"attr": "housing_mass", "default": {"abad": 0.95, "hip": 1.469, "knee": 1.45, "ankle": 0.95}},
        )
        actuator_radius = ObsTerm(
            func=mdp.robot_actuator_property,
            params={"attr": "housing_radius", "default": {"abad": 0.0483, "hip": 0.0483, "knee": 0.0483, "ankle": 0.03}},
        )
        actuator_length = ObsTerm(
            func=mdp.robot_actuator_property,
            params={"attr": "housing_length", "default": {"abad": 0.0545, "hip": 0.0545, "knee": 0.0545, "ankle": 0.0545}},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
```

with the member `actuatorObs: ActuatorCfg | None = None` beside `morphologyObs` at line 434, and its activation in `SFCoptEnvCfg.__post_init__`, after line 1451, following the biped's existing pattern of enabling the co-optimisation groups there.

```python
        self.observations.actuatorObs = ObservationsCfg.ActuatorCfg()
```

In `environments/environments/tasks/locomotion/mdp/symmetry/common.py`, add the five term names to `TERM_KINDS` at line 51. Every active group is mirrored whether or not a network reads it (`common.py:286-289`), so the kinds are required even for the link length agents. Each term is a per joint positive quantity, which mirrors as a joint permutation without sign.

```python
    "actuator_effort_limit": "joint_nosign", "actuator_velocity_limit": "joint_nosign",
    "actuator_mass": "joint_nosign", "actuator_radius": "joint_nosign", "actuator_length": "joint_nosign",
```

In `environments/environments/tasks/locomotion/agents/quadruped_rsl_rl_ppo_cfg.py`, append the actuator search's agent configurations and the table `train.py` reads.

```python
@configclass
class PFQuadrupedCoptALLPPORunnerCfg(PFQuadrupedCoptPPORunnerCfg):
    """PFQuadrupedCoptPPORunnerCfg for the actuator and link length search, the actor reading the true actuator
    beside the true morphology and the critic reading the actuator group."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "morphologyObs", "actuatorObs"],
        "critic": ["critic", "actuatorObs"],
    }


@configclass
class PFQuadrupedCoptMorALALLPPORunnerCfg(PFQuadrupedCoptMorALPPORunnerCfg):
    """PFQuadrupedCoptMorALPPORunnerCfg for the actuator and link length search, the critic reading the actuator
    group and the estimator regressing it beside the morphology."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy"],
        "critic": ["critic", "actuatorObs"],
        "encoderIn": ["policy"],
        "gtEncoderOut": ["morphologyObs", "actuatorObs"],
    }


# The agent configuration of each design search, keyed by the class a co-optimisation task registers. Read by
# scripts/rsl_rl/train.py, which selects by --design_search.
COPT_RUNNER_CFG_BY_DESIGN_SEARCH: dict[type, dict[str, type]] = {
    PFQuadrupedCoptPPORunnerCfg: {
        "leg_geometry": PFQuadrupedCoptPPORunnerCfg,
        "actuator_leg_geometry": PFQuadrupedCoptALLPPORunnerCfg,
    },
    PFQuadrupedCoptMorALPPORunnerCfg: {
        "leg_geometry": PFQuadrupedCoptMorALPPORunnerCfg,
        "actuator_leg_geometry": PFQuadrupedCoptMorALALLPPORunnerCfg,
    },
}
```

In `environments/environments/tasks/locomotion/agents/limx_rsl_rl_ppo_cfg.py`, after `SFCoptMorALRunnerCfg` at line 175, append the biped's pair and its table in the same form.

```python
@configclass
class SFCoptALLRunnerCfg(SFCoptRunnerCfg):
    """SFCoptRunnerCfg for the actuator and link length search."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy", "morphologyObs", "actuatorObs"],
        "critic": ["critic", "actuatorObs"],
    }


@configclass
class SFCoptMorALALLRunnerCfg(SFCoptMorALRunnerCfg):
    """SFCoptMorALRunnerCfg for the actuator and link length search."""

    obs_groups: dict[str, list[str]] = {
        "policy": ["policy"],
        "critic": ["critic", "actuatorObs"],
        "encoderIn": ["policy"],
        "gtEncoderOut": ["morphologyObs", "actuatorObs"],
    }


COPT_RUNNER_CFG_BY_DESIGN_SEARCH: dict[type, dict[str, type]] = {
    SFCoptRunnerCfg: {"leg_geometry": SFCoptRunnerCfg, "actuator_leg_geometry": SFCoptALLRunnerCfg},
    SFCoptMorALRunnerCfg: {"leg_geometry": SFCoptMorALRunnerCfg, "actuator_leg_geometry": SFCoptMorALALLRunnerCfg},
}
```

The estimator sizes its output from the concatenated `gtEncoderOut` groups (`co_optimisation/co_optimisation/modules/copt_actor_critic.py:156`), so the second target group needs no dimension of its own. The biped's experiments two to four, `SFCoptMorphologyFromDynamicsRunnerCfg` and its siblings, are not in the table and keep their registered observation groups under either design search.

### 6.5 Pretraining from scratch

Every arm below starts from iteration zero with neither `--resume` nor `--init_checkpoint_path`, so that its first 9000 iterations are on record and comparable with the baseline's at matched iterations. The working tree's per pick `velocity_limit_sim` (`co_optimisation/co_optimisation/utils/respawn.py:254`, `usd_generator.py:515`) is in force for every arm, and the reward weights of section 2.1 are the baseline's in the working tree, so the arms differ from the baseline only in what each names.

### 6.6 A separate `djinn start-copt` command for the co-optimisation workflows

The workspace launcher `/ws/djinn` serves two streams of work through one command, the standard reinforcement learning tasks and the co-optimisation tasks, the latter appearing as four modes of `djinn start train` (`/ws/djinn:137-144`, `:156-163`), four of `djinn start play` (`:251-256`, `:268-273`) and the separate `djinn start play-copt` (`:298-341`). The co-optimisation stream now needs arguments the standard stream has no use for, the robot family, the policy architecture and the design search, and at the user's direction it is moved into a command of its own, `djinn start-copt`, which carries every co-optimisation workflow, while `djinn start` keeps the standard tasks alone.

Both workflows take one argument pattern, in the order the user specified, the workflow, the robot, the policy architecture, the design search, the GPU, the run directory, the checkpoint file name and the checkpoint mode, `resume` or `init`.

```
djinn start-copt <train|play> <biped|quadruped> <direct|moral> <design search> <gpu id> [run dir] [checkpoint file name] [resume|init]
```

The robot selects the task family, `Isaac-Limx-SF-Copt` or `Isaac-Quadruped-Copt`, and the policy architecture selects the variant, `moral` the estimator policy `CoptMorALActorCritic` on the `-MoRAL-Rough` task and `direct` the true morphology policy `CoptActorCritic` on the `-Rough` task, play using the `-Play` id of the same variant, the four training and four play ids being registered in that pattern (`environments/environments/tasks/locomotion/robots/__init__.py`). The design search is passed to `train.py` as `--design_search`, whose values `train.py` checks against `CMAES_CFG_BY_DESIGN_SEARCH`, so the launcher keeps no second list and the reserved searches of section 6.2 need no change to it. On a resume `train.py` refuses a design search the run was not launched with, section 6.3.

For training, the run directory and the checkpoint file name are optional together, a fresh run being launched without them and a resume or an initialisation with them. The checkpoint mode chooses between the two as `djinn start train` does today (`/ws/djinn:105-109`, `:218-222`), `resume` restoring the whole run through `--resume` and `init` loading only the policy weights into a fresh run through `--init_checkpoint_path`, and it defaults to `resume` when omitted. Play ignores it, a replay loading the checkpoint as it stands. For play, the run directory and the checkpoint file name are required, and play replays the best design of the `designs/cmaes_history.csv` row nearest the checkpoint, as `djinn start play-copt` does today, under the fixed seed 42 that command defaulted to. Play accepts the design search so that both workflows share one pattern, but passes it to no script, `play.py` taking no such flag, its agent configuration for the design searches being left to the evaluation that section 8 defers.

In `/ws/djinn`, add the command before the `ps` branch at line 83.

```bash
    elif [[ "$1" == "start-copt" ]]; then
        # The co-optimisation workflows, separated from the standard RL workflows of `djinn start`.
        #   djinn start-copt <train|play> <biped|quadruped> <direct|moral> <design search> <gpu id> [run dir] [checkpoint file name] [resume|init]
        # train launches scripts/rsl_rl/train.py with --design_search, which checks the value against
        # co_optimisation.config.CMAES_CFG_BY_DESIGN_SEARCH, so this launcher keeps no list of its values. play replays
        # the best design of designs/cmaes_history.csv nearest the checkpoint and passes the design search to no script.
        usage="usage: djinn start-copt <train|play> <biped|quadruped> <direct|moral> <design search> <gpu id> [run dir] [checkpoint file name] [resume|init]"
        workflow="$2"
        robot="$3"
        policy="$4"
        design_search="$5"
        gpu_id="${6:-0}"
        run_dir="$7"
        checkpoint_file="$8"
        checkpoint_mode="${9:-resume}"
        if [[ -z "$workflow" || -z "$robot" || -z "$policy" || -z "$design_search" ]]; then
            echo "$usage"
            exit 1
        fi
        case "$robot" in
            biped) task_family="Isaac-Limx-SF-Copt" ;;
            quadruped) task_family="Isaac-Quadruped-Copt" ;;
            *)
                echo "unknown robot '$robot', expected biped or quadruped"
                exit 1
                ;;
        esac
        case "$policy" in
            moral) task="$task_family-MoRAL-Rough"; policy_type="COPT-MORAL" ;;
            direct) task="$task_family-Rough"; policy_type="COPT" ;;
            *)
                echo "unknown policy '$policy', expected direct or moral"
                exit 1
                ;;
        esac
        if [[ -n "$run_dir" && -z "$checkpoint_file" ]] || [[ -z "$run_dir" && -n "$checkpoint_file" ]]; then
            echo "the run directory and the checkpoint file name are given together"
            exit 1
        fi
        # one GPU per container, so the in-container torch device is always cuda:0
        device="cuda:0"
        container="isaac-lab-base-$USER-gpu$gpu_id"
        if [[ "$workflow" == "train" ]]; then
            if [[ "$checkpoint_mode" != "resume" && "$checkpoint_mode" != "init" ]]; then
                echo "checkpoint mode must be 'resume' or 'init', got '$checkpoint_mode'"
                exit 1
            fi
            checkpoint_args=""
            if [[ -n "$run_dir" ]]; then
                run_path="logs/rsl_rl/$run_dir"
                if [[ "$checkpoint_mode" == "init" ]]; then
                    checkpoint_args="--init_checkpoint_path $run_path/$checkpoint_file"
                else
                    checkpoint_args="--checkpoint_path $run_path/$checkpoint_file --resume true --load_run $run_path"
                fi
                echo "checkpoint path: $run_path/$checkpoint_file ($checkpoint_mode)"
            fi
            echo "Starting co-optimisation of the $robot, policy $policy, design search $design_search, task $task-v0, GPU $gpu_id"
            iexec "$container" "./isaaclab.sh -p -m pip install -e biped/environments biped/co_optimisation/ biped/himloco biped/rsl_rl biped/design_generator"
            iexec "$container" "./isaaclab.sh -p biped/scripts/rsl_rl/train.py --task $task-v0 --video --video_length 2000 --video_interval 10000 --save_interval 400 --seed 42 --headless --device $device --policy-type $policy_type --design_search $design_search $checkpoint_args"
        elif [[ "$workflow" == "play" ]]; then
            # Formerly `djinn start play-copt`, see --copt_best_design in play.py.
            if [[ -z "$run_dir" ]]; then
                echo "play needs the run directory and the checkpoint file name"
                echo "$usage"
                exit 1
            fi
            data_dir="/workspace/isaaclab/logs/rsl_rl/$run_dir"
            checkpoint_path="$data_dir/$checkpoint_file"
            if ! iexec "$container" "test -f $checkpoint_path && test -f $data_dir/designs/cmaes_history.csv"; then
                echo "missing $checkpoint_path or $data_dir/designs/cmaes_history.csv"
                exit 1
            fi
            echo "Replaying $checkpoint_path of the $robot, policy $policy, task $task-Play-v0, GPU $gpu_id"
            iexec "$container" "./isaaclab.sh -p -m pip install -e biped/environments biped/co_optimisation/ biped/himloco biped/design_generator"
            # The CMA-ES diagnostics of the whole run, written to designs/plots/ and designs/cmaes_checkpoint_summary.csv.
            # Run first so the plots exist even if the replay fails, a failure here not blocking the replay.
            if ! iexec "$container" "./isaaclab.sh -p biped/scripts/analysis/cmaes_analysis.py $data_dir"; then
                echo "cmaes_analysis.py failed for $data_dir, continuing with the replay"
            fi
            iexec "$container" "./isaaclab.sh -p biped/scripts/rsl_rl/play.py --task $task-Play-v0 --video --video_length 3000 --seed 42 --checkpoint_path $checkpoint_path --enable_cameras --headless --device $device --policy-type $policy_type --num_envs 32 --copt_best_design"
        else
            echo "unknown start-copt workflow '$workflow', expected train or play"
            echo "$usage"
            exit 1
        fi
```

The co-optimisation modes are then removed from `djinn start`, so that each stream is reachable from one command only. In the training chain the arms `copt`, `copt-moral`, `quadruped-copt` and `quadruped-copt-moral` are deleted (`/ws/djinn:137-144`, `:156-163`), in the play chain the arms of the same names (`:251-256`, `:268-273`), and the whole `play-copt` branch (`:298-341`), and the lists of expected modes printed by the two failure arms (`:207-212`, `:289-292`) lose the four names. An invocation of a removed mode then fails loudly through those arms with the list of the modes that remain, rather than launching anything. The mapping from the old invocations to the new is

| Before | After |
|---|---|
| `djinn start train quadruped-copt-moral <gpu>` | `djinn start-copt train quadruped moral <design search> <gpu>` |
| `djinn start train quadruped-copt-moral <gpu> <run> <ckpt> [mode]` | `djinn start-copt train quadruped moral <design search> <gpu> <run> <ckpt> [mode]` |
| `djinn start train quadruped-copt <gpu> ...` | `djinn start-copt train quadruped direct <design search> <gpu> ...` |
| `djinn start train copt-moral <gpu> ...` | `djinn start-copt train biped moral <design search> <gpu> ...` |
| `djinn start train copt <gpu> ...` | `djinn start-copt train biped direct <design search> <gpu> ...` |
| `djinn start play-copt quadruped-copt-moral <run> <it> [seed] [gpu]` | `djinn start-copt play quadruped moral <design search> <gpu> <run> model_<it>.pt`, the seed fixed at 42 |
| `djinn start play quadruped-copt-moral <run>/<ckpt> ...` | removed, to be replanned with the evaluation of section 8 |

A run launched before the change kept its design search in `params/cmaes.pkl`, so it is resumed under the new command with the design search it was launched with, `actuator_leg_geometry` for every run since the categorical search existed, `train.py` refusing any other. The launch lines of the ablation arms are given in section 7.1. When the plan is applied, the new command and the `--design_search` flag are recorded in `/ws/CO_OPTIMISATION.md` and `/ws/ARCHITECTURE.md` in the same pass, as rule 19 of `/ws/CLAUDE.md` requires of a change to the training modes.

## 7. Ablation programme

### 7.1 Arms

The arms are launched by `--design_search` alone where the configuration of section 6.2 is the one under test. From the launcher of section 6.6, W0 is `djinn start-copt train quadruped moral leg_geometry <gpu id>` and A0 is `djinn start-copt train quadruped moral actuator_leg_geometry <gpu id>`, the branch arms launching the same way from their branch. An arm that changes the geometry box or the filters of a class is launched from a branch whose only change is that class's `param_ranges` or `filters`, which the run's `params/cmaes.yaml` records, and the branch is not merged. The baseline's box is the scales of 0.75 to 1.25 of section 2.1 with bend offsets of plus or minus 0.10 and 0.25 rad.

| Arm | Launch | Question answered |
|---|---|---|
| W0 | `--design_search leg_geometry`, `QuadrupedLLCMAESCfg` as written, the wide box and the donor's actuators | Whether the wide geometry box is trainable at all, with no actuator search |
| W1 | W0 with `StandingFilter` in `QuadrupedLLCMAESCfg.filters`, branch | Whether the standing filter makes the wide box trainable, run if W0 fails |
| A0 | `--design_search actuator_leg_geometry`, `QuadrupedALLCMAESCfg` and `PFQuadrupedCoptMorALALLPPORunnerCfg` as written | The remedy as configured on the wide box |
| A1 | A0 on the baseline's box, branch | The actuator search with the geometry controlled, the cleanest test of the actuator contribution |
| A2 | A1 with `actuatorObs` removed from the agent's `obs_groups`, branch | Whether actuator observability, rather than the filter, closes the value loss gap |
| K | `QuadrupedGALLCMAESCfg` with `knee_stiffness_scale` and `knee_damping_scale`, once written | Whether the knee gain must follow the design, run only if A1 fails its sag gate |

### 7.2 Gates and expected outcomes

Each arm runs to iteration 9000 with seed 24 and 6400 environments, and is read against the baseline at matched iterations. At iteration 3000 the baseline records a mean reward of 261, a value loss of 3.9, a policy noise of 0.226, a linear tracking reward of 8.73 and a base contact share of 0.035 (section 3.1). An arm passes when, over iterations 3000 to 9000, its value loss stays below 10 at all but isolated iterations, its policy noise falls below 0.30 by iteration 4000 and keeps falling, its mean reward exceeds 200 in every generation's window, its `feet_air_time` is positive, and its orientation term is within a factor of two of the baseline's. The frames at iterations 3600, 5200 and 6400 should show a bent knee and a level trunk, read as section 3.3 reads them.

W0 and A1 run first and in parallel, since each holds one of the two confounds of section 4.5 fixed. Section 4.5 forecasts that W0 trains but degrades as the box widens, designs outside the baseline's box with adequate actuators collapsing on zero action 7.8 per cent of the time against none in the baseline. Whether a closed loop policy absorbs that, as it absorbs the donor's own sag, is exactly what no static or dynamic analysis can settle, so W0 is the arm that decides whether the wide box itself is trainable. If W0 fails, W1 runs, and if W1 passes, `StandingFilter` is moved into `QuadrupedLLCMAESCfg` permanently, where `QuadrupedALLCMAESCfg` inherits it. If W1 also fails, the box itself is too wide for one policy, and its bounds must be narrowed before any actuator search is judged. A1 is forecast to pass, the designs inside the baseline's box with admissible actuators behaving almost as the baseline's do. A0 is judged after W0 and W1, since its outcome on the wide box is confounded by them. A2 is forecast to fail the value loss gate where A1 passes it, which would confirm the claim of section 5.1 that the critic's error is the unobservable actuator.

The full co-optimisation, CMA-ES from iteration 9000 onward, is launched only from a pretraining that passes, since a fitness measured under a degraded policy ranks designs by what that policy happens to tolerate.

## 8. Defects left standing

`QuadrupedLLCMAESCfg` keeps an empty `filters` until arm W1 reports, so the quadruped's link length search still trains on designs the standing filter would refuse. The default of `--design_search` now takes the actuator classes, so a quadruped launch without the argument filters designs that the same launch admitted before the refactor, which the user directed, and the old class names survive only as aliases for unpickling. The biped thresholds of `ActuatorAdequacyFilter` are unset, so `BipedALLCMAESCfg` scores without refusing. The `actuatorObs` group is computed and mirrored for every co-optimisation task whether or not its agent reads it, a small cost accepted so that no environment configuration is added. The biped's experiments two to four have no actuator variant in `COPT_RUNNER_CFG_BY_DESIGN_SEARCH`. The co-optimisation modes leave `djinn start` for `djinn start-copt`, so the old invocations of section 6.6 stop working, which the user directed, and `djinn start play` of a co-optimisation checkpoint has no replacement until its evaluation is replanned. Replay is left unchanged and is to be planned separately, `scripts/rsl_rl/play.py` building its agent configuration from the task's registered class (`play.py:1008`), so a checkpoint of the actuator search, whose networks read `actuatorObs`, cannot yet be replayed, while the link length search replays as before. The `actuatorObs` terms are absolute and unnormalised, effort limits reaching 360 N m and velocity limits 200 rad/s beside inputs of order one, and the co-optimisation agents train with `empirical_normalization` false and no `*_obs_normalization` set (`environments/environments/tasks/locomotion/agents/quadruped_rsl_rl_ppo_cfg.py:27`), so should arm A1 or A0 show the critic saturating on these channels, the remedy is the `scale` of each `ObsTerm` or the critic's observation normaliser, either of which keeps the quantities absolute up to a constant. `actuator_distance` continues to order the shelf by a symmetric distance blind to load, every catalogue entry continues to carry the armature of 0.01 kg m^2 regardless of its gear ratio, which understates the reflected inertia of the high ratio entries such as `HEBI-X8-16` at a ratio of 1500, and the convergence of CMA-ES onto the boundary of the box, section 5.3, is not addressed. Each is recorded so that a later change may opt in deliberately.

## 9. Conclusion

The actuator run is worse than the link length only run because it changed more than the actuator. It widened the geometry box two to four times, it admitted actuators too weak, too slow or too heavy for the joints they drive, it gave the critic no way to see the actuator, and it resumed from a crashed run. The static and dynamic analyses agree, the within generation fitness confirms the three actuator failure modes without the confound of time, and the separation of section 4.5 shows the population inside the baseline's box with admissible actuators behaving almost as the baseline does. Whether the wide box is trainable on its own is open and is the first question of the ablation. The gains are adequate for a single design and are not changed. The remedy is a robot agnostic actuator adequacy filter carried by the actuator search configurations of both robots, a refactor of those configurations into link length and actuator chains selected by `--design_search`, the actuator's limits and housing in a new observation group read through the agent configurations of the actuator search, and a pretraining from scratch, each confirmed by an arm of section 7.

## Notation

| Symbol | Meaning | Unit | Section |
|---|---|---|---|
| k | Design generation index, training over iterations 400 k to 400 k + 399 | none | 4.1 |
| j | Joint class, `abad`, `hip`, `knee` and, for the biped, `ankle` | none | 4.2 |
| q | Joint configuration relative to the nominal pose of the emitted MJCF | rad | 4.2 |
| tau_j | Largest static joint torque magnitude of class j over the legs at q = 0 | N m | 4.2 |
| tau_e,j | Effort limit of the pick of class j, the MJCF forcerange | N m | 4.2 |
| m | Total mass of the design | kg | 4.2 |
| g | Gravitational acceleration, 9.81 | m/s^2 | 4.2 |
| beta | Trot duty factor, 0.5 | none | 4.2 |
| F_pk | Peak vertical foot force of a half sine stance, pi m g / (8 beta) | N | 4.2 |
| kappa | Peak factor, F_pk over the four foot static share m g / 4, 3.14 at beta = 0.5, `peak_factor` of the filter | none | 4.2 |
| K_p,j, K_d,j | PD stiffness and damping of class j | N m/rad, N m s/rad | 4.2 |
| Delta q_j | Static PD sag tau_j / K_p,j | rad | 4.2 |
| s | Action scale, 0.25 | rad per action unit | 4.2 |
| d_max | Largest fore and aft foot offset from the hip axis the hip's effort limit sustains at F_pk | m | 4.2 |
| rho | Spearman rank correlation | none | 4.4 |
| z | CMA-ES fitness standardised within its generation | none | 4.4 |
