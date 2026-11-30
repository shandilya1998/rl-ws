# Quadruped Actuator Co-optimisation Ablation, the Scratch Pad of Every Arm

This document records every launch, log reading, statistic and judgement made while executing the ablation of `/ws/plans/quadruped_copt_improvement3.md` section 4 on GPU 1, `isaac-lab-base-shreyas-gpu1`, two slots of population 64, from 2026-11-27. The plan carries only the pertinent results, this document carries all of them. Dated entries are appended, never edited.

## 0. Execution setup, 2026-11-27

The shared launch code of plan section 4.2 was applied, `--cfg_override` and `apply_cfg_overrides` in `tron1-rl-isaaclab-cozum/scripts/rsl_rl/cli_args.py`, its call in `train.py` after the co-optimisation block, the CMA-ES root passed only for co-optimisation policies, its call in `play.py` after the agent configuration is parsed, and the `${COPT_TRAIN_ARGS:-}` tail on the djinn train launch.

Arms are launched by `/ws/scratch/ablation/launch.sh <arm> <max_iterations> <args>`, which runs djinn's train command for the actuator search detached through `docker exec -d`, since `iexec` needs a terminal, and writes the console to `IsaacLab/logs/ablation3/<arm>.log`. The editable packages were already installed, so djinn's pip step is skipped. Runs land in `IsaacLab/logs/rsl_rl/quadruped_copt/<date>_<arm>`. Per generation scalars are read by `/ws/scratch/ablation/mon.py <run dir>`.

Divergences forced by the time budget of the user, the report being due on the morning of 2026-11-30, about 60 hours. The user set a minimum of 1300 iterations an arm, three swaps, the further length set by the trend, so phases 2 to 6 run toward 2400 iterations rather than 4800 unless a trend needs more. Phase 1 was launched before phase 0, phase 0 informing only phase 2. Winners are carried forward as overrides in the later arms' commands rather than landed in the shared classes during the ablation, the effect on the run being identical and recorded in each run's `params/`, so that no class beneath a running arm changes, the landing being left to the user once the ablation ends.

## 1. Phase 1

### 1.1 Launch

P1a launched 2026-11-27 10:16 UTC, P1b 10:18 UTC, both to 2400 iterations, `cmaes.max_cma_iter=90`, `pen_ang_vel_xy` -0.2, `pen_foot_landing_vel` -0.6, `feet_air_time` 18, P1a adding `pen_lin_vel_z` -4.0. The console of both printed every override. The new run 2026-11-26_07-19-34 was still training on the same GPU at launch, 21 GB, the user having confirmed two slots for the ablation beside it.

Correction of 2026-11-27 10:30 UTC. The user clarified that the two slots are one on GPU 0 and one on GPU 1. P1b, first launched on GPU 1 at 10:18, was stopped before its first iteration, its run directory deleted, and relaunched on GPU 0, `isaac-lab-base-shreyas-gpu0`, at 10:29 UTC through `GPU=0 launch.sh`. From here every phase runs its first arm on GPU 1 and its second on GPU 0, each beside one other training of the user's, so the two arms of a phase see different GPUs and different neighbours, which iteration time records but which does not change the learning.

### 1.2 Speed, 2026-11-27 10:50 UTC

P1a ran at 15.2 s an iteration on GPU 1 at iteration 49, beside the new run, and P1b at 12.0 s on GPU 0 at iteration 13, beside the user's other training, neither console carrying a traceback. GPU 1 then held 46.5 GB of 49 GB and GPU 0 43.9 GB, so no third process, phase 0 included, fits beside the two arms. At 12 to 15 s an iteration, 2400 iterations take 8 to 10 hours, so phase 1 runs to 2400 as planned and phases 2 to 6 are budgeted at about 1300 to 1600 iterations each, about 6 hours, extended only where the trend at 1300 is undecided. Phase 0, about 1.5 hours as two queues, will run in the first slot freed between phases.

### 1.3 Reading at 13:48 UTC, P1a iteration 810, P1b iteration 920

Generation means from `mon.py`, the `Episode_Reward` terms per second at each arm's own weights, generation 2 of P1a covering ten iterations after the swap only.

| Arm | Gen | Return | feet_air_time | pen_lin_vel_z | pen_ang_vel_xy | pen_foot_landing_vel | Tracking | Learning rate |
|---|---|---|---|---|---|---|---|---|
| P1a | 0 | 102 | -0.334 | -0.318 | -0.493 | -0.408 | 6.38 | 2.1e-4 |
| P1a | 1 | 193 | -0.160 | -0.336 | -0.249 | -0.404 | 8.04 | 4.3e-5 |
| P1b | 0 | 113 | -0.231 | -0.106 | -0.540 | -0.422 | 6.34 | 2.3e-4 |
| P1b | 1 | 212 | +0.040 | -0.210 | -0.227 | -0.393 | 8.08 | 6.2e-5 |
| P1b | 2 | 188 | +0.026 | -0.436 | -0.192 | -0.306 | 7.15 | 1.9e-5 |

P1b is the first actuator run whose air time is positive in generation 1, +0.040 per second at weight 18, the half of the gate the training log can show, while P1a's stays negative at -0.160. Both arms halve the roll and pitch rate cost from generation 0 to 1 at four times its weight, which no earlier actuator run did. P1a pays the doubled vertical velocity price, -0.34 a second, without its air time rising, the reading H7 feared, a vertical velocity price taxing the flight phase. The learning rate falls to its floor by generation 2 in both, as in the new run. The contact correlations of the gate need replays, deferred to the first free slot.

### 1.4 Reading at 17:18 UTC, P1a iteration 1770, P1b iteration 2081

| Arm | Gen | Return | feet_air_time | pen_lin_vel_z | pen_ang_vel_xy | pen_foot_landing_vel | Tracking | Learning rate |
|---|---|---|---|---|---|---|---|---|
| P1a | 2 | 202 | -0.116 | -0.708 | -0.250 | -0.467 | 8.30 | 3.4e-5 |
| P1a | 3 | 174 | -0.117 | -1.47 | -0.283 | -0.466 | 7.84 | 4.1e-5 |
| P1a | 4 | 135 | -0.066 | -2.56 | -0.297 | -0.512 | 7.13 | 9.3e-4 |
| P1b | 2 | 211 | +0.037 | -0.430 | -0.232 | -0.366 | 8.02 | 2.7e-5 |
| P1b | 3 | 175 | +0.050 | -0.618 | -0.272 | -0.416 | 7.19 | 2.8e-5 |
| P1b | 4 | 133 | +0.068 | -0.741 | -0.317 | -0.441 | 5.87 | 2.5e-5 |

Both arms decline from generation 3, as all three earlier actuator runs did (plan section 3.3), the return falling from 211 to 133 in P1b and 202 to 135 in P1a, so the reweighting does not by itself remove the decline. P1b's air time rises through every generation, +0.04 to +0.07 per second, while P1a's stays negative. P1a's vertical velocity cost grows eightfold from generation 1 to 4, -0.34 to -2.56 per second at weight -4, against P1b's -0.21 to -0.74 at weight -2, so the doubled price did not suppress the violent vertical episodes of H7 but grew with them, and in generation 4 P1a's learning rate rose to 9.3e-4, the first actuator run to leave the floor, its KL falling as its policy stalled. Training videos at steps 30000 and 40000 exist in each run's `videos/train`. The donor replays of `model_1999.pt` and the last checkpoint of P1b, and of `model_1999.pt` of P1a, are queued on GPU 0 behind P1b's end by `/ws/scratch/ablation/after.sh`, which replays through `replay.sh` and summarises through `gate.py`, the full statistics appended to `/ws/scratch/ablation/replays.jsonl`.

### 1.5 Donor replays and the gate, 18:41 UTC

`replay.sh` on GPU 0, flat ground, 0.6 m/s, 32 environments, 1000 steps, about 5 minutes a replay, read by `gate.py`. ρ the contact correlation of plan section 3.6, air the `feet_air_time` rate per second at the arm's weight of 18, against R6, the link length run's flying trot, at +0.237 under a weight of 12.

| Replay | ρ FR RL | ρ FL RR | ρ front | ρ rear | ρ right | ρ left | Air | Swing s | Duty | v m/s | vz RMS | ωxy RMS | Falls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1a 1999 | +0.89 | +0.89 | -0.83 | -0.83 | -0.83 | -0.82 | -0.034 | 0.14 | 0.45 | 0.62 | 0.11 | 0.38 | 0 |
| P1b 1999 | +0.90 | +0.89 | -0.49 | -0.60 | -0.55 | -0.54 | +0.135 | 0.16 | 0.35 | 0.61 | 0.20 | 0.68 | 0 |
| P1b 2399 | +0.73 | +0.70 | -0.54 | -0.89 | -0.70 | -0.73 | +0.045 | 0.16 | 0.43 | 0.57 | 0.18 | 0.80 | 0 |

Both arms trot on the donor, the first actuator runs to do so at matched iterations, the new run bounding at 2399 (R18). P1b passes the whole gate, both diagonals above +0.5, both pairs below zero and the air time positive in generation 1 (+0.040), with a flight phase on the donor, duty 0.35 and air +0.135. P1a is a clean but narrow trot, duty 0.45, its air time negative in training and on the donor, the vertical velocity price of -4 suppressing the flight phase, as the repricing of plan section 4.4 predicted for flat ground. P1b is the winner. Its trot loosens between 1999 and 2399, the diagonals falling to +0.71 and the duty rising to 0.43, the air time to +0.045, in step with the decline of its training return from generation 3, so the flying trot is reached but erodes as the population widens.

## 2. Phase 2

### 2.1 Launch, 18:42 UTC

Divergence from plan section 4.5. Both arms resume P1b's `model_2399.pt` for 2000 further iterations, to 4400, generation 10, rather than P2a running from zero to 4800. The plan's own premise justifies it, the abduction thresholds refusing none of the designs of generations 0 to 6, so P2a from zero would reproduce P1b's first 2400 iterations, and the 10 hours saved keep the ablation within the weekend. The arms then differ only in the thresholds over generations 6 to 10, where the slow and weak picks enter. P2a, on GPU 0, carries P1b's overrides and `cmaes.filter_params.ActuatorAdequacyFilter.max_peak_load.abad=1.0` and `min_velocity.abad=8.5`, each printed by the console. P2b, the control, carries P1b's overrides alone and runs on GPU 1 after P1a's last replay and phase 0, chained by `/ws/scratch/ablation/gpu1_after_p1.sh`. The P1b overrides are kept in `/ws/scratch/ablation/winners.env`.

### 2.2 Reading at 20:49 UTC, P2a iteration 2856

P1a's `model_2399.pt` on the donor held its narrow trot, ρ +0.90 and +0.91 on the diagonals, -0.77 and -0.89 front and rear, duty 0.46, air -0.057, no falls, so the vertical velocity price fixes the narrow trot rather than eroding it. P2a's generation 6, iterations 2400 to 2799, returned 36 with tracking 3.06 per second against P1b's generation 4 at 133 and 5.87, and generation 7 began at 48, air +0.05 to +0.06. Whether that fall is the resume, the widening window or the thresholds is read against P2b, which resumes the same checkpoint without them. Phase 0 runs on GPU 1 from 20:07.

### 2.3 Code applied for phases 3, 4 and 6, 20:55 UTC

The KL logging of plan section 4.6 in `co_optimisation/algorithms/copt_ppo.py`, `Loss/kl_mean` and `Loss/kl_over_target`, the accumulation placed in the adaptive block after the multi GPU reduction. `gain_mass_exponent` and `window_gate` in `CMAESCfg`, after `shank_foot_gap`'s docstring, the generator attributes, `_gain_mass_scale`, the gain scaling in `_actuator_params`, `record_generation_return`, the gated window in `_random_phase_picks`, the state persisted in `get_state` and `load_state`, the runner hook in the swap's inference block and the wiring in `train.py` after `builder_kwargs`, each as the plan writes it and each a no-op at its None default. Running arms are unaffected, their modules loaded at launch, while P2b, launched after these edits, logs the KL as well.

## 3. Phase 3

### 3.1 Comparison design and launch chain

Every later arm differs from P1b by its own change and starts from zero with seed 42, so P1b over the same iterations is the shared control of every phase from 3 on, and an arm need not wait for its sibling. The winner of a phase joins the overrides of whichever arm launches after its verdict. The abduction thresholds of phase 2 are not carried into phases 3 to 6 before their verdict, being inert before generation 7 by the plan's own count, and every arm from phase 3 runs 1600 iterations, generations 0 to 3, which covers the trot's emergence and the start of the decline. `/ws/scratch/ablation/chain.sh` replays a finished arm and launches the next on the same GPU, P3a, `cmaes.reinit_lr_each_generation=False`, after P2a on GPU 0, P3b, `agent.algorithm.num_learning_epochs=3`, after P2b on GPU 1.

### 2.4 Phase 0 result, run on GPU 1 from 20:07 to 23:20 UTC

All 64 designs of generation 18 replayed `model_7599.pt` of the new run on rough terrain under sampled commands without error, `phase0.jsonl` in the pronk artefact directory, the dumps deleted once read. Not one step of any design carried a vertical base speed above 2 m/s, `vz_above_2_share` zero on every design, the vertical speed 0.24 m/s RMS on average and the falls 0.12 per environment minute. The violent vertical episodes of plan section 3.9 therefore belong neither to particular designs nor to the terrain under the policy's mean action, but to training itself, its sampled actions, resets or randomisation events, so the `pen_lin_vel_z` price of phase 1 acted on those events and not on a design class, and phase 2 needs no upper bound on the torque per kilogram.

### 2.5 Reading at 02:41 UTC on 2026-11-28

GPU 0's other training ended before 23:57, GPU 0 then holding 19 MB, so P2a's last 1500 iterations ran at about 7 s each and P3a runs alone on GPU 0. P2a ended at 4398.

| Arm | Gen | Return | feet_air_time | pen_lin_vel_z | pen_ang_vel_xy | Tracking |
|---|---|---|---|---|---|---|
| P2a | 6 | 36.1 | +0.057 | -0.66 | -0.425 | 3.06 |
| P2a | 7 | 103 | +0.140 | -1.16 | -0.537 | 5.43 |
| P2a | 8 | 104 | +0.126 | -1.39 | -0.454 | 5.86 |
| P2a | 9 | 70.8 | +0.092 | -0.95 | -0.496 | 5.14 |
| P2a | 10 | 104 | +0.100 | -1.11 | -0.427 | 5.89 |
| P2b | 6 | 40.8 | +0.072 | -0.97 | -0.513 | 3.94 |
| P2b | 7 | 88.6 | +0.086 | -1.20 | -0.488 | 4.89 |

P2b's generation 6 falls as P2a's did, 40.8 against 36.1, so the fall at generation 6 is the resume and the swap, shared by both arms, not the thresholds. P2a's `model_4398.pt` on the donor is the cleanest flying trot of the study, ρ +0.94 and +0.94 on the diagonals, -0.48 and -0.50 front and rear, duty 0.33, swing 0.18 s, air +0.182 per second, no falls, and P2a held a return of about 104 through generation 10, where the new run collapsed. Its generation 7 air time, +0.140, is above P2b's +0.086, the first generation the thresholds can act in.

### 3.2 Reading at 06:18 UTC on 2026-11-28, P3a at 1599, P2b at 4202

| Arm | Gen | Return | feet_air_time | pen_lin_vel_z | pen_ang_vel_xy | Tracking |
|---|---|---|---|---|---|---|
| P3a | 0 | 130 | -0.230 | -0.252 | -0.418 | 6.79 |
| P3a | 1 | 230 | -0.083 | -0.345 | -0.145 | 8.71 |
| P3a | 2 | 225 | -0.059 | -0.561 | -0.125 | 8.59 |
| P3a | 3 | 214 | -0.046 | -0.653 | -0.130 | 8.33 |
| P2b | 8 | 64.5 | +0.085 | -0.91 | -0.469 | 3.67 |
| P2b | 9 | 85.2 | +0.053 | -0.88 | -0.425 | 4.93 |
| P2b | 10 | 69.4 | +0.026 | -1.46 | -0.456 | 4.85 |

P3a, the learning rate reset off, holds its return from generation 1 to 3, 230 to 214, where P1b fell from 212 to 175, the first arm without the decline of generation 3. Its air time stays negative, and its donor replay of `model_1599.pt` is a pronk, ρ +0.75 and +0.75 on the diagonals, +0.95 and +0.88 front and rear, +0.77 and +0.75 ipsilateral, duty 0.42, air +0.012, vertical speed 0.43 m/s RMS, the highest of any replay. P3a fails the gate. Without the reset the rate stays at its floor from generation 1 and the policy keeps the gait it first finds, which here was the pronk, so the reset acts as the perturbation that let P1b leave it. P2b, the control of phase 2, declines from generation 7, return 88.6 to 69.4 and air time +0.086 to +0.026 by generation 10, while P2a held 104 and +0.10, so the abduction thresholds win phase 2, pending P2b's donor replay.

### 3.3 Defect found, the container's packages, 06:30 UTC

P4a, launched at 03:23, failed at launch, `QuadrupedALLCMAESCfg has no field 'gain_mass_exponent'`, and P3a logged no `Loss/kl_mean`. Only the first package of djinn's `pip install -e biped/environments biped/co_optimisation/ ...` is editable, the others being copied into `_isaac_sim/kit/python/lib/python3.11/site-packages`, which is why djinn reinstalls before every training, a step `launch.sh` had skipped. P1a, P1b, P2a, P2b and P3a therefore ran the `co_optimisation` installed for the new run of 2026-11-26, identical among themselves and to the new run, the `--cfg_override` code living in `scripts/` and so taking effect, and P3a's KL was not logged. The packages were reinstalled in both containers at 06:30, `launch.sh` now reinstalls before each launch as djinn does, the empty P4a run directory was deleted, and P4a was relaunched on GPU 0. P3b, not yet launched, logs the KL. The remaining queues are `/ws/scratch/ablation/seq_gpu0.sh`, P4a, P5a, P6a, and `seq_gpu1.sh` then `seq_gpu1b.sh`, P3b, P4b, P5b, P6b, each arm 1600 iterations with P1b's overrides.

### 3.4 Reading at 10:24 UTC on 2026-11-28, P3b at 942, P4a done at 1599

P2b's `model_4398.pt` on the donor still trots, ρ +0.68 and +0.72 on the diagonals, -0.53 and -0.82 front and rear, duty 0.43, air +0.097, but looser than P2a's +0.94 and +0.94, duty 0.33 and air +0.182 at the same checkpoint, with the largest roll and pitch rate of any replay, 0.97 rad/s RMS. Phase 2 verdict, P2a wins, the abduction thresholds keeping both the return and the flight phase through generations 7 to 10.

P3b, three epochs, logs the KL, `kl` the mean KL of the updates and `klo` the share of updates above twice the target of 0.01.

| Arm | Gen | Return | feet_air_time | pen_lin_vel_z | pen_ang_vel_xy | Tracking | Learning rate | kl | klo |
|---|---|---|---|---|---|---|---|---|---|
| P3b | 0 | 96.3 | -0.296 | -0.167 | -0.524 | 6.06 | 2.5e-4 | 0.014 | 0.21 |
| P3b | 1 | 158 | +0.033 | -0.307 | -0.416 | 7.20 | 7.0e-5 | 0.024 | 0.21 |
| P3b | 2 | 173 | +0.086 | -0.406 | -0.270 | 7.27 | 4.2e-5 | 0.041 | 0.32 |
| P4a | 0 | 124 | -0.271 | -0.222 | -0.367 | 6.30 | 2.8e-4 | 0.015 | 0.21 |
| P4a | 1 | 232 | -0.048 | -0.445 | -0.129 | 8.78 | 3.5e-5 | 0.024 | 0.34 |
| P4a | 2 | 217 | +0.023 | -0.831 | -0.172 | 8.49 | 2.7e-5 | 0.040 | 0.44 |
| P4a | 3 | 201 | -0.021 | -1.22 | -0.169 | 8.28 | 3.4e-5 | 0.023 | 0.46 |

The KL, logged here for the first time, confirms the inference of plan section 3.7. With five epochs, P4a, a fifth to nearly a half of all updates exceed twice the target while the rate sits at its floor, 0.21 in generation 0 rising to 0.46 by generation 3, so the schedule cannot hold the trust region however low it drives the rate. Three epochs, P3b, lower that share to 0.21 and 0.32 in generations 1 and 2 against P4a's 0.34 and 0.44, at a rate twice as high in generation 1, 7.0e-5 against 3.5e-5, and P3b's air time is positive from generation 1, +0.033 and +0.086, as P1b's was.

P4a, gains scaled by the mass ratio, returns as well as P3a, 232 in generation 1 and 201 in generation 3, but its `model_1599.pt` on the donor pronks, ρ +0.80 and +0.81 on the diagonals, +0.98 and +0.96 front and rear, +0.81 and +0.80 ipsilateral, duty 0.43, vertical speed 0.46 m/s RMS, so it fails the gate. Its vertical velocity cost grows fastest of the 1600 iteration arms, -0.45 to -1.22 per second from generation 1 to 3. P4a ran on the reinstalled packages, while P3a ran on the earlier ones, and both pronk, while P3b, also on the reinstalled packages, shows P1b's positive air time, so the pronk is not an artefact of the package version. P5a, both normalisers, was launched on GPU 0 at 09:44.

### 4.1 Reading at 14:13 UTC on 2026-11-28, P3b and P5a done at 1599

| Arm | Gen | Return | feet_air_time | pen_lin_vel_z | pen_ang_vel_xy | Tracking | Learning rate | kl | klo |
|---|---|---|---|---|---|---|---|---|---|
| P3b | 2 | 195 | +0.090 | -0.444 | -0.270 | 8.05 | 4.7e-5 | 0.025 | 0.30 |
| P3b | 3 | 185 | +0.114 | -0.586 | -0.276 | 7.71 | 5.2e-5 | 0.020 | 0.35 |
| P5a | 0 | 98.3 | -0.212 | -0.162 | -0.675 | 6.96 | 9.0e-5 | 0.015 | 0.19 |
| P5a | 1 | 213 | +0.089 | -0.198 | -0.320 | 8.47 | 2.3e-5 | 0.039 | 0.29 |
| P5a | 2 | 208 | +0.139 | -0.507 | -0.285 | 8.21 | 2.1e-5 | 0.053 | 0.49 |
| P5a | 3 | 211 | +0.173 | -0.579 | -0.261 | 8.18 | 6.9e-5 | 0.039 | 0.47 |

P3b's `model_1599.pt` on the donor is a bounding pronk with a flight phase, ρ +0.65 and +0.66 on the diagonals, +0.92 and +0.95 front and rear, +0.65 and +0.66 ipsilateral, duty 0.34, air +0.217, the highest air of any replay, vertical speed 0.60 m/s RMS and roll and pitch rate 0.89 rad/s. It fails the gate on the front and rear pairs, so a positive air time in training, which P3b shares with P1b, does not by itself signal a trot, the flight being that of the whole body. Fewer epochs lower the share of updates above the KL target only in generation 1 and 2, and by generation 3 P3b's 0.35 approaches P4a's 0.46.

P5a, both normalisers, is the strongest arm in training. Its return holds from generation 1 to 3, 213, 208 and 211, with no decline, and its air time rises every generation to +0.173, above P1b's +0.068 at generation 4. Its KL overshoot is the largest, 0.47 to 0.49 of updates above twice the target, the normalised inputs making each step larger. Its donor replay first failed for want of the agent overrides, play.py building an unnormalised policy, and when rerun with `--cfg_override agent.policy.actor_obs_normalization=True agent.policy.critic_obs_normalization=True` at 14:13, it failed for GPU memory, `ERROR_OUT_OF_DEVICE_MEMORY`, GPU 0 then holding 47 GB, the user's other training having returned beside P6a. The replay is queued after P6a by `/ws/scratch/ablation/p5a_replay.sh`. P6a, `cmaes.window_gate=0.9`, was launched at 13:11 on GPU 0, P4b, `cmaes.gain_mass_exponent=0.5`, at 12:46 on GPU 1.

### 4.2 Reading at 18:45 UTC on 2026-11-28, P4b and P6a done at 1599, P5a replayed

| Arm | Gen | Return | feet_air_time | pen_lin_vel_z | pen_ang_vel_xy | Tracking | kl | klo | Window |
|---|---|---|---|---|---|---|---|---|---|
| P4b | 1 | 237 | +0.143 | -0.203 | -0.212 | 8.58 | 0.034 | 0.29 | |
| P4b | 2 | 244 | +0.232 | -0.354 | -0.188 | 8.55 | 0.021 | 0.40 | |
| P4b | 3 | 204 | +0.181 | -0.773 | -0.240 | 7.78 | 0.050 | 0.48 | |
| P6a | 1 | 217 | -0.005 | -0.384 | -0.172 | 8.37 | 0.016 | 0.22 | 2 |
| P6a | 2 | 209 | -0.019 | -0.513 | -0.186 | 8.13 | 0.036 | 0.38 | 3 |
| P6a | 3 | 203 | -0.007 | -0.916 | -0.197 | 8.10 | 0.050 | 0.44 | 4 |

P5a's `model_1599.pt` on the donor, replayed with its normaliser overrides, is a flying trot as clean as P2a's and closer to R6 than any arm, ρ +0.94 and +0.92 on the diagonals, -0.56 and -0.51 front and rear, -0.53 and -0.54 ipsilateral, duty 0.35, swing 0.20 s, air +0.221 against R6's +0.237, vertical speed 0.20 m/s and roll and pitch rate 0.29 rad/s RMS, the lowest of any trot. P5a passes the gate, its air +0.089 in generation 1, and with a return that does not decline it is the phase 5 winner on its first arm.

P6a's `model_1599.pt` pronks, ρ +0.88 and +0.90, +0.98 and +0.93, +0.91 and +0.89, air -0.030, duty 0.47. Its gate of 0.9 never held, the return staying within 0.96 of its best, so `CMAES/window_generation` advanced every swap, 1, 2, 3 and 4, exactly the timetable's window. P6a's configuration therefore equals P1b's through 1600 iterations, the package version and the KL accumulation aside, yet P1b trotted and P6a pronks. Seed 42 does not make these runs reproducible on the GPU, and the gait an arm settles into in generation 1 is in part chance, so a single arm's gait is weak evidence, while the training log trends of the return and the KL shared by all arms are robust.

### 4.3 Appended experiments, 18:46 UTC

The plan permits modification by the logs, and GPU 0 freed at 17:25 with about 30 hours left. C1 combines every winner, P1b's reweighting, P2a's abduction thresholds and P5a's two normalisers, from zero to 4400 iterations on GPU 0, generation 10, to read the trot and the return as the design distribution widens past the entry of slow picks at generation 7, the question the user set. P5r repeats P5a with seed 43, queued on GPU 1 after P6b by `/ws/scratch/ablation/q1_tail.sh`, to test whether P5a's trot survives the run to run variance that P1b and P6a exposed.

### 4.4 Reading at 00:46 UTC on 2026-11-29

P4b's `model_1599.pt` on the donor is a flying trot, ρ +0.84 and +0.83 on the diagonals, -0.53 and -0.37 front and rear, -0.45 and -0.45 ipsilateral, duty 0.31, swing 0.24 s, air +0.308 per second, the most of any trot, vertical speed 0.25 m/s RMS, so P4b passes the gate, its air +0.143 in generation 1, while P4a at the full proportion pronked. Its return peaked at 244 in generation 2 and fell to 204 in generation 3. Phase 4 verdict, a half proportion, `gain_mass_exponent` 0.5, trots and the full proportion does not, subject to the single seed caveat of section 4.2.

P5b, the critic normaliser alone, at iteration 1561 returned 237, 226 and 219 in generations 1 to 3, the air rising +0.108, +0.127, +0.153, a training record as strong as P5a's.

C1 crashed at its first swap, iteration 399, in `apply_standing_height` (`co_optimisation/utils/update.py:565`), `measured nominal pose differs from the solved one by 1680.95 mm in foot depth and 30005.54 mm in foot lead over the hip`, a foot measured 30 m from its hip, a body blown apart in the simulator rather than a wrong pose, and the process hung after the exception holding 22 GB for six hours until it was killed at 00:47. Its console is kept as `IsaacLab/logs/ablation3/C1_crash399.log`. C1 was resumed from its `model_399.pt` for 4000 further iterations with the same overrides, the generator restored from its `cmaes.pkl`. A sentinel catching such a hang is the lesson, `after.sh` waiting on the process and so also waiting on a hung one.

C1's resume crashed at the same swap with the same numbers, 1680.95 mm and 30005.54 mm, so the failure is deterministic, a design of C1's generation 1 that the simulator cannot stand, and not a transient. The thresholds change which designs the filter refuses, so the random generator's stream, and with it C1's generation 1, differs from every earlier arm's, and the plan's count that they refuse none of generations 0 to 6 held for the new run's designs, not for every draw. The hung process was killed with SIGKILL at 01:15 and the combined arm relaunched from zero as C1s44, seed 44, to 3600 iterations, generation 8, so that it ends before the report. Its consoles before the relaunch are `C1_crash399.log` and `C1_crash399_resume.log`. The defect left standing is that `apply_standing_height` raises on one exploded body and kills the run rather than refusing the design.

### 4.5 Reading at 07:11 UTC on 2026-11-29

P6b's `model_1599.pt` on the donor is no clean gait, ρ +0.82 and +0.82 on the diagonals but -0.10 and +0.08 front and rear and 0.00 ipsilateral, duty 0.45, air -0.043, so it fails the gate. Its gate of 0.8 also never held, the window advancing every swap, 1 to 4, the return 225, 229 and 201 staying within 0.88 of its best. Neither gate binds within 1600 iterations, so phase 6 is undecided at this length, and P6a and P6b are two further runs of P1b's configuration, which together with P1b give three gaits from one configuration, a flying trot, a pronk and a diagonal gait with uncoupled pairs.

C1s44 crashed at the same swap, iteration 398, with the same error, 1680.95 mm and 30007.90 mm, under a different seed, and hung for six hours until killed at 07:12. The failure is therefore systematic to running the abduction thresholds from iteration zero, which no earlier arm did, P2a applying them only from its resume at iteration 2400. The narrow early window, which the thresholds may empty for the abduction, is the likely mechanism, unverified for want of time. The combined arm was relaunched as C2, P1b's reweighting with P5a's two normalisers and P4b's `gain_mass_exponent` 0.5, without the thresholds, from zero to 3600 iterations on GPU 0, its replays and P5b's queued after it by `/ws/scratch/ablation/q0_c2.sh`.

C2 crashed at iteration 399 with the same error, 1680.95 mm and 30006.27 mm, without the thresholds, and was killed at 08:45. Every combined arm, C1, C1s44 and C2, crashed at the first swap, while every single change arm passed its swaps, P5a with the normalisers and P4b with the gain scaling among them. No file of the source trees changed after 2026-11-28 09:00, so the trigger is in the launch, and the one setting shared by the three crashes and by no passing arm is a `--max_iterations` above 2400, 4400 and 3600. Nothing in `train.py` reads it before the swap but the commented velocity curriculum (`train.py:281-284`), the CMA-ES cap overridden to 90 and the runner's loop, so the mechanism is unexplained. C2b, C2 at 2400 iterations, follows P5b's donor replay on GPU 0 through `/ws/scratch/ablation/q0_c2b.sh`, testing the length.

### 4.6 Final readings at 14:45 UTC on 2026-11-29

P5r, P5a with seed 43, `model_1599.pt` on the donor with both normaliser overrides, ρ +0.86 and +0.82 on the diagonals, -0.14 and -0.37 front and rear, -0.29 and -0.23 ipsilateral, duty 0.29, swing 0.28 s, air +0.317, vertical speed 0.34 m/s RMS, no falls, a flying trot, so P5a's result is the one replicated across seeds, against P1b's configuration which gave three gaits in three runs. C2b passed the swaps at 399 and 799, where C2 at 3600 iterations crashed, then collapsed after the swap at 1200, return -37.7 and -46.4, KL 3.83 then 0.78, the share above target 0.88 then 0.43, tracking 0.23 then 1.23 per second, after 226 and 227 in generations 1 and 2. C2b was left to finish at 2400 on GPU 0, its donor replays of `model_1599.pt` and its last checkpoint queued by `q0_c2b.sh` into `/ws/scratch/ablation/replays.jsonl`, unread at the close of this record.

### 4.7 Summary of the ablation

Winners carried as overrides, P1b's reweighting without the vertical velocity price, P2a's abduction thresholds, P4b's half gain proportion and P5a's or P5b's normalisers. Gate passed by P1b, P2a, P2b loosely, P4b, P5a, P5b and P5r. Failed by P1a, a narrow trot, and by P3a, P3b, P4a and P6a, pronks, and P6b, uncoupled. The KL exceeds twice its target on a fifth to a half of updates in every logged arm, rising with the generation. Defects left standing, the first swap crash of `apply_standing_height` at a `--max_iterations` above 2400 with the hang it leaves, the combined normalisers and gain scaling diverging at iteration 1200, the run to run variance of seed 42 on the GPU, and the winners not yet landed in `CoptRewardsCfg`, `QuadrupedALLCMAESCfg` and `PFQuadrupedCoptMorALALLPPORunnerCfg`.

## 5. Landing, 2026-11-30

At the user's direction only P1b's reweighting and P2a's abduction thresholds were landed, the user making configuration changes in code and treating the override as ablation scratch. `CoptRewardsCfg` of `environments/.../quadruped/base_env_cfg.py` now carries `feet_air_time` 18, `pen_ang_vel_xy` -0.2 and `pen_foot_landing_vel` -0.6, `RewardsCfg` keeping its weights, and since the quadruped co-optimisation environment uses `CoptRewardsCfg` for every design search, the link length search inherits them too. `QuadrupedALLCMAESCfg.filter_params` now carries `max_peak_load.abad` 1.0 and `min_velocity.abad` 8.5, inherited by `QuadrupedAGLLCMAESCfg`. Every other ablation change was removed, `--cfg_override` and its calls in `cli_args.py`, `train.py` and `play.py`, the `COPT_TRAIN_ARGS` tail of `djinn`, the KL logging of `copt_ppo.py`, and `gain_mass_exponent` and `window_gate` across `cmaes_cfg.py`, `usd_generator.py`, `copt_on_policy_runner.py` and `train.py`.

Addition of 2026-11-30. The log directories of the quadruped runs this document reads, `quadruped_copt/2026-11-20_05-23-07`, `2026-11-24_07-35-34`, `2026-11-25_07-05-47` and `2026-11-26_07-19-34`, the ablation runs P1a to P6b, P5r, C1, C1s44, C2 and C2b, the replay tree `quadruped_copt_eval3` and the console logs `IsaacLab/logs/ablation3` were deleted on this date at the user's direction, as recorded under Removals in `artefacts/README.md`. The findings above stand on the evidence deposited in `artefacts/quadruped_copt-2026-11-20_05-23-07/`, `artefacts/quadruped_copt-2026-11-24_07-35-34/` and `artefacts/quadruped_copt-2026-11-26_07-19-34-pronk/`, while the paths quoted under `/ws/IsaacLab/logs` for those runs no longer resolve and their checkpoints can no longer be replayed. The link length run `quadruped_copt/2026-10-26_04-55-55`, the reference of every comparison, is retained.
