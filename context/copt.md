# copt.md — Agent C findings (co_optimisation package)

Scope: `/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/` plus the
entry point `scripts/rsl_rl/train.py` and the COPT env/agent cfg that decide the
observation wiring. All paths absolute. Build copy under `co_optimisation/build/`
is a stale duplicate and is ignored.

## 0. Package tree (source, not build/)

- `co_optimisation/__init__.py` — re-exports `CoptOnPolicyRunner`.
- `runners/__init__.py` — exports `CoptOnPolicyRunner, Population, DesignGeneratorBase, RandomPopulation, RandomDesignGenerator`. NOTE: does **not** export `CMAESDesignGenerator` or `GrowingDesignDistCMAESDesignGenerator`.
- `runners/copt_on_policy_runner.py` — the runner.
- `runners/usd_generator.py` — generators + populations.
- `modules/copt_actor_critic.py` — `CoptActorCritic`.
- `utils/respawn.py` — `respawn_robots`, `apply_actuator_params`.
- `utils/update.py` — `apply_link_length_params`, `update_articulation_links`.
- `utils/analysis.py` — USD prim-tree logging (`log_prototype_and_instance_info`).
- `tests/cmaes_design_generator_test.py`.

---

## 1. CONFIRMED BUG: `GrowingDesignDistCMAESDesignGenerator` is a latent NameError

- `scripts/rsl_rl/train.py:209` instantiates `GrowingDesignDistCMAESDesignGenerator(...)`.
- The only co_optimisation imports in train.py are `train.py:97` (`CoptOnPolicyRunner`) and `train.py:98-102` (`DEFAULT_PARAM_RANGES, CMAESDesignGenerator, RandomDesignGenerator`). The symbol `GrowingDesignDistCMAESDesignGenerator` is **never imported**.
- It is defined only at `usd_generator.py:815` and is **not** re-exported by `runners/__init__.py:1-7`.
- grep over the whole repo finds exactly two hits: the def (usd_generator.py:815) and the use (train.py:209).
- Conclusion: when `--policy_type COPT` is selected, `main()` raises `NameError: name 'GrowingDesignDistCMAESDesignGenerator' is not defined` at train.py:209, before any runner is built. Either train.py was edited after the import block, or COPT runs are launched from a different/patched entry script. This MUST be fixed (add the import) before any COPT objective can be exercised from this train.py.

---

## 2. CoptOnPolicyRunner (`runners/copt_on_policy_runner.py`)

### 2.1 `__init__` member state (lines 69-103)
- `_ea_update_interval` = copt_cfg["ea_update_interval"] (train.py → 120), default 100. (`:79`)
- `_ea_late_start` = copt_cfg["ea_late_start"] (→ 8000), default -1. (`:80`)
- `_num_individuals` = copt_cfg["num_individuals"] (→ 64), default 16. (`:81`)
- `_randomise_before_late_start` = copt_cfg["randomise_before_late_start"] (→ True), default False. (`:82-84`)
- `_design_generator` = injected generator. (`:85`)
- `generation: int = 0`. (`:87`)
- `current_population: Population | None = None`. (`:88`)
- `_individual_fitness` = zeros(num_individuals) float on device. (`:91-93`)
- `_individual_episode_counts` = zeros(num_individuals) long. (`:94-96`)
- `encoder_cfg = train_cfg["encoder"]`. (`:97`)
- `_copt_started = False`. (`:98`)
- `super().__init__(...)` builds PPO/policy and resolves obs_groups. (`:100`)
- `_env_to_individual = self._assign_individuals_to_envs()` = `[i % num_individuals for i in range(num_envs)]` (round-robin, deterministic, recomputable). (`:103`, `:470-472`)
- `respawn_robots` is set later in `learn()` at `:120` (the callable instance), not in `__init__`.

### 2.2 `learn()` rollout + bookkeeping (lines 105-320)
- `_update_morphology(0)` is called once before the first rollout (`:124-125`) — this is the initial spawn path (NOT `_reload_morphology`; see §2.4).
- `rewbuffer`/`lenbuffer` are `deque(maxlen=100)` (`:131-132`); `cur_reward_sum`,`cur_episode_length` are per-env tensors length `num_envs` (`:133-138`).
- Schedule flags per iteration:
  - `is_late_start_toggle_time = self._ea_late_start <= (it - start_iter + 1)` (`:163`). With ea_late_start=8000 this is True once `(it-start_iter+1) >= 8000`.
  - `is_morph_update_time = ((it-start_iter+1) % _ea_update_interval == 0) and (is_late_start_toggle_time or _randomise_before_late_start)` (`:164-166`). Because `_randomise_before_late_start=True`, morph updates fire at **every** multiple of 120 from the start.
- Per-step bookkeeping condition (`:203-205`):
  ```
  if (step < self.num_steps_per_env - 1) or (not is_morph_update_time):
  ```
  - Non-morph iteration: `not is_morph_update_time` is True → block runs every step (normal PPO bookkeeping, fitness accumulation on real `dones`).
  - Morph iteration: block runs for steps `0..num_steps_per_env-2` but is **skipped on the final step**. On that final step, real terminations are NOT recorded through the done-path and `cur_reward_sum`/`cur_episode_length` are NOT zeroed; they are instead handled by the post-rollout morph branch.

### 2.3 BUG (objective 1): rewbuffer/lenbuffer flooding at every morph update (lines 270-294)
After the rollout + `alg.update()`, inside `if is_morph_update_time:` (`:256`) the morph branch (`:270-278`) does, for **all** envs:
```
for env_idx in range(self.env.num_envs):
    ind_idx = self._env_to_individual[env_idx]
    self._individual_fitness[ind_idx] += cur_reward_sum[env_idx]
    self._individual_episode_counts[ind_idx] += 1
rewbuffer.extend(cur_reward_sum.cpu().numpy().tolist())   # num_envs entries
lenbuffer.extend(cur_episode_length.cpu().numpy().tolist())
cur_reward_sum[:] = 0; cur_episode_length[:] = 0
```
- `num_envs` defaults to 4096 (SFCoptEnvCfg scene, `limx_base_env_cfg.py:1374`). `rewbuffer` is `maxlen=100`, so `.extend(4096 partials)` discards all completed-episode returns and leaves the window holding the **last 100 envs' truncated, mid-episode `cur_reward_sum`** values.
- Quantification: every 120th iteration the logged "Mean/std reward" (computed by `OnPolicyRunner.log()` from `rewbuffer`) is the statistic of 100 partial (non-terminated) returns of arbitrary envs, not of completed episodes. This injects a periodic downward/variance artifact into the very curve the variance investigation tracks. The artifact recurs forever (every 120 iters), so plotted variance does not shrink as designs converge — consistent with the observed symptom.
- Same flooding hits `erewbuffer`/`irewbuffer` if RND is enabled (`:280-284`).

### 2.4 Fitness accumulation math (lines 202-224 and 270-278)
- Normal path (`:206-214`): on real terminations, `_individual_fitness[ind] += cur_reward_sum[env]` and `_individual_episode_counts[ind] += 1`. Per-individual mean is computed later by `_compute_individual_fitness()` (`:459-468`) as `fitness/count` (0.0 if count==0).
- Morph-final-step path (`:270-274`): **every** env (terminated or not) is credited as exactly one "episode" with value `cur_reward_sum[env]` (a partial mid-episode return for most envs). So each generation's fitness is contaminated by `num_envs` truncated returns (64 per individual at 4096/64). Over one generation (120 iters × 25 steps = 3000 control steps, episode ≈ 1000 steps → ~3 episodes/env), roughly 64 of ~256 fitness samples per individual are truncated partials (~25%), biasing fitness downward and adding noise to the CMA-ES cost signal.

### 2.5 CONFIRMED BUG (objective 3): CMA-ES tell/ask off-by-one in `_update_morphology` (lines 416-457)
`learn()` calls `_update_morphology` (the in-place pathway), NOT `_reload_morphology`. The CMA branch (`:426-435`) executes in this order:
```
if not self._copt_started:
    self._design_generator.sample_batch()          # es.ask -> _pending_solutions
    self._copt_started = True
self.current_population = self._design_generator.generate_population(self.generation)  # builds pop from _pending; sets _last_solutions = _pending; _pending = None
fitness = self._compute_individual_fitness()        # fitness of the PREVIOUSLY applied population
self._design_generator.update_with_fitness(fitness) # es.tell(_last_solutions, -fitness); es.ask -> _pending
```
- `generate_population` (usd_generator.py:761-772) overwrites `_last_solutions` with the just-built batch **before** `update_with_fitness` reads it.
- Therefore `es.tell` pairs the **current** batch's solution vectors with the **previous** batch's fitness. Trace:
  - gen67 (first CMA): `tell(ask1, cost(F_random))`
  - gen68: `tell(ask2, cost(F_ask1))`
  - gen69: `tell(ask3, cost(F_ask2))` …
  - i.e. `tell(ask_{i+1}, cost(F_ask_i))` — solutions and their fitness are misaligned by one generation, so CMA-ES receives essentially decorrelated feedback.
- This contradicts the documented order in ../CO_OPTIMISATION.md §4.9.4 (`../CO_OPTIMISATION.md:1525-1530`), which calls `update_with_fitness(fitness)` **before** `generate_population` (the correct pairing `tell(prev_solutions, prev_fitness)`). The implementation swapped the two lines, presumably to avoid the `assert _last_solutions is not None` on the first call (usd_generator.py:749-751). This off-by-one is a strong candidate cause for CMA-ES collapsing to a boundary design with no meaningful optimisation (objective 3).
- Recommended fix: restore doc order — on the first CMA generation `sample_batch()` then `generate_population()` without telling; on every subsequent generation compute fitness and `update_with_fitness()` (tell + ask) **before** `generate_population()` so the fitness is attributed to the solutions that produced it.

### 2.6 `_update_morphology` vs `_reload_morphology`
- `_update_morphology(it)` (`:416-457`) is the IN-PLACE pathway actually used (called at `:125` and `:267`). Steps:
  1. stop sim with Fabric guard (`:421-424`).
  2. CMA branch if `_ea_late_start <= it` (`:426-435`): first-time `sample_batch()`; `generate_population`; `_compute_individual_fitness`; `update_with_fitness`. Else random branch (`:436-439`): just `generate_population`.
  3. `self.generation += 1` (`:440`).
  4. `apply_link_length_params(unwrapped_env, current_population.get_link_length_params())` — authors absolute box extents on each design's USD prototype and runs a single `sim.reset()` internally (`:445-447`, update.py).
  5. `unwrapped_env.reset()` (`:449`).
  6. `apply_actuator_params(...)` (`:451-454`) — for CMA-ES populations this is a no-op because `get_actuator_params()` returns `[{}, ...]` (usd_generator.py:793 returns `{}`).
  7. zero `_individual_fitness`, `_individual_episode_counts` (`:456-457`).
- `_reload_morphology()` (`:383-414`) is **DEAD CODE** — defined but never called anywhere (grep confirms only the def). It is the older delete/respawn pathway: calls `update_with_fitness`/`sample_batch`, `generate_population`, then `self.respawn_robots(env, usd_files)` (the heavy 11-step delete+spawn sequence in respawn.py), `apply_actuator_params`, zero accumulators. Its fitness/sample ordering also differs from `_update_morphology` (it calls `update_with_fitness` before `generate_population`, i.e. the correct order, and guards `sample_batch` on `_ea_late_start < 0`). Keeping both is a maintenance hazard; the live path is the buggy one.

### 2.7 Late-start toggling and generator interaction (lines 256-265)
- Inside the morph branch, the toggle fires once: `if _ea_late_start > 0 and _design_generator.late_start and is_late_start_toggle_time: toggle_late_start()` (`:257-265`). The `and late_start` guard prevents re-toggling (toggle flips a bool; once False it stays False). `toggle_late_start()` is usd_generator.py:739-740.
- `_copt_started` gates the very first `es.ask()` (sample_batch) in `_update_morphology` (`:427-429`), independent of the toggle.
- Random phase: while `late_start=True`, `_generate_individual` samples random scales (no CMA solutions); `_pending_solutions` stays None and `_last_solutions` is repeatedly set to None by `generate_population`.

### 2.8 State NOT persisted by base save/load (objective 2)
`CoptOnPolicyRunner` does **not** override `save`/`load`. Base `OnPolicyRunner.save` (`/ws/rsl_rl/rsl_rl/runners/on_policy_runner.py:291-303`) persists only `model_state_dict` (actor, critic, estimator, obs normalizers), `optimizer_state_dict`, `iter`, `infos`, and RND state if present. Base `load` (`:309-326`) restores those and sets `current_learning_iteration`.
None of the following COPT state is saved or restored:
- `generation` (counter that drives the GrowingDesignDist scale schedule and CMA generation index).
- `current_population` (USD paths, link extents, actuator params).
- `_individual_fitness`, `_individual_episode_counts` (in-progress fitness accumulators).
- `_copt_started` (whether CMA has begun).
- `_env_to_individual` (deterministic, recomputed in __init__ — safe).
- `_design_generator` internal CMA-ES state: `_es` (CMAEvolutionStrategy mean/covariance/sigma/step), `_pending_solutions`, `_last_solutions`, `_terminated`, `late_start`.
- `CMAESDesignGenerator.save_state(path)` (usd_generator.py:809-812) pickles `_es` but is **never called anywhere** (grep: only the def). `es_state_path` constructor arg (usd_generator.py:685, 712-718) is the load hook, but train.py never passes it. So CMA-ES checkpoint save/load exists in code yet is entirely inert.
- ADDITIONAL objective-2 BUG: the late-start/morph schedule is computed relative to `start_iter` (`is_late_start_toggle_time = _ea_late_start <= (it - start_iter + 1)`, `:163`; loop `for it in range(start_iter, tot_iter)`, `:160`). On resume, `start_iter = current_learning_iteration` (loaded), so `(it - start_iter + 1)` restarts at 1. Resuming after the 8000-iter random phase would **repeat the entire random phase** and never reach CMA at the right time. This directly blocks objective 2's goal of skipping the first 8000 iterations.

### 2.9 `_construct_algorithm` (lines 322-377)
Mirrors the base method but builds `CoptActorCritic` via `eval(class_name)` (`:351-358`), passing `obs, obs_groups, num_actions, self.encoder_cfg, **policy_cfg`. Storage initialised with `num_envs`, `num_steps_per_env`, obs, `[num_actions]` (`:370-376`).

---

## 3. usd_generator.py

### 3.1 Class hierarchy
- `Population(ABC)` (`:247-275`): abstract `get_usd_files`, `get_actuator_params`, `get_link_length_params`.
- `RandomPopulation(Population)` (`:536-557`): concrete carrier of the three lists.
- `DesignGeneratorBase(ABC)` (`:283-528`): shared URDF→USD machinery, `_sample_scales` (`:354-355`), `_sample_scales_v2` (`:357-364`), `_compute_link_extents` (`:366-373`), `_build_population` (`:338-350`), URDF authoring helpers.
- `RandomDesignGenerator(DesignGeneratorBase)` (`:565-660`): uniform random scales; `_build_actuator_params` (`:613-627`).
- `CMAESDesignGenerator(DesignGeneratorBase)` (`:668-812`).
- `GrowingDesignDistCMAESDesignGenerator(CMAESDesignGenerator)` (`:815-867`).

### 3.2 `CMAESDesignGenerator.__init__` (lines 677-735)
- Restricts param space to `CMAES_PARAM_RANGES` = only `thigh_length_scale`, `shank_length_scale` (`:699-705`, `:236-239`). `num_params = 2`.
- `cma.CMAOptions` set (`:720-728`): `popsize = num_individuals` (64), `bounds = [zeros(N), ones(N)]` i.e. the unit box `[0,1]^2`, `seed`, `verb_disp=1`, `verb_filenameprefix`, `maxiter = max_cma_iter` (train.py passes `(30000-8000)/120 ≈ 183.3`).
- Initial mean `np.full(N, 0.5)` (`:730`) — box centre, which `_denormalise` maps to scale 1.0 (baseline geometry) for both params.
- `sigma0` (train.py → 0.75) passed as `_sigma0` (`:707`, `:730`). NOTE: sigma0=0.75 in a `[0,1]` box is ~3/4 of the full box width → an enormous initial step; combined with hard box bounds this pushes early samples hard against the [0,1] edges and is a plausible contributor to the boundary collapse (objective 3).
- `_pending_solutions`, `_last_solutions`, `_terminated` initialised (`:733-735`).

### 3.3 ask/tell cycle
- `sample_batch()` (`:742-744`): asserts no pending, `_pending_solutions = _es.ask()`.
- `update_with_fitness(fitness)` (`:746-759`): asserts `_last_solutions` set; `costs = [_sanitise_cost(-float(f)) for f in fitness]` (CMA minimises, so negate fitness); `_es.tell(_last_solutions, costs)`; check `_es.stop()` → sets `_terminated`; then `sample_batch()` (next ask).
- `generate_population(generation)` (`:761-772`): if `_terminated`, reuse `_last_solutions` and rebuild (fine-tune on the selected design); else build pop from `_pending_solutions` via `_generate_individual` denormalise, then `_last_solutions = _pending_solutions; _pending_solutions = None`. (This is the line that, called before `update_with_fitness`, causes the §2.5 off-by-one.)
- `_denormalise(x)` (`:795-801`): `scale = lo + clip(x,0,1)*(hi-lo)` per key, range (0.85,1.15).
- `_sanitise_cost(c, 1e6)` (`:803-807`): non-finite → 1e6.
- `save_state(path)` (`:809-812`): pickles `_es`; never called (see §2.8).

### 3.4 Design-resolution floor: `round(val, 2)`
- `_compute_link_extents` (`:366-373`) rounds every extent to 2 decimals: `{key: round(val,2)}` (`:372`). For thigh base z0=0.25 over scale (0.85,1.15) → z ∈ [0.2125, 0.2875] quantised to 0.01 m → at most ~8 distinct values; shank z0=0.30 → [0.255,0.345] → ~10 values. Any sub-cm CMA spread is erased, so near convergence all individuals print identical extents (matches CSV evidence: final thigh z=0.28, shank z=0.34, the rounded upper bounds 0.2875→0.28, 0.345→0.34).
- `_build_actuator_params` (`:626`) also rounds to 2 decimals, but only affects `RandomDesignGenerator`; CMA-ES emits empty actuator params (`:793`).

### 3.5 GrowingDesignDist scale schedule (lines 842-867)
- During `late_start`, `_generate_individual` computes `s=0.1`, `n=late_start_it`, `g=generation`, `scale = 0.95*(g/(n-s)) + 0.05` (`:849-855`), then `scales = _sample_scales_v2(rng, scale)`.
- `_sample_scales_v2` (`:357-364`) shrinks each param's sampling interval toward its midpoint by factor `scale`: `lo_n=(lo-mean)*scale+mean`, `hi_n=(hi-mean)*scale+mean`, sample uniform in `[lo_n,hi_n]`. For thigh/shank, mean=1.0.
- Effect: at g=0 scale=0.05 → designs ≈ baseline (±2.5% of range), nearly deterministic; at g≈66 (late_start_it=66) scale≈1.0 → full (0.85,1.15) range. The morphology distribution **widens monotonically** across the first 8000 iterations, so plotted reward variance grows during the random phase rather than shrinking (objective 1: the variance is partly designed-in during warm-up).
- The base `CMAESDesignGenerator._generate_individual` (`:776-793`) uses flat `_sample_scales` during late_start (no growth); only the Growing subclass adds the schedule. Since train.py references the Growing subclass (modulo the NameError), the growth schedule is the intended behaviour.

---

## 4. utils/

### 4.1 respawn.py — `respawn_robots` (callable class, lines 24-238)
Holds cached spawn props as instance state: `rigid_props`, `articulation_props`, `activate_contact_sensors` (`:26-33`, set from the old spawn cfg at `:81-89`). `__call__(env, new_usd_paths)` performs the heavy hot-swap:
1. `sim.stop()` with `_disable_app_control_on_stop_handle` guard (`:66-70`).
2. `sim_utils.delete_prim` per env `/Robot` prim, deduped (`:79-97`) — fires PRIM_DELETION so old articulation/sensor callbacks clear.
3. `sim_utils.spawn_multi_usd_file` with `MultiUsdFileCfg(usd_path=new_usd_paths, random_choice=False, replicate_physics=False)` — round-robin heterogeneous spawn (`:106-123`).
4. re-register sensor callbacks (`:133-135`).
5. build new `Articulation` from cfg with `spawn=None` before reset (`:146-151`).
6. `sim.reset()` reactivates Fabric and cooks physics (`:158-163`).
7. `log_prototype_and_instance_info` (`:171-172`).
8. patch `scene._articulations["robot"]` (`:177`).
9. re-bind `ActionTerm._asset` and `_offset` (`:187-194`).
10. re-bind `EventManager` class-term `asset`/`robot` (`:206-217`).
11. re-bind `CommandManager` term `robot`/`asset` (`:225-232`); final `env.reset()` (`:237-238`).
Used ONLY by the dead `_reload_morphology`; not exercised in the live path.

### 4.2 respawn.py — `apply_actuator_params` (lines 241-271)
Round-robin per env (`individual_idx = env_idx % num_individuals`), overwrites `IdentifiedActuator` tensor rows `tensor_attr[env_idx,:] = value` for each override that is a Tensor attribute (`:260-270`). Holds no state. No-op for CMA-ES populations (empty overrides).

### 4.3 update.py — in-place geometry update (lines 52-176)
- `apply_link_length_params(env, list)` (`:129-176`): safety-net `sim.stop()` (`:150-153`); iterates first `num_individuals` envs (each design once), for each scalable link resolves the `visuals`/`collisions` instance prototype and calls `update_articulation_links`; then a single timed `sim.reset()` (`:170-175`).
- `update_articulation_links(prototype_path, link_prim_path, extents, stage)` (`:52-126`): edits the prototype `mesh_0` `xformOp:scale` + `xformOp:translate` (`:108-112`), and idempotently the link prim `physics:mass`/`physics:diagonalInertia` (`:114-121`) and the child joint `physics:localPos0` (`:122-126`), each authored on its own resolved source layer via `_source_spec` (`:44-49`). Density recovered from `mass0/(x0*y0*z0)`; joint offset from `abs(p0[2]) - z0`. All inside one `Sdf.ChangeBlock` (`:106`). Holds no Python state; mutates the USD stage in place.

### 4.4 analysis.py — `log_prototype_and_instance_info` (lines 254-357)
Pure diagnostic: walks `stage.GetPrototypes()`, prints prototype→instance mapping, prototype children types, and `xformOp:scale` box dimensions per prototype, plus inferred env stride. No state, no physics mutation. Called in `respawn_robots` (live path commented out in `learn()` at copt runner `:118-119`).

---

## 5. modules/copt_actor_critic.py + observation wiring (DECISIVE for objective 1)

### 5.1 `CoptActorCritic` structure (lines 42-152)
- Actor input width = Σ over `obs_groups["policy"]` of `obs[group].shape[-1]` + `enc_hidden_dims[-1]` per group (`:61-67`). `enc_hidden_dims = encoder_cfg["hidden_dims"]` default `[128,64,16]` → latent size 16.
- Estimator = `MLP(num_one_step_privileged_obs, enc_size=16, hidden=[128,64], activation)` over `obs["privilegedObs"]` (`:93-105`).
- `_update_distribution` / `act` / `act_inference` (`:127-152`): `actor_input = cat(normalizer(get_actor_obs(obs)), estimator(obs["privilegedObs"]))`. So the actor sees the policy obs groups plus a **learned latent estimate** derived from `privilegedObs` (which contains link lengths).
- Critic is inherited unchanged from `rsl_rl.modules.ActorCritic`: `evaluate(obs) = critic(critic_obs_normalizer(get_critic_obs(obs)))`, where `get_critic_obs` concatenates `obs_groups["critic"]` (`/ws/rsl_rl/rsl_rl/modules/actor_critic.py:162-172`).
- NOTE: `EncoderCfg(num_output_dim=19, hidden_dims=[128,64,16])` (limx_rsl_rl_ppo_cfg.py:120-126), but `CoptActorCritic` derives latent size from `hidden_dims[-1]=16` and ignores `num_output_dim=19`. Minor inconsistency, not load-bearing.

### 5.2 Does the value function SEE the morphology? YES.
- The COPT env uses `CoptObservationsCfg` (limx_base_env_cfg.py:360-571) with groups `policy`, `critic`, `commands`, `privilegedObs` (`:567-570`).
- `PrivligedObsCfg` (`:424-457`) contains `link_lengths` (`mdp.robot_link_lengths` over the 4 scalable links), `robot_mass`, `heights`. This feeds the actor's estimator.
- `CriticCfg` (`:459-559`) explicitly contains `link_lengths` at `:534-552`, plus `robot_mass`, `robot_inertia`, `robot_joint_stiffness`, `robot_joint_damping`, `robot_material_properties`, etc.
- `obs_groups` is `MISSING` in the agent cfg (rl_cfg.py:159; saved agent.yaml shows `_MISSING_TYPE`). `OnPolicyRunner.__init__` resolves it via `resolve_obs_groups(obs, cfg["obs_groups"], default_sets=["critic"])` (on_policy_runner.py:42-45): "policy" group → `obs_groups["policy"]=["policy"]`; "critic" default set → since a `critic` group exists in obs, `obs_groups["critic"]=["critic"]`.
- Therefore the critic receives the `critic` group, which **includes the true (history-stacked) link lengths and mass/inertia**. The value function is NOT blind to morphology.
- Implication for objective 1 hypothesis (b): the critic explicitly observes the link lengths it must value, so "critic cannot see the morphology" is FALSE. Any value-estimation difficulty would have to come from (i) the actor receiving only a detached/learned latent estimate rather than the true morphology (encoder `output_detach=True`, limx_rsl_rl_ppo_cfg.py:121), (ii) `critic_obs_normalization` statistics drifting as designs change, or (iii) the metric/buffer artifacts in §2.3. The strongest, clearly-evidenced variance driver in this package is the §2.3 buffer flooding plus the §2.4 truncated-fitness contamination and the §3.5 growing design distribution, NOT critic blindness.

---

## 6. Iteration → generation → branch timeline

Assumptions: fresh run (`start_iter=0`), `ea_update_interval=120`, `ea_late_start=8000`, `randomise_before_late_start=True`, `late_start=True`, `late_start_it=66`, `num_individuals=64`, `num_steps_per_env=25`. `iter1 = it - start_iter + 1`.

| iter1 (it+1) | generation arg passed | `is_late_start_toggle_time` | `is_morph_update_time` | toggle? | `_update_morphology` branch | generator action |
|---|---|---|---|---|---|---|
| pre-loop call | 0 | n/a | n/a | n/a | else (8000≤0 False) | `_update_morphology(0)`: random scales, scale(g=0)=0.05 ≈ baseline; gen→1 |
| 120 | 1 | False | True | no | else | random, GrowingDist scale(g=1)≈0.064; gen→2 |
| 240 | 2 | False | True | no | else | random, scale(g=2)≈0.079; gen→3 |
| … | … | False | True | no | else | random, widening spread |
| 7920 | 66 | False (8000≤7920 F) | True | no | else | random, scale(g=66)≈1.0 (full range); gen→67 |
| 8040 | 67 | True (8000≤8040) | True | YES (late_start True→False) | CMA (8000≤8040) | `_copt_started`F→ `sample_batch`=ask1; `generate_population` builds pop from ask1, `_last`=ask1; fitness=F_random; `tell(ask1, -F_random)`; `sample_batch`=ask2; gen→68 |
| 8160 | 68 | True | True | no (late_start already F) | CMA | `generate_population` builds pop from ask2, `_last`=ask2; fitness=F_ask1; `tell(ask2, -F_ask1)`; ask3; gen→69 |
| 8280 | 69 | True | True | no | CMA | pop from ask3; fitness=F_ask2; `tell(ask3, -F_ask2)`; ask4; gen→70 |
| … | … | True | True | no | CMA | off-by-one persists: `tell(ask_{i+1}, -F_ask_i)` |
| up to 30000 | ~250 | True | True | no | CMA (or `_terminated` fine-tune) | ~183 CMA generations total `(30000-8000)/120` |

Key reading of the table: random/growing phase spans iters 0–7920 (gens 0–66); CMA-ES begins at iter 8040 (gen 67); the very first CMA `tell` pairs ask1 with random-phase fitness, and every subsequent `tell` pairs a batch with the prior batch's fitness (§2.5).

---

## 7. Bug / dead-code / discrepancy register

1. NameError: `GrowingDesignDistCMAESDesignGenerator` used at train.py:209, never imported (§1). Blocks all COPT runs from this entry point.
2. CMA-ES off-by-one tell/ask: `generate_population` called before `update_with_fitness` in `_update_morphology` (copt:430-435) misattributes fitness to the wrong solution batch (§2.5). Doc §4.9.4 has the correct order. Prime suspect for objective 3 collapse.
3. rewbuffer/lenbuffer flooded with `num_envs` partial returns every 120 iters (copt:275-276); deque maxlen=100 → logged reward stat at morph iters built from ~100 truncated partials (§2.3). Prime suspect for objective 1 periodic variance.
4. Fitness contaminated by truncated partials: morph-final step credits every env as one episode with mid-episode `cur_reward_sum` (copt:270-274) (§2.4). Biases CMA cost downward and adds noise.
5. `round(val,2)` design-resolution floor in `_compute_link_extents` (usd:372) erases sub-cm spread → identical designs near convergence (§3.4).
6. sigma0=0.75 in `[0,1]^2` box with hard bounds → oversized initial step, boundary pile-up (§3.2). Objective 3.
7. Save/load persists NO COPT state: generation, accumulators, `_copt_started`, current_population, and CMA-ES `_es`/pending/last/terminated/late_start. `CoptOnPolicyRunner` does not override save/load (§2.8). Objective 2.
8. `CMAESDesignGenerator.save_state` (usd:809) and `es_state_path` load hook exist but are never called/passed → CMA-ES checkpointing is inert (§2.8). Objective 2.
9. Late-start/morph schedule is relative to `start_iter`, not absolute iteration (copt:160,163) → resume repeats the entire random phase (§2.8). Objective 2.
10. Dead code: `_reload_morphology` (copt:383-414) never called; `respawn_robots` only used by it; both diverge from the live `_update_morphology` (different, and correct, fitness/sample ordering).
11. Minor: `CoptActorCritic` ignores `EncoderCfg.num_output_dim=19`, uses `hidden_dims[-1]=16` (§5.1). train.py comment "50 * 24 = 1200" is stale (actual num_steps_per_env=25 → 120×25=3000 control steps/gen; episode ≈1000 steps) (train.py:201-202).
12. Doc drift: ../CO_OPTIMISATION.md §4.9.4 states `learn()` initial spawn uses `_reload_morphology` and the in-loop block was `_reload_morphology`→`_update_morphology`; the actual code uses `_update_morphology(0)` for the initial spawn (copt:125) and the doc's `_update_morphology` body (always `update_with_fitness` then `generate_population`) does not match the live body (CMA gating + reversed order).

---

## 8. Code state update (2026-07-02, supersedes stale entries above)

Re-verification of the live sources shows several defects registered above have
since been fixed. The following facts supersede sections 1, 2.3, 2.5, 2.8 and 7.

1. `train.py` now imports `GrowingDesignDistCMAESDesignGenerator` (train.py:99-104),
   so the NameError of section 1 is resolved.
2. `train.py` COPT branch (train.py:196-237) now uses `ea_late_start = 12000`,
   `sigma0 = 0.25`, explicit `param_ranges = {thigh_length_scale: (0.75, 1.25),
   shank_length_scale: (0.75, 1.25)}`, `ea_update_interval = 120`,
   `_num_individuals = 64`. `SFCoptPPORunnerCfg.max_iterations` is now 45000
   (limx_rsl_rl_ppo_cfg.py:131-133).
3. `CoptOnPolicyRunner` now overrides `save` and `load`
   (copt_on_policy_runner.py:142-217). `save` augments the base checkpoint with
   `learning_rate`, `tot_timesteps`, `tot_time`, a `copt` dict (generation,
   copt_started, fitness accumulators, current population,
   design generator state) and `env_state` via
   `co_optimisation.utils.env_state.capture_env_state`. `load` restores all of it
   and stashes population plus env state for `_apply_restored_state`
   (copt_on_policy_runner.py:538-574), which `learn` consumes on resume.
4. The morph schedule is now absolute, `is_late_start_toggle_time =
   self._ea_late_start <= (it + 1)` (copt_on_policy_runner.py:288), so a resumed
   run no longer repeats the random phase. Section 2.8's schedule bug is fixed.
5. The rewbuffer flood is fixed. At a morph update the runner zeroes
   `cur_reward_sum` and `cur_episode_length` without extending the deques,
   discarding partial returns (copt_on_policy_runner.py:395-404).
6. The tell/ask off-by-one is fixed. `_update_morphology`
   (copt_on_policy_runner.py:576-619) now computes fitness and calls
   `update_with_fitness` BEFORE `generate_population`.
7. `CoptPPO` (algorithms/copt_ppo.py) now subclasses `rsl_rl.algorithms.PPO`
   with (a) `compute_returns_design_wise` implementing per-individual advantage
   normalisation (defined but `learn()` still calls plain `compute_returns`) and
   (b) `update()` appending `explained_variance` to the loss dict.
8. `CoptOnPolicyRunner.__init__` reads `self.encoder_cfg = train_cfg["encoder"]`
   (copt_on_policy_runner.py:125) and `_construct_algorithm` passes it as the
   fourth positional argument to the policy class, then constructs the algorithm
   as `alg_class(actor_critic, self._num_individuals, env_to_individual mapping,
   device=..., **alg_cfg, multi_gpu_cfg=...)` (copt_on_policy_runner.py:470-489).
   Any new policy or algorithm class name must be importable in this module for
   the `eval(class_name)` resolution to succeed.

---

## 9. Learned-model implementation record (2026-07-03)

Section 3 of `../plans/COPT_LEARNED_MODEL.md` was implemented in full against the live
sources described in section 8 above, not against the possibly stale line
numbers the document quotes. Every step compiled cleanly under
`python3 -m py_compile`, and every new class name, import, and task ID was
cross-referenced across files with grep to confirm single, consistent
definitions. The pipeline has not been exercised inside Isaac Sim.

New files created, `co_optimisation/co_optimisation/modules/copt_estimator.py`
(`CoptEstimator`, `get_activation`, ported verbatim from
`himloco/himloco/modules/him_estimator.py:149-168`).

Files edited, `utils/wrappers/rsl_rl/rl_mlp_cfg.py` (`DecoderCfg`, mirrors
`EncoderCfg`), `agents/limx_rsl_rl_ppo_cfg.py` (`SFCoptLearnedModelPPORunnerCfg`),
`cfg/SF/limx_base_env_cfg.py` (`CoptLearnedModelObservationsCfg`,
`SFCoptLearnedModelEnvCfg`), `robots/limx_solefoot_env_cfg.py` (six scenario
classes, `SFCoptLearnedModelBaseEnvCfg[_PLAY]`,
`SFCoptLearnedModelBlindFlatEnvCfg[_PLAY]`,
`SFCoptLearnedModelBlindRoughEnvCfg[_PLAY]`), `robots/__init__.py` (four
`gym.register` calls for `Isaac-Limx-SF-Copt-Learned-{Flat,Rough}[-Play]-v0`),
`co_optimisation/modules/copt_actor_critic.py` (`CoptLearnedModelActorCritic`),
`co_optimisation/modules/__init__.py`,
`co_optimisation/algorithms/copt_ppo.py` (`CoptLearnedModelPPO`),
`co_optimisation/algorithms/__init__.py`,
`co_optimisation/runners/copt_on_policy_runner.py` (import extension,
`self.decoder_cfg`, decoder-conditional branch in `_construct_algorithm`),
`scripts/rsl_rl/train.py`, `scripts/rsl_rl/play.py`, `scripts/rsl_rl/cli_args.py`,
`/ws/djinn`, `/ws/ARCHITECTURE.md`, `/ws/CO_OPTIMISATION.md`.

Two ambiguities in `../plans/COPT_LEARNED_MODEL.md` were resolved during
implementation, both grounded in cross-checks against the rest of the
document rather than guesswork.

1. Section 3.3 instructs copying `CoptObservationsCfg.PolicyCfg` verbatim into
   the new `CoptLearnedModelObservationsCfg.PolicyCfg` but also states no
   history is used and the policy input is a single step, whereas the
   original `PolicyCfg` carries a ten-step flattened history
   (`history_length=10`, `flatten_history_dim=True`,
   `limx_base_env_cfg.py:416-421`). The observation terms were copied
   verbatim as instructed, but `__post_init__` was written with
   `history_length` left unset (IsaacLab default `0`, confirmed at
   `manager_term_cfg.py:184`), giving a single-step 36-wide policy group. This
   matches the formulation in section 2.1 (`S_a` is a single-step actor
   state) and makes `obs["policy"].shape[-1]` in the section 3.7
   `CoptLearnedModelActorCritic.__init__` code numerically identical to
   `obs["obsHistory"].shape[2]`, since both groups share the same 36-wide term
   set, so the encoder input dimension is correct either way.
2. Section 3.4 instructs appending the rough scenario classes "after the
   definition of `class SFCoptLearnedModelBlindRoughEnvCfg_PLAY` (after line
   432)", a self-referential instruction since that class does not exist yet
   at that point in the plan. This was read as a typo for
   `SFCoptBlindRoughEnvCfg_PLAY`, the existing COPT rough play class that
   occupies that line range, and the new classes were inserted immediately
   after it, mirroring the placement pattern already used for the flat
   scenario classes after `SFCoptBlindFlatEnvCfg_PLAY`.

../README.md updates from section 3.12 were skipped. Neither `/ws/README.md` nor
`/ws/tron1-rl-isaaclab-cozum/README.md` documents `djinn start train copt`
usage today (grep confirms only `base` mode and a generic `train.py`
invocation are shown), so there was no existing sibling block to extend
without inventing unrequested new documentation sections.

## 10. The second learned-model variant and its unreachable branch (2026-07-30)

The package carries a second learned-model variant beyond anything recorded in `../plans/COPT_LEARNED_MODEL.md` or in section 9 above. It comprises two classes, `CoptLearnedModelV2ActorCritic` at `modules/copt_actor_critic.py:266`, which subclasses `CoptLearnedModelActorCritic` and overrides `_get_estimator_input` alone, and `CoptLearnedModelV2PPO` at `algorithms/copt_ppo.py:594`, which subclasses `CoptLearnedModelPPO` and overrides `update`.

Two substantive differences separate the variants, and both point the same way. The first lies in the estimator input, `CoptLearnedModelActorCritic._get_estimator_input` concatenates `obs["morphologyObs"]` with the flattened normalised `obs["obsHistory"]`, whereas the V2 override returns the flattened normalised history alone, discarding the privileged morphology channel. The second lies in the decoder regression target, `CoptLearnedModelPPO.update` regresses the predicted model information against `obs_batch["predictedPrivilegedObs"]` at `copt_ppo.py:500`, whereas `CoptLearnedModelV2PPO.update` regresses it against `obs_batch["predictedMorphologyObs"]` at `copt_ppo.py:719`, so the V2 decoder is asked to reconstruct the morphology rather than the dynamic state.

Taken together the two changes convert the estimator from a privileged encoder into an inference module, the V2 latent must infer the morphology from proprioceptive history rather than read it from a privileged channel, and is supervised directly on that inference. This is the hybrid internal model premise applied to the co-optimisation setting, and it is therefore the variant that could in principle be deployed on hardware without privileged access. No document states this rationale, so it is recorded here as inference from the code rather than as the author's stated intent.

The variant cannot presently be selected. The guard at `scripts/rsl_rl/train.py:196` reads `if args_cli.policy_type in ("COPT", "COPT-LEARNED")`, and the branch that would assign the V2 class names sits at `train.py:225` inside that guarded block, so the condition `elif args_cli.policy_type == "COPT-LEARNED-2"` can never be true where it is evaluated. The mode is nonetheless exposed, `djinn` maps `start train copt-learned-2` to the task `Isaac-Limx-SF-Copt-Learned-Rough-v0` with `--policy-type COPT-LEARNED-2`, which bypasses the co-optimisation runner construction entirely and falls through to the plain `runner_cls` path, so the invocation will not produce a co-optimisation run and will most likely fail when the configured policy class is not found. The remedy is to add the third policy type to the tuple in the guard, which restores the branch without altering the behaviour of either existing mode.

Note also for the record that `play.py` handles the policy types HIMPPO, COPT, and COPT-LEARNED, and carries no branch for COPT-LEARNED-2, so evaluation of a checkpoint from that variant would need one.

## 11. The observation set cleanup and the deletion of the encoder decoder line (2026-09-10)

`../plans/../tron1-rl-isaaclab-cozum/plans/co_optimisation_cleanup.md` was implemented in full on this date and supersedes sections 5, 9 and 10 above wherever they conflict. The package now holds one actor-critic class, one algorithm class and one runner, and every network dimension is read from the runner configuration rather than from a name written into a module.

`CoptActorCritic` at `modules/copt_actor_critic.py:37` is rewritten and is the only class in that file. It requires two observation sets beyond `policy` and `critic`, `encoderIn` naming the environment groups the estimator reads and `gtEncoderOut` naming the groups it regresses against, whose total width sets the estimator output width. Both are asserted flat, which is why the observation history is now flattened by the manager rather than by the module. The estimator output is presented to the inherited machinery as one further actor observation under the reserved key `encoderOut`, appended to the module's own copy of `obs_groups["policy"]` inside the constructor and written into a shallow copy of the observation before each forward pass. It is appended rather than configured because `resolve_obs_groups` validates every configured set against the environment's groups and would reject a name the environment does not supply (`/ws/rsl_rl/rsl_rl/utils/utils.py:269-275`). The consequence worth knowing is that the estimator output is now normalised together with the rest of the actor input, where before it was concatenated after normalisation and so was never normalised at all, and that `update_normalization` is overridden to inject it, without which the run aborts on its first step.

`CoptPPO.update` reads its regression target through `self.policy.get_estimator_target(obs_batch)` at `algorithms/copt_ppo.py:253-256`, so a change of target is a change of `obs_groups["gtEncoderOut"]` and of nothing else.

Four classes recorded in sections 9 and 10 above no longer exist, being `CoptLearnedModelActorCritic`, `CoptLearnedModelV2ActorCritic`, `CoptLearnedModelPPO` and `CoptLearnedModelV2PPO`, together with the `COPT-LEARNED` and `COPT-LEARNED-2` policy types, the `decoder_cfg` branch in the runner, the two learned model runner configurations, and the five task registrations that served them. The defect section 10 registers, that the V2 branch was unreachable, is therefore closed by deletion rather than by the remedy it proposed. `CoptEstimator` at `modules/copt_estimator.py` is retained, unreferenced, as the record of the formulation, and `DecoderCfg` with it.

The environment configuration is merged. `ObservationsCfg` in `environments/.../cfg/SF/limx_base_env_cfg.py` now serves both `SFEnvCfg` and `SFCoptEnvCfg`, the co-optimisation groups defaulting to `None`, which the observation manager skips at `observation_manager.py:496`, and being switched on by `SFCoptEnvCfg.__post_init__`. `CoptObservationsCfg` is gone on the SoleFoot side and remains on the quadruped side, whose classes were migrated but not merged. Three group renames apply to both robots, `predictedPrivilegedObs` to `privilegedDynamicsObs`, `obsHistory` to `historyObs` with flattening, and `predictedMorphologyObs` deleted outright, the last on the finding that it was numerically identical to `morphologyObs`, `enable_corruption` having effect only on terms that declare a noise model and none of its three doing so.

Two facts a later reader will want and cannot get from the code. The first is that the estimator input is permuted relative to every run predating this change, the manager flattening each history term before concatenating (`observation_manager.py:424` and `:433`) where the module concatenated before flattening, so the same numbers arrive in a different order. For a fresh run this relabels the columns of a randomly initialised first layer and is immaterial, and for a checkpoint it is a silent corruption, which is why no checkpoint written before 2026-09-10 may be loaded into the current classes. The second is that seven task identifiers ceased to exist on this date, `Isaac-Limx-SF-Copt-{Flat,Rough,Rough-Play}-v0`, the four `Isaac-Limx-SF-Copt-Learned-*-v0`, and `Isaac-Quadruped-Copt-Learned-Rough-v0`, replaced by `Isaac-Limx-SF-Copt-MoRAL-{Flat,Rough,Rough-Play}-v0`. A log directory or a dashboard naming one of the retired identifiers refers to a run that cannot be reproduced from the current tree.

Three of the four planned experiments are written but unregistered, being `SFCoptMorphologyFromDynamicsRunnerCfg`, `SFCoptDynamicsFromMorphologyRunnerCfg` and `SFCoptMorphologyAndVelocityRunnerCfg` in `agents/limx_rsl_rl_ppo_cfg.py`. Registering one is a `gym.register` call and requires no other change.

The runtime validation is outstanding. Nothing here has been run inside Isaac Sim, the implementing session having no simulator, so the claim that the plain SoleFoot task is unaffected rests on a term register comparison against `git show HEAD` rather than on a launch. That comparison established that the policy and critic groups carry the same terms in the same order with the same post initialisation as before the merge, which is strong evidence and not proof.

## 12. Two co-optimisation architectures, the five pass evaluation and the smoothed width gate (2026-10-23)

[tron1-rl-isaaclab-cozum/plans/copt_improvement.md](../tron1-rl-isaaclab-cozum/plans/copt_improvement.md) was applied on 2026-10-23. The estimator class of section 11 is renamed `CoptMorALActorCritic` and selected by `--policy-type COPT-MORAL`, and a new `CoptActorCritic`, selected by `--policy-type COPT`, feeds `morphologyObs` to the actor as one more policy group and has no estimator (`co_optimisation/co_optimisation/modules/copt_actor_critic.py`). Its `act` returns `(actions, None)`, and `CoptPPO` then adds a zero estimator loss, so `Loss/model_estimation_loss` reads zero under it. Both classes share the module level `report_nan`. The biped configurations are `SFCoptRunnerCfg` (experiment `copt_direct`) and `SFCoptMorALRunnerCfg`, formerly `SFCoptMorphologyRunnerCfg` (experiment `copt_moral`), and the quadruped's are `PFQuadrupedCoptPPORunnerCfg` (experiment `quadruped_copt_direct`) and `PFQuadrupedCoptMorALPPORunnerCfg` (experiment `quadruped_copt`). The task ids `Isaac-Limx-SF-Copt-{Flat,Rough,Rough-Play}-v0` and `Isaac-Quadruped-Copt-{Flat,Rough,Rough-Play}-v0` serve the direct architecture and the `Copt-MoRAL` ids the estimator, so a quadruped run started before the date resumes through `Isaac-Quadruped-Copt-MoRAL-*` with `COPT-MORAL`. `djinn` gains the modes `copt-moral` and `quadruped-copt-moral`, and `copt` and `quadruped-copt` launch the direct architecture. `play.py` now takes the design family from the task id rather than fixing the biped.

The controlled evaluation now makes `R ceil(C / m)` passes, every design meeting every terrain cell in every generation, holds each kernel that `reduce_tracking_rewards_std` narrows at its configured width, and can record a per step trace with `eval_save_trace` (`co_optimisation/co_optimisation/runners/copt_on_policy_runner.py`, `_evaluate_population`), the analysis being `scripts/analysis/eval_reliability.py`. The details and the smoke results are in `/ws/context/cmaes.md` section 13.

`co_optimisation` is installed as a copy, so a launch of `train.py` outside `djinn` needs `pip install --no-deps --no-build-isolation /workspace/isaaclab/biped/co_optimisation` first, whereas `djinn start train` reinstalls it from the mounted tree at every launch. A run started before the change keeps the copy it loaded.

## 13. The servo gains of a co-optimised design, and a randomisation that never applied (2026-10-27)

Established while writing `tron1-rl-isaaclab-cozum/plans/w_eta_optimisation.md`. Three facts are recorded here so that later sessions need not rediscover them.

The servo gains of every co-optimisation run to date are the catalogue's. The design logs of the eight runs that carry them, `copt_moral` and `quadruped_copt` from 2026-10-22 to 2026-10-26, record only the four length and pose keys, CMA-ES calls `_actuator_params(spec)` without its parameters (`tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/runners/usd_generator.py:983`, `:1050`, `:1224`), and no run used `--design_search random`, the one path that applies the eight `*_stiffness_scale` and `*_damping_scale` keys (`usd_generator.py:824`).

The startup gain randomisation of the biped's co-optimisation task has never taken effect. `randomize_actuator_gains` writes `actuator.stiffness` and `actuator.damping` at startup (`IsaacLab/source/isaaclab/isaaclab/envs/mdp/events.py:632-647`), and `apply_actuator_params` overwrites both rows with the catalogue's values at the first generation (`co_optimisation/co_optimisation/utils/respawn.py:246-310`), so the ranges dumped at `params/env.yaml:1423-1580` of `copt_moral/2026-10-26_04-55-55` describe a randomisation the run did not experience. The defect is left standing.

The swing inertia of a joint varies strongly with the distal pose. On generation 8, individual 0, of `copt_moral/2026-10-26_04-55-55`, the link inertia of the biped's abduction falls from 0.8265 kg m² at the nominal pose to 0.0359 at the extremes of its distal joints, and the hip's from 0.8636 to 0.2555, while the quadruped's hip and thigh fall to about half. A pure NumPy composite over the emitted MJCF reproduces MuJoCo's `mj_fullM` diagonal to 2.4e-14 relative, MuJoCo being absent from the Isaac Sim interpreter, see `tron1-rl-isaaclab-cozum/context/artefacts/w_eta_optimisation-2026-10-27/`.

Addition of 2026-10-27, later the same day. The startup gain randomisation recorded above as left standing is to be repaired by section 3.6 of `tron1-rl-isaaclab-cozum/plans/w_eta_optimisation.md`, at the user's direction, behind a runner switch `gain_randomisation` that defaults to the behaviour described above. Under the largest draw of the configured scales, the biped abduction's catalogue gains leave the explicit servo's stable region at its most folded pose, $b$ = 2.170 and $a + 2b$ = 4.38 against the limits 2 and 4. Every other group of both robots stays inside it.

Correction of 2026-10-29. The inertia figures above were taken on a grid of each distal joint's two limits and zero, which misses interior minima. A sweep by `tron1-rl-isaaclab-cozum/scripts/analysis/inertia_analysis.py` over the same document gives the biped abduction's minimum locked inertia as 0.0121 kg m² with the catalogue armature, at a hip angle of $-0.995$ rad, against the 0.0359 link inertia plus 0.0056 armature recorded above, the locked inertia being a second order trigonometric polynomial in each distal angle and so able to reach its minimum inside the range. The paragraph's single joint view is also incomplete. The explicit servos act on one articulated body, and the inertia a joint presents to them in the fast modes is set by the hinge block $W$ of the inverse mass matrix of the floating robot, the biped knee's free inertia $1/W_{jj}$ being 0.0358 against its locked 0.265. Counting that coupling, the biped's catalogue gains are outside the explicit servo's stable region at 46 per cent of uniformly random poses, its abduction damping of 13.5 above all, and a MuJoCo integration at the worst pose diverges within ten steps, so the addition below, which found only the abduction's largest randomised draw unstable, understates the defect. It has not yet been observed in Isaac Lab, where the effort limits would bound it to chatter. The quadruped's catalogue gains are stable at every pose tested. The plan's sections 3.2, 3.3.7 and 3.3.8 give the derivation, and the evidence is in `tron1-rl-isaaclab-cozum/context/artefacts/w_eta_optimisation-2026-10-27/`.

## 14. Replaying the best searched design, `djinn start play-copt` (2026-10-28)

A COPT checkpoint replayed through `djinn start play` has never carried a searched design. `play.py` constructs a `CoptOnPolicyRunner` over a throwaway `CMAESDesignGenerator` and never calls `learn` (`tron1-rl-isaaclab-cozum/scripts/rsl_rl/play.py:1269-1314` as of this date), and only `learn` spawns a population (`co_optimisation/co_optimisation/runners/copt_on_policy_runner.py:252-274`), the checkpointed population stashed by `load` being left unused (`copt_on_policy_runner.py:235-237`). That path is left exactly as it was, and the defect stands in it for any caller that wishes to opt in deliberately.

The opt-in replay is the flag `--copt_best_design` (`play.py:59`), driven by `djinn start play-copt` (`/ws/djinn:291`). Its helper `_best_design` (`play.py:334`) reads the iteration from the checkpoint name, takes the `cmaes_history.csv` row of nearest `iteration`, ties going to the earlier row, and returns its `best/*` columns, the fittest individual of the evaluated generation (`copt_on_policy_runner.py:1024-1029`). A local `FixedDesignGenerator` (`play.py:312`) emits that design as a population of one, mirroring `CMAESDesignGenerator._generate_individual` including its call of `_actuator_params` without parameters, and takes the run's `shank_foot_gap` from `params/copt_agent.yaml`. The design is applied through `_reload_morphology` (`play.py:1327`), the runner's own generation zero sequence of respawn, nominal pose, reset and actuator parameters. Output goes to `<run>/best_design/model_<n>/` with a `design.json` naming the row (`play.py:1216`, `:1381`), so that it never collides with a plain replay. The shared `co_optimisation` package was not edited. Before the replay, and at the user's request of the same day, the `djinn` arm runs `scripts/analysis/cmaes_analysis.py` over the run directory, regenerating every CMA-ES figure in `designs/plots/` and `designs/cmaes_checkpoint_summary.csv` from the checkpoints, and reports a failure of the analysis without blocking the replay.

Tested on the host against `quadruped_copt/2026-10-23_10-36-49`. Checkpoint 16000 selects history iteration 15999, generation 39, with thigh and shank scales 0.7572 and 0.7501 and thigh and knee bend offsets of -0.0821 and -0.2421 rad. Checkpoint 8199, equidistant from 7999 and 8399, selects 7999. A checkpoint earlier than the first CMA-ES generation, 6000 for this run, selects the first history row at 6399, a design the policy of that checkpoint had not yet met, so such a replay is not an evaluation of the search. The replay inside the simulator has not yet been exercised.

## 15. CMA-ES termination, the fine-tune on the distribution mean and `CMAESCfg` (2026-10-28)

Applied from `tron1-rl-isaaclab-cozum/plans/copt_training_refinement.md`. `CMAESDesignGenerator` takes `tolx`, `tolfun` and `tolfunhist` as optional constructor arguments, passed to pycma only when set, and `final_population`, whose value `"mean"` makes a terminated search return the distribution mean in every slot, emitted and converted once (`co_optimisation/co_optimisation/runners/usd_generator.py:998`). The runner reads `finetune_iterations` from the `copt` block, sets `_finetuning` and `_finetune_stop_it` at the boundary where the generator reports `_terminated`, stops evaluating and swapping, and ends `learn` after the last fine-tune iteration (`co_optimisation/co_optimisation/runners/copt_on_policy_runner.py:446`). It always saves at `(it + 1) % save_interval == 0` before that iteration's evaluation and swap and writes `design_parameters_<it>.csv` of the population on the scene at the same point (`:417`), so that the checkpoint, the design file and the history row of one index describe one population, and a resume repeats one iteration of training rather than a CMA-ES generation. `_evaluate_population` runs inside `_video_paused` (`:859`), which pauses `PausableRecordVideo` (`scripts/rsl_rl/highest_terrain_camera_wrapper.py:61`). `log_optimised_designs` heads its record with `optimised_design()` and writes `designs/optimised/final_design.csv` (`copt_on_policy_runner.py:1111`, `:1213`), read by `play-copt` for a checkpoint of the fine-tune. Every co-optimisation setting is held by `CMAESCfg` and its robot subclasses (`co_optimisation/co_optimisation/config/cmaes_cfg.py:16`, `:90`, `:100`), dumped to `params/cmaes.yaml` and `params/cmaes.pkl` and restored on resume by `_cmaes_cfg` (`scripts/rsl_rl/train.py:133`). A run begun before `params/cmaes.pkl` existed resumes with its robot's configuration less the tolerances and the fine-tune, through `without_termination`, a deep copy with four fields assigned rather than the `configclass` replace helper. `CatCMAESDesignGenerator` still never terminates, and `train.py` refuses the tolerances and the fine-tune for it. The container smoke test is outstanding.

## 16. The quadruped regression of run `quadruped_copt/2026-10-30_04-50-31`, traced to a design range whose midpoint is not the donor (2026-10-30)

Three runs of `Isaac-Quadruped-Copt` were compared against the reference `quadruped_copt/2026-10-26_04-55-55`, here A, namely `2026-10-28_10-31-24`, here B, `2026-10-30_04-50-31`, here C, and the short control `2026-10-28_10-07-37`, here D, which ran 37 iterations. The dumped `params/env.yaml` is byte identical across all four, and `params/agent.yaml` differs only in `save_interval`, 1000 in A and 400 elsewhere, and in the seed, which is 24 in A, C and D but 21 in B. The environment, the reward, the curriculum and the PPO settings are therefore not the cause.

The 2026-10-28 code changes of section 15 preserve behaviour. D carries that code and A's design configuration under seed 24, and it reproduces A bit for bit at iterations 0 and 1, a mean reward of 0.041516 and then -37.647, and a value loss of 6.0278 and then 31.698. Thereafter it drifts only by GPU non-determinism, its episode length at iteration 36 being 409.4 against A's 409.8. Exact reproduction of A beyond the first iterations is therefore unattainable even under seed 24, and the reasonable target is A's statistics rather than its curves.

C departs from A at iteration 0, a mean reward of -0.1905 against 0.0415, and by iteration 36 its episode length is 166 against 410. Over iterations 200 to 400 its mean reward is 21 against A's 251, its planar velocity error 1.06 against 0.15 m/s, and its value loss carries a spike of 2.5e7 at iteration 295. It recovers only partly by iteration 1090, a mean reward of 215 against 276 and a base contact termination rate of 0.047 against 0.011. Its training video at environment step 10000, iteration 400, shows visibly longer and more splayed legs than A's at the same step.

The cause is a hand edit to `co_optimisation/co_optimisation/config/cmaes_cfg.py` of 2026-10-30 04:49, one minute before C launched and recorded in no session transcript. It gave `QuadrupedCMAESCfg` the ranges 0.35 to 2.00 for both length scales and -0.5 to 0.5 for both bend offsets (`cmaes_cfg.py:108-113`), against 0.75 to 1.25, -0.10 to 0.10 and -0.25 to 0.25 inherited by A and B (`cmaes_cfg.py:38-43`), and lowered `ea_late_start` from 6000 to 2500 (`cmaes_cfg.py:35`), alongside the tolerances 0.035 and 0.15 in place of 0.05 and 0.3. The random phase prior of `GrowingDesignDistCMAESDesignGenerator` widens about the arithmetic midpoint of each range rather than about the donor (`co_optimisation/co_optimisation/runners/usd_generator.py:710`), so the old symmetric ranges centred it on the donor, scale 1.0 and offset 0, while the new scale range centres it on 1.175. Its width grows as `0.95 * generation / (n - 0.1) + 0.05` of the full range (`usd_generator.py:1089`), with `n = int(ea_late_start / ea_update_interval)` (`scripts/rsl_rl/train.py:286`), which falls from 15 to 6. The recorded populations confirm both effects. A trained its first generations on scales of 0.972 to 1.028 with a standard deviation of 0.015, whereas C trained its first generation on 1.134 to 1.216 and its second on 1.003 to 1.346 with a standard deviation of 0.09, so the policy meets an 18 percent longer leg from iteration 0 and a spread six times wider by iteration 800.

B is not a same seed repetition of A, and before iteration 6000 its design schedule is identical to A's, the prior seeding each individual from `generation * 10000 + idx` alone (`usd_generator.py:1084`). Its file labels lag A's by one generation only because section 15 moved `design_parameters_<it>.csv` before the swap. Its weaker gait, a `feet_air_time` term of 0.03 to 0.08 against A's 0.16 to 0.21, and its collapse between iterations 3200 and 4800 are therefore attributable to seed 21, not to any code or configuration change.

The defect left standing is that the random phase prior is centred on the midpoint of the box rather than on the donor, so that any asymmetric range silently moves the design the policy first learns on. CMA-ES inherits the same centre, its initial mean being 0.5 in the unit box in both `CMAESDesignGenerator` and `CatCMAESDesignGenerator` (`usd_generator.py:925`, `:1164`).

Outcome of 2026-10-30, applied at the user's direction as the single behaviour, with no option retained for the midpoint. The defect recorded in the paragraph above is repaired rather than left standing. `DesignGeneratorBase._initial_value` names the initial design of the baseline MJCF, 1.0 for a scale and 0.0 for an offset (`tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/runners/usd_generator.py:713`), and the constructor refuses a range that excludes it (`:606-611`). `_sample_parameter_v2` shrinks the box towards that point rather than towards the midpoint, so each side covers the same fraction of its own distance from the initial design and an asymmetric box reaches both bounds together at the end of the random phase (`:717-731`). For the quadruped's 0.35 to 2.00 the first generation spans 0.9675 to 1.05. `_initial_mean` places the CMA-ES mean of both `CMAESDesignGenerator` and `CatCMAESDesignGenerator` at the same point in the unit box (`:943`), about 0.394 for that range, keeping 0.5 for a zero-width range, which pins its parameter wherever the mean sits. Every symmetric range samples and starts exactly as before, which a new test asserts against the old formula, so no biped run and no quadruped run under the old ranges is affected. A resumed run keeps its pickled CMA-ES mean but regenerates its random phase, so resuming C before its late start would continue on the centred box. Nine tests were added to `co_optimisation/tests/design_generator_test.py`, and the suite passes in full, 75 tests, on the host with `pytest` and `cmaes` 0.13.1 installed under `/ws/scratch/pylib_test`. No training run has yet been launched under the change.

## 17. The actuator names and indices of the best design in `cmaes_history.csv` (2026-11-16)

The history of `copt_moral/2026-11-12_06-55-42` carries the numeric `best/<group>_actuator_*` columns alone, with no catalogue name, no `pick/<group>` and no `pick_index/<group>`, because the run was launched at 2026-11-12 07:00 and the code that writes them was edited afterwards, `copt_on_policy_runner.py` at 2026-11-13 04:52 and `usd_generator.py` at 2026-11-13 05:09. Neither exists at `HEAD`, where `_pick_statistics` is absent, so the names and picks are present in the uncommitted working tree alone (`tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/runners/copt_on_policy_runner.py:1094-1099`, `usd_generator.py:1476-1483`). The run's `git/` directory is empty, so the code it executed cannot be read back from the run.

The names of that run are recoverable, each `designs/cmaes_generation_NNNN.csv` listing the catalogue name of every individual in `abad`, `hip`, `knee` and `ankle` beside its `fitness`. The individual of greatest fitness reproduces `fitness_max` of the history row and the `best/<group>_actuator_peak_torque` and `_peak_speed` of every joint in all 35 generations, 15 to 49, so the join is exact. Generations 0 to 14 have neither a history row nor a table, the random phase ending at iteration 6000. The result is the table of the 2026-11-16 session, in which the abduction held TRON1-ABAD except in generations 33 to 39 where it held TMotor-AK10-9, the hip and knee held TRON1-HIP and TRON1-KNEE throughout, and the ankle moved from TMotor-AK80-9 through TRON1-ANKLE, Unitree-A1 and TRON1-ANKLE to MIT-Cheetah-3 from generation 20.

No stable identifier of an actuator exists in the code. The catalogue's `index` field is documented as not read by the loader (`design_generator/biped/catalogs/actuators.json:6`), the loader resolves actuators by name because positions shift whenever the file is edited (`design_generator/common/actuator_catalog.py:674-677`), and the four TRON1 entries carry no `index` at all (`actuators.json:287`). The only integer the search itself uses is the position in `cat_names`, the shelf of simulation complete entries in catalogue order (`usd_generator.py:1286-1297`), which `pick_index/<group>` reports for the mode of the categorical distribution (`usd_generator.py:1482`). That is the mode of the distribution, not the fittest individual, and the two differ whenever the best sample is not the most probable entry.

Two changes were made on 2026-11-16, both additive. The runner records `best/<group>_actuator_index`, the position of the fittest individual's actuator in `cat_names`, only where the generator has that attribute, so a non categorical generator adds no column (`copt_on_policy_runner.py:1100-1108`). The existing skip of actuator columns keeps it out of TensorBoard. The index resolves against `cat_names` of `design_generator.get_state()` in any checkpoint (`usd_generator.py:1385`), and the name column is the stable key, since the shelf order follows the catalogue file. The second change repairs a defect the name columns introduced. `_best_design` converted every `best/` column with `float`, which raises on a name such as TRON1-ABAD and would have broken `djinn start play-copt` for any run written by the new runner, and it now takes the numeric columns alone (`scripts/rsl_rl/play.py:304`). On every earlier history all `best/` columns are numeric, so its result there is unchanged, which was checked against the history of the 2026-11-12 run. The other readers of the history select columns by searched parameter name (`scripts/analysis/cmaes_analysis.py:287`) and are unaffected. No run has yet been launched with the runner change.

Correction of 2026-11-16, later the same day, superseding the fourth and fifth paragraphs above, which took the position in `cat_names` as the only usable integer and logged it. The user directed that the catalogue's own index be logged and no index internal to the code, so the shelf position was removed outright and the catalogue index replaced it, the file being the reference a logged number is read back against. `CatalogActuator` gained an optional field `index` (`design_generator/common/actuator_catalog.py:530`), which the loader reads from the entry's `"index"` and leaves `None` where the entry states none (`:644`). `ACTUATOR_SPECS` gained `"index"` (`usd_generator.py:460`), so every design record carries `<group>_actuator_index` beside the name, in the per generation tables, `design_parameters_<it>.csv` and `final_design.csv`. `pick_index/<group>` now reports the catalogue index of the distribution's mode and omits a group whose entry states none (`usd_generator.py:1476-1491`), and the runner logs `best/<group>_actuator_index` from the fittest individual's record, again omitting a group with none (`copt_on_policy_runner.py:1100-1106`). The shelf position was never written to a run, the earlier block having been uncommitted and unrun, so no logged value changes meaning.

The four TRON1 entries, which carried no index, were given 17 to 20 in the order of the file, TRON1-ABAD 17, TRON1-HIP 18, TRON1-KNEE 19 and TRON1-ANKLE 20 (`design_generator/biped/catalogs/actuators.json:287`, `:347`), so that the combined indices 0 to 20 of `motors.json` and `actuators.json` are unique and complete. They are appended and not ranked by torque density. Ranking would have placed TRON1-HIP and TRON1-ANKLE between ANYdrive-3 and TMotor-AK80-9 and TRON1-KNEE and TRON1-ABAD between TMotor-AK10-9 and MIT-Cheetah-3, renumbering every actuator from TMotor-AK80-9 upward, and the file order, which fixes the categorical encoding and so every seeded search, would have had to stay as it was while its indices diverged from it. The README of the catalogue and the schema strings of the JSON, which stated that the loader never reads the index and directed a full re-ranking after every edit, were rewritten to say that the index is read and logged and must not be reassigned once a run has logged it (`design_generator/biped/catalogs/README.md`). The quadruped catalogue states no index, so its records carry an empty `<group>_actuator_index` column and its history no index column, which was asserted for both families by the amended test (`co_optimisation/tests/design_filter_test.py:267-270`). The three suites `design_filter_test.py`, `design_generator_test.py` and `catalog_fill_test.py` pass, 110 tests with 10 skipped, 8 of them for the unset `ORIGINAL_USD_GENERATOR`. No training run has yet been launched under the change, and the 2026-11-12 run's names and indices remain recoverable from its per generation tables joined against the catalogue.

On 2026-11-16 the runner also writes the actuator progression to TensorBoard, one markdown pipe table per optimised group under the tag `CMAES/actuators/<group>`, in the TEXT tab (`copt_on_policy_runner.py`, `_actuator_table` and its call in `log_design_update`). Each generation writes the whole history up to that generation at the step of its iteration, so the slider steps through the table as it stood then and the last step holds the full progression. A row carries the generation, the iteration, the catalogue name and index, the peak torque in N m, the peak speed in rad/s, the mass in kg and the radius and length in mm, the radius being half the catalogue diameter, all of the fittest individual of that generation. The table is rebuilt from `_cmaes_history`, which is checkpointed, so it is correct after a resume and adds no state. A record without a name, from before the actuator logging, is skipped, and a value a record lacks renders as a dash. The groups are `family.groups`, the groups the categorical search optimises. Only TensorBoard output is added, no CSV or scalar changes. The renderer was checked on the per generation tables of `copt_moral/2026-11-12_06-55-42` joined with the catalogue, every row having the header's cell count, and it has not yet been seen in TensorBoard, which needs a container run.

On 2026-11-16 the CMAES TensorBoard record was re-validated against the last run that reached CMA-ES, `copt_moral/2026-11-12_06-55-42`, which predates the fix of 2026-11-13. Of its 686 `cmaes/` tags, 4515 history-backed values and 17940 population statistics matched `cmaes_history.csv` and `design_parameters_<it>.csv` with no mismatch. Its 195 constant tags were 88 base robot scalars, 51 best actuator specifications and 54 population statistics of unchanging columns, the first two kinds having been removed by the fix, and a replay of the present `_log_population` over its design tables gave 81 tags with 13 constants, all fixed design fields. The population tags first appear at iteration 399 and the generation level tags at 6399, since `log_design_update` runs only after `ea_late_start` (`copt_on_policy_runner.py`, `_update_morphology`), so a run that has not trained that far shows no CMAES scalars. The runs `2026-11-16_05-52-31` and `2026-11-16_06-11-46` carry event files of 877 bytes, no scalar, the first with no live process and the second still spawning at 06:17, so neither tests the fixed logging. The realised trunk width, which now follows the abduction pick, is not a column of the design record.

On 2026-11-23 the comparison of the retained quadruped runs established that `quadruped_copt/2026-11-20_05-23-07` was itself a resumed run, its `params/agent.yaml` carrying `resume: true` and `load_run: logs/rsl_rl/quadruped_copt/2026-11-19_07-34-38/`, and that its `env.yaml` differs from `2026-10-26_04-55-55` in exactly four lines, the `velocity_limit_sim` of the three actuator groups and the weights of `pen_flat_orientation` (-1.0 against -3.0) and `pen_undesired_contacts` (-2.5 against -5.0), the latter two having been raised by commit `0343de5` of 2026-11-18. The weights were restored in `RewardsCfg` of `environments/environments/tasks/locomotion/cfg/quadruped/base_env_cfg.py`, and the `velocity_limit_sim` difference remains because it is an uncommitted edit that the actuator search overwrites at every respawn. The weights only `--init_checkpoint_path` flag and the `init` mode of `djinn start train` are described in section 14 of `CO_OPTIMISATION.md`.

## 18. The actuator observation, its scale and its route, and three silent changes in the runs of 2026-11-24 (2026-11-25)

The facts below were established by `/ws/plans/copt_improvement.md` from runs `copt_moral/2026-11-24_07-56-38` and `quadruped_copt/2026-11-24_07-35-34`, the evidence preserved at `artefacts/copt_moral-2026-11-24_07-56-38/` with the script `scripts/report.py` that reproduces it.

The `actuatorObs` group carries effort limits in N m, velocity limits in rad/s and housing mass, radius and length in SI units, unscaled (`environments/environments/tasks/locomotion/mdp/observations.py:101-126`), and the co-optimisation agents use no observation normaliser, so at the donor's picks the group's values sum to 665 for either robot beside proprioceptive inputs of order one. Its columns in the actor's first layer remain at their initial norm while generation 0 samples the donor alone, contribute a pre-activation of median 0.75 to 2.5 and 95th percentile 5 to 8 to every unit, against learned biases of 0.02, and hold 23 per cent of the quadruped's first layer units and 6 per cent of the biped's in the flat region of the ELU at iteration 399. The committed agent classes give the group to the MoRAL actor and keep it out of the estimator target (`environments/environments/tasks/locomotion/agents/quadruped_rsl_rl_ppo_cfg.py:119-128`, `limx_rsl_rl_ppo_cfg.py:202-210`), the opposite of the route `plans/quadruped_copt_improvement2.md` section 6.4 specified, and the quadruped class's docstring still describes the planned route. The empirical normaliser divides by the running standard deviation plus 0.01 (`/ws/rsl_rl/rsl_rl/networks/normalization.py:45`), so it would multiply an input constant through generation 0 by about a hundred at the first non-donor pick and is not a safe remedy for this group.

Three changes reached these runs without record in the documents that introduced them. The committed `BipedALLCMAESCfg` searched scales of 0.5 to 1.5 and bends of ±0.5 rad, double the box of every earlier biped run (`co_optimisation/co_optimisation/config/cmaes_cfg.py:145-150` at commit `de13eca`), the working tree of 2026-11-25 narrowing both robots' boxes to 0.65 to 1.35 and ±0.25 and ±0.35 rad uncommitted. Commit `5c82795`, described as a quadruped fix, sets `velocity_limit_sim` to 1.2 times the velocity limit of every pick of every family (`co_optimisation/co_optimisation/runners/usd_generator.py:515`, `:928`), so the biped's knee is capped at 16.8 rad/s and its hip and ankle at 24 rad/s for the first time. And run `quadruped_copt/2026-11-23_10-24-16` was initialised from a trained policy, its policy noise being 0.18 at iteration 0 against a configured initial 1.0, although its `agent.yaml` records `resume: false` and no checkpoint, so it is not a from-scratch reference.

TensorBoard keeps 1000 randomly sampled points per scalar tag by default (`tensorboard/backend/event_processing/data_ingester.py:42` of the scratch install), so a run of ten thousand iterations is drawn at one point in ten and a swap's onset can appear up to about ten iterations early, as the biped's swap at 400 appeared at 389. The runner randomises every episode counter at a swap (`co_optimisation/co_optimisation/runners/copt_on_policy_runner.py:502`), so the first iteration after any swap logs episodes of at most 25 steps in every run, and a collapse is read from the second and later iterations.

Correction of 2026-11-25, later the same day. The remedy that the first version of `/ws/plans/copt_improvement.md` proposed, the actuator expressed as the logarithm of its ratio to the donor's, conflicts with the user's decision of 2026-11-24, recorded in `plans/quadruped_copt_improvement2.md` section 6.4, that the actuator be observed in absolute units so that one policy runs across robots, and it was withdrawn at the user's review in favour of fixed unit scales on the absolute terms. The reasoning above that the empirical normaliser is unsafe stands. The user asked why the actuator inputs harmed training when the critic's unscaled forces and torques had not, and the answer established is that the learning rate schedule reads the actor's divergence alone (`co_optimisation/co_optimisation/algorithms/copt_ppo.py:203-215`), that the actor had received no input of raw magnitude beyond the estimator's body masses, which sum to 21.3 kg for the biped and 15.1 kg over the quadruped's twenty reported bodies, and that the critic's inputs vary at every step, its first layer columns growing to 1.7 to 4.1 times their initial norm while the actor's actuator columns stayed at theirs. The same day `CMAESCfg` gained `geometry_scale_start`, `pick_scale_start` and `pick_prior_baseline`, the initial scales of the random phase's geometry and actuator choice and of `CatCMAwM`'s initial categorical distribution, defaults 0.05, 0.05 and 0.5 reproducing every earlier run (`co_optimisation/co_optimisation/config/cmaes_cfg.py:54-71`, `co_optimisation/co_optimisation/runners/usd_generator.py:1099-1122`, `scripts/rsl_rl/train.py:368-370`), and at the user's direction `BipedALLCMAESCfg` sets `pick_scale_start` to 0.2 and `QuadrupedALLCMAESCfg` to 0.25 (`cmaes_cfg.py:182`, `:230`), so that generation 0 offers the biped 3, 3, 3 and 2 distinct actuators at the abduction, hip, knee and ankle and the quadruped 3 at each joint after the adequacy filter's speed test, the quadruped's `A1-ABAD` and `A1-HIP` being twins and `ANYdrive-3` and `Bota-Roboticer-50` being refused at the quadruped's knee and the biped's ankle.

Correction of 2026-11-25, later still. The user decided that the actuator inputs must not be absolute, superseding the decision of 2026-11-24 and the correction above, and directed a reference actuator named in the CMA-ES configuration and a log scale. `CMAESCfg.reference_actuators` (`co_optimisation/co_optimisation/config/cmaes_cfg.py:73`) names one per joint group, the baselines' TRON1 and A1 actuators in `BipedALLCMAESCfg` and `QuadrupedALLCMAESCfg` (`:192`, `:242`). `CMAESDesignGenerator._resolve_reference_actuators` (`co_optimisation/co_optimisation/runners/usd_generator.py:1223`) computes the reference's values through the same `sim_params()` and `_housing_params` path as a pick's, so a pick equal to its reference reads exactly zero, `_actuator_params` attaches them to every pick as `reference_<key>`, `apply_actuator_params` writes them per environment as record-only tensors (`co_optimisation/co_optimisation/utils/respawn.py`, `_REFERENCE_PREFIX`), and `mdp.robot_actuator_property` with `log_reference` returns the log ratio, a group without a reference reading zero. The group `actuatorRatioObs`, a subclass of `ActuatorCfg` in both environment configurations, is read by the four actuator search agents in the actor and the critic. The symmetry configuration mirrors its terms, which keep the names of `ActuatorCfg`, as a joint permutation with no sign change through the kind `joint_nosign` (`environments/environments/tasks/locomotion/mdp/symmetry/common.py:57-58`, `:222-225`), the quadruped's flipped `_hip_joint` joints included, verified on the repository's own `_frame_map`. A configuration pickled before the new fields existed resumes on the values every earlier run used (`scripts/rsl_rl/train.py:211-216`). The tests are `check_reference.py`, `torch_check.py`, `cfg_check2.py`, `ratio_ranges.py` and `mirror_check.py` in `artefacts/copt_moral-2026-11-24_07-56-38/scripts/`. No environment has yet been built with the group.

Addition of 2026-11-25, the catalogue entries at or above each baseline reference on the log effort scale, read for the descending actuator schedule the user directed (`/ws/plans/copt_improvement.md` section 7.4, planned). The biped's TRON1 actuators lie near the top of its fifteen entry shelf, so 4, 4, 2 and 8 entries lie at or above the reference at the abduction, hip, knee and ankle, of which 4, 4, 2 and 4 pass the adequacy filter's speed test. The quadruped's A1 actuators lie near the bottom of its fourteen entry shelf, so 11, 11 and 6 lie at or above at the abduction, hip and knee, of which 11, 10 and 4 pass, the abduction carrying no speed test. An entry above in effort is often below in speed or above in housing mass, `HEBI-X8-16` lying 0.48 above in effort and 1.39 below in speed at the quadruped's abduction and `Unitree-B1` 2.72 above in effort and 0.76 above in mass, and no filter test bounds mass. The script is `artefacts/copt_moral-2026-11-24_07-56-38/scripts/above_reference.py`.

Correction of 2026-11-25 to the addition above. Seeing the quadruped's starting set of 11 of 14 entries, the user replaced the schedule descending from every entry above the reference by a window of a few entries just above the reference widened both ways over time, the same formulation for both robots (`/ws/plans/copt_improvement.md` section 7.4, planned). Ranked over all entries, the three nearest ranks at or above the reference leave the biped's ankle and the quadruped's knee with one admissible actuator, since `ANYdrive-3` and `Bota-Roboticer-50` at the ankle and `HEBI-X8-16` and `ANYdrive-3` at the knee are refused by the speed test whatever the geometry. Ranked over admissible entries, with the quadruped's twins `A1-ABAD` and `A1-HIP` counted as one, the starting windows hold 3, 3, 2 and 3 actuators at the biped's abduction, hip, knee and ankle and 3 at each quadruped joint, all of the quadruped's lighter than its reference, and the window then admits at most one rank on each side per generation (`artefacts/copt_moral-2026-11-24_07-56-38/scripts/window_schedule.py`).

Addition of 2026-11-25, the window implemented. `pick_schedule` `"window_from_reference"` and `pick_start_count` are fields of `CMAESCfg`, set to the window and 3 in both actuator search classes, `FilterBase.admits_actuator` lets the generator rank only admissible actuators without learning a threshold, and `CatCMAESDesignGenerator._window_ranks`, `_window_support` and `_random_phase_picks` realise the window. The repository's generator and filter suites have failed to collect since commit `e85e44a`, whose import of `co_optimisation.utils.common` in `usd_generator.py` their stub of `co_optimisation.utils` does not provide, and `test_a_pick_does_not_change_the_baseline_gains_of_its_joint` had failed since commit `de13eca` added the housing keys. The latter now asserts the housing values, and run through `artefacts/copt_moral-2026-11-24_07-56-38/scripts/run_repo_tests.py`, which registers the missing module, both suites pass, the generator's at 154 tests.

## 19. The outcome of the biped actuator and leg geometry run `copt_moral/2026-11-19_07-34-34`, and the slides that present it (2026-11-25)

The run searched the four geometry coordinates of `BipedCMAESCfg` together with one actuator per joint from a shared catalogue of 15 entries, the strategy read from its checkpoints being `CatCMAwM` (`IsaacLab/logs/rsl_rl/copt_moral/2026-11-19_07-34-34/params/cmaes.yaml`, `cat_names` of `model_21999.pt`). It evaluated 3120 designs over generations 15 to 53, stopped on `tolx` at iteration 21599 and fine-tuned on the distribution mean until iteration 21999, about 45 hours after the first checkpoint (`designs/cmaes_history.csv`, `designs/optimised/final_design.csv`).

The final design keeps the thigh at 0.29 m against 0.30 m and shortens the shank from 0.35 m to 0.29 m, with bend offsets of 0.11, minus 0.24 and 0.13 rad at the hip pitch, knee and ankle, and it scored a fitness of 117.1 with a survival of 0.995 (`designs/optimised/final_design.csv`). Its actuators are `TMotor-AK10-9` at the abduction and hip, the donor's `TRON1-KNEE` at the knee and `MIT-Cheetah-3` at the ankle, which with the shorter shank lowers the robot mass from 21.33 kg to 18.83 kg (`designs/base_design.csv`). The knee choice settled within three generations, whereas the abduction left the donor at generation 26 and alternated between `TMotor-AK10-9` and `Bota-Roboticer-50` until generation 43, and the ankle from the donor through `Unitree-A1` to `MIT-Cheetah-3` as late as generation 49. The reward weights equal those of the leg length run `copt_moral/2026-10-26_04-55-55` save undesired contacts, at minus 2.0 against minus 0.5 (`params/env.yaml`).

The presentation `Policy-Design Co-Optimisation.pptx` carries these results in slides 28 to 41, slides 30 and 31 listing the biped and quadruped actuator catalogues from `design_generator/biped/catalogs/actuators.json` and `design_generator/quadruped/catalogs/actuators.json`. Its trend figures are written by `/ws/scratch/ppt_tables/actuator_slides.py`, which reuses the plotting functions of `tron1-rl-isaaclab-cozum/scripts/analysis/cmaes_analysis.py` and must run with the Isaac Lab python of the container, and the slides themselves by `/ws/scratch/ppt_tables/build_actuator_slides.py`, which rebuilds them from a backup of the deck taken before their insertion. The training video `videos/train/rl-video-step-540000.mp4` is iteration 21600, the first fine-tuning iteration, so every robot in it carries the final design.

## 20. Replaying the actuator picks and the base design, and the portrait comparison videos (2026-11-25)

`FixedDesignGenerator` built every replayed design through `_spec_from_parameters` without actuator picks, so `--copt_best_design` replayed a categorical search's geometry on the baseline's actuators, a robot the search never emitted (`co_optimisation/co_optimisation/runners/usd_generator.py:1072` before this date). The generator now takes an optional `picks`, None reproducing the old replay, and `play.py` passes them only under the new flag `--copt_actuator_picks`, reading them from the `<group>_actuator` columns that `_actuator_picks` collects into the replay's `design.json`. The defect therefore stands for any `play.py` caller that omits the flag, while `djinn start-copt play` now always passes it. A second flag, `--copt_baseline_design`, replays `designs/base_design.csv` through the same pathway into `baseline_design/model_<n>/`.

Four further optional flags of `play.py`, each off by default, serve the comparison videos. `--fixed_command` holds one velocity command as `scripts/rsl_rl/record_command.py` does and hides the command markers, `--flat_terrain` replaces the terrain by a plane, `--video_resolution` sets the viewer's resolution, and `--camera_eye` with `--camera_lookat` place the camera through `HeadingCameraWrapper` in `scripts/rsl_rl/highest_terrain_camera_wrapper.py`, in the frame of the robot's heading smoothed over one second, since Isaac Lab applies the viewer's eye as a world frame offset from the root (`IsaacLab/source/isaaclab/isaaclab/envs/ui/viewport_camera_controller.py:215-220`) and the reset randomises the heading. `djinn start-copt play` takes a ninth argument, `best`, the default, `baseline` or `compare`, the last recording both designs at 720 by 1280 from 0.75 m ahead at trunk level, at 0.6 m/s on a plane for 500 steps.

The container installs `co_optimisation` as a copy in site-packages rather than in editable form, so an edit reaches a running container only on the reinstall `djinn` performs at each launch. The videos of run `copt_moral/2026-11-19_07-34-34` were recorded with the source tree on `PYTHONPATH` instead, to leave the copy that the concurrent training run `copt_moral/2026-11-25_07-05-46` had installed untouched. Under checkpoint `model_21999.pt` both designs walked the 10 s without termination, the final design at a mean forward speed of 0.62 m/s and the base design at 0.59 m/s against the command of 0.6 m/s (`best_design/model_21999/data/42/dump.npy`, `baseline_design/model_21999/data/42/dump.npy`).

## 21. Replaying a run trained under another agent configuration or an earlier builder (2026-11-26)

Two defects of `play.py` stood against the replay of quadruped runs, both found by the C0 replays of `../tron1-rl-isaaclab-cozum/context/quadruped_copt_gait_improvement.md` section 8, and both are repaired by opt-in flags whose default reproduces the old replay. The first is that `play.py` builds its networks from the task's registered agent configuration, so a run that `train.py --design_search actuator_leg_geometry` trained under `PFQuadrupedCoptMorALALLPPORunnerCfg` failed to load, its actor's first layer expecting 756 inputs against the 696 the registered groups give, the difference being the 60 channels of `actuatorRatioObs`. The flag `--copt_run_obs_groups` reads `obs_groups` from the run's own `params/agent.pkl` before the networks are built, as `train.py` does on a resume. The second is that `FixedDesignGenerator` emits the replayed parameters through today's builder, which since the housing rules of 2026-11-16 is a different robot for an earlier run. For `quadruped_copt/2026-10-26_04-55-55` it brings the best design's front thighs into its trunk, so that every environment terminated on `base_contact` about every second step. The flag `--copt_design_xml` passes a document the run itself emitted under `copt_usds/` to the new `source_xml` argument of `FixedDesignGenerator`, which copies it in place of the builder's, the nominal pose and the design record still being derived from the parameters as at training (`tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/runners/usd_generator.py`, `tron1-rl-isaaclab-cozum/scripts/rsl_rl/play.py`). The defect left standing is the default of both, under which such runs still fail to load or replay on a robot they never saw, and `djinn start-copt play` passes neither flag. A run that predates `designs/base_design.csv` cannot take `--copt_baseline_design` without that file being written, which was done for `2026-10-26_04-55-55` with scales 1.0 and offsets 0.0.

## 22. What the thigh and knee bend offsets of the biped mean (2026-11-26)

Every rotation of the leg chain is about +y with `_rot_y(a, x, z) = (x cos a + z sin a, -x sin a + z cos a)`, so a link hanging down at a positive angle swings its lower end backward, the forward axis being the one along which `dx_target` puts the ankle ahead of the hip pitch axis (`tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/runners/usd_generator.py:266-268`). The donor's thigh hangs at `THIGH_BEND_DEG + 180 = +35.0` degrees and its shank at `SHANK_BEND_DEG = -40.0` degrees (`tron1-rl-isaaclab-cozum/design_generator/biped/constant_params.json:23-24`), so the knee stands 17.2 cm behind the hip and the ankle 5.3 cm ahead of it, the knee pointing backward with a fold of 75 degrees between the two links. `_biped_chain` composes the thigh as that angle plus `thigh_bend_offset` and the shank as `SHANK_BEND_DEG + thigh_bend_offset + knee_bend_offset`, so the knee offset changes the fold and the thigh offset turns the whole leg about the hip (`usd_generator.py:302-303`).

The two drawn parameters are not applied symmetrically. `solve_nominal_pose` applies the drawn knee offset as it is, then bisects for the hip angle that returns the ankle to `dx_target` ahead of the hip, and adds the drawn thigh offset to that solved angle as a lean, the ankle taking minus their sum so that the sole stays at the donor's tilt (`usd_generator.py:334-349`). The joint nominals are the negatives of the offsets, the pitch axes being (0, -1, 0) (`usd_generator.py:428-431`). A positive knee offset therefore unfolds the knee, a negative one folds it further, and the solver turns the thigh to keep the foot beneath the hip. A positive lean swings the foot behind the hip and a negative one ahead of it at an unchanged fold. On the donor's 0.30 m thigh and 0.35 m shank, computed on 2026-11-26 with `_spec_from_parameters` and `_biped_chain` at the corners of `BipedALLCMAESCfg`'s box:

| Lean | Knee offset | Fold, deg | Solved thigh offset, rad | Knee x, cm | Foot x, cm | Height, m |
|---|---|---|---|---|---|---|
| 0 | -0.35 | 95.1 | +0.187 | -21.5 | +1.4 | 0.730 |
| 0 | 0 | 75.0 | 0 | -17.2 | +1.4 | 0.804 |
| 0 | +0.35 | 54.9 | -0.187 | -12.3 | +1.4 | 0.863 |
| -0.25 | 0 | 75.0 | -0.250 | -10.6 | +14.3 | 0.778 |
| +0.25 | 0 | 75.0 | +0.250 | -22.8 | -11.8 | 0.798 |

The knee offset moves the standing height by about 6 cm either way over its range, while the lean moves the foot about 13 cm fore or aft of the hip at almost no cost in height, which `check_nominal_pose` tolerates up to the largest lean the box allows (`usd_generator.py:366-368`).

## 23. The cleanup of the co-optimisation logs, the actuator run kept, the gain run, and the slides that present them (2026-11-30)

At the user's direction the co-optimisation log tree was reduced on 2026-11-30 to the leg length runs of both robots, one biped actuator and leg geometry run, the biped actuator, gain and leg geometry run and the two runs then training, the full list of deletions being recorded under Removals in `artefacts/README.md`. Of the two completed biped actuator and leg geometry runs, `copt_moral/2026-11-19_07-34-34` and `2026-11-25_07-05-46`, the second was kept. Their dumped configurations differ in the class, `BipedCMAESCfg` against `BipedALLCMAESCfg`, the seed, 24 against 42, the environment count, 6400 against 4096, the population, 80 against 64, the start of the search, iteration 6000 against 7500, and the box, scales of 0.75 to 1.25 against 0.65 to 1.35 and bends of ±0.1 and ±0.25 rad against ±0.25 and ±0.35 rad. The second adds the window over the catalogue, the `ActuatorAdequacyFilter` and the observation group `actuatorRatioObs` in the policy and the critic, while the rewards of the two are identical (`artefacts/copt_moral-2026-11-19_07-34-34/params/`, `IsaacLab/logs/rsl_rl/copt_moral/2026-11-25_07-05-46/params/`). The kept run differs from the gain run `2026-11-26_07-40-23` only in the eight gain scales and the observation group `actuatorGainObs` (`params/cmaes.yaml`, `params/copt_agent.yaml`, `params/env.yaml` of both), which is why it was kept, the pair isolating the effect of the gain search.

Run `2026-11-25_07-05-46` evaluated 3392 designs over generations 19 to 71 with `CatCMAwM`, the class read from the pickled strategy of `model_29199.pt`, stopped on `tolfunhist` at iteration 28799 and fine-tuned on the distribution mean until iteration 29199, 61.4 hours by the wall clock of its TensorBoard log (`designs/cmaes_history.csv`, `designs/optimised/final_results.txt`). Its final design shortens the thigh from 0.30 m to 0.28 m and the shank from 0.35 m to 0.27 m with bend offsets of 0.087 and minus 0.307 rad at the hip pitch and knee. It keeps `TRON1-ABAD` and takes `ANYdrive-3` at the hip, `Unitree-B1` at the knee and `MIT-Cheetah-3` at the ankle, at a mass of 19.93 kg against 21.33 kg, and scored a fitness of 118.0 with a survival of 0.993 (`designs/optimised/final_results.txt`). Against the deleted run its fitness is higher by 0.9, its yaw rate error 0.219 against 0.263 and its final training reward 468.8 against 462.7, but each fitness is the return of that run's own policy, so the comparison is indicative rather than controlled.

Run `2026-11-26_07-40-23` evaluated 3200 designs over generations 19 to 68, also with `CatCMAwM`, stopped on `tolfunhist` at iteration 27599 and fine-tuned until iteration 27999, 79.8 hours by the wall clock. Its final design keeps the thigh at 0.30 m and shortens the shank to 0.27 m, takes `Bota-Roboticer-50` at the abduction with the hip, knee and ankle picks of the actuator run, and raises the stiffness of every joint, by factors of 1.31, 1.08, 1.42 and 1.50 at the abduction, hip, knee and ankle, the last at the upper bound of its range. The damping moves by factors of 1.12, 0.89, 0.87 and 1.05, and the design weighs 20.13 kg and scored a fitness of 119.4 with a survival of 0.996 (`designs/optimised/final_results.txt`, `designs/optimised/final_design.csv`).

The presentation `/ws/Policy-Design Co-Optimisation.pptx` carries the kept actuator run in slides 28 to 41, rewritten in place so that hand edits elsewhere in the deck survive, and the gain run in slides 42 to 57, sixteen duplicates of the actuator slides that add one trend slide per joint for its stiffness and damping scales and a table of the servo gains. Slide 32 keeps its reward table, the rewards of the three actuator runs being identical. Both sections are written by `/ws/scratch/ppt_tables/build_copt_slides.py` from the backup `Policy-Design Co-Optimisation.before-2026-11-30.pptx` beside it, and `actuator_slides.py` now crops the coordinate figure two rows at a time with a generation axis on every crop, writing `coordinate_<joint>_gain.png` for a run that searches gains. Figures, tables and the training video of the first fine-tuning iteration of each run are kept at `artefacts/copt_moral-2026-11-25_07-05-46/` and `artefacts/copt_moral-2026-11-26_07-40-23/`, and the two video slides carry a poster frame to be replaced by those videos.

Correction of 2026-11-30 to sections 19 and 20. The log directory of run `copt_moral/2026-11-19_07-34-34` was deleted on this date, so the paths those sections quote under it no longer resolve. Its configurations, design records, slide figures and tables, the training video `rl-video-step-540000.mp4` and the replay dumps and portrait videos of its final and base designs are kept at `artefacts/copt_moral-2026-11-19_07-34-34/`, under `params/`, `designs/`, `figures/`, `tables/`, `videos/` and `replays/`. Its checkpoints are gone, so the replays of section 20 cannot be recorded again, and the slides 28 to 41 that section 19 describes now present run `2026-11-25_07-05-46`.

## 24. The biped adequacy thresholds recalibrated for the widened box, and the gain window widened (2026-11-30)

On 2026-11-30 the user widened `BipedALLCMAESCfg.param_ranges` to scales of 0.5 to 1.5, a thigh lean of ±0.3 rad and a knee bend of ±0.5 rad, and `_GAIN_SCALE_RANGES` to 0.25 to 2.5 for stiffness and damping alike, so that CMA-ES does not push the geometry or the gains to the bounds of the window, run `copt_moral/2026-11-26_07-40-23` having ended with its ankle stiffness scale at 1.499 of an upper bound of 1.5 (section 23). The lean is capped at ±0.3 rad rather than ±0.5 because `check_nominal_pose` refuses wider leans as infeasible (`co_optimisation/co_optimisation/runners/usd_generator.py:977`). The comment that justified the lower damping ceiling of 1.25 was removed with it (`co_optimisation/co_optimisation/config/cmaes_cfg.py:216-217`).

The adequacy thresholds had been calibrated on a box of scales 0.75 to 1.25. To recalibrate them, 2000 designs were sampled uniformly over each of three boxes, the link length runs' box, the launch box of runs `copt_moral/2026-11-25_07-05-46`, `2026-11-26_07-40-23` and `2026-11-30_05-16-36`, scales of 0.65 to 1.35 and bends of ±0.25 and ±0.35 rad, and the widened box, once with the TRON1 actuators and once with picks drawn from the actuators the speed test admits, each emitted through the generator's own builder and scored through `StandingFilter` and `ActuatorAdequacyFilter` at `peak_factor` 2 (`artefacts/copt_moral-2026-11-25_07-05-46-filter-recalibration/scripts/sample.py`). The abduction and hip loads of the TRON1 actuators are 0.021 and 0.036 at every geometry, so their threshold of 0.10 is independent of the box. The knee load grows with the leg length and lean, correlating at +0.60 with the thigh scale and +0.43 with the shank scale, and the 1138 standing TRON1 designs of the widened box reach 0.686 against 0.481 over the link length box (`analysis.txt`, `knee_candidates.txt`).

The CMA-ES records of runs `2026-11-25_07-05-46` and `2026-11-26_07-40-23`, whose every evaluated design carries its filter scores and fitness, show that a high knee load trains poorly. Designs at knee loads of 0.4 to 0.5 scored a within generation fitness z of -1.00 and those at 0.5 to 0.6 a z of -1.91, survival falling from 0.993 below 0.3 to 0.948 above 0.55, and every design above 0.45 carried a knee weaker than the TRON1's, the TRON1 knee never exceeding 0.45 in the launch box, where its designs scored z +0.04 (`knee_by_actuator.txt`). The knee threshold was therefore lowered from 0.60 to 0.50, the tightest value that refuses none of the link length box's TRON1 designs, the anchor of the original calibration, while it refuses the bands at which trained designs lost fitness. At 0.50 the filter refuses 7.6 per cent of the widened box's standing TRON1 designs, all at its long legged corners, where the search must pick a stronger knee, and 61.7 per cent of standing designs with shelf picks against 54.2 per cent at 0.60. 0.45 would refuse 0.9 per cent of the link length box's TRON1 designs. The speed thresholds depend on the actuator alone and were left unchanged. The `BipedALLCMAESCfg` docstring records the calibration without reference to logs or documents (`co_optimisation/co_optimisation/config/cmaes_cfg.py:178-183`).

## 25. The replay driven by the design search, the policy's outputs logged on every step, and the plain replay repaired (2026-11-30)

Correction of 2026-11-30 to sections 20 and 21. At the user's direction `scripts/rsl_rl/play.py` no longer takes `--copt_actuator_picks`, `--copt_design_xml`, `--copt_run_obs_groups`, `--dump_policy_io` or `--flat_terrain`, and `FixedDesignGenerator` no longer takes `source_xml` (`tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/runners/usd_generator.py:1072`). The co-optimisation replay is chosen by `--design_search` alone, with `--copt_best_design` or `--copt_baseline_design` (`tron1-rl-isaaclab-cozum/scripts/rsl_rl/play.py:59`). The design search selects the agent configuration through the tables `train.py` uses, so the networks carry that search's observation groups, refuses a value that differs from the run's own `params/cmaes.yaml`, and raises where the checkpoint does not fit the networks (`play.py:335-364`, `:1435`). It also decides what of a replayed design applies, the geometry always, the actuator picks only where actuators were searched and the gain scales only where gains were searched (`play.py:366-374`). Compatibility with runs trained before these groups existed is not kept, as the user directed.

The best design is now the final design of a completed run, `designs/optimised/final_design.csv`, and a run without one raises, the nearest `cmaes_history.csv` row no longer being read (`play.py:376`). The replay no longer restores the run's reward terms from `params/env.yaml`, so the terrain and the rewards are those of the environment configuration, while the timing, actuator gains and action transform are still the run's (`play.py:1203`). The camera and recording arguments are kept.

Every replay now logs the policy's actions, the critic's value, the estimator's output and target and each observation group the networks read but the critic's, inside `DataLogger.log` and as ordinary entries of the dump (`play.py:569`, `:758`). `CoptMorALActorCritic.act_inference` returns the estimator output beside the action and `CoptActorCritic.act_inference` None in its place, so a step runs the estimator and the actor once and the critic once (`tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation/modules/copt_actor_critic.py:203`, `:260`), and the symmetry loss of `CoptPPO`, the runner's evaluation rollout and `scripts/analysis/leg_contact_by_design.py` take the action from the pair.

The plain replay, with neither design flag, failed below 256 environments, since the runner gives each design `num_envs // num_individuals` environments in `_build_evaluation_design` (`co_optimisation/co_optimisation/runners/copt_on_policy_runner.py:887`) and the replay asked for 256 designs. It now asks for at most one design per environment (`play.py:1395`). Four replays on 2026-11-30 confirmed each path: the final design of `copt_moral/2026-11-25_07-05-46` under `actuator_leg_geometry` with its picks and no gains, that of `2026-11-26_07-40-23` under `actuator_gain_leg_geometry`, whose `obs_actuatorGainObs` read the logarithms of the applied scales, 0.272 at the abduction stiffness of scale 1.313, a plain replay of `2026-10-26_04-55-55` at 4 environments, and `quadruped_copt/2026-10-26_04-55-55` under `actuator_leg_geometry`, which raised that its checkpoint does not fit the networks.
