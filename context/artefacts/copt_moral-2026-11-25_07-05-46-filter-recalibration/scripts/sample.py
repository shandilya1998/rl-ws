"""Sample biped designs over a geometry box and score them through StandingFilter and ActuatorAdequacyFilter.

    python3 -I sample.py <box: launch|widened> <picks: donor|shelf> <n> <out.csv>

linklength is the box of the link length runs copt_moral/2026-10-23_08-31-17 and 2026-10-26_04-55-55. launch is the box of runs copt_moral/2026-11-25_07-05-46, 2026-11-26_07-40-23 and 2026-11-30_05-16-36, scales of
0.65 to 1.35 and bends of +-0.25 and +-0.35 rad. widened is the box of BipedALLCMAESCfg in the tree of 2026-11-30,
scales of 0.5 to 1.5 and bends of +-0.3 and +-0.5 rad. donor keeps the TRON1 actuators, shelf draws each group
uniformly from the actuators the speed test admits, the window of the last random phase generation. Scores are at
the filter's peak_factor of 2, so actuator_peak_load_<class> is directly comparable with max_peak_load."""
import sys, os, tempfile, time
sys.path[:0] = ['/ws/scratch/pylib', __import__('os').path.dirname(__import__('os').path.abspath(__file__))]
import numpy as np, pandas as pd, shim
U, F = shim.U, shim.filters
BOX = {"launch": {"thigh_length_scale": ("scale", (0.65, 1.35)), "shank_length_scale": ("scale", (0.65, 1.35)),
                  "thigh_bend_offset": ("offset", (-0.25, 0.25)), "knee_bend_offset": ("offset", (-0.35, 0.35))},
       "linklength": {"thigh_length_scale": ("scale", (0.75, 1.25)), "shank_length_scale": ("scale", (0.75, 1.25)),
                      "thigh_bend_offset": ("offset", (-0.10, 0.10)), "knee_bend_offset": ("offset", (-0.25, 0.25))},
       "widened": {"thigh_length_scale": ("scale", (0.5, 1.5)), "shank_length_scale": ("scale", (0.5, 1.5)),
                   "thigh_bend_offset": ("offset", (-0.3, 0.3)), "knee_bend_offset": ("offset", (-0.5, 0.5))}}
STAND = {"num_positions": 16, "num_torques": 16, "max_failure_fraction": 0.25, "position_fraction": 0.25,
         "torque_fraction": [0.5, 1.0], "soft_limit_factor": 0.9, "seed": 0}           # _STANDING_FILTER_PARAMS
VMIN = {"abad": 10.0, "hip": 10.0, "knee": 12.0, "ankle": 20.0}                      # BipedALLCMAESCfg min_velocity
KP = {"abad": 55.0, "hip": 80.0, "knee": 60.0, "ankle": 10.0}
box, mode, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
tmp = tempfile.mkdtemp(dir='/ws/scratch/recal')
gen = U.FixedDesignGenerator({}, family="biped", param_ranges=BOX[box], output_dir=tmp)  # shares the builder
cat = {a.name: a for a in gen.family.catalog()}
groups = list(gen.family.groups)
shelf = {g: [c for c in cat if cat[c].sim_params()["velocity_limit"] >= VMIN[g]] for g in groups}
donor = {g: getattr(gen.baseline, gen.family.spec_fields[g]) for g in groups}
rng = np.random.default_rng(0 if mode == "donor" else 1)
stand = F.StandingFilter("biped", **STAND)
adeq = F.ActuatorAdequacyFilter("biped", stiffness=KP, peak_factor=2.0)
rows, xmls, t0 = [], [], time.time()
for i in range(n):
    p = {k: float(rng.uniform(lo, hi)) for k, (_, (lo, hi)) in BOX[box].items()}
    picks = donor if mode == "donor" else {g: shelf[g][rng.integers(len(shelf[g]))] for g in groups}
    try:
        spec = gen._spec_from_parameters(p, picks)
        U.check_nominal_pose(gen.family, spec, gen._dx_target, gen._lean_max())   # raises where _build_xml would
        xml = gen._generate_individual_mjcf(0, i, spec)                           # silently reuse the last design
    except ValueError as e:                                 # an infeasible nominal pose or geometry
        rows.append({**p, **{f"{g}_actuator": a for g, a in picks.items()}, "emitted": False, "error": type(e).__name__})
        continue
    rows.append({**p, **{f"{g}_actuator": a for g, a in picks.items()}, "emitted": True})
    xmls.append((len(rows) - 1, xml))
idx = [r for r, _ in xmls]; files = [x for _, x in xmls]
refused = set()
for k in range(0, len(files), 64):                          # the filters score one population at a time
    chunk = files[k:k + 64]
    refused |= {idx[k + j] for j in stand.filter(chunk)}
    sc = adeq.scores(chunk)
    for j, r in enumerate(idx[k:k + 64]):
        rows[r].update({key: v[j] for key, v in sc.items()})
for r in idx:
    rows[r]["stands"] = r not in refused
pd.DataFrame(rows).to_csv(out, index=False)
print(f"{box} {mode} {n} designs, {len(files)} emitted, {sum(rows[r]['stands'] for r in idx)} stand, {time.time() - t0:.0f} s")
