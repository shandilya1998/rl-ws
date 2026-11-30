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
