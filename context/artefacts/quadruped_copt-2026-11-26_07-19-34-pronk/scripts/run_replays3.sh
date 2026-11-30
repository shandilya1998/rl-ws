#!/bin/bash
# Third set of replays of plans/quadruped_copt_improvement3.md section 3.6, the predecessor run
# quadruped_copt/2026-11-25_07-05-47 at five checkpoints on the donor and at its last full checkpoint on the lightest
# and heaviest designs of its generation 5, and the new run's matched checkpoint 2399 on the donor, inside
# isaac-lab-base-shreyas-gpu1. Donors are emitted by the builder from designs/base_design.csv, section 3.6.
set -u
cd /workspace/isaaclab
mkdir -p /tmp/c3path && ln -sfn /workspace/isaaclab/biped/design_generator /tmp/c3path/design_generator
export PYTHONPATH=/workspace/isaaclab/biped/co_optimisation:/tmp/c3path
E=/workspace/isaaclab/logs/rsl_rl/quadruped_copt_eval3
G5=/workspace/isaaclab/logs/rsl_rl/quadruped_copt/2026-11-25_07-05-47/copt_usds/gen_0005
BASE="--task Isaac-Quadruped-Copt-MoRAL-Rough-Play-v0 --seed 42 --headless --device cuda:0 --policy-type COPT-MORAL --num_envs 32 --copt_run_obs_groups --dump_policy_io --copt_baseline_design --video_length 1000 --fixed_command 0.6 0 0 --flat_terrain"
run() {  # dir checkpoint xml or -
  echo "=== $1 start $(date -u +%H:%M:%S)"
  local xml=""; [ "$3" != "-" ] && xml="--copt_design_xml $3"
  ./isaaclab.sh -p biped/scripts/rsl_rl/play.py $BASE --checkpoint_path $E/$1/$2 $xml > $E/$1/play.log 2>&1
  echo "=== $1 exit $? $(date -u +%H:%M:%S)"
}
if [ "$1" = e ]; then
  run prev2399_donor model_2399.pt -
  run prev1999_donor model_1999.pt -
  run prev2399_g5i75 model_2399.pt $G5/individual_0075.xml
  run prev799_donor model_799.pt -
else
  run new2399_donor model_2399.pt -
  run prev1599_donor model_1599.pt -
  run prev2399_g5i42 model_2399.pt $G5/individual_0042.xml
  run prev1199_donor model_1199.pt -
fi
echo "=== queue $1 done"
