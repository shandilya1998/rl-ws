#!/bin/bash
# Replays of plans/quadruped_copt_improvement3.md section 3.5, run inside isaac-lab-base-shreyas-gpu1.
# Usage: run_replays.sh <queue a|b>. Each replay directory under quadruped_copt_eval3/ links a run's params and
# one checkpoint and carries a one row designs/base_design.csv, so --copt_baseline_design replays that row's
# geometry and actuator picks on the MJCF the run itself emitted (--copt_design_xml).
set -u
cd /workspace/isaaclab
mkdir -p /tmp/c3path && ln -sfn /workspace/isaaclab/biped/design_generator /tmp/c3path/design_generator
export PYTHONPATH=/workspace/isaaclab/biped/co_optimisation:/tmp/c3path
E=/workspace/isaaclab/logs/rsl_rl/quadruped_copt_eval3
L=/workspace/isaaclab/logs/rsl_rl/quadruped_copt
DONOR=-  # emitted by the builder from the row, designs/base_design.xml failing the nominal pose check by 4.6 mm
G18=$L/2026-11-26_07-19-34/copt_usds/gen_0018
BASE="--task Isaac-Quadruped-Copt-MoRAL-Rough-Play-v0 --seed 42 --headless --device cuda:0 --policy-type COPT-MORAL --num_envs 32 --copt_run_obs_groups --dump_policy_io --copt_baseline_design --video_length 1000 --fixed_command 0.6 0 0 --flat_terrain"
run() {  # dir checkpoint xml
  echo "=== $1 start $(date -u +%H:%M:%S)"
  local xml=""; [ "$3" != "-" ] && xml="--copt_design_xml $3"
  ./isaaclab.sh -p biped/scripts/rsl_rl/play.py $BASE --checkpoint_path $E/$1/$2 $xml > $E/$1/play.log 2>&1
  grep -q "Statistics written\|statistics.npy" $E/$1/play.log || echo "    $1 FAILED: $(grep -m1 Error $E/$1/play.log)"
  echo "=== $1 exit $? $(date -u +%H:%M:%S)"
}
if [ "$1" = a ]; then
  run new7599_donor model_7599.pt $DONOR
  run base8000_donor model_8000.pt $DONOR
  run new7599_g18i28 model_7599.pt $G18/individual_0028.xml
  run base8000_g18i28 model_8000.pt $G18/individual_0028.xml
  run new7599_g18i1 model_7599.pt $G18/individual_0001.xml
  run base8000_g18i1 model_8000.pt $G18/individual_0001.xml
else
  run new1999_donor model_1999.pt $DONOR
  run base2000_donor model_2000.pt $DONOR
  run new7599_g18i0 model_7599.pt $G18/individual_0000.xml
  run base8000_g18i0 model_8000.pt $G18/individual_0000.xml
  run base8000_donorown model_8000.pt $L/2026-10-26_04-55-55/copt_usds/gen_0000/individual_0009.xml
fi
echo "=== queue $1 done"
