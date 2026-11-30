#!/bin/bash
# Second set of replays of plans/quadruped_copt_improvement3.md section 3.5, inside isaac-lab-base-shreyas-gpu1.
# The link length baseline's policy terminates on base contact at almost every step on any document today's
# builder emits (section 3.5), so it is replayed on its own generation 0 individual 9, the document nearest the
# donor it trained on, with the donor's actuators or with the picks of a generation 18 individual of the new run.
set -u
cd /workspace/isaaclab
mkdir -p /tmp/c3path && ln -sfn /workspace/isaaclab/biped/design_generator /tmp/c3path/design_generator
export PYTHONPATH=/workspace/isaaclab/biped/co_optimisation:/tmp/c3path
E=/workspace/isaaclab/logs/rsl_rl/quadruped_copt_eval3
L=/workspace/isaaclab/logs/rsl_rl/quadruped_copt
OWN=$L/2026-10-26_04-55-55/copt_usds/gen_0000/individual_0009.xml
G18=$L/2026-11-26_07-19-34/copt_usds/gen_0018
BASE="--task Isaac-Quadruped-Copt-MoRAL-Rough-Play-v0 --seed 42 --headless --device cuda:0 --policy-type COPT-MORAL --num_envs 32 --copt_run_obs_groups --dump_policy_io --copt_baseline_design --video_length 1000 --fixed_command 0.6 0 0 --flat_terrain"
run() {  # dir checkpoint xml
  echo "=== $1 start $(date -u +%H:%M:%S)"
  ./isaaclab.sh -p biped/scripts/rsl_rl/play.py $BASE --checkpoint_path $E/$1/$2 --copt_design_xml $3 > $E/$1/play.log 2>&1
  echo "=== $1 exit $? $(date -u +%H:%M:%S)"
}
if [ "$1" = c ]; then
  run new7599_g18i1 model_7599.pt $G18/individual_0001.xml
  run new7599_g18i0 model_7599.pt $G18/individual_0000.xml
  run base8000_own_picks1 model_8000.pt $OWN
else
  run base8000_donorown model_8000.pt $OWN
  run base2000_donorown model_2000.pt $OWN
  run base8000_own_picks28 model_8000.pt $OWN
  run base8000_own_picks0 model_8000.pt $OWN
fi
echo "=== queue $1 done"
