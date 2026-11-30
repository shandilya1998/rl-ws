"""Means over consecutive 200 iteration windows of the gait related scalars of one or more runs, the predecessor's
emergence of section 3.6. Usage: python3 scripts/trend.py <end> <run tag> [...] > trend.csv"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from lib import win
T = ["Episode_Reward/feet_air_time", "Episode_Reward/pen_ang_vel_xy", "Episode_Reward/pen_lin_vel_z", "Episode_Reward/pen_abad_deviation",
     "Episode_Reward/rew_foot_clearance", "Episode_Reward/pen_foot_landing_vel", "Episode_Reward/rew_lin_vel_xy", "Train/mean_reward",
     "Policy/mean_noise_std", "Loss/learning_rate"]
end = int(sys.argv[1])
print("run,window," + ",".join(t.split("/")[-1] for t in T))
for run in sys.argv[2:]:
    for a in range(0, end, 200):
        print(f"{run},{a}-{a+199}," + ",".join(f"{win(run, t, a, a + 199):.4g}" for t in T))
