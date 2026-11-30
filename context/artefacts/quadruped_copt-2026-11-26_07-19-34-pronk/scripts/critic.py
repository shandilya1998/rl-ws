"""Per generation medians of the value loss, explained variance, implied return variance and estimation loss.
The implied variance of the value target is value_loss / (1 - explained_variance), from EV = 1 - Var(target - V) / Var(target)
with the value loss as Var(target - V). Usage: python3 scripts/critic.py > critic.csv"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from lib import win
print("gen,run,value_loss,explained_variance,implied_target_var,estimation_loss,noise_std,learning_rate")
for g in range(19):
    a, b = 400 * g + 50, 400 * g + 399
    for run in ("base", "prev", "new"):
        vl = win(run, "Loss/value_function", a, b, np.median); ev = win(run, "Loss/explained_variance", a, b, np.median)
        if np.isnan(vl): continue
        print(f"{g},{run},{vl:.3g},{ev:.3f},{vl / max(1e-6, 1 - ev):.3g},{win(run, 'Loss/model_estimation_loss', a, b, np.median):.2e},"
              f"{win(run, 'Policy/mean_noise_std', a, b, np.median):.3f},{win(run, 'Loss/learning_rate', a, b, np.median):.1e}")
