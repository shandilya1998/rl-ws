"""Every Episode_Reward, Loss, Metrics and Policy scalar of the three runs, averaged over iterations 50 to 399 of
selected generations, which excludes the swap transient. Usage: python3 scripts/gen_compare.py > gen_compare.csv"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from lib import win
G = [0, 1, 3, 6, 10, 14, 18]
tags = sorted(t[:-4].replace("__", "/") for t in os.listdir("tb/new")
              if t.split("__")[0] in ("Episode_Reward", "Loss", "Metrics", "Policy", "Episode_Termination", "Train"))
print("tag,run," + ",".join(f"gen{g}" for g in G))
for t in tags:
    for r in ("base", "prev", "new"):
        print(t + "," + r + "," + ",".join(f"{win(r, t, 400 * g + 50, 400 * g + 399):.4g}" for g in G))
