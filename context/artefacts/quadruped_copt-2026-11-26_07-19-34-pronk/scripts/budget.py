"""Per second reward budget of the three runs at matched windows, from the full resolution scalar dumps.
Usage: python3 scripts/budget.py > budget.csv. Isaac Lab logs each Episode_Reward term as the episode sum over the
episode duration, a rate per second at the configured weight."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from lib import win
W = {'base': (2300, 2400), 'prev': (2300, 2400), 'new': (2300, 2400), 'new_late': (7400, 7600), 'base_late': (7400, 7600)}
terms = sorted(t[len('Episode_Reward__'):-4] for t in os.listdir('tb/new') if t.startswith('Episode_Reward__'))
print('term,' + ','.join(W))
tot = {k: [0.0, 0.0] for k in W}
for t in terms:
    vals = []
    for k, (a, b) in W.items():
        v = win(k.split('_')[0], 'Episode_Reward/' + t, a, b); vals.append(v)
        tot[k][0 if v > 0 else 1] += v
    print(t + ',' + ','.join(f'{v:.4f}' for v in vals))
print('positive,' + ','.join(f'{tot[k][0]:.3f}' for k in W)); print('negative,' + ','.join(f'{tot[k][1]:.3f}' for k in W))
