import sys, json, numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
path, out = sys.argv[1], sys.argv[2]
ea = EventAccumulator(path, size_guidance={'scalars':0,'tensors':0,'histograms':1,'images':1})
ea.Reload()
tags = ea.Tags()
d = {}
for t in tags['scalars']:
    ev = ea.Scalars(t)
    d[t] = np.array([[e.step, e.value] for e in ev])
np.savez_compressed(out, **{k.replace('/','|'):v for k,v in d.items()})
print(len(d), 'scalar tags'); print('tensors', tags.get('tensors', [])[:40])
