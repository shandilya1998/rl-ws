import csv, os, numpy as np
def S(run, tag):
    p = os.path.join('tb', run, tag.replace('/', '__') + '.csv')
    if not os.path.exists(p): return np.zeros(0), np.zeros(0)
    a = np.array([[float(x) for x in r] for r in csv.reader(open(p))])
    o = np.argsort(a[:,0], kind='stable'); a = a[o]
    # keep last value per step
    _, idx = np.unique(a[::-1,0], return_index=True); a = a[::-1][idx]
    return a[:,0], a[:,1]
def at(run, tag, it, w=50):
    s, v = S(run, tag)
    m = (s >= it - w) & (s <= it + w)
    return np.nan if not m.any() else float(np.mean(v[m]))
def win(run, tag, a, b, f=np.mean):
    s, v = S(run, tag); m = (s >= a) & (s <= b)
    return np.nan if not m.any() else float(f(v[m]))
