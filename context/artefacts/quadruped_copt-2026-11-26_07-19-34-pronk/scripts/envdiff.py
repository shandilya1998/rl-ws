import yaml,sys
class L(yaml.SafeLoader): pass
def anyc(loader, suffix, node):
    if isinstance(node, yaml.MappingNode): return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode): return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)
L.add_multi_constructor('', anyc)
def load(p): return yaml.load(open(p), Loader=L)
def flat(d, pre=''):
    out={}
    if isinstance(d, dict):
        for k,v in d.items(): out.update(flat(v, f'{pre}.{k}' if pre else str(k)))
    elif isinstance(d, list):
        for i,v in enumerate(d): out.update(flat(v, f'{pre}[{i}]'))
    else: out[pre]=d
    return out
a,b=sys.argv[1:3]
A=flat(load(a)); B=flat(load(b))
for k in sorted(set(A)|set(B)):
    if 'actuatorObs' in k: continue
    if A.get(k,'<absent>')!=B.get(k,'<absent>'):
        print(k, ':', A.get(k,'<absent>'), '->', B.get(k,'<absent>'))
