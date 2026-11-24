import yaml, sys
class L(yaml.SafeLoader): pass
def generic(loader, suffix, node):
    if isinstance(node, yaml.MappingNode): return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode): return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)
L.add_multi_constructor('tag:yaml.org,2002:python/', generic)
L.add_multi_constructor('!', generic)
def flat(d, p=''):
    out={}
    if isinstance(d, dict):
        for k,v in d.items(): out.update(flat(v, f'{p}.{k}' if p else str(k)))
    elif isinstance(d, list) and all(not isinstance(x,(dict,list)) for x in d): out[p]=str(d)
    elif isinstance(d, list):
        for i,v in enumerate(d): out.update(flat(v, f'{p}[{i}]'))
    else: out[p]=str(d)
    return out
a=flat(yaml.load(open(sys.argv[1]),Loader=L)); b=flat(yaml.load(open(sys.argv[2]),Loader=L))
for k in sorted(set(a)|set(b)):
    if a.get(k)!=b.get(k): print(f'{k}\n   BASE: {a.get(k)}\n   NEW : {b.get(k)}')
