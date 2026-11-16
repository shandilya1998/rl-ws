import sys, yaml
class L(yaml.SafeLoader): pass
def obj(loader, suffix, node):
    if isinstance(node, yaml.MappingNode): d=loader.construct_mapping(node, deep=True); d['__cls__']=suffix; return d
    if isinstance(node, yaml.SequenceNode): return loader.construct_sequence(node, deep=True)
    return suffix
for p in ['tag:yaml.org,2002:python/object:','tag:yaml.org,2002:python/object/apply:','tag:yaml.org,2002:python/name:','tag:yaml.org,2002:python/object/new:']:
    L.add_multi_constructor(p, obj)
L.add_constructor('tag:yaml.org,2002:python/tuple', lambda l,n: list(l.construct_sequence(n,deep=True)))
def flat(x, pre=''):
    out={}
    if isinstance(x, dict):
        for k,v in x.items(): out.update(flat(v, f'{pre}.{k}' if pre else str(k)))
    elif isinstance(x, list) and any(isinstance(i,(dict,list)) for i in x):
        for i,v in enumerate(x): out.update(flat(v, f'{pre}[{i}]'))
    else: out[pre]=x
    return out
a=flat(yaml.load(open(sys.argv[1]),Loader=L)); b=flat(yaml.load(open(sys.argv[2]),Loader=L))
skip=('visual_material','diffuse_color','.asset_cfg.joint_ids','.asset_cfg.body_ids','sensor_cfg.body_ids','_ids')
for k in sorted(set(a)|set(b)):
    if any(s in k for s in skip): continue
    if a.get(k,'<MISSING>')!=b.get(k,'<MISSING>'):
        print(f'{k}\n   A: {a.get(k,"<MISSING>")}\n   B: {b.get(k,"<MISSING>")}')
