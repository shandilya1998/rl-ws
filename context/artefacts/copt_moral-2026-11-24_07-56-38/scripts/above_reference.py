"""Catalogue entries at or above each joint group's reference actuator on the log scale, plan section 7.3a."""
import sys, types, importlib, math
root='/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation'
for name, path in [('co_optimisation', root), ('co_optimisation.runners', root+'/runners'), ('co_optimisation.utils', root+'/utils')]:
    m=types.ModuleType(name); m.__path__=[path]; sys.modules[name]=m
U=importlib.import_module('co_optimisation.runners.usd_generator')
REF={'biped':{"abad":"TRON1-ABAD","hip":"TRON1-HIP","knee":"TRON1-KNEE","ankle":"TRON1-ANKLE"},'quadruped':{"abad":"A1-ABAD","hip":"A1-HIP","knee":"A1-KNEE"}}
MINV={'quadruped':{'hip':8.5,'knee':15.0},'biped':{'abad':10.0,'hip':10.0,'knee':12.0,'ankle':20.0}}
for fam, ref in REF.items():
    g=U.CatCMAESDesignGenerator(family=fam, num_individuals=8, output_dir='/ws/scratch/copt_impr/gen_test/out', reference_actuators=ref)
    R=g._reference_params; cat=g.family.catalog(); K=len(cat)
    print(f'== {fam}, shelf {K}')
    for grp in g.family.groups:
        rows=[]
        for a in cat:
            p={**a.sim_params(), **U._housing_params(a)}
            le=math.log(p['effort_limit']/R[grp]['effort_limit']); lv=math.log(p['velocity_limit']/R[grp]['velocity_limit']); lm=math.log(p['housing_mass']/R[grp]['housing_mass'])
            rows.append((le,lv,lm,a.name,p['velocity_limit']>=MINV[fam].get(grp,0)))
        rows.sort(reverse=True)
        above=[r for r in rows if r[0]>=-1e-9]
        dom=[r for r in above if r[1]>=-1e-9]
        print(f'  {grp}: effort >= ref {len(above)} of {K}, of which pass speed test {sum(r[4] for r in above)}, also speed >= ref {len(dom)}')
        for le,lv,lm,n,ok in above:
            print(f'     {n:20s} ln effort {le:+.2f}  ln speed {lv:+.2f}  ln mass {lm:+.2f}  {"" if ok else "REFUSED by speed test"}')
