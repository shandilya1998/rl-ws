import sys, types, importlib, numpy as np
root='/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation'
for name, path in [('co_optimisation', root), ('co_optimisation.runners', root+'/runners'), ('co_optimisation.utils', root+'/utils')]:
    m=types.ModuleType(name); m.__path__=[path]; sys.modules[name]=m
U=importlib.import_module('co_optimisation.runners.usd_generator')
minv={'quadruped':{'hip':8.5,'knee':15.0},'biped':{'abad':10.0,'hip':10.0,'knee':12.0,'ankle':20.0}}
for fam, s0, lsi in [('biped',0.2,18),('quadruped',0.25,22)]:
    g=U.CatCMAESDesignGenerator(family=fam, num_individuals=8, output_dir='/ws/scratch/copt_impr/gen_test/out', late_start=True, late_start_it=lsi, pick_scale_start=s0)
    g._resolve_categories(); cat={a.name:a for a in g.family.full_catalog()}
    for gen in (0,1):
        kept={k:set() for k in g.cat_groups}
        for i in range(400):
            for k,n in g._random_phase_picks(np.random.default_rng(i), gen).items():
                if cat[n].peak_speed >= minv[fam].get(k,0): kept[k].add((cat[n].peak_torque, cat[n].peak_speed))
        print(fam, f'pick share {g._pick_scale(gen):.3f} gen {gen}: distinct (torque, speed) actuators passing the speed test', {k:len(v) for k,v in kept.items()})
