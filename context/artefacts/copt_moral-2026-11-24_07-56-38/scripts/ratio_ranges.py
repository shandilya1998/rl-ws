import sys, types, importlib, math
root='/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation'
for name, path in [('co_optimisation', root), ('co_optimisation.runners', root+'/runners'), ('co_optimisation.utils', root+'/utils')]:
    m=types.ModuleType(name); m.__path__=[path]; sys.modules[name]=m
U=importlib.import_module('co_optimisation.runners.usd_generator')
REF={'biped':{"abad":"TRON1-ABAD","hip":"TRON1-HIP","knee":"TRON1-KNEE","ankle":"TRON1-ANKLE"},'quadruped':{"abad":"A1-ABAD","hip":"A1-HIP","knee":"A1-KNEE"}}
for fam, ref in REF.items():
    g=U.CatCMAESDesignGenerator(family=fam, num_individuals=8, output_dir='/ws/scratch/copt_impr/gen_test/out', reference_actuators=ref)
    R=g._reference_params; cat=g.family.catalog()
    vals={k:[] for k in U.REFERENCE_PARAM_KEYS}
    for a in cat:
        p={**a.sim_params(), **U._housing_params(a)}
        for grp in R:
            for k in vals: vals[k].append(math.log(p[k]/R[grp][k]))
    print(fam, {k:(round(min(v),2), round(max(v),2)) for k,v in vals.items()})
