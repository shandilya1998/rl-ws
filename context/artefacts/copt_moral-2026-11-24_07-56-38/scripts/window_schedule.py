"""The two-sided actuator window of /ws/plans/copt_improvement.md section 7.4, simulated on the catalogues.

Distinct entries (identical simulator and housing values merged) are ranked by log effort ratio to the group's
reference. The window starts with the reference and the nearest entries above it, start_count ranks in all,
and widens linearly both ways, upward to the strongest and downward to the weakest, reaching the whole shelf at
the last random generation. Variant 'admissible' ranks only entries the filter's design-independent speed test
admits, the filter supplying the predicate.
"""
import sys, types, importlib, math
root='/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation'
for name, path in [('co_optimisation', root), ('co_optimisation.runners', root+'/runners'), ('co_optimisation.utils', root+'/utils')]:
    m=types.ModuleType(name); m.__path__=[path]; sys.modules[name]=m
U=importlib.import_module('co_optimisation.runners.usd_generator')
REF={'biped':({"abad":"TRON1-ABAD","hip":"TRON1-HIP","knee":"TRON1-KNEE","ankle":"TRON1-ANKLE"},18),
     'quadruped':({"abad":"A1-ABAD","hip":"A1-HIP","knee":"A1-KNEE"},22)}
MINV={'quadruped':{'hip':8.5,'knee':15.0},'biped':{'abad':10.0,'hip':10.0,'knee':12.0,'ankle':20.0}}
START=int(sys.argv[1]) if len(sys.argv)>1 else 3
def window(ranks_up, ranks_down, n0, g, last):
    f = 1.0 if last <= 0 else min(1.0, g/last)
    nu = min(len(ranks_up), n0) ; nu = nu + math.ceil((len(ranks_up)-nu)*f - 1e-9)
    nd = math.ceil(len(ranks_down)*f - 1e-9)
    return ranks_up[:nu], ranks_down[:nd]
for fam,(ref,lsi) in REF.items():
    g=U.CatCMAESDesignGenerator(family=fam, num_individuals=8, output_dir='/ws/scratch/copt_impr/gen_test/out', reference_actuators=ref)
    R=g._reference_params; cat={a.name:a for a in g.family.catalog()}
    last=lsi-1
    print(f'===== {fam}, random generations 0..{last}, start_count {START}')
    for variant in ('all','admissible'):
        print(f'  -- ranking {variant} entries')
        for grp in g.family.groups:
            vals={}
            for n,a in cat.items():
                p={**a.sim_params(), **U._housing_params(a)}
                if variant=='admissible' and p['velocity_limit'] < MINV[fam].get(grp,0): continue
                key=tuple(round(p[k],9) for k in U.REFERENCE_PARAM_KEYS)
                vals.setdefault(key,[]).append(n)
            ranks=[]
            for key,names in vals.items():
                le=math.log(key[0]/R[grp]['effort_limit'])
                isref = ref[grp] in names
                ranks.append((le, not isref, names))
            up=sorted([r for r in ranks if r[0]>=-1e-9], key=lambda r:(r[0],r[1]))
            down=sorted([r for r in ranks if r[0]<-1e-9], key=lambda r:-r[0])
            u0,d0=window(up,down,START,0,last)
            adm=lambda names: [n for n in names if cat[n].sim_params()['velocity_limit']>=MINV[fam].get(grp,0)]
            start_names=[ '/'.join(r[2]) + f'({r[0]:+.2f})' for r in u0]
            surv=sum(1 for r in u0 if adm(r[2]))
            # new distinct ranks per generation after 0
            prev=len(u0)+len(d0); per=[]
            for gg in range(1,last+1):
                u,d=window(up,down,START,gg,last); n=len(u)+len(d); per.append(n-prev); prev=n
            print(f'    {grp:5s} start {start_names} -> {surv} pass the speed test | up {len(up)} down {len(down)} ranks, max new per generation {max(per)}')
