"""Tests of pick_schedule "window_from_reference", /ws/plans/copt_improvement.md section 7.4."""
import sys, types, importlib, math, collections, ast
import numpy as np
REPO='/ws/tron1-rl-isaaclab-cozum'
root=REPO+'/co_optimisation/co_optimisation'
for name, path in [('co_optimisation', root), ('co_optimisation.runners', root+'/runners'), ('co_optimisation.utils', root+'/utils')]:
    m=types.ModuleType(name); m.__path__=[path]; sys.modules[name]=m
U=importlib.import_module('co_optimisation.runners.usd_generator')
# the filter settings of the two actuator classes, read from the source so the test follows the configuration
src=open(REPO+'/co_optimisation/co_optimisation/config/cmaes_cfg.py').read()
ns={}
exec(compile(ast.Module(body=[n for n in ast.parse(src).body if isinstance(n, ast.AnnAssign) and getattr(n.target,'id','')=='_STANDING_FILTER_PARAMS'], type_ignores=[]), 'cfg', 'exec'), ns)
AAF={'biped':{"stiffness":{"abad":55.0,"hip":80.0,"knee":60.0,"ankle":10.0},"peak_factor":2.0,
              "max_peak_load":{"abad":0.10,"hip":0.10,"knee":0.60},"min_velocity":{"abad":10.0,"hip":10.0,"knee":12.0,"ankle":20.0}},
     'quadruped':{"stiffness":{"abad":40.0,"hip":40.0,"knee":50.0},"peak_factor":math.pi,"max_peak_load":{"hip":1.0,"knee":1.0},
                  "max_sag_rad":{"hip":0.10,"knee":0.16},"min_velocity":{"hip":8.5,"knee":15.0}}}
for fam in AAF:   # the test's thresholds must be the class's own
    for k,v in AAF[fam]['min_velocity'].items(): assert f'"{k}": {v}' in src.replace("'",'"'), (fam,k,v)
REF={'biped':{"abad":"TRON1-ABAD","hip":"TRON1-HIP","knee":"TRON1-KNEE","ankle":"TRON1-ANKLE"},'quadruped':{"abad":"A1-ABAD","hip":"A1-HIP","knee":"A1-KNEE"}}
EXPECT={'biped':{'abad':[['TRON1-ABAD'],['TRON1-HIP'],['TRON1-KNEE']],'hip':[['TRON1-HIP'],['TRON1-ABAD'],['TRON1-KNEE']],
                 'knee':[['TRON1-KNEE'],['Unitree-B1']],'ankle':[['TRON1-ANKLE'],['TMotor-AK10-9'],['TRON1-ABAD']]},
        'quadruped':{'abad':[['A1-ABAD','A1-HIP'],['TMotor-AK80-9'],['Unitree-A1']],'hip':[['A1-HIP','A1-ABAD'],['TMotor-AK80-9'],['Unitree-A1']],
                     'knee':[['A1-KNEE'],['TMotor-AK10-9'],['Bota-Roboticer-50']]}}
LSI={'biped':18,'quadruped':22}
out='/ws/scratch/copt_impr/gen_test/out'
for fam in ('biped','quadruped'):
    filters=(["StandingFilter"] if fam=='biped' else [])+["ActuatorAdequacyFilter"]
    params={"ActuatorAdequacyFilter":AAF[fam], **({"StandingFilter":dict(ns['_STANDING_FILTER_PARAMS'])} if fam=='biped' else {})}
    g=U.CatCMAESDesignGenerator(family=fam, num_individuals=8, output_dir=out, late_start=True, late_start_it=LSI[fam],
                                reference_actuators=REF[fam], pick_schedule="window_from_reference", pick_start_count=3,
                                filters=filters, filter_params=params)
    last=LSI[fam]-1
    for grp in g.cat_groups:
        s0=g._window_support(grp,0)
        assert [sorted(r) for r in s0]==[sorted(r) for r in EXPECT[fam][grp]], (fam,grp,s0)
        sizes=[len(g._window_support(grp,k)) for k in range(LSI[fam])]
        up,down=g._window_ranks(grp)
        assert all(b>=a for a,b in zip(sizes,sizes[1:])) and sizes[-1]==len(up)+len(down), (fam,grp,sizes)
        assert max(b-a for a,b in zip(sizes,sizes[1:]))<=2, (fam,grp,sizes)
        f=g.filters[-1]; cat={a.name:a for a in g.family.catalog()}
        assert all(f.admits_actuator(grp,cat[n].sim_params()) for r in up+down for n in r)
        print(f'{fam} {grp}: generation 0 window {s0}, sizes {sizes[0]}..{sizes[-1]} of {len(up)} up and {len(down)} down admissible ranks')
    # twins drawn as one rank: A1-ABAD and A1-HIP together about a third of generation 0 draws at the quadruped abduction
    if fam=='quadruped':
        c=collections.Counter(g._random_phase_picks(np.random.default_rng(i),0)['abad'] for i in range(3000))
        share=(c['A1-ABAD']+c['A1-HIP'])/3000
        assert 0.29<share<0.38, c; print('  twins share of generation 0 at the abduction', round(share,3), dict(c))
    # the default schedule reproduces the former one exactly
    d=U.CatCMAESDesignGenerator(family=fam, num_individuals=8, output_dir=out, late_start=True, late_start_it=LSI[fam])
    d._resolve_categories()
    def old(rng, generation):
        scale=min(1.0, 0.05+0.95*generation/(d.late_start_it-1)); picks={}
        for group in d.cat_groups:
            order=d._neighbours(group); support=max(1, math.ceil(scale*len(order)-1e-9)); picks[group]=order[int(rng.integers(support))]
        return picks
    assert all(d._random_phase_picks(np.random.default_rng(i),k)==old(np.random.default_rng(i),k) for i in range(50) for k in range(LSI[fam]))
    print(f'  {fam} default "nearest" schedule identical to the former draws for 50 seeds at every generation')
for bad,msg in [(dict(pick_schedule="window_from_reference"),'needs reference'),(dict(pick_schedule="bogus"),'must be')]:
    try: U.CatCMAESDesignGenerator(family='biped', num_individuals=8, output_dir=out, **bad); print('NOT rejected', bad)
    except ValueError as e: assert msg in str(e); print('rejected:', e)
print('WINDOW OK')
