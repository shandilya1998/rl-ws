"""Generator side of CMAESCfg.reference_actuators, /ws/plans/copt_improvement.md section 7.3."""
import sys, types, importlib, math
root='/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation'
for name, path in [('co_optimisation', root), ('co_optimisation.runners', root+'/runners'), ('co_optimisation.utils', root+'/utils')]:
    m=types.ModuleType(name); m.__path__=[path]; sys.modules[name]=m
U=importlib.import_module('co_optimisation.runners.usd_generator')
out='/ws/scratch/copt_impr/gen_test/out'
REF={'biped':{"abad":"TRON1-ABAD","hip":"TRON1-HIP","knee":"TRON1-KNEE","ankle":"TRON1-ANKLE"},
     'quadruped':{"abad":"A1-ABAD","hip":"A1-HIP","knee":"A1-KNEE"}}
for fam, ref in REF.items():
    plain=U.CatCMAESDesignGenerator(family=fam, num_individuals=8, output_dir=out, late_start=True, late_start_it=18)
    g=U.CatCMAESDesignGenerator(family=fam, num_individuals=8, output_dir=out, late_start=True, late_start_it=18, reference_actuators=ref)
    donor=g._actuator_params(g.baseline)
    assert not any(k.startswith('reference_') for p in plain._actuator_params(plain.baseline).values() for k in p), 'default attaches a reference'
    assert {k:v for k,v in donor['knee'].items() if not k.startswith('reference_')}==plain._actuator_params(plain.baseline)['knee'], 'pick values changed'
    worst=max(abs(math.log(p[k]/p['reference_'+k])) for p in donor.values() for k in U.REFERENCE_PARAM_KEYS)
    # a non donor pick, the heaviest entry on every joint
    g._resolve_categories(); cat={a.name:a for a in g.family.catalog()}
    big=max(g.cat_names, key=lambda n: cat[n].peak_torque)
    spec=g._spec_from_parameters({k:1.0 if 'scale' in k else 0.0 for k in g.param_keys}, {grp: big for grp in g.cat_groups})
    other=g._actuator_params(spec)
    ratios={grp: round(math.log(p['effort_limit']/p['reference_effort_limit']),2) for grp,p in other.items()}
    rec=g.actuator_record(g.baseline, donor)
    print(fam, f'donor max |log ratio| {worst:.1e}; {big} effort log ratios {ratios}; record columns e.g.', [k for k in rec if 'reference' in k][:2])
for bad in [{"abad":"TRON1-ABAD"}, {"abad":"NOPE","hip":"TRON1-HIP","knee":"TRON1-KNEE","ankle":"TRON1-ANKLE"}]:
    try: U.CatCMAESDesignGenerator(family='biped', num_individuals=8, output_dir=out, reference_actuators=bad); print('NOT rejected', bad)
    except ValueError as e: print('rejected:', str(e)[:110])
