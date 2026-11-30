import sys, types, importlib, numpy as np
root='/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation'
for name, path in [('co_optimisation', root), ('co_optimisation.runners', root+'/runners'), ('co_optimisation.utils', root+'/utils')]:
    m=types.ModuleType(name); m.__path__=[path]; sys.modules[name]=m
U=importlib.import_module('co_optimisation.runners.usd_generator')
out='/ws/scratch/copt_impr/gen_test/out'
for fam in ['biped','quadruped']:
    d=U.CatCMAESDesignGenerator(family=fam, num_individuals=8, output_dir=out, late_start=True, late_start_it=15)
    n=U.CatCMAESDesignGenerator(family=fam, num_individuals=8, output_dir=out, late_start=True, late_start_it=15,
                                geometry_scale_start=0.2, pick_scale_start=1.0, pick_prior_baseline=0.3)
    old_g=[0.95*(g/(15-0.1))+0.05 for g in range(15)]; old_p=[min(1.0,0.05+0.95*g/14) for g in range(15)]
    assert [d._growth_scale(g) for g in range(15)]==old_g and [d._pick_scale(g) for g in range(15)]==old_p, 'default differs'
    g=U.GrowingDesignDistCMAESDesignGenerator(family=fam, num_individuals=8, output_dir=out, late_start=True, late_start_it=15)
    q_d=np.asarray(d._make_strategy()._q); q_n=np.asarray(n._make_strategy()._q)
    print(fam, 'defaults equal the old schedule bit for bit; new gen0 geometry share', n._growth_scale(0), 'pick share', n._pick_scale(0),
          '| baseline prior default', round(float(q_d.max()),3), 'new', round(float(q_n.max()),3))
    d._resolve_categories(); n._resolve_categories()
    cnt=lambda G:{k:len({G._random_phase_picks(np.random.default_rng(i),0)[k] for i in range(300)}) for k in G.cat_groups}
    print('   gen0 distinct picks per group, default', cnt(d), 'new', cnt(n))
for bad in [dict(pick_scale_start=0.0), dict(geometry_scale_start=1.5), dict(pick_prior_baseline=1.0)]:
    try: U.CatCMAESDesignGenerator(family='biped', num_individuals=8, output_dir=out, **bad); print('NOT rejected', bad)
    except ValueError as e: print('rejected:', e)
