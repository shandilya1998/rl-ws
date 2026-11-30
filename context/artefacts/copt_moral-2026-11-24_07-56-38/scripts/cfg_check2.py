import sys, types, importlib.util
root='/workspace/isaaclab/source/isaaclab/isaaclab'
for n,p in [('isaaclab',root),('isaaclab.utils',root+'/utils')]:
    m=types.ModuleType(n); m.__path__=[p]; sys.modules[n]=m
def load(name, path):
    spec=importlib.util.spec_from_file_location(name, path); mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod
for dep in ['string','dict']:
    try: load(f'isaaclab.utils.{dep}', f'{root}/utils/{dep}.py')
    except Exception as e: print('dep', dep, type(e).__name__, e)
configclass=load('isaaclab.utils.configclass', f'{root}/utils/configclass.py').configclass
from dataclasses import MISSING
def f(env, attr, default=None, asset_cfg=None, log_reference=False): pass
@configclass
class ObsTerm:
    func: object = None
    params: dict = {}
@configclass
class ObsGroup:
    concatenate_terms: bool = True
    enable_corruption: bool = False
@configclass
class Obs:
    @configclass
    class ActuatorCfg(ObsGroup):
        actuator_effort_limit = ObsTerm(func=f, params={"attr": "effort_limit"})
        actuator_velocity_limit = ObsTerm(func=f, params={"attr": "velocity_limit"})
        actuator_mass = ObsTerm(func=f, params={"attr": "housing_mass", "default": {"hip": 1.0}})
        actuator_radius = ObsTerm(func=f, params={"attr": "housing_radius"})
        actuator_length = ObsTerm(func=f, params={"attr": "housing_length"})
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
    @configclass
    class ActuatorRatioCfg(ActuatorCfg):
        def __post_init__(self):
            super().__post_init__()
            for term in (self.actuator_effort_limit, self.actuator_velocity_limit, self.actuator_mass,
                         self.actuator_radius, self.actuator_length):
                term.params = {**term.params, "log_reference": True}
    actuatorObs: ActuatorCfg = ActuatorCfg()
    actuatorRatioObs: ActuatorRatioCfg = ActuatorRatioCfg()
o = Obs(); o2 = Obs()
print("absolute group", o.actuatorObs.actuator_effort_limit.params, o.actuatorObs.actuator_mass.params)
print("ratio group   ", o.actuatorRatioObs.actuator_effort_limit.params, o.actuatorRatioObs.actuator_mass.params)
print("class-level term untouched", Obs.ActuatorCfg.actuator_effort_limit.params if hasattr(Obs.ActuatorCfg,'actuator_effort_limit') else 'factory')
assert "log_reference" not in o.actuatorObs.actuator_effort_limit.params and o.actuatorRatioObs.actuator_length.params["log_reference"]
assert "log_reference" not in o2.actuatorObs.actuator_mass.params and o2.actuatorRatioObs.actuator_mass.params["default"]=={"hip":1.0}
print("CFG OK")
