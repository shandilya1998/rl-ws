"""Import co_optimisation's generator and filters on the host without Isaac Lab, as run_repo_tests.py does."""
import sys, types, importlib.util
ROOT = '/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation'
sys.path.insert(0, '/ws/tron1-rl-isaaclab-cozum/design_generator')
sys.path.insert(0, '/ws/tron1-rl-isaaclab-cozum')
for n in ("co_optimisation", "co_optimisation.utils", "co_optimisation.runners"):
    m = types.ModuleType(n); m.__path__ = [ROOT if n == "co_optimisation" else ROOT + "/" + n.split(".")[1]]; sys.modules[n] = m
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod
common = load("co_optimisation.utils.common", ROOT + "/utils/common.py")
filters = load("co_optimisation.utils.filters", ROOT + "/utils/filters.py")
U = load("co_optimisation.runners.usd_generator", ROOT + "/runners/usd_generator.py")
