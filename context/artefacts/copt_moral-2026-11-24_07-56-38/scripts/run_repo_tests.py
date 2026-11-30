"""Run the repository's generator and filter suites with co_optimisation.utils.common pre-registered, the stub
gap the suites have had since e85e44a. The repository is not modified."""
import sys, types, importlib.util, pytest
root='/ws/tron1-rl-isaaclab-cozum/co_optimisation/co_optimisation'
for n in ("co_optimisation","co_optimisation.utils"):
    m=types.ModuleType(n); m.__path__=[root if n=="co_optimisation" else root+"/utils"]; sys.modules[n]=m
spec=importlib.util.spec_from_file_location("co_optimisation.utils.common", root+"/utils/common.py")
mod=importlib.util.module_from_spec(spec); sys.modules["co_optimisation.utils.common"]=mod; spec.loader.exec_module(mod)
sys.exit(pytest.main(["-q","-p","no:cacheprovider",*sys.argv[1:]]))
