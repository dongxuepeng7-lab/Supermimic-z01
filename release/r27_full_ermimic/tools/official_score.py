"""Use R27's shared environment, overriding only the two frozen aligned policy files."""
import sys,runpy,importlib.util
from pathlib import Path
b=Path(__file__).resolve().parents[1]/'aligned/bridge/src/partymimic'
name='partymimic.experiments.official_policy'
spec=importlib.util.spec_from_file_location(name,b/'experiments/official_policy.py')
agent=importlib.util.module_from_spec(spec);sys.modules[name]=agent;spec.loader.exec_module(agent)
runpy.run_path(str(b/'evaluate.py'),run_name='__main__')
