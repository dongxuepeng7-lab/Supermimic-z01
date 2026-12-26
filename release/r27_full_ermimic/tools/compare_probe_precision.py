from launch import R,sha,read
import importlib.util,sys,torch,json
from pathlib import Path
s=importlib.util.spec_from_file_location('aligned',R/'aligned/bridge/src/partymimic/experiments/official_policy.py')
agent=importlib.util.module_from_spec(s);s.loader.exec_module(agent)
a=Path(sys.argv[1])
out=[]
with torch.no_grad():
 for f in sorted(a.glob('policy_*.pt')):
    assert sha(f)==read(a/'complete.json')[f.name]
    ck=torch.load(f,map_location='cuda',weights_only=True)
    eb=ck['probe']
    pi=agent.NextFramePolicy(ck,'cuda').eval()
    for tf in (False,True):
        torch.backends.cuda.matmul.allow_tf32=tf
        y=pi(eb['obs'],eb['goal'],eb['next_q'])
        out.append(dict(file=f.name,tf32=tf,max_diff=float((y-eb['actions']).abs().max()),mismatches=(~torch.isclose(y,eb['actions'],atol=.002,rtol=.002)).sum().item()))
print(torch.__version__,out[-2:])
print(json.dumps(out))
