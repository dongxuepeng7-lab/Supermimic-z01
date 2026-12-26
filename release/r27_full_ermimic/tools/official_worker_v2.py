"""R27: reproduce aligned paired_ff_train.train with exact input capture for the export probe."""
from pathlib import Path
from unittest.mock import patch
import sys,json,time
run=Path(sys.argv[1]).resolve()
trial=json.loads((run/'trial.json').read_text())
assert trial['implementation']=='official_raw_wm_next_frame' and trial['aligned_sources_verified']
import torch
import next_frame_trial as ff
import supermimic
assert Path(supermimic.__file__).resolve().is_relative_to(Path.cwd().parent/'port/src')
assert Path(ff.__file__).resolve().is_relative_to(Path.cwd()/'tools/z01_compare')
assert not (run/'checkpoints.json').exists()

@torch.no_grad()
def save(path,runner):
    # Capture the exact TensorDict the original exporter passes to the actor.
    inputs=[]
    actor=runner.policy_learner.actor
    def capture(module,args):
        inputs.append(args[0])
    with actor.register_forward_pre_hook(capture):
        ff.write_upstream(path,runner)
    assert len(inputs)==1
    td=inputs[0]
    wmfile=path.parent/(path.stem.replace('policy_', 'wm_')+'.pt')
    tmp=wmfile.with_suffix('.tmp')
    with tmp.open('xb') as f:torch.save(runner._wm.bundle(),f)
    tmp.replace(wmfile)
    ck=torch.load(path,map_location=runner.device,weights_only=True)
    ck.update(format=ff.NextFramePolicy.format_name,action_offset=actor.offset,action_scale=actor.scale)
    probe=ck['probe']
    n=len(probe['actions'])
    times=runner.motion_cmd.time_steps[:n].clone()
    torch.testing.assert_close(td['next_q'],ff.target(runner.motion,times),atol=0,rtol=0)
    replay=actor(td)
    torch.testing.assert_close(replay,probe['actions'],atol=0,rtol=0)
    probe.update(obs=td['history'][:,0],goal=td['goal_motion'],next_q=td['next_q'])
    # Preserve the second environment read and report it separately from same-input replay.
    obs=runner.env.get_observations()
    full=obs['full_state'][:n]
    rep=runner._representation
    fresh=runner._build_sim_obs_td(rep.represent(full),rep.extract_aux_state(full),obs['actor'][:n],
        times,runner._sim_context.read(runner.env.unwrapped)[:n])
    out=actor(fresh)
    def diff(a,b):return (a-b).abs().max().item()
    audit=dict(checkpoint=path.stem,exact_replay=diff(replay,probe['actions']),
        history=diff(fresh['history'],td['history']),goal=diff(fresh['goal_motion'],td['goal_motion']),
        target=diff(fresh['next_q'],td['next_q']),rebuilt_action=diff(out,probe['actions']))
    print('Probe audit',audit,flush=True)
    with (run/'probe_audit.jsonl').open('a') as f:f.write(json.dumps(audit,allow_nan=False)+'\n')
    for key in ['history','goal_motion']:
        torch.testing.assert_close(fresh[key],td[key],atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(fresh['next_q'],td['next_q'],atol=0,rtol=0)
    torch.testing.assert_close(out,probe['actions'],atol=.002,rtol=.002)
    torch.save(ck,path)
    if trial.get('mode')=='export_check_only':
        raise ExportChecked

class ExportChecked(Exception):pass
with (patch.object(ff.native,'MultiEncoderAE',ff.Actor),
      patch.object(ff.native,'WorldModelEnv',ff.World),
      patch.object(ff.official,'SuperMimicRunner',ff.RawRunner),
      patch.object(ff.official,'export_actor',save)):
    try:ff.official.main(run)
    except ExportChecked:
        assert trial['mode']=='export_check_only'
        print('Export check passed. No updates executed.',flush=True)
torch.cuda.synchronize()
(run/'peak.json').write_text(json.dumps(dict(peak_allocated_MiB=torch.cuda.max_memory_allocated()/1048576,peak_reserved_MiB=torch.cuda.max_memory_reserved()/1048576)))
