"""Frozen native GenCoord joint responses on identical calibration blocks and actors."""
from pathlib import Path
import sys,json,math
from launch import R,BASE,sha,read,write,cfg
import torch,numpy as np
from supermimic.models import Dynamics
from supermimic.representations import create_representation
from partymimic.experiments.official_policy import NextFramePolicy
DEV='cuda:0'
def cal_inputs(task):
    i=cfg['inputs'];path=BASE/i['response_manifest_for_local_B']
    assert sha(path)==i['response_manifest_sha256']
    meta=read(path);key=meta['splits']['cal'];arr=path.parent/key['file']
    assert sha(arr)==key['sha256'] and meta['joint_names']==task['joints']
    assert meta['control_dt']==.02 and meta['params_sha256']==i['params_sha256']
    assert meta['output_scales']['q_rad']==.01 and meta['output_scales']['qd_rad_s']==.1
    with np.load(arr,allow_pickle=False) as z:
        assert set(z['session_id'].astype(str))==set(key['session_ids']) and len(set(z['block_id'].astype(str)))==116
        b={k:torch.as_tensor(z[k],device=DEV,dtype=torch.float32) for k in ('s0','s_plus','s_minus','a_plus','a_minus','xi','epsilon')}
    assert b['xi'].shape==(116,30) and b['s_plus'].shape==(116,32,65)
    assert all(torch.isfinite(t).all() for t in b.values())
    return b
def finite_any(x):
    if torch.is_tensor(x):return not x.is_floating_point() or bool(torch.isfinite(x).all())
    if isinstance(x,dict):return all(map(finite_any,x.values()))
    if isinstance(x,(list,tuple)):return all(map(finite_any,x))
    if isinstance(x,float):return math.isfinite(x)
    return True
@torch.no_grad()
def main(a):
    torch.backends.cuda.matmul.allow_tf32=False
    task=read(R/'aligned/bridge/data/z01_official_comparison_v1/task.json')
    b=cal_inputs(task)
    q0,scale=(torch.tensor([task[k][n] for n in task['joints']],device=DEV,dtype=torch.float32) for k in ['standing','scale'])
    s=b['s0'];full=torch.cat((s[:,:7],s[:,13:39],s[:,7:13],s[:,39:]),-1)
    xi=b['xi'];ipos=xi.new_tensor(task['rigid_bodies']['waist_pitch_link']['ipos'])
    # Z01 target = q0 + scale*a + offset. Native sim_ctx stores encoder bias = -offset.
    raw=torch.cat((xi[:,:1],ipos+xi[:,-3:],-xi[:,1:27]),1)
    rep=create_representation('gencoord',65,26,.02,4,q0,'rep_state').to(DEV)
    state=rep.represent(full);aux=rep.extract_aux_state(full)
    torch.testing.assert_close(rep.joint_state(state),s[:,13:],atol=1e-6,rtol=1e-6)
    levels=(4,8,32);refp,refm=b['s_plus'][:,:,13:],b['s_minus'][:,:,13:]
    eps=2*b['epsilon'][:,None,None]
    def response(p,m):
        return torch.cat(((p[:,:,:26]-m[:,:,:26])/.01,(p[:,:,26:]-m[:,:,26:])/.1),-1)/eps
    ref=response(refp,refm)
    zero={f'zero_R{h}':ref[:,:h].double().square().mean().sqrt().item() for h in levels}
    other=read(Path(read(R/'train/s23001_Full/completed.json')['attempt'])/'calibration.json')[-1]
    assert all(math.isclose(v,other[k],rel_tol=1e-7) for k,v in zero.items())
    points=read(a/'checkpoints.json')['points'];checks=read(a/'complete.json')
    result=[];probe=[]
    for j,p in enumerate(points):
        wmfile=a/f'wm_{j:02d}.pt';actorfile=a/p['file']
        for f in (actorfile,wmfile):assert sha(f)==checks[f.name]
        ck,wm=(torch.load(f,map_location=DEV,weights_only=True) for f in (actorfile,wmfile))
        assert ck['format']==NextFramePolicy.format_name
        pi=NextFramePolicy(ck,DEV).eval()
        eb=ck['probe']
        # Match the native exported policy and both closed-loop scoring scripts.
        # Keep the original, separate precision rule for WM calibration.
        previous=torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32=True
            out=pi(eb['obs'],eb['goal'],eb['next_q'])
        finally:
            torch.backends.cuda.matmul.allow_tf32=previous
        torch.testing.assert_close(out,eb['actions'],atol=.002,rtol=.002)
        probe.append(dict(point=j,max_diff=(out-eb['actions']).abs().max().item(),sha256=checks[p['file']],
                          actor_tf32=True,wm_tf32=torch.backends.cuda.matmul.allow_tf32))
        context=wm['sim_context'];weights=wm['dynamics']
        assert context['scale'].numel()==30 and bool((context['scale']>0).all())
        for key,v in [('action_offset',q0),('action_scale',scale)]:
            torch.testing.assert_close(weights[key].flatten(),v,rtol=1e-5,atol=1e-6)
        norm=(raw-context['mean'])/context['scale']
        dyn=Dynamics(rep,26,30,weights['action_scale'],weights['action_offset'],(2048,2048,2048)).to(DEV)
        dyn.load_state_dict(weights);dyn.eval()
        def roll(actions):
            u,x=aux,state
            result=[]
            for action in actions.unbind(1):
                u,x=dyn(x,action,u,norm)
                result.append(rep.joint_state(x))
            return torch.stack(result,1)
        plus=roll(b['a_plus']);minus=roll(b['a_minus'])
        err=response(plus,minus)-ref
        q2=((plus[:,:,:26]-refp[:,:,:26]).square()+(minus[:,:,:26]-refm[:,:,:26]).square()).double()/2
        row=dict(**p,policy_updates=j*500,blocks=116,weights_finite=finite_any((ck,wm)),finite=finite_any((q2,err)),**zero)
        if row['finite']:
            row.update(rmse32_rad=q2.mean().sqrt().item(),**{f'E_R{h}':err[:,:h].double().square().mean().sqrt().item() for h in levels})
        print(row,flush=True);result.append(row)
    assert len(result)==11
    write(a/'export_validation.json',probe)
    write(a/'calibration.json',result)
if __name__=='__main__': main(Path(sys.argv[1]))
