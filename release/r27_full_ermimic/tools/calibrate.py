"""Offline, gradient-free evaluation on a fixed set of 116 calibration blocks. No locked test data."""
from pathlib import Path
import sys,math
import torch
from launch import R,cfg,read,write,sha
from partymimic.experiments.cli import load_context
from partymimic.experiments.response import ResponseData,paired_predictions
from partymimic.mdp import unflatten_state
@torch.no_grad()
def calc(wm,data,layout):
    b=data.data
    plus,minus=paired_predictions(wm,b,layout.normalize)
    tp,tm=unflatten_state(b['s_plus']),unflatten_state(b['s_minus'])
    e=2*b['epsilon'][:,None,None]
    def response(p,m):
        return torch.cat(((p[4]-m[4])/data.q_scale,(p[5]-m[5])/data.v_scale),-1)/e
    ref=response(tp,tm)
    err=response(plus,minus)-ref
    q2=((plus[4]-tp[4]).square()+(minus[4]-tm[4]).square()).double()/2
    if not all(torch.isfinite(t).all().item() for t in (q2,err,ref)):
        return {'finite':False}
    return dict(finite=True,rmse32_rad=q2.mean().sqrt().item(),
                **{f'E_R{h}':err[:,:h].double().square().mean().sqrt().item() for h in (4,8,32)},
                **{f'zero_R{h}':ref[:,:h].double().square().mean().sqrt().item() for h in (4,8,32)})
def main(trial):
    i=cfg['inputs'];params=i['params'];manifest=i['response_manifest_for_local_B']
    torch.manual_seed(0)
    res=[]
    clock=read(trial/'checkpoints.json')
    for n,point in enumerate(clock['points']):
        f=trial/point['file']
        if sha(f)!=read(trial/'complete.json')[point['file']]:raise ValueError('Checkpoint hash mismatch')
        ck,robot,layout,wm=load_context(f,params,device='cuda:0')
        assert ck['iteration']==point['iteration']
        valid=all(torch.isfinite(t).all().item() for k in ('pi','wm') for t in ck[k].values() if t.is_floating_point())
        if n==0:
            d=ResponseData(manifest,'cal',robot,layout,sha(params),'cuda:0')
            assert d.count==116 and d.horizon==32 and d.q_scale==.01 and d.v_scale==.1
        row=dict(**point,blocks=d.count,weights_finite=valid,**calc(wm,d,layout))
        print(row,flush=True)
        res.append(row)
        write(trial/'calibration.json',res)
    assert len(res)==11
if __name__=='__main__':main(Path(sys.argv[1]))
