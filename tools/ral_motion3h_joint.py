"""Explicit C-parent continuation entry point; preserve the original B-only trainer contract."""
import json
from pathlib import Path
import runpy
import torch
from partymimic.experiments.parameters import sha256


def validate_c_parent(path,args):
    ck=torch.load(path,map_location='cpu',weights_only=False);old=ck['args']
    if old.get('experiment_group')!='C' or old.get('wm_fit_source')!='online':
        raise ValueError('This new continuation entry point requires an online C parent')
    if any(k not in ck for k in ('wm','pi','pi_live','critic','iteration','sim_steps')):
        raise ValueError('Incomplete C parent')
    keys=('robot','seed','num_envs','interface','hist','goal_frames','wm_hidden',
          'wm_structured','friction_speed','wm_amp','amp','enc_hidden','dec_hidden',
          'pi_ref_skip','ref_enc','xattn_dim','xattn_heads','kp_skip','kp_aux',
          'horizon','wm_window','std_scale','contact_reward','joint_velocity_penalty',
          'joint_velocity_margin','gamma','pi_ema','wm_opt','pi_opt')
    for key in keys:
        if old.get(key)!=getattr(args,key):raise ValueError('Changed C parent setting: '+key)
    if old.get('parameter_manifest_sha256')!=sha256(args.parameter_manifest):
        raise ValueError('Parent parameters differ')
    meta=json.loads(Path(args.response_manifest).read_text())
    if meta.get('teacher_checkpoint_sha256')!=sha256(path):raise ValueError('Native pairs use another teacher')
    motions={p.name:sha256(p) for p in sorted(Path(args.motion_dir).glob('*.npz'))}
    if meta.get('motion_hashes')!=motions:raise ValueError('Native pairs use another motion library')
    return ck


def main():
    import partymimic.experiments.continuation as continuation
    # Scoped to this separate process. All native-pair backend/runtime checks in
    # the original trainer still run; no checkpoint or parent group is relabeled.
    continuation.validate_parent=validate_c_parent
    runpy.run_module('partymimic.train',run_name='__main__')


if __name__=='__main__':main()
