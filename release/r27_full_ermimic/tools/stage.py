"""Build an isolated, opt-in R27 training source copy. Never edit the checkout trainer."""
from pathlib import Path
import difflib,hashlib,json,os
R=Path(__file__).resolve().parents[1]
root=R.parents[1]
f=Path('src/partymimic/train.py')
src=s=(root/f).read_text()
def edit(old,new):
    global s
    if s.count(old)!=1:raise ValueError(f'Source mismatch for {old}')
    s=s.replace(old,new)
edit('args = parser.parse_args()', '''parser.add_argument("--r27_fixed", action="store_true",help="R27 only: online WM plus frozen fit response labels, from scratch")
args = parser.parse_args()
if args.r27_fixed:
    if not (args.online_response and args.comparison_dir and args.paired_initialization and not args.paired_parent
            and args.response_horizon==4 and args.response_loss=="huber" and args.response_batch==128
            and args.response_every==5 and args.response_ramp_iters==250 and args.response_grad_ratio==.1
            and args.response_weight==(.05 if args.experiment_group=="C" else 0.) and args.wm_only_iters==0
            and args.iterations==5000 and args.wm_batches==5 and args.num_envs==1024 and args.warmup_steps==64):
        parser.error("Invalid R27 fixed-budget protocol")''')
edit('or not args.paired_parent:\n        parser.error("--online_response', 'or not (args.paired_parent or args.r27_fixed):\n        parser.error("--online_response')
i=s.index('        from partymimic.experiments.continuation import validate_native_pairs')
end=s.index('with model_rng(args.seed, "pi"',i)
edit(s[i:end],'''        if args.r27_fixed:
            if (args.response_manifest_sha256 != "75670f6b1729cb0b9eb9420950e089cba6c677ca0dcd236a5060ccdc05bf1302"
                    or response_data.count != 400 or response_data.horizon != 32 or args.synthetic_test):
                raise ValueError("R27 requires the archived, complete 400-block physics fit split")
            response_indices=None
            args.response_fit_total_blocks=args.response_fit_eligible_blocks=response_data.count
            args.r27_label_source=response_data.meta["backend"]
        else:
'''+''.join('    '+line for line in s[i:end].splitlines(keepends=True)))
edit('if args.experiment_group != "B" or args.max_hours', 'if (args.experiment_group != "B" and not args.r27_fixed) or args.max_hours')
edit('RESPONSE_LOG = open(os.path.join(args.log_dir, "native_response_metrics.csv"), "w")','RESPONSE_LOG = open(os.path.join(args.log_dir, "fixed_response_metrics.csv" if args.r27_fixed else "native_response_metrics.csv"), "w")')
edit('        torch.save({"pi": actor.state_dict(), "args": vars(args)}, path)','''        contents={"pi": actor.state_dict(), "args": vars(args)}
        if args.r27_fixed:
            contents.update(wm=wm.state_dict(), iteration=benchmark.next*500)
        torch.save(contents, path)''')
edit('        l, e8 = wm_update_g()', '''        l, e8 = wm_update_g()
        if args.r27_fixed:
            R27_BAD_WM.add_((~(torch.isfinite(l) & torch.isfinite(e8))).long())''')
edit('RESPONSE_COUNTER = [0]', '''R27_BAD_WM=torch.zeros((),dtype=torch.int64,device=dev)
R27_BAD_ACTOR=torch.zeros_like(R27_BAD_WM)
RESPONSE_COUNTER = [0]''')
edit('        agg["pi"].append(pl),', '''        if args.r27_fixed:
            R27_BAD_ACTOR.add_((~torch.isfinite(torch.stack([pl,vl,ir,gn,surv])).all()).long())
        agg["pi"].append(pl),'''.replace('torch.stack([pl,vl,ir,gn,surv])','torch.cat([v.reshape(-1) for v in (pl,vl,ir,gn,surv)])'))
edit('ckpt_wait(drain=True)  # every background', '''if args.r27_fixed:
    torch.cuda.synchronize()
    with open(os.path.join(args.log_dir, "numeric_audit.json"),"w") as file:
        json.dump(dict(nonfinite_policy_updates=int(NONFINITE),bad_wm_steps=int(R27_BAD_WM),
            bad_actor_steps=int(R27_BAD_ACTOR),wm_updates=RESPONSE_COUNTER[0],
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/1048576,
            peak_reserved_MiB=torch.cuda.max_memory_reserved()/1048576),file,indent=2)
ckpt_wait(drain=True)  # every background''')
compile(s,str(f),'exec')
(R/f).write_text(s)
(R/'phase0/trainer.patch').write_text(''.join(difflib.unified_diff(src.splitlines(True),s.splitlines(True),fromfile=str(f),tofile=str(R/f))))
files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'src').rglob('*.py')}
(R/'config/source.json').write_text(json.dumps(files,sort_keys=True,indent=2))
