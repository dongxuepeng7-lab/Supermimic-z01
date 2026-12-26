"""Use the archived paired_ff_train worker. Add matching WM exports, no update changes."""
from pathlib import Path
import sys,json,time
run=Path(sys.argv[1]).resolve()
trial=json.loads((run/'trial.json').read_text())
assert trial['implementation']=='official_raw_wm_next_frame' and trial['aligned_sources_verified']
import torch
import next_frame_trial as ff
import paired_ff_train as upstream
import supermimic
assert Path(supermimic.__file__).resolve().is_relative_to(Path.cwd().parent/'port/src')
assert Path(ff.__file__).resolve().is_relative_to(Path.cwd()/'tools/z01_compare')
class LocalOutput:
    def __truediv__(self,key):
        assert key=='s'+str(trial['seed'])
        return run
upstream.OUT=LocalOutput()
export=ff.write_upstream
def save_wm(path,runner):
    export(path,runner)
    wmfile=path.parent/(path.stem.replace('policy_', 'wm_')+'.pt')
    tmp=wmfile.with_suffix('.tmp')
    with tmp.open('xb') as f:torch.save(runner._wm.bundle(),f)
    tmp.replace(wmfile)
ff.write_upstream=save_wm
upstream.train(trial['seed'])
torch.cuda.synchronize()
(run/'peak.json').write_text(json.dumps(dict(peak_allocated_MiB=torch.cuda.max_memory_allocated()/1048576,peak_reserved_MiB=torch.cuda.max_memory_reserved()/1048576)))
