"""Validate the transfer before staging. Does not execute imported source or alter past runs."""
from launch import R,BASE,cfg,sha,read,write
from pathlib import Path,PurePosixPath
import tarfile,sys,json,hashlib
prior=BASE/'logs/z01_robustness/received/b283a3e5d38b944e/logs/z01_robustness/source_records'
roots={'/z01_compare_v1/':'bridge/','/project/supermimic/':'port/'}
def expectations():
    versions={}
    for s in cfg['seeds']:
        trial=read(prior/f's{s}/trial.json')
        assert trial['method']=='official_raw_wm_next_frame' and trial['seed']==s and trial['targets']==cfg['targets']
        d=trial['diagnostic']
        assert d['policy_updates']==5000 and d['warmup_steps']==64 and d['wm_num_batches']==5 and d['wm_batch_size']==d['policy_batch_size']==1024
        for p,h in trial['source_sha256'].items():
            key=next(prefix+p.split(r,1)[1] for r,prefix in roots.items() if r in p)
            assert versions.setdefault(key,h)==h
    assert len(versions)==13
    return versions
def check(src):
    filehash=sha(src)
    assert filehash==Path(str(src)+'.sha256').read_text().split()[0]
    data={};total=0
    with tarfile.open(src,'r:gz') as t:
        for f in t:
            key=f.name;path=PurePosixPath(key)
            assert f.isreg() and path.as_posix()==key and not path.is_absolute() and '..' not in path.parts and key not in data
            assert key=='audit.json' or path.parts[0] in ('port','bridge')
            total+=f.size
            assert 0<=f.size<=50000000 and total<2_000_000_000
            data[key]=t.extractfile(f).read()
    meta=json.loads(data.pop('audit.json'))
    actual={k:hashlib.sha256(v).hexdigest() for k,v in data.items()}
    assert meta['files']==actual
    expected=expectations()
    mismatches={k:dict(target=v,received=actual.get(k)) for k,v in expected.items() if actual.get(k)!=v}
    out=R/'5080'/filehash[:16]
    out.mkdir(parents=True,exist_ok=True)
    write(out/'receipt.json',dict(filehash=filehash,expected=expected,mismatches=mismatches,archive=str(src)))
    if mismatches:raise ValueError('See '+str(out/'receipt.json'))
    write(out/'audit.json',meta)
    for key,blob in data.items():
        target=out/key
        assert target.resolve().is_relative_to(out.resolve())
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha(target)==actual[key]
        else:
            with target.open('xb') as f:f.write(blob)
    print('Matched pinned sources',len(expected),'of',len(expected),'under',out)
if __name__=='__main__':
    if not __debug__:raise ValueError('No -O')
    if len(sys.argv)>1:check(Path(sys.argv[1]).resolve())
    else:print(len(expectations()),'source hashes required')
