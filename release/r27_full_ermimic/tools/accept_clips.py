"""Check the 5080 conversion bytewise and compare numerical data against the local conversion."""
from launch import R,BASE,cfg,read,write,sha
from pathlib import Path,PurePosixPath
import numpy as np,tarfile,sys,io,hashlib
def accept(path):
    conf=next((R/'5080').glob('config_*/bridge/data/z01_official_comparison_v1/task.json'))
    remote=read(conf); ref=remote['converted']
    root=BASE/'data/z01_official_comparison_v1'
    local=read(root/'task.json')
    assert set(ref)==set(local['converted']) and len(ref)==163
    assert all(remote[k]==local[k] for k in remote if k!='converted')
    dest=R/'5080'/'converted'/sha(path)[:16];dest.mkdir(parents=True,exist_ok=True)
    data={}
    with tarfile.open(path) as t:
        for item in t:
            if item.isdir():continue
            name=PurePosixPath(item.name).name
            assert name in ref and item.isreg() and name not in data and item.size<10**7
            raw=t.extractfile(item).read()
            assert hashlib.sha256(raw).hexdigest()==ref[name],name
            f=dest/name
            if not f.exists():
                with f.open('xb') as o:o.write(raw)
            assert sha(f)==ref[name] and sha(root/'clips'/name)==local['converted'][name]
            d={}
            with np.load(io.BytesIO(raw),allow_pickle=False) as theirs,np.load(root/'clips'/name,allow_pickle=False) as ours:
                assert set(ours.files)==set(theirs.files)
                for key in ours.files:
                    a=ours[key];b=theirs[key]
                    assert a.shape==b.shape and a.dtype==b.dtype
                    if a.dtype.kind in 'US':
                        assert np.array_equal(a,b)
                    else:
                        assert np.isfinite(a).all() and np.isfinite(b).all()
                        d[key]=float(np.max(np.abs(a.astype(float)-b.astype(float))))
            data[name]=d
    assert set(data)==set(ref)
    report=dict(input_file=str(path),archive_sha256=sha(path),count=len(data),root=str(dest),
                peak_absolute_difference={k:max(x[k] for x in data.values()) for k in next(iter(data.values()))},
                n_different={k:sum(x[k]!=0 for x in data.values()) for k in next(iter(data.values()))},per_clip=data)
    write(dest.parent/(dest.name+'.json'),report)
    print({k:v for k,v in report.items() if k!='per_clip'})
if __name__=='__main__':accept(Path(sys.argv[1]))
