"""Safely verify 5080 configuration supplement and compare it to local inputs."""
from launch import R,BASE,cfg,sha,read,write
from verify5080 import prior,expectations
import tarfile,sys,hashlib,json
from pathlib import Path,PurePosixPath
def check(src):
    h=sha(src);assert h==Path(str(src)+'.sha256').read_text().split()[0]
    assert h=='37156997bb68fd6ff583f0a458f44fd01595e87cb4c0b66b110ed7e9f3b15518'
    out=R/'5080'/('config_'+h[:16]);out.mkdir(exist_ok=True)
    content={}
    with tarfile.open(src,'r:gz') as tf:
        for m in tf:
            p=PurePosixPath(m.name)
            assert m.isfile() and not p.is_absolute() and '..' not in p.parts and str(p)==m.name and m.name not in content
            assert m.name in ['R27_README.txt','R27_CONFIG_SHA256SUMS'] or p.parts[0] in ['reference','port','bridge']
            content[m.name]=tf.extractfile(m).read()
    files={k:hashlib.sha256(v).hexdigest() for k,v in content.items()}
    sums={row[66:]:row[:64] for row in content['R27_CONFIG_SHA256SUMS'].decode().splitlines()}
    assert sums=={k:v for k,v in files.items() if k!='R27_CONFIG_SHA256SUMS'}
    for k,v in content.items():
        f=out/k
        assert f.resolve().is_relative_to(out.resolve())
        f.parent.mkdir(exist_ok=True,parents=True)
        if not f.exists():
            with f.open('xb') as s:s.write(v)
        assert sha(f)==files[k]
    checks={}
    for name,hf in files.items():
        peer=None
        if name.startswith('bridge/'):peer=BASE/name[7:]
        if name.startswith('reference/'): peer=prior/('/'.join(name.split('/')[-2:]))
        if name.endswith('z01/control.json') and name.startswith('port/'):peer=BASE/'assets/z01/control.json'
        if peer is None:continue
        checks[name]=dict(remote=hf,local=sha(peer) if peer.is_file() else None,match=peer.is_file() and sha(peer)==hf)
    task=read(out/'bridge/data/z01_official_comparison_v1/task.json')
    clips={p.name:sha(p) for p in (BASE/'data/z01_official_comparison_v1/clips').glob('*.npz')}
    disagree=[n for n,v in task['converted'].items() if v!=clips.get(n)]
    sources=expectations()
    check=dict(archive=str(src),sha256=h,manifest_count=len(sums),source_files_present=[k for k in sources if k in files],
               required_sources_sha256='9ad66f2c22ab72a53500732d7a2eb1486c2b9e48fee60783907d87f2b6d18712',
               reference_files_matched=sum(z['match'] for k,z in checks.items() if k.startswith('reference/')),
               converted_count=len(task['converted']),local_clips=len(clips),different_clips=disagree,local_diffs=[k for k,z in checks.items() if not z['match']],checks=checks)
    write(out/'receipt.json',check)
    print({k:v if not isinstance(v,list) else (len(v),v[:8]) for k,v in check.items() if k!='checks'})
    return out
if __name__=='__main__':check(Path(sys.argv[1]))
