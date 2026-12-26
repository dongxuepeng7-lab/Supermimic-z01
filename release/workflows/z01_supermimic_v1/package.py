import hashlib,tarfile,os,pathlib,json,subprocess
p=pathlib.Path
archive=p('release/ral/z01_compare_5080_v1.tar.gz')
code={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p("src").rglob("*.py"))}
meta=dict(source_sha256=hashlib.sha256(json.dumps(code,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
          base_git_revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
p("tmp/z01_supermimic_v1/source.json").write_text(json.dumps(meta,indent=2))

paths=[p(k) for k in ('pyproject.toml','uv.lock','README.md','LICENSE','THIRD_PARTY_NOTICES.md',
    'scripts/z01_compare.sh','configs/ral/z01_supermimic_comparison_v1.json','docs/z01_compare_run.md',
    'release/ral/params.csv','release/ral/sources/joint_parameter_summary_20261120.json',
    'release/ral/online_night_protocol_v1.json','assets/hhtools_robots/z01/z01.urdf')]
for folder in ['src','tools/z01_compare','assets/z01','Z01_v1.6_whole_body','data/ral_pairs_v1','data/motions/z01_lafan_v2_clean']:
    paths.extend(x for x in p(folder).rglob('*') if x.is_file() and '__pycache__' not in x.parts and
                 x.suffix not in ('.pyc','.usd') and (folder!='src' or x.suffix=='.py'))
with tarfile.open(str(archive)+'.tmp','w:gz',compresslevel=5,dereference=True) as t:
    t.add("tmp/z01_supermimic_v1/source.json",arcname="z01_compare_v1/release/ral/z01_comparison_source.json")
    for x in sorted(paths):t.add(x,arcname=str(p('z01_compare_v1')/x),recursive=False)
os.replace(str(archive)+'.tmp',archive)
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_suffix('.gz.sha256').write_text(f'{digest}  {archive.name}\n')
with tarfile.open(archive,'r:gz') as t:
    assert len(t.getmembers())==len(paths)+1
    for x in paths:
        if hashlib.sha256(t.extractfile(str(p('z01_compare_v1')/x)).read()).digest()!=hashlib.sha256(x.read_bytes()).digest():raise ValueError(x)
print(archive,archive.stat().st_size,len(paths),digest)
