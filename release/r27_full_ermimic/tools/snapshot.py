"""Small immutable result snapshot. Skip compiled caches, assets and model binaries."""
from launch import R,sha,read,cfg
import sys,tarfile,csv,json,io,hashlib
from pathlib import Path
def pack():
    name=sys.argv[1]
    assert name.replace('_','').isalnum()
    target=R/(name+'.tar.gz')
    assert not target.exists()
    items=[]
    for pattern in ['README.md','summary_r27.md','ablation_findings.md','ablation_seed_pairs.csv','ablation_per_clip.csv','timing_audit.csv','5080/配置包核查.md','5080/config_*/receipt.json','5080/转给5080.md','tools/*.py','tools/ivg27/*.py','config/ivg27/*','src/partymimic/**/*.py','local_endpoints.json','phase1_gate.json','phase1_calibration.csv','metrics_per_seed.csv','checkpoint_metrics.csv','paired_statistics.csv','disturbance_results.csv','config/*.json','phase0/*','figures/*','tolerance/*.csv','tolerance/summary.json','tolerance/diagnosis.md','disturbance/*/*.csv','disturbance/*/*.json']:
        items.extend(R.glob(pattern))
    for pattern in ['5080/交接核验.md','5080/receipt_all.json','5080/R27_VERIFY.json','5080/converted/*.json',
                    '5080/9ad*/audit.json','5080/9ad*/receipt.json',
                    '5080/config_*/reference/raw_wm_next_frame_5seeds/s*/trial.json',
                    '5080/config_*/reference/raw_wm_next_frame_5seeds/s*/official_config.json',
                    '5080/config_*/reference/raw_wm_next_frame_5seeds/s*/training_summary.json',
                    'aligned/preflight/untimed_*/*.json','disturbance/validated.json',
                    'aligned/preflight/export1024_*/*.json','aligned/preflight/export1024_*/probe_audit.jsonl',
                    'train/s23001_SuperMimic/attempt_20261222_233251/*.json',
                    'train/s23001_SuperMimic/attempt_20261222_233251/console.log',
                    'phase2_completed.json','aligned/bridge/src/partymimic/evaluate.py',
                    'aligned/bridge/src/partymimic/experiments/official_policy.py',
                    'aligned/bridge/tools/z01_compare/*.py']:
        items.extend(R.glob(pattern))
    for pattern in ['timing_repeat/accepted.json','timing_repeat/run*/s*/completed.json',
                    'timing_repeat/run*/s*/attempt_*/*.json','timing_repeat/run*/s*/attempt_*/*.jsonl',
                    'timing_repeat/run*/s*/attempt_*/gpu.csv','retime.log']:
        items.extend(R.glob(pattern))
    with (R/'metrics_per_seed.csv').open() as f: rows=list(csv.DictReader(f))
    for row in rows:
        a=R/row['attempt']
        items.append(a.parent/'completed.json')
        for p in ['training_summary.json','official_config.json','export_validation.json',
                  'peak.json','training.jsonl','console.log','score.log','calibrate.log','curve_scoring.log','probe_audit.jsonl']:
            if (a/p).is_file(): items.append(a/p)
        for pattern in ['local/args.json','local/run.json','local/numeric_audit.json','local/fixed_response_metrics.csv','local/train_log.csv','local/train_metrics.csv','evaluation_*.json','checkpoints.json','complete.json','gpu.csv','trial.json','audit.json','calibration.json','process.json']:
            items.extend(a.glob(pattern))
    with tarfile.open(target,'x:gz') as t:
        hashes={}
        for path in sorted(set(items)):
            assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(R)
            key=str(path.relative_to(R))
            entry=tarfile.TarInfo(key); data=path.read_bytes(); entry.size=len(data)
            t.addfile(entry,io.BytesIO(data)); hashes[key]=hashlib.sha256(data).hexdigest()
        checks=''.join(f'{v}  {k}\n' for k,v in hashes.items()).encode()
        u=tarfile.TarInfo('SHA256SUMS');u.size=len(checks);t.addfile(u,io.BytesIO(checks))
    with tarfile.open(target,'r:gz') as t:
        for k,h in hashes.items():assert hashlib.sha256(t.extractfile(k).read()).hexdigest()==h
    target.with_suffix('.gz.sha256').write_text(sha(target)+'  '+target.name+'\n')
    print(target,len(hashes),'files',target.stat().st_size,'bytes')
if __name__=='__main__':pack()
