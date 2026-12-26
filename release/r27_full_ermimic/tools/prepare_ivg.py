"""Stage protocol-preserving IV-G library copies for R27, without running any evaluation."""
from launch import R,BASE,write,sha
import shutil,difflib
src=BASE/'tools/z01_compare'; out=R/'tools/ivg27';schedule=R/'config/ivg27'
out.mkdir(exist_ok=True);schedule.mkdir(exist_ok=True)
prior=BASE/'logs/z01_robustness/ivg01/B'
for name in ('events.csv','lengths.json'):
    shutil.copyfile(BASE/'configs/ral/ivg_continue'/name,schedule/name)
assert sha(schedule/'events.csv')==sha(prior/'events.csv')=='8b93e7103c18319df1ac9adcf3d15caf3d81706260a77c235ef7b5178961ac3f'
for seed in range(23001,23006):
    name=f'link_factors_{seed}.csv';shutil.copyfile(prior/name,schedule/name)
adapter=BASE/'logs/z01_robustness/received/b283a3e5d38b944e/logs/z01_robustness/aligned_adapter.py'
assert sha(adapter)=='6ee4a592b8cfc65983db024adb567134c097fc4f3bf56b05435ad7c1b85db2d6'
shutil.copyfile(adapter,out/adapter.name)
diff=[]
def stage(name,end,edits):
    f=src/name
    # Omit standalone CLIs which defaulted to legacy checkpoint directories.
    s=f.read_text().split(end)[0];src_text=s
    for old,new in edits:
        assert old in s,(name,old)
        s=s.replace(old,new)
    compile(s,name,'exec')
    (out/name).write_text(s)
    diff.extend(difflib.unified_diff(src_text.splitlines(True),s.splitlines(True),fromfile=str(f.relative_to(BASE)),tofile=str((out/name).relative_to(BASE))))
def lookup(base,arm):return 'Path(json.loads(('+base+' / ("s%d_%s" % (seed, '+arm+')) / "completed.json").read_text())["attempt"])'
assert sha(src/'robustness.py')=='a390f84a4dea24b4c259ac62ae0032734d37948f87add9574bc778ce0bacc96c'
stage('robustness.py','@torch.no_grad()\ndef main()',[
('directory = root / f"s{seed}_{\'B\' if method == \'B\' else \'official\'}"','directory = '+lookup('root','method')),
('meta["method"] != ("B" if method == "B" else "official")','meta["method"] != method or method not in ("Full", "B", "SuperMimic")'),
('if method != "B":','if method == "SuperMimic":')])
newplan=('Path("configs/ral/ivg_continue")','Path(__file__).resolve().parents[2] / "config/ivg27"')
stage('ivg_continue.py','@torch.no_grad()\ndef main()',[
newplan,('OUT = Path("logs/z01_robustness/continue01")','OUT = PLAN.parents[1] / "disturbance"'),
('folder = args.root / f"s{seed}_{\'official\' if method == \'aligned\' else \'B\'}"','folder = '+lookup('args.root','method')),
('a390f84a4dea24b4c259ac62ae0032734d37948f87add9574bc778ce0bacc96c',sha(out/'robustness.py'))])
stage('ivg_continue_report.py','def summarize(', [newplan,('if method == "aligned"','if method == "SuperMimic"')])
(R/'phase0/ivg27.patch').write_text(''.join(diff))
write(R/'config/ivg27_manifest.json',{str(f.relative_to(R)):sha(f) for f in [*out.glob('*.py'),*schedule.glob('*.csv'),schedule/'lengths.json']})
