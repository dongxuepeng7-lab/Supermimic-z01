"""Run at the project root. No training, no edits to any robot or archived data."""
import csv, json
from pathlib import Path
import numpy as np
from partymimic.env import make_sim
from partymimic.experiments.cli import common_robot, preflight
from partymimic.experiments.parameters import sha256
from partymimic.experiments.response import ResponseData
from partymimic.dr import XiLayout
from partymimic.robot import get_robot

out = Path("output/pairs_r68_check")
out.mkdir(parents=True, exist_ok=True)
p = Path("release/ral/params_r68.csv")
pairs = Path("data/ral_pairs_r68/manifest.json")
old = Path("data/ral_pairs_v1/manifest.json")
r = common_robot(p)
m = r.robot_cfg().build().compile()
gravity = {"compiled": m.opt.gravity.tolist()}
# Modify a temporary in-memory model to see whether the simulator overrides XML.
m.opt.gravity[2] = -4.905
gravity["before_apply_example_only"] = m.opt.gravity.tolist()
make_sim(r).mujoco.apply(m)
gravity["after_apply"] = m.opt.gravity.tolist()
assert gravity["after_apply"] == [0., 0., -9.81]
info = {"params_sha256": sha256(p), "manifest_sha256": sha256(pairs), "gravity_m_s2": gravity}
for flag in sorted(Path("runs/r27_full_ermimic/train").glob("s*_SuperMimic/completed.json")):
    cfg = Path(json.loads(flag.read_text())["attempt"])/"official_config.json"
    gravity[flag.parent.name] = json.loads(cfg.read_text())["env"]["sim"]["mujoco"]["gravity"]
meta = json.loads(pairs.read_text())
prev = json.loads(old.read_text())
assert meta["motion_hashes"] == prev["motion_hashes"]
assert meta["seed"] == prev["seed"]
for group in ("B","C"):
    a = preflight(p, "data/motions/z01_lafan_v2_clean", group, pairs)
    assert a["ready"] and a["motions"] == meta["motion_hashes"]
    info[group] = {k:a[k] for k in ("ready","enabled_parameters","motion_count")}
for key, v in meta["splits"].items():
    assert v["session_ids"] == prev["splits"][key]["session_ids"]
    assert sha256(pairs.parent/v["file"]) == v["sha256"]
    if key=="test":
        continue  # integrity only, never load test labels
    ds = ResponseData(pairs,key,r,XiLayout(r,"cpu"),sha256(p))
    with np.load(old.parent/prev["splits"][key]["file"],allow_pickle=False) as base:
        unchanged = [k for k in base.files if np.array_equal(base[k],ds.arrays[k])]
    assert {"block_id","session_id","a_plus","a_minus"} <= set(unchanged)
    assert "s_plus" not in unchanged and "s_minus" not in unchanged
    info[key] = dict(count=ds.count,horizon=ds.horizon,unchanged_arrays=unchanged)
with (out/"joint_check.csv").open("w",newline="",encoding="utf-8-sig") as f:
    wr = csv.writer(f)
    wr.writerow(["joint","parameter","unit","archived","R68","compiled","changed"])
    with open("release/ral/params.csv") as f1,p.open() as f2:
        for b,n in zip(csv.DictReader(f1),csv.DictReader(f2),strict=True):
            if n["enabled"]!="1": continue
            j = n["joint_id"]
            val = float(getattr(m,n["repo_key"])[m.jnt_dofadr[m.joint(j).id]])
            assert val==float(n["effective_A"])
            wr.writerow([j,n["param_id"],n["unit"],b["effective_A"],n["effective_A"],val,int(val!=float(b["effective_A"]))])
info["motion_screen"] = []
with (out/"motion_screen.csv").open("w",newline="",encoding="utf-8-sig") as f:
    wr = csv.writer(f)
    wr.writerow(["clip","frames","min_root_Rzz","inverted_frames","max_root_z_when_inverted_m"])
    for path in sorted(Path("data/motions/z01_lafan_v2_clean").glob("*.npz")):
        pos,q,_,fps = get_robot("z01").load_motion(str(path))
        q = q/np.linalg.norm(q,axis=1,keepdims=True)
        up = 1-2*(q[:,1]**2+q[:,2]**2)
        neg=up<0
        zmax=float(pos[neg,2].max()) if neg.any() else None
        wr.writerow([path.name,len(up),float(up.min()),int(neg.sum()),zmax])
        if neg.any():
            info["motion_screen"].append(dict(clip=path.name,max_inverted_height_m=zmax))
(out/"check_inputs.json").write_text(json.dumps(info,indent=2)+"\n")
print(json.dumps(info,indent=2))
