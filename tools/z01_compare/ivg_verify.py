"""Audit collision-free paired schedules and raw robustness outputs. No GPU needed."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(value, message):
    if not value:
        raise ValueError(message)


def check(base, schedule, method, seeds, high=False, only_push=False):
    folder = base / method
    events = read_rows(schedule / "events.csv")
    require(len(events)==77 and len(set(e["motion"] for e in events))==77, "event count")
    require(read_rows(folder/"events.csv")==events,"event schedule mismatch")
    forces = [0,200,300,400] if high else [0,60,100,140]
    all_records=[]
    for seed in seeds:
        identities=set()
        factors=read_rows(schedule/f"link_factors_{seed}.csv")
        require(len(factors)==163 and len(set(e["motion"] for e in factors))==163, "motion count")
        for row in factors:
            vals=[float(row[k]) for k in row if k!="motion"]
            require(len(vals)==12 and all(.799999<=x<=1.200001 for x in vals),"inertia factors")
        if not high and not only_push:
            require(read_rows(folder/f"link_factors_{seed}.csv")==factors,"inertia mismatch")
        for mode in (["push"] if high or only_push else ["push","payload"]):
            path=folder/f"{mode}_{seed}.csv"
            meta=json.loads(path.with_suffix(".json").read_text())
            require(meta["csv"]==digest(path), f"{path} SHA")
            require(meta["seed"]==seed and meta["method"]==method and meta["mode"]==mode, "file identity")
            require(meta["script"]==digest(Path(__file__).with_name("robustness.py")),"evaluator SHA")
            require(meta["params"]==digest(Path("release/ral/params.csv")),"plant SHA")
            require(meta["config"]==digest(Path("configs/ral/z01_supermimic_comparison_v1.json")),"config SHA")
            identities.add((meta["actor"],meta["adapter"]))
            rows=read_rows(path)
            count = len(events) if mode=="push" else 163
            require(len(rows)==4*count,"incomplete matrix")
            for i,row in enumerate(rows):
                level,clip=divmod(i,count)
                require(int(row["level"])==level and int(row["seed"])==seed and row["method"]==method,"row identity")
                require(int(row["n_angles"])==int(row["steps"])*26 and math.isfinite(float(row["sse_rad2"])),"angle accounting")
                if mode=="payload":
                    require(row["motion"]==factors[clip]["motion"],"payload motion")
                    require(int(row["payload_pct"])==[0,0,15,30][level] and int(row["inertia"])==int(level>0),"plant")
                    require(row["complete"] in ("0","1"),"completion")
                else:
                    e=events[clip]
                    require(all(row[k]==e[k] for k in ("onset","support","motion")),"push event")
                    require(row["reached"]==rows[clip]["reached"],"unpaired exposure")
                    require(int(row["force_N"])==forces[level],"force block")
                    ticks=int(row["pulse_frames"])
                    require(ticks==min(5,max(0,int(row["steps"])-int(e["onset"]))),"duration")
                    require(int(row["reached"])==int(ticks>0),"eligible")
                    require(abs(float(row["impulse_Ns"])-forces[level]*ticks*.02)<.0001,"impulse")
                    require(int(row["survived"])<=int(row["reached"]),"survival")
                    require(not int(row["survived"]) or int(row["steps"])==int(e["onset"])+55,"follow-up")
                    end=min(int(row["steps"]),int(e["next_td"]))
                    require(int(row["substeps"])==max(0,end-int(e["td"]))*4,"step denominator")
                    for key in row:
                        if key.endswith("_sat"):
                            require(0<=int(row[key])<=int(row["substeps"]),"saturation")
                        if key.endswith("_peak_Nm"):
                            require(0<=float(row[key])<=(330.001 if "knee" in key else 75.001),"torque")
            all_records.append((mode,seed,rows,meta))
        require(len(identities)==1,"actor switched across tests")
    return all_records


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--base",type=Path,default=Path("logs/z01_robustness"))
    cli.add_argument("--schedule",type=Path,default=Path("schedule"))
    cli.add_argument("--method",choices=["B","aligned"],default="aligned")
    cli.add_argument("--seeds",nargs="+",type=int,default=list(range(23001,23006)))
    cli.add_argument("--primary-only",action="store_true")
    cli.add_argument("--adapter",type=Path)
    opts=cli.parse_args()
    main=check(opts.base/"ivg01",opts.schedule,opts.method,opts.seeds)
    if not opts.primary_only:
        main+=check(opts.base/"ivg_high",opts.schedule,opts.method,opts.seeds,high=True)
    for seed in opts.seeds:
        require(len({rec[3]["actor"] for rec in main if rec[1]==seed})==1,"high-block checkpoint mismatch")
    if opts.method=="aligned":
        require(opts.adapter and all(x[3]["adapter"]==digest(opts.adapter) for x in main),"adapter SHA")
    for mode,seed,rows,meta in main:
        score="complete" if mode=="payload" else "survived"
        print(seed, mode, meta["actor"][:12], [sum(int(r[score]) for r in rows if int(r["level"])==i) for i in range(4)])
    print("OK",len(main),"files",sum(len(x[2]) for x in main),"episodes")
