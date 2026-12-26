from pathlib import Path
import os, json, shutil, sys, csv, hashlib, zipfile
from statistics import median
root=Path(os.environ["D"])
run=Path(os.environ['T'])
tmp=Path(os.environ['W'])
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,rows):
    if not rows:return
    with p.open("w",newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
shutil.copytree(run/'B',root/'raw/B',dirs_exist_ok=True)
shutil.copyfile(tmp/'B.log',root/'raw/run.log')
shutil.copytree('configs/ral/ivg_continue',root/'configs/ral/ivg_continue',dirs_exist_ok=True)
for f in ['tools/z01_compare/ivg_continue.py','tools/z01_compare/ivg_continue_report.py',
          'tools/z01_compare/ivg_continue_plot.py','tools/z01_compare/robustness.py',
          'tests/test_ivg_continue.py']:
    dest=root/f
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(f,dest)
data=[r for p in sorted((root/'raw/B').glob('continue_*.csv')) for r in read(p)]
assert len(data)==77*8*5
summary=read(root/'results/B_summary.csv')
control={ (r['seed'],r['motion']): r for r in data if r['branch']=='0'}
assert len(control)==385
t=[float(r['planned_after_pulse_s']) for r in control.values() if r['reached']=='1']
n=len(t)
base=int(summary[0]['complete'])
outcomes=[]
for r in data:
    if r['branch']=='0': continue
    a=control[r['seed'],r['motion']]
    if a['complete']==r['complete']: continue
    outcomes.append({k:r[k] for k in ['seed','motion','force_N','branch','complete','cause','after_pulse_s','planned_after_pulse_s','rmse_rad','hold_rmse_rad']}|
                    {f'control_{k}':a[k] for k in ['complete','cause','after_pulse_s']})
save(root/'results/changed_vs_0N.csv',outcomes)
save(root/'results/failed_after_onset.csv',[r for r in data if r['reached']=='1' and r['complete']=='0'])
save(root/'results/failed_before_onset.csv',[r for r in control.values() if r['reached']=='0'])
lines=[]
for r in summary:
    force='0（重复）' if r['branch']=='7' else r['force_N']
    lines.append(f"| {force} | {r['survived_1s']} | {r['reached_end']} | {r['complete']} | {float(r['pooled_pct']):.2f}% | {r['retained']}/{base} | {r['lost']} | {r['gained']} |")
text=f"""# 受推后继续完成原动作

本轮对 ER-Mimic B 的五个原始冻结策略（23001–23005）进行复测。原始权重的 SHA-256 与上一轮一致，训练配置和权重未修改。这是仿真评估。原对齐版 SuperMimic 的一秒结果不能与下表直接比较，需在另一台工作站按同一规则重跑。

## 判定方法

每个试次从原始动作首帧开始，按参考步态预定的支撑相中点分支。各档从同一时刻的状态、求解器热启动量、历史观测和上一动作继续，沿同一参考片段逐帧执行。推力沿行进方向的左侧施加，持续 0.10 秒。程序逐步检查参考帧连续性。施力结束后不中途复位、不切片、不重新选择动作。

1. 必须到达计划施力时刻并执行完整的五个控制周期。每个周期 20 ms，包含 4 个 5 ms 物理步。0 N 对照经历同样长度的零力窗口。
2. 必须保持跟踪直至原动作最后一帧。根高度绝对误差超过 0.25 m 或姿态矩阵 Rzz 分量绝对误差超过 0.8 即触发终止。末帧同时触发终止也计为失败。非有限仿真值会导致整次核查报错。
3. 额外的跟踪检查用于排除仅仅站住的情况。在脉冲结束后的全部剩余参考帧上，26 个关节的实测角度 RMSE 必须严格小于把施力开始前最后一帧关节姿势保持不变所得到的 RMSE。两个误差在完全相同的参考帧上计算。保持姿势是数学基准，无需再模拟一条策略。它能排除轨迹误差过大的试次，但未直接判断任务意图或恢复到原有精度的时刻。

## 结果

原有 77 条步态包含 46 条行走、14 条跑步、17 条冲刺。共 385 个种子与动作组合，其中 {n} 个到达计划施力时刻，{385-n} 个在施力前中断。预定脉冲结束后还需跟踪的时长范围为 {min(t):.2f}–{max(t):.2f} 秒，中位数 {median(t):.2f} 秒。

| 推力 N | 存活 1 秒 | 到达末帧 | 通过全部条件 | 完成率 | 0 N 成功后仍完成 | 转为失败 | 转为成功 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

## 一秒存活判据遗漏了哪些失败

以种子 23002 的冲刺片段 `sprint1_subject4__seg005` 为例，施力窗口结束后还需执行 18.00 秒。两次 0 N 均完成。140 N 下机器人通过了一秒检查，却在 1.28 秒时因根高度误差超限而中断。另一个例子是种子 23001 的跑步片段 `run2_subject4__seg004`。两次 0 N 均完成剩余 52.78 秒，100 N 下在 2.50 秒时中断。新判据将这两次受推试次都记为失败。

在 140 N 下，无推力时能完成的 {base} 次中有 {summary[3]['retained']} 次仍完成，还有 {summary[3]['gained']} 次从未完成转为完成。仅重复 0 N 也有 {summary[7]['lost']} 次从完成转为未完成、{summary[7]['gained']} 次反向变化。总完成数接近时仍应核对逐动作结果。上述案例说明两个判据的区别，不能单独证明推力的因果效应，也不能据此判断与另一种策略的优劣。

## 如何读表

表中完成率按到达计划施力时刻的 {n} 个试次汇总。到达后即使在脉冲内失败也计入分母。0 N 主对照中有 {base} 个能完成原动作，“仍完成”列只看这一子集。另列从未完成转为完成的试次，避免只报失败或把净差全部归因于推力。主档为 0、60、100、140 N，200、300、400 N 为探索档。本轮所有推力共用一个 0 N 对照，另加同起点 0 N 重复分支用于检查数值波动，不重复计入主对照。

新条件在看到上一轮一秒存活率触顶后确定，属于新的探索性终点。表中的一秒计数也来自本轮，不能直接拼接历史一秒结果。末帧判定对长动作更严格，晚期失败也会计入。新增失败还可能受到并行仿真数值波动影响。跨方法配对以五个种子为单位，在双方均到达施力时刻的共同动作上比较；另报双方在 0 N 均完成的子集。

## 文件与复核

- raw/B 含五份逐试次 CSV 和对应的校验记录，共 3,080 行，其中 385 行只用于 0 N 重复性核查。
- results/B_summary.csv 中 pooled_pct 是本表汇总完成率，continuation_pct 是五个种子等权均值，all_start_pct 包含出发后推前失败。B_seeds.csv 提供逐种子数据。changed_vs_0N.csv 列出与主对照结局不同的试次；failed_after_onset.csv 记录脉冲开始后的中断或未通过跟踪检查；failed_before_onset.csv 只列一次每个推前失败组合。
- 在本资料包根目录运行下列命令可独立核对原始 CSV 并生成表格。第二条命令需要 Matplotlib。GPU 仿真重跑使用原项目环境与权重。

```bash
python3 tools/z01_compare/ivg_continue_report.py --base raw --out recheck
python3 tools/z01_compare/ivg_continue_plot.py recheck/B_summary.csv recheck/B_continuation
```

对照机回传结果单独解压后，在本资料包根目录合并。脚本核对配置、权重摘要、每一条动作的长度、分支和结局。合并时不使用历史一秒数据。

```bash
python3 tools/z01_compare/ivg_continue_report.py --base raw --method both --other-base /替换为解压目录/logs/z01_robustness/continue01 --out merged
```
"""
(root/'实验方法与结果.md').write_text(text)
print('\n'.join(lines))
files=[x for x in sorted(root.rglob('*')) if x.is_file() and x.name!='SHA256SUMS' and '__pycache__' not in x.parts]
(root/'SHA256SUMS').write_text(''.join(f'{sha(x)}  {x.relative_to(root)}\n' for x in files))
with zipfile.ZipFile(root.with_suffix('.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in files+[root/'SHA256SUMS']:z.write(p,p.relative_to(root.parent))
with zipfile.ZipFile(root.with_suffix('.zip')) as z:
    assert z.testzip() is None
    print(len(z.namelist()),'verified files')
