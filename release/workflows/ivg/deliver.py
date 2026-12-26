import csv,json,hashlib,shutil,zipfile
from pathlib import Path
out=Path('output/ER_Mimic_IVG_20261217')
data=out/'results'
logs=Path("logs/z01_robustness")
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
s=json.loads((data/"B_summary.json").read_text())
audit=[r for r in read(data/"B_audit.csv") if r["test"]=="payload"]
pushes=read(data/"B_push.csv")
payloads=read(data/"B_payload.csv")
def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
for key in ('ivg01','ivg_high'):
 shutil.copytree(logs/key,out/'raw'/key,dirs_exist_ok=True)
for p in ('b_run.log','high.log'):
 shutil.copyfile(Path('tmp/ivg')/p,out/'raw'/p)
for tool in ['robustness.py','robustness_extension.py','ivg_report.py','ivg_section.py','ivg_verify.py']:
 path=Path("tools/z01_compare")/tool
 (out/path).parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(path,out/path)
qa=out/'qa'
qa.mkdir(exist_ok=True)
for p in ('payload_23001.csv','payload_23001.json'):
 shutil.copyfile(logs/'probe/B'/p,qa/p)
shutil.copyfile(Path("tmp/ivg/start.py"),qa/'preflight_evaluator.py')
assert sha(qa/'preflight_evaluator.py')==json.loads((qa/'payload_23001.json').read_text())['script']
d=Path("logs/z01_compare/received/5663d34e657a391a/train")
with (qa/'archived_completion.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['seed','motion','complete','checkpoint_sha256','evaluation_sha256'])
 for seed in range(23001,23006):
  parent=d/f's{seed}_B'
  ck=sha(parent/'policy_10.pt')
  e=parent/'evaluation_10.json'
  digest=sha(e)
  for r in json.loads(e.read_text())['episodes']: w.writerow([seed,r["motion_id"],r["complete"],ck,digest])
def loadrow(label,name):
 m=s[name]
 return f"| {label} | {m['count']}/815 | {m['completion_pct']['mean']:.2f} ± {m['completion_pct']['sd']:.2f} | {-m['loss_pp']['mean'] if m['loss_pp']['mean'] else 0:+.2f} |"
def ci(name):
 m=s[name]['loss_pp']
 return f"［{-m['hi']:+.2f}，{-m['lo']:+.2f}］"
def pushrow(block,f):
 m=s[block][str(f)]
 return f"| {f} | {m['survived']}/{m['reached']} | {100*m['survived']/m['eligible']:.2f}% | {m['knee_pitch_pct']['mean']:.3f}% | {m['ankle_pitch_pct']['mean']:.2f}% | {m['ankle_roll_pct']['mean']:.2f}% |"
def pushtable(block,forces):
 return '\n'.join(['| 推力 N | 存活 / 受推时仍在跟踪 | 从起跑计 | 支撑膝 | 踝俯仰 | 踝侧摆 |','|---:|---:|---:|---:|---:|---:|']+[pushrow(block,f) for f in forces])
def intas(key):return '、'.join(r[key] for r in audit)
text=f"""# ER-Mimic B 冻结策略鲁棒性复测

**当前仅有 B 组结果。** 3090 上完成了载荷 3,260 回合、主推扰 1,540 回合、探索性强推扰 1,540 回合。原论文 IV-F 的对齐版 SuperMimic 仍需另一台机器评估。早期移植版未进入任何对照。以下数据不能支持 B 优于该基线或饱和补偿具有因果优势。

**参数版本核对**　原稿表 II 与冻结 B 的 release/ral/params.csv 有四项差异。左髋俯仰、左髋侧摆、右髋俯仰的 armature 和左踝俯仰 damping 在表中依次为 0.012011、0.023042、0.0103004 和 0.0113430，归档配置均为 0。IV-G 全部工况沿用归档参数，并在正文标明这四项差异。未修改原稿表 II 或训练参数。另一台机器须用包内同一份参数表。提交前须核实其他章节的参数来源。

## 1　负载与下肢惯量

| 物理条件 | 完成 / 起跑 | 五种子完成率均值 ± 样本标准差（%） | 相对本次基准变化（百分点） |
|---|---:|---:|---:|
{loadrow('本次无扰动','Reference')}
{loadrow('仅扰动惯量','Inertia')}
{loadrow('惯量扰动与 +15% 躯干质量','15%')}
{loadrow('惯量扰动与 +30% 躯干质量','30%')}

- 额外质量按躯干 waist_pitch_link 的 13.87295 kg 计算。在该连杆原质心处增加 2.081 或 4.162 kg 点质量，整机由约 65.47 kg 变为 67.55 或 69.63 kg。未模拟背包偏置引起的质心移动。
- 双侧髋、膝、踝共 12 根连杆。每个种子、动作、连杆独立抽取均匀因子 U[0.8,1.2]，三个主惯量同乘一个因子。各负载档共用同一组因子，跨方法直接复用 CSV。每个种子每条动作只有一次惯量抽样。
- 每个策略从同一批 163 条参考动作的首帧起跑。控制周期 20 ms，物理步长 5 ms。根高度绝对误差超过 0.25 m 或旋转矩阵 Rzz 绝对误差超过 0.8 时终止。仿真器内启用已辨识驱动参数，策略冻结，无在线辨识或更新。零样本指新工况，动作库在原训练阶段可见。
- 与无扰动配对的变化按五个种子计算。+15% 与 +30% 的描述性 95% t 区间分别为 {ci('15%')} 和 {ci('30%')} 个百分点。仅 5 个配对，区间没有覆盖所有数值复现误差。与仅扰动惯量相比，变化分别为 {-s['15%']['loss_vs_inertia_pp']['mean']:+.2f}、{-s['30%']['loss_vs_inertia_pp']['mean']:+.2f} 个百分点。
- 23001–23005 的历史完成数依次为 {intas('archive')}。本次同步基准为 {intas('repeat')}。815 个动作与种子组合中有 {sum(int(r['changed_flags']) for r in audit)} 个完成标记不一致。首种子另一次开发期复测为 141，计入独立核查目录，主分析统一采用最终脚本的完整五种子批次。差异原因尚未分离，不能把微小变化解释为确定的载荷效应。

## 2　水平推扰与力矩上限

主推扰共用一个分支起点。0 N 列代表到达计划施力时刻的无推力对照。饱和列为支撑腿单步时间占比。

{pushtable('ivg01',[0,60,100,140])}

在首种子主档存活率触顶后，独立追加以下探索档。它有自己的 0 N 复测，不能与主档拼接为共享起点的单条曲线。

{pushtable('ivg_high',[0,200,300,400])}

- 91 条 walk、run、sprint 中，46 条走、14 条跑、17 条冲刺满足规则。参考足踝高度低于该段第 5 百分位加 15 mm、水平速度低于 0.5 m/s 时视为接触。选第一个满足条件的完整参考步，落足距起点至少 0.5 s，至对侧下一次落足间隔 8–40 个控制周期。支撑相中点对侧离地，前后 11 帧平均水平根速度模长至少 0.5 m/s，脉冲在该支撑步内结束，留足 1 s 观察。采用参考相位，未用实际接触力确认支撑。
- 施力前从 0 N 分支复制仿真状态、求解器热启动量、上一动作、策略历史和累积读数。沿参考运动左垂线方向按各刚体质量比例在其质心施力，关于全身质心的净力矩为零。每次持续 0.10 s，主档冲量为 0、6、10、14 N·s。记录实际写入的冲量并校验。
- 存活指施力结束后再跟踪 1 s 仍未触发终止。分母为到达计划施力时刻的试次，另报从全部 385 次起跑计的比例。该指标不衡量整段完成，也不能证明误差回到推扰前水平。
- 参考支撑足落地至对侧落地定义为一步，含推前部分。每 5 ms 读 qfrc_actuator，绝对值距物理限幅不超过 0.0001 N·m 即计入饱和。膝限幅 330 N·m，踝两轴各 75 N·m。先逐步求比例，再在每个种子内按步等权，最后按种子等权。无推扰与各推力档的支撑膝和踝俯仰均有独立输出。膝饱和很少，踝俯仰更常触限。短时存活率触顶，单凭实测饱和无法判定学习模型是否高估响应。

## 3　如何使用文件

- manuscript 含与 IV-F 章序相符的投稿版英文稿和新增 robustness.tex。原始论文文件未修改。results 含主图与探索图、每种子数据和审计表。raw 含逐动作记录和实际日程。qa 保存历史完成标记和开发期首种子的复测，均不混入正式结果。
- 对照工作站使用随附的 aligned_kit 和 PROMPT_ZH.md。已对包做独立解压、校验、模型构建和载荷检查。对齐版真实推理适配器需由对照机器按实际原代码提供。
- 本机在原项目根目录执行以下命令。保留原始日志，若需独立复核请在新目录运行。回传包单独解压，在合并前核对 provenance.md、适配器、源版本、五个权重哈希、无扰动复测和硬件；不同设备的数值偏差仍需报告。

```bash
.venv/bin/python tools/z01_compare/ivg_verify.py --method B --schedule logs/z01_robustness/ivg01/B
.venv/bin/python tools/z01_compare/ivg_report.py --out output/ivg_B_recheck
.venv/bin/python tools/z01_compare/ivg_report.py --out output/ivg_paired --aligned-base /替换为回传解压目录/logs/z01_robustness
```

合并脚本以种子配对，载荷下降量取各自复测基准减工况完成率。matched_loss_summary.csv 中正值表示 B 下降更少。matched_push.csv 仅统计两方法均到达施力时刻的共同动作，另保留每种方法全起跑与自身到达分母。系统间差异仍不能单独归因于饱和或摩擦项。
"""
(out/'说明与结果.md').write_text(text)
print(text[:510])
