# Z01 冻结策略零样本复测

从项目根目录执行。脚本只做仿真，未调用训练入口。B 的权重目录默认为 logs/z01_compare/received/5663d34e657a391a/train。每个 s2300X_B 目录含 trial.json、checkpoints.json、complete.json、policy_10.pt 与原始 evaluation_10.json。需保留原始记录以核对动作级差异。对齐版另用工作站评估包，不可替换为同目录旧 official 权重。

## 当前推扰评估采用原动作完成率

在固定的 77 条动态步态上，以支撑相中点为起始时刻，施力 0.10 秒。每个种子同时运行 0、60、100、140 N 主档，200、300、400 N 探索档，以及一个仅用于检查仿真波动的重复 0 N 分支。各档使用同一个起点和参考片段。

主结果为 `complete`。从推力开始到原动作末帧不得复位、换动作、跳帧或触发原高度和倾斜终止条件。为排除站定不动，脉冲结束后全部剩余帧的 26 关节角度 RMSE 还需低于固定受推前姿势的 RMSE。该检查衡量剩余全程平均表现，无法定位恢复时刻。`survived_1s` 仅作辅助指标。旧记录只跟踪一秒，不能用于追算新判据。

```bash
.venv/bin/python -u tools/z01_compare/ivg_continue.py
.venv/bin/python tools/z01_compare/ivg_continue_report.py
.venv/bin/python tools/z01_compare/ivg_continue_plot.py logs/z01_robustness/continue01/report/B/B_summary.csv logs/z01_robustness/continue01/report/B/B_continuation
```

每档汇总完成率以到达施力时刻的试次为分母。施力期间失败计入分母，施力前中断单独记录。另报 0 N 能完成的试次中有多少在各档仍能完成。多个推力档共用同一批起点，不可将各档当成独立种子。

对齐版工作站在原 IV-G 评估目录解压 `ER_Mimic_continue01_patch.tar.gz` 并执行 `bash run_continue.sh`。回传后另行解压，运行

```bash
.venv/bin/python tools/z01_compare/ivg_continue_report.py --method both --other-base /path/to/returned/logs/z01_robustness/continue01 --out output/ivg_continue_paired
```

跨方法逐种子比较双方都到达施力时刻的同一批动作，并在双方 0 N 均完成的子集上比较保持率。受推后完成率差与相对各自 0 N 的变化量差分别报告。

## 原始负载评估与早期一秒存活率复核

```bash
.venv/bin/python -u tools/z01_compare/robustness.py
.venv/bin/python -u tools/z01_compare/robustness_extension.py --schedule logs/z01_robustness/ivg01/B
.venv/bin/python tools/z01_compare/ivg_verify.py --method B --schedule logs/z01_robustness/ivg01/B
.venv/bin/python tools/z01_compare/ivg_report.py --out output/ivg_B_recheck
```

默认跳过有匹配脚本哈希和 CSV 哈希的完成项。变更策略或评估环境时使用单独副本，避免覆盖旧记录。仿真数值对并行环境数量和求解顺序可能敏感。以同批基准计算配对变化，保留每条动作的完成标记。0 N 主档和强推扰探索档分别产生新起点，不能直接拼接。

## 原始负载与早期一秒存活率的配对比较

先核查回传的原始配置、推理等价性、无扰动复测与校验文件。另一台机器需使用同一套分支时刻和下肢因子。确认通过后运行

```bash
.venv/bin/python tools/z01_compare/ivg_report.py --out output/ivg_paired --aligned-base /path/to/returned/logs/z01_robustness
```

两方法各有独立分母。matched_push.csv 仅用双方均到达推扰时刻的动作。matched_payload.csv 给出完成率差和下降量差，正值分别表示 B 完成率更高、B 下降更少。只有后者直接衡量相对衰减。一个策略的存活率即使达到上限，也不能单独支持比较结论。ivg_section.py 专用于 B 单组全存活阶段，收到对照数据后须按实际对比重写。
