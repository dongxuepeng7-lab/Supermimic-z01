# 后空翻复查与 Z01 参数修订

2026-12-26　｜　主仓库 2fc0494　｜　旧视频 d81a94b

## 后空翻在哪一步失败

在本机找到的最接近样本是 RoboParty RP1 和 Unitree G1 对同一条 EEI_Back_Somersault_00006 的零样本评估。历史网页标明种子 0，RP1 使用从 G1 重定向的动作。它没有单独训练这条测试动作。未找到可以证明“只修改物理重力”那轮试验的启动记录或前后配置。

![RP1 与 G1 同步帧，依次为 3.00、3.50、3.70 秒](flip_frames.png)

[左侧 RP1 原视频](https://github.com/dongxuepeng7-lab/Supermimic-z01/blob/d81a94b0dd0643d15ae24e879d459b4ddeb31919/docs/static/videos/rp1_hd_flips.mp4)　·　[右侧 G1 原视频](https://github.com/dongxuepeng7-lab/Supermimic-z01/blob/d81a94b0dd0643d15ae24e879d459b4ddeb31919/docs/static/videos/g1_hd_flips.mp4)。蓝色为动作参考，实体为策略控制的机器人。两段视频可在仓库历史 d81a94b 的 docs/static/videos 下找到。

| 时刻 | RP1 全身位置偏差 | 画面观察 |
|---|---:|---|
| 2.80 s | 202 mm | 已经离地 |
| 3.00 s | 315 mm | 空中倒置 |
| 3.30 s | 251 mm | 躯干回转，接近地面 |
| 3.50 s | 226 mm | 落地屈身，参考即将起身 |
| 3.70 s | 526 mm | 实体明显后仰，参考站起。G1 随后能起身 |

**这条样本的关键失配出现在着地回正阶段。** 旧网页图注写作起跳失败，与这一条视频的画面不符。画面上的全身位置偏差不能代替终止量。旧评估用 CPU MuJoCo 和 ONNX，判负条件为骨盆高度误差超过 0.30 m 或重力方向误差超过 0.8。没有找到该样本的逐帧接触、关节力矩和终止标志，因此无法确定先触发了哪一项，也无法仅凭视频认定力矩饱和或重力是根因。

历史项目的 18 条翻腾测试含多种空翻。RP1 这组完成率为 0%，G1 约 6%。在失败样本中，旧网页报告参考骨盆上升中位数约 0.35–0.37 m，RP1 约 0.09–0.10 m。这个统计支持整组存在起跳不足，不能套用到上述单条动作。原 9,173 条训练片段仅有 7 条翻腾或侧手翻。后续加入 105 条额外翻腾、转体跳和鲤鱼打挺训练片段，G1 的 18 条翻腾测试从完成 1 条增至 10 条。该结果仅适用于这项 G1 对照。可在 d81a94b 的 docs/index.html 第 107–110、229–295 行及 7921ecb 的第 270–279 行核对。

## 物理重力与姿态误差

* 当前 Z01 的 163 条 LaFAN1 文件中，按根姿态 Rzz 小于零筛出 9 条。对应帧的根高度最高 0.533 m。没有找到上述动作名或可确认的空中后翻。此筛查不替代逐帧接触分析，详见 [动作筛查](motion_screen.csv)。
* R27 完成的 23001–23005 五份 SuperMimic 配置均为 (0, 0, −9.81) m/s²。本地训练的 src/partymimic/env.py 通过 make_sim 构造 mjlab 配置。src/partymimic/experiments/probe.py 中的零重力只用于自由体执行器接线测试。
* 复现时只在内存中将一份已编译的 Z01 模型临时设为 −4.905 m/s²。调用 make_sim(robot).mujoco.apply(model) 后，实测恢复至 −9.81 m/s²。只有 XML 改重力时，mjlab 初始化会覆盖该值。此检查未改动磁盘上的机器人模型，也不能推断旧 RP1 测试的实际重力。
* 当前训练使用骨盆高度误差阈值 0.25 m 和姿态矩阵 Rzz 差阈值 0.8，见 src/partymimic/mdp.py。后者描述机器人相对于参考的倾斜，与物理重力常数不同。

**定位下一步**　要验证改重力的影响，需要同一旧权重和同一重定向片段，在相同初始状态与判据下只改变实际物理重力。保存仿真器初始化后的重力、逐帧足底法向力、骨盆高度和竖直速度、躯干俯仰角速度、膝踝力矩及限幅值、两项终止量。重点比较起跳冲量和触地到回正期间的角速度。若参数只写在 XML，先确认最终生效值。保留标准重力作为比较基准。

## Z01 参数版本 R68

按提供的 [R68 四项修订来源](../sources/pairs_r68.json) 修订。旧 Full 和 B 各五个最终运行的配置哈希均指向原表和原响应数据。历史数据继续按原始零值解释，以下改动仅供新实验，未进行新一轮实机辨识或策略训练。

| 关节 | 参数 | 旧值 | 新值 |
|---|---|---:|---:|
| left_hip_pitch | 转子惯量 kg·m² | 0 | 0.012011 |
| left_hip_roll | 转子惯量 kg·m² | 0 | 0.023042 |
| right_hip_pitch | 转子惯量 kg·m² | 0 | 0.0103004 |
| left_ankle_pitch | 黏性阻尼 N·m·s/rad | 0 | 0.011343 |

[七关节逐项对照](joint_check.csv)　·　[输入与重力检查](check_inputs.json)　·　[回归测试](../../../tests/test_pairs_r68.py)

- 新参数在 release/ral/params_r68.csv，来源在 release/ral/sources/pairs_r68.json。130 行中只改了 4 行，A0 标称值、负载偏置、延迟和其余系数均未修改。7 个关节共 21 项在编译后的 MuJoCo 和世界模型中均与截图一致。
- 采用新参数重建 data/ral_pairs_r68，固定随机种子 73、每段 4 块、32 步、扰动幅度 0.01。拟合 400 块，校准 116 块。训练与校准的动作、分块、会话及正负命令未变，动力学响应已更新。测试集仅核验归档哈希，未用于拟合或选参。
- 现有 RA-L 接口选择新参数时，需同时指定下面两条路径。旧 R27 运行器固定了旧标签哈希，不能直接混用。Git 保存[响应数据指纹](response_manifest.json)，不含原始动作和派生 NPZ。以下命令使用项目根目录的本地资源，最后的复查脚本还需旧版响应数据。

```bash
# 仅在新目录生成 CPU MuJoCo 标签，保留已有版本
if [ ! -e data/ral_pairs_r68 ]; then
  .venv/bin/python -B tools/ral.py pairs --params release/ral/params_r68.csv \
    --motion_dir data/motions/z01_lafan_v2_clean --out data/ral_pairs_r68 \
    --horizon 32 --blocks-per-clip 4 --epsilon 0.01
fi
for group in B C; do
  .venv/bin/python -B tools/ral.py preflight --group "$group" \
    --params release/ral/params_r68.csv \
    --responses data/ral_pairs_r68/manifest.json \
    --motion_dir data/motions/z01_lafan_v2_clean
done
.venv/bin/python -B -m unittest tests.test_pairs_r68 tests.test_ral_experiments
.venv/bin/python -B release/ral/pairs_r68/check_inputs.py
```
