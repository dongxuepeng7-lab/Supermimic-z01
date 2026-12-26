## 五种子消融结论

对 23001–23005 从头训练的十次运行，逐对核验了相同的初始网络参数、163 条动作和在线预算。全部运行完成预定步数，无非有限更新或提前停止。统计覆盖全部 815 个种子与动作组合。针对同一组合，30 次仅 Full 完成，20 次仅 B 完成，765 次两者结果相同。

| 指标 | Full | B（关闭响应监督） | 配对差与 95% CI |
|---|---:|---:|---:|
| 完成数 | 722/815 | 712/815 | +10 |
| 完成率 | 88.59 ± 1.48% | 87.36 ± 2.28% | +1.23 pp [−3.18, +5.64] |
| 4 步响应误差 | 15.1659 ± 0.0303 | 15.2244 ± 0.0205 | −0.0586 [−0.1024, −0.0147] |
| 训练时间 | 26.10 ± 0.81 min | 23.79 ± 0.62 min | +2.31 min [+1.91, +2.70] |

四步响应误差在五个种子中均下降，平均相对降幅约 0.38%。这项结果支持短时响应拟合改善。8 步、32 步响应误差及 32 步角度 RMSE 的差值区间均跨零。完成率四胜一负，23004 回落 8 条动作，整体差值区间跨零。现有证据不足以断言响应监督提高了总体完成率。训练耗时五次均增加，平均增加 9.7%。以上比较仅针对 Full 与 B。

4 步 Huber 的计划权重在第 250 轮达到 0.05。各次训练进入该阶段后，99.94% 至 99.98% 的更新触发梯度上限，实际权重的逐种子中位数介于 0.01338 和 0.01382 之间。应同时披露计划权重和限幅。B 保留同批次的诊断计算，不反传响应梯度。

本阶段的所有 110 个检查点均已计算校准误差。闭环完成率只取十个预定最终检查点。中间检查点的闭环分数为空。当前消融图不替换含 SuperMimic 的主系统比较图。

### 可用于论文消融段的英文文字

Across five paired training seeds, four-step response supervision reduced the 80-ms calibration error in all five pairs (mean paired difference −0.0586, 95% CI [−0.1024, −0.0147]). Clip completion averaged 88.59% with supervision and 87.36% without it. The paired difference of 1.23 percentage points (95% CI [−3.18, 5.64]) leaves the effect on closed-loop completion uncertain. Mean wall-clock training time increased from 23.79 to 26.10 min (+9.7%). Both arms used the same 12,865,536 online simulation transitions per seed. The supervised arm additionally used precomputed CPU MuJoCo response labels for the gradient update.
