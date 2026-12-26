# Z01 实验版本与修改索引

更新于 2026-12-26。本页按 `lunwen` 的 Git 历史排列。11 月和 12 月的本地工作按主题归档在 12 月 26 日的提交中。实验日期以配置和结果文件为准。

## 按研究问题查找

| 关注点 | 对应版本和证据 |
|---|---|
| 七个对照组的定义与早期异常 | [分组和数据说明](ral_experiments.md)、[截至 11 月 27 日的实验记录](../release/ral/experiment_history_20261127.json) |
| 自适应窗口能否超过固定窗口 | [D9 结果与限制](ral_d9_results_20261128.txt)、[五种子复验](../release/ral/weekend01_five_seed_results.json)、[逐类执行器变化](../release/ral/lock9_01_frozen_policy_review_20261129.json) |
| 训练时间与完成率 | [统一评分协议](z01_supermimic_comparison.md)、[初版 110 个评分点](../release/ral/fig9_5080/curves.csv)、[R27 对齐后 165 个评分点](../release/r27_full_ermimic/checkpoint_metrics.csv) |
| 推扰后能否继续原动作 | [原始及修订判据](../release/ivg_20261217/README.md)、[配对结果](../release/ivg_20261217/continue/tables/paired_endpoints.csv) |
| 开启响应监督的效果 | [R27 报告](../release/r27_full_ermimic/summary_r27.md)、[逐种子数据](../release/r27_full_ermimic/metrics_per_seed.csv)、[计时复测](../release/r27_full_ermimic/timing_audit.csv) |
| R68 的四项改动与后空翻 | [七关节对照](../release/ral/pairs_r68/joint_check.csv)、[新版清单](../release/ral/params_r68.csv)、[诊断与标签重建](../release/ral/pairs_r68/diagnosis.md) |

**数据分界**　初版 Fig. 9 来源为接收记录 `5663d34e657a391a`。对齐后主比较使用 R27 的五个固定种子和同卡计时，两个版本请独立引用。12 月 17 日的 IV-G 比较 B 和对齐版 SuperMimic。R27 增加了 Full。R27 使用[原参数](../release/ral/params.csv)和 v1 响应标签，R68 只核验了参数接入与数据生成。后空翻复查中的 RP1 与 G1 视频属于早期零样本演示。

## Git 提交沿革

`main` 的 Z01 资产基点为 `fc6054a`。同步前的 `origin/lunwen` 已包含该基点和下表前 14 次提交。下列链接可查看各次修改的实际差异。

| 提交日期 | GitHub 提交 | 修改内容 |
|---|---|---|
| 2026-11-21 | [7a77ce6](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/7a77ce6cdfd83e156fe450120d39d8bae8f76c8c) | 建立 A0、A、A+、B、C、C-perm、D 的实验入口和参数清单。 |
| 2026-11-21 | [b4e9a40](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/b4e9a403e44e54a4d7b8097268b6ba311a55cabb) | 修订动作导入和成对响应数据检查。 |
| 2026-11-21 | [c0189f6](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/c0189f62ac94ac8ab1dea82b7bbfe005283ed28d) | 保存 C 组首轮问题、保守响应配置和权重扫描方案。 |
| 2026-11-22 | [aacc485](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/aacc4855ead1055c2f8936f96a48dff5f8ebf24b) | 引入三机八小时任务队列与状态检查。 |
| 2026-11-22 | [4a0db97](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/4a0db972db4af454b53c0e8e29f9686b0eddf102) | 补充八小时队列的执行检查及回归测试。 |
| 2026-11-22 | [82939aa](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/82939aae239baa8bafab0bb11debd094b8bec834) | 加入夜间训练检查点核验与补跑逻辑。 |
| 2026-11-22 | [b54b132](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/b54b132c40a51f8e8bb950d4ad1f77ebdb0d7600) | 增加闭环策略诊断和在线恢复配置。 |
| 2026-11-22 | [ea0081a](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/ea0081a3dc223d90d036fd4c5b9ebd76e334b771) | 建立在线结构对照、配对初始化与后端检查。 |
| 2026-11-23 | [c58dcf3](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/c58dcf36a7f61e1719aa6854797bec15a85c4239) | 增加在线训练夜间队列与评分工具。 |
| 2026-11-23 | [519c1b0](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/519c1b0a0e2f4a5ed3d45bdf9661e7fb089b4af3) | 保存在线结果和九小时诊断方案。 |
| 2026-11-24 | [e8bdcdf](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/e8bdcdfab2d565f1fa97970dd7e37a33453a7479) | 记录诊断结果并补齐后续机制分析。 |
| 2026-11-25 | [26abada](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/26abada070599af31bd4018b2213e2999fb44c88) | 加入机制验证、干预与六小时压力实验。 |
| 2026-11-25 | [d7eb41b](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/d7eb41bdd7e3ba130d5e3c1b4b6e863e32945e42) | 接入原生响应和 C/D 分组训练。 |
| 2026-11-26 | [2fc0494](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/2fc0494c59638a6ce9d631f57e55a8694edbedcb) | 补充 C/D 强度扫描、九小时及全量实验。 |
| 2026-12-26 | [967af0a](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/967af0a317225faed7cd698b2a39c0665a334d6d) | D-v2、两小时与九小时自适应窗口实验、按动作选窗、五种子复核与 Lock9。 |
| 2026-12-26 | [64e91dc](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/64e91dc9a1be73156a47c1754fb944bc608767b3) | Z01 跨实现计时与统一评分、原始 Fig. 9 数据、两种扰动评估入口及回归测试。 |
| 2026-12-26 | [6d8aacb](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/6d8aacb32eb8c4f4b681e990be29ebdc2fdd7fb1) | 两版 IV-G 的逐次评分、配对统计和中英文图表。 |
| 2026-12-26 | [0717f0e](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/0717f0ed8c37cee4ac7de2e0486b3af0f90d8a4e) | R27 隔离训练源码、同卡三组对比、计时复测、消融和扰动分析。 |
| 2026-12-26 | [ce28fe3](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/ce28fe3948b6895e8793035abfd2b7cfc7ac724f) | R68 关节参数修订、后空翻视频复查与重力设置检查。 |
| 2026-12-26 | [1a7bb77](https://github.com/dongxuepeng7-lab/Supermimic-z01/commit/1a7bb77dd610e328e1c783b1190ba553e5aaa455) | 整理工作站交接流程、早期曲线绘图和表格导出脚本。 |

## 本地材料与复现条件

[历史工具](../release/workflows/README.md)保留了从曲线到工作簿、跨机交接及绘图流程。11 月 28 至 30 日经过 Weekend01、Lock9、Lock9 R2 和 Letter R2 稿件修订。12 月补充 IV-G 和 R27 数据。未定稿论文、审阅附件和工作站传输包保留在本机。资料包的 SHA-256 文件用于比对已有副本。

完整重训需要原始动作、仿真环境、外部代码及相应输入。Git 归档不重复上传训练权重、动作库、第三方环境或运行缓存。历史日志中的工作站路径已转为相对路径，GPU 编号使用匿名代号。旧任务队列的状态仅代表当次运行。

在项目根目录执行以下命令检查代码。仅在已生成 R68 响应数据时运行其归档绑定测试。

```bash
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py'
(cd release/ivg_20261217 && sha256sum -c --quiet SHA256SUMS)
```
