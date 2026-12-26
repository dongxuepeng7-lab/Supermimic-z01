# Z01 负载与推扰配对复测

本目录保留 2026 年 12 月 17 日的 B 与对齐版 SuperMimic 对照。各组使用五个种子。跨设备计时不可直接比较。同卡的三组复测见 [R27 归档](../r27_full_ermimic/summary_r27.md)。

- [第一版](original/结果解读.md) 按原先的终止与存活判据分析。
- [第二版](continue/结果解读.md) 检查推扰后是否能继续并完成原动作。共同到达推扰时刻的样本与全量片段有不同的分母。
- [中英文图表](figures/说明.md) 保存作图所需的表格和矢量图，包含 [总览](figures/paper/IVG_results.svg)。

在本目录执行以下命令可核对原始文件并复算。建议在副本中运行，脚本会写入输出表。需要 Python、NumPy 和 SciPy，绘图另需 Matplotlib。校验清单覆盖各子目录下的归档文件。

```bash
sha256sum -c --quiet SHA256SUMS
python3 original/analyse.py
python3 continue/payload/analyse.py
python3 continue/analyse.py
python3 figures/export.py
```
