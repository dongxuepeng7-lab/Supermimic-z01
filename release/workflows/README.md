# 历史复现实用程序

这些脚本记录了 Z01 比较实验的数据处理和跨工作站交接方式。运行前请使用独立的工作目录，避免覆盖已归档的输出。

| 目录 | 当时的用途 | 依赖 |
|---|---|---|
| [lock9](lock9) | 重绘执行器、成对响应和训练回报图 | 已附方法参数与训练回报数据。生成的图写到脚本目录 |
| [compare_xlsx_20261130](compare_xlsx_20261130) | 采集逐动作数据、导出和核对工作簿 | 需要本地原始评估 JSON、Python、openpyxl 和具备 `@oai/artifact-tool` 的 Node 环境。输出目录为 `outputs/z01_compare` |
| [z01_supermimic_v1](z01_supermimic_v1) | 早期 5080 移植检查和传输包制作 | 依赖已授权的动作、资产及外部项目环境 |
| [ivg](ivg) 与 [ivg_continue](ivg_continue) | 准备工作站传输包以及两种推扰评估 | 历史入口依赖原工作站的目录、检查点和外部推理适配器。原部署路径为仓库下的 `tmp/ivg` 和 `tmp/ivg_continue` |

只需查看或复算实验结果时可直接使用 [IV-G 配对档案](../ivg_20261217/README.md) 和 [R27 汇总](../r27_full_ermimic/summary_r27.md)。[早期 Fig. 9 脚本](../ral/fig9_5080/figure.py) 读取同目录下的 CSV 与 JSON，可在独立目录输出图表，无需 GPU。
