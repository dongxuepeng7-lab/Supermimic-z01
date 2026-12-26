# ER-Mimic R27 五种子复测

这是 2026 年 12 月 24 日完成的同卡对照记录。三组均在 RTX 3090 上运行，种子为 23001–23005。每个策略在同一批 163 条参考动作上评分。历史 Full 和 B 使用 [原始参数表](../ral/params.csv)，四个后来修订的系数在本轮仍为零。

## 核对结论

- [完整汇总](summary_r27.md) 和 [消融分析](ablation_findings.md)
- [15 份逐种子结果](metrics_per_seed.csv)、[165 个检查点评分](checkpoint_metrics.csv)、[计时复核](timing_audit.csv) 和 [配对统计](paired_statistics.csv)
- [90 条扰动汇总](disturbance_results.csv)、[后端容差复查](tolerance/summary.json)
- [训练收敛](figures/Fig4_convergence.svg)、[最终评分](figures/Fig4_endpoints.svg)、[扰动测试](figures/Fig5_disturbance.svg)

## 复现范围

[协议](config/protocol.json) 记录训练预算和输入指纹。Full 用固定 400 个拟合块做四步响应监督，116 个校准块只用于评估。B 关闭响应损失。SuperMimic 使用对齐的官方移植实现。脚本和训练源码按实验时目录保留，工作站运行说明见 [workstation.md](workstation.md)。

本目录仅归档代码、配置和数值记录。已将机器绝对路径改成相对路径，唯一的 GPU 标识统一写作 RTX3090-A。5080 交接脚本按相对目录识别来源。训练源码与扰动协议可在本目录用标准库独立验证。

```bash
python3 - <<'PY'
from pathlib import Path
from hashlib import sha256
import json
for name in ("source", "ivg27_manifest"):
    files = json.loads(Path(f"config/{name}.json").read_text())
    for path, digest in files.items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(path)
    print(name, len(files), "OK")
PY
```

完整训练还需原动作、固定响应标签、原生软件环境、外部 SuperMimic 移植源码和转换材料。复评还需权重。原工作站的日志、服务、交接压缩包和缓存未随 Git 分发。若要复建工作站目录，请在独立检出中将本副本部署至空的 `runs/r27_full_ermimic/`，并在其下为 `assets` 和 `Z01_v1.6_whole_body` 建立指向仓库根目录同名资产的相对链接。复现实验时请另存新结果，避免覆盖历史记录。
