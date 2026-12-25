# SRCC 真实模型取回实验

本目录是 `docs/SRCC_GROUP_D.md` 中 Group D 的可复现实测：24 个配对合成档案题，真实调用 `deepseek-chat`，比较最近三条旧提示词、全量原文和 SRCC 可恢复压缩。详细结果与限制见 [REPORT.md](REPORT.md)。

## 目录

- `scripts/run_srcc_ab.py`：确定性造题、三臂调用、评分、汇总一体脚本；入口是项目指定的 `D:\anaconda\envs\style\python.exe`。
- `data/cases.jsonl`：24 条固定输入与真值；每例 14 条旧观察，目标只在前 11 条，最近三条不含目标。
- `results/report.json`：最终三臂汇总、协议、按题型拆分、配对差及投影统计。
- `results/srcc.jsonl`、`results/full_raw.jsonl`、`results/legacy.jsonl`：最终逐例调用轨迹和输出。
- `results/v1_before_fix/`：保留首轮发现“仅保留最后一条原文”使双记录题反复检索”的原结果；修正后没有覆盖它。
- `checksums.sha256`：本目录数据、脚本、报告及结果的 SHA256；不包含自身。

## 最终数字

模型调用温度 0，24 例；分数只来自确定性的三字段精确匹配。`full_raw` 是全量历史直接入 prompt 的上限参照，不是可部署基线；`legacy` 是既有最近三条短窗口。

| 臂 | 全对 | 三字段 | 总 token | 模型调用 | 循环墙钟合计 |
|---|---:|---:|---:|---:|---:|
| legacy | 0/24 | 0/72 | 80,850 | 24 | 12.788 s |
| full_raw | 24/24 | 72/72 | 357,260 | 24 | 14.288 s |
| SRCC 修正后 | 24/24 | 72/72 | 304,357 | 72 | 55.233 s |

SRCC 相对全量原文少 14.81% token，但每例从 1 次模型调用变为 3 次，墙钟约 3.87 倍；相对 legacy 为 3.76 倍 token。这是“为可恢复性付费”的组件代价，不是端到端穿搭成功率或生产延迟。

首轮 SRCC 为 12/24：单记录 12/12，双记录 0/12（都在反复检索/读取后耗尽模型调用上限）。原因是投影只保留最后一条原文，把同一模型轮并行工具组中更早的结果重新遮罩；已改为保留最近三条并加回归测试，再在同一批案例复测。修正前后的失败与成功均保留，且是看到首轮结果后的修正，不能把它当成新未见集的无偏验证。

## 复核

核对文件完整性（PowerShell）：

```powershell
$lines = Get-Content experiments/srcc_ab_v1/checksums.sha256
foreach ($line in $lines) {
    $parts = $line -split '\s+\*?', 2
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path 'experiments/srcc_ab_v1' $parts[1])).Hash.ToLower()
    if ($actual -ne $parts[0]) { throw "checksum mismatch: $($parts[1])" }
}
```

逐例复算见 `scripts/run_srcc_ab.py report`（直接读已保存的 `artifacts/evaluation/srcc_ab_v1/*.jsonl`，不再调用模型）。重新采集的完整命令和需要凭据的说明见 [REPORT.md](REPORT.md)。运行任何命令都会使用项目 Python；本次存档本身不需要重新跑模型。

## 口径

这是一个人工合成的档案取回组件实验：不是完整穿搭任务、真实用户流量、独立盲测或 PostgreSQL 服务端压测。没有测上下文缓存折扣、费用、并发或长期归档保留成本。详见报告。
