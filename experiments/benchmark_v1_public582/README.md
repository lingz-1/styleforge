# StyleForge Benchmark v1.0 实验结果归档

本目录是 `public582_v1` 正式评测（2026-12-16 冻结）的轻量结果副本，面向代码审阅、报告查阅和版本管理。所有证据文件均逐字节复制自工作区 `artifacts/evaluation/public582_v1/`，没有重算、修订或合并任何分数；原始目录保持不动。

评测口径、冻结范围、限制和验证记录见 [Benchmark v1.0 冻结记录](../../docs/BENCHMARK_V1_FREEZE.md)。`checksums.sha256` 记录本目录除自身外的全部文件（包括这份说明）的 SHA-256，可用于核对副本完整性。

## 先看结果

以下均为 `deepseek-chat` 生成、`2026.12.14-benchmark-v1-pilot-judge-v12`（温度 0）自动盲评，不是完成人工校准后的最终研究结论。

| 集合 | 条数 | 业务成功 | 严格成功 | Judge 质量达标 | Mean@3 |
|---|---:|---:|---:|---:|---:|
| 校准集（独立快照） | 48 | 46/48 | 46/48 | 39/48 | 54.21 |
| 锁定集 | 144 | 135/144（93.75%） | 135/144（93.75%） | 115/144（79.86%） | 59.21 |

锁定集补充指标：严格与质量同时达标 114/144（79.17%）；Candidate Success@3 34/42（80.95%）；Slate Success@3 23/42（54.76%）；路由一致、工具执行成功、状态一致均为 144/144。交付构成为 108 条完整交付、18 条解释充分的降级、9 条协议允许的不出搭配结果、9 条失败或未形成有效交付。

读结果前必须保留这些边界：

- Judge v12 尚未完成两名人工评分者的独立校准；`calibration48_01/human_agreement.json` 的状态是 `waiting_for_human_exports`，不能据此宣称人工一致率、Kappa、Spearman 或 MAE 已验证。两份协议的 `formal_locked_test_eligible` 均为 `false`。
- 生成与裁判同为 `deepseek-chat`，存在同源偏差风险；当前结果不是“优于单 LLM”的架构对照证据。
- 锁定集只生成并评分一次，没有稳定性重复运行。校准报告中的开发复评单列，不与校准集或锁定集合并。
- 240 条用例包含 209 种不同开场白；12 组共享开场模板，涉及 17 条锁定样本。进一步核对任务状态、约束、当前搭配与后续交互后，规范化完整首轮输入重复为 0 组、完整多轮输入重复为 0 组，详见 `formal_integrity_v1_1.md` 与同名 JSON。

## 文件用途

### 锁定集 `locked144_01/`

| 文件 | 内容 |
|---|---|
| `protocol.json` | 冻结哈希、模型与 Judge 参数、144 条用例的 shared/boundary 分配及资格限制 |
| `results/report.md` | 锁定集自动评审报告：分任务指标、Wilson 区间、可靠性、交付方式与失败检查项 |
| `results/cases.csv` | 144 条用例的逐例机器可读汇总（任务、交互、路由/工具/状态、业务/严格/质量结果、三方指标、均值与失败项） |

### 校准集 `calibration48_01/`

| 文件 | 内容 |
|---|---|
| `protocol.json` | 校准运行协议、代码/产物/输入哈希、Judge 参数及资格限制 |
| `report.md` | 校准运行时的自动评分快照，含单列的 18 条开发复评；其中“未执行 144 条锁定测试”描述的是该快照时点 |
| `metrics.csv` | 66 行逐例明细（48 校准 + 18 开发复评），含端点、模式、业务/严格/质量判定和均值 |
| `calibration_boundary_grades.json`、`calibration_shared_grades.json` | 48 条校准用例的完整判定结构（边界 1 条、共享 47 条），含盲评结果与聚合 |
| `development_boundary_grades.json`、`development_shared_grades.json` | 开发复评的独立判定结构，不纳入校准或锁定汇总 |
| `primary36_mapping.json`、`overlap18_mapping.json` | 人工校准设计中的主评 36 条与重叠复核 18 条映射；不能替代尚待提交的人工评分 |
| `code_hashes.json` | 该次运行采集的运行时受评文件 SHA-256 快照 |
| `audit.json` | 数据集与上下文审计（开发/特殊样本、开场白、对话与单品、上下文） |
| `human_agreement.json` | 人工一致性计算入口；当前为空占位并明确标记等待人工导出 |

### 冻结完整性

- `formal_integrity_v1_1.json`：跨集重复检查的机器可读结果，包括规范清单和产物哈希、开场白碰撞、完整首轮/多轮输入碰撞、场景族与对照对跨集碰撞。
- `formal_integrity_v1_1.md`：同一审计的中文结论摘要。

## 未收入本副本的本地原始材料

原始目录 `artifacts/evaluation/public582_v1/` 被 Git 忽略且保持完整。为避免把可再生成的大体积载荷与实验结果混在一起，本次没有复制：

- 输入夹具与规范清单：`calibration.json`、`calibration_artifacts.json`、`locked.json`、`locked_artifacts.json`。它们描述输入、试验夹具或运行清单，不是最终成绩；本次只保留能说明输入版本与协议约束的哈希。
- 原始逐例执行报告与盲评 JSON：`calibration48_01/calibration/`（66 对、约 44.5 MB）和 `locked144_01/locked/`（144 对、约 103.4 MB）。其判定已汇总到上面的判定 JSON、`cases.csv`、`metrics.csv` 和报告中；本归档不重复携带大体积运行轨迹。
- 运行日志以及 `artifacts/evaluation/public582_v1/` 下其他调试、生成探针和中间试验目录。它们不属于这次冻结结果。

这些原始材料没有被删除或改写。将来若要复核原始 Judge 记录，应从原始目录按冻结协议读取；不要用本副本替代原始证据，也不要把原始目录中的试验运行计入正式结果。

## 校验

在仓库根目录用项目指定的 Python 校验副本：

```powershell
@'
from pathlib import Path
import hashlib
root = Path("experiments/benchmark_v1_public582")
entries = [line.split("  ", 1) for line in (root / "checksums.sha256").read_text(encoding="utf-8").splitlines()]
for expected, relative in entries:
    actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"SHA-256 mismatch: {relative}")
print(f"verified {len(entries)} files")
'@ | D:\anaconda\envs\style\python.exe -
```
