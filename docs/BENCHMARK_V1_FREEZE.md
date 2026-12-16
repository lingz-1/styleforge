# StyleForge Benchmark v1.0 冻结记录

冻结日期：2026-12-16
Git 标签：`styleforge-benchmark-v1.0-auto`

## 冻结范围

- 运行时：`apps/api/styleforge/`
- 评测运行器：`evals/benchmark_v1/pilot/`
- 正式数据规范与 240 条任务清单：`evals/benchmark_v1/specs/`、`evals/benchmark_v1/formal/`、`artifacts/`
- 公共衣橱：582 件
- 数据划分：开发集 48、校准集 48、锁定集 144
- 模型：`deepseek-chat`
- Judge：`2026.12.14-benchmark-v1-pilot-judge-v12`，温度 0
- 参考线：逐套 60/100，任务各质量维度 6/10
- 运行时与需求文件摘要：`3e01c2b631f63b78cb613cb19e3e764e5ce9d2591bc3396f2d58545ea26e15e4`

评测产物位于被 Git 忽略的 `artifacts/evaluation/public582_v1/`，通过以下冻结协议引用：

1. `calibration48_01/protocol.json`
2. `locked144_01/protocol.json`
3. `formal_integrity_v1_1.json`

原始逐例运行载荷仍只保存在被 Git 忽略的本地 `artifacts/evaluation/public582_v1/`；面向审阅和版本管理的轻量副本，以及文件用途、限制和校验方式，见 [Benchmark v1.0 实验结果归档](../experiments/benchmark_v1_public582/README.md)。该副本没有改动冻结结果或口径。

## 已完成证据

| 集合 | 条数 | 业务成功 | 严格成功 | Judge 质量达标 | Mean@3 |
|---|---:|---:|---:|---:|---:|
| 校准集自动评审 | 48 | 46/48 | 46/48 | 39/48 | 54.21 |
| 锁定集自动评审 | 144 | 135/144（93.75%） | 135/144（93.75%） | 115/144（79.86%） | 59.21 |

锁定集另外得到：

- 严格与质量同时达标：114/144（79.17%）
- Candidate Success@3：34/42（80.95%）
- Slate Success@3：23/42（54.76%）
- 路由一致、工具执行成功、状态一致：均 144/144
- 交付：108 条完整交付、18 条解释充分的降级、9 条协议允许的不出搭配结果、9 条失败或未形成有效交付

## 使用限制

- 这是 Judge v12 自动盲评，尚未完成两名人工评分者的独立校准。不得宣称人工一致率、Kappa、Spearman 或 MAE 已经验证。
- 生成模型和 Judge 同为 `deepseek-chat`。盲评输入隔离了内部 Trace、运行时评分和架构标签，但两者并非不同模型族。
- 锁定集每条只生成和评分一次；未执行 40 条稳定性子集的重复运行。
- 240 条用例包含 209 种不同开场白；12 组共享开场模板，涉及 17 条锁定样本。按任务状态、已披露约束、当前搭配和后续交互核对后，完整首轮或完整多轮输入重复均为 0。
- 当前结果不构成“优于单 LLM”的架构对照证据。
- `locked144_01/protocol.json` 中 `formal_locked_test_eligible=false` 保留为真实状态，直到人工校准完成。

## 冻结规则

锁定结果对应的运行时和 Judge 不再根据该结果调整。若需修复问题或调参，请在新分支从本标签演进，并用新的留出集验证；不得覆盖 `locked144_01` 的原始记录。

## 验证

- 后端重点回归：597 passed
- 前端测试：7 passed；Web 生产构建通过
- 大模型端到端锁定集：144/144 执行并完成盲评，无传输错误

冻结哈希对应的运行时与评测运行器中仍有 7 个 Ruff 风格问题（未使用变量/导入及路径初始化后的 E402）。为保持已评测代码逐字一致，本次冻结不修改这些文件。
