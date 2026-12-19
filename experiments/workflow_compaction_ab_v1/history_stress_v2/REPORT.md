# 真实多 Agent 穿搭工作流：不压缩 vs 生产上下文压缩

**实验日期：** 2026-12-19  
**协议：** `posthoc_synthetic_long_history_stress_v2_not_formal_or_unseen`  
**结论适用范围：** 24 对合成多轮历史压力样本的探索性配对诊断；不是新的正式锁定评测分数，也不是人工验证的质量结论。

## 1. 先回答成功率问题

这次比较的是**真正的不压缩多 Agent 工作流**和**启用当前生产滚动压缩、ContextGuard 的工作流**，不再是上一轮“生成 JSON 后看字段是否还在”的合成题。

24 对样本上，压缩组四项成功率点估计都更低：

| 指标 | 不压缩 Baseline | 生产压缩 Compression | 配对差值（压缩−Baseline） | 配对 bootstrap 95% CI | McNemar 双侧 p |
|---|---:|---:|---:|---:|---:|
| 业务任务成功 | 18/24 (75.0%) | 16/24 (66.7%) | −8.3 pp | [−29.2, +12.5] pp | 0.6875 |
| Strict task success | 18/24 (75.0%) | 15/24 (62.5%) | −12.5 pp | [−29.2, +4.2] pp | 0.375 |
| Judge 质量达标 | 19/24 (79.2%) | 16/24 (66.7%) | −12.5 pp | [−29.2, +4.2] pp | 0.375 |
| 严格且质量双达标 | 17/24 (70.8%) | 13/24 (54.2%) | −16.7 pp | [−37.5, 0.0] pp | 0.21875 |
| 有用户响应 | 23/24 (95.8%) | 23/24 (95.8%) | 0.0 pp | [0, 0] pp | 1.0 |
| allowed outcome | 19/24 (79.2%) | 17/24 (70.8%) | −8.3 pp | [−25.0, +8.3] pp | 0.625 |

**解释：** 这批样本没有显示生产压缩带来成功率提升；观测到的点估计下降了。但样本只有 24 对，四项成功指标没有一项在 0.05 水平达到统计显著，置信区间很宽。因此应表述为“未观察到提升，值得警惕并保留不压缩路径继续验证”，不能把点估计写成已经证明的普遍退化，也不能声称两种工作流等效。

配对成功/失败的变化也说明结果并非一边倒：

- 业务任务成功：两臂都成功 14、仅 Baseline 成功 4、仅压缩成功 2、都失败 4。
- 严格成功：都成功 14、仅 Baseline 成功 4、仅压缩成功 1、都失败 5。
- 质量达标：都达标 15、仅 Baseline 达标 4、仅压缩达标 1、都未达标 4。
- 双达标：都达标 12、仅 Baseline 达标 5、仅压缩达标 1、都未达标 6。

指标采用实验前已冻结的 `grade_report` 口径：业务任务成功与“仅非空响应”分离，非交付解释还需合理输出和盲评质量门槛；质量达标对应盲评产品维度任一门槛（这里使用 `task_dimension_pass`，各产品维度 ≥ 6/10）；双达标是严格成功且质量达标。没有人工复核分。

## 2. 按任务类型看

每类 8 对，以下只是描述性分层，没有单独的显著性检验：

| 任务 | Baseline 业务 / 严格 / 质量 / 双达标 | Compression 业务 / 严格 / 质量 / 双达标 |
|---|---|---|
| `outfit_recommend` | 6 / 5 / 6 / 5 | 2 / 1 / 4 / 1 |
| `outfit_modify` | 5 / 6 / 6 / 5 | 7 / 7 / 5 / 5 |
| `item_advice` | 7 / 7 / 7 / 7 | 7 / 7 / 7 / 7 |

整体负向点估计主要来自推荐任务；修改任务的业务和严格成功点估计反而上升，但质量达标下降；单品建议两臂相同。每类仅 8 例，这可能是模型/审核随机性，也可能是摘要丢失了某些推荐约束，当前实验无法区分。不能把“推荐下降、修改上升”写成稳定规律。

## 3. 实际发生了什么

### 处理确实执行了

- Compression 臂保留当前生产 `RollingContextCompactor` 和 `ContextGuard`。24 例中有 **16 例**（全部 8 个推荐和全部 8 个修改）至少有一次成功的滚动压缩；59 次滚动压缩选择中 34 次 `used_llm=true`，25 次因 `model_budget_unavailable` 走确定性回退。8 个单品建议没有成功滚动压缩。
- Compression 臂记录了 **68 次 completed 的 context_compactor 调用**，压缩器自身消耗 **406,329 tokens**，占该臂 foreground 总 token 的 **18.3%**。
- Baseline 臂在进程内绕过滚动压缩、Guard 截断和 Guard 拒绝，完整原始 bundle 直接给模型；不是把 Guard 设成另一个阈值，也不是关闭所有 LLM。两臂使用相同 case、artifacts、业务代码、模型和 Judge 协议。

### 失败与硬检查

- `grade_report` 的 terminal status：
  - Baseline：completed 17、failed 2、infeasible 3、needs_clarification 2。
  - Compression：completed 16、failed 5、infeasible 2、needs_clarification 1。
- Baseline 最终 failed 是 `FORMAL-R017`、`FORMAL-R056`；Compression 最终 failed 是这 2 例加上 `FORMAL-R029`、`FORMAL-R041`、`FORMAL-R048`。没有手工重跑失败的生成来“救回来”，都按原结果计分。
- 压缩组新增的失败可从落盘结果定位：
  - `FORMAL-R029`：`BATCH_REVIEW_UNAVAILABLE`（搭配审核暂时未完成，请重试）。
  - `FORMAL-R041` 第二轮：`BATCH_QUALITY_REJECTED`（现有组合未能确认满足要求，请补充可放宽条件）。
  - `FORMAL-R048`：`BATCH_QUALITY_REJECTED`。
  - `FORMAL-R043` 仍有 completed 响应，但严格成功失败且被记为任务硬检查未通过。
  - `FORMAL-R011` 第一轮 failed、第二轮恢复并交付，最终业务成功仍计为成功。
- 盲评/规则的 `hard_violation_observed` 计数：Baseline **6/24**，Compression **9/24**。两臂都触发的有 5 例，仅 Baseline 1 例，仅 Compression 新增 4 例（R029、R041、R043、R048）。这是评测器的硬性任务检查标记，包含失败交付缺少可验证搭配的情况，不等同于真实世界安全事故。
- 业务成功与严格成功有 1 例不等（Baseline `FORMAL-M042` 严格通过但业务失败、质量为未达标；其终端是需澄清）。两臂 `fully_graded=true` 均为 24，所有指标无未知值。

**可解释的机制证据边界：** 目前只能确认压缩器被调用并改变了执行轨迹，且若干失败发生在压缩臂的推荐任务；没有做逐步对照、同随机种子的多次重复或人工阅读摘要丢失了哪条要求，因此不能断言具体是哪条信息丢失导致失败。

## 4. 成本与延迟：总 token 几乎不变，但开销转移更贵

以下均来自原始逐例记录，24 对；成本是 foreground LLM 用量，时间和 wall 是逐例记录的 provider 延迟/用例耗时，不是账单、也不等同于生产端到端 SLA。

| 每例/配对指标 | Baseline（总计；均值） | Compression（总计；均值） | 变化 | 配对均值差 95% CI |
|---|---:|---:|---:|---:|
| prompt tokens | 2,088,303；87,012.6 | 2,036,203；84,841.8 | −2.5% | [−14,683.2, +10,316.6] |
| completion tokens | 143,443；5,976.8 | 184,071；7,669.6 | +28.3% | [+260.6, +3,017.2] |
| total tokens | 2,231,746；92,989.4 | 2,220,274；92,511.4 | −0.51% | [−13,915.6, +12,858.9] |
| 逻辑 LLM 调用数 | 218；9.1 | 295；12.3 | +35.3% | [+1.708, +4.708] |
| foreground 记录延迟（ms） | 592,583；24,691.0 | 770,728；32,113.7 | +30.1% | [+2,380.6, +12,127.2] |
| 用例耗时（秒，wall clock） | 734.782；30.62 | 906.939；37.79 | +23.4% | [+1.961, +11.976] |

总 token 点估计仅节约约 **0.5%**，配对 CI 跨 0；但逻辑调用数、完成 token、记录延迟和用例耗时都上升，配对 CI 不跨 0。压缩器自身 406,329 tokens 几乎抵消了其余调用约 417,801 tokens（−18.7%）的节约：它没有实现“更多信息能力下的明显降本”，至少在这批高历史压力样本上反而增加了编排和生成开销。

两臂各有 1 个 turn 的 provider diagnostics 不完整（存在实际失败的 provider 调用/重试）；上表只包含已记录的 foreground 用量。后台记忆提取等异步用量未观测，不计入。Judge 自身另耗（成功入账的 24 条评分）Baseline 约 1,312,616 prompt + 10,787 completion tokens，Compression 约 1,260,006 + 10,662 tokens；它们不是用户请求生成成本，未加到上表。Baseline 首次对 `FORMAL-M046` 的 Judge 输出结构无效（重问一次后成功），该次失败重试的用量未记在最终成功诊断里。

## 5. 数据来源、独立性及限制

- 样本不是新采自然用户请求。`prepare_history_stress.py` 从正式 `locked144` 中按原上下文规模选推荐、修改、单品建议各 8 例，往会话状态注入来自公开评测衣橱真实字段的“历史用户补记”，每个补记满足真实请求 2000 字符上限。24 例注入 17,931–30,723 字符，目标总字符 52,032–53,607，补记 10–17 条。是刻意做长的压力探针，会放大压缩触发概率，不能代表日常对话分布。
- 因为源是已经用过的 locked144，这是**后验、重用数据的探索性压力测试**；报告、manifest、Judge 输出均标记 `formal_locked_test_eligible=false`。不能并入或覆盖正式 public582/locked144 headline，也不能声称未见测试集泛化。
- 只有一次配对运行，没有多个随机种子/重复批次；生成模型 API 有非确定性，Judge 虽然温度 0 也不等于无噪声。单例方向的差异可能全部或部分来自随机性。
- 生成器与 Judge 均使用同一模型族 `deepseek-chat`，存在同模型自评偏差；Judge 的 24 条报告是自动评分，没有人工一致性验证。
- 运行使用 frozen harness（提交 `5412b98` 的评测副本）与当时产品工作树；当时工作区另有他人未提交的 13 行修改（`prompt_assembler.py`、`outfit_review.py` 的风格审核路径），两臂共享同一工作树，未单独消融，故本报告不能声称是对某个干净发布提交的逐字节复现。正式交付前应冻结产品源码和实验配置。
- `wall_seconds` 包含并发/网络/工具等待，不是纯压缩算法 CPU 时间；总体运行也未给账单或云成本。我们没有测真实用户端到端服务性能。
- 24 例的功效很低：观测到 4–5 例方向性差异，但 95% 区间宽。若要下因果结论，应在干净冻结的代码上预先注册更大样本、多个重复、按任务分层并做盲评人审；把“不经压缩”作为保守回退路径是可考虑的，但不应把本轮当最终产品政策依据。

## 6. 可复现材料与校验

脚本在 `experiments/workflow_compaction_ab_v1/scripts/`：

- `prepare_history_stress.py`：构造压力 manifest/artifacts 与 provenance，记录源和派生 SHA。
- `run_workflow_ab.py`：同进程运行时开关两臂，逐例调用实际 workflow，记录用量、终止原因、guard/compactor 事件。
- `analyze_history_stress_v2.py`：合并原始执行、调用冻结的 blind judge、调用冻结的 `grade_report`，输出 summary/case_table/配对区间。

本目录的归档小文件（从被 `.gitignore` 忽略的 `artifacts/evaluation/workflow_compaction_ab_v1/history_stress_v2/` 原样复制）：

- `summary.json`：完整指标、CI、成本、事件、逐例表。
- `case_table.csv` / `case_table.json`：逐例两臂原始终态和指标，便于核对差异。
- `baseline/grades.json`、`compression/grades.json`：冻结 `grade_report` 的完整逐例评分。
- `checksums.sha256`：本归档文件 SHA-256。

关键校验值：

- manifest SHA-256：`034f64ebb5cea1eb85a5fe16904bdbb7dbd7f3e19651810c3ec843f57d885835`
- Baseline merged execution SHA-256：`454bd117f8e1f5ac66b1bc48be36d8cf9c9d0d9c3750e20ecaadec5cfc899990`
- Compression merged execution SHA-256：`1da1bee89a933e1a3e81eaf3ce5b5c1b2814d092736d4b1a83e3a194b291a128`
- Judge prompt：`2026.12.14-benchmark-v1-pilot-judge-v12`，`prompt_sha256=78b58119fa918f69fedbab817ff8487e3692c551dcedcf347af8c423a55c4f59`，temperature=0，evidence profile=`wardrobe-focus-v1`。
- 原始逐例执行、Judge 输出、完整日志和大体积 manifest/artifacts 保留在 `artifacts/evaluation/workflow_compaction_ab_v1/history_stress_v2/`（工作区本地、git 忽略），未把约 130 MB 中间载荷塞进版本库。

本实验只调用了本地 harness/既有真实 API，没有启动新的服务或更改产品代码来取得结果。测试授权仅覆盖实验；脚本产出的数字由冻结 grader 统计算得，结论以统计差距和限制为准。
