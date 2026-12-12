# StyleForge 系统级缺陷闭环（P0/P1）

日期：2026-11-30
范围：任务状态、上下文恢复、语义充分性、硬约束执行、Extension 结果契约。暂不包含 P2 架构简化。

## 结论

原 Pilot 的 6 个失败用例并非同一类“LLM 理解差”，而是由状态权威源分裂、业务充分性规则冲突、硬约束未执行、结果契约字段缺失和测试数据不可满足共同造成。

本轮真实 API 全量 Pilot 回归中，24 条用例均完成执行，路由与允许状态全部通过；冻结协议盲评完成 24/24，最终严格任务成功 24/24。该结果证明 P0/P1 系统缺陷已在当前 Pilot 范围内闭环，但不代表搭配质量达到 100%，也不属于正式锁定测试结论。

## 已关闭的系统缺陷

| 缺陷 | 系统原因 | 修复 | 真实回归 |
| --- | --- | --- | --- |
| R02 跨场景需求未披露 | 路由策略只在用户主动要求检查信息充分性时追问 | 对宽泛“出去逛逛”请求确定性追问当天后续安排与衔接需求；补充事实进入统一任务状态 | 严格通过 |
| S02 禁止高跟鞋仍选中高跟鞋 | Style Advice 只把语义约束放进 Prompt，没有执行候选过滤和结果复核 | 候选阶段执行 `item_satisfies_constraints`，结果阶段再次执行语义约束校验 | 严格通过 |
| C02 购前评估提前下结论 | 系统规则错误规定候选已解析后不得因缺少场景追问 | 区分普通兼容性与购买决策；购买/加入衣橱且缺少用途时只追问一次 | 严格通过 |
| C04 正确追问被映射为 infeasible | Compatibility 澄清草稿缺少结果模型必填字段 | 通过统一 inflate 生成完整 `needs_clarification` 结果契约 | 严格通过 |
| G03 恢复后重复追问 | 原目标和衣橱证据已恢复，但“日常完整搭配/关键功能缺口”被误判成泛问 | 将明确的日常完整搭配审计识别为有效 general audit，直接按完整衣橱统计缺口 | 严格通过 |
| I02 澄清被映射为 infeasible | Item Advice 澄清结果未携带已解析锚点，事实边界校验失败 | 澄清结果保留 anchor、anchor source 与候选事实；多用途请求只追问一次 | 状态与三套输出通过 |

## 状态治理修复

新增 `TaskSessionState` 作为会话内业务任务的单一权威状态，包含：

- 固定任务类型、原始请求和 TaskSpec；
- 当前阶段（ready / need_user / completed / infeasible / failed）；
- 已披露事实、硬约束、待回答问题和目标输出数量；
- 任务 ID、版本、证据引用和输出契约。

API 每轮结束使用 reducer 更新状态；路由、继续执行和中断恢复均优先读取该结构。旧的扁平字段仅作为迁移期只读镜像，避免多个状态副本互相覆盖。

## I02 Benchmark v1.0 归因与 v1.1 修复

PILOT-I02 要求围绕同一速干短袖返回 3 套不重复的完整造型，并区分室内训练、户外慢跑和运动后休闲。冻结 sport 衣橱只有：

- 1 件锚点上衣；
- 1 条运动短裤；
- 2 双运动鞋；
- 1 顶运动帽。

系统现在能够召回运动帽并生成 3 个不同 item set，但第三套必然与前两套之一仅差帽子。冻结 Judge 因而将其判为近重复。继续调整 Prompt 不能产生第三个真实核心组合。

处理原则：

1. 不修改冻结 Benchmark v1.0，也不降低“重复搭配”判定标准；
2. 在 Benchmark v1.1 为 sport fixture 增加休闲下装 `blue_jeans`；
3. 重新生成 Manifest/Artifact 哈希后再评 I02，不与 v1.0 报告混用。

v1.1 已完成四层修复：

- 数据层：新增 `sport_v1_1`，容量审计从不足变为充分；24 条 v1.1 用例的非预期容量不足数为 0；
- 选择层：最终候选先满足不同场景和不同核心组合，再在可行候选中按审校质量排序；包和配饰不单独构成核心差异，不会让“只多一顶帽子”的高分近重复挤掉牛仔裤方案；
- 审校层：无效 JSON / Schema 响应进入一次有界协议修复；越界的可选修订动作不再污染有效评分；跨候选场景扣分会被识别为协议错误；
- 版本层：通过 overlay 构造 v1.1，仅 I02 使用新 fixture，v1.0 Manifest 与 Artifact 保持冻结；
- 验证层：单品造型、Extension、批量推荐与 Benchmark 组合回归 233 passed。

最终真实 DeepSeek + PostgreSQL 隔离重跑已形成有效三件套：

- 内部 Critic：3/3 方案批准，内部加权分 77.0 / 74.5 / 70.0，核心组合数 3；
- 冻结盲评：严格任务成功，6/6 Oracle 通过，Candidate Success@3 通过；
- 独立质量：Mean@3 68.67、Diversity@3 0.6667；Slate Success@3 未通过，第三套独立质量分为 56；
- 该结果仍为 observational pilot，`formal_locked_test_eligible=false`，不得表述为正式锁定测试结论。

早期网络失败产物 `artifacts/evaluation/benchmark_v1_1_i02_execution_20261125.json`
不得用于评分或项目指标。

## R01 证据与规则对齐

PILOT-R01 的连续失败并非单一生成模型问题，而是三层语义不一致：原 Fixture 缺少可验证的久站鞋证据；专业场景规则把鞋面 `mesh` 错当成服装透视材质；证据模块把“轻微鞋垫填充”误判为足以支撑连续站立两小时。

v1.1 新增真实商品证据的 `real_formal_support_v1_1` Fixture，并完成以下修复：

- 专业冲突词按服装槽位判定，鞋面网布不再触发服装透视禁忌；
- 久站舒适性要求至少具备舒适、缓震、支撑三类强概念中的两类；
- 检索证据、Requirement Evidence、结果校验和最终表述共用同一充分性规则；
- 原子修订失败后保留原结果并停止无指令重生成，避免失败恢复改变已满足的硬约束。

R01 最终 6/6 Oracle 通过且无硬违例。其三套方案独立质量分为 57.5 / 57.5 / 55.5，说明约束正确性已闭环，但商务协调质量仍是明确改进项。

## 完整 24 条 v1.1 Pilot 结果

| 指标 | 结果 | 解释 |
| --- | ---: | --- |
| 执行完成率 | 24/24 | 无 HTTP 或运行时失败 |
| 路由正确率 | 100% | 24 条均进入预期任务路径 |
| 严格任务成功率 | 100% | 所有预注册硬条件与状态条件通过 |
| 观测硬违例率 | 0% | 盲评后无硬约束违例 |
| 待评分断言 | 0 | 代码、状态与 Judge 断言均已完成 |

按任务类型的 Judge 维度均分为：搭配修改 9.04、单品建议 8.83、风格建议 8.24、衣橱缺口 7.92、购前兼容性 7.71、搭配推荐 6.75。不同任务使用不同维度，以上数值只用于定位同类任务的薄弱项，不能直接合并成统一业务总分。

需要输出三套搭配且场景可行的 5 条用例中：Candidate Success@3 为 80%，Slate Success@3 为 60%，Mean@3 为 69.13，第一候选平均分为 70.70，Diversity@3 为 0.5911。预期不可行的 R04 正确返回无解，不纳入三套搭配质量统计。

当前剩余质量问题集中在：R01 商务场景与功能运动鞋的整体协调；R02 跨场景复用的场景适配；I02 第三候选质量；G02 缺口识别精度；R03、I03 的候选差异度。它们不再是路由、状态或硬约束错误，应作为后续质量优化而非系统正确性缺陷处理。

## 验证证据

- 相关回归共覆盖 199 条测试并全部获得通过结果；首次组合运行中 5 条因 PostgreSQL 5432 未监听而失败/报错，恢复数据库后定向重跑 5/5 通过；
- 真实 DeepSeek + PostgreSQL 全量运行：24/24 完成，24/24 路由正确，24/24 允许状态正确；
- 冻结协议盲评：24/24 完成，无错误或缺失用例；
- 最终评分：24/24 严格通过，硬违例率 0%，待评分断言 0；
- 24 条 v1.1 Fixture 容量审计：非预期容量不足数为 0；PILOT-R04 被正确识别为预期 infeasible；
- Judge 仍标记 `formal_locked_test_eligible=false`，因为尚未完成36条分层人工校准及其中18条双人重叠盲标。因此这些结果只能表述为 observational pilot，不得包装成正式锁定测试结论。

相关报告：

- `artifacts/evaluation/benchmark_v1_pilot_fixed6_merged_20261124.json`
- `artifacts/evaluation/benchmark_v1_pilot_fixed6_judge_20261124.json`
- `artifacts/evaluation/benchmark_v1_pilot_fixed6_final_grade_20261124.json`
- `artifacts/evaluation/benchmark_v1_fixture_capacity_audit_20261125.json`
- `artifacts/evaluation/benchmark_v1_1_i02_final_execution_20261125.json`
- `artifacts/evaluation/benchmark_v1_1_i02_final_blind_judge_20261125.json`
- `artifacts/evaluation/benchmark_v1_1_i02_final_grade_20261125_verified.json`
- `artifacts/evaluation/benchmark_v1_1_full24_systemfix_execution_20261125.json`
- `artifacts/evaluation/benchmark_v1_1_full24_systemfix_blind_judge_20261125.json`
- `artifacts/evaluation/benchmark_v1_1_full24_systemfix_final_grade_20261130.json`

## 下一步（仍限 P0/P1）

1. 已建立 Fixture 容量审计和 `--fail-on-insufficient` 门禁，区分预期 infeasible、item set 数量和核心穿搭差异。
2. 已构造 v1.1 sport fixture，并增加运行时核心组合去重选择。
3. 已完成 v1.1 I02 的 execution → blind judge → final grade 三份有效报告。
4. 已完成完整 24 条 v1.1 Pilot，未发现新增路由、状态或硬约束回归。
5. 下一阶段不再继续修改 P0/P1 正确性规则；优先完成 Judge 人工校准、锁定测试集隔离，以及对多轮和恢复用例独立运行 3 次并报告 success rate 与 pass^3。
