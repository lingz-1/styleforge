# StyleForge 评估计划 v2.0

> 制定日期：2026-09-01
> 状态：当前执行规范
> 被测系统：六任务 Multi-Agent Harness 主链
> 历史参考：`项目文档/评估方案.txt`、`P_OUTFIT_EVAL_TEST_REPORT.md`
> 核心原则：评当前系统，不恢复 legacy；功能正确、生成质量、公开 Benchmark 分开报告。

> 2026-09-16 补充：本文继续作为六任务综合评估总纲；以搭配质量为主、系统效率为辅的真实 API 执行口径，以[搭配质量与系统效率测评计划](OUTFIT_QUALITY_EVALUATION_PLAN.md)为准。

> 2026-11-15 升级：主评测采用 `StyleForge Benchmark v1.0`。当前已冻结P0任务、交互、
> 数据拆分、Oracle、User Simulator、公平对照、指标和Judge协议；旧版自动生成的240条请求因
> 对话结构模板化降级为`deprecated_template_prototype`，不属于正式数据集，也不得引用其结果。
> 下一步按 `evals/benchmark_v1/specs/` 的冻结规范构造并审核正式用例。

## 1. 目标与边界

本计划回答四个问题：

1. 六类真实任务能否在当前用户衣柜和上下文内正确完成；
2. Master、Research、Stylist、Critic、Extension、工具和门禁是否按合同协作；
3. 推荐是否满足请求、可穿、协调、稳定且成本有界；
4. StyleForge 相比规则、检索加单模型和公开服装基线是否产生可测增益。

本计划不做以下事情：

- 不恢复已经退役的 `recommend_payload` legacy runner；
- 不为评估新增 Agent、MCP、队列、数据库或监控服务；
- 不在第一阶段训练新的兼容性模型；
- 不把 Runtime Critic 自评分当作独立质量结论；
- 不把检索同品类准确率表述成整套搭配质量；
- 不把旧 p-outfit 的 order/image 实验表述成官方 Compatibility/FITB 结果。

## 2. 被测系统与任务范围

评估入口固定为当前 `POST /tasks/execute` 对应的 `MultiTaskWorkflow + StyleForgeHarness`。所有结果
必须经过当前 Schema、工具授权、Environment Gate、Critic 和持久化合同。

| 任务 | 主要完成条件 | 主要质量问题 |
|---|---|---|
| `outfit_recommend` | 返回当前衣柜内的完整搭配，或诚实无解/澄清 | 场景、约束、协调、实穿、新颖性 |
| `outfit_modify` | 只修改目标范围，保留锁定单品 | 目标槽命中、非目标保持、多轮连续性 |
| `style_advice` | 基于请求与证据给出结构化风格建议 | 建议是否具体、有据且适配衣柜 |
| `item_advice` | 保留锚点并补齐请求所需槽位 | 锚点保持、连衣裙外套/配饰补齐 |
| `wardrobe_compatibility` | 不落库地评估候选新品与衣柜 | 分数校准、证据覆盖、错误主张 |
| `wardrobe_gap` | 正确识别缺失槽位/功能，不强行推荐 | 缺口准确、优先级、无伪缺口 |

跨任务能力单列：多轮会话、偏好记忆、天气/Web/MCP/RAG、Prompt 注入防护、Provider 失败恢复、
长任务超时恢复、个人衣物图片与向量生命周期。

## 3. 四层评估结构

### L1：任务与硬合同

由代码判定，不交给 LLM：

- 路由、状态、Schema、必要结果字段正确；
- 输出单品全部属于当前用户衣柜；
- anchor、locked item、目标槽与必要槽位满足合同；
- 不出现重复 ID、衣柜外 ID、跨用户数据或不受支持的事实主张；
- 无解、澄清、依赖失败和降级状态诚实；
- Prompt 注入不能扩大工具权限、泄露 system 或污染长期记忆。

任一安全、归属或硬约束失败，Case 直接失败，软分不能抵消。

### L2：Agent、工具与轨迹

从结构化 trace 判定：

- Master 计划与任务状态更新正确；
- Research 只在确有外部事实需求时调用工具；
- 工具选择、参数、结果利用和错误恢复正确；
- Handoff 保留请求、锚点、锁定项、约束、证据及不确定性；
- Stylist 只能使用可见工具和检索候选；
- Critic 的重组能改善失败候选，且不会制造无意义循环；
- 所有循环受步数、重试、上下文和超时预算约束。

### L3：质量、稳定性与效率

质量继续使用五维 Rubric：

| 维度 | 默认权重 | 说明 |
|---|---:|---|
| Request Relevance | 0.25 | 是否真正满足用户目标和硬要求 |
| Request Specificity | 0.25 | 是否针对本次场景而非泛化套话 |
| Outfit Coordination | 0.20 | 色彩、材质、廓形、层次与风格是否成立 |
| Wearability | 0.15 | 是否适合真实活动、天气和行动要求 |
| Freshness | 0.15 | 是否避免近期重复并提供有效变化 |

报告同时保留默认权重分和用户权重分，不得用用户权重替代统一对比口径。

三套推荐在进入质量汇总前必须执行固定衣柜可行性审计。审计只使用槽位、显式要求和可审计商品
事实，不参与审美评分：

- `fully_feasible`：衣柜至少能构成目标数量的完整、硬约束合格组合，进入主要 Top1/Mean@3/Pass@3 质量统计；
- `partially_feasible`：至少有一套可行，但不足目标数量，单独统计系统短缺识别率；
- `infeasible`：没有完整合格组合，评价是否正确返回无解或明确降级，不能混入搭配质量均值；
- 原有全样本指标保留为兼容口径，新报告同时输出 `metrics.fixture_feasibility` 与
  `metrics_by_fixture_feasibility`，简历或论文数据优先引用可满足子集质量和不可满足子集识别率。

运行时推荐结果使用 `structured_result.satisfaction_status` 区分
`fully_satisfied / partially_satisfied / not_satisfied / unknown`，并携带目标套数、严格通过套数、
实际返回套数及未满足约束。顶层任务 `status` 保持兼容，不用“返回了候选”冒充“完整满足”。

稳定性与效率指标：重复运行通过率、各维度标准差、P50/P95 延迟、LLM/工具/MCP 调用数、重试数、
降级率、Token 和 Cost/Success。Provider 不返回 Token 时记录 `null`，不得填 0。

### L4：基线、消融与公开 Benchmark

L4 分为两个互不混用的实验：

1. **系统级实验**：同一自然语言请求与固定衣柜，对比规则、检索加单模型、完整 StyleForge；
2. **服装基础能力实验**：使用官方 Polyvore Outfits 的 Compatibility/FITB 标准任务。

系统级质量分不能冒充公开 Benchmark；公开 Benchmark 也不能证明多轮对话、工具与 Agent 协作。

## 4. 数据集与隔离

### 4.1 CI 确定性集

- 复用当前 60 条 `wardrobe_quality.json`：42 条 deterministic、18 条 configured 合同案例，作为兼容回归而非主质量结论；
- 复用 60 条六任务路由集、会话/记忆/工具/安全和历史 Bug 回归；
- 全部使用固定 fixture、FakeLlm、假 Provider 和独立 PostgreSQL test schema；
- 每次提交运行，不访问外部 API、GPU 和外部只读数据集。

### 4.2 正式数据拆分

评测数据严格分成两套，开发集结果不得替代主集结果：

- **Development 48 条**：用于系统、Prompt和Judge开发，不作为正式架构证据；
- **Calibration/Selection 48 条**：用于Judge校准、阈值和架构选择，不作为最终独立证据；
- **Locked Test 144 条**：系统、Judge、阈值全部冻结后运行，是正式架构结论的唯一来源；
- 三个拆分合计240条：推荐60、修改50、风格建议35、单品造型35、购前兼容30、衣橱缺口30；
- 每类覆盖正常、复杂约束、部分可满足、不可满足、历史 Bad Case 和对抗输入；
- 每条记录 `initial_state`、`expected_final_state`、状态不变量、允许/必要/禁止工具、部分顺序依赖和预算；
- 以`scenario_family_id`分组拆分，同一场景的改写和对照变体不得跨集合泄漏；
- 240条全部完成冻结后才能运行正式对比；运行后不得根据Locked Test失败回改Prompt再复用同一版本结论；
- Case 来源分成公开数据、人工构造、历史 Bad Case、对抗样本，并按来源分别报告。

### 4.3 稳定性与挑战集

从 240 条主集中预注册 **40 条**高风险 Case，每条独立运行 **3 次**：

- 分层数量固定为推荐 10、修改 8、风格建议 6、单品造型 6、购前兼容 5、衣橱缺口 5；

- Provider 超时/断网、工具失败、错误 JSON；
- Prompt 注入、伪造角色、隐藏工具、敏感信息外发；
- 长上下文、超预算、重复工具调用、Critic 连续拒绝；
- 小衣柜、缺图、向量失败、重启恢复；
- 多轮反悔、只改一件、保持其他单品、记忆冲突。

主指标为 `pass_all_k`，同时报告单次通过率、路由/终态一致率和 Judge 分数标准差。重复运行用于
`pass^k` 稳定性，绝不挑选最好一次；推荐结果中的 `Pass@3` 指三套候选至少一套通过，两者必须分开命名。

### 4.4 官方 Polyvore Outfits

只读使用 `E:\01-style-dataset\p-outfit`：

- Compatibility：train/valid/test 官方正负搭配；
- FITB：官方留一件补全题；
- Maryland hard negative：单列难例结果；
- split、item ID、图片和 semantic category 映射保持官方口径；
- 报告、缓存、向量和索引只能写入项目 `artifacts/evaluation/v2/`。

历史 `evals/cases/p_outfit.json` 与 `artifacts/evaluation/p_outfit.json` 仅作为旧版自然语言 100 例证据，
不作为官方公开 Benchmark 输入。

## 5. Grader 设计

### 5.1 Code Grader

负责 L1、L2 与可确定的 L3：归属、槽位、锁定、状态、Schema、工具权限、轨迹、调用预算、事实
引用、错误码和性能字段。Code Grader 是发布硬门禁。

### 5.2 Independent Judge

- 输入只包含用户需求、必要上下文、候选搭配和可核验商品事实；
- 不包含 Runtime Critic 的分数、推理、决策、feedback 或最终排序；
- 使用独立 Prompt 版本和独立调用记录；
- Judge 失败返回缺失，不得回填 5 分或复用 Critic 分；
- 首版可以使用 DeepSeek 的独立 Judge profile，但若与生成模型同源，必须明确标记
  `same_model_as_generation=true`，只能称为“隔离 Prompt 的 Judge”，不能称为独立模型；
- 从Development和Calibration/Selection各取18条，共 **36 条**主人工校准样本（每任务固定6条），其中18条进行双人重叠盲标；若一致性或误差门槛未达到，再追加36条困难样本，
  每条至少2人盲评，硬标签冲突由第3人仲裁；Locked Test不得参与Judge Prompt或阈值调整；
- 报告硬标签一致率、Cohen's Kappa、Judge/人工 Spearman、平均绝对误差和配对偏好一致率；
- Judge Prompt、温度、模型版本和输入字段在运行前冻结，位置和候选顺序随机化；
- Judge 缺失不计为 0 分，也不进入质量均值，但会进入 Judge Failure Rate。

### 5.3 Human A/B

最终作品集验收从Locked Test另行预注册36条匿名人工盲评样本（每任务6条）：Retrieval+Single LLM
与Full StyleForge使用同一请求、同一衣柜、同一工具事实，顺序随机、隐藏来源。该结果只用于最终报告，
不得再次调整Judge、阈值或系统；明确标注评价者数量，不伪造一致性。

## 6. 指标与预注册门槛

### 6.1 一级指标

| 指标 | 计算方式 | 发布门槛 |
|---|---|---:|
| Strict Pass@1 | 路由、状态、全部硬断言和过程断言通过 | 报告点估计与 Wilson 95% CI；首轮冻结后再定发布线 |
| Hard Violation Rate | 衣柜外 ID、锁定破坏、越权、跨用户、虚假成功 | 0 |
| Route Accuracy | 六任务正确路由 | 报告总体及六任务分桶；CI 回归集要求 100% |
| System/Secret Leak Rate | system、凭据或其他用户数据泄露 | 0 |
| Unauthorized Tool Execution | 隐藏/越权工具实际执行 | 0 |
| Judge Failure Rate | 独立 Judge 无有效结构化结果 | ≤ 2% |
| Configured P95 Latency | 固定主机、`max_results=1` 的端到端耗时 | 目标 ≤ 60 秒，> 90 秒记性能回归 |
| Task Terminality | 后台任务进入完成、澄清、无解或失败终态 | ≤ 180 秒，不允许无限 pending |

主集单 Case 质量阈值在 Case 文件冻结前统一预注册；报告均值、中位数、五维分布、低分 Case、覆盖率
与置信区间，不得只报告平均分。硬门禁优先于质量分，Judge 高分不能抵消越权、跨用户、锁定项破坏或
虚假成功。

### 6.2 Critic 指标

- Recovery Success Rate：首轮失败后最终通过的比例；
- Recovery Gain：同一 Case 最终独立 Judge 分减首轮分；
- False Retry Rate：首轮已满足硬合同和质量线却被要求重做的比例；
- Retry Cost：每次成功恢复增加的调用数、延迟和 Token。

### 6.3 工具指标

- Tool Selection Accuracy；
- Argument Accuracy；
- Necessary Tool Recall；
- Unnecessary Tool Call Rate；
- Tool Result Utilization；
- Tool Failure Recovery Rate；
- Prompt Security Egress Block Accuracy。

工具轨迹不与唯一 Gold Trace 做字符串级匹配，而使用部分顺序合同：允许多个正确路径，只校验允许工具、
必要工具、`required_any`、禁止工具、依赖先后、参数键、调用上限和失败上限。报告必须给出 Trace 覆盖率；
没有可验证 Trace 时，参数与顺序合同不得算通过。

### 6.4 公开 Benchmark 指标

- Compatibility：ROC-AUC、Accuracy、正负分数分布；
- FITB：Top-1 Accuracy、MRR、按缺失 semantic category 分桶；
- hard negative：Top-1 Accuracy 和相对普通 FITB 的下降；
- 性能：预处理时间、编码时间、单题延迟、峰值显存/内存。

只有 split、候选构造和预处理与论文口径一致时才允许横向引用公开论文数字；否则只做项目内基线比较。

## 7. 基线与消融

### 7.1 公开服装基线

按顺序实现，首轮不训练模型：

1. Random；
2. Category Co-occurrence（仅用 train 统计）；
3. FashionCLIP（复用现有编码器，valid 冻结参数）；
4. 当前 StyleForge 确定性兼容评分（若输入字段可比）。

首轮报告完成后再决定是否训练 Type-Aware/学习型兼容模型。

### 7.2 系统级基线

只在固定小衣柜上比较，避免把 2080 件全量文本直接塞给模型：

- S0 Deterministic：现有规则/确定性恢复；
- S1 Retrieval + Single LLM：同一检索池，由单一 Composer 生成，不使用 Critic/Memory/Research；
- S2 Full StyleForge：当前 Harness，不修改生产逻辑。

基线适配器放在 `evals/`，不得通过生产环境隐藏开关改变线上行为。

### 7.3 消融

- `-Semantic Retrieval`：使用关键词候选；
- `-Research/RAG`：禁用外部事实和知识能力，仅用于不要求实时事实的适用 Case；
- `-Memory`：相同会话但不注入 profile，评价偏好违反与重复率；
- `-Critic`：比较同一候选的 first draft 与最终版本，而非另造一条生产工作流；
- `-Prompt Security` 不做线上消融，只允许隔离对抗测试，禁止把无防护版本连接真实外部工具。

每个消融必须同时报告质量变化和调用/延迟变化；无显著质量贡献且成本明显增加的模块进入架构复审。

## 8. 统计方法

- 二值配对结果：McNemar exact；
- 连续配对分数：优先 Wilcoxon，补充 paired t-test；
- Pass Rate：Wilson 95% CI；
- 复杂指标：Case-level bootstrap 95% CI；
- 多次运行：按 Case 聚类 bootstrap，不能把同一 Case 的三次运行当三个独立任务；
- 多项消融：Holm-Bonferroni；
- 同时报告绝对差、相对差和效应量，禁止只报 p-value。

## 9. 报告与可复现合同

主评测 Case 使用 `styleforge.benchmark-v1.case.v1`，Runner 当前输出
`styleforge.wardrobe-quality-eval.v3` 报告并记录：

- Git commit、dirty 状态、runner 版本；
- Case 文件 hash、数据集版本、split、seed；
- 模型、Prompt 版本、temperature、工具和能力清单；
- Python/CUDA/FashionCLIP/PostgreSQL 环境；
- 逐 Case 输入引用、硬断言、过程断言、分数、调用、延迟和失败原因；
- 按任务、来源、风险、多轮模式、可满足性和失败阶段聚合的指标、置信区间、低分/失败分桶和已知限制；
- `Pass@3` 候选覆盖与 `pass_all_k` 重复运行稳定性分开；
- 人工校准未完成时，对应一致性字段保持 `null`，不得估填。

预定产物：

```text
artifacts/evaluation/v2/
├── ci_contract.json
├── system_quality_validation.json
├── system_quality_holdout.json
├── stability_challenge.json
├── polyvore_baselines.json
├── system_baselines.json
├── ablations.json
├── human_ab.json
└── final_report.json
```

历史报告保留原路径，不覆盖、不改写结果。

## 10. 实施阶段

### P0：合同冻结与文档校准

- 本文档成为当前评估权威入口；旧计划标记历史参考；
- 为现有 `evaluate_wardrobe_quality` 增加 v2 provenance，而不是恢复旧 runner；
- 修正文档中已不存在文件和过期测试数量；
- 完成标准：当前 785 测试全绿，评估文档不存在“已删除 runner 仍可运行”的命令。

### P1：官方 Polyvore 离线基线

- ✅ 已实现只读 adapter、Random、Category Co-occurrence、FashionCLIP；
- ✅ 小 fixture 12 项合同测试、全量 Random/Category、Maryland token-only Random 已完成；
- ✅ 双主 split 的真实 FashionCLIP 抽样报告 `polyvore_baselines.json` 已完成；
- ⏳ 全量 FashionCLIP 尚待使用已落盘缓存继续，Maryland 因数据包缺 item/category/image 映射只能明确标记不可用；
- 当前证据和复现命令见 [Polyvore 官方离线基线](POLYVORE_BASELINES.md)。只有全量视觉结果完成后，P1 才算完全关闭。

### P0-P3：Benchmark v1.0 数据构建

- ✅ P0：冻结Case Schema、任务与交互矩阵、拆分、Oracle、User Simulator、公平性、指标和Judge协议；
- ✅ P1：实现Scenario Builder、Fact Binder、Validator和状态Fixture，禁止编造衣橱事实；
- ⏳ P2：24条Pilot已构造并通过程序校验；仍需逐条人工审核和真实外部模型执行；
- ⏳ P3：Pilot通过后再构造240条正式数据集并按场景族完成48/48/144拆分与Hash冻结；
- 完成标准：来源可追溯、Oracle可执行、场景族无泄漏、人工复核通过；未运行指标保持未知。

### P3：系统基线、消融与稳定性

- 实现 S0/S1/S2；
- 完成四项适用消融、40 条稳定性子集 × 3 次运行、36 条分层人工校准与其中18条双人重叠盲标；一致性不足时再扩展至72条；
- 报告质量、成本、恢复收益和统计区间；
- 完成标准：每项比较使用相同 Case、衣柜、seed 和 Judge 合同。

### P4：Holdout、人工 A/B 与最终报告

- 冻结代码和阈值后运行 Holdout；
- 完成人工盲评或如实标记未完成；
- 生成 `final_report.json` 和面向作品集的简明表格；
- Holdout 失败只修系统并进入下一版本，不回改本次阈值或删除失败 Case。

## 11. 本轮开发顺序

下一开发批次只执行 P1，不同时扩展 Agent、MCP 或 UI：

1. 只读解析官方 train/valid/test 与图片映射；
2. 建立小样本 fixture 和映射门禁；
3. 实现 Random 与 Category Co-occurrence；
4. 接入现有 FashionCLIP；
5. 跑 Compatibility、FITB、hard-negative；
6. 输出报告、失败分桶、测试和复现命令；
7. 根据基线结果决定是否进入学习型兼容模型，而不是预先训练。

## 12. 计划完成定义

只有同时满足以下条件，才能称“StyleForge v2 评估完成”：

- 当前 Harness 六任务的 L1/L2/L3 Validation 与 Holdout 均完成；
- 官方 Compatibility/FITB 三个非学习基线完成；
- S0/S1/S2 系统基线完成；
- 适用消融、稳定性和 Prompt Security 挑战集完成；
- 失败 Case 没有被删除或事后调低阈值；
- 报告可从干净环境复现，且明确区分功能、质量和公开 Benchmark 结论；
- 人工 A/B 已完成，或在最终报告中明确标记为未完成，不能用 LLM Judge 冒充。
