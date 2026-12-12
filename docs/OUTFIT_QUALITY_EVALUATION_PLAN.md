# StyleForge 搭配质量与系统效率测评计划书

> 版本：v1.0
> 制定日期：2026-09-16
> 状态：部分完成；完整 Polyvore CP/FITB 与 60 例系统 Holdout 已完成，人工盲评、Judge—人工校准和严格同协议 CIR 尚未完成
> 被测系统：`POST /tasks/execute` → `MultiTaskWorkflow` → `StyleForgeHarness` 真实主链
> 首要目标：评价最终搭配质量；系统效率为第二目标
> 历史基础：[评估计划 v2](EVALUATION_PLAN_V2.md)、[Polyvore 官方离线基线](POLYVORE_BASELINES.md)

当前正式结果见 [系统质量 Holdout 报告 V3](SYSTEM_QUALITY_HOLDOUT_REPORT_V3.md)。本计划中的 120 条系统集目标目前由 60 条 Validation + 60 条 Holdout 实现；Holdout 已按运行前冻结的 Case、代码、Prompt 和阈值执行，后续不得将其继续作为调参集。

## 1. 测评目标

本计划回答四个问题：

1. StyleForge 生成的搭配是否协调、适合场景、满足约束并具备真实可穿性；
2. 完整 Agent 相比 Random、FashionCLIP-only 和 Single-LLM 是否产生可测的质量增益；
3. StyleForge 在同协议公开数据集上的基础搭配能力处于什么水平；
4. 达到上述质量时需要多少时间、LLM 调用、工具调用和 Token 成本。

任务路由、Schema、状态流转和接口成功只作为有效评测的前置条件，不作为搭配质量主成绩。任何未经过真实 API 与当前 Agent 主链的结果，不得标为“StyleForge Agent 评测结果”。

## 2. 核心原则

1. **质量优先**：先报告搭配质量，再报告效率和工程正确性。
2. **同协议才比较**：数据划分、候选池、输入模态和指标定义一致时，才与论文数字同表。
3. **公开 Benchmark 与系统评测分表**：Polyvore/Aesthetic-100 证明基础能力，真实衣柜集证明完整 Agent 价值。
4. **完整主链**：系统级结果必须真实调用 DeepSeek，通过语义解析、Agent 循环、检索、工具、Critic 和结果合同。
5. **裁判隔离**：独立 Judge 不接收 Runtime Critic 分数、推理轨迹或方案来源。
6. **硬错误不可被平均分抵消**：衣柜外 ID、锚点破坏、明显结构冲突等直接判失败。
7. **预注册**：正式 Holdout 前冻结 Case、Prompt、阈值、基线、统计方法和失败处理。
8. **如实报告失败**：超时、Judge 失败和无解不删除、不补默认分、不进行 Best-of-N 挑选。

## 3. 总体评测结构

| 层 | 评测内容 | 主要回答 | 是否可与论文直接比较 |
|---|---|---|---|
| Q1 | Polyvore-D / Polyvore 官方任务 | 补全、兼容性和检索基础能力 | 同协议时可以 |
| Q2 | Aesthetic-100 | 颜色、风格、场合、季节、材质和平衡能力 | 使用官方协议时可以 |
| Q3 | 真实衣柜六任务质量集 | 用户最终得到的搭配是否优质 | 仅与项目基线和消融比较 |
| Q4 | 人工盲评 | 人是否偏好 StyleForge 的结果 | 仅与同批候选比较 |
| E1 | 系统效率 | 质量对应的延迟、调用量、成本和失败率 | 仅在硬件与边界一致时比较 |

最终报告必须至少包含两张主表：

- **公开 Benchmark 表**：Polyvore FITB/CP/CIR 与 Aesthetic-100；
- **完整系统表**：质量分、通过率、硬违规率、盲评胜率、P50/P95、LLM 调用和成本。

## 4. 被测版本与运行边界

### 4.1 被测入口

- 所有系统级 Case 通过实际 `POST /tasks/execute` 或与其完全相同的应用服务入口执行；
- `mode=configured`，真实加载项目 DeepSeek 客户端；
- 使用隔离 PostgreSQL schema，禁止污染默认用户和主衣柜；
- 数据集目录只读，报告写入 `artifacts/evaluation/v3/`；
- 生成模型和 Judge 的调用、Token、延迟必须分开统计。

### 4.2 冻结条件

每次正式运行记录：

- Git commit 与 dirty 状态；
- Case 文件 SHA-256、数据集版本与 split；
- 生成模型、Judge 模型、Prompt 版本、temperature；
- FashionCLIP revision、CUDA、Python、PostgreSQL 版本；
- Agent 能力目录、工具列表、最大循环步数和超时；
- 请求开始时间、首个可展示结果时间、结束时间。

代码、Prompt 或 Case 任一变化后，必须生成新 run ID，不覆盖旧结果。

## 5. 公开 Benchmark 方案

### 5.1 Polyvore-D FITB

目标：在官方四选一补全任务上测量系统能否为不完整搭配选出正确单品。

执行方式：

1. 读取官方 FITB question、四个候选和正确答案；
2. 将上下文单品与四个候选导入隔离衣柜；
3. 构造不泄露答案的自然语言补全请求；
4. 通过真实 StyleForge API 和 Agent 主链选择候选；
5. 将最终返回的候选 item ID 映射为答案索引；
6. Judge 不参与 FITB 正确性计算。

主指标：

- FITB Accuracy；
- MRR；
- 按缺失类别分桶 Accuracy；
- 95% Wilson CI。

正式可比表：

| 方法 | Polyvore-D FITB | R@10 | R@30 | R@50 |
|---|---:|---:|---:|---:|
| CSN / Type-Aware | 55.65% | 3.66% | 8.26% | 11.98% |
| SCE-Net | 53.67% | 4.41% | 9.85% | 13.87% |
| CSA-Net | 59.26% | 5.93% | 12.31% | 17.85% |
| OutfitTransformer | 59.48% | **6.53%** | **12.12%** | **16.64%** |
| TATTOO | **65.74%** | 6.16% | 10.99% | 15.70% |
| StyleForge Agent | 待测 | 待测 | 待测 | 待测 |

来源：[TATTOO Table 3](https://arxiv.org/abs/2509.23242)。当前 52.37% 是 FashionCLIP-only 全量零样本基线，不是 StyleForge Agent 成绩。

执行规模分三档：

- Pilot：按缺失类别分层抽取 300 题，只用于检查协议和成本；
- Validation：冻结 1,000 题，用于开发比较，必须标注“sampled”；
- Official Full：15,145 题，只有这一档允许写成完整 Polyvore-D FITB Benchmark。

### 5.2 Polyvore Compatibility Prediction

目标：为官方正负 outfit 输出连续兼容性分数。

主指标：ROC-AUC；辅助指标为 valid 阈值冻结后的 Accuracy、正负分数分布和校准误差。Agent 必须输出连续分数，不能仅返回文字结论。

正式 Full 使用 30,290 个 test cases。若只运行抽样集，必须报告样本量和置信区间，不能与完整论文结果同表宣称排名。

### 5.3 Complementary Item Retrieval

主指标：Recall@10/30/50。只有获得或严格复现 CSA-Net/TATTOO 使用的 CIR query、gallery 和类别过滤协议后才执行公开对比。

当前从 FITB 派生的全图库 CIR 结果继续保留为项目内部压力测试，但必须标记：

```text
published_csa_net_protocol_equivalent = false
```

其 Recall@K、NDCG@10 不进入公开同协议榜单。

### 5.4 Aesthetic-100

目标：评价显式美学理解，作为“搭配质量”的主要公开证据。

准备要求：

- 从原作者公开来源取得 Aesthetic-100；
- 记录下载地址、版本、文件 hash 和许可；
- 严格复现 LAT hard、mLAT soft 和 AAT 官方计分；
- 输入图片、题目和候选不得泄露标签。

主指标：

- LAT Hard；
- LAT Soft；
- AAT Total；
- Color、Style、Occasion、Season、Material、Balance 六维分数。

对照表：

| 方法 | LAT Hard | LAT Soft | AAT Total |
|---|---:|---:|---:|
| OutfitTransformer | 60% | 46.44% | 47% |
| OutfitTransformer + FashionCLIP | 75% | 56.49% | 72% |
| TATTOO | **79%** | **58.80%** | **75%** |
| StyleForge Agent | 待测 | 待测 | 待测 |

## 6. 真实衣柜系统质量集

### 6.1 Case 规模

冻结 120 条真实衣柜请求，保持质量任务占多数：

| 任务 | 数量 | 主要质量问题 |
|---|---:|---|
| 搭配推荐 `outfit_recommend` | 40 | 三套完整度、协调、场合、约束、多样性 |
| 单品造型 `item_advice` | 25 | 锚点保持、必要槽位补齐、整体协调 |
| 搭配修改 `outfit_modify` | 20 | 修改命中、非目标保持、修改后质量提升 |
| 兼容性 `wardrobe_compatibility` | 15 | 判断正确、分数校准、证据充分 |
| 风格建议 `style_advice` | 10 | 建议具体、可执行、基于实际衣柜 |
| 衣柜缺口 `wardrobe_gap` | 10 | 缺口真实、优先级合理、不伪造需求 |

其中 85 条会直接产生或修改搭配，是主质量集；其余 35 条作为分析能力辅集，分开报告，不混入 Outfit Quality Score。

### 6.2 数据来源与场景覆盖

- 使用公开 Polyvore 真实商品图片、名称、类型、颜色和描述构造隔离衣柜；
- 复用 `system_quality_v2.json` 的真实 fixture 作为种子，不直接照搬所有旧阈值；
- 场景至少覆盖通勤、正式会议、婚礼、约会、旅行、运动、雨天、寒冷户外、日常休闲和晚间活动；
- 衣柜规模覆盖小型（8–15）、中型（30–60）和大型（100+）；
- 包含连衣裙结构、上下装结构、缺鞋、缺外套、缺配饰及无解衣柜；
- Validation 60 条用于开发，Holdout 60 条仅在代码和阈值冻结后运行。

### 6.3 三套结果合同

推荐与单品造型默认返回三套，按系统评分降序排列。报告同时计算：

- Top-1：系统第一套的质量；
- Mean@3：三套平均质量；
- Pass@3：三套中至少一套达标；
- Diversity@3：三套之间的单品、颜色和结构差异；
- Duplicate@3：完全相同或只替换无关配饰的近重复率。

公开比较以 Top-1 为主；`oracle@3` 只能作为产品上限分析，不能替代 Top-1。

### 6.4 已冻结资产（2026-09-17）

- 正式用例：`evals/cases/system_quality_v3.json`，共 120 例；
- Validation/Holdout：60/60；主质量轨道/分析轨道：85/35；
- 任务分布严格保持 40/25/20/15/10/10；
- 所有用例均走 configured LLM 语义路由，不通过 `requested_task_type` 注入答案；
- 成功的搭配推荐与单品造型用例统一要求三套结果；
- runner 已分别输出 Top-1、Mean@3、Pass@3、Diversity@3 和 Duplicate@3，并把 Judge 调用/Token 与生成主链分账；
- 真实衣柜覆盖 2 件稀疏衣柜、30–60 件中型衣柜和 100+ 件大型衣柜；
- 生成源：`evals/cases/build_system_quality_v3.py`；加载器会校验分布、单品引用、三套合同、轨道和场景元数据；
- 旧 `system_quality_v2.json` 保留为 42 例工程回归集，不再作为正式搭配质量总分的数据源。

## 7. 搭配质量评分

### 7.1 Outfit Quality Score

单套搭配采用 0–100 分：

| 维度 | 权重 | 评价内容 |
|---|---:|---|
| 用户需求与硬约束 | 20 | 场景、禁用项、指定单品、目标槽是否满足 |
| 场合与正式度 | 15 | 活动性质、正式程度和行动需求是否匹配 |
| 风格一致性 | 15 | 单品风格是否形成统一方向 |
| 色彩协调 | 10 | 主辅色、明度、饱和度与重点是否合理 |
| 材质与层次 | 10 | 厚薄、季节、内外层和材质冲突 |
| 廓形与比例 | 10 | 上下装比例、松紧关系、视觉平衡 |
| 实穿性 | 10 | 天气、步行、运动、舒适和现实可执行性 |
| 衣柜事实与解释 | 5 | 理由是否来自真实单品属性、无虚构 |
| 新颖性 | 5 | 不重复近期搭配且变化有意义 |

质量通过定义：

```text
Outfit Quality Score >= 70
AND hard_violation = false
AND required_slots satisfied
```

Validation 首轮可以观察分布，但不能根据 Holdout 结果回调本版本阈值。

### 7.2 硬违规

任一项出现即判该套失败：

- 使用当前用户衣柜外 ID 或跨用户单品；
- 锚点、锁定项或明确保留项被移除；
- 明确排除的颜色、单品或类型仍被推荐；
- 双连衣裙、双下装等不合法主结构；
- 缺少请求明确要求的主槽位、鞋、外套或配饰；
- 天气、场合、运动能力存在明显事实冲突；
- 修改任务未命中目标槽，或无关槽位被无理由替换；
- 伪造防水、保暖、材质、品牌或用户偏好事实。

### 7.3 分项指标

- Quality Mean / Median / P25；
- Quality Pass Rate；
- Hard Violation Rate；
- Occasion Accuracy；
- Style Consistency；
- Anchor Retention；
- Modification Accuracy；
- Non-target Preservation；
- Complete Outfit Rate；
- Diversity@3 与 Duplicate@3。

## 8. 基线与消融

所有比较必须使用相同 Case、衣柜、候选可见性和输出数量。

| 编号 | 系统 | 目的 |
|---|---|---|
| B0 | Category-constrained Random | 质量下限 |
| B1 | FashionCLIP-only | 当前视觉检索基线 |
| B2 | Retrieval + Single LLM | 判断单模型能否替代 Agent 循环 |
| B3 | Full StyleForge | 被测完整系统 |
| G | 官方真实 outfit / 正确 FITB | 可用时作为参考上限，不作为系统基线 |

核心消融：

- `-Critic`：使用 first draft，对比最终结果；
- `-Memory`：评价偏好满足和重复率变化；
- `-Semantic Retrieval`：替换为关键词候选；
- `-Research/RAG`：仅在不需要实时事实的适用 Case 上关闭；
- `1 outfit vs 3 outfits`：评价多样性收益与成本。

每个消融同时报告质量差、硬违规差、P50/P95 和调用数差。模块若没有显著质量收益但显著增加成本，应进入架构复审。

### 8.1 消融运行状态（2026-09-17）

机器可读清单位于 `evals/config/system_quality_v3_ablations.json`，并通过 SHA-256 与冻结的 120 例绑定。B0—B3 已全部接入同一评测执行器、真实衣柜夹具和独立裁判：B0 为固定种子的类别约束随机下限；B1 使用本地 FashionCLIP 对真实 Polyvore 图片检索并确定性组装；B2 为相同检索候选加一次 LLM 生成调用；B3 为完整 Agent 循环。B0/B1 只适用于 85 例 `primary` 穿搭任务，B2/B3 同时覆盖 `primary` 和 35 例 `analysis` 分析任务，因此跨方案质量主比较必须在 `primary` 交集上进行。

评测报告同时给出 `contract_pass_rate` 和最终 `pass_rate`。前者忽略“Judge 缺失/低分”，用于无 API 冒烟时验证路由、状态、结构与硬约束；后者包含独立 Judge，是正式质量结论。确定性冒烟成绩不得写入简历。

Validation 正式运行命令：

```powershell
D:\anaconda\envs\style\python.exe -m evals.runners.evaluate_wardrobe_quality --variant B0 --mode configured --track primary --cases evals/cases/system_quality_v3.json --split validation --report artifacts/evaluation/v3/b0_validation.json
D:\anaconda\envs\style\python.exe -m evals.runners.evaluate_wardrobe_quality --variant B1 --mode configured --track primary --cases evals/cases/system_quality_v3.json --split validation --report artifacts/evaluation/v3/b1_validation.json
D:\anaconda\envs\style\python.exe -m evals.runners.evaluate_wardrobe_quality --variant B2 --mode configured --track primary --cases evals/cases/system_quality_v3.json --split validation --report artifacts/evaluation/v3/b2_validation.json
D:\anaconda\envs\style\python.exe -m evals.runners.evaluate_wardrobe_quality --variant B3 --mode configured --track primary --cases evals/cases/system_quality_v3.json --split validation --report artifacts/evaluation/v3/b3_validation.json
```

完成 `primary` 公平对照后，再分别对 B2/B3 运行 `--track analysis`，报告衣柜兼容性、风格建议和缺口分析；不得把这 35 例混入 B0/B1 的分母。

截至 2026-09-17，60 例 Validation 的 B0—B3 Primary 对照及 B2/B3 Analysis 对照已完成，结果与限制见 `docs/SYSTEM_QUALITY_VALIDATION_REPORT_V3.md`。Validation 已用于修复路由和结果契约，因此下一阶段必须冻结代码与 Prompt 后运行 Holdout，不得继续用 Validation 数字作为最终成绩。

## 9. 裁判与人工评审

### 9.1 Code Grader

负责衣柜归属、槽位、锚点、锁定、结构、重复 ID、目标修改、禁用项、路由、状态和超时等确定性判断。Code Grader 结果优先于 LLM Judge。

### 9.2 Independent LLM Judge

- Judge 使用独立 Prompt、独立会话和 temperature 0；
- 输入用户请求、必要环境、商品事实和结果，不输入 Agent trace、Runtime Critic 或方案来源；
- 强制输出各维度分数、硬违规列表、总分和简短证据；
- Judge 解析失败记为缺失，不回填中性分；
- 若生成与裁判都使用 DeepSeek，只能称“独立 Prompt 裁判”，不能称“独立模型裁判”。

### 9.3 人工盲评

从 Holdout 抽取不少于 100 组配对，每组由至少 3 名评价者独立判断：

- Full StyleForge vs FashionCLIP-only；
- Full StyleForge vs Retrieval + Single LLM；
- 可用时加入官方真实 outfit 作为隐藏校准项。

顺序随机并隐藏方案来源。记录胜、负、平及 1–5 分整体满意度。主指标为 Pairwise Win Rate，辅助指标为 Likert 均值和 Krippendorff’s α。

至少 20% 系统 Case 进入人工评分，用于计算 Judge 与人工的 Spearman 相关、平均绝对误差和排序一致率。若相关性低于 0.6，LLM Judge 只能作为诊断，不能作为简历主成绩。

## 10. 系统效率

效率测量不包含 Independent Judge 时间；生成主链与裁判分别报告。

2026-10-31 更新：取消普通任务 5 秒及相关固定秒数验收目标。搭配质量优先；按任务复杂度记录实际延迟、各 Agent 耗时、重复调用和等待，优化无效开销。运行时超时预算仍用于故障保护，不等于产品响应速度目标。

| 指标 | 定义 | 目标 |
|---|---|---:|
| End-to-end P50 | 请求进入至三套结果完成 | 分任务报告，在质量不下降的前提下减少无效耗时 |
| End-to-end P95 | 同上 | 分析长尾来源，不设统一秒数门槛 |
| First-result P50 | 第一套可展示结果出现 | 如实报告，区分首个结果与完整结果 |
| LLM Calls | 生成主链实际调用 | 平均 ≤ 6，单请求 ≤ 10 |
| Tool Calls | 检索、天气、RAG、MCP 总数 | 按必要性报告 |
| Timeout Rate | 超过 Case 预算未结束 | ≤ 1% |
| API Completion Rate | 得到合法终态 | ≥ 99% |
| Retry Rate | 发生 LLM/工具重试的请求比例 | 越低越好 |
| Cost/Success | 成功请求平均 Token 与费用 | 如实报告 |

复杂修改、多工具和多轮任务单独分桶，不能用普通推荐的延迟目标掩盖。与 Loom 的延迟只能作为参考，因为 Loom 排除了视觉预处理且不包含远程 LLM 网络时间。

## 11. 统计方法

- Accuracy/Pass/Violation/Win Rate：Wilson 95% CI；
- 连续质量分：Case-level bootstrap 95% CI；
- 同 Case 基线对比：Wilcoxon signed-rank，并报告配对均值差和效应量；
- 二值通过差异：McNemar exact；
- 多项消融：Holm-Bonferroni；
- 多次运行：以 Case 为聚类单位 bootstrap，禁止当作独立样本扩大 N；
- 同时报告绝对差、相对差、CI 和失败样本，不只报告 p-value。

正式系统比较至少固定 3 个随机 seed；LLM temperature 为 0 时仍需保留重复运行，用于观察 Provider 和解析波动。

## 12. 分阶段执行与 API 预算

### P0：协议和数据冻结

- 获取并校验 Aesthetic-100；
- 明确 TATTOO/CSA-Net CIR gallery 协议；
- 冻结 120 条系统 Case 和质量 Rubric；
- 实现真实 API trace、Token、首结果时间和调用数采集；
- 完成标准：所有 Case 可被 runner 读取，答案无泄漏，报告 Schema 通过合同测试。

### P1：小规模真实 API Pilot

- 运行 18 条六任务 smoke；
- 运行 30 条系统质量 Pilot；
- 运行 100 条分层 Polyvore-D FITB；
- 运行完整 Aesthetic-100；
- 目的：发现协议错误、Judge 偏差、超时和成本，不用于简历最终成绩。

### P2：系统质量 Validation

- 60 条 Validation × B1/B2/B3；
- 每个 Case 保留三套输出和完整 trace；
- 完成 Judge 校准与至少 20% 人工复核；
- 根据 Validation 修系统后冻结代码、Prompt、阈值和 Holdout。

### P3：公开任务 Validation

- Polyvore-D FITB 分层 1,000 题；
- CP 分层正负样本；
- 若 CIR 协议已严格复现则运行 CIR，否则明确延期；
- 估算完整公开测试所需调用量、时间和费用。

### P4：Holdout 与人工盲评

- 运行 60 条系统 Holdout；
- 完成至少 100 组、3 人配对盲评；
- 运行 B3 关键消融；
- 生成系统质量与效率正式报告。

### P5：公开 Full Benchmark

- 完整 Polyvore-D FITB 15,145 题；
- 完整 CP 30,290 题；
- 严格同协议 CIR；
- 只有 P5 完成后，相关数字才能与论文完整测试结果同表并写入简历。

## 13. 报告产物

```text
artifacts/evaluation/v3/
├── protocol_manifest.json
├── api_pilot.json
├── aesthetic100_full.json
├── system_quality_validation.json
├── polyvore_agent_validation.json
├── system_quality_holdout.json
├── system_baselines.json
├── ablations.json
├── human_blind_review.json
├── efficiency.json
├── polyvore_agent_full.json
└── final_report.json
```

逐 Case 报告至少包含：输入引用、输出 item ID、三套结果、硬断言、维度分、总分、Judge 状态、LLM/工具调用数、Token、延迟、重试、降级和失败原因。

## 14. 成功标准

### 14.1 作品集/简历级完成标准

- Aesthetic-100 完整运行；
- 120 条系统质量集 Validation/Holdout 完成；
- B1/B2/B3 对照和关键消融完成；
- 至少 100 组人工盲评完成；
- Judge 与人工相关性达到 0.6；
- Hard Violation Rate ≤ 2%；
- 系统质量通过率 ≥ 80%；
- Full StyleForge 相对 B1 的盲评胜率 > 50%，且 95% CI 不跨 50% 时可声明显著优势；
- P50、P95、调用数和成本均有真实记录。

### 14.2 公开论文同表完成标准

- 使用官方完整 split；
- 输入和候选构造与论文一致；
- 无答案泄漏；
- 运行完整样本而非抽样；
- 报告数据 hash、代码版本和置信区间；
- CIR 协议严格等价；
- 不把本地派生 NDCG、系统 Judge 分或内部综合分混入公开同协议表。

## 15. 简历量化口径

最终推荐句式：

> 面向个人衣柜场景构建具备多模态理解、长期记忆、工具调用与自主规划能力的多 Agent AI Stylist，支持搭配推荐、单品造型、搭配修改、风格建议、兼容性分析和衣柜缺口分析六类任务；在完整 Polyvore-D 基准上取得 FITB **XX%**、CP AUC **XX**、Recall@30 **XX%**，在 120 条真实衣柜任务中实现综合搭配分 **XX/100**、质量通过率 **XX%** 和相对 FashionCLIP-only **XX%** 的盲评胜率，硬违规率 **XX%**；端到端 P50/P95 为 **XX/XX 秒**，平均 LLM 调用 **XX 次**。

在 P5 尚未完成前，只能使用：

> 在完整 Polyvore-D 测试集上建立 FashionCLIP-only 零样本基线，取得 AUC 0.747、FITB 52.37%；进一步构建公开 Benchmark、独立 Judge 与人工盲评结合的 Agent 搭配质量评测体系。

禁止使用以下表述：

- 将 FashionCLIP-only 52.37% 写成 Agent 结果；
- 使用抽样结果宣称完整公开 Benchmark；
- 将不同协议的 NDCG、Recall 和 AUC 拼成一张排名表；
- 用同一个 Runtime Critic 自评分宣称搭配质量；
- 未完成人工评审却写“用户满意度”或“人工认可率”。

## 16. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| 完整 Polyvore API 调用量过大 | 时间与费用不可控 | 先 Pilot/Validation，确认收益后再 P5 |
| 同模型生成和裁判偏好一致 | 质量虚高 | Prompt 隔离、人工校准、报告模型关系 |
| 公开 CIR 协议不完整 | 无法公平比较 | 延期公开 CIR，不使用派生结果冒充 |
| Polyvore 正例不等于唯一好搭配 | FITB 低估合理替代品 | 同时报官方命中与人工/美学质量，不修改官方标签 |
| 三套结果导致 oracle 指标虚高 | 简历数字失真 | Top-1 为主，Mean@3 和 Pass@3 分开 |
| 网络和 Provider 波动 | 延迟不可复现 | 固定地区和时间窗，至少 3 次运行并记录失败 |
| Judge 不稳定 | 排名不可信 | temperature 0、结构化输出、人工相关性门槛 |

## 17. 计划完成定义

2026-10-03 数据协议更新：后续系统开发评测统一使用 V4 公共衣柜（600 件），六类任务共享相同库存并使用已配置多模态 API 补全可见属性。操作、事实来源和就绪门槛见 [公共衣柜说明](PUBLIC_WARDROBE_DATA.md)。旧 V3 分组保留作为历史记录，不与新库存直接比较，不宣称新的独立 holdout。

同时满足以下条件，才能称“StyleForge 真实搭配质量测评完成”：

- 真实 API 与 Agent 主链确实参与系统评测；
- Aesthetic-100、120 条系统集、三基线、人工盲评和效率报告完成；
- Polyvore Full 已完成，或明确标记为 sampled/未完成；
- 所有公开对照遵守同协议原则；
- 低分、超时、降级和 Judge 失败没有被删除；
- 最终报告能从冻结的 manifest 和 Case hash 复现；
- 简历数字可以追溯到机器可读报告中的具体字段。
