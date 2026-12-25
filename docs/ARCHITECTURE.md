# StyleForge 当前架构

> 本文只描述当前可执行架构。生产任务依赖语义路由，离线评测基线不参与生产决策。

## 1. 系统边界

StyleForge 面向个人衣橱，支持六类任务：

| 任务 | TaskType | 执行链 |
| --- | --- | --- |
| 搭配推荐 | outfit_recommend | Master → Research（按需）→ Stylist → Environment Gate → Critic。多套推荐启用批处理时走 Stylist Batch 和 Critic Batch |
| 搭配修改 | outfit_modify | Master → Stylist → Environment Gate → Critic |
| 风格建议 | style_advice | Master → Extension → Closing |
| 单品造型 | item_advice | Master → Extension → Closing（有可审示例时，内部调用批量 Critic） |
| 购前兼容性 | wardrobe_compatibility | Master → Extension → Closing |
| 衣橱缺口 | wardrobe_gap | Master → Extension → Closing |

## 2. 唯一请求链

    POST /tasks/execute
            │
            ▼
    认证主体、资源归属与幂等请求检查
            │
            ▼
    恢复会话与合并本轮状态 → 按任务收窄工具能力 → 扫描请求及新品文本
            │
            ▼
    LlmTaskRouter（结构化语义路由）
            ├── 闲聊、领域外、意图不明 → 直接答复或澄清
            ├── 多任务 → 校验计划 → 并行执行就绪任务 → 汇总反馈并决定下一批
            └── 单任务或就绪的业务子任务
            │
            ▼
    TaskSpec（权威任务快照）
            │
            ▼
    MasterOrchestrator（有界计划）
            │
            ├── 推荐 → Research（按需）→ 单套或批量生成与审核
            ├── 修改 → Stylist → Environment Gate → Critic
            └── Extension → Closing
                              ├── 单品造型 → 校验后按条件调用批量 Critic
                              └── 风格建议、购前兼容性、衣橱缺口 → 专项校验
            │
            ▼
    任务结果契约校验 → PostgreSQL 持久化 → API 响应

路由必须由 LLM 语义路由器产生。结构化输出校验失败时只执行有界重试；仍失败则返回明确错误，不切换到正则规则或其他执行器。

## 3. 编排职责

[工作流结果摘要](../apps/api/styleforge/workflow/execution_trace.py)由任务工作流统一生成。Web 和小程序按返回记录展示，字段见[任务契约](EXTENDED_TASKS.md)。

### 请求级 Master

[计划校验](../apps/api/styleforge/orchestration/supervisor.py)和[调度执行](../apps/api/styleforge/workflow/master_turn.py)位于单项业务编排之前。一次可拆分 2 至 3 个用户明确提出的目标。每步引用本轮原文，依赖编号从 0 开始且只能指向前序步骤。多套搭配仍是单个推荐任务。

首批无依赖的步骤并行运行，各自复用结构化语义。后续由模型结合已完成的结果选择就绪步骤、调整并行组合或追问。主控不能新增用户没有提出的目标，也不能跳过未完成的前置任务。模型返回无效调度时按已验证的依赖继续。业务子图内部的评审和权限限制保持独立。

会话通过 PostgreSQL 的 master_pending 保存计划、已完成结果和待澄清项。发送“继续”重试未完成部分，发送“继续，补充内容”回答追问。选中候选单品后也可接续待澄清任务。一个会话保留一份未完成的多任务计划，新计划会替换旧计划。无会话的调用没有跨轮恢复能力。

请求级模型预算默认为 24 次提供商调用、160000 Token、120 秒。发起调用前预留输入估算和输出额度，返回后按提供商报告结算。超时限制针对模型调用，无法中断已经运行的本地工具。turn_budget 是响应时的快照，按实际提供商尝试计数。result.trace 按子任务记录逻辑调用、依赖、耗时和决策依据，两者的统计范围不同。

Master 默认接收最近 12 条消息，每条最多 600 字符。在更早的 64 条消息内提取偏好和主题，向量模型可用时补充相关片段。模型还可用用户本轮原文中的关键词查询更早的同会话消息一次。有对话上下文权限的子任务接收最近 6 条和相关摘要。历史记录只作为数据。

[路由评测](../evals/runners/evaluate_master_routing.py)单独调用配置的模型，覆盖六类业务和四种请求级分支。执行会产生模型费用。离线检查见[专项测试](../tests/test_master_turn_upgrade.py)。

### 3.1 MasterOrchestrator

- 根据权威 TaskType 编译固定上限的执行计划。
- 决定是否需要 Research、使用哪条 Stylist/Extension 链以及最大调用预算。
- 不重新解释用户任务类型，不允许 Agent 跨类型改写路由。

### 3.2 Research

- 只在时间、地点、活动、天气或外部知识确有缺口时运行。
- 使用 Web、Weather、Knowledge、Skill 等已授权工具。
- 输出结构化 ResearchEvidence，明确来源、不确定性和未查到的信息。

### 3.3 Stylist

- 读取 TaskSpec、衣橱事实、会话约束、分层偏好和 Research 证据。
- 通过衣橱检索与 modify_outfit 生成真实衣橱内候选。
- 不得创造不存在的单品、材质、功能或商品属性。

### 3.4 Environment Gate 与 Critic

- Environment Gate 确定性检查单品 ID、槽位完整性、锁定项、显式约束和商品证据。
- 在单套推荐和修改链中，Critic 审核通过环境门的候选，输出结构化质量判断。
- 修订次数、候选数量和模型调用均有上限；失败必须如实返回。

### 3.5 Extension

- 处理风格、单品、购前兼容性和衣橱缺口四类分析任务。
- 使用确定性事实层和按需检索，最后由 Closing 节点校验任务专属结果契约。
- 候选商品是瞬态输入，不写入目录或个人衣橱。

[Closing](../apps/api/styleforge/agentic/agents/extension/graph.py) 在任务契约和引用校验通过后，对单品造型执行额外审核。仅当任务状态为 `completed` 且 `sample_outfits` 非空时，才调用[批量 Critic](../apps/api/styleforge/agentic/agents/extension/item_review.py) 审核示例搭配。根据已验证的衣橱事实生成的兜底示例也遵循这一规则。审核反馈可用于最多一轮保留锚点单品的修订和复审。

生产链中的风格建议、购前兼容性和衣橱缺口使用[任务专属校验](../apps/api/styleforge/tools/extension_validation.py)，不调用 Critic。风格建议即使包含完整搭配示例，也只校验引用范围、穿衣结构和重复情况等硬性要求。[风格审核对照实验](TESTING_AND_EVALUATION.md#风格建议审核实验)仅由评测脚本触发。

## 4. 状态与上下文

### 4.1 TaskSession v2

会话状态统一保存：

- 当前任务类型与阶段；
- 权威 TaskSpec；
- 当前搭配、候选搭配和单品锚点；
- 已确认约束及其替换记录；
- 待澄清字段、最近结果和恢复点。

多轮请求先恢复状态，再由语义路由器结合当前输入判断继续、修改或切换任务。

### 4.2 Context Engineering

ContextAssembler 在每次模型调用前重新组装上下文，ContextVisibilityPolicy 控制各 Agent 可见内容：

- Research：任务目标、外部事实缺口、已有证据和必要记忆；
- Stylist：任务快照、衣橱事实、偏好、证据、草稿及审校反馈；
- Critic：用户硬约束、证据和待审候选；
- Extension：任务快照、确定性分析事实、衣橱和必要知识。

原始 Agent 轨迹不跨 Agent 共享。PromptAssembler 之后、ContextGuard 之前，AgentRuntime 在动态 C 层超过软预算时先调用 `RollingContextCompactor`：任务契约、计划、草稿等权威区块和完整的尾部近期区块保留原文，较早的支撑事实、偏好历史、原始证据连同上一版摘要交给 LLM，生成结构化滚动摘要。上一版摘要只从独立的 `previous_summary` 字段传入，不重复混入新增材料；超长摘要、事实、ID 和风险条目只取完整句，缺少约定结构或无法完整保留时回退，不截断半个字段。摘要按 run_id、Agent、稳定前缀指纹和批次指令隔离，并计入 `context_compactor` 的模型调用与 Agent 预算。滚动摘要只在当前进程内按需复用，不是持久化记忆。若摘要后仍超预算，或模型不可用、输出无效、没有足够模型预算，则由 ContextGuard 执行确定性兜底：保护 A+B 稳定前缀与 D 层当前请求，只用 `CompactNode` 按优先级压缩 C 层，返回 OVER_BUDGET 并继续调用。`CompactNode` 同样不切句、不切词或切半个 JSON 字段/数组元素；JSON 只保留完整成员并标注省略数量，纯文本只保留完整句或整段省略，放不下时宁可省略或回退，不返回半截语义。必要部分超过硬上限时仍返回 `context_limit` 并跳过模型调用。摘要只作回忆索引，当前权威上下文优先。

### 4.3 定向修订的上下文压缩 V1

该功能只处理批量搭配的定向修订。设置 `STYLEFORGE_STRUCTURED_CONTEXT=revision_evidence` 可查看带证据索引的完整输入，设置 `revision_evidence_table` 可在相同证据基础上启用可逆商品编码。默认值为 `off`。这两个模式不改变首轮搭配、审校或校验修复。

1. **需求证据关联**。[批量推荐流程](../apps/api/styleforge/agentic/batch_recommendation.py)先应用用户约束，再按修订目标序号、替换类别和属性查找商品线索。[revision_links 与 category_guidance](../apps/api/styleforge/services/revision_evidence.py)区分旧商品和期望替代品，排除原单品，并补充被商品卡截断的描述片段。可见候选缺少线索时，最多补充 8 张卡。审校建议不自动成为用户硬约束，未找到证据的属性保留为未知。
2. **可逆商品编码**。[StructuredContext](../apps/api/styleforge/agentic/context/structured_context.py) 通过 `encode_batch` 将重复字段改写为共享表头，将商品 UUID 映射为本轮 SFID 短编号。发送前用 `expand_card_references` 展开并核对原消息。[AgentRuntime](../apps/api/styleforge/agentic/runtime/agent_runtime.py) 在执行工具前通过 `restore_tool_ids` 还原声明的 ID 字段，未知短编号不能作为有效商品使用。
3. **回退与边界**。有安全信号时跳过索引。编码失败时优先保留预算内的完整索引输入，增补版本都超预算时返回原组装流程。后续仍执行 [ContextGuard](../apps/api/styleforge/agentic/context/guard.py)。编码的可逆性保证可以恢复输入，模型的选品和表述仍需单独评测。

**候选决策空间优化**仅用于[偏好选择实验](../experiments/structured_context_v1/choice_probe.py)。在已知全部标签和偏好优先级的任务中，实验保留各有优势或并列的候选，排除匹配偏好集合被其他合法候选严格包含的商品。真实搭配还要权衡未量化的风格、舒适度及跨单品组合，修订 V1 不执行这一步。

详见[配对回放结果](../experiments/structured_context_v1/EVIDENCE_RESULTS.md)和[受控选择实验](../experiments/structured_context_v1/PROBE_RESULTS.md)。

## 5. 工具运行时

请求先经过身份与资源检查。FastAPI 中间件调用 [authenticate](../apps/api/styleforge/security/principal.py)，用请求上下文保存主体。全局依赖核对路径和查询参数中的 `user_id`，任务和保存搭配的处理函数核对请求体。MCP 工具从传输上下文取身份。默认本机兼容模式允许切换用户，只有固定用户或 Bearer 模式提供用户绑定。

[MultiTaskWorkflow](../apps/api/styleforge/workflow/task_workflow.py) 在 `allow_external_tools=false` 时复制当前工作流，移除搜索与天气提供方。能力集合随之收窄，原工作流和其他请求不受影响。该开关不控制 LLM、图片识别或首页天气请求。

[CapabilityRegistry](../apps/api/styleforge/agentic/runtime/capability_registry.py) 声明工具权限，[ToolRuntime](../apps/api/styleforge/agentic/runtime/tool_runtime.py) 在执行时依次检查

- 注册状态、访问类型、依赖能力和实际调用 Agent。
- Pydantic 参数契约。外部读写工具必须声明输入模型的全部字段。
- 外部读取执行内容检查和宿主清单匹配。外部写入须由宿主提供一次性审批，批准在执行前消费。
- 通过上述检查后才进入 `PreToolUse`、前置条件检查和处理函数。
- 对外部结果做不可信标注，记录结果、耗时和错误。被拒参数不会交给 `PreToolUse`。

注册表内有 7 个生产工具。`inspect_outfit`、`search_wardrobe`、`search_knowledge`、`load_skill` 提供本地读取，`modify_outfit` 修改本地草稿，`search_web` 和 `get_weather` 访问外部服务。当前没有生产外部写入工具。

## 6. 数据与持久化

- [PostgreSQL Schema v24](MEMORY_RELIABILITY_V24.md) 保存衣橱、会话、任务、偏好证据与审批事件。审批身份来自可信上下文，绑定认证方式和用户，去重与消费同时核对运行、工具和参数。详见[审批与出站防护](PROMPT_SECURITY.md)。
- FAISS/向量检索：服饰图文向量与领域知识召回。
- 外部数据目录只读；索引、缓存、报告和临时数据库写入项目目录。

## 7. 评测边界

正式质量评测使用 Benchmark v1 的任务 Schema、可执行 Oracle、锁定测试集和盲化 Judge。程序校验、模型评分和人工审核分别记录。

报告分为：

- 业务质量：Strict Task Success、任务专属质量、约束遵循、状态一致性和人工/盲化 Judge；
- 工程质量：工具成功率、恢复成功率、协议错误、延迟、Token 与 Cost/Success。

安全评测分别记录[输入检出及误报](SECURITY_DEPLOYMENT.md)和[执行边界验证](HCP_VERIFICATION.md)。这些测试使用模拟接收端，单独报告，不计入正式业务质量得分。
