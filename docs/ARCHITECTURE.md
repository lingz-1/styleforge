# StyleForge 当前架构

> 本文只描述当前可执行架构。代码库不提供旧工作流、规则路由或无 LLM 推荐入口。

## 1. 系统边界

StyleForge 面向个人衣橱，支持六类任务：

| 任务 | TaskType | 执行链 |
| --- | --- | --- |
| 搭配推荐 | outfit_recommend | Master → Research（按需）→ Stylist → Environment Gate → Critic |
| 搭配修改 | outfit_modify | Master → Stylist → Environment Gate → Critic |
| 风格建议 | style_advice | Master → Extension → Closing |
| 单品造型 | item_advice | Master → Extension → Closing |
| 购前兼容性 | wardrobe_compatibility | Master → Extension → Closing |
| 衣橱缺口 | wardrobe_gap | Master → Extension → Closing |

## 2. 唯一请求链

    POST /tasks/execute
            │
            ▼
    Prompt Security
            │
            ▼
    TaskSession v2 恢复与本轮状态合并
            │
            ▼
    LlmTaskRouter（结构化语义路由）
            │
            ▼
    TaskSpec（权威任务快照）
            │
            ▼
    MasterOrchestrator（有界计划）
            │
            ├── 推荐/修改：Research（按需）→ Stylist → Gate → Critic
            └── 分析类任务：Extension → Closing
            │
            ▼
    任务结果契约校验 → PostgreSQL 持久化 → API 响应

路由必须由 LLM 语义路由器产生。结构化输出校验失败时只执行有界重试；仍失败则返回明确错误，不切换到正则规则或其他执行器。

## 3. 编排职责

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
- Critic 只审核通过环境门的候选，并输出结构化质量判断。
- 修订次数、候选数量和模型调用均有上限；失败必须如实返回。

### 3.5 Extension

- 处理风格、单品、购前兼容性和衣橱缺口四类分析任务。
- 使用确定性事实层和按需检索，最后由 Closing 节点校验任务专属结果契约。
- 候选商品是瞬态输入，不写入目录或个人衣橱。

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

原始 Agent 轨迹不跨 Agent 共享。长上下文按事实层、会话层、记忆层和本轮输入分层压缩。

## 5. 工具运行时

CapabilityRegistry + ToolRuntime 统一处理：

- Agent 权限与运行时能力；
- Pydantic 参数校验；
- 前置条件、异常和重试状态；
- 调用 Trace、耗时、Token 和错误码；
- Prompt Injection 与外部内容隔离。

当前工具包括衣橱检查/检索、搭配修改、Web、天气、知识库和 Skill 加载。工具集合由部署能力决定，不由模型自行扩权。

## 6. 数据与持久化

- PostgreSQL：用户、衣橱、会话、任务运行、候选、偏好证据和 Trace。
- FAISS/向量检索：服饰图文向量与领域知识召回。
- 外部数据目录只读；索引、缓存、报告和临时数据库写入项目目录。

## 7. 评测边界

正式质量评测使用 Benchmark v1 的任务 Schema、可执行 Oracle、锁定测试集和盲化 Judge。规则路由准确率、废弃工作流结果和模板化原型不再作为当前系统证据。

报告分为：

- 业务质量：Strict Task Success、任务专属质量、约束遵循、状态一致性和人工/盲化 Judge；
- 工程质量：工具成功率、恢复成功率、协议错误、延迟、Token 与 Cost/Success。

所有结果必须来自当前唯一请求链。
