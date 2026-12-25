# 扩展任务业务与 API

本文对应 [FastAPI 路由](../apps/api/styleforge/api.py)、[任务输入模型](../apps/api/styleforge/models/task.py)和 [MultiTaskWorkflow](../apps/api/styleforge/workflow/task_workflow.py)。推荐、局部修改和四类分析任务共用一个 HTTP 执行入口。

## 1. 执行链

`POST /tasks/route` 只判断任务类型。`POST /tasks/execute` 校验身份、资源归属与幂等键，恢复会话，通过语义路由确定任务，构建 Context Pack，再交给对应的 Harness 路径。MCP 的 `styleforge_execute_task` 复用同一业务函数。

| task_type | 处理路径 | 业务边界 |
|---|---|---|
| `outfit_recommend` | 推荐 | 在当前用户衣柜中选取可追溯的候选，经过约束与质量检查 |
| `outfit_modify` | 局部修改 | 根据当前搭配、目标槽位和锁定单品修改草稿 |
| `style_advice` | Extension | 结合风格证据和可用衣物给出建议 |
| `item_advice` | Extension → Closing（内部按条件调用批量 Critic） | 围绕锚点单品选择搭配。使用已验证事实生成的兜底结果标记为 `deterministic_grounded_fallback`，其中的示例同样参与审核 |
| `wardrobe_compatibility` | Extension | 评估瞬态新品与衣柜的兼容性，任务本身不会把新品写入衣柜 |
| `wardrobe_gap` | Extension | 分析整体或指定目标下的缺口，允许没有已确认缺口 |

单品造型在任务状态为 `completed` 且 `sample_outfits` 非空时触发[示例审核](../apps/api/styleforge/agentic/agents/extension/item_review.py)。结果级 `review_status` 默认值为 `not_requested`，触发审核后可为 `completed`、`partial` 或 `unavailable`。审核完成仍可能包含未通过的示例，判断某套是否通过应检查该示例的 `review_status` 是否为 `approved`。

[StyleForgeHarness](../apps/api/styleforge/agentic/harness.py) 组装工具注册表和 Agent 运行时。Master 按任务选择执行计划，Research 按需补充事实。模型调用次数受路由、工具使用、重试和提前结束影响，不能按固定三次计费。缺少可用模型时，生产入口返回服务不可用。

## 2. Context Pack

[ContextPack](../apps/api/styleforge/models/context.py) 保存请求、当前搭配、环境、知识、用户及可选的候选新品信息。各 Agent 按可见性策略获得所需上下文。Web、衣物描述、历史消息、记忆和工具结果均作为数据处理。详见[当前架构](ARCHITECTURE.md)和[提示注入防护](PROMPT_SECURITY.md)。

## 3. API 与主界面

以下请求可用于本机演示用户，要求已配置模型。若启用 Bearer 认证，需提供匹配该用户的请求头。

```http
POST /tasks/execute HTTP/1.1
Content-Type: application/json

{
  "user_id": "demo-user",
  "request": "要搭配中世纪风格的话，我的衣柜还缺什么？",
  "max_results": 3,
  "allow_external_tools": false
}
```

| 字段 | 约束和用途 |
|---|---|
| `user_id`、`request` | 必填。长度分别为 1–128、1–2000 个字符。受保护模式下用户必须与可信主体一致 |
| `max_results` | 默认 3。HTTP 接受 1–10，MCP 接受 1–5 |
| `allow_external_tools` | 默认 `true`。HTTP 仅接受布尔值。设为 `false` 时禁用本次任务的搜索和天气，不影响远端模型、图像服务或独立天气接口 |
| `session_id` | 可选。传入当前用户已有的会话 ID 以继续对话，见[会话契约](SESSION_CHAT_MEMORY.md) |
| `idempotency_key` | 可选。同一用户重试相同请求时复用。修改外部工具开关会改变请求指纹，复用旧键可能返回 409 |
| `current_outfit_id`、`current_item_ids`、`target_slot` | 提供待修改搭配及槽位。单品列表最多 12 项，模型校验后按原顺序去重 |
| `item_id`、`selected_item_id`、`candidate_item` | 锚点、用户选择或瞬态新品。传入新品对象时须提供 `item_type` |
| `requested_task_type` | HTTP 的可选任务类型字段，MCP 参数名为 `task_type`。通常省略，由语义路由决定 |
| `location_context` | HTTP 的可选设备位置上下文。MCP 任务工具未暴露此字段 |

### 响应与恢复

首次执行的常见字段包括 `run_id`、`task_type`、`status`、`result`、`context_pack` 和 `diagnostics`。三条主执行路径都使用 `selected_subgraph="agentic_harness"`。按需读取 `agentic_outcome`、`llm_call_count` 和 `llm_usage`。从旧任务记录恢复的响应可能只有部分字段。

`trace` 是从实际 `agentic_outcome` 提取的摘要。`group` 标识结果组，`master_plan` 和 `research_evidence` 只表示已记录相应信息，`handoff` 表示交接状态，`outcome` 表示该组任务状态。交接成功不保证任务完成。空记录不推断节点数量或调用次数。

- 已知运行编号时调用 `GET /tasks/{user_id}/{run_id}`。
- 有幂等键但未收到响应时，可先调用 `GET /task-requests/{user_id}/{idempotency_key}`。
- `GET /health` 的 `extension_prompt_version` 来自[提示词常量](../apps/api/styleforge/llm/extension_prompts.py)，不能据此推断实际 Agent 数量或调用次数。

### 错误处理

| HTTP 状态 | 本路径常见原因 |
|---|---|
| 401 / 403 | 未提供有效令牌，或请求用户与认证主体不匹配 |
| 404 | 当前用户范围内找不到指定会话、任务或私有单品 |
| 409 | 幂等键与已记录的请求或运行状态冲突 |
| 422 | 请求字段或业务数据校验失败 |
| 502 / 503 | 模型返回无法通过处理的结构化输出，或依赖不可用。身份配置错误也可导致 503 |

在路由或身份检查阶段返回错误时，可能尚未生成运行编号。客户端应先检查 HTTP 状态和响应字段，再决定是否查询历史运行。
