# Agent 数据与执行契约

## 数据边界

[业务模型](../apps/api/styleforge/models/agentic_contract.py)描述交互上下文、环境事实、用户意图、衣物结构与修改操作。客户端提交的单品和搭配标识用于消歧。运行环境从当前用户的衣柜中解析可用单品，不能凭请求中的 ID 扩大可见范围。

[决策模型](../apps/api/styleforge/agentic/agentic_contract.py)定义研究、搭配和扩展任务的结构化决策、证据和交接结果。工具返回值和外部文本只提供数据。工具调用由[执行层](../apps/api/styleforge/agentic/runtime/tool_runtime.py)按角色和策略裁决。

## 交接和结果

子图通过 `AgentHandoffResult` 向上层交接。交接状态为 `COMPLETED`、`NEEDS_CLARIFICATION` 或 `PROTOCOL_ERROR`。任务最终结果以工作流返回的 `status` 和 `result` 为准，交接成功仍可能需要进一步校验。

[任务工作流](../apps/api/styleforge/workflow/task_workflow.py)组织路线、执行和结果转换。[执行记录](../apps/api/styleforge/workflow/execution_trace.py)按结果组摘要规划、研究依据、交接和任务状态。只有实际存在的字段才会进入摘要。要检查工具决策与拒绝原因，请结合[安全边界](PROMPT_SECURITY.md)和[任务接口](EXTENDED_TASKS.md)。
