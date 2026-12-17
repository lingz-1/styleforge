# 会话与偏好记忆

## HTTP 接口

所有接口都经过身份校验，用户标识必须与当前主体匹配。详见 [FastAPI 路由](../apps/api/styleforge/api.py)。

| 路径 | 操作 |
|---|---|
| `/users/{user_id}/chat-sessions` | POST 新建会话，GET 查看列表 |
| `/chat-sessions/{session_id}` | GET 读取消息，PATCH 重命名，DELETE 删除会话，查询参数带上 `user_id` |
| `/tasks/execute` | 提交请求，使用 `session_id` 关联会话 |
| `/preferences/{user_id}/memories` | GET 查询偏好，POST 创建 |
| `/preferences/{user_id}/memories/{preference_id}` | PATCH 修改，DELETE 删除 |
| `/preferences/{user_id}/evaluation` | GET 读取、PUT 保存五维权重 |

## 上下文选择

[工作流](../apps/api/styleforge/workflow/task_workflow.py)结合本轮请求、会话和当前搭配决定任务路径。新场景不应仅因存在会话而强制转为修改。未配置模型时语义路由抛出 `LlmUnavailable`。无模型行为及槽位调整见[多轮测试](../tests/test_session_multiturn.py)。

[证据提取](../apps/api/styleforge/services/memory_evidence.py)处理行为信号，[聚合器](../apps/api/styleforge/services/memory_aggregator.py)维护偏好。[角色分桶](../apps/api/styleforge/services/memory_resolver.py)控制可见范围，[PreferenceRetriever](../apps/api/styleforge/agentic/context/memory_context.py)过滤当前线程已覆盖的属性，结合相关性和时效进行排序。research、critic 和 critic_batch 最多各 3 条，stylist、stylist_batch 和 extension 最多各 4 条。

用户可以在 Web 的偏好记忆页检查、修改或删除偏好。历史消息和检索出的偏好不授予工具权限，详见[输入防护](PROMPT_SECURITY.md)。
