# 会话与偏好记忆

## HTTP 接口

所有接口都经过身份校验，用户标识必须与当前主体匹配。详见 [FastAPI 路由](../apps/api/styleforge/api.py)。

| 路径 | 操作 |
|---|---|
| `/users/{user_id}/chat-sessions` | POST 新建会话，GET 查看列表 |
| `/chat-sessions/{session_id}` | GET 读取消息，PATCH 重命名，DELETE 删除会话，查询参数带上 `user_id` |
| `/tasks/execute` | 提交请求，使用 `session_id` 关联会话 |
| `/tasks/execute/stream` | POST 同一任务，必填非空 `idempotency_key`，返回 SSE 事件 |
| `/task-requests/{user_id}/{idempotency_key}` | GET 按用户和原提交键查询任务，不重复发起生成 |
| `/preferences/{user_id}/memories` | GET 查询偏好，POST 创建 |
| `/preferences/{user_id}/memories/{preference_id}` | PATCH 修改，DELETE 删除 |
| `/preferences/{user_id}/evaluation` | GET 读取、PUT 保存五维权重 |

## 断线恢复与结果显示

Web 默认使用 POST 事件流。设定 `VITE_TASK_STREAM=false` 可切回完整响应。旧服务对流式入口返回 404 或 405 时，客户端回退到原接口。已接收的任务即使网页断开也会继续执行，进程退出则无法保证完成。

执行中，`stage` 事件只公开预定义的阶段名。任务保存并脱敏后，`delta` 逐段传输最终说明，`result` 携带面向用户的结果。Web 按幂等键恢复时使用 `public_only=true`，与流式结果一样省略内部诊断、执行轨迹及上下文。默认在本地切分正文，配置 `STYLEFORGE_CONTEXT_TOKENIZER` 后按分词位置切分。第一条阶段事件不能用于衡量模型首 Token 延迟。

页面勾选「审校后由模型流式输出」会在请求中附带 `native_stream=true`。服务端未设置 `STYLEFORGE_NATIVE_ANSWER_STREAM` 时遵循页面选择，设为 `0` 时禁用，设为 `1` 时强制开启。启用且配置了模型时，每个新保存并含正文的流式任务会多一次付费请求。模型只收到脱敏的最终正文并原样复述。服务端逐块匹配已保存文本，只转发连续一致的内容。遇到偏差、截断或超时，本地补齐未发送的后缀。幂等重放不触发额外请求。此选项默认关闭，不缩短审校等待时间，额外调用不计入任务保存时的用量统计。

若浏览器超时或事件流中断，客户端按幂等键轮询，优先读取已保存的完整响应。若只有已完成、待澄清或不可行的终态及结果，可由运行记录恢复。恢复成功表示找回了原响应，业务是否完成仍取决于其中的状态。切换会话会停止旧请求回填界面。

## 上下文选择

[工作流](../apps/api/styleforge/workflow/task_workflow.py)结合本轮请求、会话和当前搭配决定任务路径。新场景不应仅因存在会话而强制转为修改。未配置模型时语义路由抛出 `LlmUnavailable`。无模型行为及槽位调整见[多轮测试](../tests/test_session_multiturn.py)。

[证据提取](../apps/api/styleforge/services/memory_evidence.py)处理行为信号，[聚合器](../apps/api/styleforge/services/memory_aggregator.py)维护偏好。[角色分桶](../apps/api/styleforge/services/memory_resolver.py)控制可见范围，[PreferenceRetriever](../apps/api/styleforge/agentic/context/memory_context.py)过滤当前线程已覆盖的属性，结合相关性和时效进行排序。research、critic 和 critic_batch 最多各 3 条，stylist、stylist_batch 和 extension 最多各 4 条。

用户可以在 Web 的偏好记忆页检查、修改或删除偏好。历史消息和检索出的偏好不授予工具权限，详见[输入防护](PROMPT_SECURITY.md)。

## 用户改口后如何重算

用户、维度、属性、值以及规范化后的适用范围共同构成证据键。不同季节、场合和同一件衣物的组合条件分别聚合。详见 [v24 升级与验证](MEMORY_RELIABILITY_V24.md)。聚合查询对全部留存记录计算正负数量和强度，按时间及证据 ID 确定先后。列表查询的 1,000 条上限不再限制重算。旧偏好随下一次重算更新，不会自动批量回填。

最近一条来源以 `explicit` 开头的记录划定当前计分起点。没有显式记录时使用全部历史。`source_summary.samples` 表示留存总量，`current_samples` 表示参与当前判断的数量。比如先有 1,000 条喜欢某类衣物的记录，随后明确表示不喜欢，再出现一次微弱的正反馈。总量为 1,002 条，当前只比较最后两条。同一来源重复投递只计一次。用户明确设置的生命周期随纠正记录保存。遗忘后不再使用截止时刻及之前的证据。

普通行为主导侧达到 3 条进入候选，达到 6 条进入长期。最近三条记录若强度都大于零且全部反对当前主导方向，普通生命周期下调一档。按相同历史重复计算不会继续累积降级。显式声明仍占主导且未出现上述连续反对时保留长期状态。当前阈值属于工程规则，尚无用户实验支持其为最优值。

## 局部修改的候选比较

只修改一个部位且原件唯一时，[替换比较](../apps/api/styleforge/agentic/modify_comparison.py)在原候选位置内重排同类商品。先比较商品验证缺口和新丢失的要求，再比较轻便、保暖等线索及配色。其他部位的候选不移动。排序线索不能代替商品功能验证，也不会解除锁定。多部位修改仍走原流程。质量收益需在独立场景验证。
