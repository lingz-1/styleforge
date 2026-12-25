# MCP 会话与外部工具授权

## HTTP 客户端升级

1. 向 `/mcp/` 发送 `initialize`，首次请求不传会话 ID。启用了令牌认证时，每次请求都要携带相同的 `Authorization: Bearer …`。
2. 读取响应头 `Mcp-Session-Id` 和响应中的 `result.protocolVersion`。在后续请求中传入 `Mcp-Session-Id` 与 `MCP-Protocol-Version`，先发送 `notifications/initialized`，再调用工具。
3. 结束时向相同路径发送携带上述请求头的 `DELETE`。服务端会在空闲 900 秒后回收会话。会话只保存在当前进程，多进程部署需保证同一会话路由至同一进程。

未初始化时返回 400。身份验证失败返回 401 或 403，配置错误可能返回 503。会话未知、过期或绑定身份不符时返回 404。更换令牌、服务重启或会话失效后重新初始化，不能自动重放写操作。stdio 客户端继续使用 SDK 的初始化流程。

## 主机配置

受保护模式通过 `STYLEFORGE_TOKEN_DIGESTS` 或 `STYLEFORGE_LOCAL_OWNER` 绑定主体。外部工具需额外配置授权。部署端负责维护以下两个环境变量，修改后重启服务。下例仅允许 alice 在当前请求中明确提到给定查询或地点、日期时使用对应工具。

```dotenv
STYLEFORGE_TOOL_GRANTS='[{"mode":"bearer","owner":"alice","tool":"search_web","resource":"request"},{"mode":"bearer","owner":"alice","tool":"get_weather","resource":"request"}]'
STYLEFORGE_PUBLIC_DESTINATIONS='{"search_web":[{"query":"冬季通勤"}],"get_weather":[{"location":"Paris","date_expression":"明天"}]}'
```

授权逐条精确匹配，不支持通配符。每条包含四个字符串字段。使用本地绑定用户时把 `mode` 改为 `local`，`owner` 填入已绑定的用户 ID。受保护模式下缺少授权、配置不合法或授权为空时拒绝执行。未配置身份绑定和授权列表的本地单机环境保留原有行为，仍执行隐私检查与已配置的目标限制。显式设置 `STYLEFORGE_TOOL_GRANTS=[]` 会禁用未绑定身份的外部调用。

| resource | 可使用的来源或操作 | 附加约束 |
| --- | --- | --- |
| `request` | 当前用户提交的请求 | 每个外发字段需能在该请求中找到，搜索和天气参数还需完整匹配公开目标列表 |
| `item:<item_id>` | 宿主从当前用户衣橱中读取的单件商品名称 | 宿主通过 `wardrobe_name_source` 重新检查有效衣橱记录和私人物品归属，仅允许搜索完整名称 |
| `run:<run_id>` | 特定任务的一次外部写入授权范围 | 还需匹配工具、Agent、部署能力和用户确认记录。确认绑定整份参数，只能消费一次 |

模型提供的参数、图状态中的用户 ID 和工具描述都不能充当授权。Web 和 MCP 的任务执行入口使用 `request_source` 绑定当前请求。普通模型调用不能自行切换到衣橱商品来源。缺少来源、来源与主体不匹配，或试图将记忆中的额外内容拼入查询时，工具执行前会拒绝调用。上述校验适用于经过 `ToolRuntime` 的外部工具。服务内部的其他网络客户端需要各自执行访问控制。

## 回归验证

`tests/test_hcp_invariants.py` 使用进程内模拟工具、隔离数据库和 ASGI 测试客户端，覆盖授权、数据来源、审计、会话绑定和终止。写入确认分别检查内存和 PostgreSQL 后端。测试不需要向真实外部服务执行写入。
