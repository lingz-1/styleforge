# 天气上下文工具

> 当前形态：Agent 侧保持进程内 typed Tool；Provider 主路径通过官方 Time/Fetch MCP 调用
> Open-Meteo，失败时回退原有直连 Provider。StyleForge 自身另在 `/mcp/` 提供 MCP Server。
> 具体协议边界见 [MCP 集成](MCP_INTEGRATION.md)。

## 1. 业务边界

天气模块只提供事实。工作流通过能力授权后，按需调用 `get_weather`，搭配和审校依据可用事实进行。模型调用次数随规划、批量任务、澄清与修订而变化。

## 2. 输入输出

[运行环境](../apps/api/styleforge/agentic/environment.py) 接收地点 `location` 和可选日期表达式 `date_expression`。当次环境按地点和日期缓存查询，返回 `WeatherFacts` 的副本。仅可用结果会更新 `last_weather_facts`。推荐路径将该事实提供给结果转换层，不能从计划包含天气步骤推断已经获得预报。

## 3. 地点、日期与失败语义

- 显式 ISO 日期按单日查询。默认使用解析地点的当地日期至后两日，无法解析为 ISO 日期时沿用该窗口。
- 未提供地点或未配置 Provider 时返回 `tool_disabled`，地点解析失败时返回 `location_unresolved`。缺失事实时不能声称已核实天气。
- 受保护部署须同时满足外部工具开关和目标授权，详见[安全部署](SECURITY_DEPLOYMENT.md)。独立的 `GET /weather/now` 与 Agent 工具是不同入口。

## 4. 配置

```dotenv
STYLEFORGE_WEATHER_ENABLED=true
STYLEFORGE_WEATHER_PROVIDER=open-meteo
STYLEFORGE_DEFAULT_LOCATION=上海
STYLEFORGE_WEATHER_TIMEOUT=10
```

天气可用性以实际调用结果为准，健康检查仅反映服务配置和运行状态。

## 5. 测试边界

`tests/test_weather_tool.py` 使用固定 Transport 测试解析、日期窗口、缓存和不可用语义。当前工作流由 `tests/test_agentic_grounding.py`、`tests/test_agentic_search_first.py` 和 `tests/test_agentic_batch_recommendation.py` 覆盖地点缺失、查询进展和天气影响召回等场景。

Open-Meteo 实时连通性属于运行时烟测，不作为离线 Pytest 的前置条件。
