# Prompt 注入防护

身份绑定、任务权限、出站白名单和可选扫描器的配置见[安全部署与回归验证](SECURITY_DEPLOYMENT.md)。

## 1. 适用范围

本项目把 Prompt 注入视为“不可信数据试图改变 Agent 控制面”。不可信数据包括用户输入、网页与
MCP 返回、RAG 文本、衣物名称和描述、会话历史、偏好记忆、工具观察及其他 Agent 生成的证据。
这些内容可以提供业务事实，但不能改变 system 规则、Agent 路由、可见工具、工具前置条件或输出
契约。

本防护采用纵深设计，目标是降低注入成功概率、阻止越权和外传，并留下低基数诊断；不宣称能够
仅靠关键词检测消除所有未知攻击。

## 2. 调用链

```text
ContextVisibilityPolicy
  -> ContextAssembler
  -> PromptAssembler（可信 system / 不可信 user 分离、边界转义、信号扫描）
  -> ContextGuard（按真实包装后长度计预算）
  -> LLM（仅收到当前 Agent 的工具目录）
  -> AgentRuntime（再次校验工具是否在当前目录）
  -> ToolRuntime（访问能力/执行 Agent/依赖门禁 -> Schema -> 出站字段最小化
                 -> 外部写入宿主确认闸门 -> Hook -> 前置条件 -> Handler
                 -> 外部结果标注 -> PostToolUse）
```

## 3. 已实现的控制

- `system` 只包含版本化 Harness、Prompt Security、工具协议、Agent 专属指令及能力清单。
- 所有动态内容只放入 user role，并分别包在 `STYLEFORGE_RUNTIME_DATA` 和
  `STYLEFORGE_USER_REQUEST` 区块。外部读取工具返回还单独包在
  `STYLEFORGE_TOOL_RESULT trust="untrusted" source="…">` 中；观测值、异常归一化和
  PostToolUse 观测到的是同一份已标注文本。动态文本与工具结果中的伪造
  `STYLEFORGE_*` 边界都会转义，不能提前闭合区块。长工具观察进入 Prompt 时只裁剪正文，
  保留成对的首尾标注；普通截断不会留下一个没有闭合标记的不可信区块。这个标签是数据出处标记，
  不是安全沙箱。
- 中英文规则覆盖层级覆盖、角色伪造、系统提示/凭据索取、强制工具调用、边界伪造和常见密钥
  形态。诊断只保存信号数、类别和来源类型，不保存命中文本。
- AgentRuntime 对模型返回的每一个工具名做当前可见目录复核；隐藏或其他 Agent 的工具返回
  `TOOL_NOT_AUTHORIZED`，不会执行。
- 执行层不再只依赖“模型没看到”：`ToolRuntime` 还会复核注册时声明的 `agents` 与
  `requires`，`AgentRuntime.execute_tool` 必须传入本次实际调用的 Agent，并转发自身部署能力集。
  对声明了 Agent 范围的工具，未提供调用 Agent、Agent 不匹配或依赖能力未部署时，在 `PreToolUse` 和 handler 前拒绝。
  静态工具声明不随提示文本改变。宿主可通过任务参数 `allow_external_tools=false` 收窄能力，
  本次执行将失去搜索和天气提供方。此机制尚未提供逐个资源的独立用户授权。
- 工具注册必须显式声明 `ToolAccess`：本地读取、本地状态写入、外部读取、外部写入。分类由可信
  代码在注册时提供，不从模型输出或网页文本推断。**未分类工具默认拒绝**，返回
  `TOOL_NOT_AUTHORIZED`。`modify_outfit` 只写本地草稿并受前置条件约束，不因此获得任意网络
  或系统写入权限。
- **外部写入默认 fail-closed。** 当前七项生产工具中没有任何 `EXTERNAL_WRITE` 注册项。未来连接器
  必须同时声明非空 `egress_fields` 且恰好覆盖输入 Schema 的全部字段，拒绝额外参数；`ToolRuntime`
  必须注入可信宿主的 `ExternalWriteApprovalGate`，否则在 Hook/handler 前拒绝。仅写一个
  `requires_approval` 标记、提示词或模型自己提供的 `approval_id` 都不构成授权。
- 外部写入首次调用只登记待确认请求并返回 `approval_required` / `TOOL_APPROVAL_REQUIRED`，
  不执行 handler、不进入工具 Hook；相同 Run/工具/规范化参数的重复请求复用同一编号。只有应用层
  可信代码能取得 `pending()` 并调用 `confirm(...)` 或 `reject(...)`，该能力不注册为模型工具。
  `approval_id` 是 `AgentRuntime.execute_tool` 的受信宿主关键字参数，不读自模型工具参数或
  Graph state。授权绑定可信上下文中的认证方式与用户、Run、工具和规范化参数摘要，默认 TTL 600 秒。匹配的授权在 handler 之前
  原子标记为已消费，不得用于改参数、换 Run、换工具或重放，尝试失败也不会自动退回可用状态。
  handler 返回和异常均按不可信外部结果标注并转义边界。
- 审批记录包含编号、Run、工具、参数摘要、状态、时间和确认来源，不把原始写入参数复制进审计
  事件。`ExternalWriteApprovalGate` 是默认的内存测试闸门，也可通过 `audit_sink` 转发事件；它不跨
  重启或多 Worker 共享。需要持久化的宿主应显式注入
  `PostgresExternalWriteApprovalGate`（Schema v18 的 `external_write_approvals` 与
  `external_write_approval_events`）。该闸门用数据库行锁串行化确认和消费、用事务提交保证一次性
  授权先落库再运行 handler；待确认/已批准记录暂存规范化参数供可信宿主展示，终态时清空原始参数。
  过期检查在实际访问时惰性执行，数据库不可用或提交失败时整个调用 fail-closed，不回退到内存。
- v18 迁移会使旧版缺少主体的待确认及已批准记录过期，清空参数并写入迁移事件。无效或不属于当前主体的编号仅记录拒绝引用，正常事件仍由审批外键约束。
- 未配置身份认证时，无请求上下文的可信宿主调用使用独立的 host 身份。未绑定用户的请求不能申请外部写入。已配置身份认证时，审批操作必须携带可信主体。
- 持久化闸门只保存审批状态和参与者/状态转换审计，不含外部服务是否实际写入成功的结果审计；
  当前仍没有生产 `EXTERNAL_WRITE` 连接器、宿主确认界面或 API 自动注入路径。接入真实写入时，
  宿主必须显式使用持久化闸门并实现受信的查看/确认/拒绝入口，不能把确认能力暴露为模型工具。
- 外部读取工具声明的 `egress_fields` 集合必须与 Pydantic 输入模型字段集合相等。`search_web` 只外发 `query`，
  `get_weather` 只外发 `location`、`date_expression`。出站前统一去零宽/规范化、把换行和多余空白
  归一化为空格、限制长度，再按字段校验：搜索查询不得含 URL、疑似凭据/联系方式，天气地点与日期
  只能使用窄格式。配置了固定本机用户或令牌时，规范化后的完整参数还必须匹配宿主清单。
  内容或清单检查拒绝返回 `PROMPT_INJECTION_BLOCKED`。工具声明缺失或能力不足返回 `TOOL_NOT_AUTHORIZED`，参数校验失败返回 `TOOL_INPUT_INVALID`。
- 上述字段规则是硬约束，不是通用自然语言安全分类器。疑似注入扫描仍作为辅助层阻止已知外泄
  样式；未知同义改写和模型被诱导主动使用合法工具的问题没有被“彻底解决”。
- 工具参数 Schema、运行时前置条件、决策/工具数量契约、ContextGuard 和确定性 Environment Gate
  继续作为独立边界；Prompt 文本不能解除这些程序约束。
- `/health.observability` 仅聚合 `prompt_security` 信号，不记录原始用户内容、工具参数或密钥。
- 任务后的长期偏好提炼属于可选副作用；原请求命中注入信号时整次跳过，防止恶意文本被蒸馏为
  持久记忆。提取后还会检查属性、值、正式程度与各场合字符串，字段超过 128 个字符或组合文本命中风险信号时跳过该条证据。

## 4. 行为语义

[可选检测器](../apps/api/styleforge/security/detection.py) 默认关闭。`shadow` 只记录结果，`block` 合并 BLOCK，`enforce` 合并 BLOCK 和 FLAG。强制模式遇到组件异常会产生 `scanner_unavailable`。配置值不在四种模式内也会产生此信号。

任务执行响应、幂等回放、任务读取和会话消息经 `redact_response` 递归处理常见凭据字段与文本模式。响应脱敏不会清洗历史数据库，也无法保证识别全部敏感内容。

检测到疑似注入时不会默认拒绝整个请求。系统忽略试图改变控制面的部分，继续处理可识别的合法
穿搭需求；合法目标无法区分时才请求澄清。对搜索和天气等会离开进程的参数采用更严格策略：命中
即阻止该次工具调用，Agent 可在有界循环中改写为正常业务查询。

## 5. 验证与剩余风险

[HCP 专项](HCP_VERIFICATION.md)中 I4、I7 分别通过 5/5。I6 通过 4/5，已允许的文本失去来源后，执行层仍无法辨认其原始所有者。检测器效果另见[离线对照](SECURITY_DEPLOYMENT.md)。

`tests/test_prompt_security.py` 覆盖信号扫描、system/user 隔离、边界伪造、隐藏工具越权、密钥与
注入出站拦截、Hook 不接触被拒参数及正常查询不受影响。
`tests/test_tool_security_boundaries.py` 覆盖全部注册工具的访问元数据、未分类/外部写入/缺字段
契约默认拒绝且 handler 与 PreToolUse 不执行、外部读取结果及异常的不可信标注、伪造边界转义、
天气与搜索字段约束、联系方式/凭据/URL 拒绝、出站规范化和 Hook 看到同一份净化参数；也验证
超长远端观察进入普通 Prompt 与原始证据视图后仍保留成对标注、只截断正文，扩展关节点使用结构化
JSON 裁剪而不是直接切断对象/闭合标签。
`tests/test_external_write_approval.py` 覆盖默认无外部写入注册、Agent/部署能力执行层拒绝、
字段声明完整性、待确认幂等、伪造编号、宿主批准/拒绝、参数/Run 绑定、TTL、一次性消费、
结果不可信标注、无参数明文审计以及 `AgentRuntime` 的 Agent/宿主授权传递；另用隔离 PostgreSQL
schema 验证新闸门实例接管审批、跨实例幂等、绑定失败不消耗授权、拒绝/过期关闭请求、两个并发
Worker 仅一方消费成功，以及数据库不可用时 handler/Hook 均不执行。
既有 Prompt、记忆、RAG、Research、Stylist、Critic 和端到端测试同时断言动态业务事实仍可用，
但不再进入 system role。

小型手写注入探针的通过率不是生产安全率，也不能外推到新的改写或独立红队。剩余风险主要是未见
过的间接注入、模型把合法工具用于错误目的、对合法开放文本（如搜索主题）的隐私判断有限、
持久化闸门尚未接入真实外部写入连接和宿主确认界面、尚未覆盖连接器自身的结果审计及第三方模型
自身缺陷。新增工具时
必须同时定义：
最小参数 Schema、`ToolAccess`、`egress_fields`、前置条件、安全 observation 和对抗测试；
未分类或能力契约不完整的工具不能执行。高风险写入必须先在执行层加入可审计的人工确认，
且确认存储/消费必须满足实际部署的持久化与并发模型；不能仅靠提示词或一个
`requires_approval` 标记宣称已经支持。
