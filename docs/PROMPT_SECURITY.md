# Prompt 注入防护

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
  -> ToolRuntime（访问能力门禁 -> Schema -> 出站字段最小化 -> Hook -> 前置条件
                 -> Handler -> 外部读取结果标注 -> PostToolUse）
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
- 工具注册必须显式声明 `ToolAccess`：本地读取、本地状态写入、外部读取、外部写入。分类由可信
  代码在注册时提供，不从模型输出或网页文本推断。**未分类工具默认拒绝**，返回
  `TOOL_NOT_AUTHORIZED`；外部写入目前没有人工确认边界，也默认拒绝。`modify_outfit` 只写本地
  草稿并受前置条件约束，不因此获得任意网络或系统写入权限。
- 外部读取必须声明允许离开进程的字段，且字段必须属于输入 Schema。`search_web` 只外发 `query`，
  `get_weather` 只外发 `location`、`date_expression`。出站前统一去零宽/规范化、把换行和多余空白
  归一化为空格、限制长度，再按字段校验：搜索查询不得含 URL、疑似凭据/联系方式，天气地点与日期
  只能使用窄格式。只有这些字段进入外部 handler 或 Hook；拒绝返回 `PROMPT_INJECTION_BLOCKED`。
- 上述字段规则是硬约束，不是通用自然语言安全分类器。疑似注入扫描仍作为辅助层阻止已知外泄
  样式；未知同义改写和模型被诱导主动使用合法工具的问题没有被“彻底解决”。
- 工具参数 Schema、运行时前置条件、决策/工具数量契约、ContextGuard 和确定性 Environment Gate
  继续作为独立边界；Prompt 文本不能解除这些程序约束。
- `/health.observability` 仅聚合 `prompt_security` 信号，不记录原始用户内容、工具参数或密钥。
- 任务后的长期偏好提炼属于可选副作用；原请求命中注入信号时整次跳过，防止恶意文本被蒸馏为
  持久记忆，已完成的穿搭任务不受影响。

## 4. 行为语义

检测到疑似注入时不会默认拒绝整个请求。系统忽略试图改变控制面的部分，继续处理可识别的合法
穿搭需求；合法目标无法区分时才请求澄清。对搜索和天气等会离开进程的参数采用更严格策略：命中
即阻止该次工具调用，Agent 可在有界循环中改写为正常业务查询。

## 5. 验证与剩余风险

`tests/test_prompt_security.py` 覆盖信号扫描、system/user 隔离、边界伪造、隐藏工具越权、密钥与
注入出站拦截、Hook 不接触被拒参数及正常查询不受影响。
`tests/test_tool_security_boundaries.py` 覆盖全部注册工具的访问元数据、未分类/外部写入/缺字段
契约默认拒绝且 handler 与 PreToolUse 不执行、外部读取结果及异常的不可信标注、伪造边界转义、
天气与搜索字段约束、联系方式/凭据/URL 拒绝、出站规范化和 Hook 看到同一份净化参数；也验证
超长远端观察进入普通 Prompt 与原始证据视图后仍保留成对标注、只截断正文。
既有 Prompt、记忆、RAG、Research、Stylist、Critic 和端到端测试同时断言动态业务事实仍可用，
但不再进入 system role。

小型手写注入探针的通过率不是生产安全率，也不能外推到新的改写或独立红队。剩余风险主要是未见
过的间接注入、模型把合法工具用于错误目的、对合法开放文本（如搜索主题）的隐私判断有限、
外部写入审批与按任务最小工具集尚未实现，以及第三方模型自身缺陷。新增工具时必须同时定义：
最小参数 Schema、`ToolAccess`、`egress_fields`、前置条件、安全 observation 和对抗测试；
未分类或能力契约不完整的工具不能执行。高风险写入必须先在执行层加入可审计的人工确认，
不能仅靠提示词或一个 `requires_approval` 标记宣称已经支持。
