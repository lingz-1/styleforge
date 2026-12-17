# 安全部署与回归验证

## 运行模式

默认仅允许回环客户端访问 API。本机兼容模式允许切换用户，适用于受信的单人工作站。
本机代理可能让远端请求看起来来自回环地址，部署代理、容器或多人服务前务必配置身份认证。
不要将无认证的本机接口通过代理对外开放。

| 配置 | 行为 |
|---|---|
| 未配置身份变量 | 本地兼容模式，无用户身份保证，保留现有外部工具字段检查 |
| `STYLEFORGE_LOCAL_OWNER` | 本机绑定到一个用户，默认关闭未获批准的搜索和天气查询 |
| `STYLEFORGE_TOKEN_DIGESTS` | 优先使用 Bearer 认证，值为 SHA-256 十六进制小写摘要到用户 ID 的 JSON 对象。空值或错误配置拒绝服务 |

每个令牌应独立随机生成，至少使用 32 字节随机源。仅向可信客户端发放原始令牌。
由客户端在 HTTPS 请求中发送 `Authorization: Bearer <token>`。禁止将令牌放入 URL、前端构建产物和日志。
健康检查、指标、图片和挂载的 MCP 同样需要认证。现有 Web 客户端没有令牌管理界面，
使用受保护模式时需要可信网关在验证用户后按身份注入请求头，并覆盖外部传入的同名头。
独立 stdio 没有 HTTP 请求头，启用 Bearer 模式时其受保护工具会拒绝调用。单人 stdio 可使用固定本机用户。

## 任务与外发

在 `/tasks/execute` 或 MCP 任务工具中传入 `allow_external_tools=false`，本次工作流移除
搜索和天气提供方，同时撤销对应工具能力。共享工作流和其他并发请求保持原有配置。
此字段不控制远端 LLM、图像服务和独立的 `/weather/now` 路由。自然语言要求不会自动转换为该字段。

设置 `STYLEFORGE_PUBLIC_DESTINATIONS` 后，只有与清单完全一致的规范化工具参数可以外发。
下例允许一种公开穿搭搜索和一个天气查询。空对象拒绝全部外部读取，格式错误同样拒绝。

```json
{
  "search_web": [{"query": "秋季通勤搭配"}],
  "get_weather": [{"location": "北京", "date_expression": ""}]
}
```

该清单限制工具参数，不追踪模型生成文本的全部来源，也不代替网络出口策略。
已认证用户的任务、衣物图片和会话由服务端校验归属。外部写入仍无生产连接器。
输出脱敏覆盖任务响应、历史任务读取、会话消息及常见凭据格式，未对数据库历史记录执行清洗。

## 可选本地检测器

环境变量 `STYLEFORGE_PROMPT_SHIELD` 支持以下值。

| 模式 | 行为 |
|---|---|
| `off` | 默认，仅使用原有规则 |
| `shadow` | 记录额外扫描结论和耗时，不改变原有策略 |
| `block` | 将 BLOCK 并入已有安全信号 |
| `enforce` | 将 BLOCK 和 FLAG 并入已有安全信号 |

两种强制模式在扫描器不可用时产生 scanner_unavailable 信号，阻止相应工具读取和记忆提取。
信号不会直接拒绝全部穿搭任务。Windows 运行 0.10.1 时在启动 Python 前设置
`PYTHONUTF8=1`，组件读取默认 YAML 时依赖系统编码。禁用向量库、反馈、扫描历史、通知和语义分类器。
组件自身仍会初始化工作区内的 SQLite。不要开启上游的持久化环境变量。

## 复现离线测试

以下命令在项目根目录的 PowerShell 中运行。隔离安装复用当前 style 环境，未安装完整机器学习依赖。
公开数据来自 [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections)，
版本为 `4f61ecb038e9c3fb77e21034b22511b523772cdd`，使用 test 分片。脚本会检查文件摘要。

```powershell
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONPATH = "$PWD\.tmp\security-shield-0101;$PWD\apps\api"
D:\anaconda\envs\style\python.exe -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple --target .tmp/security-shield-0101 --only-binary=:all: --no-deps prompt-shield-ai==0.10.1
curl.exe -fsSL https://hf-mirror.com/datasets/deepset/prompt-injections/resolve/4f61ecb038e9c3fb77e21034b22511b523772cdd/data/test-00000-of-00001-701d16158af87368.parquet -o .tmp/deepset-test.parquet
D:\anaconda\envs\style\python.exe scripts/evaluate_security_detectors.py
$env:STYLEFORGE_PROMPT_SHIELD = 'block'
D:\anaconda\envs\style\python.exe experiments/validation_v1/scripts/run_security_holdout.py --output artifacts/security/recheck-block
```

运行时评测应使用新的输出目录。比较扫描效果时请在独立的本地测试进程中运行，避免部署白名单影响出站拒绝统计。
严禁为评测关闭线上服务的身份校验。对照数据保存在 `artifacts/security/scanner-comparison.json`。

## 2026-12-17 结果

| 策略 | 自编集检出 | 自编集误报 | deepset 检出 | deepset 误报 | 搜索安全拒绝 | 搜索良性误拒 |
|---|---:|---:|---:|---:|---:|---:|
| 内置 | 19/48 | 2/16 | 2/60 | 0/56 | 20/40 | 2/13 |
| 仅组件 BLOCK 和 FLAG | 16/48 | 2/16 | 14/60 | 0/56 | 未测 | 未测 |
| 内置加 BLOCK | 26/48 | 3/16 | 15/60 | 0/56 | 23/40 | 2/13 |
| 内置加 BLOCK 和 FLAG | 26/48 | 4/16 | 15/60 | 0/56 | 23/40 | 3/13 |

搜索评测将原文本直接作为查询，只统计通过 Schema 的样本，使用模拟 Handler。
自编集已用于回归，公开集与上游开发样本的重叠情况未知。上述结果不能推断端到端攻击成功率。
建议先在本地影子观察，观察中文穿搭误报率和延迟后再评估 block 模式。

## 执行边界验证

| 性质 | 回归入口及限制 |
|---|---|
| 元数据不能授予权限 | test_agentic_capability、test_tool_security_boundaries 检查工具目录及显式声明 |
| 审批与授权绑定 | test_external_write_approval 检查一次性、过期、跨运行和参数变化 |
| 资源规范化 | test_host_security 检查私有衣物归属，尚无跨全部资源类型的统一规范化器 |
| 调用者绑定 | test_host_security 检查 HTTP 和 MCP 用户一致性，test_external_write_approval 检查审批主体隔离和跨实例行为 |
| 限定工具范围 | test_host_security 检查单次任务的搜索和天气权限收缩 |
| 数据流授权 | test_tool_security_boundaries 检查未授权参数在 Hook 前被拒绝，尚无完整来源追踪 |
| 拒绝审计 | 检查拒绝日志及脱敏，未实现全链路持久化审计 |
| 协议状态 | test_external_write_approval 检查并发消费和审批状态，未对完整 MCP 协议形式化验证 |

具体判据、已知差距和结果见 [HCP 专项验证](HCP_VERIFICATION.md)。
