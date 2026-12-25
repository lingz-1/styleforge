# 本地部署

当前版本的 MCP HTTP 客户端需要保留会话 ID，受保护用户还需按资源授权。升级前参阅 [MCP 接入变更](MCP_ACCESS_V25.md)。每个 API 进程会独立建立有界数据库连接池，配置和监控见 [可靠性报告](RELIABILITY_V25.md)。

## 环境与依赖

以下步骤适用于 Windows 下已有 Python 和 Node.js 的工作区。在仓库根目录运行。项目脚本默认使用 `D:\anaconda\envs\style\python.exe`。使用其他机器时请核对脚本路径和 `.env.example` 的本地目录。首次安装需要访问依赖镜像。

```powershell
$env:PYTHONPATH = "$PWD\apps\api"
D:\anaconda\envs\style\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[api,agents,llm-openai,db,cache,rag,images,orders,mcp,dev]"
npm.cmd ci --prefix apps/web
```

[可选依赖组](../pyproject.toml)中的 `vision` 包含 FAISS、Torch 等本地视觉依赖。使用 CUDA 时先通过指定的阿里云 PyTorch wheel 源安装与设备匹配的 Torch，再安装该组。完整浏览器测试另需 Playwright 和 Microsoft Edge。安装依赖不会自动下载 FashionCLIP 权重或生成商品向量。准备方法见[数据与索引](DATA_AND_MODELS.md)。

## 环境变量

以 `.env.example` 为模板配置本地 `.env`。主库和测试库分别设置 `STYLEFORGE_DATABASE_DSN` 与 `STYLEFORGE_TEST_DATABASE_DSN`。启用语言模型需要 `STYLEFORGE_LLM_ENABLED` 和有效的 `DEEPSEEK_API_KEY`。可选的 [Gemini 代理](../tools/gemini_proxy.py) 需要 google-genai、python-dotenv、Pillow、`GEMINI_API_KEY` 和 `MY_PROJECT_ID`，默认仅监听本机 5088 端口。使用前确认图片允许传给所选服务。

默认仅接受回环客户端。通过代理访问时，后端可能只看到本机代理地址。多人使用前请按[安全部署说明](SECURITY_DEPLOYMENT.md)配置身份认证，检查代理、图片加载、健康检查和指标采集能否传递令牌。固定本机用户示例在启动 API 的 PowerShell 进程中设置，前端用户 ID 也应为 `demo-user`。

```powershell
$env:STYLEFORGE_LOCAL_OWNER = 'demo-user'
$env:STYLEFORGE_PUBLIC_DESTINATIONS = '{}'
```

以上设置禁止 Agent 外部读取。任务仍可能调用远端模型。仅需单次禁用搜索和天气时，可在任务 JSON 中传入 `"allow_external_tools": false`。

每个新 PowerShell 窗口都需要设置图片目录：

```powershell
$env:GARMENTS2LOOK_IMAGE_ROOT="E:\image.tar\image\images"
```

Vue 开发服务器默认把 `/api/*` 代理到 `http://127.0.0.1:8000`。API 使用其他端口时，在启动 Vue 的窗口设置：

```powershell
$env:STYLEFORGE_API_PROXY_TARGET="http://127.0.0.1:18000"
```

天气上下文默认启用 Open-Meteo。建议配置用户默认城市；请求显式地点优先：

```powershell
$env:STYLEFORGE_WEATHER_ENABLED="true"
$env:STYLEFORGE_WEATHER_PROVIDER="open-meteo"
$env:STYLEFORGE_DEFAULT_LOCATION="上海"
$env:STYLEFORGE_WEATHER_TIMEOUT="10"
```

如果系统开了 HTTP 代理，本地 API 地址应绕过代理：

```powershell
$env:NO_PROXY="127.0.0.1,localhost,::1"
```

数据库、Redis 与 Chroma 的凭据和开关放在仓库根目录 `.env`，由 `styleforge.core.config` 在启动时自动加载（无需逐窗口设置）：

| 变量 | 含义 |
|---|---|
| `STYLEFORGE_DATABASE_DSN` | PostgreSQL 主库连接串 |
| `STYLEFORGE_TEST_DATABASE_DSN` | PostgreSQL 测试库连接串（pytest 用） |
| `STYLEFORGE_REDIS_ENABLED` | 会话状态缓存开关（`0`/`1`，默认 `0`） |
| `STYLEFORGE_REDIS_URL` | Redis 连接串（如 `redis://127.0.0.1:6379/0`） |
| `STYLEFORGE_CHROMA_DIR` | Chroma 持久化目录（默认 `artifacts/chroma/`） |

`.env` 中的真实连接串和凭据不提交到 Git。

## 外部依赖服务

### PostgreSQL（主库与测试库）

用 PostgreSQL 管理工具创建独立的应用库和测试库。应用账号需具有初始化目标 schema 的权限。测试账号需能够创建和回收隔离 schema。

应用连接由 `STYLEFORGE_DATABASE_DSN` 指定。导入 [styleforge.api](../apps/api/styleforge/api.py) 时即执行 [initialize_database](../apps/api/styleforge/repositories/database.py)，当前 `SCHEMA_VERSION = 24`。运行测试前也应检查应用连接，避免测试收集时初始化主库。

**从 v17 升级前**，先确认目标库并备份。v18 为审批和审计事件补充主体，无法归属的旧待确认、已批准记录会过期并清空参数，需重新发起审批。迁移已在测试库验证，实际库可用以下只读 SQL 核对。

```sql
SELECT value FROM schema_meta WHERE key = 'schema_version';
```

Schema v14 将批量照片识别任务和逐图状态持久化到 PostgreSQL。API 启动时会恢复 `accepted/recognizing/retrying/embedding` 状态的任务；输入图片仅暂存在项目 `artifacts/recognition_batches/`，删除终态批次时同步清理。`E:\image.tar\image\images` 与 `E:\style-dataset` 始终按只读数据集处理。

### Redis（会话状态缓存，可选）

- 目录：`E:\Redis\Redis-8.4.0-Windows-x64-msys2-with-Service\`，默认端口 `6379`。
- 启动：运行目录内 `start.bat`，或安装为 Windows 服务后启动服务。
- 启用：`.env` 设置 `STYLEFORGE_REDIS_ENABLED=1` 与 `STYLEFORGE_REDIS_URL=redis://127.0.0.1:6379/0`。
- 作用：同一会话两次请求的穿搭产出走读穿缓存（TTL 默认 24h）。Redis 不可用时自动回落数据库，不影响功能。

### Chroma RAG（知识检索，可选）

- 持久化目录默认 `artifacts/chroma/`（`.env` 的 `STYLEFORGE_CHROMA_DIR` 可覆盖）。
- 首次需要构建索引：

```powershell
$env:PYTHONPATH=(Resolve-Path ".\apps\api")
D:\anaconda\envs\style\python.exe -m styleforge.knowledge.indexer
```

- 作用：知识检索在关键词命中之外叠加向量路径（FashionCLIP 512 维文本嵌入，cosine 相似度）。Chroma 未初始化或异常时自动降级纯关键词，不影响功能。

## 演示衣柜

在已导入商品的数据库中按可用单品和配额重建混合风格演示衣柜：

```powershell
D:\anaconda\envs\style\python.exe -m styleforge.pipelines.seed_balanced_wardrobe `
  --user-id demo-user `
  --profile mixed-large `
  --replace
```

`--replace` 只删除并重建 `demo-user` 的衣柜映射，不删除商品、图片、向量或索引。

## 启动 API

窗口 1：

```powershell
$env:GARMENTS2LOOK_IMAGE_ROOT="E:\image.tar\image\images"
D:\anaconda\envs\style\python.exe -m uvicorn styleforge.api:app `
  --app-dir apps\api `
  --host 127.0.0.1 `
  --port 8000
```

验证：

- 健康检查：`http://127.0.0.1:8000/health`
- Prometheus 指标：`http://127.0.0.1:8000/metrics`
- API 文档：`http://127.0.0.1:8000/docs`

访问 API 根路径 `/` 返回 404 是正常行为。

### `/health` 完整模式验收

HTTP 200 之外，还应检查：

- `catalog_items > 0`，且与本次选择的数据集/演示快照一致
- `embedding_ready_items > 0`，且与本次需要启用视觉检索的商品范围一致
- `embedding_manifest_available == true`
- `index_manifest_available == true`
- `image_root_configured == true`
- `weather.enabled == true`
- `weather.provider == "open-meteo"`

索引缺失不会阻断小衣柜 NumPy 检索，但意味着全目录检索评估产物不完整；嵌入或图片根目录缺失会导致视觉降级或图片不可用。

### 可观测性与系统健康面板

- `/health.observability` 是当前 API 进程启动后的聚合快照，包含 HTTP、任务、Agent、LLM、工具、数据库的调用/失败/可重试失败/重试/降级计数，以及累计、平均和最大耗时。
- `/metrics` 输出 Prometheus text exposition 0.0.4，可直接配置为抓取目标；外部 Prometheus 负责跨进程重启持久化和告警。本项目不强制内置 Prometheus 服务。
- Web 启动后访问 `http://127.0.0.1:5173/health` 查看“系统脉搏”面板，默认每 15 秒刷新；统一启动器指定其他端口时使用其输出地址。
- 公共健康数据只含低基数分类，不包含用户输入、工具参数、异常正文、`request_id` 或 `run_id`。

### Prometheus + Grafana 本地监控

Docker Desktop 运行后，先通过当前 PowerShell 环境或受控密钥管理器设置 `GRAFANA_ADMIN_PASSWORD`。Compose 校验也需要此变量。启用 Bearer 时同时设置 `STYLEFORGE_MONITOR_TOKEN_FILE`，指向宿主机可读的令牌文件。然后从仓库根目录执行以下命令。

```powershell
.\scripts\start_monitoring.ps1 -Action Check
.\scripts\start_monitoring.ps1 -Action Start -ApiPort 8000
.\scripts\start_monitoring.ps1 -Action Status
```

如果 StyleForge API 使用了其他端口，`-ApiPort` 必须与之保持一致。例如当前机器的 8000 端口被其他项目占用时：

```powershell
.\scripts\start_styleforge.ps1 -Action Start -ApiPort 18000 -UiPort 15173
.\scripts\start_monitoring.ps1 -Action Start -ApiPort 18000 -GrafanaPort 3300
```

- Prometheus：`http://127.0.0.1:9090`，固定镜像 `prom/prometheus:v3.5.5`，15 秒抓取，时序数据保留 15 天。
- Grafana：`http://127.0.0.1:3300/d/styleforge-system-overview`，固定镜像 `grafana/grafana:13.1.0`，数据源与 9 块面板自动预置。
- Grafana 初始管理员用户名默认为 `admin`，可用 `GRAFANA_ADMIN_USER` 覆盖。没有内置默认密码。服务只绑定 `127.0.0.1`。
- 7 条 Prometheus 告警规则覆盖 API 下线、HTTP 高失败率/高平均耗时、数据库失败、连续 LLM 失败、重试风暴和降级执行。当前没有接入 Alertmanager，所以规则会在 Prometheus/Grafana 中进入告警状态，但不会发送邮件或即时消息。
- 指标与 Grafana 数据只写入 `artifacts/monitoring/`；停止不会删除历史数据：

```powershell
.\scripts\start_monitoring.ps1 -Action Stop
```

需要变更 Web 端口时可用 `-PrometheusPort`、`-GrafanaPort`；默认分别为 9090、3300。启动器同时兼容独立 `docker-compose.exe` 和 Docker Compose 插件，并为 file-SD 生成 UTF-8 无 BOM 的动态 API 目标文件。

## 启动 Vue Web

窗口 2：

```powershell
Set-Location .\apps\web
npm.cmd install
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

访问 `http://127.0.0.1:5173`。前端通过 Vite 代理访问 FastAPI；API 不在 8000 端口时，先设置上一节的 `STYLEFORGE_API_PROXY_TARGET`。

启动器只管理 Vue 和 FastAPI。启用 Bearer 后，在启动 PowerShell 中设置 `$env:STYLEFORGE_HEALTH_TOKEN_FILE` 指向原始令牌文件。监控启动脚本通过 `$env:STYLEFORGE_MONITOR_TOKEN_FILE` 选择带认证的 Compose 配置。两者都用绝对路径，令牌文件放在仓库外并限制读取权限，每个文件只写一枚原始令牌。令牌摘要必须已在 API 注册，浏览器身份另行配置，详见[安全部署](SECURITY_DEPLOYMENT.md)。

Prometheus 容器默认通过 host.docker.internal 访问主机。跨主机时应使用受控 HTTPS 入口，本机回环绑定可能无法从容器访问。检查 Prometheus Targets 中 styleforge-api 的状态，不能只看容器是否就绪。

## API 验证

```powershell
$body = @{
  user_id = "demo-user"
  request = "明天参加互联网公司面试，衬衫配半身裙和乐福鞋，不要红色，不要高跟鞋。"
  max_results = 3
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/tasks/execute" `
  -ContentType "application/json" -Body $body
```

## 常见问题

### `ModuleNotFoundError: No module named 'styleforge'`

后端包位于`apps\api\styleforge`，仓库根目录本身不是包根目录。从仓库根目录启动 Uvicorn 时必须带`--app-dir apps\api`；运行`python -m styleforge...`形式的CLI前必须把`apps\api`写入`PYTHONPATH`。这不是重新安装依赖能够解决的问题。

### localhost 拒绝连接

- API 和 Vue 两个服务必须在不同窗口中保持运行。
- 确认 Vue 使用 `5173`（或启动器输出端口），API 使用 `8000`（或代理目标端口）。
- API 使用非默认端口时，确认 `STYLEFORGE_API_PROXY_TARGET` 与其一致。

### API 根路径返回 404

这是正常的。使用 `/health` 或 `/docs`。

### 页面显示旧结果或接口结构未更新

先确认浏览器访问的是当前 Vue 端口；后端代码修改后重启 API，前端开发服务器通常会热更新。生产构建部署时需要重新执行 `npm.cmd run build`。

### 推荐没有图片

- 检查 API 窗口是否设置 `GARMENTS2LOOK_IMAGE_ROOT`。
- 打开 `/items/<item_id>/image` 验证单图。
- 检查数据库中的 `relative_image_path` 是否仍相对于 `images` 根目录。

### 第一次推荐较慢

第一次请求需要把约 605 MB FashionCLIP 权重加载到 GPU。后续请求复用模型实例。

### 指定子类后返回无解

子类约束目前基于商品名称、描述和特征。若衣柜中没有明确命中关键词的商品，系统会返回无解，而不会猜测通过。

## 本地模型设置

在本机打开「我的偏好 → 模型 API」，分别设置视觉和文本模型。服务使用 OpenAI 兼容的 Chat Completions 接口。服务地址填写到 API 根路径，不含 /chat/completions。视觉模型需要接受图片并返回 JSON，文本模型需要支持结构化输出和工具调用。

- 选择 https://api.openai.com/v1 时可填写对应 API Key，或在启动服务前设置 OPENAI_API_KEY。ChatGPT 登录状态不会自动提供 API Key。
- 新增兼容地址时，在项目 .env 中设置 STYLEFORGE_MODEL_ENDPOINTS，多个地址以英文逗号分隔，重启后可选。仅支持 HTTPS 或本机回环 HTTP。地址切换不会带入原服务的密钥。
- 「测试连接」只发送一张程序生成的纯色图片或一条简短消息，可能产生费用。成功后点击「保存并启用」才会改变配置。更换提供商会改变后续衣物照片或对话的发送目标。请只选择可信的服务。
- 配置适用于整个本地 API 实例，只有本机 local 模式提供管理入口。启用 Bearer 多用户身份时禁止网页改动。建议单进程运行，多进程部署需重启其他进程加载配置。
- 配置保存在项目根目录 .env.model-api.json，可通过 STYLEFORGE_MODEL_SETTINGS_PATH 指定其他本机私有路径。Windows 使用当前账户的 DPAPI 保护文件，其他系统使用仅文件所有者可读写的文件权限。不要提交或分享配置文件。恢复默认仅清除所选模型覆盖项。
- 如配置文件因系统账户变更无法解密，或旧服务地址已从允许列表移除，停止服务并将该文件移至私有备份目录后再启动，可恢复环境变量配置。

## 故障恢复与备用模型

本机「我的偏好 → 模型 API」分别提供备用视觉和备用文本设置。默认均关闭。先测试对应服务，再保存。保存后允许服务将同一请求（可能包含用户对话或图片）发送给指定备用服务。清除备用配置可使用「恢复默认」。主备不能同时使用相同的地址和模型名。

- 临时网络错误、限流、上游故障、超时和无效模型响应可以切换一次。鉴权、权限、参数和总预算错误不切换。流式回复一旦已发出内容就不从头重放。
- 同一次同步模型请求共用截止时间，启用备用时主模型最多占用剩余时限的一半。主备各有自己的密钥，连接测试仅访问被测试的目标。
- 单任务执行默认 45 秒，Agent 模型调用默认 15 秒，同时受整轮预算约束。任务类型与 Agent 角色分别记录失败。连续 3 次可计入的故障触发 30 秒熔断，冷却后仅允许一次探测。熔断状态为进程内状态。
- Master 保留已完成步骤，继续不依赖故障步骤的任务。只有运行记录创建前的特定临时错误允许自动重试一次。存在会话时可从检查点继续未完成的任务。权限、参数错误需先修复。
- 超时会停止等待，后台线程直到退出前仍占用受限执行槽。过期任务在新工具调用和数据库会话提交前检查取消状态。已经对外发出的请求或已提交的事务无法撤回。

## 任务恢复和死信

启动时 initialize_database 自动创建 v23 引入的 task_recovery 表，并执行 [v24 记忆与一致性升级](MEMORY_RELIABILITY_V24.md)。仅在升级后由 API 接收的执行请求具有完整恢复输入，旧日志不会自动转为待重试任务。

### 操作入口

“系统脉搏 → 任务恢复”每 15 秒刷新一次。可以查看当前用户最近 100 个未处理任务、故障类型、已完成步骤和本轮尝试次数。

- 等待重试。暂时性失败后分别等待 2 秒、4 秒才能再次提交，点击重试需要确认。API 不自动重放整项任务。可能已发生的外部副作用请先核对。
- 死信。连续 3 次任务执行失败或发生不可重试错误时进入死信队列。排查密钥、额度、输入或服务状态后可重新入队，以新的次数预算主动重试。输入本身需要修改时，应移除后提交新请求。移除队列记录不会清除历史任务日志。
- 会话和普通请求均保存必要参数，不保留单次授权的设备定位。恢复时使用当前模型与衣橱数据。Master 恢复会复用已落库的已完成步骤。成功时清除恢复输入，重试后仍保留原始幂等键到结果的关联。删除会话会级联删除关联恢复记录。

### 监控与时限

服务启动、每分钟后台扫描、读取用户队列时识别超过 15 分钟未更新的执行记录。未完成的任务进入恢复流程，已提交成功的任务不会自动重新执行。每个用户存在死信或近 5 分钟至少 3 个未恢复任务时显示告警。服务端使用结构化日志和现有 /metrics 接口，未配置外部消息推送。

- styleforge_recovery_jobs 按 waiting、dead、running 暴露当前数量。
- styleforge_errors_by_component_total 的 recovery 分组统计本进程的恢复故障事件。
- GET /recovery/{user_id} 返回队列与告警。POST /recovery/{user_id}/{job_id}/{action} 支持 retry、requeue、dismiss。并发领取会锁定单条记录，重复操作返回 409 或 404。

模型调用采用有上限的指数退避。限流尊重 Retry-After，等待超出允许时间时结束当前尝试。配置主备模型后，仍以主备切换和整轮预算为上限，不叠加 SDK 自动重试。
