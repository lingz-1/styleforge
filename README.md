# StyleForge 1.0.0

StyleForge 根据用户衣柜生成穿搭方案，支持调整搭配、风格建议、单品建议、购前兼容性判断和衣柜缺口分析。Web 使用 Vue 3，小程序与 Web 共用 FastAPI 服务。任务由语义路由和受限的 Agent 工作流执行，数据存储在 PostgreSQL。

## 启动

在 Windows 仓库根目录操作。先按[本地部署](docs/LOCAL_DEPLOYMENT.md)准备 Python 环境、PostgreSQL、模型和衣柜数据，再安装 Web 依赖。版本库不包含密钥、数据库、外部图片、模型权重、向量索引或运行报告。

```powershell
npm.cmd ci --prefix apps/web
.\scripts\start_styleforge.ps1 -Action Check
.\scripts\start_styleforge.ps1 -Action Start
```

打开 [Web](http://127.0.0.1:5173)，在衣柜页添加或导入衣物，再进入智能造型。默认 API 地址为 `http://127.0.0.1:8000`。使用 `.\scripts\start_styleforge.ps1 -Action Stop` 停止启动器管理的进程。

## 运行边界

- 默认模式仅适合受信任的本机用户。多人部署需配置 Bearer 认证和 HTTPS。Web 在“我的偏好”设置身份，小程序在“我的”中设置。受保护模式的健康探针也需要令牌。
- 执行任务需要可用的语言模型。关闭模型时，`POST /tasks/execute` 返回 `503 / LLM_UNAVAILABLE`。衣柜管理与健康检查可独立使用。
- 搜索和天气同时受任务选项、工具授权和部署策略约束。当前没有生产外部写入连接器。已知的授权和会话限制见 [HCP 验证](docs/HCP_VERIFICATION.md)。

## 开发与验收

[文档索引](docs/README.md) · [架构](docs/ARCHITECTURE.md) · [任务与响应](docs/EXTENDED_TASKS.md) · [数据与索引](docs/DATA_AND_MODELS.md) · [安全配置](docs/SECURITY_DEPLOYMENT.md)

按[测试说明](docs/TESTING_AND_EVALUATION.md)设置专用测试库，再运行完整门禁。

```powershell
D:\anaconda\envs\style\python.exe scripts\run_quality_gate.py
```

门禁涵盖后端回归、衣柜样本检查、前端测试和构建、浏览器流程及本地 FashionCLIP 检索。生成质量评测单独运行，详见[评测入口](evals/benchmark_v1/README.md)。
