# 回归测试和评测

## 上下文压缩 V1 指标复算

在仓库根目录运行下列 PowerShell 命令即可复算[修订回放](../experiments/structured_context_v1/EVIDENCE_RESULTS.md)和[受控实验](../experiments/structured_context_v1/PROBE_RESULTS.md)的汇总数字，无需数据库、API 或本地原始归档。

```powershell
$dir = 'experiments/structured_context_v1'
$rows = Import-Csv "$dir/revision_metrics.csv"
$tokens = @{}
foreach ($arm in 'full', 'compact') {
    $group = $rows | Where-Object variant -eq $arm
    $passed = ($group | Measure-Object valid -Sum).Sum
    $targets = ($group | Measure-Object targets -Sum).Sum
    $tokens[$arm] = ($group | Measure-Object prompt_tokens -Sum).Sum +
                    ($group | Measure-Object completion_tokens -Sum).Sum
    "$arm  $($group.Count) groups  $passed/$targets  $($tokens[$arm]) tokens"
}
'{0:F2}% saved' -f (100 * (1 - $tokens.compact / $tokens.full))
(Import-Csv "$dir/probe_metrics.csv" | Measure-Object calls -Sum).Sum
```

预期完整组 74/80、552229 Token，压缩组 78/80、395001 Token，减少 28.47%。受控实验共 600 次成功调用，和两版修订回放分别统计。旧版滚动摘要的字符压缩率、工作流评测的成功率均使用其他样本和分母。

仓库公开的是脱敏计数。逐条核验提示、执行工具或重做评分需要本地归档，具体依赖见各实验报告。两份统计表不含用户原文、商品描述、模型输出或密钥。

## 运行前选择测试库

使用独立 PostgreSQL 测试库。以下命令假定当前环境已通过安全方式注入 `STYLEFORGE_TEST_DATABASE_DSN`。仅在测试窗口执行。导入 API 会初始化应用数据库，因此两个连接都要指向测试环境。

```powershell
if (!$env:STYLEFORGE_TEST_DATABASE_DSN) { throw 'Set the test DSN first' }
$env:STYLEFORGE_DATABASE_DSN = $env:STYLEFORGE_TEST_DATABASE_DSN
$env:PYTHONPATH = "$PWD\apps\api;$PWD"
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
```

## Windows 完整门禁

需要项目 Python 环境、PostgreSQL、Node.js、已安装的 Web 依赖、Playwright、Edge 和本地 FashionCLIP 模型。浏览器流程使用 18000、18001、15173、15174 四个回环端口。先确认这些端口空闲。

```powershell
$env:STYLEFORGE_NODE = (Get-Command node.exe).Source
D:\anaconda\envs\style\python.exe -m ruff check apps/api/styleforge tests evals scripts
D:\anaconda\envs\style\python.exe scripts/run_quality_gate.py
```

[运行器](../scripts/run_quality_gate.py)生成隔离 schema、临时运行目录、截图和报告。退出后检查报告中的各步骤状态，以及 `schema_dropped`、`runtime_removed` 和 `ports_released`。默认报告目录为 `artifacts/quality-gate/`。

| 阶段 | 通过条件 |
|---|---|
| pytest | 无非预期失败。单列已知的 [HCP 差距](HCP_VERIFICATION.md)，检查是否因环境缺失跳过用例 |
| 固定衣柜 | 42 个场景满足容量、预期可行性、B0 输出状态和单品归属约束 |
| Web | Node 测试和 Vite 生产构建通过 |
| 浏览器 | 令牌生效与清除、受保护图片、超时恢复、衣柜展示、缺少模型时明确返回 503 |
| 检索 | 本地 FashionCLIP 语义检索、混合检索及关键词回退符合合同 |

浏览器测试中的模型、外部搜索、天气和视觉服务关闭。超时恢复使用模拟响应。小程序请求层由 Node 测试覆盖，设备渲染、合法域名和真机权限需在微信环境单独验证。

## 评测范围

离线门禁不衡量真实模型生成质量。B2 和 B3 需要显式启用 `--mode configured`，会调用配置的模型。按[评测说明](../evals/benchmark_v1/README.md)区分任务清单、样本分母和人工审核状态。检测器对照与工具授权测试独立统计。
