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

## 风格建议审核实验

[实验入口](../evals/runners/run_style_critic.py)固定选取 `system_quality_v3.json` 验证集中的 5 条风格建议，直接用衣橱夹具构造候选事实。只测 Closing 及其后的审核，跳过路由、知识检索、记忆和持久化。生产请求无法开启这项实验。

[对照逻辑](../evals/runners/style_critic.py)让两组共享同一份通过校验的初稿。仅对已完成且有完整示例的建议调用批量 Critic，核对目标风格、建议原则和示例是否一致。拒绝后最多修订一次，修订稿须通过任务校验并保留已通过的搭配，再由 Critic 复审。预算不足、审核不可用或复审未通过时保留初稿，原因写入指标文件。

单例预算为 5 次逻辑调用、30 秒。审核阶段关闭额外的协议修复，通常增加 1 次调用，含修订和复审最多增加 3 次。提供方重试另计。

```powershell
$env:PYTHONPATH = "$PWD\apps\api;$PWD"
D:\anaconda\envs\style\python.exe -m evals.runners.run_style_critic check
# Only run contacts the configured model and may incur fees.
D:\anaconda\envs\style\python.exe -m evals.runners.run_style_critic run --name pilot_one
D:\anaconda\envs\style\python.exe -m evals.runners.run_style_critic compare --name pilot_one
```

每次运行使用新名称，结果保存在 `artifacts/evaluation/style_critic/<name>/`。先看 `comparison.json` 的改稿数、调用数和延迟。P95 取最近秩，5 条样本时等于最大值。若两组逐条完全相同，可确定相同评分标准下的差值为零，无法推断绝对分数。

若有不同输出，评审者只读 `blind.json`，按原始请求和衣橱事实填写 `labels.json`。每侧分别标记风格一致性 `style`（符合为 1）、综合质量 `quality`（1–5 分，综合考察建议准确性、可执行性与示例一致性）和硬约束违规 `violation`（有违规为 1）。二元字段另一取值为 0。相同输出共用评分。映射保存在 `metrics.json`，标注期间对评审者隐藏。全部标注后运行以下命令。

```powershell
D:\anaconda\envs\style\python.exe -m evals.runners.run_style_critic score --name pilot_one
```

初筛目标为风格一致率提升至少 5 个百分点、综合质量提高、违规率不升、P95 增幅不超过 30%。小样本只用于判断是否值得扩大试验。5 例中单例即可改变 20 个百分点，不能据此作上线验收。

## 如何复核搭配修改的质量

先区分三个问题。场景是否按规则完成，看 `strict_task_success`。系统有没有返回可用搭配，看 `delivery.usable_delivery_success`。评审是否认可本轮输出，看 `task_quality.task_dimension_pass`。允许澄清的场景可以通过严格判定，评审此时评价的是追问质量。宽松的 `business_task_success` 可以接受违反部分场景断言的实质性回复，不能替代严格成功。

查看 `aggregate.by_task.outfit_modify` 时，用 `delivery_quality_pass_count` 除以 `usable_delivery_count`。降级但可用的方案也计入交付。无人交付或尚有交付未评完时，`delivery_quality_pass_rate` 留空，可用 `delivery_quality_graded_count` 核对进度。澄清和不可行回复的目标替换、非目标保留、最小修改三项均不适用。

在 `public582_v1/locked144_01` 的历史输出和盲评上，30 个修改场景中有 25 个交付，15 个交付质量达标，另有 5 个澄清中 2 个达标。17/30 是全部回复口径，15/25 是可用搭配口径。10 个严格成功但质量未达标的交付中，9 个属于降级交付。上述数字仅用于复核历史结果。

连续修改要从上一轮单品中移除被替换项，再加入新增项，核对下一轮的单品集合。历史记录中 14 次连续变更符合这一关系。另有 5 次属于 `business_resume`，模拟重启后恢复同一方案，应与场景起点比较，不能要求恢复动作再换一次单品。
