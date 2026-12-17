# 任务评测

## 输入和用途

| 目录 | 范围 | 用法 |
|---|---|---|
| `formal/` | 240 条结构化任务 | 构建、校验分布、生成标注表 |
| `formal_natural_v2/` | 36 条自然语言开发用例 | 默认 Pilot，调试执行和评分 |
| `formal_natural_v3/` | 240 条自然语言任务 | 传入 `natural_formal_manifest.json` 和 `natural_formal_artifacts.json`，按清单区分开发、校准和锁定集合 |
| `tests/fixtures/capacity/` 的配对输入 | 评分器与容量回归 | 仅作为测试夹具，不能当作当前生成成绩 |

## 离线核对

从仓库根目录运行。构建检查核对版本库中的三个结构化输入，审计时重新计算容量和审核数据。审计输出默认写入 `artifacts/evaluation/formal/`。

```powershell
$env:PYTHONPATH = "$PWD\apps\api;$PWD"
D:\anaconda\envs\style\python.exe -m evals.benchmark_v1.formal.build_formal --check
D:\anaconda\envs\style\python.exe -m evals.benchmark_v1.formal.audit_formal --fail-on-error
D:\anaconda\envs\style\python.exe -m evals.runners.check_wardrobe_fixtures --report artifacts/evaluation/wardrobe-fixtures.json
```

最后一项使用独立的 42 条衣柜场景，检查可行性和 B0 基线单品归属。

## 生成和评分

[执行器](pilot/run_pilot.py)、[Oracle](pilot/oracle_grader.py) 和[盲评入口](pilot/run_blind_judge.py)分别处理运行、可执行断言和模型打分。选择同一批次的 `--manifest` 和 `--artifacts`。生成和盲评可能消耗外部 API 配额。模型输出、人工标注和报告应保存在工作区 `artifacts/` 下。

[固定衣柜评测](../runners/evaluate_wardrobe_quality.py)的 B0 和 B1 是基线，B2 和 B3 需指定 `--mode configured`。人工审核未完成时，程序校验或盲评结果不能标为人工确认成绩。
