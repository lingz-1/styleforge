# 当前代码与评测入口

生产入口为 `styleforge.api`，任务执行入口为 `workflow/task_workflow.py`。旧 Coordinator graph、旧 orchestration graph、recommend/chat 独立入口及旧 recommendation service 已删除。Git 历史保留用于追溯，不属于当前可执行架构。

最新 240 条自然语言数据位于 `evals/benchmark_v1/formal_natural_v3/`。运行时明确传入 `--manifest` 和 `--artifacts` 指向该目录的 `natural_formal_manifest.json` 与 `natural_formal_artifacts.json`。

`formal/` 提供 240 条数据的构建输入。`formal_natural_v2/` 提供默认 36 条开发集 Pilot。评分器和容量回归测试通过 `pilot/frozen_inputs.py` 读取固定样本，无需运行旧版生成器。

本地 `artifacts/`、数据库、索引、模型、数据集、日志和密钥不上传。评测开发记录不能作为锁定测试成绩。同一输出重复 Judge 的事后多数投票仅作敏感性分析，不替代冻结协议的主结果。
