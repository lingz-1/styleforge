# 上下文压缩对照实验 v1

本目录补齐滚动上下文压缩的真实实验证据：24 条合成、固定、可重放的长上下文，对比旧头切片、新确定性压缩、LLM 滚动压缩三个臂。它验证的是**上下文压缩组件**，没有调用穿搭推荐、修改或评审 API，也没有改产品代码。

## 两种压缩机制的关系

项目现有的生产链路是 **先尝试 LLM 滚动压缩，再由确定性压缩兜底，不是并行，也不是在两者中任选其一**。实际顺序在 `apps/api/styleforge/agentic/runtime/agent_runtime.py:424-480`、`:527-550`：

```text
PromptAssembler
  → RollingContextCompactor（LLM，尝试摘要较旧的内容）
  → ContextGuard（始终检查预算）
      → 若仍超预算：CompactNode（不调用模型的确定性兜底）
  → 调用当前 Agent 的模型
```

- **预算内**：LLM 摘要不调用，确定性压缩也不实际改写。
- **超预算且 LLM 摘要可用**：`RollingContextCompactor` 保留核心段、近期原文并调用 LLM 摘要旧内容；满足预算后 `ContextGuard` 检查通过，`CompactNode` 不再实际压缩。此时生效的是 LLM 机制。
- **LLM 不可用、预算不足、摘要失败或输入过大**：滚动压缩回退到原始上下文，`ContextGuard` 随后调用 `CompactNode`，只按字符预算和优先级保留完整核心段、近期内容及可安全容纳的 JSON 成员。此时生效的是确定性兜底机制。若兜底仍无法容纳稳定前缀与当前请求，则明确返回上下文上限错误，不伪造完成。

因此，本页的“新确定性压缩”指产品已有的 `ContextGuard + CompactNode`（`compaction.py`），“LLM 滚动压缩”指产品已有的 `RollingContextCompactor`（`rolling_compaction.py`），不是实验另写的替代算法。**实验三臂用于隔离测量，不是生产同时运行的三条路径**：`deterministic_guard` 直接调用 Guard，模拟没有 LLM 或 LLM 失败时的兜底；`rolling_llm` 按生产顺序先 LLM、失败再兜底；`legacy_head_slice` 仅为对照在实验脚本中重建的旧截断策略，不是当前生产机制。

## 结果

数据：24 条（moderate 16 条，约 32.5–35.2k 运行上下文字符；heavy 8 条，约 73.4k），模型 `deepseek-chat`，真实摘要调用结果如下。

| 臂 | 核心 7 块全部逐字保留 | 9 个核心标记全在 | 近期环境定位逐字保留 | 4 个旧键全保留 | JSON 有效/期望 | 摘要调用 | 运行上下文字符均值 | 完整提示字符压缩均值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧头切片 | 0/24 | 0/24 | 0/24 | 0/24 | 48/72 | 0 | 984 | 80.00% |
| 新确定性压缩 | 24/24 | 24/24 | 24/24 | 24/24 | 72/72 | 0 | 30,833 | 22.00% |
| LLM 滚动压缩（含降级） | 24/24 | 24/24 | 24/24 | 24/24 | 72/72 | 32 | 11,912 | 66.00% |

- 旧头切片在 24/24 条都丢了至少一个必须逐字保留的核心段，同时丢掉近期环境定位、4 个埋入旧记录键和至少一个晚期 JSON 块。它截出的 JSON 仍能解析，**JSON 可解析不等于信息保留**。
- LLM 滚动压缩：16 条 moderate 每条成功调用 2 次（先摘要研究证据，再摘要原始证据），共 32 次，全部返回 `summary/facts/ids_and_values/open_issues` 结构；合计消耗 prompt 199,952 + completion 12,106 = **212,058 tokens**，供应商记录的调用延迟合计 59.2s（单次均值 1,851ms），0 重试。
- 8 条 heavy 的原始内容超过单次摘要输入上限，模型调用前返回 `summary_input_too_large`，实际调用 0 次、消耗 0 tokens，回退确定性压缩后仍保留核心信息。这是显式降级，不是成功语义摘要。
- 旧头切片和确定性压缩都不调用模型，token 为 0；LLM 臂是**额外**花摘要 token 换取语义压缩。因此不能写成“比旧方法节省 token”或“业务成功率提高”。新方法的价值是字符压缩时不再丢掉后置任务约束、近期信息和旧订单/日期等关键值。

## 限制

- 合成、单轮、首次压缩的组件级测试，不是真实用户分布、独立盲测或端到端穿搭实验；无成功率、用户满意度、置信区间或多模型重复采样。
- 检查为确定性字符串/结构保留（核心段逐字出现、关键标记和旧键存在、JSON 可解析），**没有人工或自动语义忠实度评分**；键存在不等于摘要没有改写语义或添加错误推论。
- Token/延迟是摘要器实际提供方调用的记录，不是用户提示到最终搭配的端到端成本或延迟。
- 原始字符指标 v1 曾把完整提示压缩率误用压缩后的运行上下文作分子；已按完整渲染提示重新归一化为 v2。每个案例的旧指标保留在 `arms.*.metrics_original_v1`，原始文本、模型输出、token 与延迟记录未改动。

## 文件

- `data/context_corpus.jsonl`：24 条合成上下文、真实角色分区与期望值（无真实衣柜隐私或真实密钥）。
- `scripts/make_context_corpus.py`：确定性生成语料。
- `scripts/run_context_compaction_experiment.py`：三臂 runner；真实调用走项目 `DeepSeekClient`，dry-run 用离线假 LLM，不是实测数据。
- `scripts/summarize_context_compaction.py`：v2 字符指标归一化、汇总与报告生成。
- `results/report.md`、`results/summary.json`、`results/per_case.csv`：完整可读报告、结构化汇总、72 行逐例三臂数据。
- `results/cases/CONTEXT-C*.json`：24 条真实运行证据，含各臂输出、指标、逐调用 token/延迟；`results/run_metadata.json` 记录模型、语料哈希、相关产品源码哈希；`results/run.log` 为批跑输出。
- `results/checksums.sha256`：归档结果文件校验和。

## 复现

在项目根目录执行（使用项目指定 Python）：

```powershell
$env:PYTHONIOENCODING='utf-8'
& 'D:\anaconda\envs\style\python.exe' experiments/context_compaction_v1/scripts/make_context_corpus.py
& 'D:\anaconda\envs\style\python.exe' experiments/context_compaction_v1/scripts/run_context_compaction_experiment.py --workers 4
& 'D:\anaconda\envs\style\python.exe' experiments/context_compaction_v1/scripts/summarize_context_compaction.py
```

真实模式使用工作区 `.env` 的 DeepSeek 配置，会调用外部模型并产生摘要调用费用；不会调用穿搭生成 API。仅想检查脚本结构可加 `--dry-run --cases CONTEXT-C001,CONTEXT-C017 --workers 1`，离线假输出不可当实验数据。`--resume` 只跳过同一真实/离线模式下已经完成的案例；修改 `rolling_compaction.py` 或 `compaction.py` 后应使用新的输出目录而非复用旧缓存。

原始全量输出同时保存在被 git 忽略的 `artifacts/evaluation/context_compaction_v1/`；本目录 `results/` 是可版本管理的归一化副本。
