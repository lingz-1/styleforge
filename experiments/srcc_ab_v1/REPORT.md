# SRCC Group D：真实模型档案取回 A/B

结论先说：**最近窗口修正后的 SRCC 在 24 个配对合成案例上全部取回正确，token 比全量历史对照少约 14.8%，但模型调用和实际耗时也明显增加；旧版“只保留最后一条原文”的方案只对单记录任务有效，双记录任务 12/12 失败。** 这是档案事实取回的组件实验，不是完整穿搭任务的成功率或生产流量收益。

## 协议

- 模型：`deepseek-chat`，温度 `0.0`；24 个固定案例，14 条历史工具观察。目标事实只在前 11 条中，最近三条不包含目标；12 例目标在一份记录，12 例分在两份记录。问题给出唯一批次标识，答案是从记录读取的确定性哈希字符串；三个字段全对才算 `all_correct`，`UNKNOWN` 不得分。
- `legacy`：使用既有非 SRCC 的 `PromptAssembler` 路径，提示词只有最近三条完整观察，没有历史取回工具。
- `full_raw`：在 legacy 上附全部旧观察原文，一次回答、无工具，作为“全量历史直接入 prompt”的对照，不是推荐的线上方案。
- `srcc`：真正的 `StyleForgeHarness(state_aware_context=True)` 装配 prompt、状态投影、归档和三个只读历史工具；每轮通过 `DeepSeekClient.chat_tools` 真实调用模型，按产品图的方式顺序执行同一轮工具，再把新的图状态重新装配成下一轮 prompt。最多 7 次模型调用、24 次恢复相关工具调用。
- 没有调用 ContextGuard 或滚动摘要模型；分数按合成真值精确匹配。实验直接调用客户端而非完整 API/穿搭工作流，也不读取 prompt cache 命中情况。

原始逐例调用、真值、输出、轮次用量、延迟及投影统计在 `results/`；汇总在 `results/report.json`。

## 结果

| 臂 | 全部正确 | 三字段正确 | 总 token | 每例 token 均值 / 中位数 | LLM 记录的调用延迟合计 | 循环墙钟耗时合计 | 模型调用次数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy 最近三条 | 0/24 | 0/72 | 80,850 | 3,368.75 / 3,369.5 | 10,999 ms | 12,788 ms | 24 |
| full_raw 全量原文 | 24/24 | 72/72 | 357,260 | 14,885.83 / 14,883.0 | 12,837 ms | 14,288 ms | 24 |
| **SRCC 修正后** | **24/24** | **72/72** | **304,357** | **12,681.54 / 12,005.0** | **53,112 ms** | **55,233 ms** | **72** |

配对结果：相对 legacy，成功数增加 12/24；没有另做显著性检验，配对 bootstrap（5,000 次，种子 20261219）的均值差 95% 区间为 `[0.292, 0.708]`。相对 `full_raw`，成功数差为 0。样本量只有 24 个，而且后述修正复用了同一批案例，不能当成独立验证集上的无偏效应估计。

成本方向要同时看两面：

- 相对全量原文对照，SRCC 总 token 少 **52,903（14.81%）**，每例均值少 2,204.29 token。代价是每例 1 次模型调用变成 3 次，循环墙钟均值从 595 ms 增至 2,301 ms，记录的 LLM 延迟合计约 4.14 倍。
- 相对只保留最近三条的 legacy，SRCC 总 token 是它的 **3.76 倍**；节省来自避免把 11 条旧记录全部塞进 prompt，而不是比短上下文基线更便宜。legacy 的 0 分说明短窗口丢失了目标事实，不代表极低成本的可用方案。

## 实验发现并修正了一个真实问题

修正前版本保留“最后一条实际观察”原文。首轮 24 例中：

- 单记录 12/12 全对；双记录 **0/12**、均在模型调用上限耗尽且无最终答复；总计 token 406,485、模型调用 124 次、恢复相关工具调用 256 次。
- 轨迹显示模型在一个模型轮中并行发出两条检索或多个 `get_observation`；现有图节点 `tool_step` 会顺序执行同一轮全部 pending tools，下一次模型调用前才重新投影。旧策略只留最后一条原文，把同一批更早的检索/读取结果重新遮罩为引用，模型反复重试，拿不到并排结果。

因此把投影策略改为保留**最近三条实际工具观察原文**（与旧提示词窗口相同，仍是有界窗口），其余旧观察继续遮罩并可归档取回。修改在 `apps/api/styleforge/agentic/context/state_projection.py`，新增批量结果可见性回归测试。修正前原始结果与报告保存在 `results/v1_before_fix/`，未覆盖。

这是看到首轮结果后做的修正，随后在同一 24 题复测；所以最终 24/24 是修正后的观测，而非预先注册的新测试集结果。修正前 12/24 与修正后 24/24 都保留，不能只引用后者。

最终 SRCC 臂的投影/恢复诊断：

- 72 次投影，累计输入并归档 1,140 条观察，924 条被遮罩，216 条原文保留（每次投影三条）；归档错误 0。
- 工具观察序列化字符输入 1,850,962，投影输出 339,574，字符数减少 **81.65%**。这是投影观察字段的字符量，不等同于最终 prompt token 或模型推理成本。
- 共 84 次恢复相关工具调用：`search_session_history` 48 次、成功的 `get_observation` 36 次；平均每例 3 次模型调用。没有重新调用原始档案工具。
- 表内延迟是各次 LLM 调用记录的耗时/本实验 Python 循环的墙钟耗时，不是部署服务端到端延迟；没有测费用或后台记忆任务。

## 边界

- 数据是 24 例人工构造的合成档案，不是生产用户日志或独立盲测集；答案明确存在于旧观察中，问题只考“能否按批次找到并读出三个字段”。
- 只测组件级档案恢复；没有测真实穿搭生成质量、对话多轮体验、ContextGuard 截断交互、PostgreSQL 服务端部署、并发或长期保留成本，也没有将综合成功率外推到穿搭业务。
- 单次调用没有多采样，温度 0 也不保证其他模型/版本/stochastic 服务下逐例结果一致。表内 bootstrap 仅描述这 24 对差异，不消除样本选择或复测偏差。
- 只记录 provider-reported token；未分析缓存折扣，未声称价格节省。

## 复现

在工作区根执行；需要 `.env` 中已配置的模型凭据。命令会写工作区 `artifacts/evaluation/srcc_ab_v1/`，已保存的结果副本在 `experiments/srcc_ab_v1/results/`。

```powershell
$env:PYTHONIOENCODING='utf-8'
& 'D:\anaconda\envs\style\python.exe' experiments/srcc_ab_v1/scripts/run_srcc_ab.py prepare
& 'D:\anaconda\envs\style\python.exe' experiments/srcc_ab_v1/scripts/run_srcc_ab.py run --arm legacy --start 0 --stop 24 --fresh
& 'D:\anaconda\envs\style\python.exe' experiments/srcc_ab_v1/scripts/run_srcc_ab.py run --arm full_raw --start 0 --stop 24 --fresh
& 'D:\anaconda\envs\style\python.exe' experiments/srcc_ab_v1/scripts/run_srcc_ab.py run --arm srcc --start 0 --stop 24 --fresh
& 'D:\anaconda\envs\style\python.exe' experiments/srcc_ab_v1/scripts/run_srcc_ab.py report
```

最终结果对应的本地回归：`tests/test_state_aware_context_projection.py`、`tests/test_srcc_full.py`、`tests/test_database_schema.py` 共 **31 passed**。回归只用项目 Python 的本地测试，不调用真实模型。
