# 无压缩 baseline 与当前生产压缩：配对实验结果

## 结论

在 80 条新生成的合成长上下文样本上，完整原始上下文直接送入模型和当前生产压缩链路的**九字段严格保留率都为 80/80**。配对差为 0，未观察到正确性退化，但两个臂都没有失败，因此这不能证明压缩比完整上下文“更正确”，也不能排除稀有失败；它只支持**在这个任务上没有观察到信息损失，且总 token 更低**。

主模型请求加摘要调用的**实际观察总 token**从 baseline 的 2,547,102 降到 treatment 的 1,646,770，少 900,332（**35.35%**）；逐例均值少 11,254.15，配对 bootstrap 95% CI 为 [−13,105.29, −9,504.63] token。这里的 treatment 是当前生产策略的组合：64 个中等样本走 LLM 摘要，16 个高压力样本的摘要输入过大、回退到当前 Guard 的确定性压缩。16 个高压力样本正是整体节省的较大部分。

**口径限制：**这是“上下文 → 当前压缩器 → 下一次模型回答”的单一 LLM 实验，不是穿搭多 Agent 工作流或 public582 的端到端 Strict 分数。主结果衡量的是模型从上下文中逐字保留九个关键任务字段的能力，不是版型、场合、审美或推荐的穿搭质量。不能把 80/80 写进正式穿搭成功率，也不能据此声称所有穿搭任务无退化。

## 实验设计

- **Baseline**：`PromptAssembler` 组装后的完整原始 bundle 直接送模型；不调用 `RollingContextCompactor`、`ContextGuard`、`CompactNode`，不截断、不丢字段。完整上下文在本次 80 例都成功被 provider 接受，API/解析失败 0。
- **Treatment**：相同原始 bundle → 当前 `RollingContextCompactor.compact_if_needed` → 当前 `ContextGuard.check` → 同一模型。
- **同一模型/模板**：`deepseek-chat`（按运行环境配置），答案温度 0，相同 stylist 系统提示、固定只读工具声明和答案契约。奇数案例 baseline 先答、偶数 treatment 先答，控制顺序。
- **数据**：新生成的 C101–C180，共 80 例。64 个 moderate，16 个 heavy；输入 bundle 平均 51,241.1 字符，全部超过 40,000 字符软预算（最小32,515，最大73,487）。这些是合成压力样本，不使用用户衣橱或私人对话，不是人工新标注的 Benchmark。
- **判分**：最终 JSON 的 9 字段 `task_type, request_id, planning_batch_id, plan_id, budget_cny, trip_date, must_keep_item_ids, forbidden_materials, look_ids` 与冻结真值完全一致才算严格字段成功。原始响应、token 用量、错误和逐字段 mismatch 都保存，没有根据结果删样本。
- **统计**：配对 bootstrap 20,000 次（seed 20261219），精确双侧 McNemar；预先定义非劣界 −10 个百分点。总成本包括摘要调用的实际观察 prompt+completion token、重试及最终回答；无压缩臂没有摘要调用。Judge 未参与本实验。

## 正确性与信息保留

| 人群 | n | Baseline 严格字段成功 | Treatment 严格字段成功 | 配对差 | 95% CI | 两者都过 / baseline独过 / treatment独过 / 都失败 |
|---|---:|---:|---:|---:|---|---|
| 全部 | 80 | 80/80 (100%) | 80/80 (100%) | 0 pp | [0, 0] | 80 / 0 / 0 / 0 |
| Moderate | 64 | 64/64 (100%) | 64/64 (100%) | 0 pp | [0, 0] | 64 / 0 / 0 / 0 |
| Heavy | 16 | 16/16 (100%) | 16/16 (100%) | 0 pp | [0, 0] | 16 / 0 / 0 / 0 |

两臂均 720/720 个字段值正确（80×9），McNemar 精确双侧 p=1.0。按预设规则点估计与 CI 满足 −10pp 非劣界，但因无失败事件，CI [0,0] 只反映本样本的零差异，不提供对稀有错误的统计精度，不应写“证明等效”。

## 总 token 成本

| 人群 | Baseline 总 token | Treatment 总 token | 节省 token | 相对下降 | 逐例平均节省 | 配对 bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---|
| 全部 | 2,547,102 | 1,646,770 | 900,332 | 35.35% | 11,254.15 | [−13,105.29, −9,504.63] |
| Moderate | 1,722,367 | 1,266,352 | 456,015 | 26.48% | 7,125.23 | [−7,289.35, −6,961.55] |
| Heavy | 824,735 | 380,418 | 444,317 | 53.87% | 27,769.81 | [−27,786.63, −27,751.56] |

逐例总 token 中位数：全部 baseline 27,222 → treatment 19,826；moderate 26,913 → 19,772；heavy 51,546.5 → 23,775.5。全部范围 baseline 26,000–51,607，treatment 19,534–23,808。

拆解：

- Baseline：最终回答 prompt 2,536,743 + completion 10,359 = 2,547,102；无摘要调用。
- Treatment：最终回答 prompt 787,311 + completion 10,359 = 797,670；另有上下文压缩器 LLM 摘要 prompt 799,630 + completion 49,470 = **849,100**；合计 1,646,770。摘要成本已全额计入，没有只报最终回答 token。
- 16 个 heavy 的摘要调用为 0，因此 treatment 的 380,418 全为最终回答；16 例节省全部来自当前 Guard 的确定性兜底，不是 LLM 摘要。
- 64 个 moderate 全部使用 LLM 摘要，共 128 次调用（每例 2 次），摘要自身平均 13,267.19 token/例，但仍比未压缩上下文净少 26.48%。

## 压缩行为

- 80/80 在压缩前超过软预算。
- Treatment：64 moderate `compactor_used_llm=true`，摘要成功后 `guard_status=ok`，guard 再回收字符 0；16 heavy `summary_input_too_large`，`compactor_used_llm=false`，随后当前 Guard 确定性压缩，16 例 `guard_status=over_budget`，guard 回收字符合计 686,325。所有 80 最终 `status=ok`，摘要调用失败数 0。
- 这只说明当前实现的运行分布：摘要器并非对所有长输入都有容量，在16个高压力输入上实际由确定性兜底承担压缩。本实验没有单独拆分 LLM 摘要 vs 确定性兜底的因果效应；分组是按输入长度固定定义，不是随机分配。

## 延迟（次要、非端到端）

使用客户端返回的 provider recorded latency 和调用墙钟，仅描述性报告；并发 4 线程且服务端时序会波动，没做显著性检验。

- 全部 baseline：最终回答 recorded latency 合计 73,093 ms，累计最终回答墙钟 77,701 ms。
- Treatment：最终回答 recorded latency 67,499 ms + 摘要 recorded latency 216,941 ms（两者合计 284,440 ms）；最终回答墙钟 67,500 ms + 压缩器墙钟 221,943 ms。也就是说，虽然 token 更低，但在 LLM 摘要的 moderate 样本上多了一次串行摘要等待，累计模型调用延迟约为 baseline 的 4.8 倍（268,075 vs 56,320 ms），不能宣称端到端更快。
- Heavy 的最终回答 recorded latency 16,365 vs baseline16,773 ms，压缩器墙钟合计4,556 ms；没有摘要模型等待，但其延迟比较同样只是观察值。

上述 ms 是累计调用时间，不是用户请求的端到端墙钟；没有测服饰检索、DB、Judge 或 UI 时间。

## 预注册修订与剔除的 pilot

初版在 C101 冒烟后开始跑；扩大到 13 个落盘结果时，发现答案提示中 `look_ids` 的措辞歧义：候选锁定示例是 `LOOK-CP...-A=W-CP...-LOOKA-...`，baseline 在3例填了等号左边键名，而真值要右边值；treatment 碰巧在多数这类案例填对。该差异是出题不清，**不能归功于压缩**，所以立即停止初版任务。

修订 v1.1 只澄清答案填等号右侧锁定值，不改语料、真值、模型、温度、预算、臂或统计方法；因已看初版部分结果，实验不宣称完全盲态。初版13个落盘结果全部移到 `artifacts/evaluation/no_compaction_ab_v1_pilot_ambiguous_prompt`，不纳入主结果；修订后在相同80例整体重跑。初版 pilot 仅披露：baseline字段全对6/13、treatment12/13，失败均为 look_ids，总请求 token 分别349,300和257,889。初版启动但未落盘的并发调用费用未计入正式结果。

另外，结果生成后的统计脚本首次运行有读取嵌套 `arms` 的索引错误，已修正后重新聚合；它不改变任何已保存的 API结果。冻结清单保留运行前版本；最终统计脚本哈希另记录在 `results/analysis_manifest.json`。

## 文件与复现

- 冻结设计：`experiments/no_compaction_ab_v1/protocol.md`、`freeze_manifest.json`、`freeze_manifest_v1_initial.json`。
- 数据与生成：`data/holdout_corpus.jsonl`（SHA-256 `7d8c08d42b29…`），`scripts/make_holdout_corpus.py`。
- 运行：`scripts/run_no_compaction_ab.py`；统计：`scripts/summarize_no_compaction_ab.py`。
- 结果：`results/summary.json`（聚合、CI、字段/token/延迟）、`results/per_case.csv`（逐例）、`results/cases/`（80份完整原始输出）、`results/run_metadata.json`、`results/excluded_pilot_summary.json`、`results/checksums.sha256`。
- 正式输出原始目录（git忽略）：`artifacts/evaluation/no_compaction_ab_v1`。
- 以项目解释器运行：`D:\anaconda\envs\style\python.exe experiments/no_compaction_ab_v1/scripts/summarize_no_compaction_ab.py`。重新调用模型需要 `.env` 的 DeepSeek 配置，会产生费用；不把密钥写入任何报告。

不提交本次改动前的未提交用户文件；本实验只新增自有脚本、数据和结果。
