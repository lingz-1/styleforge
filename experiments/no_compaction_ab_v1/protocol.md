# 完整上下文与当前生产压缩：预注册配对实验

初版冻结时间：首次真实模型调用前。修订 v1.1 的原因和范围见文末“预注册修订”；只以 v1.1 的完整 80 例作为主结果。本实验不是已有人工审核的 Benchmark 成绩，也不替代正式穿搭端到端评测。

## 问题与处理

在同一个新生成的长上下文任务上，比较：

- **baseline_no_compression**：`PromptAssembler` 组装后的完整原始上下文直接交给模型，不调用 `RollingContextCompactor`、`ContextGuard`、`CompactNode`，不做截断。原始可能无法被服务端容纳的样本也保留在分母，作为该臂失败。
- **treatment_production**：同一原始 bundle 进入当前 `RollingContextCompactor`（超预算才调用摘要）→ 当前 `ContextGuard`/`CompactNode` 兜底 → 模型。

两臂使用相同系统提示、可用工具声明、最终任务和同一 `deepseek-chat`，答案温度 0。臂顺序按 case 编号奇偶交替。压缩质量由同一模型答案检验，不用压缩器自评。

## 数据与独立性

`data/holdout_corpus.jsonl` 是方法固定后新生成的 80 个合成压力样本 C101–C180（64 个中等长度、16 个高压力长上下文），不读取开发期 24 个样本、正式 public582、人工样本或用户对话。生成脚本、数据、提示和 runner 哈希在首次付费调用前冻结。数据是合成上下文，不是新的人工标注 Benchmark；结论限于此类长上下文信息保留任务。

该实验直接测“摘要/压缩→下一模型调用”的链路：不运行穿搭多 Agent 工作流、商品检索、图片编码或工具调用。因此成功率是**最终答案对任务关键字段的严格保留率**，不称作正式穿搭品质或严格穿搭成功率。

## 结果口径

- 主结果：`strict_field_success`。最终 JSON 的 task_type、request_id、planning_batch_id、plan_id、budget_cny、trip_date、must_keep_item_ids、forbidden_materials、look_ids 九个字段全部与冻结真值完全一致且输出可解析。其中 look_ids 是候选锁定示例等号右侧的 `W-CP...` 值，而不是等号左侧的 `LOOK-CP...` 键名。API/解析失败记失败。另报逐字段正确数和各 profile。
- 配对效应：treatment − baseline 的绝对成功率差、配对 bootstrap 95% CI（20,000 次，seed 20261219）及精确双侧 McNemar 检验（不一致对）。预设非劣界 −10 个百分点；若 CI 下界低于该值或样本不足，不宣称非劣，不因总体点估计相近而宣称等效。
- 成本：每例 final answer 的 prompt/completion/total tokens；treatment 总请求再加摘要调用的观察 token、重试/回退情况。baseline 没有摘要调用。分别报告全 80、64 中、16 高压力；API 失败时保留已发生 token。另报读取模型记录的 provider 延迟及墙钟，但不称其为完整服务端到端延迟。
- 次要描述：guard 状态、fallback 原因、摘要调用数、压缩前后字符数。误差/缺失原样披露；不会剔除失败样本后比较。

## 冻结文件

`freeze_manifest.json` 记录 v1.1 生成器、语料、runner、系统/任务哈希及模型配置（不含密钥）；初版清单保留为 `freeze_manifest_v1_initial.json`。正式输出写入 `artifacts/evaluation/no_compaction_ab_v1`，不覆盖其他实验。

## 预注册修订 v1.1：清除输出措辞歧义

- 初版在 C101 冒烟成功（两臂都答对且均 completed）后启动 80 例。扩大到 13 个已写盘结果时，观察到 baseline 在 3 例把候选锁定示例中的**键名** `LOOK-CP...-A/B` 填进 `look_ids`，而评分真值要求**等号右侧值** `W-CP...-LOOKA/B-...`。压缩臂碰巧答对，但这反映的是出题指令不够明确，不能归因于压缩方法。初版任务的 `look_ids` 描述只写了“按候选锁定示例 A、B 的顺序”，两种解释都可行。
- 这是任务措辞缺陷，不是模型/压缩器 bug，也不改变数据。立即停止初版后台任务（13 个落盘结果，已启动但未落盘的并发调用无法撤回；其用量不在正式统计）。将初版全部产物移出正式输出目录，单独保存在 `artifacts/evaluation/no_compaction_ab_v1_pilot_ambiguous_prompt`，**不纳入正式结果**。
- 修订仅澄清 `look_ids` 填等号右侧锁定值，不改变语料、真值、模型、温度、臂、预算或统计方法。因已查看初版部分结果，本实验不是完全盲态；修订后在相同 80 例上全部重新运行，不挑样本。初版 13 例为明确披露的方法开发/pilot，正式报告只使用 v1.1 的完整运行。
