# StyleForge 36条人工校准说明

在仓库根目录运行 `D:\anaconda\envs\style\python.exe -m evals.benchmark_v1.formal.build_formal` 会重建输入文件，并将标注表和容量报告写入 `artifacts/evaluation/formal/`。标注前请确认输入版本并另存个人工作副本。

## 文件用途

- `human_calibration_36.json`：主标注者的36条分层样本，每类任务6条；开发集和校准集各18条。
- `human_calibration_36.csv`：可直接填写的简化评分表。
- `second_rater_overlap_18.json`：第二位标注者独立复标的18条样本，每类任务3条。
- `formal_artifacts.json`：标注时使用的冻结衣橱和外部证据。

36条主校准样本和18条复评样本已经使用冻结系统生成，并用 Judge v12 自动评分。人工评分必须独立完成，不得先查看 `metrics.csv`、自动评分或另一位标注者的答案。

当前可用的离线界面：

- `artifacts/evaluation/public582_v1/primary36_fashionclip.html`：主标注者填写36条。
- `artifacts/evaluation/public582_v1/overlap18_fashionclip.html`：第二位标注者独立填写18条。
- 在页面右侧逐项选择硬断言结果、质量维度和总体判断；输入会自动保存到当前浏览器。完成后点击“导出评价”，将下载的 JSON 保存好。最终统计以导出的 JSON 为准，不以浏览器进度为准。

## 主标注者任务

1. 不查看架构名称、Agent数量、内部Trace、运行时Critic分数和LLM Judge结果。
2. 根据用户请求、必要上下文、冻结证据和最终业务输出逐项检查硬断言。
3. 每条硬断言填写 `pass`、`fail` 或 `insufficient_evidence`。
4. 按该Case的 `quality_dimensions` 对每个维度打1至10分。
5. 总体判断可选：`满足要求`、`完成但一般`、`硬性失败`、`无法判断`，分别对应 `strict_pass`、`quality_weak_but_completed`、`hard_failure`、`cannot_determine`。
6. 仅在非严格通过时填写一句简短原因；不得用个人偏好补充证据中不存在的材质、舒适度或适用场景。

## 第二标注者任务

第二标注者只处理 `second_rater_overlap_18.json`，不得查看主标注者答案。两份结果用于计算硬标签一致率、Cohen's Kappa、质量分Spearman相关性和平均绝对误差。

若一致率或误差未达到冻结门槛，再从剩余开发集和校准集中追加36条困难样本；锁定测试集不得用于Judge校准。
