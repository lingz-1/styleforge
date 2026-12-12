# StyleForge 36条人工校准说明

## 文件用途

- `human_calibration_36.json`：主标注者的36条分层样本，每类任务6条；开发集和校准集各18条。
- `human_calibration_36.csv`：可直接填写的简化评分表。
- `second_rater_overlap_18.json`：第二位标注者独立复标的18条样本，每类任务3条。
- `formal_artifacts.json`：标注时使用的冻结衣橱和外部证据。

当前 `system_output` 为 `null`，表示只完成了测试用例构造。选中的36条完成真实执行后，必须把规范化业务输出写入该字段，再开始人工评分。

## 主标注者任务

1. 不查看架构名称、Agent数量、内部Trace、运行时Critic分数和LLM Judge结果。
2. 根据用户请求、必要上下文、冻结证据和最终业务输出逐项检查硬断言。
3. 每条硬断言填写 `pass`、`fail` 或 `insufficient_evidence`。
4. 按该Case的 `quality_dimensions` 对每个维度打1至10分。
5. 总体标签只能填写：`strict_pass`、`quality_weak_but_completed`、`hard_failure`、`cannot_determine`。
6. 仅在非严格通过时填写一句简短原因；不得用个人偏好补充证据中不存在的材质、舒适度或适用场景。

## 第二标注者任务

第二标注者只处理 `second_rater_overlap_18.json`，不得查看主标注者答案。两份结果用于计算硬标签一致率、Cohen's Kappa、质量分Spearman相关性和平均绝对误差。

若一致率或误差未达到冻结门槛，再从剩余开发集和校准集中追加36条困难样本；锁定测试集不得用于Judge校准。
