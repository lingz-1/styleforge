# Benchmark v1.0 Pilot人工审核清单

当前24条Case均为`program_validated`，不是`human_approved`，也没有正式评测结果。

逐条审核以下内容：

1. 用户请求是否自然，是否存在模板化或答案泄漏；
2. `user_goal`、隐藏事实和披露条件是否一致；
3. 衣橱及外部事实是否足以支持问题和Oracle；
4. `must`与`must_not`是否可由代码或冻结Judge输入判定；
5. 无解、澄清和恢复用例是否允许多个合理表达，但不放松硬约束；
6. 三套搭配指标是否只出现在`required_candidate_count=3`的Case；
7. 当前系统是否只依据冻结业务目标和证据完成任务，不把隐藏Oracle当作输入。

审核状态必须使用：`human_approved`或`rejected`。任何修改都需要重新生成Manifest和哈希。
