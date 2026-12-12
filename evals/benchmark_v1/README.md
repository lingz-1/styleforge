# StyleForge Quality Benchmark v1.0

状态：36 条自然语言 Pilot 已完成结构、事实和执行状态校验，尚未完成全部真实执行、冻结 Judge 评分与人工校准，因此不能作为正式项目成绩。

## 评测目标

主评测对象是当前生产系统：语义路由、Bounded Master、多 Agent 执行、状态持久化和结果合同组成的唯一工作流。

Benchmark 回答四个问题：

1. 六类业务任务能否正确完成；
2. 输出是否满足硬约束、事实和状态要求；
3. 搭配与建议的质量是否达到冻结阈值；
4. 系统在多轮、中断、工具异常和重复运行时是否可靠。

架构对照只作为独立消融实验，不参与当前系统质量是否通过的定义。

## 唯一活动 Pilot

- Case：`formal_natural_v2/natural_pilot_manifest.json`
- Artifact：`formal_natural_v2/natural_pilot_artifacts.json`
- 数量：36 条，六类任务各 6 条；
- 交互：单轮 11、多轮 14、业务恢复 7、边界 4；
- 复杂度：简单 11、中等 12、困难 13；
- Split：全部属于 development；
- 用途：验证运行器、状态、Oracle、Judge 输入和失败归因；
- 限制：不得作为正式通过率或简历指标。

`pilot/` 中的运行器、Oracle Grader 和 Blind Judge 继续复用，但默认输入已切换到上述 36 条自然 Pilot。原 24 条构造集只用于历史构建回归，不再作为活动测评入口。

## 正式 240 条

正式分布保持：推荐 60、修改 50、风格建议 35、单品造型 35、购前兼容性 30、衣橱缺口 30。

- development：48，用于系统开发和错误定位；
- calibration_selection：48，用于 Judge 校准和阈值冻结；
- locked_test：144，唯一正式质量结论来源。

现有 `formal/` 240 条仍是程序构造版本。必须完成自然语言迁移、人工 Case 审核和 Judge 冻结后，才能执行 locked test。

## 四层成绩

报告必须依次给出：

1. `execution_completion`：运行是否完成，不代表质量通过；
2. `deterministic_oracle`：路由、硬约束、事实、状态和副作用；
3. `frozen_judge_quality`：任务专属质量评分；
4. `final_strict_task_success`：前述必要条件全部通过。

产品交付与严格质量评测采用双门槛：`Strict Task Success` 仍按冻结的 60 分和任务维度门槛计算；硬约束全部通过但质量未达严格线的结果，可在产品侧以 `degraded_usable` 明示后交付，最低内部质量分为 45。此类结果只计入 `Usable Delivery Rate` 和 `Graceful Degradation Success`，不得计入严格通过率。

只要任一 Case 仍有 `pending_judge` 或 `pending_state_observation`，最终 `strict_task_success_rate` 必须为 `null`。可以报告已知子集诊断值，但必须使用 `strict_task_success_known_subset_rate` 名称，不能将其称为总体通过率。

三套指标仅用于 `output_contract.three_outfit_metrics_applicable=true` 且要求正好三套候选的 Case。其他任务使用各自任务指标。不同任务的异质质量指标不得合并成一个总分。

## 关键规范

- `specs/quality_protocol.json`：当前质量评测唯一入口与报告门禁；
- `specs/task_taxonomy.json`：任务分布与任务专属指标；
- `specs/interaction_matrix.json`：交互结构和恢复覆盖；
- `specs/case_schema.json`：Case Schema；
- `specs/oracle_schema.json`：可执行 Oracle；
- `specs/metric_definitions.json`：指标冻结定义；
- `specs/judge_protocol.json`：Judge 校准、盲化和冻结；
- `specs/split_protocol.json`：开发、校准和锁定测试隔离；
- `specs/user_simulator_protocol.json`：受场景约束的用户模拟器。

## 执行顺序

1. 规范校验；
2. 36 条 Pilot 预检；
3. 逐条真实执行并保存原始 Trace；
4. Deterministic Oracle 评分；
5. 冻结 Blind Judge 评分；
6. 人工抽检与错误归因；
7. Pilot 门禁通过后，迁移并审核 240 条正式数据；
8. 最后执行 locked test。

规范校验：

```powershell
D:\anaconda\envs\style\python.exe evals\benchmark_v1\validate_specs.py
```

活动 Pilot 预检：

```powershell
D:\anaconda\envs\style\python.exe evals\benchmark_v1\pilot\run_pilot.py
```

只有显式增加 `--execute` 才会调用真实模型。正式测试完成前，任何 Pilot 数值都必须标记为开发阶段结果。
