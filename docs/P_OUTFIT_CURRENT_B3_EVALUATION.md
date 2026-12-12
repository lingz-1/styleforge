# 当前 B3 的 P-Outfit 同口径评测

评测日期：2026-11-09

## 结论

当前 B3 在冻结的 100 组 P-Outfit 用例上，使用历史
`2026.08.14-poutfit-judge-v1` 重新评价 Top-1 后：

| 指标 | 历史 image 组 | 当前 B3 | 差值 |
|---|---:|---:|---:|
| 通过率（阈值 60） | 65% | **75%** | **+10 个百分点** |
| Judge 均分 | 63.09 | **69.42** | 报告均值 +6.33 |
| 同 Case 配对均分 | 63.42 | **69.42** | **+6.00** |

配对分数覆盖 98 例；另外 2 例被当前系统提前判为不可行，按失败计入通过率，
没有从通过率分母中剔除。配对均分差的 95% CI 为 `[4.02, 7.97]`，
paired t-test `p < 0.001`，Cohen's `d = 0.61`。通过率配对矩阵为：

- 两组都通过：58；
- 历史失败、当前通过：17；
- 历史通过、当前失败：7；
- 两组都失败：18。

通过率的精确 McNemar `p = 0.0639`，因此可表述为提升 10 个百分点，
但不能声称通过率提升已经达到 0.05 统计显著性。

## 冻结协议

- 请求：原 `evals/cases/p_outfit.json` 的同一 100 个已审核请求；
- 衣橱：同一批 P-Outfit 数据的 570 件去重服饰并集；
- 检索：FashionCLIP 真实图像向量；
- 生成：当前 B3 bounded multi-Agent 工作流，当前上下文策略；
- 硬约束：所有返回单品必须来自衣橱，且包含
  `top + bottom + footwear` 或 `one_piece + footwear`；
- 通过阈值：历史 Judge Top-1 总分不低于 60；
- 对照：历史报告的 image 组；
- 生成阶段未注入后续视觉属性描述，避免额外信息造成不必要的口径变化。

协议文件：`evals/cases/p_outfit_current_v2.json`。

## 本轮修复

Pilot 中发现语义路由器会把逗号分隔的整体描述词错误绑定到具体槽位：
例如把“放松、长款、灰色，以连衣裙为主体”解析成“连衣裙必须同时为长款和灰色”，
从而在衣橱存在可用连衣裙时仍提前返回不可行。

修复后，只有原话片段同时包含衣物类别锚点时，颜色、材质或长度才会成为硬商品过滤，
例如“灰色连衣裙”可以约束 `one_piece`；孤立的“灰色”“长款”只保留为检索或适配信号。
对应失败例从 `infeasible` 恢复为 `completed`，历史 Judge 得分 65。

## 两套 Judge 结果的使用边界

当前 `2026.10.17` Judge 对同一 100 例给出 85% 通过率、Top-1 均分 69.70，
但它修正了未知信息、单套展示和商品证据的评分规则，不能与历史 65% 直接作纯系统对比。

因此：

- 简历主结果使用历史 v1 Judge 的 **65% → 75%、配对均分 +6.00**；
- 当前 Judge 的 85% 只作为新版评测协议内部结果，不写成相对历史的提升。

## 推荐简历表述

> 在冻结的 100 组 P-Outfit 同例评测中，基于同一历史独立 Judge，
> 将 Top-1 搭配通过率由 65% 提升至 75%，配对均分提升 6.00 分
>（paired t-test p<0.001，Cohen's d=0.61）。

## 产物

- 当前协议：`evals/cases/p_outfit_current_v2.json`
- 当前 Judge 完整汇总：`artifacts/evaluation/p_outfit_current_b3_full100_summary.json`
- 历史 v1 Judge 同口径重评：`artifacts/evaluation/p_outfit_current_b3_full100_legacy_judge.json`
- 旧 image/order 报告：`artifacts/evaluation/p_outfit.json`
