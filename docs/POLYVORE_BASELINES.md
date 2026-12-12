# Polyvore 官方离线基线

> 更新时间：2026-09-16
> 实现状态：完整 Polyvore disjoint / nondisjoint 的 Compatibility、FITB 和派生全图库 CIR 均已运行；报告、缓存、数据审计与测试已完成。

## 1. 评估边界

本评估使用 `E:\01-style-dataset\p-outfit` 中的官方文件，不调用外部 API，不修改数据集目录，所有报告和嵌入缓存只写入项目 `artifacts/evaluation/v2/`。

它只测服装基础能力：

- Compatibility：判断整套搭配是官方正例还是构造负例；
- FITB：根据其余单品，从 4 个候选中补回被挖掉的单品；
- Maryland hard negative：更难的同类候选题。

它不能证明六任务 Agent 编排、多轮对话、工具调用、记忆或 Prompt Security 的质量，也不能替代当前 Harness 质量集。

## 2. 已实现内容

核心实现：

- `evals/polyvore_benchmark.py`：官方格式 adapter、强合同、抽样、指标和三类评分器；
- `evals/runners/evaluate_polyvore_baselines.py`：多变体 runner、来源 hash、错误捕获、报告和 FashionCLIP 可续跑缓存；
- `tests/test_polyvore_benchmark.py`：小 fixture、乱序答案、脏数据、映射门禁、指标、三基线和报告测试。

基线口径：

1. Random：固定 seed 对 case/token 做 SHA-256 确定性打分；
2. Category Co-occurrence：只使用 train 正例，统计 `semantic_category + category_id` 类别对的加平滑对数共现概率；
3. FashionCLIP：复用项目本地模型和 L2 归一化图像向量，Compatibility 取跨语义类别单品对平均余弦，FITB 取候选与上下文平均余弦；不训练、不读取 valid/test 标签调模型参数。

报告包含：文件 SHA-256、源数据量、实际评估量、seed、模型修订、缓存命中、新编码数量、编码/评分耗时、ROC-AUC、冻结 valid 阈值后的 Accuracy、正负分数分布、FITB Top-1、MRR、缺失类别分桶和 95% Wilson 区间。

## 3. 官方格式与已发现的数据事实

### 3.1 disjoint

- Compatibility token 通过同 split 的 `{set_id}_{index}` 映射到 `item_id`；
- FITB 的 4 个答案经过打乱，正确项必须用原 outfit 的 `set_id + blank_position` 定位，不能假设第一项正确；
- train/valid/test 的引用 token、元数据、semantic category 和图片缺失均为 0。

### 3.2 nondisjoint

- Compatibility 和图片映射方式相同；
- FITB 发布格式把正确答案固定在第一项；
- train/valid/test 的引用 token、元数据、semantic category 和图片缺失均为 0。

### 3.3 Maryland hard negative

当前数据包只有 Compatibility/FITB token 文件，没有对应 outfit→item、元数据或图片映射。文件还包含：

- `blank_position` 与 token 后缀不一致的记录；
- 同一答案 token 重复出现的记录。

因此严格保留官方“第一答案为正确项”的发布口径，不删除、不修写题目。Random 可以完整复现；Category Co-occurrence 和 FashionCLIP 必须标记为 `unavailable`，不能伪造类别或图片结果。若后续取得与该 Maryland 版本严格对应的原始 item/image 映射，再补视觉结果。

## 4. 已运行结果

### 4.1 全量非视觉统计

报告：`artifacts/evaluation/v2/polyvore_baselines_statistical.json`（本地生成物，不提交 Git）。

| Variant | Baseline | Compatibility N | ROC-AUC | Accuracy | FITB N | Top-1 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|
| disjoint | Random | 30,290 | 0.5016 | 0.5020 | 15,145 | 0.2529 | 0.5233 |
| disjoint | Category | 30,290 | 0.5000 | 0.5000 | 15,145 | 0.2516 | 0.5221 |
| nondisjoint | Random | 20,000 | 0.5063 | 0.5031 | 10,000 | 0.2430 | 0.5156 |
| nondisjoint | Category | 20,000 | 0.5001 | 0.5002 | 10,000 | 0.2525 | 0.5236 |
| Maryland | Random | 6,081 | 0.4915 | 0.5011 | 3,076 | 0.2516 | 0.5220 |

Category 接近随机不是 runner 失效：官方 Compatibility 负例和 FITB 候选按类别位置匹配，粗/细类别共现几乎不含区分具体商品兼容性的信号。这一结果说明下一步需要视觉或学习型跨类别关系，而不是继续堆类别规则。

### 4.2 双 split 真实图片抽样三基线（历史预跑）

主报告：`artifacts/evaluation/v2/polyvore_baselines.json`。固定 seed `20260901`；每个主 split 的 valid/test 分别抽 256 条 Compatibility 和 256 条 FITB，train 抽 2,048 条 Compatibility；全量映射审计仍覆盖所有官方引用。

| Variant | Baseline | Test ROC-AUC | Test Accuracy | FITB Top-1 | FITB MRR |
|---|---|---:|---:|---:|---:|
| disjoint | Random | 0.4935 | 0.5078 | 0.2227 | 0.5033 |
| disjoint | Category | 0.5170 | 0.5039 | 0.2812 | 0.5400 |
| disjoint | FashionCLIP | **0.7514** | **0.6719** | **0.4922** | **0.6953** |
| nondisjoint | Random | 0.5259 | 0.5000 | 0.2500 | 0.5228 |
| nondisjoint | Category | 0.5565 | 0.5039 | 0.2383 | 0.5173 |
| nondisjoint | FashionCLIP | **0.7344** | **0.6680** | **0.5156** | **0.7038** |

本轮共需要 13,055 个真实图像向量：disjoint 命中既有缓存 818、增量编码 5,500；nondisjoint 增量编码 6,737。新增图片编码约 7.95~8.00 ms/张，整份报告耗时 121.05 秒。

这些 FashionCLIP 数字是固定抽样结果，不得标成完整公开 Benchmark，也不得与原论文 Type-Aware 学习模型直接横向比较。FashionCLIP 这里只是无训练的视觉相似度基线，不等价于学习到的互补性模型。

### 4.3 完整官方 CP / FITB 结果

本轮不再抽样，完整读取官方 test cases，并对引用 token、元数据、语义类别与图片执行全量审计；两套数据的缺失数均为 0。StyleForge 行使用项目现有 FashionCLIP 图像向量与无训练的跨类别平均余弦兼容度，不使用 Polyvore 标签训练模型。

| Variant | Test CP | Test FITB | Baseline | ROC-AUC | Accuracy | FITB Top-1 | FITB 95% CI | MRR |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| disjoint | 30,290 | 15,145 | Random | 0.5035 | 0.5007 | 25.35% | — | 0.5234 |
| disjoint | 30,290 | 15,145 | Category | 0.5000 | 0.5000 | 24.81% | — | 0.5184 |
| disjoint | 30,290 | 15,145 | **StyleForge-FashionCLIP** | **0.7471** | **0.6868** | **52.37%** | **51.58%–53.17%** | **0.7139** |
| nondisjoint | 20,000 | 10,000 | Random | 0.4939 | 0.4983 | 25.10% | — | 0.5209 |
| nondisjoint | 20,000 | 10,000 | Category | 0.5001 | 0.5003 | 25.45% | — | 0.5237 |
| nondisjoint | 20,000 | 10,000 | **StyleForge-FashionCLIP** | **0.7362** | **0.6783** | **50.94%** | **49.96%–51.92%** | **0.7042** |

完整 JSON：

- `artifacts/evaluation/v2/styleforge_polyvore_disjoint_full.json`
- `artifacts/evaluation/v2/styleforge_polyvore_nondisjoint_full.json`

全量图像编码使用本地 RTX 5060 Ti、FP16、batch 512 和 16 个图像读取线程；disjoint 总耗时 322.79 秒，nondisjoint 总耗时 348.48 秒。该耗时包含模型加载、缓存查询、必要的增量编码、评分和报告生成，不是线上 Agent 响应时间。

### 4.4 与公开训练型方法的同任务对照

下表只对照 Polyvore 官方 Compatibility Prediction（CP）和四选一 FITB。论文数值来自 OutfitTransformer 的公开汇总表及 CSA-Net 原论文；StyleForge 使用完整 test split，但属于零样本图像相似度方案，没有在 Polyvore 上训练，因此该表用于定位能力差距，不宣称训练设置完全一致。

| 方法 | PO-D CP AUC | PO-D FITB | PO CP AUC | PO FITB |
|---|---:|---:|---:|---:|
| SiameseNet | 0.81 | 51.80% | 0.81 | 52.90% |
| Type-Aware | 0.84 | 55.65% | 0.86 | 57.83% |
| SCE-Net | — | 53.67% | 0.91 | 59.07% |
| CSA-Net | 0.87 | 59.26% | 0.91 | 63.73% |
| OutfitTransformer（image + text） | **0.88** | **59.48%** | **0.93** | **67.10%** |
| **StyleForge-FashionCLIP（零样本）** | **0.7471** | **52.37%** | **0.7362** | **50.94%** |

结论：StyleForge 在 PO-D 的 FITB 52.37% 略高于表中 SiameseNet 的 51.80%，但低于 Type-Aware 3.28 个百分点、低于 OutfitTransformer 7.11 个百分点；CP AUC 0.7471 也低于训练型方法。PO 上的零样本结果更弱。这说明现有视觉相似度已明显优于随机选择，但尚未学到 SOTA 方法的“互补性”关系。

主要来源：

- [OutfitTransformer（WACV 2023）](https://openaccess.thecvf.com/content/WACV2023/papers/Sarkar_OutfitTransformer_Learning_Outfit_Representations_for_Fashion_Recommendation_WACV_2023_paper.pdf)
- [CSA-Net（CVPR 2020）](https://openaccess.thecvf.com/content_CVPR_2020/papers/Lin_Fashion_Outfit_Complementary_Item_Retrieval_CVPR_2020_paper.pdf)

### 4.5 派生全图库 CIR 结果

公开 Polyvore 包没有随当前数据目录提供 CSA-Net 官方 CIR gallery/query annotation。为测量大候选池检索能力，本项目从官方 FITB 派生查询：其余 outfit 单品组成 query，正确 FITB 答案为唯一 relevant item，在同 split、同语义类别的全部商品中检索，并排除 query 上下文商品。

| Variant | Query | Gallery | NDCG@10 | MRR | Recall@10 | Recall@30 | Recall@50 | Median Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| disjoint | 15,145 | 70,035 | 1.95% | 1.91% | 3.53% | 6.69% | 9.22% | 1,259 |
| nondisjoint | 10,000 | 47,854 | 2.01% | 2.00% | 3.67% | 7.43% | 10.38% | 938 |

完整 JSON：

- `artifacts/evaluation/v2/styleforge_polyvore_disjoint_cir_full.json`
- `artifacts/evaluation/v2/styleforge_polyvore_nondisjoint_cir_full.json`

这些 CIR 数字**不能**直接与论文中的 CSA-Net / OutfitTransformer Recall@K 合并排名：当前派生 gallery 的构造和候选规模已明确标记为 `published_csa_net_protocol_equivalent: false`。NDCG@10 也不是上述 Polyvore CP/FITB 论文表的统一指标，不能把来源不明的 NDCG、Recall 和 AUC 拼成一张“标准榜单”。若要形成严格 CIR 对照，下一步必须取得相同官方 annotation 与 gallery 协议。

## 5. 复现命令

定向合同测试：

```powershell
D:\anaconda\envs\style\python.exe -m pytest tests\test_polyvore_benchmark.py -q `
  --basetemp .tmp_pytest_polyvore -p no:cacheprovider
```

全量 Random + Category + Maryland 可用部分：

```powershell
D:\anaconda\envs\style\python.exe -m evals.runners.evaluate_polyvore_baselines `
  --variants disjoint,nondisjoint,maryland_polyvore_hardneg `
  --baselines random,category_cooccurrence `
  --report artifacts/evaluation/v2/polyvore_baselines_statistical.json
```

复现当前三基线抽样主报告：

```powershell
D:\anaconda\envs\style\python.exe -m evals.runners.evaluate_polyvore_baselines `
  --variants disjoint,nondisjoint,maryland_polyvore_hardneg `
  --baselines random,category_cooccurrence,fashionclip `
  --max-train-compatibility 2048 --max-compatibility 256 --max-fitb 256 `
  --embedding-batch-size 64 `
  --report artifacts/evaluation/v2/polyvore_baselines.json
```

复现完整 FashionCLIP（复用现有 SQLite 缓存）：

```powershell
D:\anaconda\envs\style\python.exe -m evals.runners.evaluate_polyvore_baselines `
  --variants disjoint,nondisjoint `
  --baselines fashionclip `
  --embedding-batch-size 512 --image-workers 16 `
  --report artifacts/evaluation/v2/polyvore_fashionclip_full.json
```

复现派生全图库 CIR：

```powershell
D:\anaconda\envs\style\python.exe -m evals.runners.evaluate_polyvore_cir `
  --variant disjoint --embedding-batch-size 512 --image-workers 16 `
  --report artifacts/evaluation/v2/styleforge_polyvore_disjoint_cir_full.json
```

## 6. 下一决策

本阶段评测已完成。若目标是提高公开基准，下一步应只做一件事：训练并消融一个面向 outfit compatibility 的轻量投影/关系模型，以完整 PO-D 的 0.7471 AUC、52.37% FITB 为固定零样本基线；若目标是产品效果，则应继续使用六任务真实用例和用户衣柜质量评估，不能用 Polyvore 单项指标替代 Agent 系统评估。当前不需要扩展 Agent、MCP 或 UI。
