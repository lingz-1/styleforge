# 统一公共测试衣柜

## 范围与数据来源

六类任务统一使用 `real_public`，不再按任务选择不同小衣柜。先从源训练数据固定抽取 600 件候选，全部通过真实多模态 API 解析，再统一清理不能可靠对应目标商品的数据；最终共享库存以发布清单为准，不是将全部商品图片逐一发送 API。

- 只读数据根：`E:\01-style-dataset\p-outfit`。
- 原商品 metadata：251,008 条；训练集独特单品：204,679 件。
- 分层依据：源品类、通用款式子类和稳定哈希排序，不读取套装答案、任务得分或模型评价。
- 保留历史请求引用的 39 件单品作为锚点/当前搭配上下文，不注入“适合某测试任务”的标签。
- 原始候选清单：`evals/fixtures/public_wardrobe_candidates.json`；每张图片记录 SHA-256。
- 发布后的公共清单：`evals/fixtures/public_wardrobe.json`，记录所有剔除理由、候选清单与视觉缓存哈希。

| 类别 | 初始候选配额（发布后以清单为准） |
|---|---:|
| 上衣 | 120 |
| 下装 | 100 |
| 连身装 | 80 |
| 鞋履 | 90 |
| 外套 | 80 |
| 包袋 | 50 |
| 配饰 | 80 |

测试之间隔离用户会话、记忆和结果状态，但衣柜成员完全相同。检索按任务返回候选单品不等于另建衣柜。

## 多模态补充与证据来源

使用项目已配置的 `STYLEFORGE_VISION_*` 设置。本次模型是 `gemini-2.5-flash`，通过现有 `tools/gemini_proxy.py` 提供的兼容端点调用。模型、密钥和项目配置不写入此文档或测试用例。

全部 600 张候选图片都需要真实 API 分析。候选商品中有 335 件描述为空，保留原始值，不用规则或套装标题补写。识别时提供商品名称、源类型和源描述作为不可信的目标定位数据，要求只描述目标商品，避免模特图中其他衣物抢占识别目标；源描述不等于视觉证据。视觉结果保存为结构化属性和独立的 `visual_description`，经同一投影进入数据库衣柜、Agent 单品快照、检索事实、基线与独立裁判。高置信度可见属性用于补充颜色、纹样、轮廓、领口、袖长和可见结构。

视觉描述明确标记“图像推断，非功能保证”。图片不能证明防水、久站舒适、篮球训练安全等功能；不把这些视觉猜测提升为确定性功能证据。

在搭配评测之前，统一排除置信度低于 0.70、非可搭配产品/目标不可见、源品类与视觉槽位冲突的候选，保留完整审计，不自动覆盖原标签。该数据质量规则对所有任务和基线相同，不读取生成结果或裁判分数。API 失败或旧版本解析不得被当成坏数据剔除，必须先补齐；若剔除影响历史请求引用的锚点则停止发布并要求图片复核，不悄悄换锚点。至少保留 500 件并覆盖七类槽位才能发布。

缓存位置：`artifacts/evaluation/public/public_wardrobe_vision.json`。

品类冲突先区分商品错误与分类口径差异。运动文胸的 `activewear_bra` 与源 `top` 按相同可穿戴上身角色处理，不推广到普通内衣或其他类别。对全部高置信度外搭冲突进行直接图像复核，确认斗篷、开衫、夹克的外层角色；复核单独记录为 `assistant_direct_image_inspection`，绑定图片、商品上下文、模型、提示词及完整原属性，不属于人工盲评。保留原 API 品类和置信度，不伪造模型识别准确率；未确认或过期的复核不得通过发布检查。复核记录位于 `evals/fixtures/public_wardrobe_image_reviews.json`。

已有代理透传 Gemini 截断状态和真实 token 统计；输出截断时最多增加预算补测两次。只补失败项，不改变成功结果；新结果记录实际预算与补测次数，不能用截断 JSON 或估算 token 冒充完整结果。

就绪审计：`artifacts/evaluation/public/public_wardrobe_readiness.json`。

完成条件：所有清单单品都有成功解析，图片哈希、模型与提示词版本一致，并有可用的非空视觉描述。低置信度、缺失与失败必须明确记录，不能拿部分覆盖数据启动正式 V4 评测。

## 执行与恢复

在工作区 PowerShell 中执行：

```powershell
# Check source images and configured model without calling the provider.
& 'D:\anaconda\envs\style\python.exe' -m evals.runners.enrich_public_wardrobe --dry-run

# Analyze missing/failed images; reuse current successful checkpoints.
& 'D:\anaconda\envs\style\python.exe' -m evals.runners.enrich_public_wardrobe --workers 2 --min-interval 2

# Candidate analysis must use its immutable manifest after publication.
& 'D:\anaconda\envs\style\python.exe' -m evals.runners.enrich_public_wardrobe --wardrobe evals/fixtures/public_wardrobe_candidates.json --workers 2 --min-interval 2

# Only after every candidate has current completed API analysis.
& 'D:\anaconda\envs\style\python.exe' -m evals.runners.curate_public_wardrobe
```

本地代理未运行时，使用项目现有代理启动方式；本机回环请求绕过系统 HTTP 代理。429 使用共享退避，连续供应商失败达到阈值会停止新任务并保留断点。并发队列只安排有限待执行任务，不一次性排队 600 个请求。不要使用 `--force` 重新请求已成功数据；不要改写或移动外部数据集。

所有缓存、报告、SQLite 与向量文件保存在工作区。分析失败时 CLI 返回非零退出码，并生成未就绪报告。

## V4 与验证范围

`evals/cases/system_quality_public_v4.json` 保留 120 条原任务的主体，全部指向同一衣柜；仅迁移依赖旧稀疏库存的请求或缺品断言，变更逐条列在 `migration.changes` 中。默认三套、70 分质量门槛和六类路由不降低。

历史 validation/holdout 分组只用于追踪原用例来源。它们已参与开发，不是新的独立 holdout。V3 的冻结报告不改写，不能把 V3 小衣柜结果与 V4 公共衣柜结果直接当作单变量实验。

正式运行前先验证预先指定的六条流程样例，不依据输出好坏挑选或反复刷分：

```powershell
& 'D:\anaconda\envs\style\python.exe' -m evals.runners.evaluate_wardrobe_quality --mode configured --variant B3 --batch-recommendation --cases evals/cases/system_quality_public_v4.json --case V-R02 --case V-I01 --case V3-M02 --case V-S01 --case V-C01 --case V-G01 --fashionclip-cache artifacts/evaluation/public/public_wardrobe_fashionclip.sqlite3 --report artifacts/evaluation/public/public_wardrobe_six_task_smoke_20261003.json
```

这六条仅验证链路可执行，不能代表整体质量改善。正式 B2/B3 对照需要冻结同一清单、视觉缓存、请求、裁判设置和代码版本，保留失败与低分，以 Top-1 搭配质量为主并单列效率。

大衣柜可行性检查先过滤单品约束，再按特征掩码动态计数，数量达到目标即停止。该检查只审计结构/显式证据容量，不代替 LLM 语义解析或美学评审，也不把“可行”解释为搭配质量已达标。

## 本阶段真实结果

600 张候选全部完成真实 Gemini API 分析，统一 QA 后发布 582 件，全部有可用视觉描述。六类真实 DeepSeek 流程都完成且结构通过，但原 70 分独立质量门槛仅 1/6 通过；平均生成 6.19s、2.33 次 LLM 调用。数据修复完成不等于质量目标完成。详见 `artifacts/evaluation/public/PUBLIC_WARDROBE_DATA_REPAIR_2026-10-03.md`；首跑网络失败报告与联网重试低分报告均保留。
