"""Summarize the frozen run; no model calls."""

import csv
import json
import statistics
import zipfile
from pathlib import Path
from evals.runners.encode_complex_wardrobe import OUT, VISION, ITEMS

ranks = json.loads((OUT / "rankings.json").read_text("utf8"))
rows = list(csv.DictReader((OUT / "per_query.csv").open(encoding="utf-8-sig")))
methods = {
    "llm_mix": "模型改写＋中文回退，混合",
    "llm_only": "模型改写缺失计失败，混合",
    "zh_mix": "中文混合",
    "en_mix": "人工英文混合",
    "zh_vec": "中文向量",
    "zh_kw": "中文关键词",
    "en_vec": "人工英文向量",
    "en_kw": "人工英文关键词",
    "llm_vec": "模型改写＋中文回退，向量",
    "llm_kw": "模型改写＋中文回退，关键词",
}


def table(part):
    lines = [
        "| K | P@K | Recall@K | NDCG@K | Hit@K | 逐属性满足率 | 全条件满足率 | P@K 上限 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    def mean(key):
        return statistics.mean(float(row[key]) for row in part)
    for k in (5, 10, 20, 50):
        lines.append(
            "| "
            + str(k)
            + " | "
            + " | ".join(
                f"{mean(key + str(k)):.2%}"
                for key in ["P", "R", "N", "Hit", "Attr", "Strict", "Ceiling"]
            )
            + " |"
        )
    return (
        "\n".join(lines)
        + f"\n\n查询数 {len(part)}，MRR {mean('MRR'):.4f}，首位全条件满足率 {mean('Strict1'):.2%}。\n"
    )


intro = """# 单衣橱多条件检索实验

582 张原图全部通过 SHA-256 核对，重新计算 FashionCLIP 512 维图像向量。66 条人工设计查询中，59 条有参考正例，7 条无标注正例。主表逐查询宏平均，未把无正例查询加入分母。查询取自一套衣橱，覆盖面受现有属性分布限制。

## 最值得关注的结果

- 模型改写缺失时回退原句的混合检索 P@10 为 55.08%，中文直搜为 44.24%。逐查询 26 胜、25 平、8 负。配对 bootstrap 10000 次，随机种子 42，差值的 95% 分位区间为 +5.25 至 +16.78 个百分点，只描述本查询集的波动。
- 同样改写下，混合相对向量的 P@10 差值只有 +0.68 个百分点，区间为 −1.19 至 +2.54。当前实验不足以支持调整 85/15 权重。
- “鞋子不要黑色”有 57 个参考正例。模型写成 non-black shoes footwear，前十无一命中。建议用结构化排除条件过滤，保留颜色不明的独立状态，并做空结果判断。
- 7 条无标注正例的查询全部返回了候选，不能把检索返回数量当成可交付数量。所有查询明细见 rankings.json 和 per_query.csv。

## 口径与限制

1. 商品品类使用衣橱清单 item_type。参考属性来自既有 Gemini 视觉标注。颜色按主色，材质按标签，宽松包含 loose、relaxed、oversized，场景按标签成员关系。四季款匹配各季，未标注属性在肯定及否定条件中均不视为满足。不能据此验证真实性能、防水、穿着舒适度或实际跨单品搭配质量。
2. 检索输入使用原始商品目录字段和图片向量，不把视觉参考标签注入关键词字段。使用临时 PostgreSQL 表、项目 PersonalEmbeddingStore 和 WardrobeHybridRetriever.search。混合为归一化向量分 85% 与关键词分 15%。向量对照保留同一槽位范围，关键词对照使用项目关键词检索。英文对照为手写短语。
3. DeepSeek 真实路由输入为“请从我的衣橱里找出”加中文查询。58 条返回短语，7 条 ValueError，1 条 unknown。两种缺失处理均为离线实验策略。仅评估候选排序，未运行下游造型、评审、硬过滤或生成推荐。不代表上线业务成功率。
4. P@K 固定除以 K，Recall 除以本查询全部标注正例数。NDCG 使用二元相关性，Hit 表示至少命中一件。MRR 用全候选排名，未命中记零。逐属性满足率计算前 K 返回项对非品类条件的平均满足比例，全条件满足率要求品类和每个条件同时命中，按实际返回数计算，无返回记零。上限为平均 min(K,正例数)/K，未计检索器错误过滤。表格将 NDCG 按百分比展示。
5. 不能与单一品类检索的 P@10 直接比较。本实验的属性标签存在模型误差和缺失，查询由人工选择，部分查询共享候选，未做独立用户抽样。

## 三个及以上条件（含品类），模型改写＋中文回退
"""
base = [r for r in rows if r["method"] == "llm_mix"]
text = intro + "\n" + table([r for r in base if len(r["conditions"].split()) >= 3])
for m, label in methods.items():
    text += "\n## " + label + "\n\n" + table([r for r in rows if r["method"] == m])
for group in dict.fromkeys(r["group"] for r in base):
    text += (
        "\n## "
        + group
        + "组，模型改写＋中文回退\n\n"
        + table([r for r in base if r["group"] == group])
    )
text += "\n## 复核\n\n在项目根目录运行 evals.runners.check_complex_wardrobe 可从排名复核指标。重新计分时指定测试库 STYLEFORGE_TEST_DATABASE_DSN，保留 vectors.npz 与 rewrites.jsonl，运行 evals.runners.evaluate_complex_wardrobe。原始图片及模型权重不随包分发。重新请求改写需要另行保存旧文件，会产生模型费用。\n"
(OUT / "report.md").write_text(text, encoding="utf8")
with (OUT / "labels.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "category", "name", "image_sha256", "reference_attributes"])
    for x in ITEMS:
        i = x["dataset_item_id"]
        w.writerow(
            [
                i,
                x["item_type"],
                x["name"],
                x["image_sha256"],
                json.dumps(VISION[i]["attributes"], ensure_ascii=False),
            ]
        )
with zipfile.ZipFile(OUT / "experiment.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in (
        "report.md",
        "per_query.csv",
        "rankings.json",
        "summary.csv",
        "labels.csv",
        "rewrites.jsonl",
        "vectors.npz",
        "verification.txt",
    ):
        z.write(OUT / name)
    z.write("evals/fixtures/complex_retrieval.tsv")
    for p in Path("evals/runners").glob("*complex*py"):
        z.write(p)
print(text.split("## 三个")[1][:380])
