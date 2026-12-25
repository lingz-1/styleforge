"""Freeze model rewrites before scoring. Only synthetic queries leave the machine."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from styleforge.core.config import Settings
from styleforge.llm.client import llm_client_from_settings
from styleforge.orchestration.semantic_router import LlmTaskRouter
from evals.runners.encode_complex_wardrobe import OUT


def main():
    (OUT / "optimized").mkdir(exist_ok=True)
    settings = Settings.from_env()

    def rewrite(q):
        try:
            router = LlmTaskRouter(llm_client_from_settings(settings, disable_thinking=True))
            r = router.route("请从我的衣橱里找出" + q)
            return dict(
                zh=q,
                lookup=r.route.extracted.get("lookup"),
                query=r.route.extracted.get("retrieval_query", ""),
                task=r.route.task_type.value,
                model=settings.deepseek_model,
                calls=r.llm_usage["logical_calls"],
            )
        except Exception as e:
            return dict(zh=q, query="", task=type(e).__name__)

    qs = [
        q["zh"]
        for q in csv.DictReader(
            Path("evals/fixtures/complex_retrieval.tsv").open(encoding="utf8"), delimiter="\t"
        )
    ]
    with (
        ThreadPoolExecutor(max_workers=4) as pool,
        (OUT / "optimized" / "rewrites.jsonl").open("x", encoding="utf8") as f,
    ):
        for entry in pool.map(rewrite, qs):
            print(json.dumps(entry, ensure_ascii=False), file=f, flush=True)


if __name__ == "__main__":
    main()
