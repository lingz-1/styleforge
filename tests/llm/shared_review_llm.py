"""Explicit fixture adapter for tests authored before the shared Critic wire.

Production never accepts these shorthand reviews. Protocol/security tests use
the raw FakeLlm and supply wire payloads directly. This adapter only expands
valid, scored shorthand against displayed candidate membership; it preserves
scripted scores and keeps the original review when testing a revision pair.
"""

from copy import deepcopy
import re

from tests.llm.fake_llm import FakeLlm


class SharedReviewLlm(FakeLlm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._review_cache = {}

    def chat_json(self, **kwargs):
        payload, diagnostics = super().chat_json(**kwargs)
        scores = payload.get("dimension_scores")
        if "reviews" not in kwargs["json_schema"].get("properties", {}) or not isinstance(scores, dict):
            return payload, diagnostics
        members = re.findall(r"^候选(\d+)：([^\n]*)$", kwargs["user"], re.MULTILINE)
        requirements = sorted(set(int(value) for value in re.findall(r"requirement_index=(\d+)：", kwargs["user"])))
        reviews = []
        for position, (index, membership) in enumerate(members):
            ids = membership.split(",")
            signature = tuple(sorted(ids))
            prior = self._review_cache.get(signature) if position < len(members) - 1 else None
            review = deepcopy(prior or payload)
            self._review_cache[signature] = deepcopy(review)
            review.update(candidate_index=int(index), evidence_summary="脚本验证的衣物事实",
                          fact_check={"item_ids": ids, "missing_required_slots": []},
                          intent_checks=[{"requirement_index": value, "status": "supported",
                                          "item_ids": ids, "evidence": "当前套装的脚本事实依据"}
                                         for value in requirements])
            reviews.append(review)
        return {"reviews": reviews, "preference_order": [int(index) for index, _ in members]}, diagnostics
