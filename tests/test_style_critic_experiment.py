import pytest

from evals.runners.run_style_critic import compare, summarize, validation_states
from evals.runners.style_critic import run_pair
from styleforge.agentic.harness import DEFAULT_INSTRUCTIONS_ROOT
from styleforge.agentic.runtime.agent_runtime import AgentRuntime
from styleforge.agentic.runtime.capability_registry import CapabilityRegistry
from styleforge.llm.client import LlmUnavailable
from tests.llm.fake_llm import FakeLlm


def _draft(shoe="red"):
    return {"status": "completed", "summary": "建议", "result": {
        "status": "completed", "title": "简约", "summary": "简约风格",
        "principles": [{"title": "配色", "content": "保持低饱和度"}],
        "wardrobe_matches": [{"item_id": "dress", "name": "灰色连衣裙"}],
        "sample_outfits": [{"outfit_id": "o", "item_ids": ["dress", shoe], "reasoning": "简洁廓形"}],
    }}


def _review(ok):
    keys = ("request_relevance", "request_specificity", "outfit_coordination", "wearability", "freshness")
    return {"reviews": [{
        "candidate_index": 1, "approved": ok, "issues": [] if ok else ["鞋子过于鲜艳"],
        "feedback": "色调和谐" if ok else "换成灰色鞋", "evidence_summary": "灰色裙子与鞋组合",
        "fact_check": {"item_indices": [1, 2], "missing_required_slots": []},
        "intent_checks": [{"requirement_index": 0, "status": "supported",
                           "item_indices": [1, 2], "evidence": "灰色连衣裙"}],
        "dimension_scores": dict.fromkeys(keys, 9 if ok else 4),
    }], "preference_order": [1]}


def _pair(script, budget=5, complete=True):
    llm = FakeLlm(script)
    runtime = AgentRuntime(llm=llm, registry=CapabilityRegistry(), instructions_root=DEFAULT_INSTRUCTIONS_ROOT,
                           max_model_calls=budget)
    cards = [{"item_id": "dress", "name": "灰色连衣裙", "item_type": "dress", "color": "gray"}]
    if complete:
        cards.extend({"item_id": color, "name": color + " shoes", "item_type": "shoes", "color": color}
                     for color in ("red", "gray"))
    request = "想要低饱和度简约风格"
    state = {"request": request, "task_type": "style_advice", "extension_facts": {
        "task_type": "style_advice", "intent_summary": request,
        "candidate_item_ids": [card["item_id"] for card in cards],
        "facts": {"style_wardrobe_items": cards, "wardrobe_matches": cards,
                  "style_outfit_structurally_possible": complete},
    }}
    return run_pair(runtime, state), llm


@pytest.mark.parametrize("script,budget,status,extra", [
    ([], 1, "budget_skipped", 0),
    ([_review(True)], 5, "approved", 1),
    ([LlmUnavailable("offline")], 5, "review_unavailable", 1),
    ([{"reviews": []}], 5, "review_unavailable", 1),
    ([_review(False)], 3, "revision_budget_skipped", 1),
    ([_review(False), _draft("missing")], 5, "invalid_revision", 2),
    ([_review(False), {"status": "needs_clarification", "result": {}}], 5, "invalid_revision", 2),
    ([_review(False), {}], 5, "invalid_revision", 2),
    ([_review(False), _draft("gray"), _review(False)], 5, "revision_rejected", 3),
    ([_review(False), _draft("gray"), LlmUnavailable("offline")], 5, "recheck_unavailable", 3),
    ([_review(False), _draft("gray"), _review(True)], 5, "revised", 3),
])
def test_paired_closing(script, budget, status, extra):
    row, llm = _pair([_draft(), *script], budget)
    assert row["status"] == status
    assert row["baseline_calls"] == 1
    assert row["extra_calls"] == extra
    if status == "invalid_revision":
        assert row["revision_failure"] in {"contract_or_grounding", "malformed_envelope", "incomplete_status"}
    assert row["baseline"]["sample_outfits"][0]["item_ids"] == ["dress", "red"]
    if extra:
        assert "风格一致性审核" in llm.calls[1]["user"]
        assert "保持低饱和度" in llm.calls[1]["user"]
    if status == "revised":
        assert row["experiment"]["sample_outfits"][0]["item_ids"] == ["dress", "gray"]
    else:
        assert row["experiment"] == row["baseline"]


def test_no_complete_example_skips_critic():
    draft = _draft()
    draft["result"]["sample_outfits"] = []
    row, _ = _pair([draft], complete=False)
    assert row["status"] == "not_applicable"
    assert row["extra_calls"] == 0


@pytest.mark.parametrize("change_count", [True, False])
def test_revision_cannot_drop_or_replace_approved_examples(change_count):
    original = _draft()
    original["result"]["sample_outfits"].append({
        "outfit_id": "second", "item_ids": ["dress", "gray"], "reasoning": "低饱和度",
    })
    review = _review(False)
    review["reviews"].append({**_review(True)["reviews"][0], "candidate_index": 2})
    review["preference_order"] = [2, 1]
    revision = _draft("gray")
    if not change_count:
        revision["result"]["sample_outfits"].append({
            "outfit_id": "second", "item_ids": ["dress", "red"], "reasoning": "改动已批准搭配",
        })
    row, _ = _pair([original, review, revision])
    assert row["status"] == "invalid_revision"
    assert row["revision_failure"] == ("example_count_changed" if change_count else "approved_example_changed")
    assert row["baseline"] == row["experiment"]


def test_pilot_uses_only_validation_fixtures():
    assert set(dict(validation_states())) == {"V-S01", "V-S02", "V3-S01", "V3-S02", "V3-S03"}


def test_blind_scoring_preserves_pairing_and_rejects_partial_labels():
    record = dict(status="revised", baseline_ms=100, experiment_ms=125, extra_calls=3, identical=False,
                  baseline_calls=1, provider_attempts=4)
    rows = {"x": dict(record, a="baseline"), "y": dict(record, a="experiment")}
    good = dict(style=1, quality=5, violation=0)
    bad = dict(style=0, quality=2, violation=1)
    labels = {"x": {"A": bad, "B": good}, "y": {"A": good, "B": bad}}
    report = summarize(rows, labels)
    assert report["style_delta_pp"] == 100
    assert report["extra_calls"] == 6
    assert report["experiment"]["p95_ms"] == 125
    assert report["baseline"]["violation"] == 1
    assert report["p95_increase_pct"] == 25
    assert "style_delta_pp" not in compare(rows)
    unchanged = compare({"x": dict(record, status="approved", identical=True)})
    assert unchanged["style_delta_pp"] == 0
    assert "style" not in unchanged["baseline"]
    with pytest.raises(ValueError):
        summarize(rows, {"x": labels["x"]})
    rows["x"]["identical"] = True
    with pytest.raises(ValueError):
        summarize(rows, labels)
    rows["x"]["status"] = "failed"
    with pytest.raises(ValueError):
        summarize(rows, labels)
