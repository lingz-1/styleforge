"""Offline checks for the reporting boundaries of the v25 memory evaluation."""

from __future__ import annotations

import json

from evals.runners.evaluate_memory_v25 import load_cases, run_case, summarize


def test_script_replay_has_no_provider_or_database_metrics() -> None:
    cases = load_cases()
    assert {"ownership", "privacy", "question", "temporary", "rewrite", "combination"} <= {
        case["group"] for case in cases
    }
    rows = [run_case(case) for case in cases]
    summary = summarize(rows, live=False)
    assert summary["failed_ids"] == []
    assert summary["actual_llm"] is None
    assert summary["retrieval"] is None
    assert summary["false_writes"] == 0
    assert summary["blocked_positives"] == 0


def test_provider_error_is_not_an_abstention_and_cannot_expose_exception_text() -> None:
    class BrokenClient:
        def chat_json(self, **kwargs):
            raise TimeoutError("private provider diagnostics")

    cases = load_cases()
    prompt = next(item for item in cases if item["group"] == "rewrite")
    abstain = {**prompt, "expected": [], "probes": []}
    blocked = next(item for item in cases if item["group"] == "privacy")
    rows = [run_case(case, client=BrokenClient()) for case in (abstain, blocked)]
    summary = summarize(rows, live=True)
    assert rows[0]["error"] == "TimeoutError"
    assert rows[1]["status"] == "rule_blocked"
    assert summary["actual_llm"]["calls"] == 1
    assert summary["actual_llm"]["success_rate"] == 0
    assert summary["valid_negatives"] == 1
    assert summary["all_checks_passed"] == 1
    assert "private provider diagnostics" not in json.dumps(rows)


def test_invalid_response_and_a_valid_empty_array_are_distinct() -> None:
    class EmptyClient:
        def __init__(self, payload):
            self.payload = payload

        def chat_json(self, **kwargs):
            return self.payload, None

    case = next(item for item in load_cases() if item["group"] == "basic")
    malformed = run_case(case, client=EmptyClient({}))
    empty = run_case(case, client=EmptyClient({"evidence": []}))
    summary = summarize([malformed, empty], live=True)
    assert malformed["status"] == "invalid_response"
    assert empty["status"] == "success"
    assert summary["actual_llm"]["success_rate"] == 0.5
    assert summary["extraction"]["fn"] == 2
    assert not empty["pass"]


def test_wrong_commodity_or_missing_scope_never_counts_as_exact() -> None:
    class WrongClient:
        def chat_json(self, **kwargs):
            return {"evidence": [
                {"dimension": "garment", "attribute": "category", "value": "阔腿裤",
                 "scope": {"conditions": {"color": "黄色"}}},
            ]}, None

    case = next(item for item in load_cases() if item["id"] == "combination-1")
    row = run_case(case, client=WrongClient())
    assert row["status"] == "success"
    assert row["actual"] == []
    assert row["extraction"]["fn"] == 3
    assert not row["pass"]


def test_no_recall_credit_for_an_absent_profile() -> None:
    row = run_case(next(item for item in load_cases() if item["group"] == "basic"))
    row["probes"] = [
        {"expected": [], "actual": [], "has_profile": False, "correct_profile": False,
         "tp": 0, "fp": 0, "fn": 0, "exact": True},
        {"expected": [], "actual": [1], "has_profile": True, "correct_profile": True,
         "tp": 0, "fp": 1, "fn": 0, "exact": False},
    ]
    summary = summarize([row], live=False)
    assert summary["negative_probes_with_correct_profile"] == 1
    assert summary["false_recall_rate"] == 1


def test_holdout_is_disjoint_and_includes_nonfashion_model_abstentions() -> None:
    from evals.runners.evaluate_memory_v25 import CASES

    holdout = load_cases(CASES.with_name("memory_v25_holdout.json"))
    assert not {case["request"] for case in load_cases()}.intersection(c["request"] for c in holdout)
    rows = [run_case(case) for case in holdout]
    assert all(row["pass"] for row in rows)
    assert any(row["group"] == "nonfashion" and row["status"] == "success" for row in rows)
    assert all(row["status"] == "rule_blocked" for row in rows if row["group"] == "privacy")


def test_reverse_binding_and_forward_binding_produce_one_identical_claim() -> None:
    from styleforge.services.memory_extractor import extract_language_evidence

    class BidirectionalClient:
        def chat_json(self, **kwargs):
            return {"evidence": [
                {"dimension": "garment", "attribute": "category", "value": "外套",
                 "scope": {"conditions": {"material": "亚麻"}}},
                {"dimension": "garment", "attribute": "material", "value": "亚麻",
                 "scope": {"conditions": {"category": "外套"}}},
                {"dimension": "garment", "attribute": "material", "value": "亚麻"},
                {"dimension": "garment", "attribute": "color", "value": "蓝色",
                 "scope": {"conditions": {"category": "外套"}}},
            ]}, None

    claims = extract_language_evidence(BidirectionalClient(), "我喜欢亚麻外套和蓝色短裤")
    assert len(claims) == 1
    assert claims[0]["value"] == "外套"
    assert claims[0]["scope"]["conditions"] == {"material": "亚麻"}


def test_habitual_choices_and_qualified_rejections_preserve_boundaries() -> None:
    from styleforge.services.memory_extractor import extract_language_evidence

    class Proposals:
        def __init__(self, *claims):
            self.claims = claims
            self.calls = 0

        def chat_json(self, **kwargs):
            self.calls += 1
            return {"evidence": list(self.claims)}, None

    category = {"dimension": "garment", "attribute": "category"}
    pair = Proposals({**category, "value": "外套"}, {**category, "value": "短裙"})
    rows = extract_language_evidence(pair, "春季我总是外套配短裙")
    assert [r["value"] for r in rows] == ["外套", "短裙"]
    assert all(r["scope"]["seasons"] == ["spring"] for r in rows)
    assert all(not r["scope"]["conditions"] for r in rows)
    style = {"dimension": "style", "attribute": "style"}
    rows = extract_language_evidence(
        Proposals({**style, "value": "休闲"}, {**style, "value": "法式"}),
        "通勤走休闲，约会走法式",
    )
    assert [r["scope"]["occasions"] for r in rows] == [["通勤"], ["约会"]]
    choice = Proposals({
        "dimension": "garment", "attribute": "color", "value": "白色",
        "scope": {"conditions": {"category": "衬衫"}},
    })
    rows = extract_language_evidence(choice, "如果穿衬衫，我一定选白色")
    assert rows[0]["scope"]["conditions"] == {"category": "衬衫"}
    assert rows[0]["value"] == "白色"
    for prompt in ("如果穿衬衫，我一定选白色吗", "如果穿衬衫，我一定选白色？", "今天如果穿衬衫，我一定选白色"):
        assert extract_language_evidence(choice, prompt) == []
    assert choice.calls == 1
    reject = Proposals(
        {**category, "value": "高跟鞋", "polarity": "negative"},
        {"dimension": "garment", "attribute": "material", "value": "亚麻", "polarity": "negative"},
    )
    rows = extract_language_evidence(reject, "别给我推荐高跟鞋，亚麻穿着不舒服")
    assert [r["value"] for r in rows] == ["高跟鞋", "亚麻"]
    assert extract_language_evidence(reject, "今天别给我推荐高跟鞋") == []
    assert reject.calls == 1
