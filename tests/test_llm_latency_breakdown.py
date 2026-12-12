from pathlib import Path

import pytest

from styleforge.agentic.environment import Environment
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.llm.client import LlmUnavailable
from styleforge.models.agentic_contract import EnvironmentFacts
from styleforge.workflow.task_workflow import _merge_llm_usage, _semantic_route_usage
from tests.llm.fake_llm import FakeLlm


def test_runtime_timing_records_failure_without_prompt_or_credentials():
    runtime = StyleForgeHarness(llm=FakeLlm([{}, LlmUnavailable("PRIVATE_ERROR_TEXT")]),
                                environment=Environment(connection=None, wardrobe_items=[], facts=EnvironmentFacts()),
                                instructions_root=Path("apps/api/styleforge/agentic/instructions")).runtime
    with runtime.llm_scope("first"):
        runtime.llm.chat_json(system="SECRET_SYSTEM", user="SECRET_USER", json_schema={})
    with runtime.llm_scope("second"), pytest.raises(LlmUnavailable):
        runtime.llm.chat_json(system="SECRET_SYSTEM", user="SECRET_USER", json_schema={})
    usage = runtime.llm_usage
    assert [row["status"] for row in usage["call_timings"]] == ["completed", "failed"]
    assert usage["call_timings"][1]["error_type"] == "LlmUnavailable"
    assert set(usage["latency_ms_by_agent"]) == {"first", "second"}
    assert "SECRET" not in str(usage) and "PRIVATE_ERROR_TEXT" not in str(usage)


def test_foreground_merge_preserves_routing_and_harness_latencies():
    route = _semantic_route_usage({"latency_ms": 120, "provider_attempts": 1})
    merged = _merge_llm_usage([route, {"logical_calls": 2, "latency_ms": 900,
                                     "latency_ms_by_agent": {"critic_batch": 800.5, "extension_closing": 99.5},
                                     "call_timings": [{"agent": "critic_batch", "duration_ms": 800.5}]}])
    assert merged["logical_calls"] == 3 and merged["latency_ms"] == 1020
    assert merged["latency_ms_by_agent"] == {"semantic_router": 120, "critic_batch": 800.5,
                                            "extension_closing": 99.5}
    assert merged["call_timings"][0]["duration_ms"] == 800.5
