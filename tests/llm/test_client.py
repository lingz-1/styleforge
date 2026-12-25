import json
from types import SimpleNamespace

import pytest

from styleforge.llm.client import (
    DeepSeekClient,
    LlmInvalidJson,
    LlmUnavailable,
    ToolDefinition,
    ToolUseBlock,
    llm_request_deadline,
)
from styleforge.llm.schema import CriticOutput, parse_llm_json


class _FakeToolFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, name: str, arguments: str) -> None:
        self.function = _FakeToolFunction(name, arguments)


class _FakeMessage:
    def __init__(self, content: str | None, tool_calls: list[_FakeToolCall] | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls


class _FakeChoice:
    def __init__(
        self, content: str | None, tool_calls: list[_FakeToolCall] | None = None
    ) -> None:
        self.message = _FakeMessage(content, tool_calls)


class _FakeResponse:
    def __init__(
        self, content: str | None, tool_calls: list[_FakeToolCall] | None = None
    ) -> None:
        self.choices = [_FakeChoice(content, tool_calls)]
        self.usage = SimpleNamespace(prompt_tokens=11, completion_tokens=7)


class _FakeCompletions:
    def __init__(
        self,
        responses,
        *,
        fail_response_format: bool = False,
        fail_tools: bool = False,
    ) -> None:
        self.responses = list(responses)
        self.fail_response_format = fail_response_format
        self.fail_tools = fail_tools
        self.requests: list[dict] = []

    def create(self, **kwargs) -> _FakeResponse:
        self.requests.append(kwargs)
        if self.fail_response_format and kwargs.get("response_format"):
            raise RuntimeError("response_format is not supported")
        if self.fail_tools and kwargs.get("tools"):
            raise RuntimeError("tools is not supported")
        entry = self.responses.pop(0) if self.responses else None
        if isinstance(entry, tuple):
            content, tool_calls = entry
        else:
            content, tool_calls = entry, None
        return _FakeResponse(content, tool_calls)


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        # Mirrors the openai SDK navigation client.chat.completions.create(...).
        self.chat = SimpleNamespace(completions=completions)


def _make_client(completions: _FakeCompletions, max_retries: int = 2) -> DeepSeekClient:
    def factory(*, api_key: str, base_url: str) -> _FakeChat:
        return _FakeChat(completions)

    return DeepSeekClient(api_key="test-key", max_retries=max_retries, client_factory=factory)


def test_chat_json_returns_parsed_payload() -> None:
    payload = {"decision": "accept"}
    completions = _FakeCompletions([json.dumps(payload)])
    client = _make_client(completions)

    parsed, diagnostics = client.chat_json(system="JSON", user="hi", json_schema={})

    assert parsed == payload
    assert diagnostics.retries == 0
    assert diagnostics.latency_ms >= 0
    assert diagnostics.prompt_tokens == 11
    assert diagnostics.completion_tokens == 7


def test_chat_json_applies_request_local_deadline() -> None:
    completions = _FakeCompletions([json.dumps({"decision": "accept"})])
    client = _make_client(completions)

    with llm_request_deadline(2.5):
        client.chat_json(system="JSON", user="hi", json_schema={})

    assert 0 < completions.requests[0]["timeout"] <= 2.5


def test_client_disables_nested_sdk_retries(monkeypatch) -> None:
    import openai

    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        return _FakeChat(_FakeCompletions(['{"ok": true}']))

    monkeypatch.setattr(openai, "OpenAI", factory)
    client = DeepSeekClient(api_key="test-key", max_retries=2)
    client.chat_json(system="JSON", user="hi", json_schema={})
    assert captured["max_retries"] == 0


@pytest.mark.parametrize("method", ["chat_json", "chat_tools"])
def test_parse_retry_does_not_send_after_deadline(monkeypatch, method) -> None:
    clock = [0.0]
    monkeypatch.setattr("styleforge.llm.client.time.perf_counter", lambda: clock[0])
    completions = _FakeCompletions(["invalid JSON" if method == "chat_json" else ""])
    original_create = completions.create

    def create(**kwargs):
        response = original_create(**kwargs)
        clock[0] = 2.0
        return response

    monkeypatch.setattr(completions, "create", create)
    client = _make_client(completions)
    kwargs = {"json_schema": {}} if method == "chat_json" else {"tools": []}
    with llm_request_deadline(1.0), pytest.raises(LlmUnavailable, match="deadline"):
        getattr(client, method)(system="JSON", user="hi", **kwargs)
    assert len(completions.requests) == 1


def test_chat_json_retries_on_invalid_json_then_succeeds() -> None:
    completions = _FakeCompletions(["not json", json.dumps({"decision": "accept"})])
    client = _make_client(completions, max_retries=2)

    parsed, diagnostics = client.chat_json(system="JSON", user="hi", json_schema={})

    assert parsed == {"decision": "accept"}
    assert diagnostics.retries == 1
    assert diagnostics.provider_attempts == 2
    assert diagnostics.prompt_tokens == 22
    assert diagnostics.completion_tokens == 14
    assert len(completions.requests) == 2


def test_chat_json_raises_after_all_invalid_attempts() -> None:
    completions = _FakeCompletions(["nope", "still nope", "nope"])
    client = _make_client(completions, max_retries=2)

    with pytest.raises(LlmInvalidJson) as raised:
        client.chat_json(system="JSON", user="hi", json_schema={})
    assert len(completions.requests) == 3
    assert raised.value.diagnostics.provider_attempts == 3
    assert raised.value.diagnostics.prompt_tokens == 33
    assert raised.value.diagnostics.completion_tokens == 21
    assert "JSON parsing failed" in str(raised.value)


def test_chat_json_accepts_fenced_object_without_extra_provider_call():
    completions = _FakeCompletions(['```json\n{"task_type":"outfit_modify"}\n```'])
    parsed, diagnostics = _make_client(completions).chat_json(
        system="JSON", user="hi", json_schema={},
    )
    assert parsed == {"task_type": "outfit_modify"}
    assert diagnostics.provider_attempts == 1


def test_chat_json_safely_repairs_unescaped_quotes_inside_string_value():
    completions = _FakeCompletions([
        '{"feedback":"建议突出"正式感"，但不要改变其他单品","approved":false}'
    ])

    parsed, diagnostics = _make_client(completions, max_retries=0).chat_json(
        system="JSON", user="hi", json_schema={},
    )

    assert parsed == {
        "feedback": '建议突出"正式感"，但不要改变其他单品',
        "approved": False,
    }
    assert diagnostics.provider_attempts == 1
    assert diagnostics.degraded_reason == "local_json_syntax_repair=2"


def test_chat_json_safely_repairs_missing_comma_before_complete_object_key():
    completions = _FakeCompletions([
        '{"candidate_index":1,"approved":false "feedback":"正式度不足"}'
    ])

    parsed, diagnostics = _make_client(completions, max_retries=0).chat_json(
        system="JSON", user="hi", json_schema={},
    )

    assert parsed == {
        "candidate_index": 1,
        "approved": False,
        "feedback": "正式度不足",
    }
    assert diagnostics.provider_attempts == 1
    assert diagnostics.degraded_reason == "local_json_syntax_repair=1"


def test_chat_json_safely_repairs_missing_comma_between_complete_array_values():
    completions = _FakeCompletions([
        '{"evidence_refs":["衣橱事实:bottom" "用户要求:formal"]}'
    ])

    parsed, diagnostics = _make_client(completions, max_retries=0).chat_json(
        system="JSON", user="hi", json_schema={},
    )

    assert parsed == {"evidence_refs": ["衣橱事实:bottom", "用户要求:formal"]}
    assert diagnostics.provider_attempts == 1
    assert diagnostics.degraded_reason == "local_json_syntax_repair=1"


def test_chat_json_safely_removes_duplicate_closing_delimiter():
    completions = _FakeCompletions([
        '{"reviews":[{"intent_checks":[]}]],"preference_order":[1]}'
    ])

    parsed, diagnostics = _make_client(completions, max_retries=0).chat_json(
        system="JSON", user="hi", json_schema={},
    )

    assert parsed == {
        "reviews": [{"intent_checks": []}],
        "preference_order": [1],
    }
    assert diagnostics.provider_attempts == 1
    assert diagnostics.degraded_reason == "local_json_syntax_repair=1"


@pytest.mark.parametrize("raw", ['[]', 'true', '"text"', '```json\nnot JSON\n```'])
def test_chat_json_rejects_non_objects_and_does_not_repair_invalid_content(raw):
    with pytest.raises(LlmInvalidJson):
        _make_client(_FakeCompletions([raw]), max_retries=0).chat_json(
            system="JSON", user="hi", json_schema={},
        )


def test_chat_json_falls_back_when_response_format_unsupported() -> None:
    completions = _FakeCompletions([json.dumps({"decision": "accept"})], fail_response_format=True)
    client = _make_client(completions)

    parsed, diagnostics = client.chat_json(system="JSON", user="hi", json_schema={})

    assert parsed == {"decision": "accept"}
    assert diagnostics.provider_attempts == 2
    assert diagnostics.degraded_reason
    assert completions.requests[-1].get("response_format") is None


def test_chat_json_raises_on_empty_content() -> None:
    completions = _FakeCompletions([None])
    client = _make_client(completions, max_retries=0)

    with pytest.raises(LlmUnavailable):
        client.chat_json(system="JSON", user="hi", json_schema={})


def test_client_output_passes_schema_parse() -> None:
    payload = {
        "outfit_assessment": {
            "outfit_id": "outfit_002",
            "dimension_scores": {
                "request_relevance": 9,
                "request_specificity": 8,
                "outfit_coordination": 9,
                "wearability": 8,
                "freshness": 7,
            },
            "reasoning": "ok",
            "improvements": "",
        },
        "explanation_assessment": {"grounded": True, "unsupported_claims": []},
        "alternatives": [],
        "decision": "accept",
        "failure_source": "",
        "feedback": "",
        "missing_items": [],
        "best_effort_outfit_id": "",
    }
    completions = _FakeCompletions([json.dumps(payload)])
    client = _make_client(completions)

    parsed, _ = client.chat_json(system="JSON", user="hi", json_schema={})
    model = parse_llm_json(json.dumps(parsed), CriticOutput)

    assert model.decision == "accept"


def _tool_definition(name: str = "search_web") -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description="查询实时外部信息",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )


def test_chat_tools_returns_decision_and_tool_use() -> None:
    decision = {"control": "CONTINUE"}
    tool_call = _FakeToolCall("search_web", json.dumps({"query": "北京 天气"}))
    completions = _FakeCompletions([(json.dumps(decision), [tool_call])])
    client = _make_client(completions)

    text, blocks, diagnostics = client.chat_tools(
        system="S", user="hi", tools=[_tool_definition()]
    )

    assert json.loads(text) == decision
    assert len(blocks) == 1
    assert isinstance(blocks[0], ToolUseBlock)
    assert blocks[0].name == "search_web"
    assert blocks[0].arguments == {"query": "北京 天气"}
    assert diagnostics.retries == 0
    sent = completions.requests[0]
    assert sent["tools"][0]["type"] == "function"
    assert sent["tools"][0]["function"]["name"] == "search_web"
    assert sent["tool_choice"] == "auto"


def test_chat_tools_allows_zero_tool_calls() -> None:
    decision = {"control": "CANDIDATE_READY", "candidate_id": "c1"}
    completions = _FakeCompletions([json.dumps(decision)])
    client = _make_client(completions)

    text, blocks, _ = client.chat_tools(system="S", user="hi", tools=[])

    assert json.loads(text) == decision
    assert blocks == []


def test_chat_tools_retries_when_decision_block_missing() -> None:
    # First turn: a tool call but no content (model omitted the decision block).
    tool_call = _FakeToolCall("search_web", json.dumps({"query": "x"}))
    decision = {"control": "CONTINUE"}
    completions = _FakeCompletions([(None, [tool_call]), json.dumps(decision)])
    client = _make_client(completions, max_retries=2)

    text, blocks, diagnostics = client.chat_tools(system="S", user="hi", tools=[])

    assert json.loads(text) == decision
    assert blocks == []
    assert diagnostics.retries == 1
    assert len(completions.requests) == 2


def test_chat_tools_retries_on_malformed_tool_arguments() -> None:
    decision = {"control": "CONTINUE"}
    bad = _FakeToolCall("search_web", "{not json")
    good = _FakeToolCall("search_web", json.dumps({"query": "北京 天气"}))
    completions = _FakeCompletions(
        [(json.dumps(decision), [bad]), (json.dumps(decision), [good])]
    )
    client = _make_client(completions, max_retries=2)

    text, blocks, diagnostics = client.chat_tools(system="S", user="hi", tools=[])

    assert blocks[0].name == "search_web"
    assert blocks[0].arguments == {"query": "北京 天气"}
    assert blocks[0].arg_json == json.dumps({"query": "北京 天气"})
    assert diagnostics.retries == 1


def test_chat_tools_raises_after_all_invalid_attempts() -> None:
    bad = (None, [_FakeToolCall("search_web", "{}")])  # tool call, no decision block
    completions = _FakeCompletions([bad, bad, bad])
    client = _make_client(completions, max_retries=2)

    with pytest.raises(LlmUnavailable):
        client.chat_tools(system="S", user="hi", tools=[])
    assert len(completions.requests) == 3


def test_chat_tools_strips_code_fence_from_decision_block() -> None:
    completions = _FakeCompletions(['```json\n{"control": "CONTINUE"}\n```'])
    client = _make_client(completions)

    text, blocks, _ = client.chat_tools(system="S", user="hi", tools=[])

    assert json.loads(text) == {"control": "CONTINUE"}
    assert blocks == []


def test_chat_tools_degrades_when_tools_unsupported() -> None:
    decision = {"control": "CONTINUE"}
    completions = _FakeCompletions([json.dumps(decision)], fail_tools=True)
    client = _make_client(completions)

    text, blocks, diagnostics = client.chat_tools(
        system="S", user="hi", tools=[_tool_definition()]
    )

    assert json.loads(text) == decision
    assert blocks == []
    assert diagnostics.degraded_reason
    assert diagnostics.provider_attempts == 2
    # The fallback call dropped the tools parameter.
    assert completions.requests[-1].get("tools") is None


@pytest.mark.parametrize("disabled", [False, True])
def test_workflow_thinking_override_is_per_client_and_survives_fallback(disabled):
    responses = _FakeCompletions(["{}", "{}"], fail_response_format=True, fail_tools=True)
    client = DeepSeekClient(api_key="test", disable_thinking=disabled,
                            client_factory=lambda **kw: _FakeChat(responses))
    client._request_chat("system", "text", 0)
    client._request_tools("system", "text", [SimpleNamespace(to_openai_dict=lambda: {})], "auto", 0)
    assert len(responses.requests) == 4
    for request in responses.requests:
        if disabled:
            assert request["extra_body"] == {"thinking": {"type": "disabled"}}
        else:
            assert "extra_body" not in request


def test_workflow_thinking_switch_does_not_change_judge(monkeypatch):
    from styleforge.llm.client import workflow_client_from_settings, llm_client_from_settings

    settings = SimpleNamespace(deepseek_api_key="test", deepseek_model="test",
                               deepseek_timeout=10, deepseek_max_retries=0,
                               deepseek_base_url="https://example.invalid")
    monkeypatch.setenv("STYLEFORGE_WORKFLOW_DISABLE_THINKING", "1")
    assert workflow_client_from_settings(settings)._generation_options == {
        "extra_body": {"thinking": {"type": "disabled"}}
    }
    assert llm_client_from_settings(settings)._generation_options == {}
    monkeypatch.delenv("STYLEFORGE_WORKFLOW_DISABLE_THINKING")
    assert workflow_client_from_settings(settings)._generation_options == {}
