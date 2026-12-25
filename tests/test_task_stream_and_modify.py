"""Regression checks for the user-facing stream and modification shortlist."""
import asyncio
import json

from styleforge.agentic.modify_comparison import rank_replacements
from styleforge.common.task_events import answer_pieces, progress, stream_task
from styleforge.models.agentic_contract import ItemSnapshot


def test_modify_compares_replacements_without_touching_other_slots():
    def coat(key, text):
        return ItemSnapshot(item_id=key, item_type="outwear", description=text)

    old = coat("old", "heavyweight")
    heavy = coat("thick", "heavyweight")
    light = coat("thin", "lightweight")
    shoes = ItemSnapshot(item_id="shoes", item_type="shoes")
    original = [old, shoes]
    choices = [heavy, shoes, light]
    assert rank_replacements(choices, original, ["outerwear"], "换轻一点的", []) == [light, shoes, heavy]
    assert choices == [heavy, shoes, light]
    assert rank_replacements(choices, original, [], "换轻一点的", []) == choices


def test_requested_shoe_evidence_is_not_supplied_by_fixed_coat():
    coat = ItemSnapshot(item_id="coat", item_type="outwear", features=["waterproof"])
    old = ItemSnapshot(item_id="old", item_type="shoes")
    other = ItemSnapshot(item_id="unknown", item_type="shoes")
    rain = ItemSnapshot(item_id="rain", item_type="shoes", description="waterproof")
    goals = [dict(slot="footwear", source_text="防水", goal="防水", priority="required",
                  evidence_basis="product_verification", verification_terms=["waterproof"])]
    result = rank_replacements([other, rain], [coat, old], ["footwear"], "换防水鞋", goals)
    assert result == [rain, other]
    cushioned = ItemSnapshot(item_id="soft", item_type="shoes", description="padded insole")
    assert rank_replacements([cushioned, rain], [coat, old], ["footwear"],
                             "下雨，还得站很久", [])[0] == rain


def test_lighter_coat_should_not_lose_existing_warmth():
    def coat(key, description):
        return ItemSnapshot(item_id=key, item_type="outwear", description=description)

    old = coat("old", "heavyweight wool")
    thin = coat("thin", "lightweight linen")
    warm = coat("warm", "lightweight wool")
    items = rank_replacements([thin, warm], [old], ["outerwear"], "降温了，换轻一点的", [])
    assert items == [warm, thin]


def test_standing_and_draped_outerwear_are_soft_ranking_signals():
    def item(key, kind="shoes"):
        return ItemSnapshot(item_id=key, item_type=kind, name=key)

    heels, flats = item("4 inch heel"), item("padded insole")
    assert rank_replacements([heels, flats], [item("old")], ["footwear"], "要站很久", []) == [flats, heels]
    stiff, soft = item("blazer", "outwear"), item("draped cape", "outwear")
    assert rank_replacements([stiff, soft], [item("old", "outwear")], ["outerwear"],
                             "别这么有棱角", []) == [soft, stiff]


def test_matching_color_is_not_evidence_of_lighter_outerwear():
    fixed = [
        ItemSnapshot(item_id=kind, item_type=kind, color=color)
        for kind, color in [("top", "cream"), ("skirt", "gray"), ("shoes", "black")]
    ]
    old = ItemSnapshot(item_id="old", item_type="outwear", name="trench coat")
    first = ItemSnapshot(item_id="first", item_type="outwear", color="olive")
    matching = ItemSnapshot(item_id="matching", item_type="outwear", color="gray")
    lined = ItemSnapshot(item_id="lined", item_type="outwear", visual_description="内衬毛皮")
    ranked = rank_replacements([lined, first, matching], [old, *fixed], ["outerwear"], "换轻一点的", [])
    assert ranked == [first, matching, lined]


def test_stream_only_emits_final_answer_and_public_stages(monkeypatch):
    monkeypatch.delenv("STYLEFORGE_CONTEXT_TOKENIZER", raising=False)
    answer = "保留外套 👟\n换鞋。"
    assert "".join(answer_pieces(answer)) == answer
    calls = []

    def execute(payload):
        calls.append(payload)
        progress("stylist")
        progress("private_draft")
        return {"result": {"message": answer}}

    async def collect():
        return [frame async for frame in stream_task(execute, "one")]

    frames = asyncio.run(collect())
    assert calls == ["one"]
    assert any("正在选择搭配" in frame for frame in frames)
    assert all("private_draft" not in frame for frame in frames)
    assert "event: result" in frames[-1]
    pieces = [json.loads(frame.split("data: ", 1)[1]) for frame in frames if "event: delta" in frame]
    assert "".join(pieces) == answer


def test_stream_hides_internal_failures():
    def fail(_):
        raise ValueError("private prompt")

    async def collect():
        return [frame async for frame in stream_task(fail, None)]

    frames = asyncio.run(collect())
    assert "event: error" in frames[-1]
    assert "private prompt" not in "".join(frames)



def test_native_stream_checks_each_chunk_and_skips_replay():
    calls = []

    async def provider(message):
        calls.append(message)
        yield "保留外套"
        yield '{"tool_calls":"private"}'

    def execute(fresh):
        if fresh:
            progress("save")
        return {"result": {"message": "保留外套，换鞋。"}}

    async def collect(fresh):
        return [json.loads(frame.split("data: ", 1)[1])
                async for frame in stream_task(execute, fresh, provider)
                if "event: delta" in frame]

    chunks = asyncio.run(collect(True))
    assert chunks[0] == "保留外套"
    assert "".join(chunks) == "".join(asyncio.run(collect(False))) == "保留外套，换鞋。"
    assert calls == ["保留外套，换鞋。"]


def test_native_disconnect_only_completes_missing_suffix():
    from styleforge.common.task_events import approved_deltas

    async def provider(message):
        yield "👟 "
        raise TimeoutError("private")

    async def collect():
        return [piece async for piece in approved_deltas("👟 换鞋", provider)]

    assert "".join(asyncio.run(collect())) == "👟 换鞋"


def test_native_sdk_filters_reasoning_and_tool_calls(monkeypatch):
    import httpx
    import openai
    from styleforge.llm.client import DeepSeekClient

    def handle(request):
        body = json.loads(request.content)
        assert body["stream"] is True
        assert body["messages"][-1]["content"] == "换鞋"
        deltas = [{"reasoning_content": "private"}, {"tool_calls": []}, {"content": "换鞋"}]
        frames = ["data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]})
                  for delta in deltas]
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text="\n\n".join([*frames, "data: [DONE]", ""]))

    original = openai.AsyncOpenAI
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kw: original(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)), **kw))

    async def collect():
        client = DeepSeekClient(api_key="test")
        return [piece async for piece in client.stream_approved("换鞋")]

    assert asyncio.run(collect()) == ["换鞋"]


def test_filtered_modify_has_no_ghost_changes():
    from styleforge.services.outfit_delivery import finalize_task_result

    result = dict(status="completed", alternatives=[{"item_ids": ["shoe"]}],
                  added_item_ids=["shoe"], replaced_item_ids=["old"],
                  delivery_status="degraded_usable", usable_alternative_count=1)
    public = finalize_task_result("outfit_modify", result)
    assert public["status"] == "infeasible"
    assert public["added_item_ids"] == public["replaced_item_ids"] == []
    assert "delivery_status" not in public and public["usable_alternative_count"] == 0
    assert finalize_task_result("outfit_modify", public) == public


def test_shortlist_requires_joint_evidence_on_one_replacement():
    from styleforge.agentic.modify_comparison import evidence_shortlist

    def shoe(key, text):
        return ItemSnapshot(item_id=key, item_type="shoes", description=text)

    weak = shoe("weak", "support")
    strong = shoe("strong", "cushioning and arch support")
    rain = shoe("rain", "waterproof")
    both = shoe("both", "waterproof with cushioning and arch support")
    coat = ItemSnapshot(item_id="coat", item_type="outwear", description="waterproof")
    goals = [
        dict(slot="footwear", source_text="站很久", goal="长时间站立", capability="comfort",
             priority="required", evidence_basis="product_verification"),
        dict(slot="footwear", source_text="防水鞋", goal="防水", priority="required",
             evidence_basis="product_verification", verification_terms=["waterproof"]),
    ]
    choices = [weak, coat, strong, rain]
    assert evidence_shortlist(choices, ["footwear"], goals[:1]) == [coat, strong]
    assert evidence_shortlist(choices, ["footwear"], goals) == choices
    assert evidence_shortlist(choices + [both], ["footwear"], goals) == [coat, both]
    assert evidence_shortlist(choices, ["footwear", "outerwear"], goals) == choices


def test_recovery_and_stream_exclude_private_workflow_state():
    from styleforge.common.task_events import public_recovery
    payload = dict(run_id="1", result={"message": "已换鞋"}, agentic_outcome={"draft": "private"},
                   diagnostics={"tool_arguments": "private"}, trace=["private"], context_pack={"private": 1})

    async def collect():
        return [frame async for frame in stream_task(lambda _: payload, None)]

    frames = asyncio.run(collect())
    terminal = json.loads(frames[-1].split("data: ", 1)[1])
    recovered = public_recovery(dict(payload, idempotency_key="k", response=payload))
    assert "private" not in "".join(frames) and "private" not in str(recovered)
    assert terminal == recovered["response"] == {"run_id": "1", "result": {"message": "已换鞋"}}
    assert recovered["idempotency_key"] == "k"


def test_native_deltas_arrive_before_provider_finishes():
    async def run():
        release = asyncio.Event()

        async def provider(_):
            yield "保留"
            await release.wait()
            yield "外套"

        def execute(_):
            progress("save")
            return {"result": {"message": "保留外套"}}

        stream = stream_task(execute, None, provider)
        async for frame in stream:
            if "event: delta" in frame:
                assert "保留" in frame and "外套" not in frame
                release.set()
                break
        remaining = [frame async for frame in stream]
        assert release.is_set() and "外套" in remaining[0] and "event: result" in remaining[-1]

    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_only_verified_replacement_evidence_is_public():
    from styleforge.agentic.modify_comparison import replacement_evidence_note
    goals = [dict(slot="footwear", source_text="久站", goal="站很久", capability="comfort",
                  priority="required", evidence_basis="product_verification")]
    shoe = ItemSnapshot(item_id="s", item_type="shoes", description="cushioning and support")
    note = replacement_evidence_note([shoe], goals)
    assert "缓震" in note and "支撑" in note and "试穿" in note
    visual = shoe.model_copy(update={"description": "", "visual_description": shoe.description})
    assert not replacement_evidence_note([visual], goals)


def test_invalid_review_does_not_ask_user_to_relax_requirements():
    from styleforge.workflow.task_workflow import MultiTaskWorkflow
    from styleforge.models.task import TaskExecutionInput
    workflow = object.__new__(MultiTaskWorkflow)
    result = workflow._agentic_modify_outcome_to_result(
        TaskExecutionInput(user_id="u", request="换双鞋", current_outfit_id="old"),
        {"outfit_id": "old", "item_ids": ["top", "pants", "old-shoe"]},
        {"candidates": [{"item_ids": ["top", "pants", "shoe"],
                         "_review_assessment": {"protocol_status": "invalid"}}]},
        {"top": "top", "pants": "pants", "shoe": "shoes", "old-shoe": "shoes"},
    )
    assert result["status"] == "infeasible" and not result["alternatives"]
    assert result["current_outfit_id"] == "old" and "放宽" not in result["message"]
