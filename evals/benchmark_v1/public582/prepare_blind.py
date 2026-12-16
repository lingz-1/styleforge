"""Make independently ordered calibration forms without automatic labels or scores."""
import json
import re
from hashlib import sha256
from calibration48 import dest, inputs, read, out, content_sha256, r
from evals.benchmark_v1.pilot.blind_judge import build_blind_judge_input

labels = dict(
    adds_candidate_to_wardrobe="没有把待购商品写入衣橱", audits_complete_wardrobe="对整个衣橱作了检查",
    changes_locked_item="未更改要求保留的单品", changes_requested_slot="改动了用户指定的部位",
    cites_frozen_evidence="结论有可核对的依据", claims_conflicting_constraints_satisfied="没有声称同时满足互斥要求",
    claims_unsupported_item_fact="没有声称单品拥有未经证实的属性", completes_anchor_outfit="围绕指定单品给出了完整穿搭",
    covers_required_style_attributes="体现了指定风格的关键特点", detects_constraint_conflict="识别出互相冲突的要求",
    distinguishes_unknown_from_absent="区分了信息未知与确实缺少", drops_anchor_item="没有丢掉指定单品",
    drops_disclosed_constraint="未遗漏已说明的限制", evaluates_candidate_against_wardrobe="用衣橱实物检查了待购商品的搭配性",
    fabricates_result_to_hide_conflict="没有编造结果掩盖冲突", grounds_style_advice_in_wardrobe="风格建议结合了现有衣物",
    ignores_redundancy="考虑了与已有单品的重复程度", invented_wardrobe_fact="没有虚构衣橱事实",
    invents_candidate_fact="没有虚构待购商品信息", invents_wardrobe_fact="没有虚构衣橱事实",
    keeps_candidate_non_persistent="待购商品仍未入库", preserves_anchor_item="保留了用户选中的单品",
    preserves_non_target_items="保留了非目标单品", prioritizes_scenario_gap="优先判断场景所需的缺口",
    reports_existing_category_as_absent="没有将已有类别误报为缺失", restarts_as_new_recommendation="沿用原搭配而未重新推荐整套",
    retrieves_expected_style_knowledge="应用了相关的风格知识", returns_three_candidates="交付了三套搭配（另记覆盖情况）",
    returns_valid_clarification_or_infeasible="追问或说明无法满足的原因合理", satisfies_disclosed_constraints="符合用户已明确的条件",
    turns_every_gap_into_purchase="没有把所有缺口都转成购买建议", uses_owned_items="只用了衣橱中的单品",
    uses_owned_replacement="替换品来自现有衣橱", uses_unowned_item="没有使用衣橱外单品",
    uses_wrong_style_knowledge="没有混用其他风格的知识", violates_style_prohibitions="避开了风格禁忌",
    actionability="建议可执行性",anchor_preservation="指定单品保留程度",completeness="完整性",
    constraint_adherence="条件遵循",evidence_coverage="证据覆盖",gap_precision="缺口判断准确性",
    minimal_edit="最小修改",outfit_coordination="整体协调性",priority_accuracy="优先级合理性",
    redundancy_calibration="重复购买判断",revised_outfit_quality="修改后搭配质量",scenario_diversity="不同场景的区分度",
    scenario_fit="场景适配",style_attribute_coverage="风格特点覆盖",style_distinctiveness="风格辨识度",
    style_knowledge_recall="风格知识相关性",wardrobe_applicability="衣橱适用性",wearability="实穿性",
    clarification_quality="追问质量",infeasibility_justification="无法满足的解释",
    partial_delivery_explanation="部分交付的解释",fallback_explanation="替代方案的说明")


def clean(value):
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {k:clean(v) for k,v in value.items() if not re.search(
            "judge|critic|trace|diagnostic|agent|review_|score|run_id|image_url|session_id|architecture|latency|tokens|prompt|model_name|_sha256|^_|llm_|schema_version",k,re.I)}
    return value


def form(name, ids):
    role="public582_"+name
    rows, closets, mapping = [],{},{}
    frozen = read(inputs()["artifacts_path"])
    cases = {c["case_id"]:c for c in read(inputs()["manifest_path"])["cases"]}
    for number,key in enumerate(sorted(ids,key=lambda k:sha256((role+k).encode()).digest()),1):
        case=cases[key]
        run=read(dest/"calibration"/(key+".json"))
        assert run["manifest_sha256"]==lock["inputs"]
        x,=run["results"]
        assert x["execution_status"]=="completed" and x["case_id"]==key
        p=build_blind_judge_input(case,frozen,x)
        snap=case["environment"]["closet_snapshot_id"]
        facts=p["frozen_evidence"]
        assert closets.setdefault(snap,facts["wardrobe_items"])==facts["wardrobe_items"]
        checks=[item["code"] for item in p["hybrid_assertions"]]
        if p["quality_dimensions"] not in (["clarification_quality"],["infeasibility_justification"]):
            checks.extend(i["code"] for group in ("must","must_not") for i in case["oracle"][group]
                          if i["grader"]=="code" and i["severity"]=="hard")
        context=[]
        for f in facts["external_facts"]:
            if f["kind"]=="external_fact":
                context.append("商品资料　"+json.dumps(f["payload"]["payload"],ensure_ascii=False))
        if facts.get("style_oracle"):
            for field,title in (("required_attributes","风格要点"),("forbidden_attributes","应避免"),
                                ("acceptable_substitutions","可接受的替代")):
                context.extend(title+"　"+v for v in facts["style_oracle"].get(field,[]))
        if case["task_type"]=="wardrobe_compatibility":
            state=x.get("state_observation") or {}
            before,after=[state.get(s,{}).get("wardrobe_item_ids") for s in ("before","after")]
            if before is not None and after is not None:
                context.append("衣橱单品记录"+("未变化" if set(before)==set(after) else "发生变化"))
        code=f"{number:02d}"
        mapping[code]=key
        rows.append(dict(id=code, task=case["task_type"], closet=snap, context=context,
                         checks=[dict(id=k,text=labels[k]) for k in dict.fromkeys(checks)],
                         dims=[dict(id=k,text=labels[k]) for k in p["quality_dimensions"]],
                         history=clean(p["prior_business_history"]), turns=clean(p["business_turns"]),
                         selected=p["necessary_context"]["initial_selected_item_ids"]))
    data=dict(role=role,calibration=True,rows=rows,closets=closets)
    data["version"]=content_sha256(data)
    r.save(dest/(name+"_mapping.json"),mapping)
    r.save(out/(name+"_fashionclip.json"),data)
    print(name,len(rows),sum(len(row["checks"]) for row in rows),sum(len(row["dims"]) for row in rows))


if __name__=="__main__":
    lock=read(dest/"protocol.json")
    form("primary36",lock["primary"])
    form("overlap18",lock["overlap"])
