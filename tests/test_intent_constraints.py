from __future__ import annotations

from styleforge.agentic.intent_constraints import (
    cold_weather_item_conflict,
    desired_features_for_request,
    explicit_feature_requirements,
    item_feature_evidence,
    is_rain_request,
    missing_feature_requirements,
    professional_item_signal,
    rain_item_risk,
    relaxed_outdoor_item_risk,
    requires_professional_core_evidence,
    unavailable_feature_requirements,
)
from styleforge.agentic.graph.main import _modify_target_slots, _requested_positive_color

from tests.helpers import make_item


def test_strict_professional_evidence_excludes_ordinary_commute() -> None:
    assert not requires_professional_core_evidence("推荐三套日常通勤搭配")
    assert not requires_professional_core_evidence("创意公司上班穿搭")
    assert requires_professional_core_evidence("客户会议正式汇报")
    assert requires_professional_core_evidence("business networking presentation")
    assert not requires_professional_core_evidence("参加婚礼，要有正式鞋和配饰")
    assert not requires_professional_core_evidence("正式约会，想穿连衣裙")


def test_professional_conflicts_are_scoped_to_garment_slot() -> None:
    cushioned_sneaker = make_item(
        "air-max",
        "shoes",
        "Nike Air Max Thea",
        description="Performance cushioning with breathable mesh panels and cushioned support.",
    )
    sheer_top = make_item("sheer", "top", "Sheer mesh crop top")
    distressed_bottom = make_item("denim", "pants", "Destroyed boyfriend jean")
    stiletto = make_item("heel", "shoes", "120mm stiletto sandal")

    assert professional_item_signal(cushioned_sneaker)[1] == 0
    assert professional_item_signal(sheer_top)[1] > 0
    assert professional_item_signal(distressed_bottom)[1] > 0
    assert professional_item_signal(stiletto)[1] > 0


def test_rain_context_risk_uses_literal_garment_facts_only() -> None:
    sweater = make_item("sweater", "outwear", "Pocket knit sweater")
    coat = make_item("coat", "outwear", "Marni coat")
    silk = make_item("silk", "dress", "Silk slip dress")
    flowy = make_item("flowy", "dress", "Floral flowy dress")
    maxi = make_item("maxi", "dress", "Hoxton maxi dress")

    assert is_rain_request("明天有雨，要在户外活动")
    assert not is_rain_request("普通室内通勤")
    assert rain_item_risk(sweater) == 2
    assert rain_item_risk(coat) == 0
    assert rain_item_risk(silk) == 2
    assert rain_item_risk(flowy) == 1
    assert rain_item_risk(maxi) == 0


def test_explicit_walking_request_requires_comfortable_footwear() -> None:
    requirements = explicit_feature_requirements("三套适合步行的城市旅行搭配")

    assert any(
        requirement.feature == "comfortable" and requirement.slot == "footwear"
        for requirement in requirements
    )


def test_relaxed_outdoor_risk_penalizes_delicate_dress_only_in_context() -> None:
    silk = make_item("silk", "dress", "Silk slip dress")
    maxi = make_item("maxi", "dress", "Hoxton maxi dress")

    assert relaxed_outdoor_item_risk("周末户外烧烤", silk) == 1
    assert relaxed_outdoor_item_risk("周末户外烧烤", maxi) == 0
    assert relaxed_outdoor_item_risk("室内晚宴", silk) == 0


def test_raw_public_metadata_supplies_auditable_feature_evidence() -> None:
    heels = make_item(
        "heels",
        "shoes",
        "Closed Pointed Toe Stiletto High Heels",
        description="4 inch heel wedding pumps",
    )
    loafers = make_item(
        "loafers",
        "shoes",
        "Faux Suede Loafers",
        description="Lightly padded insole and flat loafer styling",
    )
    leggings = make_item(
        "leggings",
        "pants",
        "Space Dye Leggings",
        description="Very stretchy sports leggings for training",
    )

    assert "high_heels" in item_feature_evidence(heels)
    assert "comfortable" in item_feature_evidence(loafers)
    assert "sport" in item_feature_evidence(leggings)


def test_functional_footwear_names_supply_conservative_feature_evidence() -> None:
    wellingtons = make_item("rain", "shoes", "George Wellington Boots")
    snow_boots = make_item("snow", "shoes", "Faux Fur Snow Boots")
    low_impact_bra = make_item(
        "bra",
        "top",
        "Strappy Sports Bra",
        description="Made for low impact activities",
    )

    assert "waterproof" in item_feature_evidence(wellingtons)
    assert "non_slip" not in item_feature_evidence(wellingtons)
    assert "warm" in item_feature_evidence(snow_boots)
    assert "comfortable" not in item_feature_evidence(snow_boots)
    assert "low_impact" in item_feature_evidence(low_impact_bra)


def test_literal_design_details_become_auditable_style_evidence() -> None:
    shirt = make_item("shirt", "top", "Floral Embroidered Striped Shirt")
    bag = make_item("bag", "bag", "Crocodile Small Flap Bag")
    shell = make_item("shell", "top", "Tiered Ruffle Shell")

    assert "patterned" in item_feature_evidence(shirt)
    assert "textured" in item_feature_evidence(bag)
    assert "layered" in item_feature_evidence(shell)


def test_platform_or_shaft_height_does_not_imply_a_high_heel() -> None:
    for text in ("Heel measures 25mm / 1 inch with a 10mm / 0.5 inch platform.",
                 "Heel height: 0.5 inch. Shaft measures 120mm.", "0.5 inch heel"):
        assert "high_heels" not in item_feature_evidence(make_item("low", "shoes", "Boot", description=text))


def test_numeric_heel_measurements_are_recognized_as_high_heels() -> None:
    millimetres = make_item(
        "heel-mm",
        "shoes",
        "Leather sandals",
        description="Wooden heel measures approximately 120mm / 5 inches.",
    )
    inches = make_item(
        "heel-in",
        "shoes",
        "Flower sandals",
        description="Leather sole. 4'' Heel.",
    )

    assert "high_heels" in item_feature_evidence(millimetres)
    assert "high_heels" in item_feature_evidence(inches)


def test_cold_weather_rejects_literal_open_toe_footwear_only() -> None:
    open_toe = make_item("open", "shoes", "Suede Open-Toe Ankle Boots")
    closed_boot = make_item("boot", "shoes", "Insulated Snow Boots")

    assert cold_weather_item_conflict("低温室外步行，需要保暖", open_toe)
    assert not cold_weather_item_conflict("低温室外步行，需要保暖", closed_boot)
    assert not cold_weather_item_conflict("夏季聚餐", open_toe)


def test_long_standing_and_no_heels_reject_literal_stiletto_metadata() -> None:
    heels = make_item("heels", "shoes", "Pointed Toe Stiletto High Heels")
    loafers = make_item(
        "loafers",
        "shoes",
        "Padded Flat Loafers",
        description="comfortable padded insole",
    )

    missing = missing_feature_requirements(
        "见客户，要适合久站而且不要高跟鞋",
        [heels],
        available_items=[heels, loafers],
    )

    assert {requirement.feature for requirement in missing} >= {
        "comfortable",
        "high_heels",
    }


def test_basketball_is_infeasible_without_literal_sport_items() -> None:
    formal = [
        make_item("top", "top", "Lace top"),
        make_item("pants", "pants", "Tailored trousers"),
        make_item("heels", "shoes", "Stiletto High Heels"),
    ]

    missing = missing_feature_requirements(
        "只用当前衣柜进行篮球训练",
        formal,
        available_items=formal,
    )

    assert {requirement.feature for requirement in missing} >= {"sport", "cushioned"}
    unavailable = unavailable_feature_requirements("进行篮球训练", formal)
    assert {requirement.feature for requirement in unavailable} == {"sport", "cushioned"}


def test_yoga_requires_activity_suitable_top_and_bottom() -> None:
    selected = [
        make_item("denim", "top", "Ruffled denim top"),
        make_item("shorts", "shorts", "Cargo shorts"),
        make_item("air", "shoes", "Running sneaker", features=("sport",)),
    ]
    available = selected + [
        make_item("bra", "top", "Sports bra", features=("sport",)),
        make_item("leggings", "pants", "Sports leggings", features=("sport",)),
    ]

    missing = missing_feature_requirements(
        "低强度瑜伽和热身训练",
        selected,
        available_items=available,
    )

    assert {(requirement.feature, requirement.slot) for requirement in missing} >= {
        ("sport", "top"),
        ("sport", "bottom"),
    }


def test_explicit_training_footwear_requires_sport_evidence_on_shoes() -> None:
    requirements = explicit_feature_requirements(
        "去健身房力量训练，鞋必须适合训练"
    )

    assert any(
        requirement.feature == "sport" and requirement.slot == "footwear"
        for requirement in requirements
    )


def test_exclusive_modify_clause_does_not_target_kept_slots() -> None:
    request = "保留绿色真丝吊带裙和黑色 Marni 外套，只把黑色细高跟鞋换成另一双正式鞋。"

    assert _modify_target_slots(request) == ["footwear"]
    assert _modify_target_slots("再换一件外套，其他都保留。") == ["outerwear"]
    assert _modify_target_slots("上衣别动，加个包就好。") == ["bag"]
    assert _modify_target_slots(
        "鞋我不喜欢，换一下就行。\n本轮补充：再加件外套，别加胸针。"
    ) == ["outerwear"]


def test_revision_color_uses_latest_positive_color_and_ignores_negation() -> None:
    assert _requested_positive_color("粉色看腻了，改成蓝色系吧") == "blue"
    assert _requested_positive_color("鞋别用棕色的，整体改成粉色") == "pink"
    assert _requested_positive_color("鞋别用棕色的") == ""
    assert _requested_positive_color(
        "先改成粉色。\n本轮补充：粉色看腻了，改成蓝色系吧。"
    ) == "blue"


def test_casual_modify_request_prefers_comfort_evidence_without_hard_constraint() -> None:
    assert desired_features_for_request("整体调整得更休闲一点") == {
        "comfortable",
        "casual",
        "practical",
    }
    assert explicit_feature_requirements("整体调整得更休闲一点") == ()


def test_business_request_and_english_metadata_supply_formal_evidence() -> None:
    shirt = make_item("shirt", "top", "Striped office shirt")
    sweatshirt = make_item("sweatshirt", "top", "Loopback jersey sweatshirt")
    slip_dress = make_item("slip", "dress", "Equipment silk slip dress")

    assert {"formal"} <= item_feature_evidence(shirt)
    assert "formal" not in item_feature_evidence(sweatshirt)
    assert "formal" not in item_feature_evidence(slip_dress)
    assert {"formal", "minimal", "practical"} <= desired_features_for_request(
        "夏天下午做项目汇报，想穿得利落"
    )
    assert any(
        requirement.feature == "formal"
        for requirement in explicit_feature_requirements("做项目汇报，穿得利落")
    )
    assert {"formal", "casual"} <= desired_features_for_request(
        "休闲星期五既要开会又要下班聚餐"
    )


def test_generic_trousers_and_blouse_do_not_imply_formal_without_context() -> None:
    linen_trousers = make_item("linen", "pants", "Linen wide leg trousers")
    lace_blouse = make_item("lace", "top", "Floral lace blouse")
    tailored_trousers = make_item("tailored", "pants", "Tailored trousers")

    assert "formal" not in item_feature_evidence(linen_trousers)
    assert "formal" not in item_feature_evidence(lace_blouse)
    assert "formal" in item_feature_evidence(tailored_trousers)
