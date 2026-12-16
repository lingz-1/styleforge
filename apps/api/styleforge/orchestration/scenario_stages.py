"""Ground consecutive activities in literal spans shared by generator and reviewer."""

import re


_TRANSITION = re.compile(
    r"(?P<first>健身|训练|运动|上班|下班|开会|会议|工作|面试|答辩|婚礼|仪式|午宴|晚宴|骑行|跑步|徒步|演出)"
    r"(?:结束|完)?(?:以|之)?后[，, ]*(?:还要|还得|直接|再|去|要去|接着)*"
    r"(?P<second>见朋友|见客户|聚餐|吃饭|约会|拍照|开会|上班|健身|运动|晚宴|面试|逛街|参加聚会)"
)


def consecutive_stages(request: str) -> list[str]:
    stages = []
    for match in _TRANSITION.finditer(request or ""):
        if re.search(r"(?:不去|不想|不用|不是|取消)$", request[:match.start()]):
            continue
        stages.extend(match.groups())
    return list(dict.fromkeys(stages))


def scene_list(request: str, scenes: list[str]) -> list[str]:
    stages = consecutive_stages(request)
    return list(dict.fromkeys([*stages, *(s for s in scenes if not _TRANSITION.fullmatch(s))]))
