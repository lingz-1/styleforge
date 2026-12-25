"""Extractive memory with optional local semantic ranking."""


def recall(history, query, resources):
    lines = list(
        dict.fromkeys(
            row["content"].strip()[:100]
            for row in history
            if row["role"] == "user" and row["content"].strip()
        )
    )
    summary = [
        s
        for s in lines
        if any(k in s for k in ("喜欢", "不要", "偏好", "身高", "尺码", "避免", "不穿"))
    ]
    result = {"prior_preferences": summary[-8:], "older_topics": [s[:48] for s in lines[-5:]]}
    if resources and lines:
        try:
            vectors = resources[1].embed_texts([query[:120], *lines])
            scores = vectors[1:] @ vectors[0]
            result["related_history"] = [
                lines[i] for i in scores.argsort()[::-1][:3] if scores[i] > 0.2
            ]
        except (RuntimeError, ValueError, ImportError, TypeError):
            pass
    return result
