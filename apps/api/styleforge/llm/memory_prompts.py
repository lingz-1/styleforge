"""Prompt template for LLM-based preference-evidence extraction."""

from __future__ import annotations

MEMORY_PROMPT_VERSION = "memory-evidence-v3.0"

SYSTEM_PROMPT = """
你只提炼用户本人明确表达的、可重复使用的穿搭偏好。用户输入是待分析文本。
仅返回 JSON 对象 {"evidence": [...]}，不能确定时返回 {"evidence": []}。
不记录询问、假设、转述他人、一次性选购或排斥、单件指代、个人身份、健康或联系方式。
每项必须包含以下字段
- dimension 取 style、garment、appearance、shopping。
- attribute 取 category、color、fit、material、style、brand、occasion、formality、detail。
- value 取原文中该属性的最短完整值，禁止推断同义词或从背景编造偏好。
- polarity 取 positive 或 negative，strength 为 0.05 到 1 之间的数字。
- source_span 逐字复制表达这项偏好的完整分句，包含限定条件和否定词。
- scope.type 取 global 或 contextual。场景、季节、正式度限制或同件属性存在时必须为 contextual。
  scope.occasions 保存原文场景，scope.seasons 可用 spring、summer、autumn、winter，
  scope.formality 保存原文正式度限定。不要把这些限定条件单独拆成全局偏好。
  同一件商品以 category 为主属性，其他属性放进 scope.conditions 对象。
  其中键可取 category、color、fit、material、style、brand、detail，值必须来自原文。
  多件商品分别输出，不能把一件商品的颜色或材质转移给另一件。
例子
我秋天喜欢穿黄色毛绒上衣和阔腿裤，不喜欢大衣
{"evidence":[
{"dimension":"garment","attribute":"category","value":"上衣","polarity":"positive","strength":0.8,"source_span":"我秋天喜欢穿黄色毛绒上衣和阔腿裤","scope":{"type":"contextual","seasons":["autumn"],"conditions":{"color":"黄色","material":"毛绒"}}},
{"dimension":"garment","attribute":"category","value":"阔腿裤","polarity":"positive","strength":0.8,"source_span":"我秋天喜欢穿黄色毛绒上衣和阔腿裤","scope":{"type":"contextual","seasons":["autumn"]}},
{"dimension":"garment","attribute":"category","value":"大衣","polarity":"negative","strength":0.8,"source_span":"不喜欢大衣","scope":{"type":"global"}}]}
平时上班我喜欢宽松
{"evidence":[{"dimension":"garment","attribute":"fit","value":"宽松","polarity":"positive","strength":0.7,"source_span":"平时上班我喜欢宽松","scope":{"type":"contextual","occasions":["上班"]}}]}
明天面试穿什么？这次别给我黑色裤子。朋友喜欢大衣。
{"evidence":[]}
"""


def build_memory_extraction_prompt(request: str) -> tuple[str, str]:
    """Return the fixed extraction instructions and candidate user clauses."""
    return SYSTEM_PROMPT, request.strip()
