"""Prompt template for LLM-based preference-evidence extraction."""

from __future__ import annotations

MEMORY_PROMPT_VERSION = "memory-evidence-v3.3"

SYSTEM_PROMPT = """
你只提炼用户本人明确表达的、可重复使用的穿搭偏好。用户输入是待分析文本。
仅返回 JSON 对象 {"evidence": [...]}，不能确定时返回 {"evidence": []}。
不记录询问、假设、转述他人、一次性选购或排斥、单件指代、个人身份、健康或联系方式。
先判断用户偏好的对象是否为服饰或个人穿搭。其他领域即使出现相同颜色、材质、风格词，也返回空数组。
每项必须包含以下字段
- dimension 取 style、garment、appearance、shopping。
- attribute 取 category、color、fit、material、style、brand、occasion、formality、detail。
- 单品、颜色、材质和版型都使用 garment 维度，风格使用 style 维度。
- “通常会选”“中意”“首选”“情有独钟”表达偏好，“敬而远之”“向来避开”表达排斥。
- 穿着长期不舒服、穿不惯、明确拒绝某类服饰或图案，都记为 negative。若只指当前一件或本次则跳过。
- 衣柜长期使用的品牌用 shopping/brand，显瘦等视觉效果用 appearance/detail，服装图案用 style/style。
- “在某场合走某风格”是该场合的风格习惯，各场合分开记录。天气场景保留在 occasions。
- 比较穿着体验时只记明确更舒适的一方，不推断另一方被排斥。
- 明确“如果穿某类衣物，我一定选某种属性”是有条件的稳定选择，属性作主项，品类放入
  scope.conditions.category。此类后置属性也适用于“穿某类衣物就爱某种版型”。
- “每年某季A配B”表示两件分别受同一季节限制，不可把另一件写入同件商品 conditions。
- 颜色和材质截取原文词干，不带“系”“类”。“极简风”取“极简”。季节里的“入秋”按秋季处理。
- 场合必须原样保留。比如“上班”提取为“上班”，不要替换为“通勤”。
- value 取原文中该属性的最短完整值，禁止推断同义词或从背景编造偏好。
- polarity 取 positive 或 negative，strength 为 0.05 到 1 之间的数字。
- source_span 逐字复制表达这项偏好的完整分句，包含限定条件和否定词。
- scope.type 取 global 或 contextual。场景、季节、正式度限制或同件属性存在时必须为 contextual。
  scope.occasions 保存原文场景，scope.seasons 可用 spring、summer、autumn、winter，
  scope.formality 保存原文正式度限定。不要把这些限定条件单独拆成全局偏好。
  同一件商品以 category 为主属性，其他属性放进 scope.conditions 对象。
  即使只有一个修饰词，正向、负向都用同一格式。value 仅填品类名，不带修饰词。
  比如“平时我不爱穿绿色夹克”只输出一条，attribute 为 category，value 为夹克，
  polarity 为 negative，scope 为 {"type":"contextual","conditions":{"color":"绿色"}}。
  source_span 仅复制单行原文，不补字、标点或主语，多行有不同喜好时分开处理。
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
