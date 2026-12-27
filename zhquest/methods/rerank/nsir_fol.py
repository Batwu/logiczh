"""NS-IR Appendix B in Chinese, with the output sections read by the authors' utils.py."""
import json
import os

import requests

from zhquest.io import atomic_json, digest
from ..config import ROOT


FOL_DIR = ROOT / "results" / "nsir-fol"
ENDPOINT = "https://api.deepseek.com/chat/completions"
PARAMETERS = {"model": "deepseek-v4-pro", "temperature": 0.5, "thinking": {"type": "disabled"}}
SYSTEM = "你是一位乐于助人的助手。在开始解决问题之前，请务必仔细、全面地理解用户要求的各项细节。"

# Appendix B transposes the quantifier labels. Use standard FOL in both prompts.
GRAMMAR = """一阶逻辑公式的语法定义如下：
1) 表达式1与表达式2的逻辑合取：表达式1 ∧ 表达式2
2) 表达式1与表达式2的逻辑析取：表达式1 ∨ 表达式2
3) 表达式1与表达式2的逻辑异或：表达式1 ⊕ 表达式2
4) 表达式1的逻辑否定：¬表达式1
5) 表达式1蕴含表达式2：表达式1 → 表达式2
6) 表达式1当且仅当表达式2：表达式1 ↔ 表达式2
7) 逻辑全称量化：∀x
8) 逻辑存在量化：∃x"""

QUERY = f"""给定一些问题。任务是将这些问题解析为一阶逻辑公式。{GRAMMAR}
——
以下是一个示例：
Query:
《远帆》要么是剧情片，要么是冒险片，二者只取其一。
如果《远帆》既是剧情片又是冒险片，或者既非剧情片也非冒险片，那么它是剧情片且改编自小说。
###
Predicates:
改编自小说(x) ::: x 改编自小说。
剧情片(x) ::: x 是剧情片。
冒险片(x) ::: x 是冒险片。
Conclusion:
剧情片(远帆) ⊕ 冒险片(远帆) ::: 《远帆》要么是剧情片，要么是冒险片，二者只取其一。
((剧情片(远帆) ∧ 冒险片(远帆)) ⊕ ¬(剧情片(远帆) ∨ 冒险片(远帆))) → (剧情片(远帆) ∧ 改编自小说(远帆)) ::: 如果《远帆》既是剧情片又是冒险片，或者既非剧情片也非冒险片，那么它是剧情片且改编自小说。
——
以下是一个示例：
Query:
林川热爱音乐。
一位中国作家写了一本于1946年出版的书。
没有合唱指挥专攻文艺复兴时期的音乐。
###
Predicates:
热爱(x, y) ::: x 热爱 y。
中国人(x) ::: x 是中国人。
合唱指挥(x) ::: x 是合唱指挥。
作者(x, y) ::: x 是 y 的作者。
书(x) ::: x 是一本书。
出版于(x, y) ::: x 于 y 出版。
专攻(x, y) ::: x 专攻 y。
Conclusion:
热爱(林川, 音乐) ::: 林川热爱音乐。
∃y ∃x (中国人(x) ∧ 作者(x, y) ∧ 书(y) ∧ 出版于(y, 1946年)) ::: 一位中国作家写了一本于1946年出版的书。
¬∃x (合唱指挥(x) ∧ 专攻(x, 文艺复兴时期的音乐)) ::: 没有合唱指挥专攻文艺复兴时期的音乐。
——
以下是你需要翻译的内容：
Query:
[[QUESTION]]
——
请按示例先输出 Predicates:，再输出 Conclusion:，每行用 ::: 分隔谓词或公式与中文解释。"""

# The paper displays Conclusion for documents, but doc2fol extracts Premises.
DOCUMENT = f"""给定一篇文档。任务是将这篇文档解析为一阶逻辑公式。{GRAMMAR}
——
以下是一个示例：
Document:
所有改编自小说的电影都有文学原著。每部电影要么改编自小说，要么是剧情片，二者只取其一。没有剧情片是冒险片。《远帆》或者既是动画片又是冒险片，或者既非动画片也非冒险片。如果《远帆》并非既有文学原著又是动画片，那么它或者既有文学原著又是动画片，或者既无文学原著也非动画片。
###
Predicates:
电影(x) ::: x 是电影。
有文学原著(x) ::: x 有文学原著。
改编自小说(x) ::: x 改编自小说。
剧情片(x) ::: x 是剧情片。
冒险片(x) ::: x 是冒险片。
动画片(x) ::: x 是动画片。
Premises:
∀x ((电影(x) ∧ 改编自小说(x)) → 有文学原著(x)) ::: 所有改编自小说的电影都有文学原著。
∀x (电影(x) → (改编自小说(x) ⊕ 剧情片(x))) ::: 每部电影要么改编自小说，要么是剧情片，二者只取其一。
∀x (剧情片(x) → ¬冒险片(x)) ::: 没有剧情片是冒险片。
(动画片(远帆) ∧ 冒险片(远帆)) ⊕ ¬(动画片(远帆) ∨ 冒险片(远帆)) ::: 《远帆》或者既是动画片又是冒险片，或者既非动画片也非冒险片。
¬(有文学原著(远帆) ∧ 动画片(远帆)) → ((有文学原著(远帆) ∧ 动画片(远帆)) ⊕ ¬(有文学原著(远帆) ∨ 动画片(远帆))) ::: 如果《远帆》并非既有文学原著又是动画片，那么它或者既有文学原著又是动画片，或者既无文学原著也非动画片。
——
以下是一个示例：
Document:
林川是一位中国合唱指挥，专攻文艺复兴时期和巴洛克时期的音乐。任何合唱指挥都是音乐家。有些音乐家热爱音乐。林川在1946年出版了他写的《合唱研究》一书。
###
Predicates:
中国人(x) ::: x 是中国人。
合唱指挥(x) ::: x 是合唱指挥。
音乐家(x) ::: x 是音乐家。
热爱(x, y) ::: x 热爱 y。
作者(x, y) ::: x 是 y 的作者。
书(x) ::: x 是一本书。
出版于(x, y) ::: x 于 y 出版。
专攻(x, y) ::: x 专攻 y。
Premises:
中国人(林川) ∧ 合唱指挥(林川) ∧ 专攻(林川, 文艺复兴时期的音乐) ∧ 专攻(林川, 巴洛克时期的音乐) ::: 林川是一位中国合唱指挥，专攻文艺复兴时期和巴洛克时期的音乐。
∀x (合唱指挥(x) → 音乐家(x)) ::: 任何合唱指挥都是音乐家。
∃x (音乐家(x) ∧ 热爱(x, 音乐)) ::: 有些音乐家热爱音乐。
书(合唱研究) ∧ 作者(林川, 合唱研究) ∧ 出版于(合唱研究, 1946年) ::: 林川在1946年出版了他写的《合唱研究》一书。
——
以下是你需要翻译的内容：
Document:
[[CONTEXT]]
——
请按示例先输出 Predicates:，再输出 Premises:，每行用 ::: 分隔谓词或公式与中文解释。"""

TEMPLATES = {"query": (QUERY, "[[QUESTION]]", "Conclusion:"),
             "document": (DOCUMENT, "[[CONTEXT]]", "Premises:")}
SETTINGS = {"endpoint": ENDPOINT, **PARAMETERS, "prompt_sha256": digest([SYSTEM, TEMPLATES])}


def parse_fol(reply, section):
    """Keep the authors' section and line order, excluding predicate definitions and glosses."""
    _, header, body = reply.partition("Predicates:")
    predicates, marker, lines = body.partition(section)
    if not header or not marker or not predicates.strip() or not lines.strip():
        raise ValueError(f"NS-IR expected Predicates: followed by {section}")
    formulas = []
    for line in lines.strip().splitlines():
        if line.strip():
            formula, sep, explanation = line.partition(":::")
            if not sep or not formula.strip() or not explanation.strip():
                raise ValueError(f"NS-IR expected a formula and explanation in {section}")
            formulas.append(formula.strip())
    return {"predicates": predicates.strip(), "formulas": formulas, "fol": " ".join(formulas)}


def translate(text, role, offline, folder=FOL_DIR):
    template, placeholder, section = TEMPLATES[role]
    prompt = template.replace(placeholder, text)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    payload = {**PARAMETERS, "messages": messages}
    ref = f"{role}/{digest([ENDPOINT, payload])}.json"
    path = folder / ref
    if path.is_file():
        return json.loads(path.read_text())["fol"], ref
    if offline:
        raise FileNotFoundError(f"NS-IR offline mode requires a saved translation at {path}")

    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key and os.environ.get("OPENAI_BASE_URL", "").rstrip("/") == "https://api.deepseek.com":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set DEEPSEEK_API_KEY to generate missing NS-IR translations")
    response = requests.post(ENDPOINT, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=(10, 300))
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    if choice["finish_reason"] != "stop":
        raise RuntimeError(f"NS-IR incomplete {role} translation: {choice['finish_reason']}")
    reply = (choice["message"]["content"] or "").strip()
    if not reply:
        return "", None
    result = parse_fol(reply, section)
    atomic_json(path, {"role": role, "text": text, "settings": SETTINGS, "model": data["model"],
                       "raw": reply, **result})
    return result["fol"], ref
