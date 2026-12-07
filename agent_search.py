"""Tool protocol adapters and deterministic ranking for ZhQuest agent search."""
import json
import re
from urllib.parse import urlsplit

from reevaluate import paired_mrr

AGENTS = {
    "openseeker-v1": ("PolarSeeker/OpenSeeker-v1-30B-SFT", "src/config/chat_template.jinja"),
    "openseeker-v2": ("PolarSeeker/OpenSeeker-v2-30B-SFT", "src/config/chat_template.jinja"),
    "abseeker": ("PolarSeeker/ABSeeker-4B-RL", "configs/abseeker_chat_template.jinja"),
}
ROUTES = ("rrf_visible", "rrf_backend", "agent_ranking")
TASK = (
    "在固定中文语料库中检索满足完整查询条件的文档。"
    "根据需要用中文子查询搜索并阅读证据。最终按相关程度提交最多50个已见文档ID。"
)
SUBMIT = (
    '搜索结束。只按相关程度提交至多50个已见且符合完整查询的文档ID，'
    '格式 <answer>{"ranked_doc_ids":["Q123"]}</answer>。无符合项时使用空数组。'
)
URI = "zhquest://doc/"
ANSWER = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S)


def submit(text, visible):
    try:
        match = ANSWER.search(text)
        ids = json.loads(match.group(1))["ranked_doc_ids"] if match else None
        if not isinstance(ids, list):
            raise ValueError("Expected ranked_doc_ids")
    except (ValueError, TypeError, KeyError):
        return [], "invalid_submission", 0, 0
    if not ids:
        return [], "empty_submission", 0, 0
    result, seen, invalid, duplicates = [], set(), 0, 0
    for doc in ids:
        if not isinstance(doc, str) or doc not in visible:
            invalid += 1
        elif doc in seen:
            duplicates += 1
        else:
            result.append(doc)
            seen.add(doc)
    return result[:50], "completed" if result else "invalid_submission", invalid, duplicates


def rrf(searches, field):
    scores, queries = {}, set()
    for event in searches:
        query = event["query"].strip()
        if query in queries:
            continue
        queries.add(query)
        for rank, hit in enumerate(event[field], 1):
            doc = hit["id"]
            scores[doc] = scores.get(doc, 0.0) + 1 / (60 + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc))[:50]


def rankings(record):
    return {
        "rrf_visible": rrf(record["searches"], "visible"),
        "rrf_backend": rrf(record["searches"], "backend"),
        "agent_ranking": record["ranking"],
    }


def clipped_pmrr(rel, other, doc):
    return paired_mrr(rel.get(doc, 51), other.get(doc, 51))


def tools_for(read_mode):
    string_list = {"type": "array", "items": {"type": "string"}}
    return [
        {"type": "function", "function": {"name": "search",
         "description": "Search the local corpus. Each query returns up to five documents.",
         "parameters": {"type": "object", "properties": {"query": string_list},
                        "required": ["query"]}}},
        {"type": "function", "function": {"name": "visit",
         "description": ("Read complete original documents." if read_mode == "full"
                         else "Extract evidence and summarize documents for the reading goal."),
         "parameters": {"type": "object", "properties": {
             "url": {"anyOf": [{"type": "string"}, string_list]},
             "goal": {"type": "string"}}, "required": ["url", "goal"]}}},
    ]


def compatible_url(url, suffix):
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
        raise ValueError("Use an explicit HTTP(S) inference base URL without credentials or query string")
    return url.rstrip("/") + suffix
