"""ABSeeker inference, replay, and the evidence visible to a single episode."""
import json
import re
import time

import requests
from tokenizers import Tokenizer

from . import protocol


def request_model(base_url, suffix, payload, timeout, key):
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(
            protocol.compatible_url(base_url, suffix), json=payload, timeout=timeout,
            headers={"Authorization": f"Bearer {key}"} if key else {}, allow_redirects=False,
        )
        if response.is_redirect:
            raise requests.RequestException("Inference endpoint redirected the request")
        response.raise_for_status()
        return response.json()


class Runtime:
    def __init__(self, args):
        import os

        self.tokenizer = Tokenizer.from_file(str(args.model_tokenizer))
        self.args = args
        self.key = os.environ.get("AGENT_SEARCH_API_KEY")
        self.summary_key = os.environ.get("AGENT_SEARCH_SUMMARY_API_KEY")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def context_window(self, model):
        declared = self.args.context_window
        reported = None
        url = protocol.compatible_url(self.args.endpoint, "/models")
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(url, timeout=(3, 5), allow_redirects=False,
                                       headers={"Authorization": f"Bearer {self.key}"} if self.key else {})
                if response.ok and not response.is_redirect:
                    for entry in response.json().get("data", []):
                        if entry.get("id") == model:
                            length = entry.get("max_model_len")
                            if type(length) is int and length > 0:
                                reported = length
                            break
        except (AttributeError, TypeError, ValueError, requests.RequestException):
            pass
        if reported is not None:
            if declared is not None and declared != reported:
                raise ValueError(f"--context-window {declared} disagrees with endpoint max_model_len {reported}")
            return {"tokens": reported, "source": "endpoint"}
        return {"tokens": declared, "source": "operator" if declared is not None else "unknown"}

    def summarize(self, prompt, limit, seconds):
        result = request_model(self.args.summary_endpoint, "/chat/completions", {
            "model": self.args.summary_model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": limit, "temperature": 0, "stream": False,
        }, 150 if seconds == float("inf") else seconds, self.summary_key)
        return result["choices"][0]["message"]["content"], result.get("usage")

    def check_endpoint_after_error(self):
        url = protocol.compatible_url(self.args.endpoint, "/models")
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.get(url, timeout=(3, 5), allow_redirects=False,
                                       headers={"Authorization": f"Bearer {self.key}"} if self.key else {})
                if response.status_code >= 500:
                    response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError("Inference service unavailable. Resume this run after restoring it.") from exc


class Replay:
    """Fixed native-format responses exercise the real tool and scoring paths."""
    def __init__(self, agent, tokenizer):
        self.agent, self.tokenizer = agent, tokenizer

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def tool(self, name, args):
        fields = "".join(f"<parameter={k}>{json.dumps(v, ensure_ascii=False)}</parameter>"
                         for k, v in args.items())
        return f"<tool_call><function={name}>{fields}</function></tool_call>"

    def summarize(self, prompt, limit, seconds):
        return '{"evidence":"固定示例证据","summary":"固定示例摘要"}', None


def hits(retriever, query, depth):
    return [{"id": row["document"]["id"], "score": row["score"]}
            for row in retriever.retrieve([query], topk=depth)["result"][0]]


class Episode:
    def __init__(self, engine, preview, retriever, corpus, cfg, reading):
        self.engine, self.preview, self.retriever, self.corpus = engine, preview, retriever, corpus
        self.cfg, self.reading = cfg, reading
        self.started = time.monotonic()
        self.searches, self.reads, self.actions = [], [], []
        self.visible = {}
        self.tokens = 0
        self.input_tokens = 0

    def remaining(self):
        if self.cfg["timeout"] is None:
            return float("inf")
        return self.cfg["timeout"] - (time.monotonic() - self.started)

    def search(self, queries):
        responses = []
        for query in queries:
            if self.remaining() <= 0:
                break
            query = query.strip()
            if not query:
                continue
            event = {"query": query, "backend": [], "visible": []}
            self.searches.append(event)
            backend = hits(self.retriever, query, self.cfg["backend_depth"])
            event["backend"] = backend
            previews = []
            for hit in backend[:self.cfg["visible_depth"]]:
                doc = self.corpus[hit["id"]]
                ids = self.preview.encode(doc["text"], add_special_tokens=False).ids
                preview = {"id": hit["id"], "title": doc["title"], "url": protocol.URI + hit["id"],
                           "snippet": self.preview.decode(ids[:self.cfg["snippet_tokens"]])}
                previews.append(preview)
                self.visible[hit["id"]] = doc["title"]
            shown = {p["id"] for p in previews}
            event["visible"] = [h for h in backend if h["id"] in shown]
            responses.append(previews)
        return json.dumps(responses, ensure_ascii=False)

    def visit(self, urls, goal):
        responses = []
        for url in urls:
            if self.remaining() <= 0:
                break
            doc_id = url.removeprefix(protocol.URI) if url.startswith(protocol.URI) else None
            if doc_id not in self.visible:
                doc_id = next((candidate for candidate in re.findall(r"Q[0-9]+", url)
                               if candidate in self.visible), doc_id)
            event = {"id": doc_id, "goal": goal, "status": "invalid_reference"}
            self.reads.append(event)
            if doc_id not in self.visible:
                responses.append({"error": "Use a document ID returned by search."})
                continue
            doc = self.corpus[doc_id]
            body = doc["title"] + "\n" + doc["text"]
            event["document_tokens"] = len(self.engine.encode(body))
            value = {"id": doc_id, "text": body}
            if self.reading == "summary":
                prompt = (
                    "根据阅读目标从原文提取证据。保留原句、否定和不确定性；信息不足时注明。"
                    '只返回 JSON 对象，字段为 evidence 和 summary。\n'
                    f"阅读目标：{goal}\n原文：{body}"
                )
                event["summary_attempted"] = True
                try:
                    raw, usage = self.engine.summarize(prompt, self.cfg["summary_tokens"], self.remaining())
                    event["summary_usage"] = usage
                    payload = json.loads(raw)
                    fields = {k: payload[k] for k in ("evidence", "summary")}
                    if not all(isinstance(v, str) for v in fields.values()):
                        raise ValueError("Invalid summary fields")
                    value = {"id": doc_id, **fields}
                except (ValueError, KeyError, TypeError, requests.RequestException):
                    event["status"] = "summary_error"
                    responses.append({"id": doc_id, "error": "Summary failed."})
                    continue
            event["status"] = "completed"
            event["returned_tokens"] = len(self.engine.encode(json.dumps(value, ensure_ascii=False)))
            if self.reading == "summary":
                event["summary_response"] = value
            responses.append(value)
        return json.dumps(responses, ensure_ascii=False)
