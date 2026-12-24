"""Run the upstream Seeker loops with local tools and no sandbox."""
import ast
from contextlib import redirect_stdout
from inspect import signature
import json
import os
import re
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import requests

import agent_search as protocol

SOURCES = {
    "openseeker-v1": "src/llm_tool_openseeker.py",
    "openseeker-v2": "src/llm_tool_openseeker_v2.py",
    "abseeker": "src/llm_tool_abseeker.py",
}


class NativeDeadline(RuntimeError):
    pass


FINAL_RANKING = "请立即按系统提示中的 ranked_doc_ids 格式提交排序。"


def load_upstream(source):
    """Keep official loop bodies and parsers, with tool implementations bound locally."""
    tree = ast.parse(source.read_text(), filename=str(source))

    def is_tool_binding(node):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            return module.startswith("tools.") or module == "prompts.sft_react"
        return isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in {"_search_web", "_visit_web"}
            for target in node.targets)

    tree.body = [node for node in tree.body if not is_tool_binding(node)]
    # Adapt only the wording of the upstream assistant prefixes. No new turn
    # or stopping rule is needed when the upstream loop can still generate.
    prefix_replacements = {
        "Provide my final answer as plain text immediately.": FINAL_RANKING,
        "Provide my final answer as plain text NOW.": FINAL_RANKING,
        "so I will conclude my answer.": "so I will stop searching. " + FINAL_RANKING,
    }
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
                and any(isinstance(target, ast.Name) and target.id == "pending_assistant_prefix"
                        for target in node.targets)):
            for original, replacement in prefix_replacements.items():
                node.value.value = node.value.value.replace(original, replacement)
    namespace = {"__name__": "zhquest_native_upstream", "__file__": str(source)}
    with patch.object(sys, "path", sys.path.copy()):
        exec(compile(tree, str(source), "exec"), namespace)
    return namespace


def task_prompt(agent, tools):
    prompt = protocol.TASK + "\n" + protocol.SUBMIT.removeprefix("搜索结束。")
    if agent == "openseeker-v2":
        # Its upstream Jinja template advertises the active tools at each step.
        return prompt
    prompt += "\n<tools>\n" + "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools) + "\n</tools>"
    if agent == "abseeker":
        return prompt + (
            '\nsearch 的 query 必须是非空字符串数组，每项都要包含关键词。'
            'visit 的 url 可填写本题 search 已展示的文档 ID 或非空文档 ID 数组，'
            'goal 必须填写要核实的内容。\n工具格式：\n'
            '<tool_call>\n'
            '<function=search>\n'
            '<parameter=query>\n'
            '["关键词1","关键词2"]\n'
            '</parameter>\n'
            '</function>\n'
            '</tool_call>'
        )
    return prompt + ('\n工具格式：<tool_calls_begin><tool_call>{"name":"search",'
                     '"arguments":{"query":["关键词"]}}</tool_call></tool_calls_end>。')


def abseeker_tool_feedback(tool, status, details):
    return f"{tool} | {status}\n{details}"


def abseeker_tool_usage(tool, visible):
    if tool == "search":
        details = '标准参数：{"query":["关键词1","关键词2"]}。query 必须是非空字符串数组，每项都要包含关键词。'
        return abseeker_tool_feedback(tool, "未执行", details)
    details = "请从本题 search 结果复制文档 ID 填入 url，并在 goal 中写明要核实的内容。"
    if visible:
        details += '\n标准参数：{"url":"文档ID","goal":"要核实的内容"}'
    else:
        details += "请先调用 search 获取文档 ID。"
    return abseeker_tool_feedback("visit", "未执行", details)


def execute_abseeker_tool(episode, name, args):
    if name == "search":
        queries = args.get("query")
        if (args.keys() == {"query"} and isinstance(queries, list) and queries
                and all(isinstance(query, str) and query.strip() for query in queries)):
            return search_observation(episode, queries, abseeker=True)
    elif name == "visit":
        urls, goal = args.get("url"), args.get("goal")
        urls = [urls] if isinstance(urls, str) else urls
        if (args.keys() == {"url", "goal"} and isinstance(goal, str) and goal.strip()
                and isinstance(urls, list) and urls
                and all(isinstance(url, str) and url.removeprefix(protocol.URI) in episode.visible
                        for url in urls)):
            return visit_observation(episode, urls, goal, abseeker=True)
    else:
        return "Invalid call. Available tools are search and visit."
    return abseeker_tool_usage(name, episode.visible)


def search_observation(episode, queries, *, abseeker=False):
    queries = [query.strip() for query in queries if query.strip()]
    groups = json.loads(episode.search(queries))
    if abseeker:
        return "\n\n".join(
            abseeker_tool_feedback(
                "search", f"查询 {query!r}，返回 {len(group)} 篇",
                "\n\n".join(f"{hit['id']} | {hit['title']}\n{hit['snippet']}" for hit in group)
                or "请换关键词搜索。",
            )
            for query, group in zip(queries, groups)
        ) or abseeker_tool_usage("search", episode.visible)
    blocks = []
    for query, group in zip(queries, groups):
        entries = [
            f"{i}. [{hit['title']}]({hit['url']}) — {hit['id']}\n{hit['snippet']}"
            for i, hit in enumerate(group, 1)
        ]
        blocks.append(f"本地搜索 {query!r} 返回 {len(group)} 篇文档：\n" + "\n\n".join(entries))
    return "\n\n".join(blocks) or "没有执行有效查询。"


def visit_observation(episode, urls, goal, *, abseeker=False):
    documents = json.loads(episode.visit(urls, goal))
    blocks = []
    if abseeker:
        for doc in documents:
            if "error" in doc:
                continue
            body = doc.get("text")
            if body is None:
                body = f"Evidence in page: {doc['evidence']}\nSummary: {doc['summary']}"
            blocks.append(abseeker_tool_feedback(
                "visit", f"成功 | {doc['id']}", f"阅读目标：{goal}\n{body}",
            ))
        if not documents or any("error" in doc for doc in documents):
            blocks.append(abseeker_tool_feedback("visit", "读取未完成", "本次调用未返回全部文档内容。"))
        return "\n\n".join(blocks)
    for doc in documents:
        if "error" in doc:
            blocks.append(doc["error"])
        elif "text" in doc:
            blocks.append(f"文档 {doc['id']} 的完整原文：\n{doc['text']}")
        else:
            blocks.append(f"文档 {doc['id']}，阅读目标 {goal}。\n"
                          f"Evidence in page: {doc['evidence']}\nSummary: {doc['summary']}")
    return "\n\n".join(blocks) or "没有读取到文档。"


RANK_TOKENS = 1024
RANK_TIMEOUT = 150
RECOVERABLE_STOPS = {
    "timeout", "stream_timeout", "context_token_limit", "tool_count_limit",
    "no_final_answer", "no_final_answer_after_tools_disabled", "giveup",
}


def ranking_prompt(episode, query, trajectory, suffix):
    """Keep the full trajectory when possible. Never add unseen documents."""
    engine = episode.engine
    window = getattr(getattr(engine, "args", None), "context_window", None)
    prompt = trajectory + suffix
    if not window or len(engine.encode(prompt)) + RANK_TOKENS <= window:
        return prompt, False

    # Keep the original question and visible candidate list, then fill the
    # remaining space with the most recent tool feedback.
    budget = window - RANK_TOKENS
    header = f"原始问题：{query}\n已见文档：\n"
    candidates = "".join(f"{doc} | {title}\n" for doc, title in episode.visible.items())
    if len(engine.encode(header + candidates + suffix)) > budget:
        candidates = " ".join(episode.visible) + "\n"
    prefix = header + candidates
    room = budget - len(engine.encode(prefix + suffix))
    if room < 0:
        return None, True
    feedback = re.findall(r"<tool_response>(.*?)</tool_response>", trajectory, re.S)
    # Preserve visit evidence ahead of redundant searches when space runs out.
    evidence = sorted(reversed(feedback), key=lambda block: "visit | 成功" not in block)
    tokens = engine.encode("\n".join(evidence) if evidence else trajectory)
    while room > 0:
        tail = engine.tokenizer.decode(tokens[:room], skip_special_tokens=False)
        prompt = prefix + tail + suffix
        excess = len(engine.encode(prompt)) - budget
        if excess <= 0:
            return prompt, True
        room -= excess
    return prefix + suffix, True


def structured_rank_response(endpoint, model, key, episode, prompt):
    items = {"type": "string"}
    if episode.visible:
        items["enum"] = sorted(episode.visible)
    schema = {
        "type": "object",
        "properties": {"ranked_doc_ids": {
            "type": "array", "items": items, "maxItems": 50 if episode.visible else 0,
        }},
        "required": ["ranked_doc_ids"],
        "additionalProperties": False,
    }
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(endpoint, json={
                "model": model, "prompt": prompt, "stream": False, "temperature": 0,
                "max_tokens": RANK_TOKENS, "structured_outputs": {"json": schema},
            }, headers={"Authorization": f"Bearer {key}"} if key else {},
                timeout=(3, RANK_TIMEOUT - 3), allow_redirects=False)
            if response.is_redirect:
                return None, "inference_error"
            response.raise_for_status()
            text = response.json()["choices"][0]["text"]
    except requests.Timeout:
        return None, "timeout"
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
        return None, "inference_error"
    if isinstance(text, str):
        episode.tokens += len(episode.engine.encode(text))
    if not isinstance(text, str):
        return None, "invalid_submission"
    return text, None


class DeadlineResponse:
    def __init__(self, response, remaining, report_error, idle_limit=None):
        self.idle_limit = idle_limit
        self.response = response
        self.remaining = remaining
        self.report_error = report_error
        self.http_context_error = False

    def __getattr__(self, name):
        return getattr(self.response, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.response.close()

    def raise_for_status(self):
        try:
            self.response.raise_for_status()
        except requests.HTTPError:
            if not self.report_error(self.response.text, "http"):
                raise
            # Upstream OpenSeeker recognizes context errors on the SSE path.
            self.http_context_error = True

    def iter_lines(self, **kwargs):
        if self.http_context_error:
            yield b'data: {"error":{"message":"maximum context length exceeded"}}'
            return
        last_data = time.monotonic()
        try:
            for line in self.response.iter_lines(**kwargs):
                if self.remaining() <= 0:
                    raise NativeDeadline("Native episode wall-time limit reached")
                now = time.monotonic()
                if self.idle_limit and now - last_data > self.idle_limit:
                    self.report_error("stream_timeout", "sse")
                    return
                if isinstance(line, bytes) and line.startswith(b"data:"):
                    last_data = now
                if isinstance(line, bytes) and line.startswith(b"data:") and b'"error"' in line:
                    try:
                        event = json.loads(line[5:])
                    except ValueError:
                        event = None
                    if isinstance(event, dict) and "error" in event:
                        if self.report_error(json.dumps(event["error"]), "sse"):
                            yield b'data: {"error":{"message":"maximum context length exceeded"}}'
                            return
                yield line
        except requests.RequestException as exc:
            timed_out = isinstance(exc, requests.Timeout) or "timed out" in str(exc).lower()
            self.report_error("stream_timeout" if timed_out else "stream interrupted", "sse")
            raise


class NativeLoop:
    def __init__(self, agent, upstream, reading, *, max_tokens=None, tool_count_max=None):
        self.agent = agent
        self.source = Path(upstream).resolve() / SOURCES[agent]
        self.upstream = load_upstream(self.source)
        tools = protocol.tools_for(reading)
        self.upstream["tools_all"] = tools
        self.upstream["tools_visit"] = tools
        prompt = task_prompt(agent, tools)
        self.upstream["SYSTEM_PROMPT"] = prompt
        self.upstream["developer_prompt"] = prompt
        defaults = signature(self.upstream["solve_query_with_tools"]).parameters
        self.defaults = {name: defaults[name].default for name in ("tool_count_max", "max_tokens")}
        self.budgets = {
            "max_tokens": self.defaults["max_tokens"] if max_tokens is None else max_tokens,
            "tool_count_max": self.defaults["tool_count_max"] if tool_count_max is None else tool_count_max,
        }
        self.stream_timeouts = {"max_idle_seconds": 120, "read_timeout": 150} if agent == "abseeker" else {}

    def run(self, episode, query, endpoint, key=None, replay_post=None):
        native = self.upstream
        model = protocol.AGENTS[self.agent][0]
        allow_structured_submission = self.agent == "abseeker" and replay_post is None
        prefix = "ABSEEKER" if self.agent == "abseeker" else "OPENSEEKER"
        endpoint = protocol.compatible_url(endpoint, "/completions")

        abseeker = self.agent == "abseeker"

        def tool(name, args, **kwargs):
            episode.actions.append({"tool": name, "arguments": args})
            if episode.remaining() <= 0:
                return "Episode wall-time limit reached."
            if abseeker:
                return execute_abseeker_tool(episode, name, args)
            if name == "search":
                queries = args.get("query")
                if isinstance(queries, list) and all(isinstance(q, str) for q in queries):
                    return search_observation(episode, queries)
            elif name in {"visit", "visit_summary", "visit_web"}:
                urls, goal = args.get("url"), args.get("goal")
                urls = [urls] if isinstance(urls, str) else urls
                if isinstance(urls, list) and all(isinstance(u, str) for u in urls) and isinstance(goal, str):
                    return visit_observation(episode, urls, goal)
            return "Invalid call. Available tools are search and visit."

        original_stream = native["get_stream_response"]
        last_completion = ""
        last_error = None
        context_overflows = []
        last_prompt = ""
        request_number = peak_prompt_tokens = prompt_tokens = 0
        with requests.Session() as session, open(os.devnull, "w") as quiet:
            session.trust_env = False

            def post(_url, *, json, stream, timeout):
                nonlocal last_error, request_number
                remaining = episode.remaining()
                if remaining <= 0:
                    raise NativeDeadline("Native episode wall-time limit reached")
                request_number += 1
                last_error = None

                def report_error(message, source):
                    nonlocal last_error
                    message = message.lower()
                    is_context_error = any(term in message for term in (
                        "context length", "context_length", "context window", "context_window",
                        "max context", "prompt length", "too many tokens",
                    ))
                    last_error = "context_token_limit" if is_context_error else "inference_error"
                    if message == "stream_timeout" or "timed out" in message:
                        last_error = "stream_timeout"
                    if is_context_error:
                        context_overflows.append({
                            "request": request_number, "source": source,
                            "prompt_tokens": prompt_tokens, "max_tokens": json["max_tokens"],
                        })
                    return is_context_error

                try:
                    if replay_post is not None:
                        response = replay_post(episode, json)
                    else:
                        response = session.post(
                            endpoint, json=json, stream=stream,
                            timeout=tuple(min(value, remaining) for value in timeout),
                            headers={"Authorization": f"Bearer {key}"} if key else {},
                            allow_redirects=False,
                        )
                        if response.is_redirect:
                            response.close()
                            raise requests.RequestException("Inference endpoint redirected the request")
                except requests.Timeout:
                    last_error = "stream_timeout"
                    raise
                except requests.RequestException:
                    last_error = "inference_error"
                    raise
                return DeadlineResponse(response, episode.remaining, report_error,
                                        self.stream_timeouts.get("max_idle_seconds"))

            def capture(url, payload, **kwargs):
                nonlocal last_completion, prompt_tokens, peak_prompt_tokens, last_prompt
                last_prompt = payload["prompt"]
                last_completion = ""
                prompt_tokens = len(episode.engine.encode(payload["prompt"]))
                episode.input_tokens += prompt_tokens
                peak_prompt_tokens = max(peak_prompt_tokens, prompt_tokens)
                kwargs.update(self.stream_timeouts)
                last_completion, context_error = original_stream(url, payload, **kwargs)
                episode.tokens += len(episode.engine.encode(last_completion))
                return last_completion, context_error

            bindings = {
                "_execute_tool": tool, "get_stream_response": capture,
                "requests": SimpleNamespace(post=post, exceptions=requests.exceptions),
            }
            result, native_stop = {}, "native_error"
            env = {f"{prefix}_BASE_URL": endpoint, f"{prefix}_MODEL": model}
            with patch.dict(native, bindings), patch.dict(os.environ, env), redirect_stdout(quiet):
                try:
                    result = native["solve_query_with_tools"](
                        query, **self.budgets, return_trace=False,
                        return_full_traj=allow_structured_submission)
                    native_stop = result.get("finish_reason", "native_return")
                except NativeDeadline:
                    native_stop = "timeout"
                except (RuntimeError, ValueError, TypeError, KeyError, requests.RequestException):
                    native_stop = "native_error"

        # Use the actual final model turn. Some upstream convenience wrappers
        # strip the answer tags or synthesize a context-limit answer.
        final = last_completion.split("</think>", 1)[-1]
        stop = native_stop
        if abseeker and episode.remaining() <= 0:
            stop = "timeout"
        if stop != "timeout":
            if last_error:
                stop = last_error
            elif "</answer>" in final:
                stop = "answer"
            elif ((result.get("tool_calls") or 0) >= self.budgets["tool_count_max"]
                  or stop == "tool_count_limit_no_tool_or_answer"):
                stop = "tool_count_limit"
            elif stop == "empty_response" and abseeker:
                stop = "no_final_answer"
            elif stop == "empty_response" or (stop == "native_error" and request_number and not last_completion):
                stop = "inference_error"
            elif stop in {"native_return", "unknown"}:
                stop = "no_final_answer"
        ranking, status, invalid, duplicates = [], "no_submission", 0, 0
        if stop == "answer" or (stop == "no_final_answer_after_tools_disabled" and final.strip()):
            ranking, status, invalid, duplicates = protocol.submit(final, episode.visible)
        original_status = status
        structured = {"structured_submission_attempted": False}
        trajectory = result.get("full_traj") or last_prompt
        trigger = "invalid_submission" if stop == "answer" and status == "invalid_submission" else stop
        if (allow_structured_submission and trajectory
                and status in {"invalid_submission", "no_submission"}
                and (trigger == "invalid_submission" or trigger in RECOVERABLE_STOPS)):
            started = time.monotonic()
            suffix = native["template"].render(messages=[{
                "role": "user",
                "content": ("搜索已结束。根据上面的原始问题和检索证据，按相关程度提交最多50个"
                            "符合全部条件的已见文档ID。只输出含 ranked_doc_ids 的 JSON。"
                            "无符合项时使用空数组。"),
            }], tools=[], add_generation_prompt=True, enable_thinking=False)
            prompt, clipped = ranking_prompt(episode, query, trajectory, suffix)
            structured.update(structured_submission_trigger=trigger, structured_prompt_clipped=clipped)
            text, structured_status = None, "prompt_too_long"
            if prompt is not None:
                count = len(episode.engine.encode(prompt))
                episode.input_tokens += count
                peak_prompt_tokens = max(peak_prompt_tokens, count)
                structured.update(structured_submission_attempted=True, structured_prompt_tokens=count)
                text, structured_status = structured_rank_response(endpoint, model, key, episode, prompt)
                if structured_status is None:
                    ranking, status, invalid, duplicates = protocol.submit(f"<answer>{text}</answer>", episode.visible)
                    structured_status = status
            structured.update(structured_submission=text, structured_submission_status=structured_status,
                              structured_submission_seconds=time.monotonic() - started)
        return {
            "searches": episode.searches, "reads": episode.reads, "actions": episode.actions,
            "ranking": ranking, "raw_submission": final, "status": status,
            "original_submission_status": original_status, **structured,
            "exploration_stop": stop, "invalid_ids": invalid, "duplicate_ids": duplicates,
            "native_stop": native_stop, "exploration_failed": stop != "answer",
            "context_overflows": context_overflows,
            "peak_prompt_tokens": peak_prompt_tokens,
            "input_tokens": episode.input_tokens, "output_tokens": episode.tokens,
            "seconds": time.monotonic() - episode.started,
            "native_tool_calls": result.get("tool_calls"),
        }


class ReplayStream:
    """Feed fixed completions through the official SSE reader and agent loop."""
    def __init__(self, query, scripted):
        self.query = query
        self.scripted = scripted
        self.turn = 0

    def __call__(self, episode, payload):
        self.turn += 1
        if self.turn == 1:
            text = self.scripted.tool("search", {"query": [self.query, self.query]})
        elif self.turn == 2 and episode.visible:
            doc_id = next(iter(episode.visible))
            reference = doc_id if self.scripted.agent == "abseeker" else protocol.URI + doc_id
            text = self.scripted.tool("visit", {"url": reference, "goal": "核查正文"})
        else:
            text = "<answer>" + json.dumps({"ranked_doc_ids": list(episode.visible)}) + "</answer>"
        return SimpleNamespace(
            raise_for_status=lambda: None, close=lambda: None,
            iter_lines=lambda **_: iter([
                ("data: " + json.dumps({"choices": [{"text": text, "finish_reason": "stop"}]})).encode(),
                b"data: [DONE]",
            ]),
        )
