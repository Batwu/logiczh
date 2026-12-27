"""DCI RunRecorder and usage counters, reduced to the IR transcript (upstream/LICENSE-DCI)."""
from collections import Counter
import time

from zhquest.io import now


class RunRecorder:
    def __init__(self, query_id, query=""):
        self.query_id = query_id
        self.query = query
        self.system_prompt = ""
        self.turns = 0
        self.messages = []
        self.calls = []
        self.usage = Counter()
        self.started = {}
        self.partial = []

    def record_event(self, event):
        kind = event["type"]
        if kind == "agent_start":
            self.system_prompt = event["systemPrompt"]
        elif kind == "turn_start":
            self.turns += 1
        elif kind == "message_update":
            delta = event["assistantMessageEvent"]
            if delta["type"] == "text_delta":
                self.partial.append(delta["delta"])
        elif kind == "message_end":
            message = event["message"]
            self.messages.append(message)
            if message["role"] == "assistant":
                self.partial.clear()
                usage = message.get("usage", {})
                for field, key in (("input", "input_tokens"), ("output", "output_tokens"),
                                   ("cacheRead", "cache_read_tokens"), ("cacheWrite", "cache_write_tokens"),
                                   ("totalTokens", "total_tokens")):
                    self.usage[key] += usage.get(field) or 0
        elif kind == "tool_execution_start":
            key = event["toolCallId"]
            # Providers may reuse a call ID in a later turn.
            call = dict(toolCallId=key, toolName=event["toolName"], turn=self.turns,
                        args=event["args"], started_at=now())
            self.calls.append(call)
            self.started[key] = time.monotonic(), call
        elif kind == "tool_execution_end":
            key = event["toolCallId"]
            start, call = self.started.pop(key)
            call.update(finished_at=now(), isError=event["isError"],
                        duration_seconds=time.monotonic() - start)

    def transcript(self, status):
        # Tool results already live in messages, linked by toolCallId.
        return dict(query_id=self.query_id, query=self.query, status=status,
                    system_prompt=self.system_prompt, messages=self.messages,
                    tool_calls=self.calls, partial_text="".join(self.partial))

    def tool_metrics(self):
        completed = [c for c in self.calls if "finished_at" in c]
        return dict(call_count=len(completed), error_count=sum(c["isError"] for c in completed),
                    duration_seconds=sum(c["duration_seconds"] for c in completed),
                    by_tool=dict(Counter(c["toolName"] for c in completed)))
