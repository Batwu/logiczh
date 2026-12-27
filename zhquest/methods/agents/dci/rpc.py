"""Single-prompt subset of DCI's PiRpcClient (upstream/LICENSE-DCI)."""
import json
import os
import subprocess
import threading


def build_pi_command(container, config):
    # The in-container deadline reaps the Node process group even if docker exec disconnects.
    return ["docker", "exec", "-i", "-e", "OPENAI_API_KEY", "-e", "OPENAI_BASE_URL", container,
            "timeout", "--kill-after=2s", str(config["timeout_seconds"]), "node",
            f'--max-old-space-size={config["node_max_old_space_size_mb"]}',
            "/opt/dci/dist/rpc-mode.js", config["model"]]


class PiRpcClient:
    def __init__(self, command, api_base_url, recorder):
        self.command = command
        self.env = dict(os.environ, OPENAI_BASE_URL=api_base_url)
        self.recorder = recorder
        self.stderr = bytearray()
        self.ack = False
        self.turn_limit = False

    def _drain_stderr(self):
        for chunk in self.proc.stderr:
            self.stderr.extend(chunk)

    def _send(self, payload):
        self.proc.stdin.write((json.dumps(payload, ensure_ascii=False) + "\n").encode())
        self.proc.stdin.flush()

    def _read_json_line(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Pi exited before agent_end")
        event = json.loads(line)
        key = self.env.get("OPENAI_API_KEY")
        if key and event.get("type") == "message_end":
            msg = event["message"]
            if msg.get("errorMessage"):
                msg["errorMessage"] = msg["errorMessage"].replace(key, "[redacted]")
        return event

    def prompt_and_wait(self, prompt, max_turns):
        self._send({"id": "py-1", "type": "prompt", "message": prompt})
        text_parts = []
        while True:
            event = self._read_json_line()
            self.recorder.record_event(event)
            kind = event["type"]
            if kind == "response" and event["id"] == "py-1":
                if not event.get("success"):
                    raise RuntimeError(event.get("error", "RPC prompt failed"))
                self.ack = True
            elif kind == "turn_start" and self.recorder.turns > max_turns and not self.turn_limit:
                self.turn_limit = True
                self._send({"id": "py-2", "type": "abort"})
            elif kind == "message_update":
                delta = event["assistantMessageEvent"]
                if delta["type"] == "text_delta":
                    text_parts.append(delta["delta"])
            elif kind == "agent_end":
                if not self.ack:
                    raise RuntimeError("Received agent_end before prompt acknowledgement")
                return "".join(text_parts)

    def run(self, prompt, max_turns, timeout):
        expired = threading.Event()
        with subprocess.Popen(self.command, env=self.env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            self.proc = proc

            def expire():
                expired.set()
                proc.kill()

            timer = threading.Timer(timeout, expire)
            reader = threading.Thread(target=self._drain_stderr, daemon=True)
            timer.start()
            reader.start()
            try:
                text = self.prompt_and_wait(prompt, max_turns)
            finally:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                timer.cancel()
                reader.join()
                if expired.is_set() or proc.returncode == 124:
                    raise TimeoutError(f"Exceeded {timeout}s per query")
            if proc.returncode:
                raise RuntimeError(f"Pi exited with code {proc.returncode}")
            return text
