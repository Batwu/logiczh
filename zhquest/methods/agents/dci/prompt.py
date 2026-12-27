"""Launch the pinned upstream DCI runner with the C-SCIR retrieval depth."""
import hashlib
import importlib.util
import inspect
import sys
import textwrap
import time
from pathlib import Path

DCI_RUNNER_SHA256 = "afffd65bec54085ec1d0993e75eccb07aad44efbb51de37a977174f6c71042f0"


def adapt_prompt(prompt, limit):
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("DCI retrieval depth must be between 1 and 50")
    # Change only the official instructions. Queries may quote the tool names.
    intro, question, rest = prompt.partition("Question:\n")
    if question:
        query, strategy, instructions = rest.rpartition("SEARCH STRATEGY (follow exactly):\n")
        if not strategy:
            raise ValueError("Unexpected DCI search strategy")
        intro = intro.replace("Grep and Bash", "read and grep")
        instructions = instructions.replace("Use Grep/Bash ONLY", "Use read and grep ONLY")
        instructions = instructions.replace("Run multiple Grep/Bash searches", "Run multiple grep searches")
        prompt = intro + question + query + strategy + instructions
    before, heading, tail = prompt.rpartition("Relevant Documents (ranked by relevance, most relevant first; maximum 20):")
    if not heading or tail.count("list at most 20 documents;") != 1:
        raise ValueError("Unexpected DCI retrieval instructions")
    for i, example in enumerate(("Q123", "Q456", "Q789"), 1):
        tail = tail.replace(f"{{corpus}}/path/to/doc{i}.txt", f"{example}.txt")
    return (before + heading.replace("maximum 20", f"maximum {limit}")
            + tail.replace("list at most 20 documents;", f"list at most {limit} documents;"))


def configure_recorder(rpc):
    # The pinned recorder combines the raw append and all RPC state transitions
    # in one method. Remove only the append, before it serializes the event.
    source = textwrap.dedent(inspect.getsource(rpc.RunRecorder.record_event))
    append = ('    with self.events_path.open("a", encoding="utf-8") as f:\n'
              '        f.write(json.dumps(event, ensure_ascii=False) + "\\n")\n')
    if source.count(append) != 1:
        raise ValueError("Unexpected DCI event recorder")
    methods = {}
    exec(source.replace(append, ""), vars(rpc), methods)

    class Recorder(rpc.RunRecorder):
        record_event = methods["record_event"]
        last_snapshot = 0.0

        def _write_artifacts(self):
            # Process every delta but avoid rewriting all four files for each token.
            now = time.monotonic()
            if (self.state["status"] == "running"
                    and self.state.get("last_event_type") in ("message_update", "tool_execution_update")
                    and now - self.last_snapshot < 1.0):
                return
            self.state["paths"].pop("events_jsonl", None)
            super()._write_artifacts()
            self.last_snapshot = now

    rpc.RunRecorder = Recorder


def rpc_command(command):
    if command[:3] != ["uv", "run", "dci-agent-lite"]:
        raise ValueError("Unexpected DCI RPC command")
    return [*command[:2], "python", "-I", str(Path(__file__).resolve()), "--rpc", *command[3:]]


def main():
    if sys.argv[1] == "--rpc":
        from dci.benchmark import pi_rpc_runner
        configure_recorder(pi_rpc_runner)
        sys.argv = ["dci-agent-lite", *sys.argv[2:]]
        return pi_rpc_runner.main()

    entry, limit = Path(sys.argv[1]).resolve(), int(sys.argv[2])
    if hashlib.sha256(entry.read_bytes()).hexdigest() != DCI_RUNNER_SHA256:
        raise ValueError("Unexpected DCI runner revision")
    spec = importlib.util.spec_from_file_location("dci_official", entry)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    original = runner.build_ir_prompt
    runner.build_ir_prompt = lambda *a, **kw: adapt_prompt(original(*a, **kw), limit)
    build_command = runner.build_run_command
    runner.build_run_command = lambda **kw: rpc_command(build_command(**kw))
    sys.argv = [str(entry), *sys.argv[3:]]
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
