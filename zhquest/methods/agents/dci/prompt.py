"""Launch the pinned upstream DCI runner with the C-SCIR retrieval depth."""
import hashlib
import importlib.util
import sys
from pathlib import Path

DCI_RUNNER_SHA256 = "afffd65bec54085ec1d0993e75eccb07aad44efbb51de37a977174f6c71042f0"


def adapt_prompt(prompt, limit):
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("DCI retrieval depth must be between 1 and 50")
    # Restrict edits to the output template, even when the user query quotes it.
    before, heading, tail = prompt.rpartition("Relevant Documents (ranked by relevance, most relevant first; maximum 20):")
    if not heading or tail.count("list at most 20 documents;") != 1:
        raise ValueError("Unexpected DCI retrieval instructions")
    for i, example in enumerate(("Q123", "Q456", "Q789"), 1):
        tail = tail.replace(f"{{corpus}}/path/to/doc{i}.txt", f"{example}.txt")
    return (before + heading.replace("maximum 20", f"maximum {limit}")
            + tail.replace("list at most 20 documents;", f"list at most {limit} documents;"))


def main():
    entry, limit = Path(sys.argv[1]).resolve(), int(sys.argv[2])
    if hashlib.sha256(entry.read_bytes()).hexdigest() != DCI_RUNNER_SHA256:
        raise ValueError("Unexpected DCI runner revision")
    spec = importlib.util.spec_from_file_location("dci_official", entry)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    original = runner.build_ir_prompt
    runner.build_ir_prompt = lambda *a, **kw: adapt_prompt(original(*a, **kw), limit)
    sys.argv = [str(entry), *sys.argv[3:]]
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
