"""DCI IR parser (upstream/LICENSE-DCI) followed by C-SCIR filename conversion."""
from pathlib import Path
import re
from typing import List, Optional


def parse_retrieved_docs(result_text: str) -> List[str]:
    """Extract document paths from the 'Relevant Documents' block in model output."""
    result_text = result_text.replace("\\n", "\n")
    section_match = re.search(
        r"Relevant Documents.*?(1\..*?)(?:\n\n|\Z)",
        result_text,
        re.DOTALL,
    )
    if not section_match:
        return []
    paths: List[str] = []
    for line in section_match.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[\d]+\.\s*", "", line)
        line = re.sub(r"^[-*]\s*", "", line).strip()
        if line and not line.startswith("("):
            paths.append(line)
    return paths


def normalize_retrieved_path(path: str, corpus_dir: Optional[Path]) -> str:
    """Strip corpus_dir prefix from a path, falling back to basename."""
    path = path.replace("\\", "/")
    # Strip leading ./ or /
    path = re.sub(r"^\.?/+", "", path)
    if corpus_dir is not None:
        prefix = str(corpus_dir).replace("\\", "/").rstrip("/") + "/"
        if path.startswith(prefix):
            return path[len(prefix):]
    # Return only the filename (basename) to avoid ./filename vs filename mismatches
    return path.split("/")[-1]


def ranking_ids(paths, corpus_ids, limit):
    """Map Pi's normalized filenames to distinct, valid C-SCIR IDs in rank order."""
    ranking = {}
    for path in paths:
        qid = path.removesuffix(".txt")
        if path.endswith(".txt") and qid in corpus_ids:
            ranking.setdefault(qid, None)
            if len(ranking) == limit:
                break
    return list(ranking)


def parse_submission(text, corpus_ids, limit):
    # An empty array must be the entire ranking block, before any explanation.
    block = text.replace("\\n", "\n").replace("\r\n", "\n")
    if re.search(r"Relevant Documents(?:[ \t]*\([^\n]*\))?[ \t]*:[ \t]*\n?"
                 r"[ \t]*\[\s*\][ \t]*(?=\n\s*\n|\nExplanation:|\s*\Z)", block):
        return [], "explicit_empty"
    paths = parse_retrieved_docs(text)
    if not paths:
        return [], "invalid_format" if text.strip() else "no_submission"
    ids = ranking_ids((normalize_retrieved_path(p, Path("/corpus")) for p in paths), corpus_ids, limit)
    return ids, "ranked" if ids else "invalid_documents"


def parse_ranking(text, corpus_ids, limit):
    return parse_submission(text, corpus_ids, limit)[0]
