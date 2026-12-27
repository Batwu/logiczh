"""Host-side sampling, resumable episodes and route-aware evaluation for agents."""
from dataclasses import dataclass
import json
from pathlib import Path

from zhquest.contracts import Dataset
from zhquest.data.dataset import load_dataset
from zhquest.data.sampling import freeze_sample, select_pairs, select_queries
from zhquest.evaluation.evaluator import finish_run
from zhquest.io import atomic_json, digest
from ..base import MethodInput, write_results
from ..config import DEFAULT_CONFIG, load_config
from ..registry import get_method


@dataclass(frozen=True)
class AgentRun:
    """Host only. Workers receive projected queries and the method's corpus tool."""
    base: dict
    data: Dataset
    queries: list[dict]

    @classmethod
    def load(cls, method, path=DEFAULT_CONFIG):
        base = load_config(path)
        data = load_dataset(base)
        inputs = MethodInput.from_dataset(data, method)
        return cls(base, data, inputs.queries)

    @property
    def corpus(self):
        return [{k: doc[k] for k in ("id", "title", "text")} for doc in self.data.corpus]

    def select(self, output, *, per_template=None, pair_count=None, query_id=None):
        if sum(option is not None for option in (per_template, pair_count, query_id)) > 1:
            raise ValueError("Choose one query selection mode")
        seed = self.base["seed"]
        pairs = []
        if query_id is not None:
            selected = [q for q in self.queries if q["id"] == query_id]
            if len(selected) != 1:
                raise ValueError("--query-id requires a canonical ID")
        elif pair_count is not None:
            selected, pairs = select_pairs(self.queries, self.data.labels.pairs, pair_count, seed)
        else:
            selected = select_queries(self.queries, self.data.metadata, per_template, seed)
        freeze_sample(output, self.data, selected, seed, per_template, pairs)
        return selected, pairs


@dataclass(frozen=True)
class TraceStore:
    """Preserve each protocol's file layout and its policy for retrying an episode."""
    folder: Path
    filename: str | None = None
    terminal: tuple[str, ...] | None = None

    def path(self, qid):
        key = digest(qid)
        return self.folder / key / self.filename if self.filename else self.folder / f"{key}.json"

    def read(self, qid):
        record = json.loads(self.path(qid).read_text())
        if record["query_id"] != qid:
            raise ValueError(f"Trace query ID does not match the manifest: {qid}")
        return record

    def reusable(self, qid):
        if not self.path(qid).is_file():
            return False
        record = self.read(qid)
        return self.terminal is None or record["status"] in self.terminal

    def execute(self, queries, dispatch):
        """Dispatch only pending queries. Persist each completion before requesting another."""
        todo = [q for q in queries if not self.reusable(q["id"])]
        pending = {q["id"] for q in todo}
        if len(pending) != len(todo):
            raise ValueError("Duplicate query IDs in agent run")
        if todo:
            for record in dispatch(todo):
                qid = record["query_id"]
                if qid not in pending:
                    raise ValueError(f"Unexpected or duplicate agent trace: {qid}")
                atomic_json(self.path(qid), record)
                pending.remove(qid)
        if pending:
            raise ValueError(f"Missing agent traces for {len(pending)} queries")
        return len(todo)


def publish(output, data, method, ids, results, *, depth=None, pairs=(), mode="run", variant=None):
    """Require one state per selected query and registered route, even for an empty ranking."""
    spec = get_method(method)
    k = spec.default_k if depth is None else depth
    if type(k) is not int or not 1 <= k <= spec.default_k:
        raise ValueError(f"Invalid retrieval depth for {method}: {k}")

    def checked():
        expected = ((qid, route) for qid in ids for route in spec.routes)
        for key, result in zip(expected, results, strict=True):
            if (result.query_id, result.route) != key:
                raise ValueError(f"Expected agent result for {key}")
            if len(result.doc_ids) > k:
                raise ValueError(f"Agent ranking exceeds requested depth for {key}")
            yield result

    states = write_results(output / "ranking.parquet", checked())
    report = finish_run(output, data, method, ids, k, states=states, routes=spec.routes,
                        pair_ids=pairs, mode=mode, variant=variant)
    return states, report
