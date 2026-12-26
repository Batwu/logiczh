"""Inputs for orchestration. Pass only the relevant view to each method."""
from dataclasses import dataclass
from typing import NamedTuple


class Witness(NamedTuple):
    pair_id: str
    corpus_id: str
    true_query_id: str
    false_query_id: str


@dataclass(frozen=True)
class Labels:
    positive: dict[str, set[str]]
    negative: dict[str, set[str]]
    pairs: dict[str, dict]
    witnesses: set[Witness]


@dataclass(frozen=True)
class Dataset:
    corpus: list[dict[str, str]]
    queries: list[dict[str, str]]
    metadata: dict[str, dict]
    labels: Labels
    summary: dict
    annotations: dict[str, dict] | None = None
