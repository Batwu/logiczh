"""Dispatch the configured Base systems and share one M3 pass across all its heads."""
from ..registry import get_method
from .bm25 import bm25_rank
from .core import document_text
from .dense import dense_rank
from .m3 import m3_rank_many


class BaseSearch:
    def __init__(self, inputs, systems, config, output, full_output, *, device, offline,
                 batch_size=None, benchmark_size=0, stop_after_shards=None):
        self.documents = [document_text(doc) for doc in inputs.corpus]
        self.queries = [query["text"] for query in inputs.queries]
        self.config = config
        self.output = output
        self.full_output = full_output
        self.options = dict(offline=offline, benchmark_size=benchmark_size, runtime_batch_size=batch_size)
        self.device = device
        self.stop_after_shards = stop_after_shards
        self.m3_systems = [key for key in systems if get_method(key).family == "m3"]
        self._joint = None

    def rank(self, system):
        family = get_method(system).family
        if family == "lexical":
            return bm25_rank(self.documents, self.queries, self.config)
        if family == "dense":
            return dense_rank(self.documents, self.queries, system, self.config, self.output,
                              self.device, **self.options)
        if family != "m3":
            raise ValueError(f"Not a Base retriever: {system}")
        if self.options["benchmark_size"]:
            return m3_rank_many(self.documents, self.queries, [system], self.config,
                                self.device, **self.options)[system]
        if self._joint is None:
            modes = sorted(self.config["models"][name]["m3_mode"] for name in self.m3_systems)
            self._joint = m3_rank_many(
                self.documents, self.queries, self.m3_systems, self.config, self.device,
                checkpoint=self.output / "m3-checkpoints" / "-".join(modes),
                document_cache=self.full_output / "m3-document-vectors",
                stop_after_shards=self.stop_after_shards, check_reference=True, **self.options,
            )
        return self._joint[system] if self._joint else None
