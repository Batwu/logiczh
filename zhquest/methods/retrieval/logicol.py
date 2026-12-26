"""Apply the exported LogiCoL text and weight contract to the shared dense pipeline."""
from dataclasses import dataclass
from pathlib import Path

from zhquest.io import digest
from ..resources import load_encoder, read_export
from .dense import DenseRetriever


@dataclass(frozen=True)
class Export:
    path: Path
    retrieval: dict
    files: dict
    revision: str

    @classmethod
    def inspect(cls, checkpoint):
        path = Path(checkpoint).resolve()
        retrieval, files = read_export(path)
        return cls(path, retrieval, files, digest(files))


class LogiCoL(DenseRetriever):
    @classmethod
    def from_export(cls, export, config, device, batch_size, folder, *, dataset_sha256, scope,
                    query_ids, sources):
        tokenizer, model = load_encoder(export.path, device)
        spec = {**export.retrieval, "dimension": model.config.hidden_size, "batch_size": batch_size}
        settings = {
            "checkpoint_sha256": export.revision, "files_sha256": export.files, "retrieval": export.retrieval,
            "dataset_sha256": dataset_sha256, "scope": scope, "top_k": config["top_k"],
            "query_ids_sha256": digest(query_ids), "device": device, "dtype": str(model.dtype),
            "dimension": spec["dimension"], "source_sha256": sources,
        }
        backend = cls("logicol", config, spec, device, tokenizer, model, folder, digest(settings),
                      dtype=settings["dtype"], checkpoint_sha256=export.revision)
        return backend, settings

    def build_index(self, documents):
        # Keep parity with logicol.data, including documents with an empty title.
        super().build_index([text.strip() for text in documents])
