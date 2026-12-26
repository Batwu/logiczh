"""Run a LogiCoL weight export with the matching Qwen3-Embedding baseline."""
from dataclasses import dataclass
import json
from pathlib import Path

from zhquest.io import digest
from ..instructions import TASK_INSTRUCTION
from ..resources import read_export
from .dense import load_retriever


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

    def backbone(self, config):
        dimension = json.loads((self.path / "config.json").read_text()).get("hidden_size")
        for system in ("qwen3-0.6b", "qwen3-4b"):
            if config["models"][system]["dimension"] == dimension:
                return system
        raise ValueError(f"Unsupported LogiCoL hidden size: {dimension}. Expected Qwen3-Embedding 0.6B or 4B")


def load_logicol(export, config, documents, queries, output, device, batch_size=None):
    system = export.backbone(config)
    backend = load_retriever(system, config, documents, queries, output, device, offline=True,
                             runtime_batch_size=batch_size, export=export)
    spec = config["models"][system]
    settings = {
        "checkpoint_sha256": export.revision, "files_sha256": export.files,
        "backbone": system, "model": backend.details["model"],
        "training_retrieval": export.retrieval,
        "retrieval": {"instruction": TASK_INSTRUCTION, "query_prefix": spec["query_prefix"],
                      "pooling": spec["pooling"], "normalize": True, "max_length": backend.details["max_length"],
                      "padding_side": backend.tokenizer.padding_side, "document_format": "title\ntext",
                      "default_batch_size": spec["batch_size"]},
        "device": backend.device, "dtype": backend.details["dtype"], "dimension": spec["dimension"],
        "top_k": config["top_k"], "encoding_signature": backend.signature,
    }
    return backend, settings
