"""Shared settings for the existing JSON files and single-method runs."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

from .instructions import validate_query_prefix
from .registry import BASE, M3, get_method

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = "experiment_zhquest_v3.json"
EXTENDED_CONFIG = "experiment_zhquest_v3_extended.json"
AGENT_CONFIGS = {"abseeker": ROOT / "experiment_zhquest_v3_agent_search.json",
                 "dci-agent-lite": ROOT / "experiment_zhquest_v3_dci.json"}


def configure_environment():
    # Respect explicit user settings. Called before importing numerical backends.
    for key, value in {"HF_HOME": str(ROOT / ".cache/huggingface"), "HF_HUB_DISABLE_XET": "1",
                       "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "6",
                       "OPENBLAS_NUM_THREADS": "6"}.items():
        os.environ.setdefault(key, value)


def device_name(value):
    if not re.fullmatch(r"auto|cpu|mps|(?:cuda|npu)(?::[0-9]+)?", value):
        raise ValueError(f"Invalid device: {value}")
    return value


def positive(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def validate_systems(systems, allowed):
    if not systems or len(set(systems)) != len(systems) or not set(systems) <= set(allowed):
        raise ValueError(f"Empty, duplicate or unsupported systems: {systems}")


def load_config(path=DEFAULT_CONFIG, _parents=()):
    path = (ROOT / path).resolve()
    if path in _parents:
        raise ValueError(f"Cyclic config inheritance: {path}")
    config = json.loads(path.read_text())
    parent = config.pop("extends", None)
    if parent is not None:
        base = load_config(parent, (*_parents, path))
        config = {**base, **config, "systems": base["systems"] + config.get("systems", []),
                  "models": {**base["models"], **config.get("models", {})}}
    validate_systems(config["systems"], BASE)
    for key in ("top_k", "torch_threads", "query_block_size", "max_length"):
        positive(config[key], key)
    for name in config["systems"]:
        if name == "bm25":
            validate_query_prefix(name, config["bm25"])
            continue
        spec = config["models"].get(name, {})
        if not spec.get("model_id"):
            raise ValueError(f"Missing model_id for {name}")
        validate_query_prefix(name, spec)
        positive(spec.get("batch_size"), "batch_size")
        positive(spec.get("max_length", config["max_length"]), "max_length")
        if name in M3:
            if spec.get("m3_mode") != name.removeprefix("bge-m3-"):
                raise ValueError(f"Incorrect m3_mode for {name}")
        else:
            positive(spec.get("dimension"), "dimension")
            if spec.get("m3_mode") or spec.get("pooling") not in ("cls", "mean", "last_token"):
                raise ValueError(f"Invalid dense encoder settings for {name}")
    return config


def load_agent_config(name, path=None):
    spec = get_method(name)
    cfg = json.loads(Path(path or AGENT_CONFIGS[name]).read_text())
    if name == "dci-agent-lite":
        if positive(cfg["max_ranked_documents"], "max_ranked_documents") > spec.default_k:
            raise ValueError("max_ranked_documents must be between 1 and 50")
    else:
        validate_systems(cfg["systems"], spec.backbones)
        for key in ("visible_depth", "backend_depth"):
            positive(cfg[key], key)
    return cfg


@dataclass(frozen=True)
class MethodConfig:
    """One registered method. Use the native CLI for joint runs or specialized flags."""
    name: str
    config: Path | str | None = None
    backbone: str | None = None
    variant: str | None = None
    checkpoint: Path | str | None = None
    output: Path | None = None
    base_dir: Path | None = None
    top_k: int | None = None
    batch_size: int | None = None
    per_template: int | None = None
    device: str = "auto"
    parser_device: str | None = None
    offline: bool = False
    mode: str | None = None
    sample: str | None = None
    endpoint: str | None = None
    model_revision: str | None = None
    model_tokenizer: Path | None = None

    def __post_init__(self):
        spec = get_method(self.name)
        if self.variant is not None and self.variant not in spec.variants:
            raise ValueError(f"Unsupported variant for {self.name}: {self.variant}")
        if self.checkpoint is not None:
            object.__setattr__(self, "checkpoint", Path(self.checkpoint))
        device_name(self.device)
        if self.parser_device is not None:
            device_name(self.parser_device)
            if self.name not in ("orlog", "nsir"):
                raise ValueError("Only logic rerankers have a parser device")
        if self.backbone is not None and self.backbone not in spec.backbones:
            raise ValueError(f"Unsupported backbone for {self.name}: {self.backbone}")
        for key in ("top_k", "batch_size", "per_template"):
            if getattr(self, key) is not None:
                positive(getattr(self, key), key)
        if (self.name == "logicol") != (self.checkpoint is not None):
            raise ValueError("A local checkpoint is required exclusively for LogiCoL")
        if not spec.needs_candidates and any(x is not None for x in (self.top_k, self.base_dir, self.parser_device)):
            raise ValueError("Only rerankers accept top_k, base_dir and parser_device overrides")
        if self.top_k is not None and self.top_k < 10:
            raise ValueError("Rerank depth must be at least 10")
        if self.config is not None and (spec.annotated or self.name == "logicol"):
            raise ValueError("This method uses the frozen release configuration")
        if self.output is not None and (spec.annotated or self.name in BASE):
            raise ValueError("Output is fixed by the Base config or composition scope")
        if self.batch_size and spec.family not in ("dense", "m3", "checkpoint", "rerank"):
            raise ValueError("Batch size is not configurable for this method")
        if self.per_template and (spec.family in ("lexical", "dense") or self.name == "abseeker"):
            raise ValueError("This method does not support per_template")
        if (spec.annotated or spec.family == "agent" or self.name == "bm25") and self.device != "auto":
            if self.name != "bm25" or self.device != "cpu":
                raise ValueError("Device is determined by the backbone or external runtime")
        live = (self.endpoint, self.model_revision, self.model_tokenizer)
        if self.name == "abseeker":
            if self.output is None or self.mode not in ("replay", "run", "evaluate"):
                raise ValueError("ABSeeker requires an output directory and replay, run or evaluate mode")
            if self.sample not in (None, "smoke", "logic", "full"):
                raise ValueError("Unknown ABSeeker sample")
            if self.mode == "run" and not all(live):
                raise ValueError("Live ABSeeker requires endpoint, model_revision and model_tokenizer")
        elif self.name == "dci-agent-lite":
            if self.mode not in ("prepare", "verify", "run"):
                raise ValueError("DCI requires prepare, verify or run mode")
        elif self.mode is not None:
            raise ValueError("Only agents have a mode")
        if self.offline and self.mode == "run":
            raise ValueError("Live agents are incompatible with offline mode")
        if self.name != "abseeker" and self.sample is not None:
            raise ValueError("Only ABSeeker has a sample option")
        if (self.name != "abseeker" or self.mode != "run") and any(live):
            raise ValueError("Endpoint settings require live ABSeeker")
