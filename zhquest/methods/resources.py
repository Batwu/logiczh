"""Lazy model factories. No inference libraries are imported at registry lookup."""
from contextlib import contextmanager
from contextvars import ContextVar
import gc
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from zhquest.io import atomic_json, file_sha
from .cache import cache_dir, directory_lock
from .config import ROOT, configure_environment, device_name


def resolve_model(system, spec, offline=False):
    configure_environment()
    from huggingface_hub import HfApi, snapshot_download

    system = spec.get("lock_key", system)
    lock_path = ROOT / "models.lock.json"

    def read_lock():
        return json.loads(lock_path.read_text()) if lock_path.is_file() else {}

    lock = read_lock()
    if system not in lock:
        if offline:
            raise RuntimeError(f"No frozen revision for {system}; run download first")
        with directory_lock(cache_dir("model-revisions")):
            lock = read_lock()
            if system not in lock:
                revision = HfApi().model_info(spec["model_id"], timeout=30).sha
                if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
                    raise ValueError("Invalid model revision")
                lock[system] = {"model_id": spec["model_id"], "revision": revision,
                                "resolved_at_utc": datetime.now(timezone.utc).isoformat()}
                atomic_json(lock_path, lock)
    entry = lock[system]
    if entry["model_id"] != spec["model_id"] or not re.fullmatch(r"[0-9a-f]{40}", entry["revision"]):
        raise ValueError("Invalid model revision lock")
    path = snapshot_download(
        spec["model_id"], revision=entry["revision"], local_files_only=offline,
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "vocab.txt", "merges.txt", "*.model",
                        *spec.get("extra_files", [])],
        max_workers=2,
    )
    return path, entry


_active_devices = ContextVar("active_devices", default=None)


@contextmanager
def device_scope():
    devices = set()
    token = _active_devices.set(devices)
    try:
        yield
    finally:
        _active_devices.reset(token)
        if devices:
            gc.collect()
            for device in devices:
                empty_device_cache(device)


def choose_device(requested):
    device = _select_device(requested)
    devices = _active_devices.get()
    if devices is not None and device != "cpu":
        devices.add(device)
    return device


def _select_device(requested):
    requested = device_name(requested)
    if requested == "cpu":
        return requested
    import torch
    kind, _, index = requested.partition(":")
    for name in ("mps", "cuda", "npu"):
        if kind not in ("auto", name):
            continue
        backend = getattr(torch.backends if name == "mps" else torch, name, None)
        if backend is not None and backend.is_available():
            if index and int(index) >= backend.device_count():
                raise RuntimeError(f"Device index unavailable: {requested}")
            return name if kind == "auto" else requested
    if kind != "auto":
        raise RuntimeError(f"{kind.upper()} requested but unavailable")
    return "cpu"


def precision(device, *, prefer_bf16=False):
    import torch
    if device == "cpu":
        return torch.float32
    if prefer_bf16 and device.startswith("cuda"):
        with torch.cuda.device(device if ":" in device else torch.cuda.current_device()):
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
    return torch.float16


def empty_device_cache(device):
    if device != "cpu":
        import torch
        backend = getattr(torch, device.split(":")[0])
        if ":" in device:
            with backend.device(device):
                backend.empty_cache()
        else:
            backend.empty_cache()


def load_m3(path, device, dtype):
    from FlagEmbedding import BGEM3FlagModel
    if dtype not in ("float32", "float16"):
        raise ValueError(f"Invalid BGE-M3 precision: {dtype}")
    return BGEM3FlagModel(path, devices=[device], use_fp16=dtype == "float16")


def load_dense(model_path, spec, device, dtype):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=spec.get("trust_remote_code", False),
        padding_side="left" if spec["pooling"] == "last_token" else "right",
    )
    attention = "eager" if device.startswith("npu") else "sdpa"
    model = AutoModel.from_pretrained(
        model_path, local_files_only=True, torch_dtype=dtype,
        trust_remote_code=spec.get("trust_remote_code", False),
        **({} if spec.get("trust_remote_code") else {"attn_implementation": attention}),
    ).to(device).eval()
    model.config.use_cache = False
    return tokenizer, model


def read_export(folder):
    """Validate the inference contract written by logicol.train.export."""
    for name in ("retrieval.json", "config.json", "tokenizer_config.json", "tokenizer.json"):
        if not (folder / name).is_file():
            raise ValueError(f"Missing {name} in {folder}. Use an exported epoch directory, not state/epoch-N.")
    retrieval = json.loads((folder / "retrieval.json").read_text())
    instruction = retrieval.get("instruction")
    expected = f"Instruct: {instruction}\nQuery:" if instruction else ""
    length = retrieval.get("max_length")
    if (not isinstance(instruction, str) or retrieval.get("query_prefix") != expected
            or retrieval.get("pooling") != "last_token" or retrieval.get("normalize") is not True
            or retrieval.get("document_format") != "title\ntext"
            or type(length) is not int or length < 1):
        raise ValueError("Invalid or unsupported LogiCoL retrieval.json")
    config = json.loads((folder / "config.json").read_text())
    if config.get("model_type") != "qwen3":
        raise ValueError("Expected a Qwen3 encoder")
    weights = folder / "model.safetensors"
    index = folder / "model.safetensors.index.json"
    if weights.is_file() == index.is_file():
        raise ValueError("Expected exactly one single-file or sharded safetensors export")
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(Path(name).name != name or not name.endswith(".safetensors")
                             or not (folder / name).is_file() for name in shards):
            raise ValueError("Invalid or incomplete safetensors shards")
    # Include tokenizer assets and every weight shard, even when an epoch is replaced in place.
    files = {p.name: file_sha(p) for p in sorted(folder.iterdir())
             if p.is_file() and p.suffix in {".json", ".safetensors", ".txt", ".model"}}
    return retrieval, files


def load_encoder(folder, device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Exported tokenizer has no padding or EOS token")
    dtype = precision(device, prefer_bf16=True)
    model, info = AutoModel.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, output_loading_info=True,
        torch_dtype=dtype, attn_implementation="eager" if device.startswith("npu") else "sdpa",
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Incompatible LogiCoL weights ({key}): {info[key]}")
    model.config.use_cache = False
    return tokenizer, model.to(device).eval()


MODEL_IDS = {
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    "qwen3-reranker-4b": "Qwen/Qwen3-Reranker-4B",
    "qwen2.5-instruct-32b": "Qwen/Qwen2.5-32B-Instruct",
    "qwen2.5-instruct-7b": "Qwen/Qwen2.5-7B-Instruct",
    "bge-large": "BAAI/bge-large-zh-v1.5",
}
LENGTHS = {"bge-reranker-v2-m3": 8192, "qwen3-reranker-4b": 8192}


class RerankerWeights:
    def __init__(self, key, kind, device, offline):
        configure_environment()
        from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        path, self.lock = resolve_model(key, {"model_id": MODEL_IDS[key], "extra_files": ["vocab.json"]}, offline)
        cls = {"causal": AutoModelForCausalLM, "classifier": AutoModelForSequenceClassification,
               "encoder": AutoModel}[kind]
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.padding_side = "left" if kind == "causal" else "right"
        self.model = cls.from_pretrained(path, local_files_only=True,
                                         torch_dtype=precision(device)).to(device).eval()
