"""Lazy in-process adapters for the existing experiment hosts."""
from importlib import import_module
import logging

from .config import (DEFAULT_CONFIG, EXTENDED_CONFIG, MethodConfig, configure_environment,
                     load_agent_config, load_config)
from .registry import BASE, get_method
from .resources import device_scope


def arguments(cfg):
    """Translate one checked configuration without touching process-wide sys.argv."""
    spec = get_method(cfg.name)
    args = []

    def option(name, value):
        if value is not None:
            args.extend((name, str(value)))

    if cfg.name in BASE or spec.needs_candidates:
        path = cfg.config
        if path is None:
            path = DEFAULT_CONFIG if cfg.name in load_config()["systems"] else EXTENDED_CONFIG
        system = (cfg.backbone or "bm25") if spec.needs_candidates else cfg.name
        if system not in load_config(path)["systems"]:
            raise ValueError(f"{system} is absent from {path}")
        option("--config", path)
        if cfg.offline:
            args.append("--offline")
        if spec.needs_candidates:
            option("--base-systems", system)
            option("--methods", cfg.name)
            option("--top-k", cfg.top_k or spec.default_k)
            option("--base-dir", cfg.base_dir)
            option("--parser-device", cfg.parser_device)
        else:
            option("--systems", system)
    elif spec.annotated:
        if cfg.name != "setcomp-lsr":
            option("--systems", cfg.backbone or ("bge-base" if cfg.name == "itlr" else spec.backbones[0]))
        elif cfg.variant != "recursive-lao":
            option("--variants", cfg.variant)
    elif cfg.name == "logicol":
        if not cfg.checkpoint.is_dir():
            raise ValueError(f"Missing checkpoint directory: {cfg.checkpoint}")
        option("--checkpoint", cfg.checkpoint)
    else:
        agent = load_agent_config(cfg.name, cfg.config)
        if cfg.name == "abseeker":
            args.append(cfg.mode)
            system = cfg.backbone or "bm25"
            if system not in agent["systems"]:
                raise ValueError(f"Agent config does not include {system}")
            option("--system", system)
            option("--sample", cfg.sample)
            option("--endpoint", cfg.endpoint)
            option("--model-revision", cfg.model_revision)
            option("--model-tokenizer", cfg.model_tokenizer)
        elif cfg.mode != "run":
            args.append("--prepare-only" if cfg.mode == "prepare" else "--verify-sandbox")
        option("--config", cfg.config)
    if spec.interface in ("retrieval", "rerank"):
        option("--device", cfg.device)
    option("--output" if cfg.name == "abseeker" else "--output-dir", cfg.output)
    option("--runtime-batch-size" if cfg.name in BASE else "--batch-size", cfg.batch_size)
    option("--m3-smoke-per-template" if spec.family == "m3" else "--per-template", cfg.per_template)
    return args


class Method:
    """A prepared method binds one host. Each run owns a bounded device scope."""
    def __init__(self, config: MethodConfig):
        self.config = config
        self.spec = get_method(config.name)
        self._host = None
        self._args = None

    def prepare(self):
        if self._host is None:
            configure_environment()
            self._args = arguments(self.config)
            self._host = import_module(self.spec.entrypoint(self.config.variant)).main
        return self

    def run(self):
        self.prepare()
        # A CLI may configure the root logger. Do not send later runs to its log.
        root = logging.getLogger()
        handlers, level = list(root.handlers), root.level
        try:
            with device_scope():
                return self._host(self._args)
        finally:
            if not handlers:
                for handler in list(root.handlers):
                    root.removeHandler(handler)
                    handler.close()
                root.setLevel(level)

    def close(self):
        self._host = self._args = None

    def __enter__(self):
        return self.prepare()

    def __exit__(self, *exc):
        self.close()


def create_method(name, **settings):
    return Method(MethodConfig(name, **settings))
