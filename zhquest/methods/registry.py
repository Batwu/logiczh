"""Dependency-free method catalog. Backbones, routes and variants are not methods."""
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class MethodSpec:
    name: str
    family: str
    module: str
    default_k: int = 1000
    backbones: tuple[str, ...] = ()
    variants: tuple[str, ...] = ()
    routes: tuple[str, ...] = ("default",)

    @property
    def interface(self):
        return "retrieval" if self.family in ("lexical", "dense", "m3", "checkpoint") else self.family

    @property
    def annotated(self):
        return self.family == "composition"

    @property
    def needs_candidates(self):
        return self.family == "rerank"

    def entrypoint(self, variant=None):
        if variant is not None and variant not in self.variants:
            raise ValueError(f"Unsupported variant for {self.name}: {variant}")
        return "run_recursive_lao_zhquest_v3" if variant == "recursive-lao" else self.module


DENSE = ("bge-small", "bge-base", "bge-large", "qwen3-0.6b", "qwen3-4b", "qwen3-8b",
         "m-e5-large-instruct", "gte-qwen2-1.5b")
M3 = ("bge-m3-sparse", "bge-m3-dense", "bge-m3-colbert")
BASE = ("bm25", *DENSE, *M3)
ORIGINAL_SETCOMP = ("alpha", "beta", "cpt-paper-q2", "cpt-code-q2")
SETCOMP = (*ORIGINAL_SETCOMP, "recursive-lao")
RERANK_DEPTH = 50
RERANKERS = ("bge-reranker-v2-m3", "qwen3-reranker-4b", "nsir", "orlog")
_SPECS = (
    MethodSpec("bm25", "lexical", "run_experiment"),
    *(MethodSpec(key, "dense", "run_experiment") for key in DENSE),
    *(MethodSpec(key, "m3", "run_experiment") for key in M3),
    MethodSpec("logicol", "checkpoint", "run_logicol_zhquest_v3"),
    MethodSpec("booldecomposed", "composition", "run_booldecomposed_zhquest_v3",
               backbones=("bge-large", "bge-m3-dense")),
    MethodSpec("itlr", "composition", "run_itlr_zhquest_v3", backbones=(*DENSE, "bge-m3-dense")),
    MethodSpec("setcomp-lsr", "composition", "run_setcomp_lsr_zhquest_v3",
               backbones=("bge-m3-sparse",), variants=SETCOMP),
    MethodSpec("abseeker", "agent", "run_agent_search", 50, ("bm25",),
               routes=("rrf_visible", "rrf_backend", "agent_ranking")),
    MethodSpec("dci-agent-lite", "agent", "run_dci", 50),
    *(MethodSpec(key, "rerank", "run_rerank", RERANK_DEPTH, BASE) for key in RERANKERS),
)
METHODS = MappingProxyType({spec.name: spec for spec in _SPECS})
if len(METHODS) != len(_SPECS):
    raise ValueError("Duplicate method registration")


def get_method(name):
    try:
        return METHODS[name]
    except KeyError:
        raise ValueError(f"Unknown method: {name}") from None
