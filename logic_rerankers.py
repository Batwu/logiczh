"""Compatibility imports for the Chinese NS-IR and OrLog adapters."""
from zhquest.methods.cache import cached_generation
from zhquest.methods.rerank.models import LoadedModel
from zhquest.methods.rerank.nsir import NSIR, NSIR_FOL, NSIR_OPERATOR_TEXT, nsir_encoder_fol, nsir_vectors
from zhquest.methods.rerank.orlog import ORLOG_PARSE, OrLog, parse_orlog, problog_score
