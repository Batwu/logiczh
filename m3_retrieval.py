"""Backward-compatible imports for the BGE-M3 retrieval implementation."""
from zhquest.methods.retrieval.m3 import (
    M3Retriever, colbert_block, colbert_scores, colbert_shard, document_representations,
    m3_rank_many, open_score_checkpoint, padded_vectors, reference_score, sparse_matrix,
)
