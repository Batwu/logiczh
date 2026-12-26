"""Common index, query encoding and search interface for the 13 full-corpus methods."""
from .core import Ranking, Retriever, document_text, retrieve

__all__ = ["Ranking", "Retriever", "document_text", "retrieve"]
