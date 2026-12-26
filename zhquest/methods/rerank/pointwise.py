"""Length-sorted cross-query batches for BGE classification and Qwen3 yes/no ranking."""
from array import array
from itertools import islice
import logging
import time

from ..instructions import TASK_INSTRUCTION as INSTRUCTION
from ..resources import LENGTHS, empty_device_cache
from ..retrieval.core import document_text
from .models import LoadedModel


QWEN_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and '
               'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class PointwiseReranker:
    def __init__(self, method, device, offline, batch_size):
        self.method = method
        self.batch_size = batch_size
        self.max_length = LENGTHS[method]
        self.classifier = method.startswith("bge-")
        self.loaded = LoadedModel(method, "classifier" if self.classifier else "causal", device, offline)
        self.info = {"model": self.loaded.lock, "max_length": self.max_length,
                     "instruction": None if self.classifier else INSTRUCTION}
        if not self.classifier:
            tok = self.loaded.tokenizer
            self.prefix = tok.encode(QWEN_PREFIX, add_special_tokens=False)
            self.suffix = tok.encode(QWEN_SUFFIX, add_special_tokens=False)

    def _tokenize(self, pairs):
        tok = self.loaded.tokenizer
        if self.classifier:
            queries, texts = map(list, zip(*pairs))
            return tok(queries, texts, truncation=True, max_length=self.max_length,
                       return_attention_mask=False)["input_ids"]
        prompts = [f"<Instruct>: {INSTRUCTION}\n<Query>: {q}\n<Document>: {text}" for q, text in pairs]
        ids = tok(prompts, add_special_tokens=False, truncation=True, return_attention_mask=False,
                  max_length=self.max_length - len(self.prefix) - len(self.suffix))["input_ids"]
        return [self.prefix + row + self.suffix for row in ids]

    def _forward(self, ids):
        import torch

        if not self.classifier:
            return self.loaded.binary_scores(ids, "no", "yes")
        inputs = self.loaded.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
        with torch.inference_mode():
            return self.loaded.model(**inputs.to(self.loaded.device)).logits.float().flatten().tolist()

    def score_batches(self, pairs):
        """Yield original pair indices, scores and amortized seconds per pair."""
        import torch

        pairs = iter(pairs)
        started = time.monotonic()
        # Compact token storage for the full pool. Pad only the current inference batch.
        encoded = []
        while chunk := list(islice(pairs, 128)):
            encoded.extend(array("I", row) for row in self._tokenize(chunk))
        if not encoded:
            return
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]), reverse=True)
        preparation = (time.monotonic() - started) / len(order)
        size = self.batch_size
        start = 0
        last_log = time.monotonic()
        while start < len(order):
            started = time.monotonic()
            while True:
                indices = order[start:start + size]
                try:
                    # The longest batch probes memory. Keep its scores on success.
                    scores = self._forward([encoded[i].tolist() for i in indices])
                    break
                except RuntimeError as exc:
                    oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
                    if not oom or len(indices) == 1:
                        raise
                    size = len(indices) // 2
                empty_device_cache(self.loaded.device)
                logging.warning("%s: reducing batch size to %d after OOM", self.method, size)
            for i in indices:
                encoded[i] = None
            start += len(indices)
            now = time.monotonic()
            if now - last_log >= 20 or start == len(order):
                logging.info("%s: scored %d/%d pairs", self.method, start, len(order))
                last_log = now
            yield indices, scores, preparation + (now - started) / len(indices)

    def score(self, query, documents):
        scores = [None] * len(documents)
        for indices, values, _ in self.score_batches((query, document_text(doc)) for doc in documents):
            for index, value in zip(indices, values, strict=True):
                scores[index] = value
        return scores, {}
