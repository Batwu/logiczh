"""General-purpose BGE classification and Qwen3 yes/no ranking."""
from ..instructions import TASK_INSTRUCTION as INSTRUCTION
from ..resources import LENGTHS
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
        self.loaded = LoadedModel(method, "classifier" if method.startswith("bge-") else "causal", device, offline)
        self.info = {"model": self.loaded.lock, "max_length": self.max_length,
                     "instruction": None if method.startswith("bge-") else INSTRUCTION}

    def score(self, query, documents):
        import torch

        tok = self.loaded.tokenizer
        scores = []
        for start in range(0, len(documents), self.batch_size):
            texts = [document_text(doc) for doc in documents[start:start + self.batch_size]]
            if self.method.startswith("bge-"):
                inputs = tok([query] * len(texts), texts, padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt").to(self.loaded.device)
                with torch.inference_mode():
                    scores.extend(self.loaded.model(**inputs).logits.float().flatten().tolist())
            else:
                prefix = tok.encode(QWEN_PREFIX, add_special_tokens=False)
                suffix = tok.encode(QWEN_SUFFIX, add_special_tokens=False)
                pairs = [f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {text}" for text in texts]
                ids = tok(pairs, add_special_tokens=False, truncation=True, return_attention_mask=False,
                          max_length=self.max_length - len(prefix) - len(suffix))["input_ids"]
                scores.extend(self.loaded.binary_scores([prefix + row + suffix for row in ids], "no", "yes"))
        return scores, {}
