"""NS-IR with Chinese FOL generation, alignment and connective constraints."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import logging

from ..encoding import model_max_length, pool_embeddings
from ..resources import empty_device_cache, load_dense, precision, resolve_model
from ..retrieval.core import document_text
from .nsir_fol import FOLFailure, SETTINGS, translate


ENCODER = "qwen3-4b"
COSINE_EPS = 1e-6


def connective_signs(fol, offsets, first_discarded=(0, 0)):
    """Weight only the last piece of each fully retained operator."""
    last_token = {}
    for token, (start, end) in enumerate(offsets):
        for pos in range(start, end):
            if fol[pos] in "¬∧∨⊕→↔∀∃":
                last_token[pos] = token
    # Qwen byte pieces can span the same character on both sides of the cut.
    for pos in range(*first_discarded):
        last_token.pop(pos, None)
    weights = [0] * len(offsets)
    for pos, token in last_token.items():
        weights[token] += -1 if fol[pos] == "¬" else 1
    return weights


def nsir_vectors(text_vectors, fol_vectors, connective_weights, sentence):
    """Adapt author utils.updated_embeddings with masked, offset-aligned connectives."""
    import numpy as np
    import ot
    import torch
    from torch.nn.functional import normalize

    text, fol = text_vectors.float(), fol_vectors.float()
    similarity = (normalize(text) @ normalize(fol).T + 1) / 2
    m, n = similarity.shape
    if m > 1 and n > 1:
        text_positions = torch.linspace(0, 1, m, device=text.device)
        fol_positions = torch.linspace(0, 1, n, device=text.device)
        similarity *= 1 - 0.2 * (text_positions[:, None] - fol_positions[None, :]).square()
    span = similarity.max() - similarity.min() + 1e-10
    cost = (similarity.max() - similarity) / span
    plan = ot.emd(np.full(m, 1 / m), np.full(n, 1 / n), cost.cpu().numpy().astype(np.float64))
    transport = torch.as_tensor(plan, dtype=torch.float32, device=text.device)
    aligned = torch.einsum("md,mn,nd,d->d", text, transport, fol, sentence)
    weights = connective_weights[None, :].masked_fill(transport > 0, 0)
    attention = (text @ fol.T + weights * fol.square().sum(dim=1)).softmax(dim=0)
    constrained = (attention.T @ text + (attention * weights).sum(dim=0)[:, None] * fol).mean(dim=0)
    return normalize(torch.stack((aligned, constrained)), dim=1, eps=COSINE_EPS)


class NSIR:
    def __init__(self, device, offline, config, batch_size=4, concurrency=10):
        import torch

        self.device = device
        self.offline = offline
        spec = config["models"][ENCODER]
        path, lock = resolve_model(ENCODER, spec, offline=offline)
        dtype = precision(device)
        torch.manual_seed(config["seed"])
        torch.set_num_threads(config["torch_threads"])
        self.tokenizer, self.model = load_dense(path, spec, device, dtype)
        self.max_length = model_max_length(config, spec)
        self.batch_size = batch_size
        self.concurrency = concurrency
        self.cache = OrderedDict()
        self.pooling = spec["pooling"]
        self.info = {"parser": SETTINGS, "encoder": lock, "dtype": str(dtype), "fol_concurrency": concurrency,
                     "pooling": self.pooling, "dimension": spec["dimension"], "query_prefix": "",
                     "batch_size": self.batch_size, "max_length": self.max_length,
                     "token_policy": "include_eos_last_complete_operator_piece", "cosine_eps": COSINE_EPS,
                     "fol_failure_policy": "base_fallback",
                     "scoring": "LA cosine plus CC cosine, each shifted to [0,1]", "transport": "EMD"}

    def _encode_group(self, indices, ids, signs):
        """Group similar lengths, then reunite each original text with its FOL for OT."""
        import torch
        from torch.nn.functional import normalize

        # Even rows are original texts, odd rows their formulas.
        rows = [j for i in indices for j in (2 * i, 2 * i + 1)]
        order = sorted(rows, key=lambda j: len(ids[j]), reverse=True)
        vectors, sentences = {}, {}
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                rows = order[start:start + self.batch_size]
                batch = self.tokenizer.pad({"input_ids": [ids[j] for j in rows]}, padding=True,
                                           return_tensors="pt").to(self.device)
                hidden = self.model(**batch, return_dict=True).last_hidden_state
                pooled = pool_embeddings(hidden, batch["attention_mask"], self.pooling)
                for j, row, sentence in zip(rows, hidden, pooled):
                    # Qwen is left-padded. Retain the whole unpadded sequence, including EOS.
                    vectors[j] = row[-len(ids[j]):]
                    if j % 2 == 0:
                        sentences[j] = normalize(sentence.float(), dim=0)

            results = {}
            for i in indices:
                weights = torch.tensor(signs[i], dtype=torch.float32, device=self.device)
                text = 2 * i
                results[i] = nsir_vectors(vectors[text], vectors[text + 1], weights, sentences[text]).cpu()
            return results

    def _encode(self, pending):
        """Tokenize each uncached sequence once. Bound token-level GPU storage to one group."""
        import torch

        keys = list(pending)
        texts = [seq for (_, text), (fol, _) in pending.items() for seq in (text, fol)]
        tokens = self.tokenizer(texts, add_special_tokens=True, truncation=True, max_length=self.max_length,
                                return_attention_mask=False)
        ids = tokens["input_ids"]
        signs = []
        for fol, encoding in zip(texts[1::2], tokens.encodings[1::2]):
            overflow = encoding.overflowing
            first_discarded = overflow[0].offsets[0] if overflow else (0, 0)
            signs.append(connective_signs(fol, encoding.offsets, first_discarded))
        lengths = [max(len(text), len(fol)) for text, fol in zip(ids[::2], ids[1::2])]
        order = sorted(range(len(keys)), key=lengths.__getitem__, reverse=True)
        start = 0
        while start < len(order):
            indices = order[start:start + self.batch_size]
            try:
                group = self._encode_group(indices, ids, signs)
            except RuntimeError as exc:
                oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
                if not oom or self.batch_size == 1:
                    raise
                self.batch_size = max(1, len(indices) // 2)
            else:
                for i, vector in group.items():
                    yield keys[i], vector
                start += len(indices)
                continue
            empty_device_cache(self.device)
            logging.warning("NS-IR: reducing batch size to %d after OOM", self.batch_size)

    def score(self, query, documents):
        trace = {"document_fol": {}}
        query_key = ("query", query)
        inputs = [(None, query_key)]
        inputs.extend((doc["id"], ("document", document_text(doc))) for doc in documents)
        pending, vectors = {}, {}
        # map yields in input order, so duplicate texts and errors keep their original document IDs.
        missing = dict.fromkeys(key for _, key in inputs if key not in self.cache)
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            lookup = map if self.offline or self.concurrency == 1 else pool.map
            translations = lookup(lambda key: translate(key[1], key[0], self.offline), missing)
            for document_id, key in inputs:
                if key in self.cache:
                    vectors[key], ref = self.cache[key]
                    self.cache.move_to_end(key)
                else:
                    if key not in pending:
                        try:
                            pending[key] = next(translations)
                        except FOLFailure as exc:
                            trace["fallback"] = exc.details["execution_status"]
                            trace["error"] = {**exc.details, "document_id": document_id}
                            return None, trace
                    ref = pending[key][1]
                if document_id is None:
                    trace["query_fol"] = ref
                else:
                    trace["document_fol"][document_id] = ref

        if pending:
            for key, vector in self._encode(pending):
                vectors[key] = vector
                self.cache[key] = (vector, pending[key][1])
                if len(self.cache) > 2048:
                    self.cache.popitem(last=False)
        q = vectors[query_key]
        return [float(((q * vectors[key]).sum(dim=1) + 1).sum() / 2) for _, key in inputs[1:]], trace

    def close(self):
        self.cache.clear()
