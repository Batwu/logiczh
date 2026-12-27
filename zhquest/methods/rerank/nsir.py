"""NS-IR with Chinese FOL generation, alignment and connective constraints."""
import functools

from ..encoding import model_max_length, pool_embeddings
from ..resources import load_dense, precision, resolve_model
from ..retrieval.core import document_text
from .nsir_fol import FOLFailure, SETTINGS, translate


ENCODER = "qwen3-4b"


def connective_signs(fol, offsets):
    """Give each operator to its first overlapping token, including byte-split symbols."""
    remaining = {i: -1 if char == "¬" else 1 for i, char in enumerate(fol) if char in "¬∧∨⊕→↔∀∃"}
    return [sum(remaining.pop(i, 0) for i in range(start, end)) for start, end in offsets]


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
    return torch.stack((normalize(aligned, dim=0), normalize(constrained, dim=0)))


class NSIR:
    def __init__(self, device, offline, config):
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
        self.batch_size = spec["batch_size"]
        self.pooling = spec["pooling"]
        self.info = {"parser": SETTINGS, "encoder": lock, "dtype": str(dtype),
                     "pooling": self.pooling, "dimension": spec["dimension"], "query_prefix": "",
                     "batch_size": self.batch_size, "max_length": self.max_length,
                     "fol_failure_policy": "failed_empty_ranking",
                     "scoring": "LA cosine plus CC cosine, each shifted to [0,1]", "transport": "EMD"}

    def _check_fol_length(self, fol):
        length = len(self.tokenizer.encode(fol, add_special_tokens=True, truncation=False, verbose=False))
        if length > self.max_length:
            raise FOLFailure("fol_too_long", f"FOL needs {length} tokens, encoder limit is {self.max_length}")

    @functools.lru_cache(maxsize=2048)
    def represent(self, text, role):
        import torch
        from torch.nn.functional import normalize

        fol, ref = translate(text, role, self.offline, check=self._check_fol_length)
        # Both sequences are unprefixed. Pool the original text before removing special tokens.
        inputs = [text, fol]
        vectors, offsets = [], []
        with torch.inference_mode():
            for start in range(0, len(inputs), self.batch_size):
                batch = self.tokenizer(
                    inputs[start:start + self.batch_size], add_special_tokens=True, padding=True,
                    truncation=True, max_length=self.max_length, return_tensors="pt",
                    return_offsets_mapping=True, return_special_tokens_mask=True,
                )
                spans = batch.pop("offset_mapping")
                content = batch["attention_mask"].bool() & ~batch.pop("special_tokens_mask").bool()
                batch = batch.to(self.device)
                hidden = self.model(**batch, return_dict=True).last_hidden_state
                if start == 0:
                    pooled = pool_embeddings(hidden, batch["attention_mask"], self.pooling)
                    sentence = normalize(pooled[0].float(), dim=0)
                for row, mask, positions in zip(hidden, content, spans):
                    vectors.append(row[mask.to(self.device)])
                    offsets.append(positions[mask])

            signs = connective_signs(fol, offsets[1].tolist())
            weights = torch.tensor(signs, dtype=torch.float32, device=self.device)
            return nsir_vectors(vectors[0], vectors[1], weights, sentence).cpu(), ref

    def score(self, query, documents):
        trace = {"document_fol": {}}
        document_id = None
        scores = []
        try:
            q, trace["query_fol"] = self.represent(query, "query")
            for doc in documents:
                document_id = doc["id"]
                d, ref = self.represent(document_text(doc), "document")
                trace["document_fol"][document_id] = ref
                scores.append(float(((q * d).sum(dim=1) + 1).sum() / 2))
        except FOLFailure as exc:
            trace["failure"] = {**exc.details, "document_id": document_id}
            return [], trace
        return scores, trace

    def close(self):
        # The method-level LRU holds references to the encoder through self.
        self.represent.cache_clear()
