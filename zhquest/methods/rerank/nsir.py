"""NS-IR with Chinese FOL generation, alignment and connective constraints."""
import functools

from ..cache import cached_generation
from ..retrieval.core import document_text
from .models import LoadedModel, load_parser


NSIR_FOL = """将给定中文文本转换为一阶逻辑。保留原文明确表达的事实、条件和否定作用域。
用具有中文语义的谓词名，使用 ¬、∧、∨、→、↔、∀、∃ 作为连接符或量词。只输出逻辑式。
示例：不是科幻片的法国电影
输出：法国电影(x) ∧ ¬科幻片(x)
文本："""

NSIR_OPERATOR_TEXT = {"¬": "非", "∧": "且", "∨": "或", "⊕": "异或",
                      "→": "→", "↔": "↔", "∀": "∀", "∃": "存在"}


def nsir_encoder_fol(fol):
    """Render operators in BGE's vocabulary and track their spans for CC."""
    parts = []
    operators = {}
    position = 0
    for char in fol:
        spelling = NSIR_OPERATOR_TEXT.get(char)
        if spelling is None:
            parts.append(char)
            position += 1
            continue
        parts.append(f" {spelling} ")
        operators[position + 1] = (position + 1 + len(spelling), -1 if char == "¬" else 1)
        position += len(spelling) + 2
    return "".join(parts), operators


def nsir_vectors(text_vectors, fol_vectors, connective_weights):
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
    aligned = torch.einsum("md,mn,nd,d->d", text, transport, fol, normalize(text[0], dim=0))
    weights = connective_weights[None, :].masked_fill(transport > 0, 0)
    attention = (text @ fol.T + weights * fol.square().sum(dim=1)).softmax(dim=0)
    constrained = (attention.T @ text + (attention * weights).sum(dim=0)[:, None] * fol).mean(dim=0)
    return torch.stack((normalize(aligned, dim=0), normalize(constrained, dim=0)))


class NSIR:
    def __init__(self, device, offline, cache, parser_device):
        self.parser = load_parser(parser_device, offline)
        self.encoder = LoadedModel("bge-large", "encoder", device, offline)
        self.cache = cache
        self.info = {"parser": self.parser.lock, "parser_device": parser_device,
                     "encoder": self.encoder.lock, "max_length": 512,
                     "scoring": "LA cosine plus CC cosine, each shifted to [0,1]", "transport": "EMD"}

    @functools.lru_cache(maxsize=2048)
    def represent(self, text, role):
        import torch

        fol = cached_generation(self.cache, self.parser, NSIR_FOL + f"\n类型：{role}\n" + text)
        if not fol:
            return None
        encoder_fol, operators = nsir_encoder_fol(fol)
        tok = self.encoder.tokenizer
        batch = tok([text, encoder_fol], truncation=True, max_length=512, padding=True, return_offsets_mapping=True,
                    return_tensors="pt")
        offsets = batch.pop("offset_mapping")
        fol_offsets = offsets[1, batch.attention_mask[1].bool()].tolist()
        retained_end = max(end for _, end in fol_offsets)
        # Only the first token of a fully retained operator receives its sign.
        signs = {start: sign for start, (end, sign) in operators.items() if end <= retained_end}
        connective = [signs.get(start, 0) if start < end else 0 for start, end in fol_offsets]
        batch = batch.to(self.encoder.device)
        with torch.inference_mode():
            hidden = self.encoder.model(**batch).last_hidden_state
            text_vectors, fol_vectors = (row[mask.bool()] for row, mask in zip(hidden, batch.attention_mask))
            weights = torch.tensor(connective, dtype=torch.float32, device=self.encoder.device)
            return nsir_vectors(text_vectors, fol_vectors, weights).cpu()

    def score(self, query, documents):
        q = self.represent(query, "检索查询")
        if q is None:
            return None, {"fallback": "empty_query_fol"}
        scores = []
        for doc in documents:
            d = self.represent(document_text(doc), "候选文档")
            if d is None:
                return None, {"fallback": "empty_document_fol", "document": doc["id"]}
            scores.append(float(((q * d).sum(dim=1) + 1).sum() / 2))
        return scores, {}

    def close(self):
        # The method-level LRU holds references to the encoder and parser through self.
        self.represent.cache_clear()
