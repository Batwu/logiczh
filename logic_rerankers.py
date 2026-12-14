"""Chinese adaptations of the NS-IR and OrLog author pipelines."""
import ast
import functools
import json
import re

from rerank_models import LoadedModel, cached_generation


ORLOG_PARSE = """将中文检索查询拆成原子谓词和布尔表达式。每个谓词用 p1、p2 等编号，描述候选实体应满足的一项事实。
在表达式中只使用谓词编号、and、or、not 和括号，保持否定作用域。输出一个 JSON 对象。
示例查询：在北京拍摄但不属于科幻类型的电影
示例输出：{"predicates":{"p1":"该候选是在北京拍摄的电影","p2":"该候选属于科幻类型"},"expression":"p1 and not p2"}
查询："""

NSIR_FOL = """将给定中文文本转换为一阶逻辑。保留原文明确表达的事实、条件和否定作用域。
用具有中文语义的谓词名，使用 ¬、∧、∨、→、↔、∀、∃ 作为连接符或量词。只输出逻辑式。
示例：不是科幻片的法国电影
输出：法国电影(x) ∧ ¬科幻片(x)
文本："""

NSIR_OPERATOR_TEXT = {"¬": "非", "∧": "且", "∨": "或", "⊕": "异或",
                      "→": "→", "↔": "↔", "∀": "∀", "∃": "存在"}


def parse_orlog(raw):
    try:
        parsed = json.loads(raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip())
        predicates = parsed["predicates"]
        formula = ast.parse(parsed["expression"], mode="eval").body
        if not 1 <= len(predicates) <= 16 or any(
            not re.fullmatch(r"p[1-9][0-9]*", key) or not isinstance(value, str) or not value.strip()
            for key, value in predicates.items()
        ):
            raise ValueError("Invalid predicate map")
        if len(list(ast.walk(formula))) > 80:
            raise ValueError("Expression too large")
        used = set()
        rules = []

        def visit(node):
            if isinstance(node, ast.Name) and node.id in predicates:
                used.add(node.id)
                return node.id
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                child = visit(node.operand)
                name = f"clause_{len(rules)}"
                rules.append(f"{name} :- \\+ {child}.")
            elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
                children = [visit(child) for child in node.values]
                name = f"clause_{len(rules)}"
                if isinstance(node.op, ast.And):
                    rules.append(f"{name} :- {', '.join(children)}.")
                else:
                    rules.extend(f"{name} :- {child}." for child in children)
            else:
                raise ValueError("Unsupported expression")
            return name

        root = visit(formula)
        if used != set(predicates):
            raise ValueError("Unused predicates")
    except (AttributeError, KeyError, SyntaxError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid OrLog parse") from exc
    return predicates, "\n".join([*rules, f"answer :- {root}.", "query(answer)."])


def problog_score(rules, probabilities):
    from problog import get_evaluatable
    from problog.program import PrologString

    facts = "\n".join(f"{value:.16g}::{key}." for key, value in probabilities.items())
    return next(iter(get_evaluatable().create_from(PrologString(facts + "\n" + rules)).evaluate().values()))


class OrLog:
    def __init__(self, device, offline, batch_size, cache, parser_device):
        self.parser = LoadedModel("qwen2.5-instruct-32b", "causal", parser_device, offline)
        self.judge = LoadedModel("qwen2.5-instruct-7b", "causal", device, offline)
        self.cache = cache
        self.batch_size = batch_size
        self.info = {"parser": self.parser.lock, "parser_device": parser_device,
                     "judge": self.judge.lock, "setting": "Parametric+",
                     "max_length": 2048, "aggregation": "ProbLog"}

    def score(self, query, documents):
        raw = cached_generation(self.cache, self.parser, ORLOG_PARSE + query)
        try:
            predicates, rules = parse_orlog(raw)
        except ValueError:
            return None, {"fallback": "invalid_parse", "parse": raw}
        tok = self.judge.tokenizer
        context_prefix = tok.encode("候选正文：", add_special_tokens=False)
        ids = []
        for doc in documents:
            context = tok.encode(doc["text"], add_special_tokens=False, truncation=True, max_length=2048)
            for predicate in predicates.values():
                suffix = tok.encode(f"\n候选标题：{doc['title']}\n待判断事实：{predicate}\n"
                                    "根据候选信息判断事实是否成立。只答 True 或 False。\n答案：",
                                    add_special_tokens=False)
                room = 2048 - len(context_prefix) - len(suffix)
                if room < 0:
                    raise ValueError("OrLog title and predicate exceed context budget")
                ids.append(context_prefix + context[:room] + suffix)
        values = []
        for start in range(0, len(ids), self.batch_size):
            values.extend(self.judge.binary_scores(ids[start:start + self.batch_size], "False", "True"))
        width = len(predicates)
        predicate_scores = [dict(zip(predicates, values[i:i + width])) for i in range(0, len(values), width)]
        return [problog_score(rules, row) for row in predicate_scores], {"parse": raw, "predicate_scores": predicate_scores}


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
        self.parser = LoadedModel("qwen2.5-instruct-32b", "causal", parser_device, offline)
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
            d = self.represent(doc["title"] + "\n" + doc["text"], "候选文档")
            if d is None:
                return None, {"fallback": "empty_document_fol", "document": doc["id"]}
            scores.append(float(((q * d).sum(dim=1) + 1).sum() / 2))
        return scores, {}
