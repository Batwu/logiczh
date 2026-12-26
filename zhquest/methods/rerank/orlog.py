"""OrLog Parametric+ with a Chinese query parser, predicate judge and ProbLog."""
import ast
import json
import re

from ..cache import cached_generation
from .models import LoadedModel, load_parser


ORLOG_PARSE = """将中文检索查询拆成原子谓词和布尔表达式。每个谓词用 p1、p2 等编号，描述候选实体应满足的一项事实。
在表达式中只使用谓词编号、and、or、not 和括号，保持否定作用域。输出一个 JSON 对象。
示例查询：在北京拍摄但不属于科幻类型的电影
示例输出：{"predicates":{"p1":"该候选是在北京拍摄的电影","p2":"该候选属于科幻类型"},"expression":"p1 and not p2"}
查询："""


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
        self.parser = load_parser(parser_device, offline)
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
