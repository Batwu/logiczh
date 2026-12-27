"""OrLog semantic parsing and compilation of the authors' Boolean notation."""
import gc
import json
import logging
import re

from zhquest.io import atomic_json, digest
from ..resources import empty_device_cache
from .models import LoadedModel
from .orlog_prompts import PARSE_TEMPLATE


PARSER = "qwen3-causal-32b"
GENERATION = {"prefill": "```json\n", "max_new_tokens": 500, "enable_thinking": False, "do_sample": False}


def atom_names(atoms):
    """Repeated declarations share a predicate name, but each emits a fact."""
    return {atom: f"p{i}(doc)" for i, atom in enumerate(atoms, 1)}


def parse_orlog(parsed):
    """Compile the authors' Boolean syntax without changing the cached response."""
    atoms = parsed["atoms"]
    names = atom_names(atoms)
    expression = parsed["logical query"].strip().removesuffix(".").rstrip()
    balance = expression.count("(") - expression.count(")")
    if balance > 0:
        expression += ")" * balance
    elif balance < 0:
        expression = "(" * -balance + expression

    # Tokenize longest literals first. The grammar below gives standalone NOT priority.
    literals = "|".join(map(re.escape, sorted(atoms, key=len, reverse=True)))
    pattern = rf"\s*({literals}|AND|OR|NOT|\(|\))\s*"
    tokens = (t.strip() for t in re.findall(pattern, expression, re.I))
    token = next(tokens, None)

    def take():
        nonlocal token
        current = token
        token = next(tokens, None)
        return current

    def unary():
        item = take()
        if item and item.upper() == "NOT":
            return f"\\+({unary()})"
        if item == "(":
            body = disjunction()
            if take() != ")":
                raise ValueError("Missing ')'")
            return body
        if item in names:
            return names[item]
        raise ValueError(f"Expected an atom, got {item!r}")

    def conjunction():
        body = unary()
        while token and token.upper() == "AND":
            take()
            body = f"({body},{unary()})"
        return body

    def disjunction():
        body = conjunction()
        while token and token.upper() == "OR":
            take()
            body = f"({body};{conjunction()})"
        return body

    body = disjunction()
    if token is not None:
        raise ValueError(f"Unexpected token {token!r}")
    return atoms, body


def _compile_parse(parsed):
    atoms, body = parse_orlog(parsed)
    return {"parse": parsed, "atoms": atoms, "body": body}


PARSE_ERRORS = (ValueError, TypeError, KeyError, AttributeError, RecursionError)


def parse_queries(queries, cache, device, offline, lock):
    """Parse each query once across all candidate pools, before loading the judge."""
    parser = None
    results = {}
    try:
        for query in dict.fromkeys(queries):
            prompt = PARSE_TEMPLATE.replace("{query}", query)
            key = digest({"model": lock, "prompt": prompt, "generation": GENERATION})
            path = cache / f"{key}.json"
            try:
                results[query] = _compile_parse(json.loads(path.read_text(encoding="utf-8")))
            except (FileNotFoundError, *PARSE_ERRORS):
                if parser is None:
                    parser = LoadedModel(PARSER, "causal", device, offline, dtype="bfloat16")
                raw = parser.generate(prompt, **GENERATION)
                try:
                    match = re.search(r"```json\s*(\{.*?\})\s*```", raw, re.DOTALL)
                    if not match:
                        raise ValueError("Missing JSON block")
                    results[query] = _compile_parse(json.loads(match[1]))
                except PARSE_ERRORS as error:
                    results[query] = {"fallback": "invalid_parse", "error": str(error), "parse": raw}
                else:
                    atomic_json(path, results[query]["parse"])
            if len(results) % 25 == 0:
                logging.info("OrLog: prepared %d queries", len(results))
    finally:
        if parser is not None:
            del parser
            gc.collect()
            empty_device_cache(device)
    return results
