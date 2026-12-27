"""OrLog Parametric+ on frozen C-SCIR candidate pools."""
from itertools import islice
import json

from ..config import ROOT
from .models import LoadedModel
from .orlog_parser import GENERATION, PARSER, atom_names, parse_queries
from .orlog_prompts import PARSE_TEMPLATE, TRUTH_TEMPLATE

JUDGE = "qwen3-causal-8b"
MAX_LENGTH = 32768
LABELS = [" False", " True"]


class StatementTooLong(ValueError):
    def __init__(self, document_id):
        super().__init__("OrLog statement exceeds the model context")
        self.document_id = document_id


def problog_score(body, atoms, probabilities):
    from problog import get_evaluatable
    from problog.program import PrologString

    names = atom_names(atoms)
    facts = "\n".join(f"{probabilities[atom]:.6f}::{names[atom]}." for atom in atoms)
    program = PrologString(f"{facts}\nresult :- {body}.\nquery(result).")
    return next(iter(get_evaluatable().create_from(program).evaluate().values()))


def judgment_inputs(tokenizer, documents, atoms):
    for doc in documents:
        for atom in atoms:
            statement = atom.replace("{x}", doc["title"])
            prompt = TRUTH_TEMPLATE.format(text=doc["text"], statement=statement)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) > MAX_LENGTH:
                # Preserve the complete proposition and truth question at the right edge.
                suffix = TRUTH_TEMPLATE.format(text="", statement=statement)
                tail = tokenizer.encode(suffix, add_special_tokens=False)
                if len(tail) > MAX_LENGTH:
                    raise StatementTooLong(doc.get("id"))
                ids = ids[:MAX_LENGTH - len(tail)] + tail
            yield ids


class OrLog:
    def __init__(self, device, offline, batch_size, cache, parser_device):
        self.device = device
        self.offline = offline
        self.batch_size = batch_size
        self.cache = cache
        self.parser_device = parser_device
        self.judge = None
        # Cache hits must not require even a local snapshot of the 32B weights.
        locks = json.loads((ROOT / "models.lock.json").read_text())
        self.info = {"parser": locks[PARSER], "parser_device": parser_device, "judge": locks[JUDGE],
                     "setting": "Parametric+", "dtype": "bfloat16", "generation": GENERATION,
                     "parse_template": PARSE_TEMPLATE, "truth_template": TRUTH_TEMPLATE, "labels": LABELS,
                     "max_length": MAX_LENGTH, "aggregation": "ProbLog", "fact_decimals": 6,
                     "position_ids": "attention_mask", "boolean_parser": "OrLog-f8c29aa"}

    def prepare(self, queries):
        self.parses = parse_queries(queries, self.cache, self.parser_device, self.offline, self.info["parser"])
        if any("body" in row for row in self.parses.values()):
            self.judge = LoadedModel(JUDGE, "causal", self.device, self.offline, dtype="bfloat16")
            self.label_ids = [self.judge.tokenizer.encode(s, add_special_tokens=False)[0] for s in LABELS]

    def score(self, query, documents):
        from problog.errors import InstallError, ProbLogError

        parsed = self.parses[query]
        if "fallback" in parsed:
            return None, parsed
        atoms = parsed["atoms"]
        # The official estimator reuses a statement's probability, even when
        # the program declares the corresponding fact more than once.
        statements = atom_names(atoms)
        inputs = judgment_inputs(self.judge.tokenizer, documents, statements)
        values = []
        try:
            while batch := list(islice(inputs, self.batch_size)):
                values.extend(self.judge.binary_probabilities(batch, self.label_ids, position_from_mask=True))
        except StatementTooLong as error:
            return None, {"parse": parsed["parse"], "fallback": "statement_too_long",
                          "document_id": error.document_id, "error": str(error)}
        width = len(statements)
        rows = [dict(zip(statements, values[i:i + width])) for i in range(0, len(values), width)]
        trace = {"parse": parsed["parse"], "predicate_scores": rows}
        try:
            scores = [problog_score(parsed["body"], atoms, row) for row in rows]
        except InstallError:
            raise
        except (ProbLogError, ValueError, ArithmeticError, RecursionError) as error:
            return None, {**trace, "fallback": "problog_error", "error": str(error)}
        return scores, trace
