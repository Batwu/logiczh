#!/usr/bin/env python3
"""BoolDecomposed with annotated set operations and ZhQuest 3.4 Base embeddings."""
from zhquest.methods.config import ROOT
from zhquest.methods.composition.cli import parse_args
from zhquest.evaluation.diagnostics import evaluate_removals
from zhquest.methods.composition.booldecomposed import (
    build_masks, rank_candidates, reference_candidates, reference_score, score_queries,
)
from zhquest.methods.composition.core import export_and_verify
from zhquest.methods.composition.dense import run_dense
from zhquest.methods.registry import get_method

SYSTEMS = get_method("booldecomposed").backbones

OUTPUT = ROOT / 'results/zhquest-3.4-booldecomposed-annotated-v1'


def main(argv=None):
    args = parse_args("booldecomposed", __doc__, argv)
    return run_dense("booldecomposed", OUTPUT, args.systems, args.per_template)


if __name__ == "__main__":
    main()
