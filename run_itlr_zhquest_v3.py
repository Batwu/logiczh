#!/usr/bin/env python3
"""ITLR with annotated decomposition and frozen ZhQuest 3.4 Base documents."""
from zhquest.methods.config import ROOT
from zhquest.methods.composition.cli import parse_args
from zhquest.methods.composition.dense import run_dense
from zhquest.methods.composition.itlr import make_plans, reference_scores

OUTPUT = ROOT / 'results/zhquest-3.4-itlr-annotated-v1'


def main(argv=None):
    args = parse_args("itlr", __doc__, argv)
    return run_dense("itlr", OUTPUT, args.systems, args.per_template)


if __name__ == "__main__":
    main()
