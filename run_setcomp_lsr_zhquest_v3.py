#!/usr/bin/env python3
"""Zero-shot Set-Comp LSR with BGE-M3 Sparse and frozen ZhQuest 3.4 annotations."""
from zhquest.methods.config import ROOT
from zhquest.methods.composition.cli import parse_args
from zhquest.methods.composition.setcomp import (
    TEMPLATE_SHAPES, compose, cpt_scores, explicit_cpt, supported_queries, tree_shape,
)
from zhquest.methods.composition.sparse import SYSTEM, run_sparse

OUTPUT = ROOT / 'results/zhquest-3.4-setcomp-lsr-v3'


def main(argv=None):
    args = parse_args("setcomp-lsr", __doc__, argv)
    return run_sparse(OUTPUT, args.variants, args.per_template)


if __name__ == "__main__":
    main()
