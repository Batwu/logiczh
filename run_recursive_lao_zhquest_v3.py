#!/usr/bin/env python3
"""Recursive LAO with dynamic high-order document features on ZhQuest 3.4."""
from zhquest.methods.config import ROOT
from zhquest.methods.composition.cli import parse_args
from zhquest.methods.composition.recursive_lao import (
    compile_query, document_index as _document_index, dynamic_scores, reference_scores,
)
from zhquest.methods.composition.sparse import SYSTEM, run_sparse

OUTPUT = ROOT / 'results/zhquest-3.4-recursive-lao-v1'


def document_index(source, details, corpus, query_count, vocab, dataset):
    return _document_index(source, details, corpus, query_count, vocab, dataset, OUTPUT)


def main(argv=None):
    args = parse_args("setcomp-lsr", __doc__, argv, recursive=True)
    return run_sparse(OUTPUT, ("recursive-lao",), args.per_template)


if __name__ == "__main__":
    main()
