#!/usr/bin/env python3
"""Score C-SCIR annotated queries with BoolDecomposed, ITLR or Set-Comp LSR."""
import argparse
import logging

from zhquest.methods.config import ROOT
from zhquest.methods.registry import ORIGINAL_SETCOMP, SETCOMP, get_method
from zhquest.methods.composition.dense import run_dense
from zhquest.methods.composition.sparse import run_sparse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    methods = parser.add_subparsers(dest="method", required=True)
    for name in ("booldecomposed", "itlr", "setcomp-lsr"):
        command = methods.add_parser(name)
        command.add_argument("--per-template", type=int, help="Sample N queries per supported template")
        if name == "setcomp-lsr":
            command.add_argument("--variants", nargs="+", choices=SETCOMP, default=ORIGINAL_SETCOMP)
        else:
            systems = get_method(name).backbones
            command.add_argument("--systems", nargs="+", choices=systems,
                                 default=["bge-base"] if name == "itlr" else systems)
    args = parser.parse_args(argv)
    if args.per_template is not None and args.per_template < 1:
        parser.error("--per-template must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    results = ROOT / "results"
    if args.method == "setcomp-lsr":
        recursive = "recursive-lao" in args.variants
        if recursive and len(args.variants) != 1:
            parser.error("Run recursive-lao separately because it covers all twelve templates")
        folder = "zhquest-3.4-recursive-lao-v3" if recursive else "zhquest-3.4-setcomp-lsr-v3"
        return run_sparse(results / folder, args.variants, args.per_template)
    return run_dense(args.method, results / f"zhquest-3.4-{args.method}-annotated-v1",
                     args.systems, args.per_template)


if __name__ == "__main__":
    main()
