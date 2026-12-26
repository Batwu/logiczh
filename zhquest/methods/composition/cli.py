"""Shared flags for the four existing command-line entry points."""
import argparse
import logging

from ..registry import ORIGINAL_SETCOMP, get_method


def parse_args(method, description, argv, *, recursive=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--per-template", type=int, help="Sample N queries per template over the full corpus")
    if method != "setcomp-lsr":
        systems = get_method(method).backbones
        parser.add_argument("--systems", nargs="+", choices=systems,
                            default=["bge-base"] if method == "itlr" else systems)
    elif not recursive:
        parser.add_argument("--variants", nargs="+", choices=ORIGINAL_SETCOMP, default=ORIGINAL_SETCOMP)
    args = parser.parse_args(argv)
    if args.per_template is not None and args.per_template < 1:
        parser.error("--per-template must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return args
