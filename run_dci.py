#!/usr/bin/env python3
"""Run official DCI-Agent-Lite IR with filesystem isolation and score on the host."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import subprocess

from dci_macos import check_macos, run_native
from zhquest.methods.agents.dci import (
    docker_image, export_corpus, openai_base_url, parse_ranking, require_api_key, retrieve, run, score_run,
)
from zhquest.methods.config import AGENT_CONFIGS, ROOT, load_agent_config


def run_query(work, query, corpus_dir, image_id, config, native=None, api_base_url=None):
    """Compatibility entry for one resumable DCI launch."""
    return retrieve(work, [query], corpus_dir, image_id, config, native, api_base_url,
                    native_runner=run_native)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=AGENT_CONFIGS["dci-agent-lite"])
    parser.add_argument("--backend", choices=("macos", "docker"),
                        default="macos" if sys.platform == "darwin" else "docker")
    parser.add_argument("--image", default="zhquest-dci:fixed")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--per-template", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--verify-sandbox", action="store_true", help="Check native filesystem isolation for each selected query")
    args = parser.parse_args(argv)
    if args.per_template is not None and args.per_template < 1:
        parser.error("--per-template must be positive")
    if args.verify_sandbox and args.backend != "macos":
        parser.error("--verify-sandbox is for the macOS backend")
    if args.backend == "macos" and not args.prepare_only:
        check_macos()
    try:
        config = load_agent_config("dci-agent-lite", args.config)
    except ValueError as exc:
        parser.error(str(exc))
    api_base_url = openai_base_url()
    if api_base_url and config["provider"] != "openai":
        parser.error("OPENAI_BASE_URL requires the openai provider")
    return run(args, config, api_base_url, image_resolver=docker_image, native_runner=run_native)


if __name__ == "__main__":
    main()
