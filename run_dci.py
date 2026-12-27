#!/usr/bin/env python3
"""Run official DCI-Agent-Lite IR with filesystem isolation and score on the host."""
from __future__ import annotations

import argparse
from pathlib import Path

from zhquest.methods.agents.dci.runner import openai_base_url, run
from zhquest.methods.config import DEFAULT_CONFIG, load_agent_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--image", default="zhquest-dci:read-grep")
    parser.add_argument("--tools-image", default="zhquest-dci-tools:read-grep")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--per-template", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--verify-sandbox", action="store_true", help="Check Docker isolation through Pi without model calls")
    args = parser.parse_args(argv)
    if args.per_template is not None and args.per_template < 1:
        parser.error("--per-template must be positive")
    try:
        config = load_agent_config("dci-agent-lite", args.config)
    except ValueError as exc:
        parser.error(str(exc))
    api_base_url = openai_base_url()
    if config["provider"] == "deepseek" and not (api_base_url or args.prepare_only or args.verify_sandbox):
        parser.error("Set OPENAI_BASE_URL to the DeepSeek Chat Completions base URL")
    return run(args, config, api_base_url)


if __name__ == "__main__":
    main()
