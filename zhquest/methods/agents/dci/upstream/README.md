# DCI-Agent-Lite sources for C-SCIR

The two MIT notices in this directory apply to the corresponding excerpts and adaptations.

| Source | Code retained here |
| --- | --- |
| [DCI-Agent-Lite at 271f37e71f053bf0c99c05ce6d2fb53b841d922e](https://github.com/DCI-Agent/DCI-Agent-Lite/tree/271f37e71f053bf0c99c05ce6d2fb53b841d922e) · [MIT](LICENSE-DCI) | `scripts/bcplus_eval/run_bcplus_eval.py` supplies the IR template in [prompt.py](../prompt.py), both parsing functions in [parser.py](../parser.py) and usage aggregation rules. `src/dci/benchmark/pi_rpc_runner.py` supplies the one-prompt RPC protocol, turn limit and transcript conventions in [rpc.py](../rpc.py) and [recorder.py](../recorder.py). |
| [DCI Pi fork at a6be5eb4cce278de31ac05792af3dfc0883215dc](https://github.com/jdf-prog/pi-mono/tree/a6be5eb4cce278de31ac05792af3dfc0883215dc) · [MIT](LICENSE-PI) | From `packages/coding-agent/src`, retain `core/compaction/micro-compact.ts` and `modes/rpc/jsonl.ts`. [context.ts](../pi/src/context.ts) extracts level3 from `core/settings-manager.ts` and `core/agent-session.ts`. [grep.ts](../pi/src/tools/grep.ts) adapts `core/tools/grep.ts` for a fixed ripgrep executable, read-only QID paths and explicit option termination. [rpc-mode.ts](../pi/src/rpc-mode.ts) keeps prompt/abort, ordered streaming text and completed messages, with flow control. |

The [lockfile](../pi/package-lock.json) pins the shared Pi packages at 0.65.0. Pi creates the agent session, system prompt, tool definitions, parallel tool loop and OpenAI-compatible requests. The local [session](../pi/src/agent-session.ts) registers only the C-SCIR read/grep definitions, DCI level3 and the DeepSeek thinking override. It loads no user extensions or project instructions. The system prompt's Pi documentation paths reflect the installed package location.

The general Pi provider reports cached input via `cached_tokens`. The DCI fork also splits out `cache_write_tokens` for providers that return that optional field. Such providers can report a different cache read/write split here. The benchmark uses the resulting document order for scoring.

The Python host substitutes C-SCIR sampling, per-query checkpoints and shared offline scoring for the original task loaders, QA judge, local nDCG and plots. RPC retains the concatenated text deltas. Submission protocol v3 scores the final assistant message so intermediate drafts cannot replace a missing submission. The IR instructions adapt tool references, corpus layout, file examples and requested depth, and request an explicit empty array for no matches. The host records invalid and truncated submissions separately. No checkout under `external/` is required for building or running the method.
