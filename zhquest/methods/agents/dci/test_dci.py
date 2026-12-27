import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

import pyarrow.parquet as pq

from .prompt import adapt_prompt, configure_recorder, rpc_command
from zhquest.contracts import Dataset, Labels
from .macos import MacOSRuntime
from .runner import (agent_status, compact_trace, export_corpus, openai_base_url, parse_ranking,
                     query_results, retrieve, score_run)
from zhquest.methods.config import ROOT


class DCITests(unittest.TestCase):
    def test_ten_concurrent_queries_get_independent_sandboxes(self):
        config = json.loads((ROOT / "experiment_zhquest_v3_dci.json").read_text())
        self.assertEqual(config["max_concurrency"], 10)
        ready = Barrier(10, timeout=10)
        queries = [{"id": str(i), "text": "查询"} for i in range(10)]

        def simulate(command, **options):
            self.assertEqual(command[command.index("--max-concurrency") + 1], "1")
            folder = Path(command[2]).parent
            qid = json.loads((folder / "query.jsonl").read_text())["query_id"]
            ready.wait()
            result = folder / "official" / qid / "result.json"
            result.parent.mkdir(parents=True)
            result.write_text(json.dumps({"run_status": "completed", "launcher_returncode": 0}))
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = MacOSRuntime(root / "dci", root / "pi", root / "venv", root / "python", ())
            launch = Mock(side_effect=simulate)
            records = retrieve(root / "runs", queries, root / "corpus", None, config, native, native_runner=launch)
            self.assertEqual([r["status"] for r in records], ["completed"] * 10)
            profiles = {Path(call.args[0][2]) for call in launch.call_args_list}
            self.assertEqual(len(profiles), 10)
            self.assertTrue(all(p.name == "seatbelt.sb" and p.is_file() for p in profiles))

    def test_font_cache_is_copied_to_each_private_sandbox(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "fontlist-v390.json"
            cache.write_text("seed")
            native = MacOSRuntime(root, root, root, root, (), cache)
            for i in range(2):
                scratch = root / str(i)
                scratch.mkdir()
                env = native.environment(scratch)
                local = Path(env["MPLCONFIGDIR"]) / cache.name
                self.assertEqual(local.parent, scratch / "tmp/mpl")
                self.assertEqual(local.read_text(), "seed")
                local.write_text("local change")
            self.assertEqual(cache.read_text(), "seed")

    def test_attached_ranking_heading_and_prose(self):
        ids = {"Q1", "Q2"}
        for header in ("Searching now.Relevant Documents (ranked by relevance, most relevant first; maximum 50):",
                       "查询结束。**Relevant Documents:**", "已检索Relevant Documents (ranked by relevance):"):
            text = f"{header}\n1. Q2.txt\n2. Q1.txt\nExplanation: Q3.txt"
            self.assertEqual(parse_ranking(text, ids, 50), ["Q2", "Q1"])
        self.assertEqual(parse_ranking("No relevant documents found\n1. Q1.txt", ids, 50), [])

    def test_terminal_api_errors_override_official_success(self):
        result = dict(run_status="completed", launcher_returncode=0, final_text="")
        failed = dict(role="assistant", stopReason="error", errorMessage="400 Content Exists Risk")
        success = dict(role="assistant", stopReason="stop")
        for error, status in [("400 Content Exists Risk", "api_rejected"),
                              ("Provider finish_reason: content_filter", "api_rejected"),
                              ("connection failed", "agent_error")]:
            last = dict(failed, errorMessage=error)
            self.assertEqual(agent_status(result, 300, native=True, messages=[success, last]), status)
        self.assertEqual(agent_status(result, 300, native=True, messages=[failed, success]), "completed")
        self.assertEqual(agent_status(result, 300, native=True, messages=[success]), "completed")

    def test_refusal_is_saved_as_failure_without_replaying_on_resume(self):
        config = json.loads((ROOT / "experiment_zhquest_v3_dci.json").read_text())
        queries = [{"id": "q", "text": "查询"}]

        def refuse(command, **options):
            episode = Path(command[2]).parent / "official/q"
            episode.mkdir(parents=True)
            (episode / "result.json").write_text(json.dumps({
                "run_status": "completed", "launcher_returncode": 0,
                "final_text": "Relevant Documents\n1. Q1.txt",
            }))
            (episode / "conversation_full.json").write_text(json.dumps({
                "status": "completed", "messages": [
                    {"role": "assistant", "stopReason": "error", "errorMessage": "400 Content Exists Risk"}],
            }))
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = MacOSRuntime(root, root, root, root, ())
            launch = Mock(side_effect=refuse)
            for _ in range(2):
                records = retrieve(root / "runs", queries, root / "corpus", None, config, native,
                                   native_runner=launch)
                self.assertEqual(records[0]["status"], "api_rejected")
                self.assertEqual(records[0]["final_text"], "")
                result, = query_results(records, {"Q1"}, 50, None)
                self.assertEqual(result.status, "failed")
                self.assertEqual(result.diagnostics["execution_status"], "api_rejected")
            self.assertEqual(launch.call_count, 1)

    def test_rpc_entry_preserves_model_and_prompt(self):
        args = ["--model", "deepseek-v4-flash", "原始查询"]
        cmd = rpc_command(["uv", "run", "dci-agent-lite", *args])
        self.assertEqual(cmd[:4], ["uv", "run", "python", "-I"])
        self.assertEqual(cmd[5:], ["--rpc", *args])

    def test_official_recorder_keeps_tool_timing_usage_and_live_transcript(self):
        config = json.loads((ROOT / "experiment_zhquest_v3_dci.json").read_text())
        source = ROOT / "external" / ("DCI-Agent-Lite-" + config["dci_revision"]) / "src/dci/benchmark/pi_rpc_runner.py"
        if not source.is_file():
            self.skipTest("Pinned DCI checkout unavailable")
        spec = importlib.util.spec_from_file_location("test_dci_rpc", source)
        rpc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rpc)
        configure_recorder(rpc)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recorder = rpc.RunRecorder(
                output_dir=root, question="查询", package_dir=root, agent_dir=root, cwd=root,
                provider="deepseek", model=config["model"], tools="read,bash", max_turns=300,
                system_prompt_file=None, append_system_prompt_file=None,
                conversation_features=rpc.ConversationFeatures.from_dict({}), keep_session=False, resume=False,
            )
            call = {"toolName": "bash", "toolCallId": "c1"}
            messages = [
                {"role": "assistant", "usage": {"input": 8}, "content": [
                    {"type": "toolCall", "id": "c1", "name": "bash", "arguments": {"command": "rg 书"}}]},
                {"role": "toolResult", **call, "content": [{"type": "text", "text": "Q1.txt"}]},
            ]
            for event in [
                {"type": "turn_start"},
                {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "答"}},
                {"type": "message_end", "message": messages[0]},
                {"type": "tool_execution_start", **call},
                {"type": "tool_execution_end", **call, "isError": False},
                {"type": "message_end", "message": messages[1]},
            ]:
                recorder.record_event(event)
            full = root / "conversation_full.json"
            live = json.loads(full.read_text())
            self.assertEqual(live["messages"][-2], messages[0])
            self.assertEqual(live["messages"][-1]["content"], messages[1]["content"])
            self.assertIn("duration_seconds", live["messages"][-1]["tool_execution"])
            self.assertEqual(recorder.state["turn_count"], 1)
            self.assertEqual(recorder.state["assistant_text"], "答")
            self.assertFalse((root / "events.jsonl").exists())
            recorder.finalize(status="completed", final_text="Relevant Documents\n1. Q1.txt")
            (root / "result.json").write_text("{}")
            compact_trace(root)
            self.assertTrue((root / "result.json").is_file())
            self.assertEqual(json.loads(full.read_text())["final_text"], "Relevant Documents\n1. Q1.txt")
            for name in ("events.jsonl", "state.json", "latest_model_context.json", "conversation.json"):
                self.assertFalse((root / name).exists())

    def test_cleanup_preserves_unfinished_and_nonduplicate_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "result.json").write_text("{}")
            (root / "state.json").write_text("{}")
            (root / "conversation.json").write_text('{"extra": true}')
            full = root / "conversation_full.json"
            for text in ("{", '{"status":"running"}', '{"status":"failed"}'):
                full.write_text(text)
                compact_trace(root)
                self.assertTrue((root / "state.json").exists())
            full.write_text('{"status":"completed"}')
            compact_trace(root)
            self.assertTrue((root / "conversation.json").exists())

    def test_export_preserves_text_and_reuses_corpus(self):
        doc = {"id": "Q123", "title": "片名", "text": "首段\n\n次段"}
        with tempfile.TemporaryDirectory() as tmp:
            target = export_corpus(Path(tmp), [doc], "frozen")
            self.assertEqual((target / "Q123.txt").read_bytes(), "片名\n首段\n\n次段".encode())
            self.assertEqual(export_corpus(Path(tmp), [doc], "frozen"), target)
            with self.assertRaises(ValueError):
                export_corpus(Path(tmp), [{**doc, "id": "/corpus/Q123"}], "invalid")

    def test_ranking_checks_paths_deduplicates_and_ignores_explanation(self):
        final = (
            "**Relevant Documents**\n"
            "1. `/corpus/Q2.txt`\n2. ./Q2.txt\n3. /tmp/Q3.txt\n"
            "4. corpus/Q30.txt\n5. Q1.txt\n6. Q4.txt\n"
            "Explanation: evidence\n1. Q3.txt\n"
        )
        self.assertEqual(parse_ranking(final, {"Q1", "Q2", "Q3", "Q4"}, 2), ["Q2", "Q1"])
        self.assertEqual(parse_ranking(final, {"Q1", "Q2", "Q3", "Q4"}, 20), ["Q2", "Q1", "Q4"])

    def test_depth_is_shared_by_prompt_and_parser(self):
        limit = json.loads((ROOT / "experiment_zhquest_v3_dci.json").read_text())["max_ranked_documents"]
        self.assertEqual(limit, 50)
        footer = "Relevant Documents (ranked by relevance, most relevant first; maximum 20): list at most 20 documents;"
        self.assertEqual(adapt_prompt(footer + footer, limit), footer + footer.replace("20", "50"))
        with self.assertRaises(ValueError):
            adapt_prompt(footer, 51)
        docs = [f"Q{i}" for i in range(1, 55)]
        text = "Relevant Documents\n" + "\n".join(f"{i}. {doc}.txt" for i, doc in enumerate(docs, 1))
        self.assertEqual(parse_ranking(text, set(docs), limit), docs[:50])

    def test_native_absolute_corpus_paths_are_recognized(self):
        final = "\n".join([
            "Relevant Documents", "1. /var/test/corpus/Q1.txt", "2. /var/other/Q2.txt", "3. Q3.txt",
        ])
        self.assertEqual(parse_ranking(final, {"Q1", "Q2", "Q3"}, 20, Path("/var/test/corpus")), ["Q1", "Q3"])

    def test_official_placeholders_and_path_boundaries(self):
        text = "\n".join([
            "Relevant Documents:", "1. {corpus}/Q4.txt", "2. {/var/data}/Q2.txt",
            "3. {/corpus}/Q4.txt", "4. {/other}/Q1.txt", "5. ../Q1.txt",
            "6. {corpus}/../Q1.txt", "7. {corpus}/Q99.txt", "8. Q3.txt",
            "Explanation: sources", "1. Q1.txt",
        ])
        for final in (text, text.replace("\n", "\\n")):
            self.assertEqual(parse_ranking(final, {"Q1", "Q2", "Q3", "Q4"}, 50, Path("/var/data")),
                             ["Q4", "Q2", "Q3"])

    def test_only_the_output_examples_and_depth_change(self):
        query = "查询中原样保留 {corpus}/path/to/doc1.txt"
        examples = "\n".join(f"{i}. {{corpus}}/path/to/doc{i}.txt" for i in range(1, 4))
        text = (query + "\nRelevant Documents (ranked by relevance, most relevant first; maximum 20):\n"
                + examples + "\nlist at most 20 documents;")
        self.assertEqual(adapt_prompt(text, 50), text.replace(examples, "1. Q123.txt\n2. Q456.txt\n3. Q789.txt")
                         .replace("20", "50"))

    def test_only_known_native_shutdown_failure_keeps_completed_answers(self):
        stderr = "client.stop()\nself.proc.terminate()\nPermissionError: [Errno 1] Operation not permitted\n"
        result = dict(run_status="completed", launcher_returncode=1, launcher_stderr_tail=stderr,
                      final_text="Relevant Documents:\n1. Q1.txt")
        self.assertEqual(agent_status(result, 300, native=True), "completed_cleanup_error")
        self.assertEqual(agent_status(result, 300, native=False), "agent_error")
        for change in [dict(run_error="API failed"), dict(run_status="failed"), dict(final_text=""),
                       dict(launcher_stderr_tail="permission denied"), dict(launcher_returncode=2)]:
            self.assertEqual(agent_status({**result, **change}, 300, native=True), "agent_error")
        result["launcher_stderr_tail"] = "Reached max_turns=300; sent RPC abort\n" + stderr
        self.assertEqual(agent_status(result, 300, native=True), "turn_limit")

    def test_launch_and_evaluate_one_query_using_official_output_shape(self):
        config = json.loads((ROOT / "experiment_zhquest_v3_dci.json").read_text())
        query = {"id": "book:query", "text": "图书组合查询"}

        def complete(command, **options):
            self.assertEqual(options["timeout"], 1800)
            self.assertIn("--enable-ir", command)
            self.assertEqual(command[command.index("--max-turns") + 1], "300")
            self.assertEqual(command[command.index("--runtime-context-level") + 1], "level3")
            mounts = [command[i + 1] for i, flag in enumerate(command) if flag == "--mount"]
            self.assertEqual(mounts[0], f"type=bind,source={root / 'corpus'},target=/corpus,readonly")
            self.assertEqual(len(mounts), 2)
            query_dir = Path(mounts[1].removeprefix("type=bind,source=").removesuffix(",target=/run/query"))
            self.assertEqual(json.loads((query_dir / "query.jsonl").read_text()),
                             {"query_id": query["id"], "query": query["text"]})
            result = query_dir / "official" / query["id"] / "result.json"
            result.parent.mkdir(parents=True)
            result.write_text(json.dumps({
                "run_status": "completed", "launcher_returncode": 0, "turn_count": 2,
                "final_text": "Relevant Documents\n1. /corpus/Q2.txt\n2. Q2.txt\n3. Q1.txt",
            }))
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("zhquest.methods.agents.dci.runner.subprocess.run", side_effect=complete) as launch:
                records = retrieve(root / "runs", [query], root / "corpus", "test-image", config)
                self.assertEqual(records, retrieve(root / "runs", [query], root / "corpus", "test-image", config))
                self.assertEqual(launch.call_count, 1)
            data = Dataset([{"id": "Q1"}, {"id": "Q2"}], [query], {
                query["id"]: {"template_id": "Q1", "domain": "book", "has_not": False},
            }, Labels({query["id"]: {"Q2"}}, {}, {}, set()), {"dataset_sha256": "test"})
            score_run(root, records, data, [query], 50)
            self.assertEqual(pq.read_table(root / "ranking.parquet")["corpus_id"].to_pylist(), ["Q2", "Q1"])
            metrics = json.loads((root / "metrics.json").read_text())
            self.assertEqual(metrics["summary"]["ndcg_at_10"], 1.0)

    def test_timeout_removes_only_the_launched_container(self):
        config = json.loads((ROOT / "experiment_zhquest_v3_dci.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("zhquest.methods.agents.dci.runner.subprocess.run", side_effect=[
                subprocess.TimeoutExpired("docker run", 1800),
                subprocess.CompletedProcess("docker rm", 0),
            ]) as launch:
                record, = retrieve(root / "runs", [{"id": "q", "text": "查询"}], root / "corpus", "test", config)
            command = launch.call_args_list[0].args[0]
            self.assertEqual(launch.call_args_list[1].args[0],
                             ["docker", "rm", "-f", command[command.index("--name") + 1]])
            self.assertEqual(record["status"], "timeout")
            self.assertEqual(record["final_text"], "")

    def test_native_launch_uses_seatbelt_and_the_official_ir_entry(self):
        config = json.loads((ROOT / "experiment_zhquest_v3_dci.json").read_text())
        base_url = "https://example.test/v1"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = MacOSRuntime(root / "dci", root / "pi", root / "venv", root / "python",
                                  (Path("/usr/bin/true"),))
            launch = Mock(side_effect=subprocess.TimeoutExpired("native", 1800))
            record, = retrieve(root / "runs", [{"id": "q", "text": "查询"}], root / "corpus",
                               None, config, native, base_url, native_runner=launch)
            args = launch.call_args.args[0]
            self.assertEqual(args[:2], ["/usr/bin/sandbox-exec", "-f"])
            self.assertEqual(args[6:8], [str(native.dci / "scripts/bcplus_eval/run_bcplus_eval.py"), "50"])
            self.assertEqual(args[args.index("--corpus-dir") + 1], str(root / "corpus"))
            self.assertEqual(args[args.index("--max-turns") + 1], "300")
            agent_dir = Path(args[args.index("--agent-dir") + 1])
            provider = json.loads((agent_dir / "models.json").read_text())["providers"]["deepseek"]
            self.assertEqual(provider["baseUrl"], base_url)
            self.assertEqual(provider["api"], "openai-completions")
            self.assertEqual(provider["apiKey"], "OPENAI_API_KEY")
            self.assertEqual(provider["models"][0]["id"], "deepseek-v4-flash")
            self.assertEqual(args[args.index("--model") + 1], "deepseek-v4-flash")
            self.assertEqual(args[args.index("--provider") + 1], "deepseek")
            self.assertEqual(launch.call_args.kwargs["env"]["NODE_OPTIONS"], "--use-bundled-ca")
            self.assertEqual(launch.call_args.kwargs["timeout"], 1800)
            self.assertEqual(record["status"], "timeout")

    def test_openai_base_url_disallows_credentials_in_the_recorded_url(self):
        with patch.dict("os.environ", {"OPENAI_BASE_URL": "https://example.test/v1/"}):
            self.assertEqual(openai_base_url(), "https://example.test/v1")
        with patch.dict("os.environ", {"OPENAI_BASE_URL": "https://user:secret@example.test/v1"}):
            with self.assertRaises(ValueError):
                openai_base_url()


if __name__ == "__main__":
    unittest.main()
