import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow.parquet as pq

from dci_ir import adapt_prompt
from zhquest.contracts import Dataset, Labels
from dci_macos import MacOSRuntime
from zhquest.methods.agents.dci import export_corpus, openai_base_url, parse_ranking, retrieve, score_run
from zhquest.methods.config import ROOT


class DCITests(unittest.TestCase):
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

    def test_launch_and_evaluate_one_query_using_official_output_shape(self):
        config = json.loads((ROOT / "experiment_zhquest_v3_dci.json").read_text())
        query = {"id": "book:query", "text": "图书组合查询"}

        def complete(command, **options):
            self.assertEqual(options["timeout"], 5400)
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
            with patch("zhquest.methods.agents.dci.subprocess.run", side_effect=complete) as launch:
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
            with patch("zhquest.methods.agents.dci.subprocess.run", side_effect=[
                subprocess.TimeoutExpired("docker run", 5400),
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
            launch = Mock(side_effect=subprocess.TimeoutExpired("native", 5400))
            record, = retrieve(root / "runs", [{"id": "q", "text": "查询"}], root / "corpus",
                               None, config, native, base_url, native_runner=launch)
            args = launch.call_args.args[0]
            self.assertEqual(args[:2], ["/usr/bin/sandbox-exec", "-f"])
            self.assertEqual(args[6:8], [str(native.dci / "scripts/bcplus_eval/run_bcplus_eval.py"), "50"])
            self.assertEqual(args[args.index("--corpus-dir") + 1], str(root / "corpus"))
            self.assertEqual(args[args.index("--max-turns") + 1], "300")
            agent_dir = Path(args[args.index("--agent-dir") + 1])
            self.assertEqual(json.loads((agent_dir / "models.json").read_text()),
                             {"providers": {"openai": {"baseUrl": base_url}}})
            self.assertEqual(launch.call_args.kwargs["timeout"], 5400)
            self.assertEqual(record["status"], "timeout")

    def test_openai_base_url_disallows_credentials_in_the_recorded_url(self):
        with patch.dict("os.environ", {"OPENAI_BASE_URL": "https://example.test/v1/"}):
            self.assertEqual(openai_base_url(), "https://example.test/v1")
        with patch.dict("os.environ", {"OPENAI_BASE_URL": "https://user:secret@example.test/v1"}):
            with self.assertRaises(ValueError):
                openai_base_url()


if __name__ == "__main__":
    unittest.main()
