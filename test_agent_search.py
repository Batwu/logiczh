import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent_search import clipped_pmrr, rankings, submit
from agent_search_native import NativeLoop, ReplayStream
from run_agent_search import Episode, Replay, compare, evaluate, metrics
from run_experiment import atomic_json, digest


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return type("Encoded", (), {"ids": list(map(ord, text))})()

    def decode(self, ids):
        return "".join(map(chr, ids))


class Retriever:
    def retrieve(self, queries, topk):
        return {"result": [[{"document": {"id": f"Q{i}"}, "score": 1 / i}
                            for i in range(1, 1 + topk)] for _ in queries]}


class AgentSearchTests(unittest.TestCase):
    def test_submissions_and_short_rankings(self):
        self.assertEqual(submit('<answer>{"ranked_doc_ids":["Q2","Q2","Q8",{}]}</answer>', {"Q2"}),
                         (["Q2"], "completed", 2, 1))
        self.assertEqual(submit("<answer>some prose</answer>", {})[1], "invalid_submission")
        self.assertEqual(metrics([], {"Q2"})["recall_at_50"], 0)
        self.assertGreater(clipped_pmrr({"Q2": 2}, {}, "Q2"), 0)
        self.assertEqual(clipped_pmrr({}, {}, "Q2"), 0)

    def test_replay_and_review_paths(self):
        tokenizer = Tokenizer()
        cfg = {"timeout": 60, "summary_tokens": 512,
               "backend_depth": 100, "visible_depth": 5, "snippet_tokens": 512}
        corpus = {f"Q{i}": {"title": f"文档{i}", "text": "中文样本"} for i in range(1, 101)}
        for mode in ("full", "summary"):
            runner = Episode(Replay("openseeker-v1", tokenizer), tokenizer, Retriever(), corpus, cfg, mode)
            runner.search(["样本", "样本"])
            runner.visit(["zhquest://doc/Q1"], "验证")
            record = {"searches": runner.searches, "reads": runner.reads,
                      "ranking": list(reversed(runner.visible)), "status": "completed",
                      "exploration_stop": "answer",
                      "input_tokens": 0, "output_tokens": 0, "seconds": 0}
            output = rankings(record)
            self.assertEqual(len(record["searches"]), 2)
            self.assertEqual(record["reads"][0]["status"], "completed")
            self.assertEqual("summary_response" in record["reads"][0], mode == "summary")
            self.assertEqual(output["agent_ranking"], ["Q5", "Q4", "Q3", "Q2", "Q1"])
            self.assertEqual(len(output["rrf_visible"]), 5)
            self.assertEqual(len(output["rrf_backend"]), 50)
            self.assertNotIn("Q6", output["rrf_visible"])
            self.assertIn("Q6", output["rrf_backend"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "traces").mkdir()
            for qid in ("a", "b"):
                atomic_json(folder / "traces" / f"{digest(qid)}.json", {
                    **record, "query_id": qid,
                })
            evidence = [{"pair_id": 1, "relevant_query": "a", "nonrelevant_query": "b",
                         "corpus_id": "Q1", "witness_supported": True}]
            args = (folder, {"queries": ["a", "b"], "pairs": [1]}, {"a": {"Q1"}, "b": {"Q2"}}, evidence)
            evaluate(*args)
            expected = (folder / "logic.csv").read_text()
            evaluate(*args)
            self.assertEqual(expected, (folder / "logic.csv").read_text())
            self.assertIn("rrf_visible,1,1,0.0,1.0", expected)
            self.assertNotIn("\nbase,", expected)

    def test_duplicate_queries_and_full_read(self):
        first = {"query": "A", "visible": [{"id": "Q2"}], "backend": [{"id": "Q2"}]}
        repeat = {"query": " A ", "visible": [{"id": "Q1"}], "backend": [{"id": "Q1"}]}
        self.assertEqual(rankings({"searches": [first, repeat], "ranking": []})["rrf_visible"], ["Q2"])
        tokenizer = Tokenizer()
        episode = Episode(Replay("abseeker", tokenizer), tokenizer, Retriever(),
                          {"Q1": {"title": "长文", "text": "长" * 300}},
                          {"timeout": 2}, "full")
        episode.visible["Q1"] = "长文"
        self.assertEqual(json.loads(episode.visit(["zhquest://doc/Q1"], "阅读"))[0]["text"], "长文\n" + "长" * 300)
        self.assertEqual(episode.reads[0]["status"], "completed")

    def test_bad_final_still_has_rrf(self):
        record = {"searches": [{"query": "A", "visible": [{"id": "Q1"}],
                                "backend": [{"id": "Q1"}, {"id": "Q2"}]}],
                  "ranking": submit("<answer>malformed</answer>", {"Q1"})[0]}
        self.assertEqual(rankings(record),
                         {"rrf_visible": ["Q1"], "rrf_backend": ["Q1", "Q2"], "agent_ranking": []})

    def test_compare_rejects_mismatched_reading_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = [root / "full", root / "summary"]
            for folder in folders:
                folder.mkdir()
                atomic_json(folder / "manifest.json", {
                    "dataset": {}, "queries": ["q"], "pairs": [], "pair_sha256": "test",
                    "mode": "replay", "config": {}, "loop": "native", "reading": folder.name,
                    "system": "bm25", "retriever": {}, "agent": "openseeker-v1",
                })
                for filename in ("comparison.csv", "logic.csv"):
                    (folder / filename).write_text("route\nbase\nagent_ranking\n", encoding="utf-8-sig")
            with self.assertRaisesRegex(ValueError, "reading"):
                compare(folders, root / "out")
            compare(folders[:1], root / "out")
            self.assertNotIn(",base\n", (root / "out" / "comparison.csv").read_text(encoding="utf-8-sig"))

    def test_native_loop_uses_upstream_stop_and_blocks_sandbox(self):
        root = Path(__file__).resolve().parent
        tokenizer = Tokenizer()
        cfg = json.loads((root / "experiment_zhquest_v3_agent_search.json").read_text())
        corpus = {f"Q{i}": {"title": f"文档{i}", "text": "正文"} for i in range(1, 101)}
        for agent, repo in (("openseeker-v1", "OpenSeeker"), ("openseeker-v2", "OpenSeeker"),
                            ("abseeker", "ABSeeker")):
            with self.subTest(agent=agent):
                upstream = root / "external" / repo
                if not upstream.is_dir():
                    self.skipTest("Check out the official source under external to verify native loops.")
                scripted = Replay(agent, tokenizer)
                episode = Episode(scripted, tokenizer, Retriever(), corpus, cfg, "full")
                stream = ReplayStream("文档", scripted)
                prompts = []

                def respond(current, payload):
                    prompt = payload["prompt"]
                    prompts.append(prompt)
                    if len(prompts) == 1:
                        self.assertNotIn("create_sandbox", prompt)
                    if len(prompts) == 2:
                        return SimpleNamespace(
                            raise_for_status=lambda: None, close=lambda: None,
                            iter_lines=lambda **_: iter([
                                ("data: " + json.dumps({"choices": [{"text": scripted.tool(
                                    "create_sandbox", {}), "finish_reason": "stop"}]})).encode()
                            ]),
                        )
                    return stream(current, payload)

                native = NativeLoop(agent, upstream, "full")
                result = native.run(episode, "文档", "http://localhost:1/v1", replay_post=respond)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(len(result["searches"]), 2)
                self.assertEqual(len(result["reads"]), 1)
                self.assertIn("Available tools are search and visit", prompts[2])
                self.assertNotIn("已展示文档：", prompts[-1])


if __name__ == "__main__":
    unittest.main()
