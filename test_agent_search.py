import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests

from agent_search import clipped_pmrr, rankings, submit
from agent_search_native import FINAL_RANKING, NativeLoop, ReplayStream
from run_agent_search import Episode, Replay, Runtime, compare, evaluate, metrics
from run_experiment import atomic_json, digest


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return type("Encoded", (), {"ids": list(map(ord, text))})()

    def decode(self, ids, skip_special_tokens=True):
        return "".join(map(chr, ids))


class Retriever:
    def retrieve(self, queries, topk):
        return {"result": [[{"document": {"id": f"Q{i}"}, "score": 1 / i}
                            for i in range(1, 1 + topk)] for _ in queries]}


def sse(*events):
    return SimpleNamespace(
        raise_for_status=lambda: None, close=lambda: None,
        iter_lines=lambda **_: iter([*(("data: " + json.dumps(event)).encode() for event in events),
                                     b"data: [DONE]"]),
    )


def completion(text):
    return sse({"choices": [{"text": text, "finish_reason": "stop"}]})


def http_error(message):
    response = requests.Response()
    response.status_code = 400
    response._content = json.dumps({"error": {"message": message}}).encode()
    response._content_consumed = True
    return response


class AgentSearchTests(unittest.TestCase):
    def native_episode(self, agent, **budgets):
        root = Path(__file__).resolve().parent
        upstream = root / "external" / ("ABSeeker" if agent == "abseeker" else "OpenSeeker")
        if not upstream.is_dir():
            self.skipTest("Check out the official source under external to verify native loops.")
        tokenizer = Tokenizer()
        cfg = json.loads((root / "experiment_zhquest_v3_agent_search.json").read_text())
        corpus = {f"Q{i}": {"title": f"文档{i}", "text": "正文"} for i in range(1, 101)}
        scripted = Replay(agent, tokenizer)
        episode = Episode(scripted, tokenizer, Retriever(), corpus, cfg, "full")
        return NativeLoop(agent, upstream, "full", **budgets), episode, scripted

    def test_submissions_and_short_rankings(self):
        self.assertEqual(submit('<answer>{"ranked_doc_ids":["Q2","Q2","Q8"]}</answer>', {"Q2"}),
                         ([], "invalid_submission", 1, 0))
        self.assertEqual(submit('<answer>{"ranked_doc_ids":["Q2","Q2"]}</answer>', {"Q2"}),
                         (["Q2"], "completed", 0, 1))
        self.assertEqual(submit("<answer>some prose</answer>", {})[1], "invalid_submission")
        self.assertEqual(submit('<answer>{"ranked_doc_ids":[]}</answer>', {})[1], "empty_submission")
        self.assertEqual(submit('<answer>{"ranked_doc_ids":["unknown"]}</answer>', {})[1], "invalid_submission")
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

    def test_visit_extracts_visible_document_ids_from_urls(self):
        tokenizer = Tokenizer()
        episode = Episode(Replay("abseeker", tokenizer), tokenizer, None,
                          {"Q1": {"title": "已见文档", "text": "正文"},
                           "Q2": {"title": "未见文档", "text": "正文"}}, {"timeout": 60}, "full")
        episode.visible["Q1"] = "已见文档"
        accepted = ["zhquest://doc/Q1", " Q1 ", "https://zhquest://doc/Q1",
                    "https://example.com/Q1", "https://example.com/Q2?doc=Q1"]
        rejected = ["Q2", "https://zhquest://doc/Q2", "https://example.com/no-id", "https://example.com/Q10"]
        results = json.loads(episode.visit(accepted + rejected, "验证"))
        self.assertEqual([result.get("id") for result in results], ["Q1"] * len(accepted) + [None] * len(rejected))
        self.assertTrue(all("error" in result for result in results[len(accepted):]))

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

    def test_rrf_breaks_ties_by_qid_without_changing_document_ids(self):
        searches = []
        for query, doc in [("A", "book:Q300"), ("B", "film:Q100")]:
            hits = [{"id": "film:Q900"}, {"id": doc}]
            searches.append({"query": query, "visible": hits, "backend": hits})
        record = {"searches": searches, "ranking": ["book:Q300", "film:Q100"]}
        expected = ["film:Q900", "film:Q100", "book:Q300"]
        self.assertEqual(rankings(record), {
            "rrf_visible": expected, "rrf_backend": expected,
            "agent_ranking": ["book:Q300", "film:Q100"],
        })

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

    def test_context_and_budget_metadata(self):
        runtime = Runtime.__new__(Runtime)
        runtime.args = SimpleNamespace(endpoint="http://localhost:1/v1", context_window=None)
        runtime.key = None
        response = MagicMock(ok=True, is_redirect=False)
        with patch("run_agent_search.requests.Session") as session:
            session.return_value.__enter__.return_value.get.return_value = response
            response.json.return_value = {"data": [{"id": "other", "max_model_len": 8},
                                                   {"id": "agent", "max_model_len": 32768}]}
            self.assertEqual(runtime.context_window("agent"), {"tokens": 32768, "source": "endpoint"})
            runtime.args.context_window = 262144
            with self.assertRaisesRegex(ValueError, "disagrees"):
                runtime.context_window("agent")
            response.json.return_value = {"data": [{"id": "agent"}]}
            self.assertEqual(runtime.context_window("agent"), {"tokens": 262144, "source": "operator"})
            runtime.args.context_window = None
            self.assertEqual(runtime.context_window("agent"), {"tokens": None, "source": "unknown"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "first", root / "second"
            manifest = {"dataset": {}, "queries": ["q"], "pairs": [], "pair_sha256": "test",
                        "mode": "run", "config": {}, "system": "bm25", "retriever": {},
                        "reading": "full", "agent": "abseeker",
                        "native_limits": {"max_tokens": 16384, "tool_count_max": 200, "wall_seconds": 900},
                        "inference_context": {"tokens": 32768, "source": "endpoint"}}
            for folder in (first, second):
                folder.mkdir()
                for filename in ("comparison.csv", "logic.csv"):
                    (folder / filename).write_text("route\nagent_ranking\n")
                atomic_json(folder / "manifest.json", manifest)
            compare((first, second), root / "out")
            with (root / "out" / "comparison.csv").open(encoding="utf-8-sig") as report:
                row = next(csv.DictReader(report))
                self.assertEqual([row[key] for key in ("context_window_tokens", "max_tokens", "tool_count_max",
                                                       "wall_seconds")], ["32768", "16384", "200", "900"])
            for change in ({"inference_context": {"tokens": 262144, "source": "operator"}},
                           {"native_limits": {**manifest["native_limits"], "max_tokens": 32768}}):
                atomic_json(second / "manifest.json", {**manifest, **change})
                with self.assertRaisesRegex(ValueError, "context window and budgets"):
                    compare((first, second), root / "out")

    def test_context_retry_and_forced_completion_keep_the_submission_format(self):
        for agent in ("openseeker-v1", "openseeker-v2", "abseeker"):
            with self.subTest(agent=agent):
                native, episode, scripted = self.native_episode(agent, max_tokens=2048)
                payloads = []

                def respond(_, payload):
                    payloads.append(payload)
                    if len(payloads) == 1:
                        return completion(scripted.tool("search", {"query": ["文档"]}))
                    if len(payloads) == 2:
                        if agent == "abseeker":
                            return sse({"choices": [{"text": "部分推理"}]},
                                       {"error": {"message": "maximum context length exceeded"}})
                        return http_error("maximum context length exceeded")
                    if len(payloads) == 3 and agent != "openseeker-v1":
                        return completion("仍未提交")
                    return completion('<answer>{"ranked_doc_ids":["Q1"]}</answer>')

                result = native.run(episode, "文档", "http://localhost:1/v1", replay_post=respond)
                self.assertEqual(result["exploration_stop"], "answer")
                self.assertFalse(result["exploration_failed"])
                self.assertEqual(result["ranking"], ["Q1"])
                self.assertEqual(result["status"], "completed")
                self.assertEqual([p["max_tokens"] for p in payloads[:3]], [2048, 2048, 1843])
                self.assertIn(FINAL_RANKING, payloads[2]["prompt"])
                self.assertIn(FINAL_RANKING, payloads[-1]["prompt"])
                self.assertNotIn("as plain text", payloads[-1]["prompt"])
                self.assertEqual(len(result["context_overflows"]), 1)
                event = result["context_overflows"][0]
                self.assertEqual(event["request"], 2)
                self.assertEqual(event["source"], "sse" if agent == "abseeker" else "http")
                self.assertGreaterEqual(result["peak_prompt_tokens"], event["prompt_tokens"])

    def test_context_exhaustion_has_rrf_and_no_submission(self):
        for agent in ("openseeker-v1", "openseeker-v2", "abseeker"):
            with self.subTest(agent=agent):
                native, episode, scripted = self.native_episode(agent, max_tokens=130)

                def respond(current, payload):
                    if not current.searches:
                        return completion(scripted.tool("search", {"query": ["文档"]}))
                    return sse({"error": {"code": "context_length_exceeded"}})

                record = native.run(episode, "文档", "http://localhost:1/v1", replay_post=respond)
                self.assertEqual(record["exploration_stop"], "context_token_limit")
                self.assertTrue(record["exploration_failed"])
                self.assertEqual(record["status"], "no_submission")
                self.assertEqual(record["raw_submission"], "")
                with tempfile.TemporaryDirectory() as tmp:
                    folder = Path(tmp)
                    (folder / "traces").mkdir()
                    atomic_json(folder / "traces" / f"{digest('q')}.json", {**record, "query_id": "q"})
                    evaluate(folder, {"queries": ["q"], "pairs": []}, {"q": {"Q1"}}, [])
                    with (folder / "per_query.csv").open(encoding="utf-8-sig") as source:
                        rows = {row["route"]: row for row in csv.DictReader(source)}
                    self.assertEqual(rows["rrf_visible"]["recall_at_50"], "1.0")
                    self.assertEqual(rows["rrf_visible"]["failed"], "1")
                    self.assertEqual(rows["rrf_visible"]["context_overflow_count"], "1")
                    self.assertEqual(rows["agent_ranking"]["submission_status"], "no_submission")

    def test_abseeker_generic_http_error_is_not_context_exhaustion(self):
        native, episode, _ = self.native_episode("abseeker")
        record = native.run(episode, "文档", "http://localhost:1/v1",
                            replay_post=lambda *_: http_error("invalid model name"))
        self.assertEqual(record["native_stop"], "context_token_limit")
        self.assertEqual(record["exploration_stop"], "inference_error")
        self.assertEqual(record["context_overflows"], [])
        self.assertEqual(record["status"], "no_submission")

    def test_abseeker_visit_feedback_uses_the_same_instructions_for_invalid_calls(self):
        native, episode, scripted = self.native_episode("abseeker")
        turns = iter([
            scripted.tool("search", {"query": '["文档" "作者"]'}),
            scripted.tool("search", {"query": ["文档"]}),
            scripted.tool("visit", {"url": "Q1"}),
            scripted.tool("visit", {"url": "https://zhquest://doc/Q1", "goal": "核实"}),
            scripted.tool("visit", {"url": ["Q1", "zhquest://doc/Q999"], "goal": "核实"}),
            scripted.tool("visit", {"url": "Q1", "goal": "核实"}),
            scripted.tool("visit", {"url": "zhquest://doc/Q2", "goal": "核实"}),
            '<answer>{"ranked_doc_ids":["Q1"]}</answer>',
        ])
        prompts = []

        def respond(_episode, payload):
            prompts.append(payload["prompt"])
            return completion(next(turns))

        result = native.run(episode, "文档", "http://localhost:1/v1", replay_post=respond)
        failure = 'visit | 未执行\n请从本题 search 结果复制文档 ID 填入 url'
        self.assertIn('["关键词1","关键词2"]', prompts[0])
        self.assertIn('search | 未执行', prompts[1])
        self.assertIn('标准参数：{"query":["关键词1","关键词2"]}', prompts[1])
        self.assertIn("Q1 | 文档1", prompts[2])
        self.assertEqual(prompts[3].count(failure), 1)
        self.assertEqual(prompts[4].count(failure), 2)
        self.assertEqual(prompts[5].count(failure), 3)
        feedback = prompts[5].rsplit("<tool_response>", 1)[1].split("</tool_response>", 1)[0]
        self.assertIn('标准参数：{"url":"文档ID","goal":"要核实的内容"}', feedback)
        self.assertNotRegex(feedback, r"Q[0-9]+")
        self.assertNotIn("zhquest://", prompts[0])
        self.assertNotIn('url="zhquest://doc/Q1"', prompts[5])
        self.assertIn("visit | 成功 | Q1", prompts[6])
        self.assertIn("visit | 成功 | Q2", prompts[7])
        self.assertEqual(len(result["searches"]), 1)
        self.assertEqual([read["id"] for read in result["reads"]], ["Q1", "Q2"])
        self.assertEqual(result["ranking"], ["Q1"])

    def test_abseeker_extracts_only_explicit_rankings(self):
        visible = {"Q1", "Q2"}
        raw = '<answer>说明 Q9\n```json\n{"ranked_doc_ids":[Q2, // Q9\n"Q1", Q2,]}\n```</answer>'
        self.assertEqual(submit(raw, visible), (["Q2", "Q1"], "completed", 0, 1))
        self.assertEqual(submit('<answer>{"ranked_doc_ids":[]</answer>', visible)[1],
                         "empty_submission")
        for body in ('Q1, 排除 Q2', '"ranked_doc_ids":["Q1"', '"ranked_doc_ids":[{"id":"Q1"}]',
                     '"ranked_doc_ids":[Q1,Q9]', '"ranked_doc_ids":[Q1,broken]',
                     '"ranked_doc_ids":[Q1], "ranked_doc_ids":[Q2]'):
            with self.subTest(body=body):
                self.assertEqual(submit(f"<answer>{body}</answer>", visible)[1],
                                 "invalid_submission")

    def test_abseeker_recovers_interrupted_exploration_once(self):
        for reason in ("timeout", "stream_timeout", "context_token_limit", "inference_error"):
            with self.subTest(reason=reason):
                native, episode, scripted = self.native_episode("abseeker")
                episode.cfg["timeout"] = None
                episode.started -= 1900
                attempts = []

                def respond(url, **kwargs):
                    if not kwargs["json"]["stream"]:
                        attempts.append(kwargs)
                        response = MagicMock(is_redirect=False)
                        response.json.return_value = {"choices": [{"text": '{"ranked_doc_ids":["Q2"]}'}]}
                        return response
                    if not episode.searches:
                        response = completion(scripted.tool("search", {"query": ["文档"]}))
                        response.is_redirect = False
                        return response
                    if reason == "timeout":
                        episode.cfg["timeout"] = 1800
                        response = completion("late")
                        response.is_redirect = False
                        return response
                    if reason == "stream_timeout":
                        raise requests.ReadTimeout()
                    return http_error("maximum context length exceeded" if reason == "context_token_limit"
                                      else "invalid model name")

                with patch("requests.Session.post", side_effect=respond), patch("time.sleep"):
                    record = native.run(episode, "文档", "http://localhost:1/v1")
                self.assertEqual(record["exploration_stop"], reason)
                self.assertTrue(record["exploration_failed"])
                self.assertEqual(record["original_submission_status"], "no_submission")
                self.assertGreater(record["seconds"], 1800)
                if reason == "inference_error":
                    self.assertFalse(attempts)
                    self.assertFalse(record["structured_submission_attempted"])
                    continue
                self.assertEqual(len(attempts), 1)
                self.assertEqual(attempts[0]["timeout"], (3, 147))
                self.assertEqual(attempts[0]["json"]["max_tokens"], 1024)
                self.assertIn("Q2", attempts[0]["json"]["prompt"])
                self.assertEqual(record["structured_submission_trigger"], reason)
                self.assertEqual(record["structured_submission_status"], "completed")
                self.assertEqual(record["ranking"], ["Q2"])

    def test_abseeker_limit_and_no_answer_preserve_original_stop(self):
        for reason in ("tool_count_limit_no_tool_or_answer", "giveup", "no_final_answer_after_tools_disabled"):
            with self.subTest(reason=reason):
                native, episode, _ = self.native_episode("abseeker")
                episode.visible["Q1"] = "文档"
                with patch.dict(native.upstream, solve_query_with_tools=lambda *a, **k: {
                    "finish_reason": reason, "full_traj": "搜索证据",
                }), patch("agent_search_native.structured_rank_response",
                          return_value=(None, "timeout")) as submit_once:
                    result = native.run(episode, "文档", "http://localhost:1/v1")
                submit_once.assert_called_once()
                self.assertEqual(result["native_stop"], reason)
                self.assertEqual(result["status"], "no_submission")
                self.assertEqual(result["structured_submission_status"], "timeout")
                self.assertTrue(result["exploration_failed"])

    def test_abseeker_valid_empty_answer_does_not_trigger_repair(self):
        native, episode, _ = self.native_episode("abseeker")
        response = completion('<answer>{"ranked_doc_ids":[]}</answer>')
        response.is_redirect = False
        with patch("requests.Session.post", return_value=response) as post:
            record = native.run(episode, "文档", "http://localhost:1/v1")
        post.assert_called_once()
        self.assertEqual(record["status"], "empty_submission")
        self.assertFalse(record["structured_submission_attempted"])

    def test_abseeker_ranking_budget(self):
        from agent_search_native import ranking_prompt
        _, episode, _ = self.native_episode("abseeker")
        episode.visible = {"Q1": "标题"}
        episode.engine.args = SimpleNamespace(context_window=1100)
        trajectory = ("<tool_response>visit | 成功 | Q1 证据</tool_response>"
                      "<tool_response>" + "搜索" * 200 + "</tool_response>")
        prompt, clipped = ranking_prompt(episode, "问题", trajectory, "请排名")
        self.assertTrue(clipped)
        self.assertLessEqual(len(episode.engine.encode(prompt)) + 1024, 1100)
        for text in ("问题", "Q1", "标题", "证据", "请排名"):
            self.assertIn(text, prompt)
        episode.engine.args.context_window = 1024
        self.assertEqual(ranking_prompt(episode, "问题", trajectory, "请排名"), (None, True))

    def test_abseeker_retries_only_invalid_final_rankings(self):
        valid = '<answer>{"ranked_doc_ids":["Q1"]}</answer>'
        missing_brace = '<answer>{"ranked_doc_ids":["Q1"]</answer>'
        invalid = '<answer>{"ranked_doc_ids":["Q1"</answer>'
        for raw in (valid, missing_brace, invalid):
            with self.subTest(raw=raw):
                native, episode, scripted = self.native_episode("abseeker")
                search_response = completion(scripted.tool("search", {"query": ["文档"]}))
                final_response = completion(raw)
                search_response.is_redirect = final_response.is_redirect = False
                repair_response = MagicMock(is_redirect=False)
                repair_response.json.return_value = {"choices": [{"text": '{"ranked_doc_ids":["Q2"]'}]}
                with patch("agent_search_native.requests.Session") as factory:
                    post = factory.return_value.__enter__.return_value.post
                    post.side_effect = [search_response, final_response, repair_response]
                    record = native.run(episode, "文档", "http://localhost:1/v1", key="example")
                self.assertEqual(record["raw_submission"], raw)
                self.assertEqual(record["status"], "completed")
                self.assertEqual(post.call_args_list[0].kwargs["timeout"], (10, 150))
                if raw != invalid:
                    self.assertEqual(post.call_count, 2)
                    self.assertEqual(record["ranking"], ["Q1"])
                    continue
                self.assertEqual(post.call_count, 3)
                self.assertEqual(record["original_submission_status"], "invalid_submission")
                self.assertEqual(record["structured_submission_status"], "completed")
                self.assertEqual(record["ranking"], ["Q2"])
                request = post.call_args.kwargs
                self.assertEqual(request["headers"], {"Authorization": "Bearer example"})
                self.assertIn("search | 查询", request["json"]["prompt"])
                schema = request["json"]["structured_outputs"]["json"]
                self.assertEqual(schema["properties"]["ranked_doc_ids"]["items"]["enum"],
                                 ["Q1", "Q2", "Q3", "Q4", "Q5"])

    def test_timeout_does_not_consume_a_late_submission(self):
        native, episode, scripted = self.native_episode("openseeker-v2")
        expired = False

        def respond(current, payload):
            nonlocal expired
            if not current.searches:
                return completion(scripted.tool("search", {"query": ["文档"]}))
            expired = True
            return completion('<answer>{"ranked_doc_ids":["Q1"]}</answer>')

        with patch.object(episode, "remaining", side_effect=lambda: 0 if expired else 900):
            record = native.run(episode, "文档", "http://localhost:1/v1", replay_post=respond)
        self.assertEqual(record["exploration_stop"], "timeout")
        self.assertEqual(record["status"], "no_submission")
        self.assertEqual(record["context_overflows"], [])
        self.assertIn("Q1", rankings(record)["rrf_visible"])

    def test_tool_budget_and_empty_ranking_are_distinct(self):
        for agent in ("openseeker-v1", "openseeker-v2", "abseeker"):
            with self.subTest(agent=agent):
                native, episode, scripted = self.native_episode(agent, tool_count_max=1)
                payloads = []

                def respond(current, payload):
                    payloads.append(payload)
                    if not current.searches:
                        return completion(scripted.tool("search", {"query": ["文档"]}))
                    return completion('<answer>{"ranked_doc_ids":[]}</answer>')

                result = native.run(episode, "文档", "http://localhost:1/v1", replay_post=respond)
                if agent == "openseeker-v1":
                    self.assertEqual(len(payloads), 1)
                    self.assertEqual(result["exploration_stop"], "tool_count_limit")
                    self.assertEqual(result["status"], "no_submission")
                else:
                    self.assertIn(FINAL_RANKING, payloads[-1]["prompt"])
                    self.assertEqual(result["exploration_stop"], "answer")
                    self.assertEqual(result["status"], "empty_submission")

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
