"""Offline contracts for the four candidate-preserving rerankers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

import run_rerank
from zhquest.contracts import Dataset, Labels
from zhquest.evaluation.evaluator import score_saved
from zhquest.io import atomic_json
from zhquest.methods import MethodInput, QueryResult, create_method, write_results
from zhquest.methods.registry import RERANKERS
from . import batch, models, nsir, orlog
from .core import iter_results
from .pointwise import PointwiseReranker, QWEN_PREFIX, QWEN_SUFFIX


class RerankingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.docs = [{"id": str(i), "title": f"标题{i}", "text": f"正文{i}", "private": i} for i in range(52)]
        self.queries = [{"id": q, "text": q, "ast": "hidden"} for q in ("a", "b")]
        self.data = Dataset(self.docs, self.queries,
                            {q: {"domain": "film", "template_id": "Q1", "depth": 1, "has_not": False}
                             for q in ("a", "b")},
                            Labels({"a": {"0"}, "b": {"1"}}, {"a": {"2"}, "b": {"3"}}, {}, set()),
                            {"dataset_sha256": "release", "corpus_ids_sha256": "corpus"})
        self.base = self.root / "source"
        self.output = self.root / "rerank"

    def make_base(self, system, offset):
        atomic_json(self.base / "dataset.json", self.data.summary)
        atomic_json(self.base / system / "metrics.json", {})
        docs = [str(i + offset) for i in range(50)]
        write_results(self.base / system / "ranking.parquet",
                      [QueryResult(q, docs, list(range(50))) for q in ("a", "b")])

    def test_prepare_once_and_reuse_each_model_across_pools(self):
        self.make_base("bm25", 0)
        self.make_base("bge-large", 1)
        args = ["--base-systems", "bm25", "bge-large", "--methods", *RERANKERS,
                "--base-dir", str(self.base), "--output-dir", str(self.output), "--device", "cpu", "--offline"]
        scorer = Mock(info={})
        scorer.score.return_value = ([0, 1, 1] + [0] * 47, {})
        with patch.object(batch, "load_dataset", return_value=self.data), \
                patch.object(batch, "load_scorer", return_value=scorer) as load:
            run_rerank.main(args + ["--prepare-only"])
            load.assert_not_called()
            self.assertFalse(list(self.output.rglob("ranking.parquet")))
            self.assertEqual(run_rerank.main(args), self.output)
        self.assertEqual([call.args[0] for call in load.call_args_list], list(RERANKERS))
        self.assertEqual(scorer.close.call_count, 4)
        self.assertEqual(scorer.score.call_count, 16)
        for i, call in enumerate(scorer.score.call_args_list):
            query, docs = call.args
            self.assertEqual(query, "ab"[i % 2])
            self.assertTrue(all(set(doc) == {"id", "title", "text"} for doc in docs))
            self.assertEqual([doc["id"] for doc in docs], [str(j + i // 2 % 2) for j in range(50)])
        for system in ("bm25", "bge-large"):
            pool = self.output / system / "top-50"
            self.assertTrue((pool / "comparison.csv").is_file())
            settings = json.loads((pool / "candidates.json").read_text())["settings"]
            for method in ("base", *RERANKERS):
                run = pool / method
                report = score_saved(run, self.data, self.root / "offline" / system / method)
                self.assertEqual(report, json.loads((run / "report.json").read_text()))
                self.assertEqual(report["inputs"]["candidate_sha256"], settings["candidate_sha256"])

    def test_single_method_resumes_after_error_without_rescoring(self):
        self.make_base("bm25", 0)
        scorer = Mock(info={})
        scorer.score.side_effect = [(None, {"fallback": "invalid_parse"}), RuntimeError("interrupted"), (None, {})]
        with patch.object(batch, "load_dataset", return_value=self.data), \
                patch.object(batch, "load_scorer", return_value=scorer), \
                create_method("orlog", base_dir=self.base, output=self.output, device="cpu", offline=True) as method:
            run = self.output / "bm25/top-50/orlog"
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                method.run()
            scorer.close.assert_called_once()
            self.assertFalse((run / "ranking.parquet").exists())
            self.assertFalse((run / "ranking.parquet.partial").exists())
            method.run()
        self.assertEqual([call.args[0] for call in scorer.score.call_args_list], ["a", "b", "b"])
        self.assertEqual(json.loads((run / "metrics.json").read_text())["fallbacks"], 2)
        for index, reason in enumerate(("invalid_parse", "no_scores")):
            saved = json.loads((run / "per_query" / f"{index:06d}.json").read_text())
            self.assertEqual(saved["trace"]["fallback"], reason)
            self.assertEqual(saved["scores_in_base_order"], list(range(50)))

    def test_pointwise_global_batches_restore_slots_and_resume(self):
        # Both queries share document IDs, with different input orders and scores.
        pool = {"a": [["0", 5], ["1", 4], ["2", 3]], "b": [["2", 3], ["0", 2], ["1", 1]]}
        inputs = MethodInput.for_candidates(self.queries, self.docs, pool)
        lengths = {"a": [5, 9, 6], "b": [8, 3, 4]}
        values = {"a": [2, 1, 2], "b": [1, 3, 2]}
        for method in ("bge-reranker-v2-m3", "qwen3-reranker-4b"):
            with self.subTest(method=method), patch("zhquest.methods.rerank.pointwise.LoadedModel"):
                scorer = PointwiseReranker(method, "cpu", True, 4)
                partial = self.root / method
                batches = []

                def tokenize(pairs):
                    return [[values[q][int(text[-1])]] * lengths[q][int(text[-1])] for q, text in pairs]

                def forward(ids):
                    batches.append(list(map(len, ids)))
                    if len(ids) > 2:
                        raise torch.OutOfMemoryError("test")
                    if batches[-1] == [4, 3]:
                        raise RuntimeError("interrupted")
                    return [row[0] for row in ids]

                with patch.object(scorer, "_tokenize", side_effect=tokenize), \
                        patch.object(scorer, "_forward", side_effect=forward), \
                        patch("zhquest.methods.rerank.pointwise.empty_device_cache") as clear:
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        list(iter_results(method, scorer, inputs, partial))
                    self.assertEqual(batches, [[9, 8, 6, 5], [9, 8], [6, 5], [4, 3]])
                    clear.assert_called_once()
                    self.assertTrue((partial / "000000.json").is_file())
                    self.assertFalse((partial / "000001.json").exists())
                    batches.clear()
                    results = list(iter_results(method, scorer, inputs, partial))
                    self.assertEqual(batches, [[8, 4, 3], [8], [4], [3]])
                    self.assertEqual([r.query_id for r in results], ["a", "b"])
                    self.assertEqual([r.doc_ids for r in results], [["0", "2", "1"], ["1", "2", "0"]])
                    self.assertEqual([r.scores for r in results], [[2, 2, 1], [3, 2, 1]])
                    path = partial / "000001.json"
                    self.assertEqual(json.loads(path.read_text())["scores_in_base_order"], [2, 1, 3])
                    batches.clear()
                    list(iter_results(method, scorer, inputs, partial))
                    self.assertEqual(batches, [])

    def test_stable_ties_and_invalid_checkpoints(self):
        pool = {"a": [["3", 1], ["1", 2], ["0", 3]]}
        inputs = MethodInput.for_candidates(self.queries[:1], self.docs, pool)
        scorer = Mock()
        partial = self.root / "per_query"
        path = partial / "000000.json"

        def result():
            return next(iter_results("nsir", scorer, inputs, partial))

        for scores in ([0, 1], [0, 1, float("nan")]):
            scorer.score.return_value = (scores, {})
            with self.assertRaisesRegex(ValueError, "invalid scores"):
                result()
            self.assertFalse(path.exists())
        scorer.score.return_value = ([0, 1, 1], {})
        self.assertEqual(result().doc_ids, ["1", "0", "3"])
        saved = json.loads(path.read_text())
        for change in ({"query_id": "b"}, {"base_order": ["0", "1", "3"]},
                       {"scores_in_base_order": [1, 2]}, {"scores_in_base_order": [1, 2, float("inf")]}):
            atomic_json(path, {**saved, **change})
            with self.assertRaises(ValueError):
                result()
        self.assertEqual(scorer.score.call_count, 3)


class ModelTests(unittest.TestCase):
    def test_reranker_inputs(self):
        docs = [{"title": "甲", "text": "正文"}]
        with patch("zhquest.methods.rerank.pointwise.LoadedModel") as loader:
            loaded = loader.return_value
            tok = loaded.tokenizer
            tok.encode.side_effect = [[41], [42]]
            tok.return_value = {"input_ids": [[5, 6]]}
            loaded.binary_scores.return_value = [.75]
            reranker = PointwiseReranker("qwen3-reranker-4b", "cpu", True, 1)
            loader.assert_called_once_with("qwen3-reranker-4b", "causal", "cpu", True)
            self.assertEqual(reranker.score("题面", docs), ([.75], {}))
            self.assertEqual(tok.call_args.kwargs["max_length"], 8192 - 2)
            self.assertEqual(tok.call_args.args, ([
                "<Instruct>: Given a Chinese search query, retrieve film or book entries that satisfy "
                "the requirements expressed in the query.\n<Query>: 题面\n<Document>: 甲\n正文"],))
            self.assertEqual([call.args[0] for call in tok.encode.call_args_list], [QWEN_PREFIX, QWEN_SUFFIX])
            loaded.binary_scores.assert_called_once_with([[41, 5, 6, 42]], "no", "yes")
        with patch("zhquest.methods.rerank.pointwise.LoadedModel") as loader:
            loaded = loader.return_value
            loaded.tokenizer.return_value = {"input_ids": [[5, 6]]}
            loaded.tokenizer.pad.return_value.to.return_value = {}
            loaded.model.return_value.logits = torch.tensor([.25])
            reranker = PointwiseReranker("bge-reranker-v2-m3", "cpu", True, 1)
            self.assertEqual(reranker.score("题面", docs), ([.25], {}))
            loader.assert_called_once_with("bge-reranker-v2-m3", "classifier", "cpu", True)
            self.assertEqual(loaded.tokenizer.call_args.kwargs["max_length"], 8192)
            self.assertEqual(loaded.tokenizer.call_args.args, (["题面"], ["甲\n正文"]))
            loaded.tokenizer.pad.assert_called_once_with({"input_ids": [[5, 6]]}, padding=True, return_tensors="pt")
            self.assertIsNone(reranker.info["instruction"])

    def test_orlog_parser_judge_and_problog(self):
        raw = '{"predicates":{"p1":"甲","p2":"乙"},"expression":"p1 and not p2"}'
        with patch.object(models, "LoadedModel") as parser, patch.object(orlog, "LoadedModel") as judge, \
                patch.object(orlog, "cached_generation", side_effect=[raw, "invalid"]) as generate:
            scorer = orlog.OrLog("cuda:0", True, 3, "cache", "cuda:1")
            parser.assert_called_once_with("qwen2.5-instruct-32b", "causal", "cuda:1", True)
            judge.assert_called_once_with("qwen2.5-instruct-7b", "causal", "cuda:0", True)
            judge.return_value.tokenizer.encode.side_effect = lambda text, **kw: list(text)
            binary = judge.return_value.binary_scores
            binary.side_effect = [[.8, .5, .4], [.75]]
            scores, trace = scorer.score("问题", [{"title": "片名", "text": "简介"}] * 2)
            generate.assert_called_once_with("cache", scorer.parser, orlog.ORLOG_PARSE + "问题")
            self.assertEqual(trace["predicate_scores"], [{"p1": .8, "p2": .5}, {"p1": .4, "p2": .75}])
            self.assertAlmostEqual(scores[0], .4)
            self.assertAlmostEqual(scores[1], .1)
            self.assertEqual([call.args[1:] for call in binary.call_args_list], [("False", "True")] * 2)
            self.assertIn("候选正文：简介\n候选标题：片名\n待判断事实：甲", "".join(binary.call_args_list[0].args[0][0]))
            self.assertEqual(scorer.score("问题", []), (None, {"fallback": "invalid_parse", "parse": "invalid"}))

    def test_nsir_parser_encoder_and_empty_translation(self):
        with patch.object(models, "LoadedModel") as parser, patch.object(nsir, "LoadedModel") as encoder, \
                patch.object(nsir, "cached_generation", return_value="") as generate:
            scorer = nsir.NSIR("cpu", True, "cache", "cuda:1")
            self.addCleanup(scorer.close)
            parser.assert_called_once_with("qwen2.5-instruct-32b", "causal", "cuda:1", True)
            encoder.assert_called_once_with("bge-large", "encoder", "cpu", True)
            for _ in range(2):
                self.assertEqual(scorer.score("问题", []), (None, {"fallback": "empty_query_fol"}))
            generate.assert_called_once_with("cache", scorer.parser, nsir.NSIR_FOL + "\n类型：检索查询\n问题")
            scorer.close()
            self.assertEqual(scorer.represent.cache_info().currsize, 0)
            with patch.object(scorer, "represent", side_effect=[torch.ones(2, 3), None]) as represent:
                scores, trace = scorer.score("问题", [{"id": "d", "title": "甲", "text": "乙"}])
                self.assertIsNone(scores)
                self.assertEqual(trace, {"fallback": "empty_document_fol", "document": "d"})
                represent.assert_called_with("甲\n乙", "候选文档")
