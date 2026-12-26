"""Offline contracts for model usage, independent of the benchmark's relevance labels."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from zhquest.io import digest
from ..base import MethodInput
from ..cache import checked_m3_signature, m3_signature
from ..config import EXTENDED_CONFIG, ROOT, load_config
from ..registry import DENSE, M3
from ..resources import precision
from .batch import BaseSearch
from .bm25 import BM25
from .core import Ranking, document_text, retrieve
from .dense import load_retriever
from .m3 import m3_rank_many


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = load_config(EXTENDED_CONFIG)
        self.config["torch_threads"] = torch.get_num_threads()

    def test_bm25_same_index_for_tool_and_offline(self):
        from agent_retrieval import BM25 as LiveBM25
        spec = self.config["bm25"]
        self.assertEqual(spec, {"hmm": True, "k1": 1.2, "b": 0.75})
        docs, queries = ["电影 电影", "书", "电影 电影"], ["电影 电影", "未知"]
        result = retrieve(BM25(spec), docs, queries, 50)["bm25"]
        np.testing.assert_array_equal(result.ranks, [[0, 2, 1], [0, 1, 2]])
        live = LiveBM25(docs, spec)
        for i, (indices, scores) in enumerate(live.rank(queries, 50)):
            np.testing.assert_array_equal(result.ranks[i], indices)
            np.testing.assert_array_equal(result.scores[i], scores)

    def test_inference_precision(self):
        self.assertEqual(precision("cpu"), torch.float32)
        for device in ("mps", "cuda", "cuda:1", "npu:0"):
            self.assertEqual(precision(device), torch.float16)

    def test_dense_model_contracts(self):
        from transformers import AutoModel, AutoTokenizer
        bge = "为这个句子生成表示以用于检索相关文章："
        qwen = ("Instruct: Given a Chinese search query, retrieve film or book entries that satisfy "
                "the requirements expressed in the query.\nQuery:")
        e5 = qwen + " "
        expected = {
            "bge-small": ("cls", 512, 512, 32, bge),
            "bge-base": ("cls", 512, 768, 16, bge),
            "bge-large": ("cls", 512, 1024, 32, bge),
            "qwen3-0.6b": ("last_token", 8192, 1024, 2, qwen),
            "qwen3-4b": ("last_token", 8192, 2560, 1, qwen),
            "qwen3-8b": ("last_token", 8192, 4096, 1, qwen),
            "m-e5-large-instruct": ("mean", 512, 1024, 8, e5),
            "gte-qwen2-1.5b": ("last_token", 8192, 1536, 2, e5),
        }
        self.assertEqual(set(expected), set(DENSE))
        locks = json.loads((ROOT / "models.lock.json").read_text())
        documents = [document_text({"title": "", "text": " 原文 "})]
        for key, (pool, length, dim, batch, prefix) in expected.items():
            with self.subTest(key=key), patch.object(AutoTokenizer, "from_pretrained") as tokenizer, \
                    patch.object(AutoModel, "from_pretrained") as loader:
                spec = self.config["models"][key]
                self.assertEqual(locks[key]["model_id"], spec["model_id"])
                resolver = Mock(return_value=(self.root, locks[key]))
                backend = load_retriever(key, self.config, documents, ["题面"], self.root, "cpu", True,
                                         resolver=resolver)
                resolver.assert_called_once_with(key, spec, offline=True)
                self.assertEqual(backend.details["max_length"], length)
                self.assertEqual((spec["pooling"], spec["dimension"], spec["batch_size"]), (pool, dim, batch))
                trust = key == "gte-qwen2-1.5b"
                tokenizer.assert_called_once_with(self.root, local_files_only=True, trust_remote_code=trust,
                                                   padding_side="left" if pool == "last_token" else "right")
                loader.assert_called_once_with(self.root, local_files_only=True, trust_remote_code=trust,
                                                torch_dtype=torch.float32,
                                                **({} if trust else {"attn_implementation": "sdpa"}))
                self.assertFalse(backend.model.config.use_cache)
                with patch.object(backend, "encode", return_value=(np.eye(1, dtype=np.float32), {})) as encode:
                    retrieve(backend, documents, ["题面"], 50)
                self.assertEqual([c.args for c in encode.call_args_list],
                                 [(["\n 原文 "], "documents"), ([prefix + "题面"], "queries")])

    def test_reranker_inputs(self):
        from rerank_models import PointwiseReranker, QWEN_PREFIX, QWEN_SUFFIX

        docs = [{"title": "甲", "text": "正文"}]
        with patch("rerank_models.LoadedModel") as loader:
            loaded = loader.return_value
            tok = loaded.tokenizer
            tok.encode.side_effect = [[41], [42]]
            tok.return_value = {"input_ids": [[5, 6]]}
            loaded.binary_scores.return_value = [.75]
            reranker = PointwiseReranker("qwen3-reranker-4b", "cpu", True, 1)
            self.assertEqual(reranker.score("题面", docs), ([.75], {}))
            self.assertEqual(tok.call_args.args, ([
                "<Instruct>: Given a Chinese search query, retrieve film or book entries that satisfy "
                "the requirements expressed in the query.\n<Query>: 题面\n<Document>: 甲\n正文"],))
            self.assertEqual([call.args[0] for call in tok.encode.call_args_list], [QWEN_PREFIX, QWEN_SUFFIX])
            loaded.binary_scores.assert_called_once_with([[41, 5, 6, 42]], "no", "yes")
        with patch("rerank_models.LoadedModel") as loader:
            loaded = loader.return_value
            loaded.tokenizer.return_value.to.return_value = {}
            loaded.model.return_value.logits = torch.tensor([.25])
            reranker = PointwiseReranker("bge-reranker-v2-m3", "cpu", True, 1)
            self.assertEqual(reranker.score("题面", docs), ([.25], {}))
            self.assertEqual(loaded.tokenizer.call_args.args, (["题面"], ["甲\n正文"]))
            self.assertIsNone(reranker.info["instruction"])

    def test_stale_prefix_rejected(self):
        path = self.root / "stale.json"
        self.config["models"]["qwen3-4b"]["query_prefix"] += " "
        path.write_text(json.dumps(self.config))
        with self.assertRaisesRegex(ValueError, "query_prefix"):
            load_config(path)

    @staticmethod
    def representations(texts, **options):
        data = np.asarray([[1, 0] if t == "甲" else [0, 1] for t in texts], dtype=np.float32)
        return {"dense_vecs": data, "lexical_weights": [{str(row.argmax()): 1.0} for row in data],
                "colbert_vecs": [row[None, :] for row in data]}

    def test_joint_m3_resumes_once_and_checks_both_cache_inputs(self):
        docs, queries = ["乙"] * 128 + ["甲"], ["甲", "乙"]
        model = Mock(tokenizer=range(2))
        model.encode_queries.side_effect = model.encode_corpus.side_effect = self.representations
        flags = SimpleNamespace(BGEM3FlagModel=Mock(return_value=model))
        lock = json.loads((ROOT / "models.lock.json").read_text())["bge-m3"]
        kwargs = dict(checkpoint=self.root / "scores", document_cache=self.root / "vectors")
        args = (docs, queries, M3, self.config, "cpu", True)
        with patch.dict(sys.modules, {"FlagEmbedding": flags}), patch("importlib.metadata.version", return_value="test"), \
                patch("zhquest.methods.retrieval.m3.resolve_model", return_value=("local", lock)) as resolve:
            self.assertEqual(m3_rank_many(*args, stop_after_shards=1, **kwargs), {})
            flags.BGEM3FlagModel.assert_called_once_with("local", devices=["cpu"], use_fp16=False)
            resolve.assert_called_once_with(M3[0], self.config["models"][M3[0]], True)
            model.encode_queries.assert_called_once_with(queries, batch_size=8, max_length=8192, return_dense=True,
                                                         return_sparse=True, return_colbert_vecs=True)
            results = m3_rank_many(*args, **kwargs)
            self.assertEqual(set(results), set(M3))
            for result in results.values():
                self.assertEqual(result.details["resumed_at_document"], 128)
                np.testing.assert_array_equal(result.ranks[:, :2], [[128, 0], [0, 1]])
            self.assertEqual([len(c.args[0]) for c in model.encode_corpus.call_args_list], [128, 1])
            m3_rank_many(*args, **kwargs)
            self.assertEqual(model.encode_queries.call_count, 2)
            self.assertEqual(model.encode_corpus.call_count, 2)
            for data, texts in [(docs, queries[::-1]), (docs[::-1], queries)]:
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    m3_rank_many(data, texts, *args[2:], **kwargs)
            details = results["bge-m3-dense"].details
            for old in ("e9fe9f7c2dc51fdcd15e96dd5b64c93bebd6d5381919701e720769cbac43c121",
                        "b0b7ffa0c8ff053f69984392e609efdeb0c1030f9e0a2f3bdd7e338a2ab9a2eb"):
                key = m3_signature(digest(docs), details, details["joint_modes"], code=old)
                self.assertEqual(checked_m3_signature(digest(docs), {**details, "document_cache_signature": key}), key)

    def test_batch_shares_m3_pass_without_exposing_annotations(self):
        view = MethodInput([{"id": "q", "text": "题面"}], [{"id": "d", "title": "标题", "text": "正文"}])
        search = BaseSearch(view, M3, self.config, self.root, self.root, device="cpu", offline=True)
        with patch("zhquest.methods.retrieval.batch.m3_rank_many", return_value=dict.fromkeys(M3, 1)) as run:
            self.assertEqual([search.rank(key) for key in M3], [1, 1, 1])
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[:2], (["标题\n正文"], ["题面"]))
            self.assertTrue(run.call_args.kwargs["check_reference"])

    def test_invalid_backend_results(self):
        model = Mock()
        for indices, values in [([0, 0], [1, 1]), ([1, 2], [1, 1]), ([0, 1], [1, np.nan]), ([1], [1])]:
            model.search.return_value = {"test": Ranking(np.asarray([indices]), np.asarray([values]), {})}
            with self.assertRaises(ValueError):
                retrieve(model, ["甲", "乙"], ["甲"], 2)
