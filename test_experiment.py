import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from zhquest.io import atomic_json
from zhquest.methods.config import ROOT
from zhquest.methods.resources import choose_device
from zhquest.methods.retrieval.bm25 import bm25_rank
from zhquest.methods.retrieval.dense import dense_rank, exact_dense_search
from zhquest.methods.encoding import pool_embeddings, tokenize, tokenize_texts, top_indices
from zhquest.evaluation.metrics import metrics_for_ranking
from zhquest.data.sampling import select_queries


class RetrievalTests(unittest.TestCase):
    def test_shared_query_sample(self):
        queries = [{"id": key} for key in ("d", "b", "c", "a")]
        metadata = {key: {"template_id": "Q1" if key == "a" else "Q2"} for key in "abcd"}
        self.assertEqual(select_queries(queries, metadata, None, 42), queries)
        sample = select_queries(queries, metadata, 2, 42)
        self.assertEqual(sample, select_queries(queries, metadata, 2, 42))
        ids = [row["id"] for row in sample]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual([metadata[key]["template_id"] for key in ids], ["Q1", "Q2", "Q2"])

    def test_npu_selection_and_unavailable_device(self):
        with patch.object(torch.backends.mps, "is_available", return_value=False), \
                patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(torch, "npu", create=True) as npu:
            npu.is_available.return_value = True
            self.assertEqual(choose_device("auto"), "npu")
            self.assertEqual(choose_device("npu"), "npu")
            self.assertEqual(choose_device("cpu"), "cpu")
            npu.is_available.return_value = False
            self.assertEqual(choose_device("auto"), "cpu")
            with self.assertRaisesRegex(RuntimeError, "NPU requested"):
                choose_device("npu")

    def test_metrics_multiple_relevant_and_missing(self):
        result = metrics_for_ranking(["x", "a", "y", "b"], {"a", "b", "c"})
        ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
        self.assertAlmostEqual(result["ndcg_at_10"], (1 / math.log2(3) + 1 / math.log2(5)) / ideal)
        self.assertAlmostEqual(result["recall_at_1000"], 2 / 3)
        self.assertAlmostEqual(result["mrr_at_10"], 0.5)
        self.assertAlmostEqual(result["map_at_100"], (1 / 2 + 2 / 4) / 3)
        self.assertEqual(metrics_for_ranking(["a", "b"], {"a", "b"})["ndcg_at_10"], 1)
        self.assertEqual(metrics_for_ranking(["x"], {"a"})["ndcg_at_10"], 0)

    def test_ties_and_nonfinite_scores(self):
        np.testing.assert_array_equal(top_indices(np.array([1., 2., 2., 0.]), 3), [1, 2, 0])
        with self.assertRaises(ValueError):
            top_indices(np.array([float("nan")]), 1)

    def test_bm25_against_direct_reference(self):
        import jieba
        (ROOT / ".cache").mkdir(exist_ok=True)
        documents = ["电影 导演 电影 演员", "演员 编剧", "导演 编剧 电影", "无关 内容"]
        queries = ["电影 电影 导演", "演员", "不存在的词"]
        config = {"bm25": {"k1": 1.2, "b": .75, "hmm": True}, "top_k": 4}
        ranks, scores, _ = bm25_rank(documents, queries, config, Path("."))
        tokenizer = jieba.Tokenizer()
        tokenized = [Counter(tokenize(s, tokenizer, True)) for s in documents]
        avg = sum(sum(c.values()) for c in tokenized) / len(documents)
        for qi, query in enumerate(queries):
            expected = []
            for counts in tokenized:
                score = 0
                for term, qtf in Counter(tokenize(query, tokenizer, True)).items():
                    df = sum(term in d for d in tokenized)
                    tf = counts[term]
                    if tf:
                        idf = math.log(1 + (len(documents) - df + .5) / (df + .5))
                        score += qtf * idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * sum(counts.values()) / avg))
                expected.append(score)
            indices = top_indices(np.array(expected), 4)
            np.testing.assert_array_equal(ranks[qi], indices)
            np.testing.assert_allclose(scores[qi], np.array(expected)[indices], rtol=1e-6, atol=1e-6)

    def test_exact_search_matches_bruteforce(self):
        rng = np.random.default_rng(42)
        docs = rng.normal(size=(19, 8)).astype(np.float32)
        queries = rng.normal(size=(7, 8)).astype(np.float32)
        ranks, scores = exact_dense_search(docs, queries, 10, block_size=3)
        for i, row in enumerate(queries @ docs.T):
            expected = np.argsort(-row, kind="stable")[:10]
            np.testing.assert_array_equal(ranks[i], expected)
            np.testing.assert_allclose(scores[i], row[expected], atol=1e-6)

    def test_pooling_ignores_left_and_right_padding(self):
        hidden = torch.arange(2 * 4 * 3).reshape(2, 4, 3)
        mask = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
        pooled = pool_embeddings(hidden, mask, "last_token")
        torch.testing.assert_close(pooled, torch.stack([hidden[0, 3], hidden[1, 1]]))
        torch.testing.assert_close(pool_embeddings(hidden, mask, "cls"), hidden[:, 0])

    def test_atomic_json_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            atomic_json(path, {"text": "中文", "value": 1})
            self.assertEqual(json.loads(path.read_text()), {"text": "中文", "value": 1})

    def test_dense_rank_resumes_old_checkpoint_with_smaller_runtime_batch(self):
        from transformers import AutoModel, AutoTokenizer

        system = "qwen3-4b"
        spec = {"pooling": "last_token", "dimension": 2, "batch_size": 2, "query_prefix": ""}
        config = {"models": {system: spec}, "seed": 42, "torch_threads": torch.get_num_threads(),
                  "max_length": 16, "top_k": 2, "query_block_size": 1}
        documents = ["longest", "a", "medium", "bb", "short"]
        tokenizer = Mock(side_effect=lambda texts, **_: {"input_ids": [[len(t)] * len(t) for t in texts]})
        def pad(encoded, **_):
            inputs = torch.nn.utils.rnn.pad_sequence([torch.tensor(ids) for ids in encoded["input_ids"]],
                                                     batch_first=True)
            return {"input_ids": inputs, "attention_mask": inputs.ne(0).long()}
        tokenizer.pad.side_effect = pad

        def forward(input_ids, **_):
            hidden = torch.stack((input_ids, torch.ones_like(input_ids)), dim=-1)
            return SimpleNamespace(last_hidden_state=hidden.float())

        model = Mock()
        model.to.return_value = model
        model.eval.return_value = model
        model.side_effect = [forward(torch.tensor([[1, 0], [2, 2]])), RuntimeError("interrupted")]
        with tempfile.TemporaryDirectory() as folder, \
                patch("zhquest.methods.retrieval.dense.resolve_model", return_value=(Path(folder), {"revision": "frozen"})), \
                patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer), \
                patch.object(AutoModel, "from_pretrained", return_value=model):
            output = Path(folder)
            embeddings = output / system / "embeddings"
            state_path = embeddings / "documents.state.json"
            vector_path = embeddings / "documents.npy"
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                dense_rank(documents, ["query"], system, config, output, "cpu")
            checkpoint = json.loads(state_path.read_text())
            saved = np.load(vector_path)[[1, 3]]
            self.assertEqual(checkpoint["completed"], 2)

            model.reset_mock()
            model.side_effect = forward
            _, _, details = dense_rank(documents, ["query"], system, config, output, "cpu",
                                       runtime_batch_size=1)
            self.assertEqual(spec["batch_size"], 2)
            self.assertEqual([call.kwargs["input_ids"].shape[0] for call in model.call_args_list], [1] * 4)
            self.assertEqual(details["document_encoding"]["initial_batch_size"], 1)
            self.assertEqual(details["query_encoding"]["initial_batch_size"], 1)
            resumed = json.loads(state_path.read_text())
            self.assertEqual(resumed["signature"], checkpoint["signature"])
            self.assertEqual(resumed["completed"], len(documents))
            np.testing.assert_array_equal(np.load(vector_path)[[1, 3]], saved)

    def test_real_tokenizer_special_tokens_match_official_entry_point(self):
        from transformers import AutoTokenizer
        lock_path = ROOT / "models.lock.json"
        if not lock_path.is_file():
            self.skipTest("Download model tokenizers first")
        lock = json.loads(lock_path.read_text())
        for system, spec in lock.items():
            with self.subTest(system=system):
                folder = ROOT / ".cache/huggingface/hub" / ("models--" + spec["model_id"].replace("/", "--")) / "snapshots" / spec["revision"]
                if not (folder / "tokenizer_config.json").is_file():
                    self.skipTest("Download this model tokenizer first")
                tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
                texts = ["查找倪匡编剧但不满足刘家良执导的电影。", "中文电影。" * 1000, "短句"]
                actual, stats = tokenize_texts(texts, tokenizer, 512)
                expected = tokenizer(texts, truncation=True, max_length=512, add_special_tokens=True)["input_ids"]
                self.assertEqual(actual, expected)
                self.assertEqual(stats["truncated_count"], 1)
                if spec["model_id"].startswith("Qwen/Qwen3-Embedding-"):
                    # Qwen embedding appends endoftext; its generic EOS can be im_end.
                    endoftext = tokenizer.convert_tokens_to_ids("<|endoftext|>")
                    self.assertTrue(all(ids[-1] == endoftext for ids in actual))


if __name__ == "__main__":
    unittest.main()
