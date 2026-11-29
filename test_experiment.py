import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from run_experiment import (ROOT, atomic_json, bm25_rank, exact_dense_search, metrics_for_ranking,
                            pool_embeddings, tokenize, tokenize_texts, top_indices)


class RetrievalTests(unittest.TestCase):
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
                if system.startswith("qwen3-"):
                    # Qwen embedding appends endoftext; its generic EOS can be im_end.
                    endoftext = tokenizer.convert_tokens_to_ids("<|endoftext|>")
                    self.assertTrue(all(ids[-1] == endoftext for ids in actual))


if __name__ == "__main__":
    unittest.main()
