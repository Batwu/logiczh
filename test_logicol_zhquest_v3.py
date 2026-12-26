"""Offline integration checks with a locally exported, small Qwen3 encoder."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import torch

import run_logicol_zhquest_v3 as runner
from zhquest.contracts import Dataset, Labels
from logicol.objective import encode
from logicol.train import export


def fixture():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

    vocab = ["<pad>", "<unk>", "<eos>", "Instruct", ":", "电影", "Query", "导演", "甲", "乙", "丙"]
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(single="$A <eos>", special_tokens=[("<eos>", 2)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>",
                                        unk_token="<unk>", padding_side="left",
                                        model_input_names=["input_ids", "attention_mask"])
    model = Qwen3Model(Qwen3Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=8, pad_token_id=0, eos_token_id=2))
    return model.eval(), tokenizer


def dataset():
    docs = [{"id": "d1", "title": "甲", "text": "电影 " * 12},
            {"id": "d2", "title": "乙", "text": "导演"}, {"id": "d3", "title": "", "text": "丙"}]
    queries = [{"id": "a", "text": "甲"}, {"id": "b", "text": "乙 导演"}, {"id": "c", "text": "丙"}]
    gold = {"a": {"d1"}, "b": {"d1", "d2"}, "c": {"d3"}}
    meta = {q: {"template_id": "Q1" if q == "a" else "Q2",
                "domain": "film", "has_not": q == "b"} for q in gold}
    return Dataset(docs, queries, meta, Labels(gold, {}, {}, set()), {"dataset_sha256": "test", "corpus_ids_sha256": "docs"})


class LogiCoLRetrievalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.checkpoint = self.path / "epoch-5"
        self.model, self.tokenizer = fixture()
        export(self.model, self.tokenizer, self.checkpoint, False, 0,
               SimpleNamespace(instruction="电影", max_length=8))

    def reference(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=8, return_tensors="pt")
        with torch.inference_mode():
            return encode(self.model, tokens).numpy()

    @patch.object(runner, "load_dataset", side_effect=lambda _: dataset())
    def test_training_parity_ranking_and_resume(self, _):
        out = self.path / "full"
        runner.run(self.checkpoint, out, "cpu", batch_size=2)
        docs = self.reference(["甲\n" + ("电影 " * 12).strip(), "乙\n导演", "丙"])
        queries = self.reference(["Instruct: 电影\nQuery:" + q for q in ["甲", "乙 导演", "丙"]])
        for name, expected in [("documents", docs), ("queries", queries)]:
            actual = np.load(out / "embeddings" / f"{name}.npy")
            np.testing.assert_allclose(actual, expected, atol=1e-6)
        ranking = pq.read_table(out / "ranking.parquet").to_pylist()
        self.assertEqual(len(ranking), 9)
        for i, scores in enumerate(queries @ docs.T):
            rows = ranking[3*i:3*i+3]
            order = np.argsort(-scores, kind="stable")
            self.assertEqual([r["corpus_id"] for r in rows], [f"d{j+1}" for j in order])
            np.testing.assert_allclose([r["score"] for r in rows], scores[order], atol=1e-6)
        result = json.loads((out / "metrics.json").read_text())
        self.assertEqual(result["document_encoding"]["truncated_count"], 1)
        self.assertEqual(result["summary"][0]["recall_at_50"], 1)
        with patch.object(type(self.model), "forward", side_effect=AssertionError("re-encoded")):
            runner.run(self.checkpoint, out, "cpu", batch_size=1)
        with self.assertRaisesRegex(ValueError, "new --output-dir"):
            runner.run(self.checkpoint, out, "cpu", per_template=1)
        with torch.no_grad():
            self.model.embed_tokens.weight[2].add_(1)
        self.model.save_pretrained(self.checkpoint)
        with self.assertRaisesRegex(ValueError, "new --output-dir"):
            runner.run(self.checkpoint, out, "cpu")

    @patch.object(runner, "load_dataset", side_effect=lambda _: dataset())
    def test_shards_empty_instruction_and_sample(self, _):
        folder = self.path / "epoch-10"
        export(self.model, self.tokenizer, folder, False, 0, SimpleNamespace(instruction="", max_length=8))
        self.model.save_pretrained(folder, max_shard_size="10KB")
        (folder / "model.safetensors").unlink(missing_ok=True)
        out = runner.run(folder, self.path / "sample", "cpu", per_template=1)
        result = json.loads((out / "metrics.json").read_text())
        self.assertEqual((result["query_count"], result["document_count"]), (2, 3))
        self.assertEqual(result["retrieval"]["query_prefix"], "")
        np.testing.assert_allclose(np.load(out / "embeddings/queries.npy")[:1], self.reference(["甲"]), atol=1e-6)
        next(folder.glob("model-*.safetensors")).unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            runner.read_export(folder)

    def test_invalid_export(self):
        with self.assertRaisesRegex(ValueError, "epoch"):
            runner.read_export(self.path / "state/epoch-5")
        manifest = self.checkpoint / "retrieval.json"
        original = json.loads(manifest.read_text())
        for key, value in [("max_length", 0), ("pooling", "mean"), ("normalize", False),
                           ("document_format", "text"), ("query_prefix", "")]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "retrieval.json"):
                manifest.write_text(json.dumps({**original, key: value}))
                runner.read_export(self.checkpoint)

    def test_cutoffs_and_template_macro(self):
        data = dataset()
        queries, meta = data.queries, data.metadata
        gold = {"a": {49, 50}, "b": {0}, "c": {50}}
        ranks = np.tile(np.arange(51), (3, 1))
        rows, summary = runner.evaluate(ranks, list(range(51)), queries, gold, meta)
        groups = {row["group"]: row for row in summary}
        self.assertEqual(rows[0]["recall_at_10"], 0)
        self.assertEqual(rows[0]["recall_at_50"], .5)
        self.assertAlmostEqual(rows[0]["ndcg_at_50"], 1 / math.log2(51) / (1 + 1 / math.log2(3)))
        self.assertEqual(groups["Q2"]["ndcg_at_50"], .5)
        self.assertEqual(groups["with_negation"]["recall_at_50"], 1)
        self.assertAlmostEqual(groups["template_macro_Q1_Q12"]["ndcg_at_50"], (rows[0]["ndcg_at_50"] + .5) / 2)


if __name__ == "__main__":
    unittest.main()
