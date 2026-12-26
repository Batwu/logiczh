import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from zhquest.methods.rerank.nsir import NSIR, nsir_vectors
from zhquest.methods.rerank.orlog import parse_orlog, problog_score
from zhquest.methods.retrieval.m3 import (
    colbert_scores, document_representations, open_score_checkpoint, padded_vectors, sparse_matrix,
)
from zhquest.io import atomic_json
from zhquest.methods.config import load_config
from zhquest.methods.encoding import pool_embeddings
from zhquest.data.candidates import load_candidates


class ExtendedRetrievalTests(unittest.TestCase):
    def test_configuration_preserves_legacy_systems(self):
        legacy = load_config("experiment_zhquest_v3.json")
        config = load_config("experiment_zhquest_v3_extended.json")
        self.assertEqual(config["systems"][:6], legacy["systems"])
        self.assertEqual(len(config["systems"]), 12)
        self.assertEqual({config["models"][name]["lock_key"] for name in config["systems"] if name.startswith("bge-m3-")},
                         {"bge-m3"})

    def test_padding_does_not_affect_mean_pooling(self):
        hidden = torch.tensor([[[1., 2.], [3., 6.], [100., 100.]]])
        result = pool_embeddings(hidden, torch.tensor([[1, 1, 0]]), "mean")
        torch.testing.assert_close(result, torch.tensor([[2., 4.]]))

    def test_sparse_and_colbert_scores(self):
        matrix = sparse_matrix([{"1": 0.5, "4": 3.0}, {"1": 2.0}], 5)
        self.assertAlmostEqual((matrix @ matrix.T).toarray()[0, 1], 1)
        queries = [np.array([[1, 0], [0, 1], [1, 0]]), np.array([[1, 0]])]
        documents = [np.array([[-1, -1]]), np.array([[0, 1], [1, 0]])]
        scores = colbert_scores(padded_vectors(queries, "cpu"), padded_vectors(documents, "cpu"))
        torch.testing.assert_close(scores, torch.tensor([[-1., 1.], [-1., 1.]]))

    def test_colbert_checkpoint_reopens_committed_shard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path, state, matrices = open_score_checkpoint(root, "experiment", ["colbert"], (2, 4), 2)
            matrices["colbert"][:, :2] = [[1, 2], [3, 4]]
            matrices["colbert"].flush()
            state["next_document"] = 2
            atomic_json(path, state)
            _, saved, reopened = open_score_checkpoint(root, "experiment", ["colbert"], (2, 4), 2)
            self.assertEqual(saved["next_document"], 2)
            np.testing.assert_array_equal(reopened["colbert"][:, :2], [[1, 2], [3, 4]])
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                open_score_checkpoint(root, "other", ["colbert"], (2, 4), 2)
            # Release both memory maps before TemporaryDirectory unlinks files on NFS.
            del matrices, reopened

    def test_document_shard_reuses_all_three_heads(self):
        from unittest.mock import Mock

        model = Mock()
        model.encode_corpus.return_value = {
            "dense_vecs": np.array([[0.2, 0.8], [0.4, 0.6]], dtype=np.float16),
            "lexical_weights": [{"1": np.float16(0.25)}, {}],
            "colbert_vecs": [np.array([[1, 0], [0, 1]], dtype=np.float16), np.array([[1, 1]], dtype=np.float16)],
        }
        options = {"return_dense": True, "return_sparse": True, "return_colbert_vecs": True}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shard.npz"
            original, loaded = document_representations(path, model, ["甲", "乙"], options, 3)
            self.assertFalse(loaded)
            restored, loaded = document_representations(path, model, ["甲", "乙"], options, 3)
            self.assertTrue(loaded)
            model.encode_corpus.assert_called_once()
            np.testing.assert_array_equal(original["dense_vecs"], restored["dense_vecs"])
            self.assertEqual(original["lexical_weights"], restored["lexical_weights"])
            for old, new in zip(original["colbert_vecs"], restored["colbert_vecs"]):
                np.testing.assert_array_equal(old, new)

    def test_candidate_order_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ranking.parquet"
            data = {"query_id": ["q", "q"], "corpus_id": ["d2", "d1"], "rank": [2, 1], "score": [0.5, 1.0]}
            pq.write_table(pa.table(data), path)
            self.assertEqual(load_candidates(path, ["q"], {"d1", "d2"}, 2), {"q": [["d1", 1.0], ["d2", 0.5]]})
            data["corpus_id"][0] = "d1"
            pq.write_table(pa.table(data), path)
            with self.assertRaisesRegex(ValueError, "Invalid Top-2 pool"):
                load_candidates(path, ["q"], {"d1", "d2"}, 2)

    @unittest.skipUnless(importlib.util.find_spec("problog"), "ProbLog optional dependency")
    def test_orlog_negation_with_repeated_predicate(self):
        predicates, rules = parse_orlog('{"predicates":{"p1":"甲","p2":"乙"},"expression":"p1 and not (p1 and p2)"}')
        self.assertEqual(list(predicates), ["p1", "p2"])
        self.assertAlmostEqual(problog_score(rules, {"p1": 0.6, "p2": 0.25}), 0.45)
        self.assertAlmostEqual(problog_score(rules, {"p1": 1.0, "p2": 0.0}), 1.0)
        with self.assertRaises(ValueError):
            parse_orlog('{"predicates":{"p1":"甲"},"expression":"p1()"}')

    def test_nsir_encodes_operators_and_marks_only_their_first_retained_token(self):
        from transformers import BertTokenizerFast

        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "甲", "乙", "且", "或", "非", "异"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.txt"
            path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(path))

        scorer = NSIR.__new__(NSIR)
        scorer.cache = scorer.parser = None
        scorer.encoder = SimpleNamespace(
            tokenizer=tokenizer,
            device="cpu",
            model=lambda input_ids, **kwargs: SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1)),
        )
        forms = ["甲∧乙", "甲∨乙", "非甲⊕¬乙", "甲" * 509 + "⊕"]
        self.addCleanup(NSIR.represent.cache_clear)
        with patch("zhquest.methods.rerank.nsir.cached_generation", side_effect=forms), patch(
            "zhquest.methods.rerank.nsir.nsir_vectors", side_effect=lambda text, fol, weights: torch.column_stack((fol, weights))
        ):
            encoded = [scorer.represent(str(index), "检索查询") for index in range(len(forms))]

        def tokens_with_weights(rows):
            return [(vocab[int(token_id)], int(weight)) for token_id, weight in rows.tolist()]

        self.assertEqual(tokens_with_weights(encoded[0])[2], ("且", 1))
        self.assertEqual(tokens_with_weights(encoded[1])[2], ("或", 1))
        self.assertEqual(tokens_with_weights(encoded[2])[1:-1],
                         [("非", 0), ("甲", 0), ("异", 1), ("或", 0), ("非", -1), ("乙", 0)])
        self.assertEqual(tokens_with_weights(encoded[3])[-2:], [("异", 0), ("[SEP]", 0)])

    @unittest.skipUnless(importlib.util.find_spec("ot"), "POT optional dependency")
    def test_nsir_scores_match_explicit_connective_attention(self):
        import ot
        from torch.nn.functional import normalize

        text = torch.tensor([[1., 0.], [0., 1.]])
        fol = torch.tensor([[0., 1.], [1., 0.]])
        cost = np.array([[1., 0.], [0., 1.]])
        transport = torch.as_tensor(ot.emd([0.5, 0.5], [0.5, 0.5], cost), dtype=torch.float32)
        flags = torch.tensor([0., -1.])
        weights = flags.expand_as(transport).masked_fill(transport > 0, 0)
        adjusted = text[:, None, :] + weights[:, :, None] * fol[None, :, :]
        attention = torch.einsum("nd,mnd->nm", fol, adjusted).softmax(dim=1)
        explicit = torch.einsum("nm,mnd->nd", attention, adjusted).mean(dim=0)
        _, actual = nsir_vectors(text, fol, flags)
        torch.testing.assert_close(actual, normalize(explicit, dim=0))
