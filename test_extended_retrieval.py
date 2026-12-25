import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from m3_retrieval import colbert_block, document_representations, open_score_checkpoint, sparse_matrix
from run_experiment import atomic_json, load_config, pool_embeddings
from run_rerank import load_candidates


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
        np.testing.assert_allclose(colbert_block(queries, documents, "cpu"), [[-1, 1], [-1, 1]])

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
