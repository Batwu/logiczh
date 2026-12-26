"""Exercise the public composition entry points without downloading models."""
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from zhquest.contracts import Dataset, Labels
from zhquest.evaluation.evaluator import score_saved
from zhquest.io import atomic_json
from .. import create_method
from ..config import EXTENDED_CONFIG, ROOT, load_config
from . import core, dense, recursive_lao, sparse


def fixture():
    a, b, c = ({"op": "ATOM", "atom": key, "text": text} for key, text in zip("abc", "甲乙丙"))

    def binary(op, left, right):
        return {"op": op, "left": left, "right": right}

    nb, nc = ({"op": "NOT", "arg": leaf} for leaf in (b, c))
    trees = {"q1": a, "q2": binary("AND", a, b), "q3": binary("OR", a, b),
             "q4": binary("AND", a, nb), "q5": binary("AND", binary("AND", a, b), c),
             "q6": binary("OR", binary("OR", a, b), c), "q7": binary("AND", binary("AND", a, b), nc),
             "q8": binary("AND", binary("OR", a, b), nc),
             "q9": binary("AND", a, binary("AND", nb, nc)),
             "q10": binary("AND", a, binary("OR", nb, nc)),
             "q11": binary("OR", binary("AND", a, b), c), "q12": binary("AND", a, binary("OR", b, c))}
    docs = [{"id": str(i), "title": "", "text": f"文档{i}"} for i in range(6)]
    queries = [{"id": key, "text": f"题面{key}"} for key in trees]
    meta = {key: {"template_id": key.upper(), "domain": "film", "has_not": key in ("q4", "q7", "q8", "q9", "q10")}
            for key in trees}
    return Dataset(docs, queries, meta, Labels({key: {"0"} for key in trees}, {}, {}, set()),
                   {"dataset_sha256": "fixture", "corpus_ids_sha256": "documents"}, trees)


def read(folder, name="metrics.json"):
    return json.loads((folder / name).read_text())


class CompositionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = fixture()
        self.enterContext(patch.object(core, "load_dataset", return_value=self.data))
        self.enterContext(patch("run_composition.ROOT", self.root))

    def check_report(self, folder):
        metrics = read(folder)
        ranking = pq.ParquetFile(folder / "ranking.parquet")
        self.assertEqual(ranking.metadata.num_rows, metrics["ranking_rows_verified"])
        offline = score_saved(folder, self.data, self.root / "offline")
        self.assertEqual(offline["summary"], metrics["summary"])

    def test_dense_backbones_and_default_match_across_entry_points(self):
        import run_composition

        systems = ["bge-small", "bge-base", "bge-large", "bge-m3-dense", "qwen3-0.6b",
                   "qwen3-4b", "qwen3-8b", "m-e5-large-instruct", "gte-qwen2-1.5b"]
        with patch.object(run_composition, "run_dense") as run:
            for name in ("booldecomposed", "itlr"):
                self.assertCountEqual(create_method(name).spec.backbones, systems)
                run_composition.main([name])
                self.assertEqual(run.call_args.args[2], ["qwen3-4b"])
                run_composition.main([name, "--systems", *systems])
                self.assertEqual(run.call_args.args[2], systems)
                for system in systems:
                    create_method(name, backbone=system).run()
                    self.assertEqual(run.call_args.args[2], [system])

    def test_dense_inputs_original_not_and_empty_results(self):
        docs = np.array([[1, 0], [.8, .6], [.6, .8], [0, 1], [-1, 0], [0, -1]], np.float32)
        vectors = {"甲": [1, 0], "乙": [0, 1], "丙": [1, 0]}
        encoder = Mock(side_effect=lambda _, texts, *args: (np.array([vectors[t] for t in texts], np.float32), "encoded"))
        base = ({"top_k": 2}, {"device": "cpu"}, docs, "base-signature")
        with patch.object(dense, "find_base", return_value=ROOT / "base"), \
                patch.object(dense, "resolve_model", return_value=("locked", {})) as resolver, \
                patch.object(dense, "open_base", return_value=base), patch.object(dense, "atom_vectors", encoder):
            outputs = [create_method(name, per_template=1).run()
                       for name in ("booldecomposed", "itlr")]
        self.assertEqual(encoder.call_count, 2)
        self.assertEqual(encoder.call_args.args[0], "qwen3-4b")
        self.assertEqual(encoder.call_args_list[0], encoder.call_args_list[1])
        self.assertEqual(encoder.call_args.args[1], sorted(vectors))
        self.assertEqual(resolver.call_args.kwargs, {"offline": True})
        boolean, numeric = outputs
        self.assertEqual(read(boolean, "sample.json"), read(numeric, "sample.json"))
        trees = read(boolean, "query_inputs.json")["queries"]
        self.assertEqual(trees["q9"]["right"]["op"], "OR")
        self.assertEqual(trees["q10"]["right"]["op"], "AND")
        for plan in read(numeric, "plans.json")["plans"]:
            self.assertEqual(plan["ast"], self.data.annotations[plan["query_id"]])
        states = pq.read_table(boolean / "qwen3-4b/queries.parquet").to_pylist()
        empty = next(row for row in states if row["query_id"] == "q4")
        self.assertEqual((empty["status"], empty["returned_count"], empty["gold_removed_by_difference"]),
                         ("completed", 0, 1))
        for output in outputs:
            self.check_report(output / "qwen3-4b")

    def test_setcomp_runs_recursive_lao_on_all_templates_and_reuses_index(self):
        cfg = {**load_config(EXTENDED_CONFIG), "top_k": 2, "output_dir": str(self.root / "base")}
        source = Path(cfg["output_dir"])
        lock = {"revision": "fixture"}
        details = dict(mode="sparse", model=lock, FlagEmbedding=version("FlagEmbedding"), device="cpu",
                       dtype="float32", batch_size=7, max_length=8192, query_count=len(self.data.queries),
                       document_count=6, document_cache_signature="sig")
        atomic_json(source / "dataset.json", self.data.summary)
        atomic_json(source / sparse.SYSTEM / "metrics.json", {"details": details})
        model = Mock(tokenizer=range(3))
        model.encode_queries.return_value = {"lexical_weights": [{"0": 1}, {"1": 1}, {"2": 1}]}
        docs = csr_matrix(np.arange(18, dtype=np.float32).reshape(6, 3))
        with patch.object(sparse, "load_config", return_value=cfg), \
                patch.object(sparse, "resolve_model", return_value=("path", lock)), \
                patch.object(sparse, "load_m3", return_value=model) as load, \
                patch.object(recursive_lao, "read_documents", return_value=(docs, "sig")) as shards:
            method = create_method("setcomp-lsr", per_template=1)
            recursive = method.run()
            load.assert_called_once_with("path", "cpu", "float32")
            model.encode_queries.assert_called_once_with(sorted("甲乙丙"), batch_size=7, max_length=8192,
                                                          return_dense=False, return_sparse=True,
                                                          return_colbert_vecs=False)
            evaluation = read(recursive, "evaluation.json")
            self.assertEqual(evaluation["method"], "setcomp-lsr")
            self.assertEqual(evaluation["variant"], "recursive-lao")
            self.assertEqual(evaluation["query_ids"], read(recursive, "sample.json")["query_ids"])
            self.assertCountEqual(evaluation["query_ids"], [f"q{i}" for i in range(1, 13)])
            self.assertEqual(read(recursive)["cpt_terms_per_operand"], 15)
            self.assertEqual(read(recursive)["cpt_query_weight"], "sqrt_product")
            self.assertEqual(read(recursive)["mixed_degree_alignment"], "diagonal")
            self.assertFalse(read(recursive)["reused_csc_index"])
            self.assertEqual(read(recursive)["query_count"], len(self.data.queries))
            self.check_report(recursive)
            method.run()
            shards.assert_called_once()
            self.assertTrue(read(recursive)["reused_csc_index"])
            self.assertEqual(model.encode_queries.call_args_list, [model.encode_queries.call_args_list[0]] * 2)
            details["mode"] = "dense"
            atomic_json(source / sparse.SYSTEM / "metrics.json", {"details": details})
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                method.run()
            self.assertEqual(load.call_count, 2)

    def test_duplicate_ranks_do_not_replace_existing_export(self):
        path = self.root / "ranking.parquet"
        path.write_bytes(b"previous")
        with self.assertRaisesRegex(ValueError, "Invalid ranking"):
            core.export_and_verify(path, ["q"], ["a"], [[0, 0]], [[1., 1.]])
        self.assertEqual(path.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [path])
