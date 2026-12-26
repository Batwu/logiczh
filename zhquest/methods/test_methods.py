"""Offline integration checks for the shared method boundary."""
import collections
from importlib import import_module
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pyarrow.parquet as pq

from zhquest.contracts import Dataset, Labels
from zhquest.io import atomic_json, digest
from zhquest.methods import METHODS, MethodConfig, MethodInput, QueryResult, create_method, write_results
from zhquest.methods.base import export_ranking
from zhquest.methods.cache import (
    cached_generation, checked_m3_signature, dense_signature, m3_signature, open_vectors, save_progress,
)
from zhquest.methods.config import EXTENDED_CONFIG, load_agent_config, load_config
from zhquest.methods.registry import BASE, RERANKERS
from zhquest.methods.resources import choose_device, device_scope, resolve_model
from zhquest.methods.runner import arguments


class MethodTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_catalog_is_lazy_and_complete(self):
        subprocess.run([sys.executable, "-B", "-S", "-c",
                        "from zhquest.methods import METHODS; assert len(METHODS) == 22"], check=True)
        self.assertEqual(collections.Counter(spec.interface for spec in METHODS.values()),
                         {"retrieval": 13, "composition": 3, "agent": 2, "rerank": 4})
        self.assertEqual(set(BASE), set(load_config(EXTENDED_CONFIG)["systems"]))
        self.assertNotIn("base", METHODS)
        self.assertNotIn("recursive-lao", METHODS)
        with self.assertRaises(TypeError):
            METHODS["custom"] = None

    def test_every_executor_accepts_config_without_inference(self):
        options = {"logicol": {"checkpoint": self.folder},
                   "abseeker": {"mode": "replay", "output": self.folder},
                   "dci-agent-lite": {"mode": "prepare"}}
        original = list(sys.argv)
        for key, spec in METHODS.items():
            with self.subTest(method=key):
                method = create_method(key, **options.get(key, {}))
                module = import_module(spec.module)
                with patch.object(module, "main", return_value=self.folder) as main, method:
                    self.assertEqual(method.run(), self.folder)
                    args, = main.call_args.args
                    if key in BASE:
                        self.assertEqual(args[args.index("--systems") + 1], key)
                    if key in RERANKERS:
                        self.assertEqual(args[args.index("--methods") + 1], key)
                        self.assertEqual(args[args.index("--top-k") + 1], "50")
        self.assertEqual(sys.argv, original)

    def test_bm25_public_api_writes_evaluable_output_and_resumes(self):
        from zhquest.evaluation.evaluator import score_saved
        inputs = Dataset([{"id": "d", "title": "甲", "text": "电影"}],
                         [{"id": "q", "text": "电影"}],
                         {"q": {"template_id": "Q1", "domain": "film", "has_not": False}},
                         Labels({"q": {"d"}}, {}, {}, set()),
                         {"dataset_sha256": "test", "corpus_ids_sha256": "docs"})
        config = self.folder / "input.json"
        atomic_json(config, {**load_config(), "output_dir": str(self.folder / "results")})
        with patch("run_experiment.load_dataset", return_value=inputs), \
                create_method("bm25", config=config, device="cpu", offline=True) as method:
            output = method.run()
            with patch("zhquest.methods.retrieval.bm25.BM25.build_index", side_effect=AssertionError("ranked twice")):
                self.assertEqual(method.run(), output)
            for name in ("ranking.parquet", "queries.parquet"):
                with self.subTest(missing=name):
                    missing = output / "bm25" / name
                    missing.unlink()
                    self.assertEqual(method.run(), output)
                    self.assertTrue(missing.is_file())
        report = score_saved(output / "bm25", inputs, self.folder / "offline")
        self.assertEqual(report["summary"][0]["recall_at_50"], 1)

    def test_composition_backbone_and_runtime_settings(self):
        cfg = MethodConfig("setcomp-lsr", per_template=1)
        self.assertEqual(METHODS[cfg.name].module, "run_composition")
        self.assertEqual(arguments(cfg), ["setcomp-lsr", "--per-template", "1"])
        self.assertEqual(arguments(MethodConfig("setcomp-lsr")), ["setcomp-lsr"])
        self.assertEqual(arguments(MethodConfig("itlr", backbone="bge-large")), ["itlr", "--systems", "bge-large"])
        args = arguments(MethodConfig("bge-m3-dense", batch_size=2, offline=True, device="cuda:1"))
        self.assertIn("--offline", args)
        self.assertIn("cuda:1", args)
        self.assertEqual(args[args.index("--runtime-batch-size") + 1], "2")

    def test_reject_incompatible_settings_before_loading(self):
        for name, kwargs in [
            ("other", {}), ("itlr", {"backbone": "bm25"}), ("logicol", {}),
            ("bm25", {"checkpoint": self.folder}),
            ("nsir", {"top_k": 9}), ("nsir", {"batch_size": True}), ("nsir", {"device": "cuda:-1"}),
            ("abseeker", {"mode": "run", "output": self.folder}), ("dci-agent-lite", {"mode": "run", "offline": True}),
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                create_method(name, **kwargs)
        path = self.folder / "bad.json"
        atomic_json(path, {"extends": str(path)})
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            load_config(path)
        cfg = load_config(EXTENDED_CONFIG)
        cfg["models"]["bge-m3-dense"]["m3_mode"] = "colbert"
        atomic_json(path, cfg)
        with self.assertRaisesRegex(ValueError, "m3_mode"):
            load_config(path)
        atomic_json(path, {"max_ranked_documents": 51})
        with self.assertRaises(ValueError):
            load_agent_config("dci-agent-lite", path)

    def test_method_inputs_hide_labels_and_restrict_corpus(self):
        q = {"id": "q", "text": "query", "gold": "hidden"}
        data = SimpleNamespace(queries=[q], labels={"q": "a"}, annotations={"q": {"op": "AND"}},
                               corpus=[{"id": k, "title": k, "text": "doc", "label": 1} for k in "ab"])
        for name, spec in METHODS.items():
            pool = {"q": [("b", 1)]} if spec.needs_candidates else None
            view = MethodInput.from_dataset(data, name, candidates=pool)
            self.assertFalse(hasattr(view, "labels"))
            self.assertEqual(view.queries, [{"id": "q", "text": "query"}])
            self.assertEqual(view.annotations is not None, spec.annotated)
            self.assertEqual([doc["id"] for doc in view.corpus],
                             [] if spec.family == "agent" else ["b"] if pool else ["a", "b"])
            self.assertTrue(all("label" not in doc for doc in view.corpus))
        with self.assertRaises(ValueError):
            MethodInput.from_dataset(data, "nsir", candidates={"q": [("bad", 1)]})
        with self.assertRaises(ValueError):
            MethodInput.from_dataset(data, "bm25", candidates={})

    def test_ragged_and_multi_route_export_is_atomic(self):
        path = self.folder / "ranking.parquet"
        states = write_results(path, [QueryResult("q", ["b", "a"], route="first"),
                                      QueryResult("q", [], route="second", status="failed"),
                                      QueryResult("b", [], route="first")])
        self.assertEqual([s["returned_count"] for s in states], [2, 0, 0])
        self.assertEqual(states[1]["status"], "failed")
        rows = pq.read_table(path).to_pydict()
        self.assertEqual(rows["corpus_id"], ["b", "a"])
        self.assertEqual(rows["score"], [None, None])
        for invalid in ([QueryResult("q", ["a"], [])], [QueryResult("q", [])] * 2):
            with self.assertRaises(ValueError):
                write_results(path, invalid)
        with self.assertRaises(ValueError):
            export_ranking(path, [[-1]], [[0]], ["doc"], ["q"])
        self.assertEqual(pq.read_table(path).to_pydict(), rows)
        export_ranking(path, [[1, 0], []], [[1, 1], []], ["a", "b"], ["q", "q2"])
        self.assertEqual(pq.read_table(path)["corpus_id"].to_pylist(), ["b", "a"])

    def test_device_cleanup_on_failure(self):
        with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=2), \
                patch("zhquest.methods.resources.empty_device_cache") as empty:
            with self.assertRaisesRegex(RuntimeError, "interrupted"), device_scope():
                self.assertEqual(choose_device("cuda:1"), "cuda:1")
                self.assertEqual(choose_device("cpu"), "cpu")
                raise RuntimeError("interrupted")
            empty.assert_called_once_with("cuda:1")
            with self.assertRaisesRegex(RuntimeError, "index"):
                choose_device("cuda:2")

    def test_bge_large_download_includes_pinned_weights(self):
        spec = load_config()["models"]["bge-large"]
        with patch("huggingface_hub.snapshot_download") as download:
            resolve_model("bge-large", spec)
        self.assertIn("pytorch_model.bin", download.call_args.kwargs["allow_patterns"])

    def test_frozen_revision_and_offline_resolution(self):
        spec = {"model_id": "model", "lock_key": "shared"}
        with patch("zhquest.methods.resources.ROOT", self.folder), \
                patch("huggingface_hub.snapshot_download", return_value="local") as download:
            with self.assertRaisesRegex(RuntimeError, "frozen"):
                resolve_model("alias", spec, offline=True)
            download.assert_not_called()
            lock = {"shared": {"revision": "a" * 40, "model_id": "model"}}
            atomic_json(self.folder / "models.lock.json", lock)
            self.assertEqual(resolve_model("alias", spec, offline=True), ("local", lock["shared"]))
            self.assertTrue(download.call_args.kwargs["local_files_only"])
            with self.assertRaises(ValueError):
                resolve_model("alias", {**spec, "model_id": "other"}, offline=True)

    def test_vectors_require_exact_progress_shape_and_signature(self):
        key = dense_signature({}, "rev", "cpu", "float32", digest(["a"]), digest(["b"]))
        self.assertNotEqual(key, dense_signature({}, "rev", "cpu", "float16", digest(["a"]), digest(["b"])))
        args = self.folder, "documents", key, (2, 3)
        vectors, state = open_vectors(*args)
        vectors[:] = 1
        save_progress(self.folder, "documents", vectors, state, 1, 0.1)
        self.assertIsNone(open_vectors(*args, readonly=True)[0])
        save_progress(self.folder, "documents", vectors, state, 2, 0.2)
        saved, _ = open_vectors(*args, readonly=True)
        self.assertFalse(saved.flags.writeable)
        np.testing.assert_array_equal(saved, vectors)
        for bad_key, shape in [("other", (2, 3)), (key, (2, 4))]:
            with self.assertRaises(ValueError):
                open_vectors(self.folder, "documents", bad_key, shape)
        state["completed"] = 3
        atomic_json(self.folder / "documents.state.json", state)
        with self.assertRaisesRegex(ValueError, "progress"):
            open_vectors(*args)

    def test_m3_and_generation_cache_identity(self):
        details = dict(model="rev", max_length=8, device="cpu", batch_size=4, search="exact",
                       dtype="float32", FlagEmbedding="test", joint_modes=["sparse", "dense"])
        key = m3_signature("docs", details, ["dense", "sparse"])
        details["document_cache_signature"] = key
        self.assertEqual(checked_m3_signature("docs", details), key)
        with self.assertRaises(ValueError):
            checked_m3_signature("other", details)
        loaded = Mock(lock={"revision": "a"})
        loaded.generate.return_value = "text"
        for _ in range(2):
            self.assertEqual(cached_generation(self.folder, loaded, "query"), "text")
        loaded.generate.assert_called_once_with("query")
        loaded.lock["revision"] = "b"
        cached_generation(self.folder, loaded, "query")
        self.assertEqual(loaded.generate.call_count, 2)
