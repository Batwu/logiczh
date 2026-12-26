"""Offline tests of the published tables. No internal raw files or checkpoints required."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import pyarrow as pa

import zhquest_release as release
from zhquest.data.validation import validate_tables


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, cls.witnesses = release.verify(release.RELEASE)

    def test_release_counts_and_confirmed_pairs(self):
        self.assertEqual({k: len(v) for k, v in self.tables.items()}, release.COUNTS)
        pairs = {p["pair_id"]: p["contrast_type"] for p in self.tables["contrast_pairs"].to_pylist()}
        self.assertEqual({p for p, *_ in self.witnesses}, pairs.keys())
        self.assertEqual(Counter(pairs[p] for p, *_ in self.witnesses),
                         {"logic": 42445, "replace": 5859, "add_remove": 2958})
        self.assertEqual(len({(p, d) for p, d, _, _ in self.witnesses}), 51262)

    def test_only_natural_language_leaves(self):
        def leaf_count(node):
            if node["op"] == "ATOM":
                return 1
            if node["op"] == "NOT":
                return leaf_count(node["arg"])
            return leaf_count(node["left"]) + leaf_count(node["right"])

        texts = {}
        references = 0
        for row in self.tables["queries"].to_pylist():
            ast = json.loads(row["ast_json"])
            restored = release.tree(ast, texts, embed=False)
            self.assertEqual(ast, release.tree(restored, texts, embed=True))
            references += leaf_count(ast)
        self.assertEqual((len(texts), references), (1351, 8227))

    def test_reject_ambiguous_or_extra_leaf_content(self):
        leaf = {"op": "ATOM", "atom": "a", "text": "题面"}
        tree = {"op": "NOT", "arg": leaf}
        texts = {}
        self.assertEqual(release.tree(tree, texts, embed=False),
                         {"op": "NOT", "arg": {"op": "ATOM", "atom": "a"}})
        for bad in ({**leaf, "text": "另一题"}, {**leaf, "compact_text": "标签"},
                    {**leaf, "property_id": "P161"}, {**leaf, "value_name": "值"},
                    {"op": "NOT", "child": leaf}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                release.tree(bad, texts, embed=False)
        with self.assertRaises(ValueError):
            release.tree({"op": "ATOM", "atom": "missing"}, texts, embed=True)

    def test_duplicate_edge_is_invalid_even_when_reversed(self):
        pairs = self.tables["contrast_pairs"].to_pylist()
        first, second = pairs[:2]
        second.update(query_a=first["query_b"], query_b=first["query_a"])
        with self.assertRaisesRegex(ValueError, "Duplicate edge"):
            validate_tables({**self.tables, "contrast_pairs": pa.Table.from_pylist(pairs)})

    def test_archive_contains_exactly_six_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "release.zip"
            release.pack(release.RELEASE, path)
            with ZipFile(path) as archive:
                self.assertEqual(len(archive.namelist()), 6)
                for name in [*release.FILES, "manifest.json"]:
                    self.assertEqual(archive.read(f"ZhQuest-3.4/{name}"),
                                     (release.RELEASE / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
