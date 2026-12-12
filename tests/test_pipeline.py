from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.prepare_bassani_dataset import prepare_bassani_subset
from src.data_loader import build_smoke_dataset, load_personalized_search_jsonl
from src.persona_builder import build_user_persona
from src.vector_ops import compute_centroid, fuse_matrix, fuse_vectors, l2_normalize


class TestVectorOps(unittest.TestCase):
    def test_l2_normalize_unit_norm_and_zero_guard(self) -> None:
        v = np.array([3.0, 4.0], dtype=np.float32)
        normed = l2_normalize(v)
        self.assertAlmostEqual(float(np.linalg.norm(normed)), 1.0, places=5)
        self.assertTrue(np.allclose(normed, [0.6, 0.8], atol=1e-5))

        zero = np.zeros(3, dtype=np.float32)
        self.assertTrue(np.allclose(l2_normalize(zero), zero))

    def test_centroid_is_renormalized_to_unit_norm(self) -> None:
        # Two orthogonal unit vectors: unnormalized mean has norm 1/sqrt(2) < 1
        embs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        centroid = compute_centroid(embs)
        self.assertAlmostEqual(float(np.linalg.norm(centroid)), 1.0, places=5)

    def test_fuse_vectors_endpoints_and_batch(self) -> None:
        q = np.array([1.0, 0.0], dtype=np.float32)
        h = np.array([0.0, 1.0], dtype=np.float32)
        self.assertTrue(np.allclose(fuse_vectors(q, h, alpha=0.0), q, atol=1e-5))
        self.assertTrue(np.allclose(fuse_vectors(q, h, alpha=1.0), h, atol=1e-5))

        batch = fuse_matrix(np.stack([q, q]), np.stack([h, h]), alpha=0.5)
        self.assertEqual(batch.shape, (2, 2))
        self.assertAlmostEqual(float(np.linalg.norm(batch[0])), 1.0, places=5)


class TestDataAndPersona(unittest.TestCase):
    def test_smoke_dataset_and_persona_no_leakage(self) -> None:
        corpus, val_samples, test_samples = build_smoke_dataset()
        self.assertGreater(len(corpus), 0)
        self.assertGreater(len(val_samples), 0)
        self.assertGreater(len(test_samples), 0)

        for sample in val_samples + test_samples:
            hist_ids = {d.doc_id for d in sample.history_docs}
            self.assertTrue(hist_ids.isdisjoint(set(sample.relevant_doc_ids)))
            persona = build_user_persona(sample)
            self.assertIn(sample.history_docs[0].title, persona)

    def test_prepare_bassani_subset_and_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw_domain"
            out_dir = Path(tmp) / "subset"
            (raw_dir / "val").mkdir(parents=True)
            (raw_dir / "test").mkdir(parents=True)

            docs = [
                {"id": "d1", "title": "Doc 1", "text": "History doc"},
                {"id": "d2", "title": "Doc 2", "text": "Relevant doc"},
                {"id": "d3", "title": "Doc 3", "text": "BM25 distractor"},
                {"id": "d4", "title": "Doc 4", "text": "Unreferenced doc"},
            ]
            (raw_dir / "collection.jsonl").write_text(
                "\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8"
            )
            val_row = {
                "id": "vq1",
                "user_id": "u1",
                "text": "search query",
                "user_doc_ids": ["d1"],
                "rel_doc_ids": ["d2"],
                "bm25_doc_ids": ["d3"],
            }
            test_row = {
                "id": "tq1",
                "user_id": "u1",
                "text": "another query",
                "user_doc_ids": ["d1"],
                "rel_doc_ids": ["d2"],
                "bm25_doc_ids": ["d3"],
            }
            (raw_dir / "val" / "queries.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")
            (raw_dir / "test" / "queries.jsonl").write_text(json.dumps(test_row) + "\n", encoding="utf-8")

            stats = prepare_bassani_subset(raw_dir, out_dir, max_val_queries=5, max_test_queries=5, bm25_pool_k=1)
            self.assertEqual(stats, {"corpus_docs": 3, "val_queries": 1, "test_queries": 1})

            corpus, val_s, test_s = load_personalized_search_jsonl(str(out_dir), 5, 5, 5)
            self.assertNotIn("d4", corpus)
            self.assertEqual(len(val_s), 1)
            self.assertEqual(len(test_s), 1)
            self.assertEqual(test_s[0].relevant_doc_ids, ["d2"])

            # Also verify streaming extraction directly from a .zip archive
            import zipfile

            zip_path = Path(tmp) / "computer_science.zip"
            out_zip_dir = Path(tmp) / "subset_zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.write(raw_dir / "collection.jsonl", arcname="computer_science/collection.jsonl")
                zf.write(raw_dir / "val" / "queries.jsonl", arcname="computer_science/val/queries.jsonl")
                zf.write(raw_dir / "test" / "queries.jsonl", arcname="computer_science/test/queries.jsonl")

            zip_stats = prepare_bassani_subset(zip_path, out_zip_dir, max_val_queries=5, max_test_queries=5, bm25_pool_k=1)
            self.assertEqual(zip_stats, {"corpus_docs": 3, "val_queries": 1, "test_queries": 1})


if __name__ == "__main__":
    unittest.main()
