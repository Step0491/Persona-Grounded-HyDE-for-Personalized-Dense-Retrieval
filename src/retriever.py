from __future__ import annotations

from typing import Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.data_loader import Document, SearchSample
from src.vector_ops import compute_centroid, fuse_vectors, l2_normalize


class DenseSearchRetriever:
    """FAISS cosine-similarity retriever with BGE query instruction and vector fusion."""

    def __init__(
        self,
        bi_encoder_name: str,
        corpus: Dict[str, Document],
        query_instruction: str = "",
    ) -> None:
        self.doc_ids: List[str] = list(corpus.keys())
        self.doc_texts: List[str] = [corpus[did].to_text() for did in self.doc_ids]
        self.query_instruction = query_instruction
        self._encoder = SentenceTransformer(bi_encoder_name)

        doc_embeddings = self.encode_documents(self.doc_texts)
        self._doc_emb_map: Dict[str, np.ndarray] = {
            did: doc_embeddings[idx] for idx, did in enumerate(self.doc_ids)
        }
        self._index = faiss.IndexFlatIP(doc_embeddings.shape[1])
        self._index.add(doc_embeddings)

    def encode_documents(self, texts: List[str]) -> np.ndarray:
        """Encode passages/documents without query prefix, L2-normalized."""
        embs = self._encoder.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embs.astype(np.float32)

    def encode_queries(self, queries: List[str]) -> np.ndarray:
        """Encode explicit search queries with optional query instruction, L2-normalized."""
        prefixed = [f"{self.query_instruction}{q}" if self.query_instruction else q for q in queries]
        embs = self._encoder.encode(
            prefixed,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embs.astype(np.float32)

    def compute_raw_profile_vector(self, query_vec: np.ndarray, sample: SearchSample) -> np.ndarray:
        """Combine query vector with historical document centroid (avoids 512-token truncation)."""
        hist_vecs = [self._doc_emb_map[d.doc_id] for d in sample.history_docs if d.doc_id in self._doc_emb_map]
        if not hist_vecs:
            return query_vec
        hist_centroid = compute_centroid(np.stack(hist_vecs, axis=0))
        return fuse_vectors(query_vec, hist_centroid, alpha=0.5)

    def compute_hyde_centroid(self, hypothetical_docs: List[str]) -> np.ndarray:
        """Encode k hypothetical documents (no query prefix) and L2-renormalize their centroid."""
        return compute_centroid(self.encode_documents(hypothetical_docs))

    def search_from_vectors(
        self,
        query_ids: List[str],
        query_vectors: np.ndarray,
        top_k: int,
    ) -> Dict[str, Dict[str, float]]:
        """Search FAISS index using precomputed L2-normalized query vectors."""
        k = min(top_k, len(self.doc_ids))
        scores, indices = self._index.search(l2_normalize(query_vectors), k)

        run: Dict[str, Dict[str, float]] = {}
        for row_idx, qid in enumerate(query_ids):
            q_scores: Dict[str, float] = {}
            for col_idx in range(k):
                pos = int(indices[row_idx, col_idx])
                if pos >= 0:
                    q_scores[self.doc_ids[pos]] = float(scores[row_idx, col_idx])
            run[qid] = q_scores
        return run
