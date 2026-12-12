from __future__ import annotations

import numpy as np


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D array while guarding against zero-norm vectors."""
    if vec.ndim == 1:
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 1e-12 else vec.astype(np.float32)
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (vec / norms).astype(np.float32)


def compute_centroid(embeddings: np.ndarray) -> np.ndarray:
    """Compute the mean vector of a 2D embedding matrix and L2-renormalize it."""
    return l2_normalize(np.mean(embeddings, axis=0))


def fuse_vectors(query_vec: np.ndarray, hyde_vec: np.ndarray, alpha: float) -> np.ndarray:
    """Linearly combine query and HyDE vectors with weight alpha and L2-renormalize."""
    return l2_normalize(alpha * hyde_vec + (1.0 - alpha) * query_vec)


def fuse_matrix(query_matrix: np.ndarray, hyde_matrix: np.ndarray, alpha: float) -> np.ndarray:
    """Batch linear fusion over (N, D) query and HyDE embedding matrices."""
    return l2_normalize(alpha * hyde_matrix + (1.0 - alpha) * query_matrix)
