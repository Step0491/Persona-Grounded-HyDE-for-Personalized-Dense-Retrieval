from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Document:
    """Represents a searchable document in the corpus."""

    doc_id: str
    title: str
    text: str

    def to_text(self) -> str:
        """Format document for dense/lexical indexing."""
        if self.text:
            return f"{self.title}. {self.text}"
        return self.title


@dataclass
class SearchSample:
    """Represents one personalized search query with temporal user history."""

    query_id: str
    user_id: str
    query_text: str
    history_docs: List[Document]
    relevant_doc_ids: List[str]


def build_smoke_dataset() -> Tuple[Dict[str, Document], List[SearchSample], List[SearchSample]]:
    """Build a compact Personalized Search dataset with ambiguous queries for local verification."""
    raw_docs = [
        ("d1", "Gradient Descent for Deep Neural Networks", "Optimization algorithms including Adam, SGD with momentum, and learning rate schedules for neural networks."),
        ("d2", "PyTorch Memory and CUDA Kernel Optimization", "Techniques to reduce GPU memory footprint and speed up tensor operations in deep learning."),
        ("d3", "Transformer Attention Scaling", "Efficient self-attention variants and mixed-precision training for large language models."),
        ("d4", "Convex Optimization in Machine Learning", "Theoretical foundations of gradient methods, duality, and regularization in ML."),
        ("d5", "PostgreSQL Query Plan Optimization", "Using EXPLAIN ANALYZE, B-tree indexes, and vacuum tuning for fast relational database queries."),
        ("d6", "Asyncio Concurrency in Python Web APIs", "Scaling FastAPI and Starlette microservices using non-blocking I/O and connection pooling."),
        ("d7", "Redis Caching Patterns for Backend Systems", "Reducing database load with write-through caching, TTL strategies, and distributed locks."),
        ("d8", "High-Throughput Python Data Pipelines", "Optimizing serialization, multiprocessing, and memory buffers in backend ETL services."),
        ("d9", "Bayesian Neural Networks for Uncertainty", "Variational inference and Monte Carlo dropout for calibrated predictions in deep learning."),
        ("d10", "Bayesian A/B Testing in E-Commerce", "Using conjugate priors and posterior probabilities to evaluate online conversion experiments."),
        ("d11", "Probabilistic Graphical Models", "Directed and undirected graphical models for structured statistical inference."),
        ("d12", "Monte Carlo Methods in Finance", "Stochastic simulation and variance reduction for option pricing."),
        ("d13", "Graph Neural Networks on Knowledge Graphs", "Message passing and link prediction over heterogeneous relational graphs."),
        ("d14", "SPARQL Query Optimization on RDF Stores", "Indexing triples and join ordering for large-scale semantic web knowledge bases."),
    ]
    corpus = {did: Document(doc_id=did, title=title, text=text) for did, title, text in raw_docs}

    val_samples = [
        SearchSample("vq1", "u_ml", "optimization", [corpus["d1"], corpus["d3"]], ["d2"]),
        SearchSample("vq2", "u_db", "optimization", [corpus["d6"], corpus["d7"]], ["d5"]),
        SearchSample("vq3", "u_ml2", "bayesian", [corpus["d1"], corpus["d4"]], ["d9"]),
    ]

    test_samples = [
        SearchSample("tq1", "u_ml", "python optimization", [corpus["d1"], corpus["d2"], corpus["d3"]], ["d4"]),
        SearchSample("tq2", "u_web", "python optimization", [corpus["d5"], corpus["d7"], corpus["d8"]], ["d6"]),
        SearchSample("tq3", "u_ml", "bayesian inference", [corpus["d1"], corpus["d2"]], ["d9"]),
        SearchSample("tq4", "u_web", "bayesian inference", [corpus["d5"], corpus["d6"], corpus["d7"]], ["d10"]),
        SearchSample("tq5", "u_kg", "graph optimization", [corpus["d13"]], ["d14"]),
    ]
    return corpus, val_samples, test_samples


def _read_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_personalized_search_jsonl(
    data_dir: str,
    max_val_queries: int,
    max_test_queries: int,
    history_limit: int,
) -> Tuple[Dict[str, Document], List[SearchSample], List[SearchSample]]:
    """Load a domain subset (corpus.jsonl, val_queries.jsonl, test_queries.jsonl) from Bassani et al. (2022)."""
    base = Path(data_dir)
    corpus_path = base / "corpus.jsonl"
    val_path = base / "val_queries.jsonl"
    test_path = base / "test_queries.jsonl"

    if not (corpus_path.exists() and val_path.exists() and test_path.exists()):
        raise FileNotFoundError(
            f"Expected corpus.jsonl, val_queries.jsonl, and test_queries.jsonl inside '{base}'. "
            "Prepare a domain subset from Bassani et al. (2022) or run with --smoke-test."
        )

    corpus: Dict[str, Document] = {}
    for row in _read_jsonl(corpus_path):
        did = str(row["doc_id"])
        corpus[did] = Document(
            doc_id=did,
            title=str(row.get("title", "")).strip(),
            text=str(row.get("text", "")).strip()[:600],
        )

    def _parse_queries(path: Path, limit: int) -> List[SearchSample]:
        samples: List[SearchSample] = []
        for row in _read_jsonl(path):
            hist_ids = [str(d) for d in row.get("history_doc_ids", [])][-history_limit:]
            hist_docs = [corpus[d] for d in hist_ids if d in corpus]
            rel_ids = [str(d) for d in row.get("relevant_doc_ids", []) if str(d) in corpus]
            if not hist_docs or not rel_ids:
                continue
            samples.append(
                SearchSample(
                    query_id=str(row["query_id"]),
                    user_id=str(row["user_id"]),
                    query_text=str(row["query_text"]).strip(),
                    history_docs=hist_docs,
                    relevant_doc_ids=rel_ids,
                )
            )
            if len(samples) >= limit:
                break
        return samples

    val_samples = _parse_queries(val_path, max_val_queries)
    test_samples = _parse_queries(test_path, max_test_queries)
    return corpus, val_samples, test_samples
