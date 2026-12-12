from __future__ import annotations

import argparse
import io
import json
import random
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Set, TextIO


@contextmanager
def _open_source_file(raw_source: Path, rel_path: str) -> Iterator[TextIO]:
    """Open a JSONL member from either an extracted directory or a .zip archive."""
    if raw_source.is_dir():
        target = raw_source / rel_path
        if not target.exists():
            raise FileNotFoundError(f"Missing expected Bassani benchmark file: {target}")
        with target.open("r", encoding="utf-8") as f:
            yield f
        return

    if raw_source.is_file() and raw_source.suffix == ".zip":
        with zipfile.ZipFile(raw_source, "r") as zf:
            names = zf.namelist()
            match = next((n for n in names if n == rel_path or n.endswith(f"/{rel_path}")), None)
            if match is None:
                raise FileNotFoundError(f"Missing '{rel_path}' inside zip archive: {raw_source}")
            with zf.open(match, "r") as raw_bin:
                yield io.TextIOWrapper(raw_bin, encoding="utf-8")
        return

    raise FileNotFoundError(f"Invalid Bassani source path: {raw_source}")


def _sample_queries(
    stream: TextIO,
    max_queries: int,
    history_limit: int,
    bm25_pool_k: int,
    seed: int,
) -> tuple[List[dict], Set[str]]:
    """Reservoir/random sample valid queries and collect referenced document IDs."""
    candidates: List[dict] = []
    for line in stream:
        if not line.strip():
            continue
        row = json.loads(line)
        hist_ids = [str(d) for d in row.get("user_doc_ids", [])][-history_limit:]
        rel_ids = [str(d) for d in row.get("rel_doc_ids", [])]
        bm25_ids = [str(d) for d in row.get("bm25_doc_ids", [])][:bm25_pool_k]
        if not hist_ids or not rel_ids:
            continue
        candidates.append(
            {
                "query_id": str(row["id"]),
                "user_id": str(row["user_id"]),
                "query_text": str(row["text"]).strip(),
                "history_doc_ids": hist_ids,
                "relevant_doc_ids": rel_ids,
                "bm25_doc_ids": bm25_ids,
            }
        )

    rng = random.Random(seed)
    sampled = rng.sample(candidates, max_queries) if len(candidates) > max_queries else candidates

    needed_doc_ids: Set[str] = set()
    for q in sampled:
        needed_doc_ids.update(q["history_doc_ids"])
        needed_doc_ids.update(q["relevant_doc_ids"])
        needed_doc_ids.update(q["bm25_doc_ids"])

    return sampled, needed_doc_ids


def prepare_bassani_subset(
    raw_source: Path,
    output_dir: Path,
    max_val_queries: int = 80,
    max_test_queries: int = 250,
    history_limit: int = 5,
    bm25_pool_k: int = 100,
    seed: int = 42,
) -> dict:
    """Extract compact JSONL files from a Bassani et al. (2022) folder or .zip archive."""
    with _open_source_file(raw_source, "val/queries.jsonl") as f_val:
        val_queries, val_doc_ids = _sample_queries(f_val, max_val_queries, history_limit, bm25_pool_k, seed)

    with _open_source_file(raw_source, "test/queries.jsonl") as f_test:
        test_queries, test_doc_ids = _sample_queries(f_test, max_test_queries, history_limit, bm25_pool_k, seed + 1)

    needed_doc_ids = val_doc_ids | test_doc_ids

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_out = output_dir / "corpus.jsonl"

    kept_docs = 0
    with _open_source_file(raw_source, "collection.jsonl") as src, corpus_out.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            did = str(row["id"])
            if did not in needed_doc_ids:
                continue
            record = {
                "doc_id": did,
                "title": str(row.get("title", "")).strip(),
                "text": str(row.get("text", "")).strip()[:600],
            }
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept_docs += 1
            if kept_docs == len(needed_doc_ids):
                break

    def _write_queries(path: Path, rows: List[dict]) -> None:
        with path.open("w", encoding="utf-8") as dst:
            for r in rows:
                dst.write(
                    json.dumps(
                        {
                            "query_id": r["query_id"],
                            "user_id": r["user_id"],
                            "query_text": r["query_text"],
                            "history_doc_ids": r["history_doc_ids"],
                            "relevant_doc_ids": r["relevant_doc_ids"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    _write_queries(output_dir / "val_queries.jsonl", val_queries)
    _write_queries(output_dir / "test_queries.jsonl", test_queries)

    return {
        "corpus_docs": kept_docs,
        "val_queries": len(val_queries),
        "test_queries": len(test_queries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare compact JSONL subset from Bassani et al. (2022).")
    parser.add_argument("--raw-source", type=Path, required=True, help="Path to extracted domain folder or .zip archive.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/bassani_subset"), help="Output directory for compact JSONL files.")
    parser.add_argument("--max-val", type=int, default=80)
    parser.add_argument("--max-test", type=int, default=250)
    parser.add_argument("--history-limit", type=int, default=5)
    parser.add_argument("--bm25-pool-k", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = prepare_bassani_subset(
        raw_source=args.raw_source,
        output_dir=args.out_dir,
        max_val_queries=args.max_val,
        max_test_queries=args.max_test,
        history_limit=args.history_limit,
        bm25_pool_k=args.bm25_pool_k,
        seed=args.seed,
    )
    print(f"Prepared subset in '{args.out_dir}': {stats}")


if __name__ == "__main__":
    main()
