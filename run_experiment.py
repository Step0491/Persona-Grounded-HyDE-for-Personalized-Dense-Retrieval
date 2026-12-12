from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

from src.data_loader import Document, SearchSample, build_smoke_dataset, load_personalized_search_jsonl
from src.evaluator import evaluate_and_compare, evaluate_single_run
from src.hyde_generator import SearchHydeGenerator
from src.persona_builder import build_user_persona
from src.retriever import DenseSearchRetriever
from src.vector_ops import fuse_matrix


def _build_qrels(samples: List[SearchSample]) -> Dict[str, Dict[str, int]]:
    return {s.query_id: {did: 1 for did in s.relevant_doc_ids} for s in samples}


def _find_rank(run_scores: Dict[str, float], target_ids: List[str]) -> int | None:
    ranked = sorted(run_scores.items(), key=lambda x: x[1], reverse=True)
    for idx, (did, _) in enumerate(ranked, start=1):
        if did in target_ids:
            return idx
    return None


def _prepare_vectors(
    retriever: DenseSearchRetriever,
    samples: List[SearchSample],
    hyde_map: Dict[str, Dict[str, List[str]]],
    k_slice: int,
) -> Dict[str, np.ndarray]:
    q_embs = retriever.encode_queries([s.query_text for s in samples])
    raw_prof_vecs, std_hyde_vecs, pers_hyde_vecs = [], [], []
    for idx, sample in enumerate(samples):
        raw_prof_vecs.append(retriever.compute_raw_profile_vector(q_embs[idx], sample))
        std_hyde_vecs.append(retriever.compute_hyde_centroid(hyde_map[sample.query_id]["standard"][:k_slice]))
        pers_hyde_vecs.append(retriever.compute_hyde_centroid(hyde_map[sample.query_id]["persona"][:k_slice]))
    return {
        "query": q_embs,
        "raw_profile": np.stack(raw_prof_vecs, axis=0),
        "std_hyde": np.stack(std_hyde_vecs, axis=0),
        "pers_hyde": np.stack(pers_hyde_vecs, axis=0),
    }


def _calibrate_alpha(
    retriever: DenseSearchRetriever,
    val_samples: List[SearchSample],
    val_vecs: Dict[str, np.ndarray],
    alphas: List[float],
    top_k: int,
) -> float:
    val_qids = [s.query_id for s in val_samples]
    val_qrels = _build_qrels(val_samples)
    best_alpha, best_val_ndcg = 0.5, -1.0

    for alpha in alphas:
        fused = fuse_matrix(val_vecs["query"], val_vecs["pers_hyde"], alpha)
        run = retriever.search_from_vectors(val_qids, fused, top_k=top_k)
        val_ndcg = evaluate_single_run(val_qrels, run)["ndcg@10"]
        if val_ndcg > best_val_ndcg:
            best_val_ndcg = val_ndcg
            best_alpha = alpha

    print(f"Calibrated fusion alpha on validation split: alpha={best_alpha} (val ndcg@10={best_val_ndcg})")
    return best_alpha


def _export_qualitative_examples(
    corpus: Dict[str, Document],
    test_samples: List[SearchSample],
    personas: Dict[str, str],
    hyde_map: Dict[str, Dict[str, List[str]]],
    q_only_run: Dict[str, Dict[str, float]],
    pers_run: Dict[str, Dict[str, float]],
    output_path: str,
    limit: int = 4,
) -> None:
    examples = []
    for sample in test_samples[:limit]:
        target_doc = corpus[sample.relevant_doc_ids[0]]
        examples.append(
            {
                "query_id": sample.query_id,
                "query_text": sample.query_text,
                "persona": personas[sample.query_id],
                "standard_hyde_sample": hyde_map[sample.query_id]["standard"][0],
                "persona_hyde_sample": hyde_map[sample.query_id]["persona"][0],
                "target_title": target_doc.title,
                "rank_query_only": _find_rank(q_only_run[sample.query_id], sample.relevant_doc_ids),
                "rank_persona_hyde": _find_rank(pers_run[sample.query_id], sample.relevant_doc_ids),
            }
        )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="SIIA-22: Persona-Grounded HyDE for Personalized Search")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast local verification.")
    parser.add_argument("--val-limit", type=int, default=None, help="Override max validation queries for quick GPU testing.")
    parser.add_argument("--test-limit", type=int, default=None, help="Override max test queries for quick GPU testing.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    if args.smoke_test:
        corpus, val_samples, test_samples = build_smoke_dataset()
        out_prefix = "outputs/smoke_"
    else:
        max_val = args.val_limit if args.val_limit is not None else cfg["data"]["max_val_queries"]
        max_test = args.test_limit if args.test_limit is not None else cfg["data"]["max_test_queries"]
        corpus, val_samples, test_samples = load_personalized_search_jsonl(
            data_dir=cfg["data"]["data_dir"],
            max_val_queries=max_val,
            max_test_queries=max_test,
            history_limit=cfg["data"]["history_limit"],
        )
        out_prefix = "outputs/"

    cache_path = cfg["paths"]["hyde_cache"] if not args.smoke_test else f"{out_prefix}hyde_search_cache.json"
    results_csv = cfg["paths"]["results_csv"] if not args.smoke_test else f"{out_prefix}results.csv"
    ablation_k_csv = cfg["paths"]["ablation_k_csv"] if not args.smoke_test else f"{out_prefix}ablation_k.csv"
    ablation_alpha_csv = cfg["paths"]["ablation_alpha_csv"] if not args.smoke_test else f"{out_prefix}ablation_alpha.csv"
    sig_txt = cfg["paths"]["significance_txt"] if not args.smoke_test else f"{out_prefix}significance.txt"
    qual_json = cfg["paths"]["qualitative_json"] if not args.smoke_test else f"{out_prefix}qualitative.json"

    all_samples = val_samples + test_samples
    personas = {s.query_id: build_user_persona(s) for s in all_samples}

    k_docs = int(cfg["hyde"]["k_docs"])
    hyde_gen = SearchHydeGenerator(
        model_name=cfg["models"]["slm_name"],
        cache_path=cache_path,
        k_docs=k_docs,
        use_4bit=cfg["models"]["use_4bit"],
        max_new_tokens=cfg["models"]["max_new_tokens"],
        temperature=cfg["models"]["temperature"],
        mock_mode=args.smoke_test,
    )
    hyde_map = hyde_gen.generate_for_samples(all_samples, personas)

    retriever = DenseSearchRetriever(
        bi_encoder_name=cfg["models"]["bi_encoder"],
        corpus=corpus,
        query_instruction=cfg["models"].get("bge_query_instruction", ""),
    )
    top_k = int(cfg["retrieval"]["top_k"])
    alphas = [float(a) for a in cfg["retrieval"]["fusion_alphas"]]

    val_vecs = _prepare_vectors(retriever, val_samples, hyde_map, k_slice=k_docs)
    best_alpha = _calibrate_alpha(retriever, val_samples, val_vecs, alphas, top_k=top_k)

    test_qids = [s.query_id for s in test_samples]
    test_qrels = _build_qrels(test_samples)
    test_vecs = _prepare_vectors(retriever, test_samples, hyde_map, k_slice=k_docs)

    calibrated_fused = fuse_matrix(test_vecs["query"], test_vecs["pers_hyde"], best_alpha)
    main_runs = {
        "Query-Only": retriever.search_from_vectors(test_qids, test_vecs["query"], top_k=top_k),
        "Raw-Profile": retriever.search_from_vectors(test_qids, test_vecs["raw_profile"], top_k=top_k),
        f"Standard-HyDE (k={k_docs})": retriever.search_from_vectors(test_qids, test_vecs["std_hyde"], top_k=top_k),
        f"Persona-HyDE Centroid (k={k_docs})": retriever.search_from_vectors(test_qids, test_vecs["pers_hyde"], top_k=top_k),
        f"Persona-HyDE Fused (alpha={best_alpha})": retriever.search_from_vectors(test_qids, calibrated_fused, top_k=top_k),
    }
    main_df = evaluate_and_compare(test_qrels, main_runs, output_csv=results_csv, significance_txt=sig_txt)
    print("\n=== Main Test Results ===")
    print(main_df.to_string(index=False))

    alpha_runs = {
        f"alpha={a}": retriever.search_from_vectors(
            test_qids, fuse_matrix(test_vecs["query"], test_vecs["pers_hyde"], a), top_k=top_k
        )
        for a in alphas
    }
    alpha_df = evaluate_and_compare(test_qrels, alpha_runs, output_csv=ablation_alpha_csv)
    print("\n=== Ablation: Fusion Weight (alpha) ===")
    print(alpha_df.to_string(index=False))

    k_runs = {}
    for k_val in cfg["hyde"]["k_ablation"]:
        k_int = int(k_val)
        k_vecs = _prepare_vectors(retriever, test_samples, hyde_map, k_slice=k_int)
        fused_k = fuse_matrix(k_vecs["query"], k_vecs["pers_hyde"], best_alpha)
        k_runs[f"k={k_int}"] = retriever.search_from_vectors(test_qids, fused_k, top_k=top_k)
    k_df = evaluate_and_compare(test_qrels, k_runs, output_csv=ablation_k_csv)
    print("\n=== Ablation: Number of Hypothetical Docs (k) ===")
    print(k_df.to_string(index=False))

    _export_qualitative_examples(
        corpus=corpus,
        test_samples=test_samples,
        personas=personas,
        hyde_map=hyde_map,
        q_only_run=main_runs["Query-Only"],
        pers_run=main_runs[f"Persona-HyDE Fused (alpha={best_alpha})"],
        output_path=qual_json,
    )


if __name__ == "__main__":
    main()
