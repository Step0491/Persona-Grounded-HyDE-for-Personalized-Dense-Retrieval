from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
from ranx import Qrels, Run, compare, evaluate


METRICS = ["ndcg@10", "mrr@10", "recall@20"]


def evaluate_single_run(
    qrels_dict: Dict[str, Dict[str, int]],
    run_scores: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    """Evaluate a single run and return rounded metric scores."""
    qrels = Qrels(qrels_dict)
    run = Run(run_scores)
    scores = evaluate(qrels, run, METRICS)
    return {m: round(float(scores[m]), 4) for m in METRICS}


def evaluate_and_compare(
    qrels_dict: Dict[str, Dict[str, int]],
    runs_dict: Dict[str, Dict[str, Dict[str, float]]],
    output_csv: str,
    significance_txt: str | None = None,
) -> pd.DataFrame:
    """Evaluate all runs, export CSV, and optionally run paired statistical significance tests."""
    qrels = Qrels(qrels_dict)
    ranx_runs: List[Run] = []
    rows = []

    for model_name, run_scores in runs_dict.items():
        run = Run(run_scores, name=model_name)
        ranx_runs.append(run)
        scores = evaluate(qrels, run, METRICS)
        row = {"model": model_name}
        row.update({m: round(float(scores[m]), 4) for m in METRICS})
        rows.append(row)

    df = pd.DataFrame(rows)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    if significance_txt and len(ranx_runs) >= 2:
        report = compare(qrels=qrels, runs=ranx_runs, metrics=METRICS, max_p=0.05)
        sig_path = Path(significance_txt)
        sig_path.parent.mkdir(parents=True, exist_ok=True)
        sig_path.write_text(str(report), encoding="utf-8")

    return df
