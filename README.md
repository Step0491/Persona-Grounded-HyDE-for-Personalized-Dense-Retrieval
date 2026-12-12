# Persona-Grounded HyDE for Personalized Search (SIIA-22)

Zero-shot Personalized Search pipeline extending Hypothetical Document Embeddings (HyDE) with structured user personas and explicit search queries.

## Pipeline Overview

1. **Data & Personas (`src/data_loader.py`, `src/persona_builder.py`):** Loads a domain subset (`corpus.jsonl`, `val_queries.jsonl`, `test_queries.jsonl`) following Bassani et al. (2022) and builds structured user personas from historical documents prior to the query.
2. **Hypothetical Document Generation (`src/hyde_generator.py`):** Generates `k` hypothetical documents conditioned on the query only (**Standard-HyDE**) and on query + persona (**Persona-HyDE**) using `Qwen/Qwen2.5-3B-Instruct` (`float16` on T4 GPU, optional 4-bit), cached to JSON.
3. **Dense Indexing & Vector Fusion (`src/retriever.py`):** Indexes documents with `BAAI/bge-base-en-v1.5` and `FAISS` (L2-normalized cosine similarity), computes L2-renormalized centroids for `k` generated docs, and performs calibrated linear vector fusion with the original query embedding.
4. **Evaluation & Ablations (`src/evaluator.py`, `run_experiment.py`):** Evaluates `Query-Only`, `Raw-Profile`, `Standard-HyDE`, and `Persona-HyDE` via `ranx` (`ndcg@10`, `mrr@10`, `recall@20`), paired statistical significance tests, ablations on `alpha` and `k`, and exports qualitative examples.

## Quick Start

```bash
pip install -r requirements.txt
python -m unittest discover tests
python run_experiment.py --smoke-test
```

To prepare a compact subset from a Bassani et al. (2022) domain folder (`collection.jsonl`, `val/queries.jsonl`, `test/queries.jsonl`):

```bash
python scripts/prepare_bassani_dataset.py --raw-source /path/to/domain_or_zip --out-dir data/bassani_subset
python run_experiment.py --config config.yaml
```

For full execution on Google Colab (T4 GPU), use `notebooks/main_siia22.ipynb`. The technical report (`SIIA22_Persona_HyDE_Report.pdf`) and presentation (`SIIA22_Persona_HyDE_Presentation.pptx`) are available in the repository root.
