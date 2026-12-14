# Confidence-Gated Hybrid RAG Search & Counterfactual Causal Evaluation

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![Retrieval](https://img.shields.io/badge/Retrieval-BM25%20%2B%20FAISS%20%2B%20CrossEncoder-teal)
![LLM](https://img.shields.io/badge/Local%20LLM-Ollama%20qwen3%3A4b-purple)
![Causal](https://img.shields.io/badge/Causal%20Inference-IPS%20%7C%20SNIPS%20%7C%20DR%20%7C%20CUPED-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end **Product Data Science & Search Ranking Experimentation** case study evaluating whether a confidence-gated LLM query-rewriting router (`qwen3:4b`) improves e-commerce search relevance and net conversion over lexical (`BM25`), dense semantic (`nomic-embed-text` + `FAISS`), and neural reranking (`MiniLM-L-6-v2` Cross-Encoder) baselines across **632,105 Amazon catalog products** and **29,844 real customer search queries**.

---

## Table of Contents
1. [Executive Summary & Product Decision](#1-executive-summary--product-decision)
2. [Data Source, Acquisition & Leakage-Free Splits](#2-data-source-acquisition--leakage-free-splits)
3. [End-to-End Pipeline Architecture (Stages 1–6)](#3-end-to-end-pipeline-architecture-stages-16)
4. [Empirical Results & Visual Analysis](#4-empirical-results--visual-analysis)
   - [4.1 Offline Retrieval & Stratified Query Slice Performance](#41-offline-retrieval--stratified-query-slice-performance)
   - [4.2 Counterfactual Off-Policy Evaluation (Validation Split)](#42-counterfactual-off-policy-evaluation-validation-split)
   - [4.3 Locked Holdout CUPED A/B Readout & Latency Pareto Frontier](#43-locked-holdout-cuped-ab-readout--latency-pareto-frontier)
5. [Repository Structure](#5-repository-structure)
6. [Complete Reproduction Guide (Stages 1–6)](#6-complete-reproduction-guide-stages-16)
7. [License & Dataset Attribution](#7-license--dataset-attribution)

---

## 1. Executive Summary & Product Decision

Most RAG search prototypes report only offline retrieval scores and leave two core product questions unanswered:
1. **Can we estimate candidate policy lift from position-biased click logs before risking live traffic?**
2. **Does the latency penalty of synchronous LLM query rewriting wipe out the conversion gain from higher search relevance?**

Evaluating the full 6-stage pipeline on a sealed Holdout set ($N = 7,461$ queries) yields three clear product recommendations:

* **Ship `Hybrid-CE` (`BM25 + FAISS + RRF + Cross-Encoder`) Immediately:** `Hybrid-CE` delivers the strongest offline-to-online return, lifting Holdout **`nDCG@10` by `+8.65 pp`** over `BM25` (`0.3642` vs. `0.2777`), lifting position-debiased **Doubly Robust CTR by `+47.0%`** (`0.1867` vs. `0.1270`), and achieving a statistically significant **`+1.43 pp` CUPED-adjusted conversion lift** (`11.66%` vs. `10.23%`, 95% CI `[+0.44, +2.43]`, $p = 0.00483$) at **`28.0 ms` p95 latency**.
* **Hold Synchronous `qwen3:4b` Query Rewriting on the Hot Path:** Confidence-gated routing (`24.2%` of holdout queries) achieves the highest candidate **`Recall@50` (`0.5012` on validation)** and produces its largest relevance gains on the `1,809` hardest low-agreement queries (`+0.41 pp` `nDCG@10` over `Hybrid-CE` and `-17.74 pp` `Zero-Exact@10` vs. `BM25`). However, synchronous 4B-parameter inference adds ~1,000 ms latency per routed query (`1,135.3 ms` p95), reducing net conversion lift to `+0.78 pp` ($p = 0.12147$). Routing 100% of traffic (`1,312.2 ms` p95) removes the conversion gain entirely (`-0.01 pp`).
* **Recommended Next Engineering Iteration:** Keep `Hybrid-CE` on the synchronous critical path (`28.0 ms` p95) and run `qwen3:4b` query rewriting **asynchronously** to pre-populate a low-latency key-value rewrite cache (`< 5 ms` lookup) for recurring low-margin tail and negation queries.

---

## 2. Data Source, Acquisition & Leakage-Free Splits

### Where the Data Comes From
This project uses the **Amazon Shopping Queries Dataset (ESCI)**—released by Amazon Research for KDD Cup 2022 and hosted publicly on Hugging Face under **`tasksource/esci`**. Each `(query, product)` pair was annotated by human judges using four graded relevance labels:

| ESCI Code | Relevance Grade | Numeric Gain ($g$) | Search Definition | Share in Benchmark |
| :---: | :--- | :---: | :--- | :---: |
| **`E`** | **Exact** | `1.00` | Product satisfies all query specifications, brand, size, and constraints | `43.49%` |
| **`S`** | **Substitute** | `0.10` | Functionally similar alternative when exact spec differs | `35.12%` |
| **`C`** | **Complement** | `0.01` | Accessory or companion item used alongside the queried product | `4.52%` |
| **`I`** | **Irrelevant** | `0.00` | Unrelated product or violates explicit query constraints | `16.87%` |

### How to Obtain & Assemble the Catalog
No manual browser download or paid API key is needed. Running the Stage 2 scripts downloads `tasksource/esci` automatically via Hugging Face `datasets` (~1.2 GB cached locally), filters for US English (`product_locale == "us"`) and the `small_version` human-graded benchmark, strips HTML tags from product descriptions, and builds a **632,105-item store catalog** (`482,105` human-judged items + `150,000` unjudged catalog distractors):

```python
# Direct inspection via Hugging Face datasets
from datasets import load_dataset
ds = load_dataset("tasksource/esci")
```

### Leakage-Free Split & Difficulty Slice Summary
To prevent query memorization and optimistic metric inflation, all **29,844 unique queries** (`601,354` total judged pairs) are partitioned strictly by `query_id` (zero overlapping queries across splits) and stratified by query length bucket (`19.6%` short 1–2 words, `66.3%` medium 3–5 words, `14.1%` long-tail 6+ words):

| Split | Share | Unique Queries | Judged Pairs | `has_negation` | `has_numeric_spec` | `has_use_case` | Pipeline Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Calibration** | `50%` | `14,922` | `300,946` | `8.6%` | `15.4%` | `11.7%` | Gate threshold tuning & LightGBM reward model training |
| **Validation** | `25%` | `7,461` | `149,509` | `8.7%` | `15.0%` | `11.8%` | Baseline vs. Gated RAG comparison & Off-Policy Evaluation |
| **Holdout** | `25%` | `7,461` | `150,899` | `8.4%` | `15.5%` | `11.6%` | Sealed until final CUPED A/B readout & slice error audit |
| **Total** | **`100%`** | **`29,844`** | **`601,354`** | **`8.6%`** | **`15.4%`** | **`11.7%`** | Full US English benchmark |

---

## 3. End-to-End Pipeline Architecture (Stages 1–6)

```text
User Query (q)
   ├──► [Stage 3A] Sparse Lexical Retriever (BM25Okapi CSR Matrix, Top-100) ──┐
   └──► [Stage 3B] Dense Semantic Retriever (nomic-embed-text + FAISS, Top-100) ┼──► Reciprocal Rank Fusion (Top-30)
                                                                                 │          │
                                                                                 ▼          ▼
                                                             [Stage 4] Confidence Gate ◄── [Stage 3C] MiniLM-L-6-v2
                                                              (Jaccard@10 <= 0.12 &               Cross-Encoder
                                                               CE Margin_1_5 < 1.80)
                                                                 │               │
                                                      High Confidence (~75.8%)  Low Confidence (~24.2%)
                                                                 │               │
                                                                 │               ▼
                                                                 │     Ollama qwen3:4b (Structured JSON)
                                                                 │     + Multi-Query RRF + Negation Penalty
                                                                 │               │
                                                                 ▼               ▼
                                                           Final Ranked Slate (Top-10 / Top-50)
                                                                           │
                                               ┌───────────────────────────┴───────────────────────────┐
                                               ▼                                                       ▼
                               [Stage 5] Off-Policy Evaluation                         [Stage 6] Locked Holdout A/B Readout
                          (Position-Based Click Model + IPS / SNIPS / DR)          (CUPED Variance Reduction + Latency Pareto)
```

### Stage-by-Stage Breakdown
* **Stage 1 — Local Reproducible Environment & Model Setup (`configs/experiment_config.yaml`):** Configures local GPU/CPU execution (Python 3.11+, PyTorch CUDA, FAISS, LightGBM) and local Ollama models (`nomic-embed-text` for 768-dim embeddings, `qwen3:4b` with `think=False` for fast structured JSON generation).
* **Stage 2 — ESCI Ingestion, Catalog Construction & Stratification (`src/data/ingest_esci.py`, `src/data/split_strata.py`):** Normalizes ESCI labels (`Exact`, `Substitute`, `Complement`, `Irrelevant`), cleans HTML metadata into unified `search_text` product cards across `632,105` products, tags difficulty slices (`has_negation`, `has_numeric_spec`, `has_use_case`), and creates leakage-free 50/25/25 `query_id` splits.
* **Stage 3 — Zero-LLM Hybrid Retrieval & Cross-Encoder Baselines (`src/retrieval/lexical.py`, `src/retrieval/dense.py`, `src/retrieval/hybrid_rerank.py`):**
  * Builds an exact `BM25Okapi` Scipy CSR matrix with a custom e-commerce tokenizer preserving decimals (`1.25`), size ranges (`9-11`), and part codes (`hp 63`, `usb-c`).
  * Embeds all `632,105` products in checkpointed disk shards via `nomic-embed-text` into an L2-normalized `faiss.IndexFlatIP` index.
  * Fuses top-100 lexical and dense rankings via Reciprocal Rank Fusion ($\text{RRF}(d) = \sum_r \frac{1}{60 + \text{rank}_r(d)}$) and reranks the top-30 pool with `cross-encoder/ms-marco-MiniLM-L-6-v2` (`Hybrid-CE`).
* **Stage 4 — Confidence-Gated LLM Query Rewriting & Negation Filtering (`src/llm/ollama_client.py`, `src/retrieval/router.py`, `src/retrieval/run_holdout.py`):**
  * Bypasses single-token exact SKUs and routes only low-confidence searches ($\text{Jaccard@10} \le 0.12$ and rank-1 vs. rank-5 Cross-Encoder margin $< 1.80$) to `qwen3:4b` with SQLite latency/token caching (`data/cache/llm_rewrites.sqlite`).
  * Extracts `core_product`, `must_have_attributes`, `excluded_terms`, and `semantic_expansions`, runs multi-query RRF, and subtracts a `-2.50` logit penalty from candidates positively matching `excluded_terms` (e.g., `"without keychain"`).
* **Stage 5 — Counterfactual Off-Policy Evaluation (`src/causal/click_simulator.py`, `src/causal/ope_estimators.py`):**
  * Simulates top-5 impression logs under a stochastic logging policy $\pi_0$ ($\epsilon = 0.04$ exploration floor) with Position-Based Model (PBM) examination decay $v(k) = 1/\log_2(k+1)$.
  * Estimates position-debiased policy CTR via **IPS**, **Clipped SNIPS** ($w_{\max} = 15.0$), and **Doubly Robust (DR)** estimation using a LightGBM reward model $\hat{\mu}(x, a)$ trained strictly on Calibration logs, with 1,000-iteration query-clustered bootstrap 95% CIs.
* **Stage 6 — Locked Holdout CUPED A/B Readout, Pareto Sweep & Slice Diagnostics (`src/causal/cuped_ab_sim.py`, `src/evaluation/slice_diagnostics.py`, `src/evaluation/generate_plots_and_report.py`):**
  * Evaluates the sealed Holdout split ($N = 7,461$) with CUPED variance reduction $Y_i^{\text{CUPED}} = Y_i - \theta (X_i - \bar{X})$, models latency-penalized net conversion ($\text{budget} = 250\text{ ms}$), sweeps LLM routing thresholds from `0%` to `100%`, and exports stratified slice diagnostics and 300-DPI figures.

---

## 4. Empirical Results & Visual Analysis

### 4.1 Offline Retrieval & Stratified Query Slice Performance

![Retrieval Performance and Query Slice Lift](artifacts/figures/fig1_retrieval_and_slices.png)

#### Calibration & Validation Retrieval Benchmarks
| Split | System | nDCG@10 | MRR@10 | Recall@50 | Zero-Exact@10 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Calibration (`N = 14,922`)** | `1_BM25_Only` | `0.2732` | `0.4142` | `0.4311` | `37.71%` |
| **Calibration (`N = 14,922`)** | `2_FAISS_Dense_Only` | `0.3114` | `0.4663` | `0.4913` | `31.66%` |
| **Calibration (`N = 14,922`)** | `3_Hybrid_RRF_CrossEncoder` | **`0.3680`** | `0.5419` | `0.4841` | **`26.10%`** |
| **Calibration (`N = 14,922`)** | `4_Confidence_Gated_Hybrid_RAG` (`24.3%` LLM) | `0.3675` | **`0.5420`** | **`0.4947`** | `26.13%` |
| **Validation (`N = 7,461`)** | `1_BM25_Only` | `0.2770` | `0.4188` | `0.4378` | `37.26%` |
| **Validation (`N = 7,461`)** | `2_FAISS_Dense_Only` | `0.3116` | `0.4659` | `0.4944` | `31.98%` |
| **Validation (`N = 7,461`)** | `3_Hybrid_RRF_CrossEncoder` | **`0.3694`** | `0.5435` | `0.4892` | `26.31%` |
| **Validation (`N = 7,461`)** | `4_Confidence_Gated_Hybrid_RAG` (`24.3%` LLM) | **`0.3694`** | **`0.5437`** | **`0.5012`** | **`26.26%`** |

#### Locked Holdout Stratified Query Slice Breakdown (`N = 7,461`)
| Query Slice / Cohort | Queries ($N$) | BM25 nDCG@10 | Hybrid-CE nDCG@10 | Gated RAG nDCG@10 | Lift vs. BM25 | Lift vs. Hybrid-CE | Zero-Exact@10 Drop vs. BM25 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Holdout Queries** | `7,461` | `0.2777` | `0.3642` | **`0.3652`** | `+8.75 pp` | `+0.10 pp` | `-10.88 pp` |
| **Length: Short (1–2 words)** | `1,465` | `0.2565` | `0.3398` | **`0.3419`** | `+8.54 pp` | `+0.21 pp` | `-12.56 pp` |
| **Length: Medium (3–5 words)** | `4,945` | `0.2795` | `0.3698` | **`0.3705`** | `+9.10 pp` | `+0.07 pp` | `-10.98 pp` |
| **Length: Long-Tail (6+ words)** | `1,051` | `0.2986` | `0.3716` | **`0.3727`** | `+7.41 pp` | `+0.11 pp` | `-8.09 pp` |
| **Trap: Has Negation** | `618` | `0.2228` | `0.2741` | **`0.2759`** | `+5.31 pp` | `+0.18 pp` | `-5.83 pp` |
| **Trap: Has Numeric Spec** | `1,153` | `0.2595` | `0.3588` | **`0.3597`** | `+10.02 pp` | `+0.09 pp` | `-10.84 pp` |
| **Trap: Natural Use Case** | `847` | `0.1858` | `0.2581` | **`0.2595`** | `+7.37 pp` | `+0.13 pp` | `-10.15 pp` |
| **Cohort: LLM-Routed Queries** | `1,809` | `0.1221` | `0.2060` | **`0.2101`** | `+8.80 pp` | **`+0.41 pp`** | **`-17.74 pp`** |

---

### 4.2 Counterfactual Off-Policy Evaluation (Validation Split)

Under the logging policy $\pi_0$, raw observed CTR (`0.0564`) severely understates true item click propensity (`0.0929`) due to position examination decay. Off-policy estimators recover position-debiased policy performance from logged impressions without online deployment:

| Candidate Policy | Estimator | Debiased CTR Estimate | 95% Bootstrap CI | CI Width | Naive Logged CTR | Oracle Logging Relevance |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `1_BM25_Baseline_Policy` | IPS | `0.1227` | `[0.1156, 0.1292]` | `0.0136` | `0.0564` | `0.0929` |
| `1_BM25_Baseline_Policy` | Clipped SNIPS | `0.1199` | `[0.1129, 0.1262]` | `0.0133` | `0.0564` | `0.0929` |
| `1_BM25_Baseline_Policy` | **Doubly Robust (DR)** | **`0.1270`** | **`[0.1201, 0.1334]`** | **`0.0133`** | `0.0564` | `0.0929` |
| `2_Hybrid_RRF_CrossEncoder` | IPS | `0.1773` | `[0.1662, 0.1884]` | `0.0222` | `0.0564` | `0.0929` |
| `2_Hybrid_RRF_CrossEncoder` | Clipped SNIPS | `0.1733` | `[0.1633, 0.1839]` | `0.0206` | `0.0564` | `0.0929` |
| `2_Hybrid_RRF_CrossEncoder` | **Doubly Robust (DR)** | **`0.1867`** | **`[0.1766, 0.1974]`** | **`0.0207`** | `0.0564` | `0.0929` |
| `3_Confidence_Gated_Hybrid_RAG` | IPS | `0.1776` | `[0.1668, 0.1889]` | `0.0220` | `0.0564` | `0.0929` |
| `3_Confidence_Gated_Hybrid_RAG` | Clipped SNIPS | `0.1729` | `[0.1627, 0.1837]` | `0.0210` | `0.0564` | `0.0929` |
| `3_Confidence_Gated_Hybrid_RAG` | **Doubly Robust (DR)** | **`0.1857`** | **`[0.1756, 0.1964]`** | **`0.0208`** | `0.0564` | `0.0929` |

---

### 4.3 Locked Holdout CUPED A/B Readout & Latency Pareto Frontier

![Off-Policy Evaluation and CUPED A/B Lift](artifacts/figures/fig2_ope_and_cuped_ab.png)

#### Pre-Experiment Power & Variance Reduction (`Holdout N = 7,461` per Arm)
| Parameter | Value |
| :--- | :---: |
| Baseline Conversion Rate (Control `BM25`) | `10.23%` |
| Empirical Pre-Post Covariate Correlation ($\rho$) | `0.107` (`1.1%` variance reduction) |
| Raw Minimum Detectable Effect (80% power, $\alpha = 0.05$) | `+1.39 pp` |
| CUPED Minimum Detectable Effect (80% power, $\alpha = 0.05$) | `+1.38 pp` |

#### Locked Holdout CUPED A/B Experiment Readout
| Experiment Arm | LLM Call Rate | p95 Latency | Conversion Rate | Raw Lift vs. BM25 | Raw $p$-value | CUPED Lift vs. BM25 | 95% CUPED CI | CUPED $p$-value | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_Control_BM25`** | `0.0%` | `12.0 ms` | `10.23%` | `0.00 pp` | `1.00000` | `0.00 pp` | `[-0.97, +0.97]` | `1.00000` | Baseline |
| **`2_Treatment_A_Hybrid_CE`** | `0.0%` | **`28.0 ms`** | **`11.66%`** | **`+1.43 pp`** | **`0.00502`** | **`+1.43 pp`** | **`[+0.44, +2.43]`** | **`0.00483`** | **SHIP** |
| **`3_Treatment_B_Gated_Hybrid_RAG`** | `24.2%` | `1,135.3 ms` | `11.00%` | `+0.78 pp` | `0.12323` | `+0.78 pp` | `[-0.21, +1.76]` | `0.12147` | Hold (Move Async) |
| **`4_Treatment_C_Ungated_100pct_LLM`** | `100.0%` | `1,312.2 ms` | `10.21%` | `-0.01 pp` | `0.97844` | `-0.01 pp` | `[-0.98, +0.96]` | `0.97836` | Reject |

#### Routing Threshold Pareto Frontier (Net Conversion vs. Latency)
![Routing Threshold Pareto Frontier](artifacts/figures/fig3_latency_pareto_frontier.png)

| LLM Routing Rate | Mean Latency | p95 Latency | Expected Net Conversion | Net Lift vs. BM25 |
| :---: | :---: | :---: | :---: | :---: |
| **`0%` (`Hybrid-CE`)** | **`28.0 ms`** | **`28.0 ms`** | **`11.476%`** | **`+1.250 pp`** |
| `10%` | `126.3 ms` | `1,006.4 ms` | `11.355%` | `+1.128 pp` |
| `20%` | `225.2 ms` | `1,077.6 ms` | `11.228%` | `+1.001 pp` |
| `25%` | `274.5 ms` | `1,102.9 ms` | `11.158%` | `+0.931 pp` |
| `30%` | `324.1 ms` | `1,121.7 ms` | `11.093%` | `+0.867 pp` |
| `40%` | `423.2 ms` | `1,135.0 ms` | `10.964%` | `+0.737 pp` |
| `50%` | `521.9 ms` | `1,135.3 ms` | `10.834%` | `+0.608 pp` |
| `70%` | `719.6 ms` | `1,135.3 ms` | `10.574%` | `+0.348 pp` |
| `85%` | `867.8 ms` | `1,135.3 ms` | `10.380%` | `+0.153 pp` |
| `100%` | `1,016.0 ms` | `1,135.3 ms` | `10.185%` | `-0.042 pp` |

---

## 5. Repository Structure

```text
rag-search-counterfactual-eval/
├── configs/
│   └── experiment_config.yaml             # Reproducible hyperparameters, split ratios & latency budgets
├── notebooks/
│   └── 01_eda_query_taxonomy.ipynb        # Exploratory analysis of ESCI labels & query difficulty slices
├── src/
│   ├── data/
│   │   ├── ingest_esci.py                 # Downloads & normalizes 632K Amazon US products + ESCI grades
│   │   └── split_strata.py                # Leakage-free query_id stratification & difficulty tagging
│   ├── retrieval/
│   │   ├── lexical.py                     # Custom e-commerce tokenizer + Scipy CSR BM25Okapi index
│   │   ├── dense.py                       # Checkpointed Ollama nomic-embed-text + FAISS IndexFlatIP
│   │   ├── hybrid_rerank.py               # Reciprocal Rank Fusion + CUDA MiniLM-L-6-v2 Cross-Encoder
│   │   ├── router.py                      # Confidence-gated LLM router, multi-query RRF & negation penalty
│   │   └── run_holdout.py                 # Single-pass evaluation on locked Holdout split
│   ├── llm/
│   │   └── ollama_client.py               # Structured Pydantic JSON client + SQLite latency/token cache
│   ├── causal/
│   │   ├── click_simulator.py             # Position-Based Click Model & Plackett-Luce slate propensities
│   │   ├── ope_estimators.py              # IPS, Clipped SNIPS & Doubly Robust estimators + bootstrap CIs
│   │   └── cuped_ab_sim.py                # Power/MDE calculator, CUPED adjustment & Pareto sweep
│   └── evaluation/
│       ├── ir_metrics.py                  # Graded nDCG@10, MRR@10, Recall@50 & Zero-Exact@10
│       ├── slice_diagnostics.py           # Stratified slice readout & 50-query qualitative error audit
│       └── generate_plots_and_report.py   # Generates 300-DPI portfolio visualizations
├── artifacts/
│   ├── figures/                           # High-resolution PNG charts embedded in this README
│   └── results/                           # Summary CSV tables & 50-query qualitative error audit
└── tests/                                 # Automated data leakage, retrieval & estimator unbiasedness tests
```

---

## 6. Complete Reproduction Guide (Stages 1–6)

```bash
# ==============================================================================
# Stage 1: Environment Setup & Local Ollama Models
# ==============================================================================
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull qwen3:4b

# ==============================================================================
# Stage 2: Amazon ESCI Ingestion, 632K Catalog Assembly & Leakage-Free Splits
# ==============================================================================
python -m src.data.ingest_esci
python -m src.data.split_strata
python tests/test_stage2_data.py

# ==============================================================================
# Stage 3: Sparse BM25, Dense FAISS & Cross-Encoder Baselines
# ==============================================================================
python -m src.retrieval.lexical
python -m src.retrieval.dense
python -m src.retrieval.hybrid_rerank
python tests/test_stage3_retrieval.py

# ==============================================================================
# Stage 4: Confidence-Gated qwen3:4b Query Rewriting & Locked Holdout Evaluation
# ==============================================================================
python -m src.retrieval.router
python tests/test_stage4_rag.py
python -m src.retrieval.run_holdout

# ==============================================================================
# Stage 5: Counterfactual Off-Policy Evaluation (PBM Click Logs, IPS, SNIPS & DR)
# ==============================================================================
python -m src.causal.click_simulator
python -m src.causal.ope_estimators

# ==============================================================================
# Stage 6: Locked Holdout CUPED A/B Readout, Pareto Sweep, Diagnostics & Figures
# ==============================================================================
python -m src.causal.cuped_ab_sim
python -m src.evaluation.slice_diagnostics
python tests/test_stage5_6_causal.py
python -m src.evaluation.generate_plots_and_report
```
---

## 7. License & Dataset Attribution

* **Codebase:** Released under the [MIT License](LICENSE).
* **Dataset:** The underlying Amazon Shopping Queries Dataset (`tasksource/esci`) is provided by Amazon Research under the Apache-2.0 License.