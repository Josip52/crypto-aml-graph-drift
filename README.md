# Transaction Graphs, Concept Drift & Explainable ML for Crypto AML

An end-to-end, reproducible graph machine learning and concept-drift study on the **Elliptic Bitcoin Dataset** (**203,769 real Bitcoin transactions**, **234,355 directed edges**, **49 discrete timesteps**), evaluating leakage-free graph topology features, rolling/online retraining under structural market shocks, pure label-delay degradation, and static/dynamic TreeSHAP routing drift.

> **Reproducibility:** Fully verified on CPU (Python 3.13, fixed global `SEED = 42`). Raw CSVs (`elliptic_txs_features.csv`, 657.7 MB) are omitted due to GitHub file limits and can be fetched automatically via `code/00_download_elliptic.py` (details in [`data/README.md`](data/README.md)).

---

## Core Empirical Findings

1. **Leakage-Free Graph Topology Uplift, Equal-Recall Alerts & Calibration (177 Features):** Expanding 93 local transaction features with 1-hop neighbourhood aggregations and 12 explicit within-timestep `NetworkX` graph topology features (strictly verified zero cross-timestep edges) significantly boosted out-of-time **PR-AUC** across Logistic Regression, Random Forest, **LightGBM**, and **XGBoost** (*p* < 0.001 via **5,000×** paired transaction bootstrap; 15-step cluster block bootstrap *p* < 0.001 for LightGBM, *p* = 0.003 for XGBoost, *p* = 0.017 for Logistic Regression, and *p* = 0.092 / Wilcoxon *p* = 0.001 for Random Forest). At matched **70%–75% recall**, LightGBM reduced manual compliance alerts by **68.6%–76.4%** vs. Logistic Regression (and **82.2%** at the default 0.5 threshold). Adding the 12 explicit topology features strictly reduced **Brier score** across all five models (including CatBoost).
2. **Regime-Shift Concept Drift, Label Delay & Robustness:** Following the darknet market shutdown shock at **timestep 43**, static offline models collapsed to **0.0431–0.0498 PR-AUC** (3–4 of 169 illicit transactions caught). Under a matched **Top-100 alert budget**, expanding-window Random Forest recovered to **69 hits** (confirming default 0.5 threshold cutoff drove its F1 = 0.0452), while **20-step sliding-window LightGBM** led with **84 hits** and **0.6881 PR-AUC** (5-seed stability: **0.6644 ± 0.0236**; full 400-tree config: **0.7380**), cutting post-shock unlabeled alerts from 11.71% (2,693) down to **2.56%–4.13%** (589–950 of 22,997). A pure **2-timestep verification label delay** reduced post-shock PR-AUC by **60.4%** on `Sliding W=20` LightGBM (**70.7%** XGBoost, **80.0%** Random Forest) and **68.9%–71.8%** on expanding windows—quantifying the operational cost of feedback latency.
3. **Static & Dynamic TreeSHAP Attribution & Illicit Topology Drift:** In static models, graph features contributed **34.89%–36.76%** of total `|SHAP|` importance. On the **illicit-only subset**, 10/12 explicit topology features shifted significantly post-shock under BH-FDR (*q* < 0.01), including **reverse PageRank** (+38.6%, Welch *q* = 7.0×10⁻⁷, MW *q* < 10⁻²²) and downstream successor average degree (+306.2%, MW *q* < 10⁻²⁵). Under the recovered dynamic **`LightGBM Sliding W=20`** model, illicit-subset graph `|SHAP|` share jumped from **19.89% to 42.51%** (+22.62 pp), boosting the extreme missed case `txId=32054179` (step 47) probability by **421×** (7.99×10⁻⁷ → 3.36×10⁻⁴) and cutting its negative `g_pagerank_rev` SHAP penalty by **93.9%** (-0.830 → -0.051).

---

## Visual Diagnostics

| Post-Shock Concept Drift & Rolling Retraining | TreeSHAP Feature Attribution & Drift |
| :---: | :---: |
| ![Temporal Drift Curves](outputs/figures/fig3_temporal_drift_curves.png) | ![SHAP Explainability](outputs/figures/fig4_shap_explainability.png) |

---

## Repository Structure

```text
.
├── code/                                 # Staged pipeline scripts (00–08), global SEED = 42
│   ├── 00_download_elliptic.py           # Automated Elliptic dataset download & extraction
│   ├── 00_master.py                      # Single-command end-to-end reproduction runner
│   ├── 01_eda_and_graph_features.py      # Integrity checks & 12 within-timestep graph features
│   ├── 02_train_ablation_models.py       # Feature ablation (93/105/165/177), threshold & bootstrap
│   ├── 03_temporal_drift_analysis.py     # Static vs. expanding vs. sliding (W=20/W=10) vs. 2-step delay
│   ├── 04_shap_and_robustness.py         # Static TreeSHAP, routing drift & hub-removal robustness
│   ├── 08_p1_supplementary_experiments.py# Equal-recall, Brier/Log-Loss, 5000x/block boot, Top-K,
│   │                                     #   unlabeled alerts, 5-seed stability, dynamic W=20 SHAP & BH-FDR
│   └── 05–07_*.py                        # Automated table, figure & manuscript (DOCX/PDF) compilation
├── data/README.md                        # Official Elliptic dataset schema & download instructions
├── outputs/
│   ├── tables/                           # 16 auto-exported CSV result tables (incl. 5 p1_* tables)
│   ├── figures/                          # English diagnostic & SHAP beeswarm figures
│   └── figures_zh/                       # Publication-grade Chinese figures (PNG/PDF/SVG/TIFF)
├── research—paper/                       # Full manuscript (Markdown / Word / PDF, 36 pages)
└── requirements.txt                      # Pinned Python dependencies
```

---

## Quick Start & Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download and unpack the Elliptic Bitcoin Dataset into data/raw/
python code/00_download_elliptic.py

# 3. Run full end-to-end pipeline (--clean / --download / --skip-export supported)
python code/00_master.py
```

Core libraries: `networkx`, `lightgbm`, `xgboost`, `catboost`, `shap`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `pyarrow`, `matplotlib`, `seaborn`.

### Dataset Reference & Manuscript

- **Dataset:** Elliptic Bitcoin Dataset (Elliptic & MIT-IBM Watson AI Lab) — [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (Weber et al., *KDD '19 Workshop on Anomaly Detection in Finance*, arXiv:1908.02591).
- **Full Manuscript (Chinese, 36 pages):** [`research—paper/manuscript_zh.pdf`](research—paper/manuscript_zh.pdf) | [`research—paper/manuscript_zh.md`](research—paper/manuscript_zh.md).
