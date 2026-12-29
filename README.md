# Transaction Graphs, Concept Drift & Explainable ML for Crypto AML

An end-to-end, reproducible graph machine learning and concept-drift study on the **Elliptic Bitcoin Dataset** (**203,769 real Bitcoin transactions**, **234,355 directed edges**, **49 discrete timesteps**), evaluating leakage-free graph topology features, rolling/online retraining under structural market shocks, label-delay degradation, and TreeSHAP routing drift.

> **Reproducibility:** Fully verified on CPU (Python 3.13, fixed global `SEED = 42`). Raw CSVs (`elliptic_txs_features.csv`, 657.7 MB) are omitted due to GitHub file limits and can be fetched automatically via `code/00_download_elliptic.py` (details in [`data/README.md`](data/README.md)).

---

## Core Empirical Findings

1. **Leakage-Free Graph Topology Uplift (177 Features):** Expanding 93 local transaction features with 1-hop neighbourhood aggregations and 12 explicit within-timestep `NetworkX` graph topology features (strictly verified zero cross-timestep edges) significantly boosted out-of-time **PR-AUC** across Logistic Regression, Random Forest, **LightGBM**, and **XGBoost** (*p* < 0.001 via 1,000× paired bootstrap). At **90.80% precision**, LightGBM cut manual compliance alert volume by **82.2%** relative to Logistic Regression.
2. **Regime-Shift Concept Drift & Label-Delay Stress Test:** Following the darknet market shutdown shock at **timestep 43**, static offline models collapsed to **0.0431–0.0498 PR-AUC**. Positive-weighted gradient boosting recovered rapidly under rolling updates (**20-step sliding-window LightGBM restored PR-AUC to 0.6881**; expanding-window XGBoost lifted F1 to **0.5660**). Crucially, simulating a realistic **2-timestep verification label delay** erased **68.9%–71.8%** of post-shock PR-AUC—quantifying the operational cost of feedback latency.
3. **TreeSHAP Attribution & Illicit Routing Drift:** Graph features contributed **34.89%–36.76%** of total `|SHAP|` importance and rose **+2.39 pp** post-shock, while **reverse PageRank** attribution surged **+45.2%**, indicating illicit flows increasingly routed through high-centrality hubs after the market disruption.

---

## Visual Diagnostics

| Post-Shock Concept Drift & Rolling Retraining | TreeSHAP Feature Attribution & Drift |
| :---: | :---: |
| ![Temporal Drift Curves](outputs/figures/fig3_temporal_drift_curves.png) | ![SHAP Explainability](outputs/figures/fig4_shap_explainability.png) |

---

## Repository Structure

```text
.
├── code/                      # Staged pipeline scripts (00–07), global SEED = 42
│   ├── 00_download_elliptic.py    # Automated Elliptic dataset download & extraction
│   ├── 00_master.py               # Single-command end-to-end reproduction runner
│   ├── 01_eda_and_graph_features.py # Integrity checks & 12 within-timestep graph features
│   ├── 02_train_ablation_models.py  # Feature ablation (93/105/165/177), threshold & 1,000x bootstrap
│   ├── 03_temporal_drift_analysis.py# Static vs. expanding vs. sliding window vs. 2-step delay
│   ├── 04_shap_and_robustness.py    # TreeSHAP attribution, routing drift & hub-removal robustness
│   └── 05–07_*.py                   # Automated table, figure & manuscript compilation
├── data/README.md             # Official Elliptic dataset schema & download instructions
├── outputs/
│   ├── tables/                # 11 auto-exported CSV result tables
│   ├── figures/               # English diagnostic & SHAP beeswarm figures
│   └── figures_zh/            # Publication-grade Chinese figures (PNG/PDF/SVG)
├── research—paper/            # Full manuscript (Markdown / Word / PDF)
└── requirements.txt           # Pinned Python dependencies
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
- **Full Manuscript (Chinese):** [`research—paper/manuscript_zh.pdf`](research—paper/manuscript_zh.pdf) | [`research—paper/manuscript_zh.md`](research—paper/manuscript_zh.md).
