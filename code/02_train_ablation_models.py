"""Step 2: Multi-Model Benchmark & Feature Ablation Study (Testing Hypothesis H1 & Gap G1).

Evaluates 5 classifiers (LogisticRegression, RandomForest, LightGBM, XGBoost, CatBoost)
across 4 feature sets (excluding time_step to avoid temporal-index extrapolation):
  1. LF       : 93 local transaction features
  2. LF+Topo  : 93 local + 12 engineered within-timestep graph topology features (105 dims)
  3. AF       : 165 original features (93 local + 72 1-hop aggregated)
  4. AF+Topo  : 165 original + 12 engineered graph topology features (177 dims)

Uses strict temporal splitting (Train: steps 1-34, Test: steps 35-49), tunes
classification thresholds strictly on temporal validation steps 28-34 (zero test
leakage), and reports ROC-AUC, PR-AUC (Average Precision), Illicit Precision/Recall/F1,
plus paired transaction-level bootstrap 95% confidence intervals on PR-AUC increments.
"""

from __future__ import annotations

from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_PATH = ROOT / "data" / "processed" / "elliptic_enriched.parquet"
TAB_DIR = ROOT / "outputs" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def get_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    local_cols = [f"local_{i}" for i in range(1, 94)]
    agg_cols = [f"agg_{i}" for i in range(1, 73)]
    topo_cols = [c for c in df.columns if c.startswith("g_")]
    return {
        "LF (93)": local_cols,
        "LF+Topo (105)": local_cols + topo_cols,
        "AF (165)": local_cols + agg_cols,
        "AF+Topo (177)": local_cols + agg_cols + topo_cols,
    }


def make_model(name: str, scale_pos_weight: float):
    if name == "LogisticRegression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        C=0.5,
                        random_state=SEED,
                    ),
                ),
            ]
        )
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        )
    if name == "LightGBM":
        return lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=SEED,
            verbose=-1,
        )
    if name == "XGBoost":
        return xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=SEED,
        )
    if name == "CatBoost":
        return CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            auto_class_weights="Balanced",
            random_seed=SEED,
            thread_count=-1,
            verbose=0,
        )
    raise ValueError(f"Unknown model: {name}")


def find_val_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    if len(thr) == 0:
        return 0.5
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    best_idx = int(np.argmax(f1s))
    return float(thr[best_idx])


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict[str, float]:
    y_pred = (y_prob >= thr).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1_tuned": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision_tuned": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_tuned": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_05": float(f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)),
        "precision_05": float(precision_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)),
        "recall_05": float(recall_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)),
    }


def paired_bootstrap_delta(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, float]:
    """Paired bootstrap test for PR-AUC and ROC-AUC delta = metric(B) - metric(A)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_deltas = np.empty(n_boot, dtype=np.float64)
    roc_deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == n:
            pr_deltas[b] = np.nan
            roc_deltas[b] = np.nan
            continue
        pr_deltas[b] = average_precision_score(yt, prob_b[idx]) - average_precision_score(yt, prob_a[idx])
        roc_deltas[b] = roc_auc_score(yt, prob_b[idx]) - roc_auc_score(yt, prob_a[idx])
    pr_deltas = pr_deltas[~np.isnan(pr_deltas)]
    roc_deltas = roc_deltas[~np.isnan(roc_deltas)]
    obs_pr = float(average_precision_score(y_true, prob_b) - average_precision_score(y_true, prob_a))
    obs_roc = float(roc_auc_score(y_true, prob_b) - roc_auc_score(y_true, prob_a))
    p_pr = float(2.0 * min(np.mean(pr_deltas <= 0), np.mean(pr_deltas >= 0)))
    p_roc = float(2.0 * min(np.mean(roc_deltas <= 0), np.mean(roc_deltas >= 0)))
    return {
        "delta_pr_auc": obs_pr,
        "pr_ci_low": float(np.percentile(pr_deltas, 2.5)),
        "pr_ci_high": float(np.percentile(pr_deltas, 97.5)),
        "pr_p_value": p_pr,
        "delta_roc_auc": obs_roc,
        "roc_ci_low": float(np.percentile(roc_deltas, 2.5)),
        "roc_ci_high": float(np.percentile(roc_deltas, 97.5)),
        "roc_p_value": p_roc,
    }


def main() -> None:
    df = pd.read_parquet(PROC_PATH)
    labeled = df[df["label"] >= 0].copy()

    train_full = labeled[labeled["time_step"] <= 34]
    test_df = labeled[labeled["time_step"] >= 35]

    # Inner temporal split (steps 1-27 train, 28-34 val) solely to pick operating threshold
    tr_inner = labeled[labeled["time_step"] <= 27]
    va_inner = labeled[(labeled["time_step"] >= 28) & (labeled["time_step"] <= 34)]

    y_train = train_full["label"].to_numpy()
    y_test = test_df["label"].to_numpy()
    y_tr_in = tr_inner["label"].to_numpy()
    y_va_in = va_inner["label"].to_numpy()

    spw_full = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    spw_in = float((y_tr_in == 0).sum() / max((y_tr_in == 1).sum(), 1))

    feature_sets = get_feature_sets(labeled)
    model_names = ["LogisticRegression", "RandomForest", "LightGBM", "XGBoost", "CatBoost"]

    rows = []
    pred_store: dict[tuple[str, str], np.ndarray] = {}

    for mname in model_names:
        for fname, cols in feature_sets.items():
            t0 = time.perf_counter()

            # 1) Validation threshold selection (leakage-free)
            m_in = make_model(mname, spw_in)
            m_in.fit(tr_inner[cols], y_tr_in)
            val_prob = m_in.predict_proba(va_inner[cols])[:, 1]
            best_thr = find_val_threshold(y_va_in, val_prob)

            # 2) Full train (steps 1-34) -> test (steps 35-49)
            model = make_model(mname, spw_full)
            model.fit(train_full[cols], y_train)
            test_prob = model.predict_proba(test_df[cols])[:, 1]
            pred_store[(mname, fname)] = test_prob

            metrics = eval_metrics(y_test, test_prob, best_thr)
            elapsed = time.perf_counter() - t0

            # Also break down Pre-Shock (35-42) vs Post-Shock (43-49) PR-AUC & F1
            pre_mask = (test_df["time_step"].to_numpy() <= 42)
            post_mask = (test_df["time_step"].to_numpy() >= 43)
            pre_pr = float(average_precision_score(y_test[pre_mask], test_prob[pre_mask]))
            post_pr = float(average_precision_score(y_test[post_mask], test_prob[post_mask]))
            pre_f1 = float(f1_score(y_test[pre_mask], (test_prob[pre_mask] >= best_thr).astype(int), zero_division=0))
            post_f1 = float(f1_score(y_test[post_mask], (test_prob[post_mask] >= best_thr).astype(int), zero_division=0))

            row = {
                "model": mname,
                "feature_set": fname,
                "n_features": len(cols),
                "val_threshold": round(best_thr, 4),
                **metrics,
                "pre_shock_pr_auc": pre_pr,
                "post_shock_pr_auc": post_pr,
                "pre_shock_f1": pre_f1,
                "post_shock_f1": post_f1,
                "train_sec": round(elapsed, 2),
            }
            rows.append(row)
            print(
                f"{mname:18s} | {fname:14s} | PR-AUC={metrics['pr_auc']:.4f} | "
                f"ROC-AUC={metrics['roc_auc']:.4f} | F1(val-thr)={metrics['f1_tuned']:.4f} | "
                f"F1(0.5)={metrics['f1_05']:.4f} | {elapsed:.1f}s"
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(TAB_DIR / "table2_ablation_benchmark.csv", index=False)

    # Paired bootstrap significance tests for key feature-set upgrades
    delta_rows = []
    comparisons = [
        ("LF (93)", "LF+Topo (105)"),
        ("LF (93)", "AF (165)"),
        ("AF (165)", "AF+Topo (177)"),
        ("LF (93)", "AF+Topo (177)"),
    ]
    for mname in model_names:
        for base_f, new_f in comparisons:
            boot = paired_bootstrap_delta(
                y_test,
                pred_store[(mname, base_f)],
                pred_store[(mname, new_f)],
                n_boot=1000,
            )
            delta_rows.append({"model": mname, "baseline": base_f, "augmented": new_f, **boot})

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(TAB_DIR / "table2b_ablation_delta_ci.csv", index=False)

    # Save test predictions for downstream plotting
    pred_out = test_df[["txId", "time_step", "label"]].copy()
    for (mname, fname), probs in pred_store.items():
        key = f"{mname}__{fname.split(' ')[0]}"
        pred_out[key] = probs.astype(np.float32)
    pred_out.to_parquet(ROOT / "data" / "processed" / "ablation_test_preds.parquet", index=False)
    print("\nSaved Table 2, Table 2b, and ablation test predictions.")


if __name__ == "__main__":
    main()
