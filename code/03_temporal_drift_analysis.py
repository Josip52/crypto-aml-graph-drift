"""Step 3: Temporal Concept Drift & Dynamic Regulatory Updating Study (Testing H2 & Gaps G2/G4).

Evaluates per-timestep performance across out-of-sample steps 35-49 (explicitly
examining Pre-Shock steps 35-42 vs. Post-Shock steps 43-49 following the step-43
darknet market shutdown event) across 4 tree-ensemble models (RandomForest,
LightGBM, XGBoost, CatBoost) under 7 updating regimes:
  1. Static (1-34)              : Fixed historical model trained once on steps 1-34
  2. Expanding ([1, t-1])       : Cumulative incremental retraining each step
  3. Sliding W=20 ([t-20, t-1]) : Long sliding window
  4. Sliding W=10 ([t-10, t-1]) : Medium sliding window
  5. Sliding W=5  ([t-5, t-1])  : Short sliding window (fast adaptation)
  6. Expanding_Delay2 ([1, t-3]): Cumulative window with 2-step (~1 month) label delay
  7. Sliding_W10_Delay2         : Sliding W=10 with 2-step label delay

Exports:
  - outputs/tables/table3_drift_summary.csv
  - outputs/tables/table3b_per_step_metrics.csv
"""

from __future__ import annotations

from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_PATH = ROOT / "data" / "processed" / "elliptic_enriched.parquet"
TAB_DIR = ROOT / "outputs" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def make_fast_model(name: str, scale_pos_weight: float):
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=180,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        )
    if name == "LightGBM":
        return lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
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
            n_estimators=200,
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
            iterations=200,
            learning_rate=0.08,
            depth=6,
            auto_class_weights="Balanced",
            random_seed=SEED,
            thread_count=-1,
            verbose=0,
        )
    raise ValueError(f"Unknown model: {name}")


def get_train_slice(labeled: pd.DataFrame, regime: str, t: int) -> pd.DataFrame:
    if regime == "Static (1-34)":
        return labeled[labeled["time_step"] <= 34]
    if regime == "Expanding":
        return labeled[labeled["time_step"] <= t - 1]
    if regime == "Sliding W=20":
        return labeled[(labeled["time_step"] >= max(1, t - 20)) & (labeled["time_step"] <= t - 1)]
    if regime == "Sliding W=10":
        return labeled[(labeled["time_step"] >= max(1, t - 10)) & (labeled["time_step"] <= t - 1)]
    if regime == "Sliding W=5":
        return labeled[(labeled["time_step"] >= max(1, t - 5)) & (labeled["time_step"] <= t - 1)]
    if regime == "Expanding (Delay=2)":
        return labeled[labeled["time_step"] <= t - 3]
    if regime == "Sliding W=20 (Delay=2)":
        return labeled[(labeled["time_step"] >= max(1, t - 22)) & (labeled["time_step"] <= t - 3)]
    if regime == "Sliding W=10 (Delay=2)":
        return labeled[(labeled["time_step"] >= max(1, t - 12)) & (labeled["time_step"] <= t - 3)]
    raise ValueError(f"Unknown regime: {regime}")


def compute_period_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= thr).astype(int)
    has_both = (y_true.sum() > 0) and (y_true.sum() < len(y_true))
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else np.nan,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else np.nan,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def main() -> None:
    df = pd.read_parquet(PROC_PATH)
    labeled = df[df["label"] >= 0].copy()

    feat_cols = (
        [f"local_{i}" for i in range(1, 94)]
        + [f"agg_{i}" for i in range(1, 73)]
        + [c for c in labeled.columns if c.startswith("g_")]
    )

    test_steps = list(range(35, 50))
    models = ["LightGBM", "XGBoost", "CatBoost", "RandomForest"]
    regimes = [
        "Static (1-34)",
        "Expanding",
        "Sliding W=20",
        "Sliding W=10",
        "Sliding W=5",
        "Expanding (Delay=2)",
        "Sliding W=20 (Delay=2)",
        "Sliding W=10 (Delay=2)",
    ]

    per_step_rows = []
    summary_rows = []

    for mname in models:
        t_model_start = time.perf_counter()
        # Cache static model fit once per model
        static_tr = labeled[labeled["time_step"] <= 34]
        y_st = static_tr["label"].to_numpy()
        spw_st = float((y_st == 0).sum() / max((y_st == 1).sum(), 1))
        static_clf = make_fast_model(mname, spw_st)
        static_clf.fit(static_tr[feat_cols], y_st)

        model_regimes = (
            ["Static (1-34)", "Expanding", "Sliding W=10"]
            if mname == "CatBoost"
            else regimes
        )
        for regime in model_regimes:
            all_y = []
            all_p = []
            all_s = []

            for t in test_steps:
                te = labeled[labeled["time_step"] == t]
                y_te = te["label"].to_numpy()

                if regime == "Static (1-34)":
                    prob = static_clf.predict_proba(te[feat_cols])[:, 1]
                else:
                    tr = get_train_slice(labeled, regime, t)
                    y_tr = tr["label"].to_numpy()
                    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
                    clf = make_fast_model(mname, spw)
                    clf.fit(tr[feat_cols], y_tr)
                    prob = clf.predict_proba(te[feat_cols])[:, 1]

                step_m = compute_period_metrics(y_te, prob, thr=0.5)
                per_step_rows.append(
                    {
                        "model": mname,
                        "regime": regime,
                        "time_step": t,
                        "n_labeled": len(y_te),
                        "n_illicit": int(y_te.sum()),
                        **step_m,
                    }
                )
                all_y.append(y_te)
                all_p.append(prob)
                all_s.append(np.full(len(y_te), t, dtype=np.int32))

            y_cat = np.concatenate(all_y)
            p_cat = np.concatenate(all_p)
            s_cat = np.concatenate(all_s)

            full_m = compute_period_metrics(y_cat, p_cat, thr=0.5)
            pre_mask = s_cat <= 42
            post_mask = s_cat >= 43
            pre_m = compute_period_metrics(y_cat[pre_mask], p_cat[pre_mask], thr=0.5)
            post_m = compute_period_metrics(y_cat[post_mask], p_cat[post_mask], thr=0.5)

            # Macro-average across per-step PR-AUC and F1 (measures temporal stability across steps)
            step_sub = [r for r in per_step_rows if r["model"] == mname and r["regime"] == regime]
            mean_step_pr = float(np.nanmean([r["pr_auc"] for r in step_sub]))
            std_step_pr = float(np.nanstd([r["pr_auc"] for r in step_sub]))
            post_step_pr = float(np.nanmean([r["pr_auc"] for r in step_sub if r["time_step"] >= 43]))
            post_step_rec = float(np.nanmean([r["recall"] for r in step_sub if r["time_step"] >= 43]))

            summary_rows.append(
                {
                    "model": mname,
                    "regime": regime,
                    "full_pr_auc": full_m["pr_auc"],
                    "full_roc_auc": full_m["roc_auc"],
                    "full_f1": full_m["f1"],
                    "full_precision": full_m["precision"],
                    "full_recall": full_m["recall"],
                    "pre_shock_pr_auc": pre_m["pr_auc"],
                    "pre_shock_f1": pre_m["f1"],
                    "pre_shock_recall": pre_m["recall"],
                    "post_shock_pr_auc": post_m["pr_auc"],
                    "post_shock_f1": post_m["f1"],
                    "post_shock_recall": post_m["recall"],
                    "macro_step_pr_auc_mean": mean_step_pr,
                    "macro_step_pr_auc_std": std_step_pr,
                    "post_macro_step_pr_auc": post_step_pr,
                    "post_macro_step_recall": post_step_rec,
                }
            )
            print(
                f"{mname:12s} | {regime:22s} | Full PR={full_m['pr_auc']:.4f} F1={full_m['f1']:.4f} | "
                f"Pre PR={pre_m['pr_auc']:.4f} | Post PR={post_m['pr_auc']:.4f} F1={post_m['f1']:.4f} Rec={post_m['recall']:.4f}"
            )
        print(f"--- Finished {mname} in {time.perf_counter() - t_model_start:.1f}s ---\n")

    pd.DataFrame(summary_rows).to_csv(TAB_DIR / "table3_drift_summary.csv", index=False)
    pd.DataFrame(per_step_rows).to_csv(TAB_DIR / "table3b_per_step_metrics.csv", index=False)
    print("Saved Table 3 and Table 3b.")


if __name__ == "__main__":
    main()
