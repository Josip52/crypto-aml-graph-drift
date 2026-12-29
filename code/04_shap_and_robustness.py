"""Step 4: SHAP Explainability & Multi-Dimensional Robustness Checks (Testing H3 & Gaps G3/G4).

Part A (SHAP Explainability on AF+Topo LightGBM & XGBoost):
  - Global mean |SHAP| importance ranking across all 177 features (excluding time_step)
  - Feature-group attribution shares: Local (93) vs. Original 1-hop Agg (72) vs. Graph Topology (12)
  - Signed direction analysis (Spearman correlation between feature value and SHAP value)
  - Pre-Shock (steps 35-42) vs. Post-Shock (steps 43-49) SHAP attribution shift (explainable drift)
  - Local case studies (high-confidence True Positive illicit, Post-Shock False Negative illicit, True Negative licit)
  - Saves SHAP arrays on test sample for plotting Beeswarm & summary charts

Part B (Multi-Dimensional Robustness Checks):
  1. Alternative temporal split points: 30/19, 34/15 (baseline), 38/11, and 31/5/13 (Pareja et al. test 37-49)
  2. Cost-sensitive imbalance weighting: scale_pos_weight multiplier in {0.25x, 0.5x, 1.0x, 2.0x, 5.0x}
  3. Extreme-degree hub removal: drop top 1% and top 5% highest total-degree nodes

Exports:
  - outputs/tables/table4_shap_global.csv
  - outputs/tables/table4b_shap_group_and_drift.csv
  - outputs/tables/table4c_case_attributions.csv
  - outputs/tables/table5_robustness.csv
  - data/processed/shap_test_bundle.npz
"""

from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
import lightgbm as lgb
import xgboost as xgb
import shap

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_PATH = ROOT / "data" / "processed" / "elliptic_enriched.parquet"
TAB_DIR = ROOT / "outputs" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def feature_group(col: str) -> str:
    if col.startswith("local_"):
        return "Local (93)"
    if col.startswith("agg_"):
        return "1-hop Agg (72)"
    if col.startswith("g_"):
        return "Graph Topology (12)"
    return "Other"


def run_shap_analysis(labeled: pd.DataFrame, feat_cols: list[str]) -> None:
    print("[Part A] Running TreeSHAP explainability analysis (LightGBM & XGBoost, AF+Topo 177)...")
    train_df = labeled[labeled["time_step"] <= 34]
    test_df = labeled[labeled["time_step"] >= 35].reset_index(drop=True)

    X_tr, y_tr = train_df[feat_cols], train_df["label"].to_numpy()
    X_te, y_te = test_df[feat_cols], test_df["label"].to_numpy()
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    lgb_clf = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        scale_pos_weight=spw,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )
    lgb_clf.fit(X_tr, y_tr)
    lgb_prob = lgb_clf.predict_proba(X_te)[:, 1]

    xgb_clf = xgb.XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
    )
    xgb_clf.fit(X_tr, y_tr)

    # TreeExplainer on full test set (~16,670 labeled rows) — fast on CPU!
    expl_lgb = shap.TreeExplainer(lgb_clf)
    sv_lgb = expl_lgb.shap_values(X_te)
    if isinstance(sv_lgb, list):
        sv_lgb = sv_lgb[1]
    sv_lgb = np.asarray(sv_lgb, dtype=np.float32)

    expl_xgb = shap.TreeExplainer(xgb_clf)
    sv_xgb = np.asarray(expl_xgb.shap_values(X_te), dtype=np.float32)

    pre_mask = (test_df["time_step"].to_numpy() <= 42)
    post_mask = (test_df["time_step"].to_numpy() >= 43)

    # Global feature importance table
    mean_abs_lgb = np.mean(np.abs(sv_lgb), axis=0)
    mean_abs_xgb = np.mean(np.abs(sv_xgb), axis=0)
    pre_abs_lgb = np.mean(np.abs(sv_lgb[pre_mask]), axis=0)
    post_abs_lgb = np.mean(np.abs(sv_lgb[post_mask]), axis=0)

    total_lgb = float(mean_abs_lgb.sum())
    total_xgb = float(mean_abs_xgb.sum())
    total_pre = float(pre_abs_lgb.sum())
    total_post = float(post_abs_lgb.sum())

    rows = []
    for i, col in enumerate(feat_cols):
        vals = X_te[col].to_numpy(dtype=np.float64)
        sh = sv_lgb[:, i].astype(np.float64)
        rho = float(stats.spearmanr(vals, sh).statistic) if np.std(vals) > 0 and np.std(sh) > 0 else 0.0
        rows.append(
            {
                "feature": col,
                "group": feature_group(col),
                "lgb_mean_abs_shap": float(mean_abs_lgb[i]),
                "lgb_share_pct": float(100.0 * mean_abs_lgb[i] / total_lgb),
                "xgb_mean_abs_shap": float(mean_abs_xgb[i]),
                "xgb_share_pct": float(100.0 * mean_abs_xgb[i] / total_xgb),
                "pre_shock_share_pct": float(100.0 * pre_abs_lgb[i] / total_pre),
                "post_shock_share_pct": float(100.0 * post_abs_lgb[i] / total_post),
                "drift_share_delta_pct": float(100.0 * (post_abs_lgb[i] / total_post - pre_abs_lgb[i] / total_pre)),
                "spearman_val_shap": rho,
            }
        )
    glob_df = pd.DataFrame(rows).sort_values("lgb_mean_abs_shap", ascending=False).reset_index(drop=True)
    glob_df["lgb_rank"] = np.arange(1, len(glob_df) + 1)
    glob_df["xgb_rank"] = glob_df["xgb_mean_abs_shap"].rank(ascending=False, method="min").astype(int)
    glob_df.to_csv(TAB_DIR / "table4_shap_global.csv", index=False)

    # Group-level attribution & pre/post shock drift summary
    grp_df = (
        glob_df.groupby("group", as_index=False)
        .agg(
            n_features=("feature", "count"),
            lgb_total_mean_abs_shap=("lgb_mean_abs_shap", "sum"),
            lgb_share_pct=("lgb_share_pct", "sum"),
            xgb_share_pct=("xgb_share_pct", "sum"),
            pre_shock_share_pct=("pre_shock_share_pct", "sum"),
            post_shock_share_pct=("post_shock_share_pct", "sum"),
            avg_per_feature_share_pct=("lgb_share_pct", "mean"),
        )
        .sort_values("lgb_share_pct", ascending=False)
    )
    grp_df["drift_delta_pct"] = grp_df["post_shock_share_pct"] - grp_df["pre_shock_share_pct"]
    grp_df.to_csv(TAB_DIR / "table4b_shap_group_and_drift.csv", index=False)

    print("    Feature Group SHAP Attribution Share (LightGBM / XGBoost):")
    for _, r in grp_df.iterrows():
        print(
            f"      {r['group']:20s} | n={int(r['n_features']):2d} | "
            f"LGB={r['lgb_share_pct']:5.2f}% (avg {r['avg_per_feature_share_pct']:.2f}%/feat) | "
            f"XGB={r['xgb_share_pct']:5.2f}% | Pre={r['pre_shock_share_pct']:5.2f}% -> Post={r['post_shock_share_pct']:5.2f}%"
        )

    # Local Case Studies:
    # 1) High-confidence True Positive Illicit (pre-shock)
    # 2) Post-shock True Positive Illicit (step >= 43)
    # 3) Post-shock False Negative Illicit (missed due to drift, step >= 43)
    # 4) High-confidence True Negative Licit
    cases = []
    tp_pre_idx = np.where((y_te == 1) & pre_mask)[0]
    tp_post_idx = np.where((y_te == 1) & post_mask)[0]
    tn_idx = np.where((y_te == 0) & pre_mask)[0]

    selected = [
        ("TP_Illicit_PreShock", int(tp_pre_idx[np.argmax(lgb_prob[tp_pre_idx])])),
        ("TP_Illicit_PostShock", int(tp_post_idx[np.argmax(lgb_prob[tp_post_idx])])),
        ("FN_Illicit_PostShock_Drift", int(tp_post_idx[np.argmin(lgb_prob[tp_post_idx])])),
        ("TN_Licit_Baseline", int(tn_idx[np.argmin(lgb_prob[tn_idx])])),
    ]

    for case_label, idx in selected:
        sv_row = sv_lgb[idx]
        top_idx = np.argsort(np.abs(sv_row))[::-1][:8]
        for rank_k, fi in enumerate(top_idx, start=1):
            col = feat_cols[fi]
            cases.append(
                {
                    "case_type": case_label,
                    "txId": int(test_df.loc[idx, "txId"]),
                    "time_step": int(test_df.loc[idx, "time_step"]),
                    "true_label": int(y_te[idx]),
                    "pred_prob": float(lgb_prob[idx]),
                    "top_rank": rank_k,
                    "feature": col,
                    "group": feature_group(col),
                    "feature_value": float(X_te.iloc[idx, fi]),
                    "shap_value": float(sv_row[fi]),
                }
            )
    pd.DataFrame(cases).to_csv(TAB_DIR / "table4c_case_attributions.csv", index=False)

    # Save compact bundle for Figure 4 & Figure 5 (beeswarm on 4,000 stratified test sample)
    rng = np.random.default_rng(SEED)
    ill_idx = np.where(y_te == 1)[0]
    lic_idx = rng.choice(np.where(y_te == 0)[0], size=min(3000, int((y_te == 0).sum())), replace=False)
    sample_idx = np.sort(np.concatenate([ill_idx, lic_idx]))
    np.savez_compressed(
        ROOT / "data" / "processed" / "shap_test_bundle.npz",
        shap_values=sv_lgb[sample_idx],
        X_values=X_te.iloc[sample_idx].to_numpy(dtype=np.float32),
        y_values=y_te[sample_idx],
        time_steps=test_df["time_step"].to_numpy()[sample_idx],
        feature_names=np.array(feat_cols),
    )


def fit_eval_lgb_xgb(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    cols: list[str],
    spw_mult: float = 1.0,
) -> dict[str, dict[str, float]]:
    y_tr = tr["label"].to_numpy()
    y_te = te["label"].to_numpy()
    base_spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    spw = base_spw * spw_mult

    out = {}
    for mname, clf in [
        (
            "LightGBM",
            lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                colsample_bytree=0.8,
                subsample=0.8,
                subsample_freq=1,
                scale_pos_weight=spw,
                n_jobs=-1,
                random_state=SEED,
                verbose=-1,
            ),
        ),
        (
            "XGBoost",
            xgb.XGBClassifier(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=spw,
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=-1,
                random_state=SEED,
            ),
        ),
    ]:
        clf.fit(tr[cols], y_tr)
        prob = clf.predict_proba(te[cols])[:, 1]
        pred = (prob >= 0.5).astype(int)
        out[mname] = {
            "pr_auc": float(average_precision_score(y_te, prob)),
            "roc_auc": float(roc_auc_score(y_te, prob)),
            "f1": float(f1_score(y_te, pred, zero_division=0)),
            "precision": float(precision_score(y_te, pred, zero_division=0)),
            "recall": float(recall_score(y_te, pred, zero_division=0)),
        }
    return out


def run_robustness_checks(labeled: pd.DataFrame) -> None:
    print("\n[Part B] Running Multi-Dimensional Robustness Checks (G4)...")
    local_cols = [f"local_{i}" for i in range(1, 94)]
    agg_cols = [f"agg_{i}" for i in range(1, 73)]
    topo_cols = [c for c in labeled.columns if c.startswith("g_")]
    af_cols = local_cols + agg_cols
    full_cols = af_cols + topo_cols

    rows = []

    # 1. Temporal Split Sensitivity
    splits = [
        ("Split 30/19 (Train 1-30, Test 31-49)", 1, 30, 31, 49),
        ("Split 34/15 Baseline (Train 1-34, Test 35-49)", 1, 34, 35, 49),
        ("Split 38/11 (Train 1-38, Test 39-49)", 1, 38, 39, 49),
        ("Split 31/5/13 Pareja (Train 1-31, Test 37-49)", 1, 31, 37, 49),
    ]
    for label, tr_s, tr_e, te_s, te_e in splits:
        tr = labeled[(labeled["time_step"] >= tr_s) & (labeled["time_step"] <= tr_e)]
        te = labeled[(labeled["time_step"] >= te_s) & (labeled["time_step"] <= te_e)]
        for fset_name, cols in [("LF (93)", local_cols), ("AF (165)", af_cols), ("AF+Topo (177)", full_cols)]:
            res = fit_eval_lgb_xgb(tr, te, cols, spw_mult=1.0)
            for mname, m in res.items():
                rows.append(
                    {
                        "check_type": "Temporal Split",
                        "setting": label,
                        "model": mname,
                        "feature_set": fset_name,
                        "n_train": len(tr),
                        "n_test": len(te),
                        **m,
                    }
                )
        print(f"    Completed {label}")

    # 2. Cost-Sensitive / Imbalance Weight Sensitivity (on baseline 34/15 split, AF+Topo)
    tr_base = labeled[labeled["time_step"] <= 34]
    te_base = labeled[labeled["time_step"] >= 35]
    for mult in [0.25, 0.5, 1.0, 2.0, 5.0]:
        res = fit_eval_lgb_xgb(tr_base, te_base, full_cols, spw_mult=mult)
        for mname, m in res.items():
            rows.append(
                {
                    "check_type": "Class Weight",
                    "setting": f"scale_pos_weight x {mult:.2f}",
                    "model": mname,
                    "feature_set": "AF+Topo (177)",
                    "n_train": len(tr_base),
                    "n_test": len(te_base),
                    **m,
                }
            )
    print("    Completed Class Weight Sensitivity checks")

    # 3. Extreme-Degree Hub Trimming (drop top 1% and top 5% highest total-degree nodes)
    for pct in [0.99, 0.95]:
        deg_thr = float(tr_base["g_total_degree"].quantile(pct))
        tr_trim = tr_base[tr_base["g_total_degree"] <= deg_thr]
        te_trim = te_base[te_base["g_total_degree"] <= deg_thr]
        drop_label = f"Drop Top {int(round((1 - pct) * 100))}% Degree Hubs (deg<={deg_thr:.0f})"
        for fset_name, cols in [("LF (93)", local_cols), ("AF (165)", af_cols), ("AF+Topo (177)", full_cols)]:
            res = fit_eval_lgb_xgb(tr_trim, te_trim, cols, spw_mult=1.0)
            for mname, m in res.items():
                rows.append(
                    {
                        "check_type": "Hub Trimming",
                        "setting": drop_label,
                        "model": mname,
                        "feature_set": fset_name,
                        "n_train": len(tr_trim),
                        "n_test": len(te_trim),
                        **m,
                    }
                )
        print(f"    Completed {drop_label}")

    rob_df = pd.DataFrame(rows)
    rob_df.to_csv(TAB_DIR / "table5_robustness.csv", index=False)
    print("Saved Table 5 robustness checks.")


def main() -> None:
    df = pd.read_parquet(PROC_PATH)
    labeled = df[df["label"] >= 0].copy()
    feat_cols = (
        [f"local_{i}" for i in range(1, 94)]
        + [f"agg_{i}" for i in range(1, 73)]
        + [c for c in labeled.columns if c.startswith("g_")]
    )
    run_shap_analysis(labeled, feat_cols)
    run_robustness_checks(labeled)
    print("\nAll SHAP & Robustness analyses complete.")


if __name__ == "__main__":
    main()
