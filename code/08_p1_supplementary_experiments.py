"""Step 8: P1 Supplementary Experiments & Statistical Rigor Upgrades.

Computes and exports 5 structured CSV tables into `outputs/tables/` without
altering any existing verified baseline CSV outputs (`SEED = 42` throughout):
  1. p1_equal_recall_and_calibration.csv
       - Part A: Equal-recall operating points (R in {0.70, 0.75, 0.80, 0.85})
                 across all 5 models on AF+Topo (test steps 35-49, N=16,670).
       - Part B: Probability calibration metrics (Brier Score & Log-Loss) across
                 all 5 models x 4 feature sets (LF, LF+Topo, AF, AF+Topo).
  2. p1_block_and_boot5000_inference.csv
       - Timestep-level Wilcoxon signed-rank test & 5,000-rep timestep-cluster
         block bootstrap 95% CI across the 15 test timesteps (35-49).
       - 5,000-rep transaction-level paired bootstrap with finite-sample
         corrected two-sided p-value: (2 * min(n<=0, n>=0) + 1) / (B + 1).
  3. p1_postshock_topk_and_unlabeled.csv
       - Matched alert-budget Top-K (K in {60, 100, 200}) on post-shock steps
         43-49 (N=6,687, illicit=169) for LightGBM, XGBoost, RandomForest.
       - Full-tree (400/300) sensitivity check vs fast-tree (200/180).
       - Unlabeled test-set alert volumes (50,834 for 35-49; 22,997 for 43-49).
  4. p1_dynamic_shap_and_illicit_drift.csv
       - Part A: 12-dim explicit topology distribution shift (Pre 35-42 vs Post
                 43-49), stratified by Illicit-only and Licit-only, with Welch
                 t, Mann-Whitney U, and Benjamini-Hochberg FDR q-values.
       - Part B: Dynamic LightGBM (Sliding W=20) exact TreeSHAP attribution
                 shares and signed means, stratified by All / Illicit / Licit.
       - Part C: Static vs Dynamic LightGBM (Sliding W=20) case check on
                 txId=32054179 (step 47).
  5. p1_multi_seed_stability.csv
       - 5-seed stability (SEED in {42, 102, 202, 302, 402}) for LightGBM &
         XGBoost across Static, Expanding, Sliding W=20, Sliding W=10,
         Expanding (Delay=2), and Sliding W=20 (Delay=2).
"""

from __future__ import annotations

from pathlib import Path
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
import xgboost as xgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC_PATH = ROOT / "data" / "processed" / "elliptic_enriched.parquet"
PRED_PATH = ROOT / "data" / "processed" / "ablation_test_preds.parquet"
TAB_DIR = ROOT / "outputs" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SEEDS_MULTI = [42, 102, 202, 302, 402]
ALL_MODELS = ["LogisticRegression", "RandomForest", "LightGBM", "XGBoost", "CatBoost"]
TREE_MODELS = ["LightGBM", "XGBoost", "RandomForest"]
FSET_KEYS = ["LF", "LF+Topo", "AF", "AF+Topo"]


def make_tree_model(name: str, scale_pos_weight: float, n_est_gbdt: int, n_est_rf: int, seed: int = SEED):
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=n_est_rf,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "LightGBM":
        return lgb.LGBMClassifier(
            n_estimators=n_est_gbdt,
            learning_rate=0.05,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
    if name == "XGBoost":
        return xgb.XGBClassifier(
            n_estimators=n_est_gbdt,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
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
    if regime == "Expanding (Delay=2)":
        return labeled[labeled["time_step"] <= t - 3]
    if regime == "Sliding W=20 (Delay=2)":
        return labeled[(labeled["time_step"] >= max(1, t - 22)) & (labeled["time_step"] <= t - 3)]
    raise ValueError(f"Unknown regime: {regime}")


def compute_equal_recall_and_calibration(preds: pd.DataFrame) -> None:
    print("[1/5] Computing equal-recall operating points & probability calibration (Brier / Log-Loss)...")
    y = preds["label"].to_numpy()
    rows: list[dict] = []

    # Part A: Equal-recall comparison on AF+Topo across target recalls
    target_recalls = [0.70, 0.75, 0.80, 0.85]
    lr_alerts_map: dict[float, int] = {}
    for target_r in target_recalls:
        tmp_rows = []
        for m in ALL_MODELS:
            col = f"{m}__AF+Topo"
            prob = preds[col].to_numpy(dtype=np.float64)
            prec, rec, thr = precision_recall_curve(y, prob)
            # precision_recall_curve returns recall in descending order; pick highest threshold with recall >= target_r
            valid = np.where(rec[:-1] >= target_r)[0]
            if len(valid) == 0:
                best_idx = 0
            else:
                best_idx = int(valid[-1])
            t_star = float(thr[best_idx])
            yhat = (prob >= t_star).astype(int)
            alerts = int(yhat.sum())
            tp = int((yhat & (y == 1)).sum())
            p_val = float(precision_score(y, yhat, zero_division=0))
            r_val = float(recall_score(y, yhat, zero_division=0))
            f1_val = float(f1_score(y, yhat, zero_division=0))
            if m == "LogisticRegression":
                lr_alerts_map[target_r] = alerts
            tmp_rows.append(
                {
                    "part": "equal_recall",
                    "model": m,
                    "feature_set": "AF+Topo",
                    "target_recall": target_r,
                    "threshold": round(t_star, 6),
                    "alerts": alerts,
                    "tp": tp,
                    "achieved_recall": r_val,
                    "precision": p_val,
                    "f1": f1_val,
                    "alert_reduction_vs_lr_pct": np.nan,
                    "brier_score": np.nan,
                    "log_loss": np.nan,
                }
            )
        lr_n = lr_alerts_map[target_r]
        for r in tmp_rows:
            r["alert_reduction_vs_lr_pct"] = (1.0 - r["alerts"] / lr_n) * 100.0 if lr_n > 0 else np.nan
            rows.append(r)

    # Part B: Brier Score & Log-Loss across all 5 models x 4 feature sets
    for m in ALL_MODELS:
        for fs in FSET_KEYS:
            col = f"{m}__{fs}"
            prob = np.clip(preds[col].to_numpy(dtype=np.float64), 1e-7, 1.0 - 1e-7)
            rows.append(
                {
                    "part": "calibration",
                    "model": m,
                    "feature_set": fs,
                    "target_recall": np.nan,
                    "threshold": np.nan,
                    "alerts": np.nan,
                    "tp": np.nan,
                    "achieved_recall": np.nan,
                    "precision": np.nan,
                    "f1": np.nan,
                    "alert_reduction_vs_lr_pct": np.nan,
                    "brier_score": float(brier_score_loss(y, prob)),
                    "log_loss": float(log_loss(y, prob)),
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "p1_equal_recall_and_calibration.csv", index=False)
    print(f"    Saved p1_equal_recall_and_calibration.csv ({len(out)} rows)")


def compute_block_and_boot5000(preds: pd.DataFrame, n_boot: int = 5000) -> None:
    print(f"[2/5] Computing timestep-cluster block bootstrap, Wilcoxon, and {n_boot}-rep tx bootstrap...")
    y = preds["label"].to_numpy()
    steps = preds["time_step"].to_numpy()
    unique_steps = np.sort(np.unique(steps))
    n_steps = len(unique_steps)
    step_indices = [np.where(steps == s)[0] for s in unique_steps]
    n_tx = len(y)

    comparisons = [
        ("LF", "LF+Topo"),
        ("LF", "AF"),
        ("AF", "AF+Topo"),
        ("LF", "AF+Topo"),
    ]
    rows: list[dict] = []
    rng = np.random.default_rng(SEED)

    for m in ALL_MODELS:
        for base_fs, aug_fs in comparisons:
            pa = preds[f"{m}__{base_fs}"].to_numpy(dtype=np.float64)
            pb = preds[f"{m}__{aug_fs}"].to_numpy(dtype=np.float64)
            obs_delta = float(average_precision_score(y, pb) - average_precision_score(y, pa))

            # Per-timestep deltas (n=15) & Wilcoxon signed-rank test
            per_step_deltas = []
            for idx in step_indices:
                yt = y[idx]
                if yt.sum() == 0 or yt.sum() == len(yt):
                    continue
                per_step_deltas.append(float(average_precision_score(yt, pb[idx]) - average_precision_score(yt, pa[idx])))
            per_step_arr = np.asarray(per_step_deltas, dtype=np.float64)
            mean_step_delta = float(per_step_arr.mean())
            n_pos_steps = int((per_step_arr > 0).sum())
            if np.allclose(per_step_arr, 0.0):
                w_stat, w_p = 0.0, 1.0
            else:
                w_res = stats.wilcoxon(per_step_arr, alternative="two-sided", method="exact")
                w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)

            # 5,000-rep timestep-cluster block bootstrap
            blk_deltas = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                chosen = rng.integers(0, n_steps, size=n_steps)
                b_idx = np.concatenate([step_indices[c] for c in chosen])
                yb = y[b_idx]
                if yb.sum() == 0 or yb.sum() == len(yb):
                    blk_deltas[b] = np.nan
                    continue
                blk_deltas[b] = average_precision_score(yb, pb[b_idx]) - average_precision_score(yb, pa[b_idx])
            blk_valid = blk_deltas[~np.isnan(blk_deltas)]
            blk_ci_low = float(np.percentile(blk_valid, 2.5))
            blk_ci_high = float(np.percentile(blk_valid, 97.5))
            blk_p = float((2 * min(int((blk_valid <= 0).sum()), int((blk_valid >= 0).sum())) + 1) / (len(blk_valid) + 1))

            # 5,000-rep transaction-level paired bootstrap (finite-sample corrected)
            tx_deltas = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                idx = rng.integers(0, n_tx, size=n_tx)
                yt = y[idx]
                if yt.sum() == 0 or yt.sum() == len(yt):
                    tx_deltas[b] = np.nan
                    continue
                tx_deltas[b] = average_precision_score(yt, pb[idx]) - average_precision_score(yt, pa[idx])
            tx_valid = tx_deltas[~np.isnan(tx_deltas)]
            tx_ci_low = float(np.percentile(tx_valid, 2.5))
            tx_ci_high = float(np.percentile(tx_valid, 97.5))
            tx_p = float((2 * min(int((tx_valid <= 0).sum()), int((tx_valid >= 0).sum())) + 1) / (len(tx_valid) + 1))

            rows.append(
                {
                    "model": m,
                    "baseline": base_fs,
                    "augmented": aug_fs,
                    "obs_pooled_delta_pr_auc": obs_delta,
                    "n_test_steps": int(len(per_step_arr)),
                    "n_positive_steps": n_pos_steps,
                    "mean_step_delta_pr_auc": mean_step_delta,
                    "wilcoxon_stat": w_stat,
                    "wilcoxon_p_exact": w_p,
                    "block_boot_reps": int(len(blk_valid)),
                    "block_boot_ci_low": blk_ci_low,
                    "block_boot_ci_high": blk_ci_high,
                    "block_boot_p_corrected": blk_p,
                    "tx_boot_reps": int(len(tx_valid)),
                    "tx_boot_ci_low": tx_ci_low,
                    "tx_boot_ci_high": tx_ci_high,
                    "tx_boot_p_corrected": tx_p,
                }
            )
            if m != "CatBoost" and base_fs in ("LF", "AF") and aug_fs == "AF+Topo":
                print(
                    f"    {m:18s} {base_fs:2s}->AF+Topo | d={obs_delta:+.4f} | "
                    f"tx5000 [{tx_ci_low:+.4f}, {tx_ci_high:+.4f}] p={tx_p:.4g} | "
                    f"blk5000 [{blk_ci_low:+.4f}, {blk_ci_high:+.4f}] p={blk_p:.4g} | "
                    f"Wilcoxon p={w_p:.4g} ({n_pos_steps}/15+)"
                )

    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "p1_block_and_boot5000_inference.csv", index=False)
    print(f"    Saved p1_block_and_boot5000_inference.csv ({len(out)} rows)")


def compute_postshock_topk_and_unlabeled(df: pd.DataFrame, feat_cols: list[str]) -> None:
    print("[3/5] Computing post-shock matched Top-K, full-tree (400/300) check, and unlabeled alerts...")
    labeled = df[df["label"] >= 0].copy()
    unlabeled = df[df["label"] < 0].copy()
    test_steps = list(range(35, 50))

    configs = [
        ("fast_200_180", 200, 180, list(range(43, 50)), ["Static (1-34)", "Expanding", "Sliding W=20", "Expanding (Delay=2)", "Sliding W=20 (Delay=2)"]),
        ("full_400_300", 400, 300, list(range(43, 50)), ["Static (1-34)", "Expanding", "Sliding W=20", "Sliding W=20 (Delay=2)"]),
    ]

    full_step_regimes = {"Static (1-34)", "Expanding", "Sliding W=20"}
    rows: list[dict] = []
    for cfg_name, n_gbdt, n_rf, post_eval_steps, regimes in configs:
        for mname in TREE_MODELS:
            # Cache static fit
            st_tr = labeled[labeled["time_step"] <= 34]
            y_st = st_tr["label"].to_numpy()
            spw_st = float((y_st == 0).sum() / max((y_st == 1).sum(), 1))
            static_clf = make_tree_model(mname, spw_st, n_gbdt, n_rf, seed=SEED)
            static_clf.fit(st_tr[feat_cols], y_st)

            for regime in regimes:
                y_lab_all, p_lab_all, s_lab_all = [], [], []
                p_unl_all, s_unl_all = [], []
                if cfg_name == "fast_200_180" and regime in full_step_regimes:
                    steps_here = test_steps
                elif cfg_name == "full_400_300" and regime == "Static (1-34)":
                    steps_here = test_steps
                else:
                    steps_here = post_eval_steps

                for t in steps_here:
                    te_l = labeled[labeled["time_step"] == t]
                    te_u = unlabeled[unlabeled["time_step"] == t]
                    if regime == "Static (1-34)":
                        clf = static_clf
                    else:
                        tr = get_train_slice(labeled, regime, t)
                        y_tr = tr["label"].to_numpy()
                        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
                        clf = make_tree_model(mname, spw, n_gbdt, n_rf, seed=SEED)
                        clf.fit(tr[feat_cols], y_tr)

                    pl = clf.predict_proba(te_l[feat_cols])[:, 1]
                    pu = clf.predict_proba(te_u[feat_cols])[:, 1]
                    y_lab_all.append(te_l["label"].to_numpy())
                    p_lab_all.append(pl)
                    s_lab_all.append(np.full(len(te_l), t, dtype=np.int32))
                    p_unl_all.append(pu)
                    s_unl_all.append(np.full(len(te_u), t, dtype=np.int32))

                yl = np.concatenate(y_lab_all)
                pl = np.concatenate(p_lab_all)
                sl = np.concatenate(s_lab_all)
                pu = np.concatenate(p_unl_all)
                su = np.concatenate(s_unl_all)

                post_l = sl >= 43
                post_u = su >= 43
                yl_post, pl_post = yl[post_l], pl[post_l]

                has_full = len(steps_here) == 15
                full_pr = float(average_precision_score(yl, pl)) if has_full else np.nan
                post_pr = float(average_precision_score(yl_post, pl_post))
                post_f1_05 = float(f1_score(yl_post, (pl_post >= 0.5).astype(int), zero_division=0))
                post_rec_05 = float(recall_score(yl_post, (pl_post >= 0.5).astype(int), zero_division=0))
                post_prec_05 = float(precision_score(yl_post, (pl_post >= 0.5).astype(int), zero_division=0))
                lab_alerts_35_49 = int((pl >= 0.5).sum()) if has_full else np.nan
                lab_alerts_43_49 = int((pl_post >= 0.5).sum())

                # Post-shock macro-step PR-AUC (steps 43-49)
                step_prs = [
                    float(average_precision_score(yl[sl == t], pl[sl == t]))
                    for t in range(43, 50)
                ]
                post_macro_pr = float(np.mean(step_prs))

                unl_alerts_35_49 = int((pu >= 0.5).sum()) if has_full else np.nan
                unl_rate_35_49 = float(unl_alerts_35_49 / len(pu) * 100.0) if has_full else np.nan
                unl_alerts_43_49 = int((pu[post_u] >= 0.5).sum())
                unl_rate_43_49 = float(unl_alerts_43_49 / int(post_u.sum()) * 100.0)

                # Top-K metrics on post-shock labeled pool (K in {60, 100, 200})
                order = np.argsort(-pl_post, kind="mergesort")
                n_pos_post = int(yl_post.sum())
                topk_cols = {}
                for k in [60, 100, 200]:
                    top_idx = order[:k]
                    tp_k = int(yl_post[top_idx].sum())
                    prec_k = float(tp_k / k)
                    rec_k = float(tp_k / n_pos_post)
                    f1_k = float(2 * prec_k * rec_k / max(prec_k + rec_k, 1e-12))
                    topk_cols[f"tp_at_{k}"] = tp_k
                    topk_cols[f"precision_at_{k}"] = prec_k
                    topk_cols[f"recall_at_{k}"] = rec_k
                    topk_cols[f"f1_at_{k}"] = f1_k

                rows.append(
                    {
                        "tree_config": cfg_name,
                        "model": mname,
                        "regime": regime,
                        "n_labeled_35_49": int(len(yl)) if has_full else np.nan,
                        "n_labeled_43_49": int(len(yl_post)),
                        "n_unlabeled_35_49": int(len(pu)) if has_full else np.nan,
                        "n_unlabeled_43_49": int(post_u.sum()),
                        "full_pr_auc": full_pr,
                        "post_shock_pr_auc": post_pr,
                        "post_macro_step_pr_auc": post_macro_pr,
                        "post_f1_05": post_f1_05,
                        "post_precision_05": post_prec_05,
                        "post_recall_05": post_rec_05,
                        "lab_alerts_35_49": lab_alerts_35_49,
                        "lab_alerts_43_49": lab_alerts_43_49,
                        "unlabeled_alerts_35_49": unl_alerts_35_49,
                        "unlabeled_alert_rate_35_49_pct": unl_rate_35_49,
                        "unlabeled_alerts_43_49": unl_alerts_43_49,
                        "unlabeled_alert_rate_43_49_pct": unl_rate_43_49,
                        **topk_cols,
                    }
                )
                print(
                    f"    [{cfg_name}] {mname:12s} | {regime:22s} | postPR={post_pr:.4f} | "
                    f"TP@60={topk_cols['tp_at_60']:2d} TP@100={topk_cols['tp_at_100']:2d} TP@200={topk_cols['tp_at_200']:2d} | "
                    f"unl_post={unl_alerts_43_49} ({unl_rate_43_49:.2f}%)"
                )

    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "p1_postshock_topk_and_unlabeled.csv", index=False)
    print(f"    Saved p1_postshock_topk_and_unlabeled.csv ({len(out)} rows)")


def compute_dynamic_shap_and_illicit_drift(df: pd.DataFrame, feat_cols: list[str]) -> None:
    print("[4/5] Computing 12-dim topology FDR drift + Dynamic LightGBM (W=20) TreeSHAP + case check...")
    labeled = df[df["label"] >= 0].copy()
    topo_cols = [c for c in feat_cols if c.startswith("g_")]
    local_idx = np.array([c.startswith("local_") for c in feat_cols])
    agg_idx = np.array([c.startswith("agg_") for c in feat_cols])
    topo_idx = np.array([c.startswith("g_") for c in feat_cols])
    pr_rev_idx = int(feat_cols.index("g_pagerank_rev"))

    rows: list[dict] = []

    # Part A: 12-dim explicit topology distribution shift (Pre 35-42 vs Post 43-49) by class with BH-FDR
    pre_ill = labeled[(labeled["time_step"].between(35, 42)) & (labeled["label"] == 1)]
    post_ill = labeled[(labeled["time_step"].between(43, 49)) & (labeled["label"] == 1)]
    pre_lic = labeled[(labeled["time_step"].between(35, 42)) & (labeled["label"] == 0)]
    post_lic = labeled[(labeled["time_step"].between(43, 49)) & (labeled["label"] == 0)]

    for cls_name, pre_df, post_df in [
        ("illicit", pre_ill, post_ill),
        ("licit", pre_lic, post_lic),
    ]:
        tmp = []
        welch_ps = []
        mw_ps = []
        for col in topo_cols:
            v_pre = pre_df[col].to_numpy(dtype=np.float64)
            v_post = post_df[col].to_numpy(dtype=np.float64)
            t_res = stats.ttest_ind(v_post, v_pre, equal_var=False)
            u_res = stats.mannwhitneyu(v_post, v_pre, alternative="two-sided")
            wp = float(t_res.pvalue)
            mp = float(u_res.pvalue)
            welch_ps.append(wp)
            mw_ps.append(mp)
            tmp.append(
                {
                    "part": "topo_drift_by_class",
                    "subset": cls_name,
                    "feature_or_group": col,
                    "n_pre": int(len(v_pre)),
                    "n_post": int(len(v_post)),
                    "pre_mean": float(v_pre.mean()),
                    "post_mean": float(v_post.mean()),
                    "pre_median": float(np.median(v_pre)),
                    "post_median": float(np.median(v_post)),
                    "pre_p90": float(np.quantile(v_pre, 0.90)),
                    "post_p90": float(np.quantile(v_post, 0.90)),
                    "welch_t": float(t_res.statistic),
                    "welch_p": wp,
                    "mw_p": mp,
                }
            )
        w_qs = stats.false_discovery_control(welch_ps, method="bh")
        m_qs = stats.false_discovery_control(mw_ps, method="bh")
        for r, wq, mq in zip(tmp, w_qs, m_qs):
            r["welch_fdr_q"] = float(wq)
            r["mw_fdr_q"] = float(mq)
            rows.append(r)

    # Part B: Dynamic LightGBM (Sliding W=20, n_estimators=200) exact TreeSHAP across steps 35-49
    sv_list, y_list, s_list, tx_list, prob_dyn_list = [], [], [], [], []
    for t in range(35, 50):
        tr = get_train_slice(labeled, "Sliding W=20", t)
        te = labeled[labeled["time_step"] == t]
        y_tr = tr["label"].to_numpy()
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        clf = make_tree_model("LightGBM", spw, 200, 180, seed=SEED)
        clf.fit(tr[feat_cols], y_tr)
        prob_t = clf.predict_proba(te[feat_cols])[:, 1]
        expl = shap.TreeExplainer(clf)
        sv_t = expl.shap_values(te[feat_cols])
        if isinstance(sv_t, list):
            sv_t = sv_t[1]
        sv_list.append(np.asarray(sv_t, dtype=np.float32))
        y_list.append(te["label"].to_numpy())
        s_list.append(te["time_step"].to_numpy())
        tx_list.append(te["txId"].to_numpy())
        prob_dyn_list.append(prob_t)

    sv_all = np.vstack(sv_list)
    y_all = np.concatenate(y_list)
    s_all = np.concatenate(s_list)
    tx_all = np.concatenate(tx_list)
    prob_dyn = np.concatenate(prob_dyn_list)

    for subset_name, base_mask in [
        ("all", np.ones(len(y_all), dtype=bool)),
        ("illicit", y_all == 1),
        ("licit", y_all == 0),
    ]:
        pre_m = base_mask & (s_all <= 42)
        post_m = base_mask & (s_all >= 43)
        pre_abs = np.mean(np.abs(sv_all[pre_m]), axis=0)
        post_abs = np.mean(np.abs(sv_all[post_m]), axis=0)
        pre_tot = float(pre_abs.sum())
        post_tot = float(post_abs.sum())

        for gname, gmask in [
            ("Local (93)", local_idx),
            ("1-hop Agg (72)", agg_idx),
            ("Graph Topology (12)", topo_idx),
            ("g_pagerank_rev", np.arange(len(feat_cols)) == pr_rev_idx),
        ]:
            pre_sh = float(pre_abs[gmask].sum() / pre_tot * 100.0)
            post_sh = float(post_abs[gmask].sum() / post_tot * 100.0)
            pre_signed = float(sv_all[pre_m][:, gmask].sum(axis=1).mean())
            post_signed = float(sv_all[post_m][:, gmask].sum(axis=1).mean())
            rows.append(
                {
                    "part": "dynamic_w20_shap",
                    "subset": subset_name,
                    "feature_or_group": gname,
                    "n_pre": int(pre_m.sum()),
                    "n_post": int(post_m.sum()),
                    "pre_mean": pre_sh,
                    "post_mean": post_sh,
                    "pre_signed_mean": pre_signed,
                    "post_signed_mean": post_signed,
                    "delta_pp": post_sh - pre_sh,
                }
            )
            print(
                f"    [dyn_W20_SHAP] {subset_name:7s} | {gname:19s} | "
                f"pre={pre_sh:5.2f}% -> post={post_sh:5.2f}% ({post_sh - pre_sh:+.2f} pp) | "
                f"signed {pre_signed:+.4f} -> {post_signed:+.4f}"
            )

    # Part C: Case check on txId=32054179 (step 47) — Static (400 trees) vs Dynamic Sliding W=20 (200 trees)
    target_tx = 32054179
    dyn_pos = int(np.where(tx_all == target_tx)[0][0])
    dyn_sv_row = sv_all[dyn_pos]
    dyn_top5 = np.argsort(-np.abs(dyn_sv_row))[:5]
    rows.append(
        {
            "part": "case_32054179",
            "subset": "dynamic_w20",
            "feature_or_group": "prediction_summary",
            "pred_prob": float(prob_dyn[dyn_pos]),
            "g_pagerank_rev_shap": float(dyn_sv_row[pr_rev_idx]),
            "top_features": "; ".join(f"{feat_cols[i]}={dyn_sv_row[i]:+.3f}" for i in dyn_top5),
        }
    )

    # Static reference fit (same as Step 4) for exact side-by-side record
    tr_st = labeled[labeled["time_step"] <= 34]
    y_st = tr_st["label"].to_numpy()
    spw_st = float((y_st == 0).sum() / max((y_st == 1).sum(), 1))
    st_clf = make_tree_model("LightGBM", spw_st, 400, 300, seed=SEED)
    st_clf.fit(tr_st[feat_cols], y_st)
    te_case = labeled[labeled["txId"] == target_tx]
    st_prob = float(st_clf.predict_proba(te_case[feat_cols])[:, 1][0])
    st_sv = shap.TreeExplainer(st_clf).shap_values(te_case[feat_cols])
    if isinstance(st_sv, list):
        st_sv = st_sv[1]
    st_sv_row = np.asarray(st_sv, dtype=np.float32)[0]
    st_top5 = np.argsort(-np.abs(st_sv_row))[:5]
    rows.append(
        {
            "part": "case_32054179",
            "subset": "static_1_34",
            "feature_or_group": "prediction_summary",
            "pred_prob": st_prob,
            "g_pagerank_rev_shap": float(st_sv_row[pr_rev_idx]),
            "top_features": "; ".join(f"{feat_cols[i]}={st_sv_row[i]:+.3f}" for i in st_top5),
        }
    )
    print(f"    [Case 32054179] Static prob={st_prob:.3e} (g_pr_rev={st_sv_row[pr_rev_idx]:+.3f}) | "
          f"Dynamic W=20 prob={float(prob_dyn[dyn_pos]):.3e} (g_pr_rev={dyn_sv_row[pr_rev_idx]:+.3f})")

    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "p1_dynamic_shap_and_illicit_drift.csv", index=False)
    print(f"    Saved p1_dynamic_shap_and_illicit_drift.csv ({len(out)} rows)")


def compute_multi_seed_stability(df: pd.DataFrame, feat_cols: list[str]) -> None:
    print(f"[5/5] Computing 5-seed post-shock stability across {SEEDS_MULTI} for LightGBM & XGBoost...")
    labeled = df[df["label"] >= 0].copy()
    post_steps = list(range(43, 50))
    regimes = [
        "Static (1-34)",
        "Expanding",
        "Sliding W=20",
        "Sliding W=10",
        "Expanding (Delay=2)",
        "Sliding W=20 (Delay=2)",
    ]
    raw_rows: list[dict] = []
    t3_path = TAB_DIR / "table3_drift_summary.csv"
    t3_df = pd.read_csv(t3_path) if t3_path.exists() else None

    for seed in SEEDS_MULTI:
        t0 = time.perf_counter()
        if seed == 42 and t3_df is not None:
            for mname in ["LightGBM", "XGBoost"]:
                for regime in regimes:
                    hit = t3_df[(t3_df["model"] == mname) & (t3_df["regime"] == regime)]
                    if len(hit) == 1:
                        r = hit.iloc[0]
                        raw_rows.append(
                            {
                                "row_type": "per_seed",
                                "model": mname,
                                "regime": regime,
                                "seed": seed,
                                "post_shock_pr_auc": float(r["post_shock_pr_auc"]),
                                "post_shock_f1": float(r["post_shock_f1"]),
                                "post_macro_step_pr_auc": float(r["post_macro_step_pr_auc"]),
                            }
                        )
            print("    Loaded exact seed=42 post-shock metrics from table3_drift_summary.csv")
            continue

        for mname in ["LightGBM", "XGBoost"]:
            st_tr = labeled[labeled["time_step"] <= 34]
            y_st = st_tr["label"].to_numpy()
            spw_st = float((y_st == 0).sum() / max((y_st == 1).sum(), 1))
            static_clf = make_tree_model(mname, spw_st, 200, 180, seed=seed)
            static_clf.fit(st_tr[feat_cols], y_st)

            for regime in regimes:
                ys, ps, ss = [], [], []
                for t in post_steps:
                    te = labeled[labeled["time_step"] == t]
                    if regime == "Static (1-34)":
                        prob = static_clf.predict_proba(te[feat_cols])[:, 1]
                    else:
                        tr = get_train_slice(labeled, regime, t)
                        y_tr = tr["label"].to_numpy()
                        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
                        clf = make_tree_model(mname, spw, 200, 180, seed=seed)
                        clf.fit(tr[feat_cols], y_tr)
                        prob = clf.predict_proba(te[feat_cols])[:, 1]
                    ys.append(te["label"].to_numpy())
                    ps.append(prob)
                    ss.append(np.full(len(te), t, dtype=np.int32))
                yc = np.concatenate(ys)
                pc = np.concatenate(ps)
                sc = np.concatenate(ss)
                post_step_pr = float(np.mean([average_precision_score(yc[sc == t], pc[sc == t]) for t in post_steps]))
                raw_rows.append(
                    {
                        "row_type": "per_seed",
                        "model": mname,
                        "regime": regime,
                        "seed": seed,
                        "post_shock_pr_auc": float(average_precision_score(yc, pc)),
                        "post_shock_f1": float(f1_score(yc, (pc >= 0.5).astype(int), zero_division=0)),
                        "post_macro_step_pr_auc": post_step_pr,
                    }
                )
        print(f"    Finished seed={seed} in {time.perf_counter() - t0:.1f}s")

    raw_df = pd.DataFrame(raw_rows)
    agg_rows: list[dict] = []
    for (mname, regime), grp in raw_df.groupby(["model", "regime"], sort=False):
        entry = {"row_type": "summary", "model": mname, "regime": regime, "seed": "mean_std_5seeds"}
        for col in ["post_shock_pr_auc", "post_shock_f1", "post_macro_step_pr_auc"]:
            entry[col] = float(grp[col].mean())
            entry[f"{col}_std"] = float(grp[col].std(ddof=1))
        agg_rows.append(entry)
        print(
            f"    [5-seed] {mname:8s} | {regime:22s} | "
            f"postPR={entry['post_shock_pr_auc']:.4f}±{entry['post_shock_pr_auc_std']:.4f} | "
            f"postF1={entry['post_shock_f1']:.4f}±{entry['post_shock_f1_std']:.4f} | "
            f"postMacroPR={entry['post_macro_step_pr_auc']:.4f}±{entry['post_macro_step_pr_auc_std']:.4f}"
        )

    out = pd.concat([raw_df, pd.DataFrame(agg_rows)], ignore_index=True)
    out.to_csv(TAB_DIR / "p1_multi_seed_stability.csv", index=False)
    print(f"    Saved p1_multi_seed_stability.csv ({len(out)} rows)")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", default="1,2,3,4,5", help="Comma-separated parts to run (1..5)")
    args = parser.parse_args()
    parts = {p.strip() for p in args.parts.split(",") if p.strip()}

    t_all = time.perf_counter()
    df = pd.read_parquet(PROC_PATH)
    preds = pd.read_parquet(PRED_PATH)
    feat_cols = (
        [f"local_{i}" for i in range(1, 94)]
        + [f"agg_{i}" for i in range(1, 73)]
        + [c for c in df.columns if c.startswith("g_")]
    )
    assert len(feat_cols) == 177, f"Expected 177 features, got {len(feat_cols)}"
    assert len(preds) == 16670, f"Expected 16,670 labeled test rows, got {len(preds)}"

    if "1" in parts:
        compute_equal_recall_and_calibration(preds)
    if "2" in parts:
        compute_block_and_boot5000(preds, n_boot=5000)
    if "3" in parts:
        compute_postshock_topk_and_unlabeled(df, feat_cols)
    if "4" in parts:
        compute_dynamic_shap_and_illicit_drift(df, feat_cols)
    if "5" in parts:
        compute_multi_seed_stability(df, feat_cols)
    print(f"\nSelected P1 parts ({sorted(parts)}) finished in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
