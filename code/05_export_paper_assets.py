"""Step 5: Export Publication-Ready Figures (300 DPI) for Paper & Results Summary.

Generates 6 clean, high-resolution charts in outputs/figures/:
  - fig1_eda_temporal_distribution.png
  - fig2_ablation_benchmark.png
  - fig3_temporal_drift_curves.png
  - fig4_shap_explainability.png
  - fig5_shap_beeswarm.png
  - fig6_robustness_checks.png
"""

from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)
sns.set_style("whitegrid")


def plot_fig1_eda() -> None:
    ts = pd.read_csv(TAB_DIR / "table1b_timestep_stats.csv")
    tt = pd.read_csv(TAB_DIR / "table1c_graph_feature_ttest.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Transaction counts & illicit rate over 49 steps
    ax1.bar(ts["time_step"], ts["licit_tx"], color="#4C78A8", alpha=0.75, label="Licit (Labeled)")
    ax1.bar(
        ts["time_step"],
        ts["illicit_tx"],
        bottom=ts["licit_tx"],
        color="#E45756",
        alpha=0.9,
        label="Illicit (Labeled)",
    )
    ax1.axvline(34.5, color="#222222", linestyle="--", linewidth=1.3, label="Train/Test Split (t=34|35)")
    ax1.axvline(43, color="#B22222", linestyle=":", linewidth=1.6, label="Darknet Shutdown Shock (t=43)")
    ax1.set_xlabel("Discrete Time Step (approx. 2 weeks per step)")
    ax1.set_ylabel("Labeled Transactions per Step")
    ax1.set_title("(a) Temporal Distribution of Labeled Transactions & Illicit Rate")

    ax1b = ax1.twinx()
    ax1b.plot(
        ts["time_step"],
        ts["illicit_rate_labeled"] * 100.0,
        color="#F58518",
        marker="o",
        markersize=3.2,
        linewidth=1.6,
        label="Illicit Share (%)",
    )
    ax1b.set_ylabel("Illicit Share Among Labeled (%)", color="#D96B00")
    ax1b.tick_params(axis="y", colors="#D96B00")
    ax1b.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=8.2)

    # Panel B: Rank-biserial effect size of 12 graph topology features (Illicit vs Licit)
    tt_sorted = tt.sort_values("rank_biserial_r")
    colors = ["#E45756" if v > 0 else "#4C78A8" for v in tt_sorted["rank_biserial_r"]]
    ax2.barh(tt_sorted["feature"], tt_sorted["rank_biserial_r"], color=colors, alpha=0.88)
    ax2.axvline(0, color="#333333", linewidth=1.0)
    ax2.set_xlabel("Rank-Biserial Effect Size (r: >0 higher in Illicit)")
    ax2.set_title("(b) Univariate Topology Separation (Illicit vs. Licit)")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_eda_temporal_distribution.png")
    plt.close(fig)


def plot_fig2_ablation() -> None:
    df = pd.read_csv(TAB_DIR / "table2_ablation_benchmark.csv")
    models = ["LogisticRegression", "RandomForest", "LightGBM", "XGBoost", "CatBoost"]
    fsets = ["LF (93)", "LF+Topo (105)", "AF (165)", "AF+Topo (177)"]
    palette = ["#9ECAE1", "#6BAED6", "#3182BD", "#08519C"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(models))
    w = 0.19

    for idx, (ax, metric, ylabel, title) in enumerate(
        [
            (ax1, "pr_auc", "PR-AUC (Average Precision)", "(a) Out-of-Sample PR-AUC (Steps 35-49)"),
            (ax2, "f1_05", "Illicit F1 (thr = 0.5)", "(b) Out-of-Sample Illicit F1 (thr=0.5)"),
        ]
    ):
        for j, fs in enumerate(fsets):
            sub = df[df["feature_set"] == fs].set_index("model").loc[models]
            vals = sub[metric].to_numpy()
            bars = ax.bar(x + (j - 1.5) * w, vals, width=w, label=fs, color=palette[j], edgecolor="white")
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.01,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(["LogReg", "RF", "LightGBM", "XGBoost", "CatBoost"])
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if idx == 0:
            ax.legend(title="Feature Set", loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ablation_benchmark.png")
    plt.close(fig)


def plot_fig3_drift() -> None:
    step_df = pd.read_csv(TAB_DIR / "table3b_per_step_metrics.csv")
    summ_df = pd.read_csv(TAB_DIR / "table3_drift_summary.csv")

    # Use LightGBM (evaluated across all 7 updating & delay regimes)
    best_model = "LightGBM"
    sub = step_df[step_df["model"] == best_model]

    regimes_plot = [
        ("Static (1-34)", "#444444", "--", "o"),
        ("Expanding", "#1F77B4", "-", "s"),
        ("Sliding W=20", "#D62728", "-", "*"),
        ("Sliding W=10", "#9467BD", "-", "^"),
        ("Sliding W=5", "#2CA02C", "-", "D"),
        ("Sliding W=10 (Delay=2)", "#FF7F0E", "-.", "v"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for reg, col, ls, mk in regimes_plot:
        d = sub[sub["regime"] == reg].sort_values("time_step")
        ax1.plot(d["time_step"], d["pr_auc"], label=reg, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.7)
        ax2.plot(d["time_step"], d["recall"], label=reg, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.7)

    for ax, ylabel, title in [
        (ax1, "Per-Step PR-AUC", f"(a) Temporal Drift in PR-AUC ({best_model}, AF+Topo)"),
        (ax2, "Per-Step Illicit Recall", f"(b) Temporal Drift in Illicit Recall ({best_model}, AF+Topo)"),
    ]:
        ax.axvspan(42.5, 49.5, color="#FFCCCC", alpha=0.25, label="Post-Shock (t>=43)")
        ax.axvline(43, color="#B22222", linestyle=":", linewidth=1.6)
        ax.set_xlabel("Out-of-Sample Time Step")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(35, 50))
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(title)

    ax1.legend(loc="lower left", frameon=True, fontsize=8.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_temporal_drift_curves.png")
    plt.close(fig)


def plot_fig4_shap_explainability() -> None:
    glob = pd.read_csv(TAB_DIR / "table4_shap_global.csv")
    grp = pd.read_csv(TAB_DIR / "table4b_shap_group_and_drift.csv")

    group_colors = {
        "Local (93)": "#4C78A8",
        "1-hop Agg (72)": "#72B7B2",
        "Graph Topology (12)": "#E45756",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Top 15 features by mean |SHAP|
    top15 = glob.head(15).iloc[::-1]
    c_list = [group_colors.get(g, "#888888") for g in top15["group"]]
    ax1.barh(top15["feature"], top15["lgb_mean_abs_shap"], color=c_list, alpha=0.9)
    ax1.set_xlabel("Mean |SHAP Value| (Log-Odds Impact, LightGBM)")
    ax1.set_title("(a) Top-15 Global Feature Attributions (AF+Topo)")

    # Manual legend for feature groups
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=col, label=lbl) for lbl, col in group_colors.items()]
    ax1.legend(handles=handles, title="Feature Group", loc="lower right", frameon=True)

    # Panel B: Pre-shock vs Post-shock attribution share by feature group + engineered topology detail
    topo_sub = glob[glob["group"] == "Graph Topology (12)"].sort_values("lgb_mean_abs_shap", ascending=True)
    y_pos = np.arange(len(topo_sub))
    h = 0.36
    ax2.barh(y_pos - h / 2, topo_sub["pre_shock_share_pct"], height=h, color="#4C78A8", alpha=0.85, label="Pre-Shock (t=35-42)")
    ax2.barh(y_pos + h / 2, topo_sub["post_shock_share_pct"], height=h, color="#E45756", alpha=0.85, label="Post-Shock (t=43-49)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(topo_sub["feature"])
    ax2.set_xlabel("Share of Total |SHAP| Attribution (%)")
    ax2.set_title("(b) Engineered Graph Topology Attribution: Pre vs. Post Shock")
    ax2.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_shap_explainability.png")
    plt.close(fig)


def plot_fig5_shap_beeswarm() -> None:
    bundle = np.load(ROOT / "data" / "processed" / "shap_test_bundle.npz", allow_pickle=True)
    sv = bundle["shap_values"]
    X = bundle["X_values"]
    fnames = bundle["feature_names"].tolist()

    # Plot top 15 features overall, ensuring we also inspect topology directionality cleanly
    mean_abs = np.mean(np.abs(sv), axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:15]
    top_idx = top_idx[::-1]  # bottom-to-top for horizontal scatter

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    rng = np.random.default_rng(42)

    for row_i, fi in enumerate(top_idx):
        s_vals = sv[:, fi]
        x_vals = X[:, fi]
        # Percentile-clip feature values for clean colormap contrast
        lo, hi = np.percentile(x_vals, [2, 98])
        norm_x = np.clip((x_vals - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        jitter = rng.normal(0.0, 0.14, size=len(s_vals))
        sc = ax.scatter(
            s_vals,
            np.full(len(s_vals), row_i) + jitter,
            c=norm_x,
            cmap="coolwarm",
            s=6,
            alpha=0.45,
            rasterized=True,
        )

    ax.axvline(0, color="#333333", linewidth=1.0, linestyle="--")
    ax.set_yticks(range(len(top_idx)))
    ax.set_yticklabels([fnames[i] for i in top_idx])
    ax.set_xlabel("SHAP Value (Impact on Illicit Log-Odds)")
    ax.set_title("SHAP Summary Beeswarm Plot (Top-15 Features, Test Set)")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Normalized Feature Value (Low → High)")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_shap_beeswarm.png")
    plt.close(fig)


def plot_fig6_robustness() -> None:
    rob = pd.read_csv(TAB_DIR / "table5_robustness.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    # Panel A: Temporal split sensitivity (LightGBM)
    sub_a = rob[(rob["check_type"] == "Temporal Split") & (rob["model"] == "LightGBM")]
    splits = sub_a["setting"].unique().tolist()
    short_labels = ["30/19", "34/15\n(Base)", "38/11", "31/5/13\n(Pareja)"]
    x = np.arange(len(splits))
    w = 0.25
    for j, (fs, col) in enumerate([("LF (93)", "#9ECAE1"), ("AF (165)", "#3182BD"), ("AF+Topo (177)", "#08519C")]):
        vals = [sub_a[(sub_a["setting"] == sp) & (sub_a["feature_set"] == fs)]["pr_auc"].values[0] for sp in splits]
        axes[0].bar(x + (j - 1) * w, vals, width=w, label=fs, color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("PR-AUC")
    axes[0].set_title("(a) Split-Point Robustness (LightGBM)")
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel B: Class weight sensitivity (LightGBM & XGBoost)
    sub_b = rob[rob["check_type"] == "Class Weight"].copy()
    sub_b["mult"] = sub_b["setting"].str.extract(r"x\s*([0-9.]+)").astype(float)
    for mname, col, mk in [("LightGBM", "#1F77B4", "o"), ("XGBoost", "#E45756", "s")]:
        d = sub_b[sub_b["model"] == mname].sort_values("mult")
        axes[1].plot(d["mult"], d["pr_auc"], label=f"{mname} PR-AUC", color=col, marker=mk, linewidth=1.8)
        axes[1].plot(d["mult"], d["f1"], label=f"{mname} F1", color=col, marker=mk, linestyle="--", linewidth=1.4)
    axes[1].set_xscale("log")
    axes[1].set_xticks([0.25, 0.5, 1.0, 2.0, 5.0])
    axes[1].set_xticklabels(["0.25x", "0.5x", "1x", "2x", "5x"])
    axes[1].minorticks_off()
    axes[1].set_xlabel("scale_pos_weight Multiplier (log scale)")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("(b) Imbalance-Weight Sensitivity")
    axes[1].legend(loc="lower left", fontsize=8)

    # Panel C: Hub trimming robustness (LightGBM)
    sub_c = rob[(rob["check_type"] == "Hub Trimming") & (rob["model"] == "LightGBM")]
    trims = sub_c["setting"].unique().tolist()
    trim_short = ["Drop Top 1%\nHubs", "Drop Top 5%\nHubs"]
    x3 = np.arange(len(trims))
    for j, (fs, col) in enumerate([("LF (93)", "#9ECAE1"), ("AF (165)", "#3182BD"), ("AF+Topo (177)", "#08519C")]):
        vals = [sub_c[(sub_c["setting"] == trm) & (sub_c["feature_set"] == fs)]["pr_auc"].values[0] for trm in trims]
        axes[2].bar(x3 + (j - 1) * w, vals, width=w, label=fs, color=col)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(trim_short)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_ylabel("PR-AUC")
    axes[2].set_title("(c) Extreme-Degree Hub Trimming (LightGBM)")
    axes[2].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_robustness_checks.png")
    plt.close(fig)


def main() -> None:
    plot_fig1_eda()
    plot_fig2_ablation()
    plot_fig3_drift()
    plot_fig4_shap_explainability()
    plot_fig5_shap_beeswarm()
    plot_fig6_robustness()
    print(f"Exported 6 publication-ready figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
