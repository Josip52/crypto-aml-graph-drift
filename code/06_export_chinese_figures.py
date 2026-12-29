"""Step 6: Publication-Grade Chinese Manuscript Figures (Nature Double-Column Style).

Redraws all 4 manuscript figures at 180 mm double-column physical width using a
unified, restrained Nature-family palette, editable vector PDF/SVG exports,
600 DPI PNG exports for Word embedding, and render-time multi-panel alignment
verification:
  - fig1_zh_样本时间分布与图拓扑差异.{pdf,svg,png}
  - fig2_zh_模型对比与特征消融.{pdf,svg,png}
  - fig3_zh_跨期漂移与动态更新曲线.{pdf,svg,png}
  - fig4_zh_SHAP特征归因与冲击对比.{pdf,svg,png}
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd

from audit_panel_alignment import require_matplotlib_panel_alignment
from figure_safety import apply_journal_suptitle_spacing

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures_zh"
QA_DIR = FIG_DIR / "qa"
FIG_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)

# ── Mandatory editable vector font & Nature-style rcParams ────────────────────
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.0,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.titlepad": 4.0,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.4,
        "legend.frameon": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

# Unified restrained Nature-family palette (colorblind- & grayscale-safe)
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_mid": "#3775BA",
    "blue_soft": "#9AC0E2",
    "red_strong": "#B64342",
    "red_tint": "#F6CFCB",
    "teal": "#2E8B94",
    "amber": "#C97A16",
    "neutral_dark": "#4D4D4D",
    "neutral_mid": "#767676",
    "neutral_light": "#D9D9D9",
    "grid": "#E5E7EB",
}

MM_TO_IN = 1.0 / 25.4
DOUBLE_COL_W = 180.0 * MM_TO_IN  # 180 mm Nature double-column width

TOPO_ZH_MAP = {
    "g_in_degree": "节点入度",
    "g_out_degree": "节点出度",
    "g_total_degree": "节点总度",
    "g_in_out_ratio": "出入度比值",
    "g_pagerank": "前向 PageRank",
    "g_pagerank_rev": "反向 PageRank",
    "g_kcore": "k-核中心度",
    "g_clustering": "局部聚集系数",
    "g_wcc_size_log": "弱连通分量规模(对数)",
    "g_pred_avg_deg": "上游前驱平均度",
    "g_succ_avg_deg": "下游后继平均度",
    "g_2hop_nbr_count_log": "2跳邻域节点数(对数)",
}


def feature_to_zh(name: str) -> str:
    if name in TOPO_ZH_MAP:
        return TOPO_ZH_MAP[name]
    if name.startswith("local_"):
        return f"局部特征_{name.split('_', 1)[1]}"
    if name.startswith("agg_"):
        return f"1跳聚合_{name.split('_', 1)[1]}"
    return name


def add_panel_label(ax, label: str, x_offset_pt: float = -22.0, y_offset_pt: float = 5.0) -> None:
    """Place bold lowercase panel label at a fixed physical offset from axes top-left."""
    offset = ScaledTranslation(x_offset_pt / 72.0, y_offset_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0,
        1.0,
        label,
        transform=ax.transAxes + offset,
        fontsize=9.0,
        fontweight="bold",
        color="#111111",
        ha="left",
        va="bottom",
    )


def style_subtle_grid(ax, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color=PALETTE["grid"], linewidth=0.5, linestyle="-")


def export_pub_figure(
    fig,
    stem: str,
    exclude_axes: list | None = None,
    exemptions: list[dict] | None = None,
) -> None:
    """Run alignment gate and export editable PDF, SVG, and 600 DPI PNG."""
    apply_journal_suptitle_spacing(fig)
    require_matplotlib_panel_alignment(
        fig,
        exclude_axes=exclude_axes or [],
        exemptions=exemptions or [],
        json_out=str(QA_DIR / f"{stem}.alignment.json"),
        overlay_svg=str(QA_DIR / f"{stem}.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    out_base = FIG_DIR / stem
    fig.savefig(f"{out_base}.pdf")
    fig.savefig(f"{out_base}.svg")
    fig.savefig(f"{out_base}.png", dpi=600)
    fig.savefig(f"{out_base}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def plot_fig1_zh() -> None:
    """Fig 3-1: Temporal labeled distribution & 12-dim topological univariate shifts."""
    ts = pd.read_csv(TAB_DIR / "table1b_timestep_stats.csv")
    tt = pd.read_csv(TAB_DIR / "table1c_graph_feature_ttest.csv")

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(180 / 25.4, 74 / 25.4),
        gridspec_kw={"width_ratios": [1.32, 1.0]},
        layout="constrained",
    )

    # Panel a: Temporal distribution & illicit ratio
    ax1.axvspan(42.5, 49.6, color=PALETTE["red_tint"], alpha=0.35, zorder=0)
    ax1.bar(
        ts["time_step"],
        ts["licit_tx"],
        width=0.76,
        color=PALETTE["blue_soft"],
        edgecolor="none",
        label="合法交易（已标注）",
        zorder=2,
    )
    ax1.bar(
        ts["time_step"],
        ts["illicit_tx"],
        width=0.76,
        bottom=ts["licit_tx"],
        color=PALETTE["red_strong"],
        edgecolor="none",
        label="非法交易（已标注）",
        zorder=3,
    )
    ax1.axvline(34.5, color=PALETTE["neutral_dark"], linestyle="--", linewidth=0.95, zorder=4)
    ax1.axvline(43.0, color=PALETTE["red_strong"], linestyle=":", linewidth=1.15, zorder=4)

    ax1.set_xlim(0.2, 49.8)
    ax1.set_xticks([1, 10, 20, 30, 34, 43, 49])
    ax1.set_ylim(0, 2650)
    ax1.set_yticks([0, 500, 1000, 1500, 2000, 2500])
    ax1.set_xlabel("离散时间步（每期约两周）")
    ax1.set_ylabel("每期已标注交易笔数")
    ax1.set_title("已标注交易量与非法占比跨期分布")
    add_panel_label(ax1, "a", x_offset_pt=-28.0, y_offset_pt=4.0)

    # Clean non-overlapping phase annotations in upper headroom
    ax1.text(17.0, 2480, "训练期（1–34期）", ha="center", va="top", fontsize=6.2, color=PALETTE["neutral_dark"])
    ax1.text(38.7, 2480, "冲击前", ha="center", va="top", fontsize=6.2, color=PALETTE["neutral_dark"])
    ax1.text(46.2, 2480, "冲击后", ha="center", va="top", fontsize=6.2, color=PALETTE["red_strong"], fontweight="bold")

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["right"].set_visible(True)
    ax1b.spines["right"].set_color(PALETTE["amber"])
    ax1b.spines["right"].set_linewidth(0.8)
    ax1b.plot(
        ts["time_step"],
        ts["illicit_rate_labeled"] * 100.0,
        color=PALETTE["amber"],
        marker="o",
        markersize=2.1,
        linewidth=1.05,
        label="已标注非法占比（%）",
        zorder=5,
    )
    ax1b.set_ylim(0, 44)
    ax1b.set_yticks([0, 10, 20, 30, 40])
    ax1b.set_ylabel("非法交易占比（%）", color=PALETTE["amber"])
    ax1b.tick_params(axis="y", colors=PALETTE["amber"])

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.22),
        ncol=3,
        columnspacing=1.0,
        handlelength=1.4,
    )

    # Panel b: 12-dim topological rank-biserial effect size r
    tt_sorted = tt.sort_values("rank_biserial_r").copy()
    tt_sorted["feature_zh"] = tt_sorted["feature"].map(feature_to_zh)
    colors = [PALETTE["red_strong"] if v > 0 else PALETTE["blue_main"] for v in tt_sorted["rank_biserial_r"]]
    y_pos = np.arange(len(tt_sorted))
    ax2.barh(y_pos, tt_sorted["rank_biserial_r"], height=0.68, color=colors, edgecolor="none", zorder=3)
    ax2.axvline(0.0, color=PALETTE["neutral_dark"], linewidth=0.85, zorder=4)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(tt_sorted["feature_zh"])
    ax2.set_xlim(-0.34, 0.12)
    ax2.set_xticks([-0.3, -0.2, -0.1, 0.0, 0.1])
    ax2.set_xlabel("秩双列效应量 r（>0 表示非法交易更高）")
    ax2.set_title("12 维显式图拓扑单变量差异（非法 vs. 合法）")
    add_panel_label(ax2, "b", x_offset_pt=-28.0, y_offset_pt=4.0)

    legend_b = [
        Patch(facecolor=PALETTE["red_strong"], label="非法交易更高"),
        Patch(facecolor=PALETTE["blue_main"], label="非法交易更低"),
    ]
    ax2.legend(
        handles=legend_b,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.22),
        ncol=2,
        columnspacing=1.2,
        handlelength=1.2,
    )

    export_pub_figure(fig, "fig1_zh_样本时间分布与图拓扑差异", exclude_axes=[ax1b])


def plot_fig2_zh() -> None:
    """Fig 4-1: Multi-model ablation benchmark (PR-AUC & Illicit F1 at thr=0.5)."""
    df = pd.read_csv(TAB_DIR / "table2_ablation_benchmark.csv")
    models = ["LogisticRegression", "RandomForest", "LightGBM", "XGBoost"]
    model_labels = ["逻辑回归", "随机森林", "LightGBM", "XGBoost"]
    fsets = [
        ("LF (93)", "仅局部特征（93维）", PALETTE["blue_soft"]),
        ("AF (165)", "局部+1跳聚合（165维）", PALETTE["blue_mid"]),
        ("AF+Topo (177)", "全量+显式拓扑（177维）", PALETTE["blue_main"]),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(180 / 25.4, 70 / 25.4),
        layout="constrained",
    )
    x = np.arange(len(models))
    w = 0.28

    panels = [
        (ax1, "a", "pr_auc", "精确率-召回率曲线下面积（PR-AUC）", "样本外测试集 PR-AUC（第 35–49 期）"),
        (ax2, "b", "f1_05", "非法类 F1 值（阈值 = 0.5）", "样本外测试集非法类 F1（第 35–49 期）"),
    ]
    for ax, plabel, metric, ylabel, title in panels:
        for j, (fs_raw, fs_zh, col) in enumerate(fsets):
            sub = df[df["feature_set"] == fs_raw].set_index("model").loc[models]
            vals = sub[metric].to_numpy()
            bars = ax.bar(
                x + (j - 1) * w,
                vals,
                width=w * 0.84,
                label=fs_zh,
                color=col,
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.015,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=4.8,
                    color="#222222",
                    zorder=4,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(model_labels)
        ax.set_ylim(0.0, 0.98)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        add_panel_label(ax, plabel, x_offset_pt=-26.0, y_offset_pt=4.0)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=3,
        columnspacing=1.6,
        handlelength=1.4,
        fontsize=6.8,
    )

    export_pub_figure(fig, "fig2_zh_模型对比与特征消融")


def plot_fig3_zh() -> None:
    """Fig 4-2: LightGBM temporal drift & rolling update trajectories (including pure Delay=2)."""
    step_df = pd.read_csv(TAB_DIR / "table3b_per_step_metrics.csv")
    sub = step_df[step_df["model"] == "LightGBM"]

    regimes_plot = [
        ("Static (1-34)", "静态历史模型（1–34期）", PALETTE["neutral_dark"], "--", "o", 1.15, 3.0, 3),
        ("Expanding", "扩展窗口（Expanding）", PALETTE["blue_mid"], "-", "s", 1.25, 3.0, 4),
        ("Sliding W=20", "20期滑动窗口（Sliding W=20）", PALETTE["red_strong"], "-", "D", 1.65, 3.3, 6),
        ("Expanding (Delay=2)", "扩展窗口延迟2期（Delay=2）", PALETTE["teal"], ":", "^", 1.2, 3.2, 4),
        ("Sliding W=20 (Delay=2)", "20期滑动延迟2期（Delay=2）", PALETTE["amber"], "-.", "v", 1.2, 3.2, 5),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(180 / 25.4, 74 / 25.4),
        layout="constrained",
    )

    for reg_raw, reg_zh, col, ls, mk, lw, ms, z in regimes_plot:
        d = sub[sub["regime"] == reg_raw].sort_values("time_step")
        ax1.plot(
            d["time_step"],
            d["pr_auc"],
            label=reg_zh,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=ms,
            linewidth=lw,
            zorder=z,
        )
        ax2.plot(
            d["time_step"],
            d["recall"],
            label=reg_zh,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=ms,
            linewidth=lw,
            zorder=z,
        )

    for ax, plabel, ylabel, title in [
        (ax1, "a", "逐期 PR-AUC", "LightGBM 逐期 PR-AUC 漂移与修复轨迹"),
        (ax2, "b", "逐期非法交易召回率（Recall）", "LightGBM 逐期非法交易召回率变化"),
    ]:
        style_subtle_grid(ax, axis="y")
        ax.axvspan(42.5, 49.5, color=PALETTE["red_tint"], alpha=0.32, zorder=0)
        ax.axvline(43.0, color=PALETTE["red_strong"], linestyle=":", linewidth=1.1, zorder=2)
        ax.text(
            46.3,
            1.055,
            "冲击后（43–49期）",
            ha="center",
            va="top",
            fontsize=6.0,
            color=PALETTE["red_strong"],
            fontweight="bold",
        )
        ax.set_xlabel("样本外测试时间步")
        ax.set_ylabel(ylabel)
        ax.set_xlim(34.5, 49.5)
        ax.set_xticks([35, 37, 39, 41, 43, 45, 47, 49])
        ax.set_ylim(-0.03, 1.09)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title)
        add_panel_label(ax, plabel, x_offset_pt=-26.0, y_offset_pt=4.0)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=3,
        columnspacing=1.2,
        handlelength=1.9,
        fontsize=6.4,
    )

    export_pub_figure(fig, "fig3_zh_跨期漂移与动态更新曲线")


def plot_fig4_zh() -> None:
    """Fig 4-3: Global Top-15 SHAP importance & 12-dim explicit topology shock drift."""
    glob = pd.read_csv(TAB_DIR / "table4_shap_global.csv")

    group_colors = {
        "Local (93)": (PALETTE["blue_mid"], "局部交易特征（93维）"),
        "1-hop Agg (72)": (PALETTE["teal"], "1跳邻域聚合（72维）"),
        "Graph Topology (12)": (PALETTE["red_strong"], "显式图拓扑（12维）"),
    }

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(180 / 25.4, 80 / 25.4),
        gridspec_kw={"width_ratios": [1.14, 1.0]},
        layout="constrained",
    )

    # Panel a: Top-15 global feature |SHAP|
    top15 = glob.head(15).iloc[::-1].copy()
    top15["feature_zh"] = top15["feature"].map(feature_to_zh)
    c_list = [group_colors.get(g, (PALETTE["neutral_mid"], g))[0] for g in top15["group"]]
    y1 = np.arange(len(top15))
    ax1.barh(y1, top15["lgb_mean_abs_shap"], height=0.68, color=c_list, edgecolor="none", zorder=3)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(top15["feature_zh"])
    ax1.set_xlim(0.0, 0.98)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax1.set_xlabel("平均 |SHAP| 值（对数几率贡献，LightGBM）")
    ax1.set_title("全局前 15 位特征 SHAP 归因排序")
    add_panel_label(ax1, "a", x_offset_pt=-32.0, y_offset_pt=4.0)

    handles_a = [Patch(facecolor=col, label=lbl) for col, lbl in group_colors.values()]
    ax1.legend(
        handles=handles_a,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.19),
        ncol=2,
        columnspacing=0.9,
        handlelength=1.1,
        fontsize=6.1,
    )

    # Panel b: 12-dim explicit topology pre- vs. post-shock share
    topo_sub = glob[glob["group"] == "Graph Topology (12)"].sort_values("lgb_mean_abs_shap", ascending=True).copy()
    topo_sub["feature_zh"] = topo_sub["feature"].map(feature_to_zh)
    y2 = np.arange(len(topo_sub))
    h = 0.36
    ax2.barh(
        y2 - h / 2.0,
        topo_sub["pre_shock_share_pct"],
        height=h,
        color=PALETTE["blue_mid"],
        edgecolor="none",
        label="冲击前（第 35–42 期）",
        zorder=3,
    )
    ax2.barh(
        y2 + h / 2.0,
        topo_sub["post_shock_share_pct"],
        height=h,
        color=PALETTE["red_strong"],
        edgecolor="none",
        label="冲击后（第 43–49 期）",
        zorder=3,
    )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(topo_sub["feature_zh"])
    ax2.set_xlim(0.0, 1.32)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax2.set_xlabel("占总 |SHAP| 归因比例（%）")
    ax2.set_title("12 维显式图拓扑冲击前后归因变化")
    add_panel_label(ax2, "b", x_offset_pt=-32.0, y_offset_pt=4.0)

    # Non-overlapping callout on top bar (反向 PageRank +45.2%)
    top_post = float(topo_sub.iloc[-1]["post_shock_share_pct"])
    top_pre = float(topo_sub.iloc[-1]["pre_shock_share_pct"])
    rel_jump = (top_post - top_pre) / top_pre * 100.0
    ax2.text(
        top_post + 0.03,
        y2[-1] + h / 2.0,
        f"+{rel_jump:.1f}%",
        ha="left",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=PALETTE["red_strong"],
    )
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.19),
        ncol=2,
        columnspacing=0.9,
        handlelength=1.1,
        fontsize=6.1,
    )

    export_pub_figure(fig, "fig4_zh_SHAP特征归因与冲击对比")


def main() -> None:
    plot_fig1_zh()
    plot_fig2_zh()
    plot_fig3_zh()
    plot_fig4_zh()
    print(f"已按 Nature 双栏规范导出 4 张中文图表（PDF/SVG/600 DPI PNG）及对齐审计至: {FIG_DIR}")


if __name__ == "__main__":
    main()
