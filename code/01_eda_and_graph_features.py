"""Step 1: Exploratory Data Analysis & Leakage-Free Graph Topology Feature Engineering.

Loads the Elliptic Bitcoin Dataset (203,769 transactions, 234,355 directed edges,
49 discrete time steps), verifies data integrity, constructs 12 interpretable
within-timestep directed graph topology features (strictly zero future leakage),
exports descriptive statistics & univariate hypothesis tests, and saves the
enriched dataset to Parquet for downstream modeling.
"""

from __future__ import annotations

from pathlib import Path
import time
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"

PROC_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

TOPO_COLS = [
    "g_in_degree",
    "g_out_degree",
    "g_total_degree",
    "g_in_out_ratio",
    "g_pagerank",
    "g_pagerank_rev",
    "g_kcore",
    "g_clustering",
    "g_wcc_size_log",
    "g_pred_avg_deg",
    "g_succ_avg_deg",
    "g_2hop_nbr_count_log",
]


def load_raw_elliptic() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("[1/4] Loading raw Elliptic CSV files...")
    feat_path = RAW_DIR / "elliptic_txs_features.csv"
    cls_path = RAW_DIR / "elliptic_txs_classes.csv"
    edge_path = RAW_DIR / "elliptic_txs_edgelist.csv"

    # Raw features CSV has 167 cols (no header):
    # col0=txId, col1=time_step (1st of 94 local cols in Weber et al.), col2..94=local_1..93, col95..166=agg_1..72
    local_cols = [f"local_{i}" for i in range(1, 94)]
    agg_cols = [f"agg_{i}" for i in range(1, 73)]
    col_names = ["txId", "time_step"] + local_cols + agg_cols

    # Detect whether features CSV has a header row
    first_token = feat_path.open("r", encoding="utf-8").readline().split(",")[0].strip()
    has_header = not first_token.isdigit()
    features = pd.read_csv(
        feat_path,
        header=0 if has_header else None,
        names=None if has_header else col_names,
    )
    if has_header:
        features.columns = col_names

    classes = pd.read_csv(cls_path)
    classes.columns = ["txId", "class"]

    edges = pd.read_csv(edge_path)
    edges.columns = ["txId1", "txId2"]

    features["txId"] = features["txId"].astype(np.int64)
    features["time_step"] = features["time_step"].astype(np.int32)
    classes["txId"] = classes["txId"].astype(np.int64)
    edges["txId1"] = edges["txId1"].astype(np.int64)
    edges["txId2"] = edges["txId2"].astype(np.int64)

    # Map class strings: '1' -> 1 (illicit), '2' -> 0 (licit), 'unknown' -> -1
    class_map = {"1": 1, "2": 0, "unknown": -1}
    classes["label"] = classes["class"].astype(str).str.strip().map(class_map).fillna(-1).astype(np.int8)

    df = features.merge(classes[["txId", "label"]], on="txId", how="left")
    assert df["txId"].is_unique, "Duplicate txId detected after merging classes!"
    df["label"] = df["label"].fillna(-1).astype(np.int8)

    print(
        f"    Loaded nodes={len(df):,}, edges={len(edges):,}, "
        f"steps={df['time_step'].min()}..{df['time_step'].max()}"
    )
    print(
        f"    Labels: Illicit={(df['label'] == 1).sum():,}, "
        f"Licit={(df['label'] == 0).sum():,}, Unknown={(df['label'] == -1).sum():,}"
    )
    return df, edges, classes


def compute_within_timestep_topology(df: pd.DataFrame, edges: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    print("[2/4] Engineering 12 leakage-free within-timestep graph topology features...")
    t0 = time.perf_counter()

    tx_to_step = df.set_index("txId")["time_step"]
    edges = edges.copy()
    edges["step1"] = edges["txId1"].map(tx_to_step)
    edges["step2"] = edges["txId2"].map(tx_to_step)

    valid_edges = edges.dropna(subset=["step1", "step2"])
    same_step_mask = valid_edges["step1"] == valid_edges["step2"]
    n_cross_step = int((~same_step_mask).sum())
    within_edges = valid_edges[same_step_mask].copy()
    within_edges["step"] = within_edges["step1"].astype(np.int32)

    print(f"    Within-step edges={len(within_edges):,}, cross-step edges={n_cross_step:,}")

    edge_groups = {s: g[["txId1", "txId2"]].to_numpy() for s, g in within_edges.groupby("step")}
    node_groups = {s: g["txId"].to_numpy() for s, g in df.groupby("time_step")}

    records = []
    for step in sorted(node_groups.keys()):
        nodes = node_groups[step]
        edge_arr = edge_groups.get(step, np.empty((0, 2), dtype=np.int64))

        G = nx.DiGraph()
        G.add_nodes_from(nodes.tolist())
        if len(edge_arr) > 0:
            G.add_edges_from(edge_arr.tolist())

        U = G.to_undirected()
        U.remove_edges_from(nx.selfloop_edges(U))

        in_deg = dict(G.in_degree())
        out_deg = dict(G.out_degree())
        tot_deg = {n: in_deg[n] + out_deg[n] for n in G.nodes()}

        pr = nx.pagerank(G, alpha=0.85, max_iter=100, tol=1e-6)
        pr_rev = nx.pagerank(G.reverse(copy=False), alpha=0.85, max_iter=100, tol=1e-6)
        kcore = nx.core_number(U)
        clustering = nx.clustering(U)

        wcc_size = {}
        for comp in nx.weakly_connected_components(G):
            sz = len(comp)
            for n in comp:
                wcc_size[n] = sz

        # 1-hop predecessor/successor average degree & 2-hop distinct neighbor count
        u_adj = {n: set(U.neighbors(n)) for n in U.nodes()}

        for n in nodes.tolist():
            preds = list(G.predecessors(n))
            succs = list(G.successors(n))
            pred_avg = float(np.mean([tot_deg[p] for p in preds])) if preds else 0.0
            succ_avg = float(np.mean([tot_deg[s] for s in succs])) if succs else 0.0

            nbr1 = u_adj[n]
            if nbr1:
                nbr2 = set()
                for m in nbr1:
                    nbr2.update(u_adj[m])
                nbr2.discard(n)
                nbr2 -= nbr1
                cnt_2hop = len(nbr2)
            else:
                cnt_2hop = 0

            records.append(
                (
                    n,
                    in_deg[n],
                    out_deg[n],
                    tot_deg[n],
                    (in_deg[n] + 1.0) / (out_deg[n] + 1.0),
                    pr[n] * len(nodes),  # scale-normalized PageRank (mean = 1.0 per step)
                    pr_rev[n] * len(nodes),
                    kcore[n],
                    clustering[n],
                    np.log1p(wcc_size[n]),
                    pred_avg,
                    succ_avg,
                    np.log1p(cnt_2hop),
                )
            )

    topo_df = pd.DataFrame(records, columns=["txId"] + TOPO_COLS)
    # Downcast float64 -> float32 for memory efficiency
    for col in TOPO_COLS:
        topo_df[col] = topo_df[col].astype(np.float32)

    elapsed = time.perf_counter() - t0
    print(f"    Graph feature engineering completed in {elapsed:.2f}s")
    meta = {
        "n_nodes": int(len(df)),
        "n_edges_raw": int(len(edges)),
        "n_edges_within_step": int(len(within_edges)),
        "n_edges_cross_step": n_cross_step,
        "graph_feature_time_sec": round(elapsed, 2),
    }
    return topo_df, meta


def export_eda_tables(df: pd.DataFrame, meta: dict) -> None:
    print("[3/4] Exporting EDA & univariate statistical test tables...")

    labeled = df[df["label"] >= 0]
    train_l = labeled[labeled["time_step"] <= 34]
    test_l = labeled[labeled["time_step"] >= 35]
    pre_shock = labeled[(labeled["time_step"] >= 35) & (labeled["time_step"] <= 42)]
    post_shock = labeled[labeled["time_step"] >= 43]

    summary_rows = [
        ("Full Dataset (All Nodes)", len(df), int((df["label"] == 1).sum()), int((df["label"] == 0).sum()), int((df["label"] == -1).sum())),
        ("Train Period (Steps 1-34, All)", int((df["time_step"] <= 34).sum()), int((train_l["label"] == 1).sum()), int((train_l["label"] == 0).sum()), int(((df["time_step"] <= 34) & (df["label"] == -1)).sum())),
        ("Test Period (Steps 35-49, All)", int((df["time_step"] >= 35).sum()), int((test_l["label"] == 1).sum()), int((test_l["label"] == 0).sum()), int(((df["time_step"] >= 35) & (df["label"] == -1)).sum())),
        ("Test Pre-Shock (Steps 35-42, Labeled)", len(pre_shock), int((pre_shock["label"] == 1).sum()), int((pre_shock["label"] == 0).sum()), 0),
        ("Test Post-Shock (Steps 43-49, Labeled)", len(post_shock), int((post_shock["label"] == 1).sum()), int((post_shock["label"] == 0).sum()), 0),
    ]
    eda_df = pd.DataFrame(summary_rows, columns=["Split", "Total_Nodes", "Illicit", "Licit", "Unknown"])
    eda_df["Labeled"] = eda_df["Illicit"] + eda_df["Licit"]
    eda_df["Illicit_Rate_Among_Labeled"] = (eda_df["Illicit"] / eda_df["Labeled"]).round(4)
    eda_df["Edges_Within_Step"] = meta["n_edges_within_step"]
    eda_df["Edges_Cross_Step"] = meta["n_edges_cross_step"]
    eda_df.to_csv(TAB_DIR / "table1_eda_summary.csv", index=False)

    # Per-timestep summary
    ts_rows = []
    for step, g in df.groupby("time_step"):
        n_all = len(g)
        n_ill = int((g["label"] == 1).sum())
        n_lic = int((g["label"] == 0).sum())
        n_unk = int((g["label"] == -1).sum())
        n_lab = n_ill + n_lic
        ts_rows.append(
            {
                "time_step": int(step),
                "total_tx": n_all,
                "labeled_tx": n_lab,
                "illicit_tx": n_ill,
                "licit_tx": n_lic,
                "unknown_tx": n_unk,
                "illicit_rate_labeled": n_ill / n_lab if n_lab > 0 else np.nan,
                "mean_total_degree": float(g["g_total_degree"].mean()),
                "mean_wcc_size_log": float(g["g_wcc_size_log"].mean()),
            }
        )
    pd.DataFrame(ts_rows).to_csv(TAB_DIR / "table1b_timestep_stats.csv", index=False)

    # Univariate comparison: Illicit vs Licit across the 12 engineered graph topology features
    ill = labeled[labeled["label"] == 1]
    lic = labeled[labeled["label"] == 0]
    test_rows = []
    for col in TOPO_COLS:
        x_ill = ill[col].to_numpy(dtype=np.float64)
        x_lic = lic[col].to_numpy(dtype=np.float64)
        t_stat, t_p = stats.ttest_ind(x_ill, x_lic, equal_var=False)
        u_stat, u_p = stats.mannwhitneyu(x_ill, x_lic, alternative="two-sided")
        # Rank-biserial effect size: > 0 means higher in Illicit, < 0 means lower in Illicit
        r_rb = (2.0 * u_stat) / (len(x_ill) * len(x_lic)) - 1.0
        test_rows.append(
            {
                "feature": col,
                "illicit_mean": float(np.mean(x_ill)),
                "illicit_std": float(np.std(x_ill, ddof=1)),
                "illicit_median": float(np.median(x_ill)),
                "licit_mean": float(np.mean(x_lic)),
                "licit_std": float(np.std(x_lic, ddof=1)),
                "licit_median": float(np.median(x_lic)),
                "mean_diff": float(np.mean(x_ill) - np.mean(x_lic)),
                "welch_t": float(t_stat),
                "welch_p": float(t_p),
                "mannwhitney_p": float(u_p),
                "rank_biserial_r": float(r_rb),
            }
        )
    pd.DataFrame(test_rows).to_csv(TAB_DIR / "table1c_graph_feature_ttest.csv", index=False)


def main() -> None:
    df, edges, _ = load_raw_elliptic()
    topo_df, meta = compute_within_timestep_topology(df, edges)
    enriched = df.merge(topo_df, on="txId", how="left")
    assert enriched["txId"].is_unique, "Duplicate txId detected after merging topology features!"

    # Downcast original float64 features to float32 for fast loading
    feat_cols = [c for c in enriched.columns if c.startswith(("local_", "agg_"))]
    for c in feat_cols:
        enriched[c] = enriched[c].astype(np.float32)

    export_eda_tables(enriched, meta)

    out_path = PROC_DIR / "elliptic_enriched.parquet"
    print(f"[4/4] Saving enriched dataset ({enriched.shape}) to {out_path}...")
    enriched.to_parquet(out_path, index=False)
    print("Done.")


if __name__ == "__main__":
    main()
