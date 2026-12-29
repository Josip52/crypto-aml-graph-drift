# 交易图谱、动态迭代与加密资产反洗钱识别——基于概念漂移与可解释机器学习的证据

> 本仓库为论文《交易图谱、动态迭代与加密资产反洗钱识别——基于概念漂移与可解释机器学习的证据》的完整公开复现代码、实证图表、数据来源说明与论文稿件。

## 1. 论文稿件与核心结论

- **Markdown 正文**：[`research—paper/manuscript_zh.md`](research—paper/manuscript_zh.md)
- **Word 排版稿**：[`research—paper/manuscript_zh.docx`](research—paper/manuscript_zh.docx)
- **PDF 成稿**：[`research—paper/manuscript_zh.pdf`](research—paper/manuscript_zh.pdf)

**研究核心发现**：
1. **图谱结构增量**：相较单笔局部特征（93 维），引入 1 跳邻域聚合与无跨期泄露的 12 维时间步内显式图拓扑特征（共 177 维）后，逻辑回归、随机森林、LightGBM 与 XGBoost 四类模型的样本外 PR-AUC 均显著提升（5,000 次配对 Bootstrap $p < 0.001$，15 期聚类分块检验稳健）；在等召回率（70%–75%）下 LightGBM 较逻辑回归减少 68.6%–76.4% 预警量，且 12 维显式拓扑使全部五类模型（含 CatBoost）的 Brier 概率校准分数严格下降。
2. **跨期概念漂移与标签延迟**：第 43 时间步暗网市场关闭冲击后，静态离线模型 PR-AUC 骤降至 0.0431–0.0498；等预警预算（Top-100）下扩展重训随机森林捕获 69 笔（PR-AUC 0.5500），摆脱了默认 0.5 阈值截断（F1 = 0.0452），而 LightGBM 20 期滑动窗口仍以 84 笔捕获与 0.6881 的 PR-AUC（5 种子 `0.6644 ± 0.0236`；400 树达 0.7380）保持领先，并将冲击后未标注预警率压低至 2.56%–4.13%；2 期纯标签延迟令 `Sliding W=20` 冲击后 PR-AUC 下降 60.4%（扩展窗口下降 68.9%–71.8%）。
3. **静动态 TreeSHAP 归因与拓扑漂移**：静态模型图结构特征贡献 34.89%–36.76% 的总 `|SHAP|` 权重，冲击后非法子集 10/12 项拓扑发生显著漂移（反向 PageRank +38.6%、下游后继平均度 +306.2%，BH-FDR $q < 0.01$）；动态 `LightGBM Sliding W=20` 将非法子集图结构 `|SHAP|` 占比由 19.89% 提至 42.51%，并将漏检个案 `txId=32054179` 的反向 PageRank 负向惩罚削减 93.9%。

## 2. 数据来源（仅说明来源，不托管原始大文件）

- **官方数据集**：**Elliptic Bitcoin Dataset**（由 Elliptic 与 MIT-IBM Watson AI Lab 联合发布）
- **获取地址**：https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
- **原始文献**：Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*. KDD '19 Workshop on Anomaly Detection in Finance. arXiv:1908.02591.
- **数据规模**：203,769 笔真实比特币交易、234,355 条时间步内有向资金边、49 个离散时间步。
- **说明**：因原始特征表 `elliptic_txs_features.csv`（657.73 MB）超出 GitHub 单文件大小限制，本仓库仅提供数据来源说明（见 [`data/README.md`](data/README.md)）及自动下载脚本 [`code/00_download_elliptic.py`](code/00_download_elliptic.py)。

## 3. 仓库目录结构

```text
.
├── code/                      # 00–08 全流程实证、P1 补充检验、制图与论文排版脚本（全局 SEED = 42）
├── data/
│   └── README.md              # Elliptic 官方数据来源、字段说明与一键下载指引
├── outputs/
│   ├── tables/                # 自动导出的全部 16 张 CSV 实证结果表（含 5 张 p1_* 补充检验表）
│   ├── figures_zh/            # 论文正文使用的 4 张中文高清图（PNG/PDF/SVG/TIFF）及质检报告
│   └── figures/               # 英文过程诊断与 SHAP 蜂群图
├── research—paper/            # 论文成稿（Markdown / Word / PDF）、分节草稿、证据卡与审校记录
├── requirements.txt           # Python 核心依赖清单
└── README.md
```

## 4. 运行环境与一键复现

实证代码已在纯 CPU 环境（Python `3.13.9`）验证通过，主要依赖版本包括 `numpy 2.5.5`、`pandas 3.1.2`、`scipy 1.18.1`、`scikit-learn 1.9.1`、`networkx 3.7`、`lightgbm 4.7.0`、`xgboost 3.4.1`、`catboost 1.2.10`、`shap 0.54.1`、`matplotlib 3.11.2`。

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 自动下载并解压 Elliptic 原始数据至 data/raw/
python code/00_download_elliptic.py

# 3. 运行全流程复现（支持 --clean 清零重跑、--download 自动下载、--skip-export 跳过 Word/PDF 导出）
python code/00_master.py
```

### 脚本与正文表图映射

| 顺序 | 脚本路径 | 核心任务 | 对应输出与正文表图 |
| :---: | :--- | :--- | :--- |
| 0 | `code/00_download_elliptic.py` | 下载并解压 Elliptic 官方原始 CSV | `data/raw/*.csv` |
| 1 | `code/01_eda_and_graph_features.py` | 跨期边为 0 与主键唯一性校验、12 维显式图拓扑构造及单变量检验 | `table1_eda_summary.csv`、`table1b_timestep_stats.csv`、`table1c_graph_feature_ttest.csv`（**表 3-1、表 3-3**） |
| 2 | `code/02_train_ablation_models.py` | 特征消融（93/105/165/177 维）、防泄露验证寻优阈值与 1,000 次配对 Bootstrap 检验 | `table2_ablation_benchmark.csv`、`table2b_ablation_delta_ci.csv`（**表 4-1**） |
| 3 | `code/03_temporal_drift_analysis.py` | 跨期静态 / 扩展 / 滑动窗口 / 3 组 2 期纯延迟滚动更新评估（含 `Sliding W=20 (Delay=2)`） | `table3_drift_summary.csv`、`table3b_per_step_metrics.csv`（**表 4-2**） |
| 4 | `code/04_shap_and_robustness.py` | 全量测试集 TreeSHAP 归因与冲击漂移分解、多时间切分 / 权重 / 去枢纽稳健性检验 | `table4_shap_global.csv`、`table4b_shap_group_and_drift.csv`、`table4c_case_attributions.csv`、`table5_robustness.csv`（**表 4-3、表 4-4**） |
| 5 | `code/08_p1_supplementary_experiments.py` | 等召回率与 Brier/Log-Loss 校准、5,000 次与时间步分块 Bootstrap、Top-K 与未标注预警、动态 W=20 TreeSHAP 与 FDR 漂移、5 种子稳定性 | `p1_equal_recall_and_calibration.csv`、`p1_block_and_boot5000_inference.csv`、`p1_postshock_topk_and_unlabeled.csv`、`p1_dynamic_shap_and_illicit_drift.csv`、`p1_multi_seed_stability.csv`（**附录 C 表 C-1 至 C-4**） |
| 6 | `code/06_export_chinese_figures.py` | 按期刊双栏规范导出 4 张中文高清图及对齐 / 碰撞质检报告 | `outputs/figures_zh/fig1_zh`–`fig4_zh`（**图 3-1、图 4-1 至图 4-3**） |
| 7 | `code/07_export_manuscript_docx_pdf.py` | 将 Markdown 稿件与图表自动排版为三线表 Word 并导出 PDF | `research—paper/manuscript_zh.docx`、`manuscript_zh.pdf` |

> 注：完整代码包含 `CatBoost` 对比结果（与主文梯度提升树结论一致）；为与正文 4 张中文图保持严格一一对应，正文主表聚焦逻辑回归、随机森林、LightGBM 与 XGBoost 四类模型。
