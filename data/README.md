# 数据来源说明（Elliptic Bitcoin Dataset）

本仓库**不包含原始数据文件**（`elliptic_txs_features.csv` 体积达 657.73 MB，超过 GitHub 单文件 100 MB 限制，且原始数据遵循其原始发布协议）。复现实验请按以下来源自行获取。

## 1. 官方数据来源

- **数据集名称**：Elliptic Bitcoin Dataset
- **发布机构**：Elliptic 与 MIT-IBM Watson AI Lab
- **官方主页（Kaggle）**：https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
- **原始论文引用**：
  > Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*. KDD '19 Workshop on Anomaly Detection in Finance. arXiv:1908.02591.

## 2. 数据规模与文件清单

数据集共涵盖 **203,769 笔真实比特币交易**、**234,355 条时间步内有向资金边**与 **49 个离散时间步**（约每两周一个时间步，跨期边严格为 0）：

| 文件路径 | 说明 | 大小 |
| :--- | :--- | :---: |
| `data/raw/elliptic_txs_features.csv` | 节点特征矩阵（含 `txId`、`time_step`、93 维单笔局部特征与 72 维 1 跳邻域聚合特征，共 167 列） | ~658 MB |
| `data/raw/elliptic_txs_classes.csv` | 交易标签表（`1` = 非法 illicit，4,545 笔；`2` = 合法 licit，42,019 笔；`unknown` = 未标注，157,205 笔） | ~3.2 MB |
| `data/raw/elliptic_txs_edgelist.csv` | 有向资金流边表（`txId1 -> txId2`，共 234,355 条边） | ~4.3 MB |

## 3. 一键下载与目录放置

在项目根目录执行以下脚本，即可自动从 Kaggle 官方下载压缩包并解压至 `data/raw/`：

```bash
python code/00_download_elliptic.py
```

若网络环境无法直接下载，请手动从上述 Kaggle 链接下载并解压三个 CSV 文件至 `data/raw/` 目录下，再运行总控复现脚本 `python code/00_master.py`。中间产物将自动生成于 `data/processed/` 目录。
