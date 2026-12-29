# 文献证据卡（evidence-card.md）

> **对应研究问题**：在极度类别不平衡且存在跨期概念漂移的比特币链上反洗钱（AML）场景中，交易网络图拓扑特征与动态滚动更新机制能否相较于单笔局部交易特征及静态历史模型，显著提升非法洗钱交易的识别性能与跨期预警稳定性，并可通过可解释机器学习揭示其结构隐蔽驱动机制？  
> **核验范围**：开题材料（`question.md`、`研究主题1_金融科技创新与监管_链上反洗钱与监管漂移.md`、`题目要求.txt`）及 `papers/` 目录下 10 篇本地 PDF 文献。不编造未核验文献；无法在本地原文中定位的位置统一标注“待定位”。

---

## 一、已有研究的共识

- **C1（链上非法金融活动具有显著规模与隐蔽性，但公开账本提供了可追踪的交易图谱基础）**  
  比特币的伪匿名性使其被广泛用于暗网交易、勒索软件与洗钱，实证测算显示约 26.17% 的比特币用户涉及非法活动、对应 46.17% 的交易笔数（2017 年年化规模约 760 亿美元）；与此同时，区块链交易流公开透明，形成了“犯罪者借伪匿名隐藏 vs. 监管者借公开图谱取证”的悖论，使得基于交易图谱的追踪（包括对剥离链、混币与多跳分层的刻画）成为可能。

- **C2（链上反洗钱面临极端类别不平衡与标签稀缺，常规准确率与无监督离群检测均失效）**  
  真实链上与金融反洗钱数据均呈现高度不平衡与大量未标注节点（如 Elliptic 仅 2% 标注为非法、21% 为合法、77% 未标注；全链直接观测到的非法用户仅占估计总体的约 1/4；合成跨行数据集洗钱率低至 1/807–1/1,948）。文献普遍认同 Accuracy 会被多数类主导而失真，应以少数类（Illicit）F1、Recall、Precision 及不平衡专用指标（如 Kappa）为核心评价口径。进一步地，真实比特币非法交易会刻意模仿正常交易分布并隐藏于合法高密度区域，导致 7 种主流无监督异常检测算法在 Elliptic 上全面失效（最高 Illicit F1 仅 0.19），必须依赖有监督信号或少量人工标注的主动学习（仅约 5% 标签即可逼近全监督基线）。

- **C3（交易网络图拓扑与邻域结构特征相较于单笔局部交易特征能稳定提升非法识别性能）**  
  多篇独立研究从不同粒度证实了图结构信息的增量价值：在 Elliptic 交易级任务上，加入 1-hop 邻域聚合特征（166 维 AF）相对仅用 94 维局部特征（LF）可使 LR、RF、MLP 全面提分（RF 的 Illicit F1 由 0.694 升至 0.788），再拼接图嵌入后可进一步提升至 0.796–0.828；在 Elliptic++ 地址级任务上，引入 9 个无标签依赖的有向图与有向超图特征（PageRank、介数中心性、弱连通分量规模、超边与共参与度等）可使 XGBoost 的 Illicit F1 由 0.662 跃升至 0.887；在全网与跨行视角下，非法交易子网密度为合法网络的 3–4 倍且度分布异质性更高，共享跨行交易图拓扑相较于单机构隔离视图可将 LightGBM 平均 F1 由 4.9%–8.7% 提升至 20.8%–22.1%。

- **C4（链上洗钱模式存在跨期概念漂移与突发监管冲击，静态模型在远期及冲击期显著衰减，且评估必须遵循时序切分）**  
  概念漂移理论表明，在非平稳环境中条件分布 $p(y|X)$ 变化（真实概念漂移）必然导致离线静态模型性能退化，随机交叉验证因打乱时间顺序而不可用，须采用时序留出或 Prequential（先测后训）评估。在 Elliptic 上，多篇文献一致发现第 43 时间步的暗网市场关闭事件引发所有模型的 Illicit F1 断崖式下滑；宏观链上研究同样证实执法查封（如 Silk Road）与暗网接入隐私币（如 AlphaBay 接受 Monero）会引发非法交易量与行为特征的显著结构变化。

- **C5（树集成模型结合图结构特征在当前反洗钱基准中兼具高精度与工程可扩展性）**  
  在 Elliptic、Elliptic++ 及大规模合成反洗钱图谱上，随机森林（RF）与梯度提升树（XGBoost、LightGBM）配合邻域聚合或图拓扑特征 consistently 优于逻辑回归、MLP 与静态 GCN；在大规模交易图（1.76 亿–1.80 亿笔交易）上，图特征预处理 + GBDT 可高效运行，而端到端 GNN 因算力瓶颈无法扩展。

- **C6（反洗钱合规与动态漂移监测需要可解释性，SHAP 提供了具公理唯一性的加性归因理论基础）**  
  反洗钱合规定位与监管研判要求模型输出可被人类分析师理解与核验，概念漂移综述亦将“从黑盒自适应走向可解释自适应”列为关键挑战。SHAP 统一了六类加性特征归因方法，并证明 Shapley 值是唯一同时满足局部准确性、缺失性与一致性的解，在人类直觉对齐度与类别判别效度上优于 LIME 与原始 DeepLIFT。

---

## 二、可直接比较的分歧

- **D1（图结构信息的最佳利用路径：显式图特征 + 树集成 vs. 端到端 GNN vs. 两阶段图嵌入 + 树模型）**  
  - **显式图特征/图嵌入 + 树集成占优**：在 Elliptic 上，RF_AF（F1=0.788）与两阶段自监督 DGI+GIN 嵌入 + RF（F1=0.828）显著超越端到端 GCN（0.628）与 Skip-GCN（0.705）；在 Elliptic++ 上，显式图/超图特征 + XGBoost 达 0.887；在 AMLworld 四个中小规模基准上，GFP+XGBoost 全面领先 GIN、GIN+EU 与 PNA，且可扩展至 1.8 亿边大图。  
  - **端到端 GNN 的反驳与互补**：Weber et al. 指出手工 1-hop 统计聚合对异质邻域存在信息损失且难扩展至多跳，提出需探索可微决策树与 GNN 的端到端结合；Lo et al. 发现仅靠图嵌入（DNE）而无原始特征时 F1 骤降至 0.061，说明图表示只能作为增量而非替代；Altman et al. 亦表明 PNA 无需手工特征即可在部分低洗钱率数据上逼近 GBT（LI-Medium 上 PNA 27.73% 高于 GFP+LightGBM 20.85%），且在跨分布迁移微调（HI→LI）中 PNA 取得最高 F1（36.84%）。

- **D2（树集成模型内部排序反转：Random Forest vs. XGBoost 对特征类型的敏感度差异）**  
  - 在仅含原始特征的设定下，**RF 显著优于 XGBoost**：Elliptic 166 维原始交易特征上默认 RF 达 0.83、XGBoost 仅 0.76（Lorenz et al., 2020）；Elliptic++ 55 维原始地址特征上 RF 达 0.845、XGBoost 仅 0.662（Li & Laux, 2026）。  
  - 在引入显式图/超图拓扑特征后，**XGBoost 大幅跃升并反超 RF**：Elliptic++ 加入 9 个图/超图特征后，XGBoost F1 提升 +0.225 至 0.887，超过 RF 的 0.880（Li & Laux, 2026）；在 AMLworld 的 GFP 图特征设定下，XGBoost 在 6 个数据集中有 5 个优于 LightGBM（仅 HI-Large 上 LightGBM 48.67% 优于高方差的 XGBoost 42.68%±12.93%）。

- **D3（动态更新/重训练机制面对第 43 步突发监管冲击的有效性边界）**  
  - **动态适应有效侧**：概念漂移综述指出滑动窗口重训练、渐进遗忘与漂移检测机制可适应非平稳流中的分布变化（Gama et al., 2014）；动态图模型 EvolveGCN 在 Elliptic 整体测试期优于静态 GCN，且在突发冲击发生时静态模型受损最严重（Pareja et al., 2020）。  
  - **突发冲击下重训练亦失效侧**：Weber et al. (2019) 明确指出，即便假设每期之后立即获得真实标签并逐期重训练 RF，在第 43 步暗网市场关闭后仍无法可靠捕获新型非法交易；Pareja et al. (2020) 同样承认动态模型（EvolveGCN / GCN-GRU）在第 43 步后因未学习到新事件而无法可靠预测，且 Weber et al. 报告 EvolveGCN 相对 Skip-GCN 的整体 F1 增量仅 0.015（0.705→0.720）；Lo et al. (2023) 的所有变体亦在第 43 步后同步失效。

- **D4（合成数据与无监督异常检测在反洗钱模型评估中的外部效度之争）**  
  - **合成数据支持侧**：Altman et al. (2023) 认为真实数据漏标严重且难以获取，高保真多主体合成数据拥有完备真值标签，在算法对比上甚至优于真实数据；早期多篇文献在合成异常数据上报告了无监督异常检测的良好表现。  
  - **真实链上数据质疑侧**：Lorenz et al. (2020) 基于真实 Elliptic 数据反驳“非法交易即离群点”的假设，指出合成异常往往人为构造成离群点，导致无监督方法在合成数据上的成功无法复现到真实比特币网络中；Altman et al. (2023) 亦在附录中承认合成基准结论未必与真实环境一一对应。

- **D5（启发式地址聚类与比特币洗钱难易度的早期乐观判断 vs. 后续对抗脆弱性）**  
  - Meiklejohn et al. (2013) 作者回复基于早期链上追踪指出，犯罪资金可被直接追踪至已知交易所，当时用比特币大额洗钱并不可行；但同份材料的审稿意见与作者本人均承认，找零地址聚类启发式在客户端习惯改变或对抗环境下极易被绕过。后续研究（Foley et al., 2019；Lo et al., 2023；Li & Laux, 2026）进一步证实，混币、洗盘、多层中介与隐私币迁移已显著削弱静态启发式聚类的完整性，存在明显的低聚（under-clustering）与漏检问题。

---

## 三、与本研究最相关、但证据仍不完整的空缺

- **G1（Elliptic 交易级任务上，“94 维局部 / 166 维原始 / 166+k 维时序子图显式拓扑特征”叠加多类 GBDT 的消融证据及 PR-AUC 口径仍不完整）**  
  现有 Elliptic 交易级研究主要比较 94 vs. 166 维或引入黑盒 GNN 嵌入 + RF，而显式图拓扑特征的严格消融是在 Elliptic++ 地址级（55 维）完成且未覆盖 LightGBM 与 CatBoost；同时，在所核验的 6 篇实证反洗钱论文中，普遍只报告 Illicit F1、Precision、Recall（仅 Lo et al. 补报了 ROC-AUC），**均未系统报告极度不平衡任务的核心阈值无关指标 PR-AUC 具体数值**。

- **G2（树集成模型在 Elliptic 跨期概念漂移与第 43 步冲击下的“静态历史 vs. 滑动窗口/增量滚动更新”量化对比与窗口权衡证据缺失）**  
  Weber et al. (2019) 对“逐期重训练 RF 在第 43 步后仍失效”仅作定性表述，未提供不同窗口长度（短窗口响应快 vs. 长窗口平稳期稳，Gama et al., 2014）的逐期 Recall / PR-AUC 曲线与量化对照表；Pareja et al. (2020) 仅检验了神经网络动态权重（且采用 31/5/13 切分，与主流 34/15 切分不可直接等价）；Li & Laux (2026)、Lo et al. (2023) 与 Altman et al. (2023) 均只做单一静态时间切分，未检验滚动更新对跨期预警稳定性的边际改善。

- **G3（匿名化 Elliptic 特征场景下，结合语义透明图拓扑特征与 SHAP 揭示结构隐蔽驱动机制的实证空缺）**  
  Weber et al. (2019) 仅构建了 UMAP 视觉探索原型；Lo et al. (2023) 明确表示 Elliptic 原始 166 维特征匿名化限制了机制分析；Li & Laux (2026) 明确将 XGBoost 特征贡献度分解留作未来工作；Gama et al. (2014) 将可解释的漂移机制定位列为未解挑战。引入语义明确的时序子图拓扑特征（入/出度、PageRank、Hub/Authority 或 k-core、邻域度聚合）并用 SHAP 对比其与匿名原始特征的贡献，可直接补齐这一机制解释空缺；但同时须在方法讨论中注意 Lundberg & Lee (2017) 提示的特征相关性近似偏差问题。

- **G4（标签延迟、不同时间切分点与极端度节点扰动下的动态适应稳健性证据不足）**  
  概念漂移理论与链上实证均强调真实监管中存在标签延迟与非随机漏标（Gama et al., 2014；Lorenz et al., 2020；Foley et al., 2019），且现有 Elliptic 文献多固定单一 34/15 切分（或 31/5/13），较少系统检验更换切分点、调整代价敏感权重以及剔除极端中心性节点后，图特征增益与滚动更新结论是否稳健。

- **G5（本地已有材料的文献核验边界与待补足项）**  
  1. 本地 `Meiklejohn_2013_A_Fistful_of_Bitcoins.pdf` 仅为 2 页 Consolidated Review 与 Authors' Response，缺失 IMC '13 正文中关于剥离链量化特征与案例追踪的原始图表与页码，正文若需引用具体实证数字须补查原文；  
  2. 本地 `Lundberg_2017_SHAP_Interpreting_Predictions.pdf` 奠定了 SHAP 统一理论与 Kernel/Deep SHAP，**并未提出 TreeSHAP**（若实证代码调用 `TreeExplainer`，理论基础引自 Lundberg & Lee, 2017，算法细节需另行核查后续 TreeSHAP 文献，避免误归因于 2017 年原文）。

---

## 四、每条判断对应的来源、页码或图表位置

> 页码说明：当本地 PDF 为预印本或机构仓储版本、印刷页码与 PDF 页码不一致时，统一标注为 `印刷页 / PDF p. X`；二者一致时直接标 `p. X`。

| 编号 | 判断要点 | 来源文献 | 精确位置（章节 / 页码 / 图表） |
| :--- | :--- | :--- | :--- |
| **C1** | 比特币非法用户占 26.17%、交易笔数占 46.17%、2017 年化规模约 760 亿美元 | Foley et al. (2019) | Abstract (PDF p. 2); Sec. 1 (p. 2 / PDF p. 4); Sec. 4.4–4.5 (pp. 23–26 / PDF pp. 25–28); Table 4 (p. 51 / PDF p. 53) |
| **C1** | 伪匿名掩护犯罪 vs. 公开账本赋能取证的悖论 | Weber et al. (2019); Lo et al. (2023) | Weber: Abstract (p. 1), Sec. 1.1 (p. 2); Lo: Abstract & Sec. 1 (p. 1), Sec. 5.4 (pp. 8–9) |
| **C1** | 链上资金流可追踪与“剥离链（peeling chains）”结构 | Meiklejohn et al. (2013) | 本地文件 Sec. 1 Strengths & Sec. 2 Weaknesses (PDF p. 1); Sec. 5 Authors' Response (PDF p. 2)；**IMC '13 正文页码与图表：待定位**（本地 PDF 非正文全文） |
| **C2** | Elliptic 2% 非法（4,545）、21% 合法（42,019）、77% 未标注；Elliptic++ 地址级 1.73% 非法 | Weber et al. (2019); Li & Laux (2026) | Weber: Sec. 2.1.1 (p. 2), Fig. 1 (p. 3); Li & Laux: Sec. 4.1.2, Tables 1–4 (pp. 12–13) |
| **C2** | 直接观测非法用户仅约估计总体的 1/4；合成数据洗钱率 1/807–1/1,948 | Foley et al. (2019); Altman et al. (2023) | Foley: Sec. 3.1–3.4 (pp. 13–16 / PDF pp. 15–18), Sec. 4.4 (p. 23 / PDF p. 25), Table 3 (p. 50 / PDF p. 52); Altman: App. A Table 4 (p. 16) |
| **C2** | Accuracy 在不平衡场景失真，应采用 Illicit F1/Recall/Precision 或 Kappa | Weber et al. (2019); Pareja et al. (2020); Lo et al. (2023); Altman et al. (2023); Gama et al. (2014) | Weber: Sec. 4 (p. 5); Pareja: Sec. 4.7 (p. 5369 / PDF p. 7); Lo: Sec. 5.2, Table 2 (pp. 6–7); Altman: Sec. 4 (p. 8); Gama: Sec. 4.1 (p. 1:25 / PDF p. 25) |
| **C2** | 7 种无监督异常检测在 Elliptic 全面失效（最高 LOF 0.19、IF 0.00–0.01）；非法节点隐藏于合法高密度区；5% 主动学习逼近全监督 RF | Lorenz et al. (2020) | Sec. 4.2–4.3, Table 1, Figs. 3–4 (pp. 4–5); Table 2, Figs. 5–7 (pp. 5–6) |
| **C3** | Elliptic 166 维 AF 优于 94 维 LF（RF F1: 0.694→0.788），叠加 GCN 嵌入进一步提升（RF_AF+NE: 0.796） | Weber et al. (2019) | Sec. 4, Table 1 (pp. 4–5) |
| **C3** | 自监督 DGI+GIN 嵌入叠加原始特征将 RF F1 提至 0.828（LF+DNE 为 0.797） | Lo et al. (2023) | Sec. 5.3, Table 3, Fig. 5 (p. 8)（注：正文 p. 8 误将 LF+DNE 的 F1 与 Recall 数值对调，以 Table 3 为准） |
| **C3** | Elliptic++ 加入 9 个无标签依赖图/超图特征使 XGBoost F1 由 0.662 升至 0.887（Recall 0.534→0.841） | Li & Laux (2026) | Sec. 4.2 (pp. 14–19); Sec. 5.2–5.3, Tables 5–6 (pp. 22–25) |
| **C3** | 非法子网密度为合法的 3–4 倍、度熵更高；跨行共享图拓扑提升 LightGBM F1（4.9%–8.7% → 20.8%–22.1%） | Foley et al. (2019); Altman et al. (2023) | Foley: Sec. 4.1, 4.7 (pp. 17–18, 30–31 / PDF pp. 19–20, 32–33), Table 7 (p. 54 / PDF p. 56); Altman: Sec. 4 Fig. 6 (p. 9), App. F Fig. 10 (p. 21) |
| **C4** | 概念漂移定义、类型、静态模型退化及随机交叉验证失效、Prequential 评估 | Gama et al. (2014) | Sec. 1 (p. 1:1 / PDF p. 1); Sec. 2.1–2.3, Eqs. 1–2, Figs. 1–2 (pp. 1:3–1:6 / PDF pp. 3–6); Sec. 4.2–4.2.1 (pp. 1:26–1:27 / PDF pp. 26–27); App. C Fig. 11 (p. App–8 / PDF p. 43) |
| **C4** | Elliptic 第 43 步暗网关闭引发模型 F1 断崖式衰减 | Weber et al. (2019); Lorenz et al. (2020); Pareja et al. (2020); Lo et al. (2023); Li & Laux (2026) | Weber: Sec. 4 & Fig. 2 (p. 5); Lorenz: Sec. 4.1 & Fig. 2 (p. 4); Pareja: Sec. 4.7 & Fig. 4 (p. 5369 / PDF p. 7); Lo: Fig. 4 (p. 7), Sec. 5.3 (p. 8); Li & Laux: Sec. 4.1.1 (p. 11) |
| **C4** | Silk Road 查封后非法特征变化与 AlphaBay 接受 Monero 后日均非法交易减少约 9 万笔 | Foley et al. (2019) | Sec. 4.5 (pp. 25–26 / PDF pp. 27–28); Sec. 4.8 (pp. 32–33 / PDF pp. 34–35) |
| **C5** | 树集成（RF/XGB/LGBM）+ 图特征兼具高精度与大图可扩展性，GNN 在 1.8 亿边大图算力不可行 | Weber et al. (2019); Lorenz et al. (2020); Lo et al. (2023); Li & Laux (2026); Altman et al. (2023) | Weber: Table 1 (p. 5); Lorenz: Sec. 4.1 (p. 4); Lo: Table 3 (p. 8); Li & Laux: Tables 5–6 (p. 23); Altman: Sec. 4 & Table 2 (pp. 8–9), App. E (p. 20) |
| **C6** | AML 合规与漂移适应的可解释性需求；SHAP 统一框架、三大公理与唯一性定理及用户实验优势 | Weber et al. (2019); Gama et al. (2014); Lundberg & Lee (2017) | Weber: Sec. 6 (pp. 6–7); Gama: Sec. 5.1 (p. 1:30 / PDF p. 30); Lundberg & Lee: Sec. 2–4, Def. 1, Props. 1–3, Thms. 1–2 (pp. 2–6), Sec. 5, Figs. 3–5 (pp. 8–9) |
| **D1** | 树集成+图特征 vs. 端到端 GNN / 纯嵌入（DNE=0.061）；PNA 无手工特征逼近 GBT 且迁移微调最强（36.84%） | Weber et al. (2019); Lo et al. (2023); Altman et al. (2023); Li & Laux (2026) | Weber: Sec. 2.2 (p. 3), Table 1 (p. 5), Sec. 5 (p. 6); Lo: Table 3 (p. 8); Altman: Sec. 4, Tables 2–3 (pp. 8–9); Li & Laux: Table 6 (p. 23) |
| **D2** | 原始特征下 RF > XGB（0.83 vs. 0.76；0.845 vs. 0.662），加入图/超图特征后 XGB > RF（0.887 vs. 0.880）；XGB vs. LGBM 对比 | Lorenz et al. (2020); Li & Laux (2026); Altman et al. (2023) | Lorenz: Sec. 4.1 (p. 4); Li & Laux: Tables 5–6 (p. 23), Sec. 5.3 (p. 25); Altman: Table 2 (p. 9) |
| **D3** | 动态适应（滑动窗口/EvolveGCN）有效性 vs. 第 43 步突发冲击下逐期重训练 RF 与 EvolveGCN 均失效 | Gama et al. (2014); Pareja et al. (2020); Weber et al. (2019); Lo et al. (2023) | Gama: Sec. 3.1–3.3, Tables I–IV (pp. 1:10–1:24 / PDF pp. 10–24); Pareja: Sec. 4.7, Figs. 3–4 (p. 5369 / PDF p. 7); Weber: Table 2 & Sec. 4 "The Dark Market Shutdown" (p. 5); Lo: Sec. 5.3 (p. 8) |
| **D4** | 合成数据完备标签优势 vs. 真实数据中非法交易非离群点导致合成评估误导 | Altman et al. (2023); Lorenz et al. (2020) | Altman: Abstract & Sec. 1 (pp. 1–2), App. B (p. 18); Lorenz: Sec. 2 (p. 2), Sec. 4.2 (p. 5), Sec. 5 (p. 6) |
| **D5** | 早期启发式聚类追踪可行性 vs. 找零启发式对抗脆弱性、低聚偏差与混币/隐私币规避 | Meiklejohn et al. (2013); Foley et al. (2019); Lo et al. (2023); Li & Laux (2026) | Meiklejohn: 本地文件 Sec. 2 (PDF p. 1) & Sec. 5 Authors' Response (PDF p. 2)（**正文细节待定位**）; Foley: Sec. 2.1 (pp. 10–11 / PDF pp. 12–13), Sec. 4.5–4.6 & Table 5 (pp. 25–29, 52 / PDF pp. 27–31, 54); Lo: Sec. 5.4 (pp. 8–9); Li & Laux: Sec. 1–2 (pp. 2–6) |
| **G1** | 缺少 Elliptic 交易级“94/166/166+k”消融叠加多类 GBDT 与 PR-AUC 精确数值报告 | Weber et al. (2019); Lorenz et al. (2020); Lo et al. (2023); Li & Laux (2026); Altman et al. (2023) | Weber: Table 1 (p. 5, 无 PR-AUC); Lorenz: Tables 1–2 (pp. 4, 6, 无 PR-AUC); Lo: Table 3 (p. 8, 仅报 ROC-AUC); Li & Laux: Sec. 5.1.1 & Tables 5–6 (pp. 21–23, 地址级且无 LGBM/CatBoost/PR-AUC); Altman: Table 2 (p. 9) & App. F Figs. 9, 11 (pp. 21–22, 仅绘曲线无数值) |
| **G2** | 缺少树集成在 Elliptic 上的滑动窗口长度权衡与动态滚动更新逐期量化对比 | Weber et al. (2019); Pareja et al. (2020); Gama et al. (2014); Li & Laux (2026); Lo et al. (2023) | Weber: Sec. 4 (p. 5, 仅定性提及逐期重训练 RF); Pareja: Table 1 (p. 5368 / PDF p. 6, 31/5/13 切分且仅测 GNN); Gama: Sec. 3.1.1 (p. 1:12 / PDF p. 12, 窗口长度权衡); Li & Laux: Sec. 4.2 (p. 13, 单一静态切分); Lo: Sec. 4.2 (p. 6, 单一静态切分) |
| **G3** | 匿名特征限制深度机制解释、缺乏图拓扑特征的 SHAP 归因分解及相关性偏差讨论 | Weber et al. (2019); Lo et al. (2023); Li & Laux (2026); Gama et al. (2014); Lundberg & Lee (2017) | Weber: Sec. 6 (pp. 6–7, 仅 UMAP 视觉原型); Lo: Sec. 5.3 (p. 8, 匿名特征限制讨论); Li & Laux: Sec. 5.3 (p. 25, 特征贡献度留作未来工作); Gama: Sec. 5.1 (p. 1:30 / PDF p. 30); Lundberg & Lee: Sec. 4 Eqs. 9–12 & Fig. 1 (p. 5, 特征独立假设局限) |
| **G4** | 标签延迟与非随机漏标约束下，多切分点与稳健性检验仍不充分 | Gama et al. (2014); Lorenz et al. (2020); Foley et al. (2019) | Gama: Sec. 2.4–2.5, 3.5, 5 (pp. 1:6, 1:8–1:9, 1:24–1:25, 1:29 / PDF pp. 6, 8–9, 24–25, 29); Lorenz: Sec. 1 (p. 1); Foley: Sec. 4.2 (pp. 18–20 / PDF pp. 20–22) |
| **G5** | 本地 `Meiklejohn_2013` 缺正文全文；`Lundberg_2017` 未包含 TreeSHAP | Meiklejohn et al. (2013); Lundberg & Lee (2017) | Meiklejohn: 本地 PDF 全文仅 2 页（PDF pp. 1–2），**正文页码待定位**; Lundberg & Lee: Sec. 4.2 (pp. 6–7, 仅含 Linear/Low-Order/Max/Deep SHAP) & Sec. 6 (p. 9, 更快模型特定方法列为未来工作) |
