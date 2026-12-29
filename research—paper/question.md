# 检索与证据卡（question.md）

> 对应目录：`research—paper`  
> 用途：界定研究对象、待解释现象、拟比较机制，汇总已有开题材料与经核验的核心参考论文。

---

## 一、研究对象

- **核心场景**：加密资产链上反洗钱（AML/CFT）风险识别与监管科技（RegTech）动态监测。
- **分析单元与网络结构**：比特币链上交易节点及其资金流向构成的时间序列有向交易图谱。
- **实证载体（Elliptic Bitcoin Dataset）**：
  - 节点与边：203,769 笔真实比特币交易节点、234,355 条资金流向有向边；
  - 时间跨度：49 个连续离散时间步（每步约两周，覆盖约两年链上周期）；
  - 标签结构：已知合法（Licit）约 42,019 笔，已知非法（Illicit，含暗网、勒索、诈骗、洗钱关联）约 4,545 笔，其余为未标注（Unknown），呈显著类别不平衡与标签稀缺；
  - 原始特征：166 维（前 94 维为单笔交易局部特征，后 72 维为 1-hop 邻域聚合特征）。

---

## 二、待解释的现象

1. **单笔交易特征识别乏力**：非法资金常通过“剥离链（Peeling Chain）”、多跳分散与混币器结构隐藏属性，仅依赖单笔交易的局部属性（金额、输入输出数量等）在极度不平衡的链上反洗钱场景中难以准确识别非法交易。
2. **静态监管模型的跨期断崖式衰减（监管漂移 / 概念漂移）**：链上洗钱行为随市场周期与外部监管打击动态演化（如 Elliptic 第 43 时间步对应的暗网市场关闭事件），导致基于早期历史数据训练的静态模型在样本外远期时间步（如第 35–49 步）上出现 Recall 与 PR-AUC 的显著下滑。

---

## 三、准备比较的机制

1. **局部交易特征机制 vs. 交易网络图拓扑增强机制（对应 H1）**
   - 比较“仅局部特征（94 维）”“局部特征 + 原始 1-hop 邻域聚合（166 维）”与“全量特征 + 时间步内有向图拓扑特征（入度/出度、PageRank、Hub/Authority 或 k-core、邻域度聚合，166+k 维）”三组设定，检验图结构信息在极度不平衡反洗钱任务中的边际识别增益。
2. **静态历史训练机制 vs. 动态滚动更新适应机制（对应 H2）**
   - 比较固定历史窗口训练的静态模型（如前 34 步训练、第 35–49 步外推）与滑动窗口（Sliding Window）/ 增量重训练动态模型，检验动态更新机制能否有效缓解概念漂移与外部监管冲击（如第 43 步）带来的预警失效。
3. **表层交易特征驱动 vs. 结构隐蔽异常归因机制（对应 H3）**
   - 结合 SHAP 可解释性分析，比较单笔交易表层特征与资金流向中心度、多跳邻域聚合特征及手续费-金额比等结构异常特征对模型风险判别的贡献，识别链上洗钱的核心结构隐蔽机制。

---

## 四、开题材料

### 1. 课程作业硬性要求
来源：`research—paper/题目要求.txt`
- **课程**：《金融科技创新与监管》期末论文；
- **选题**：自选，需属于金融科技领域考察范围；
- **类型**：实证研究式或热点问题讨论式论文均可（实证类要求结构合理、数据丰富、方法有效，结论具备理论或实践指导意义）；
- **规范**：须包含题目、摘要、关键词、引言、文献综述、实证分析（或问题剖析）、结论、参考文献或数据来源；涉及编写代码时需附代码；
- **字数**：不少于 4,000 字。

### 2. 现有开题方案要点
来源：`research—paper/研究主题1_金融科技创新与监管_链上反洗钱与监管漂移.md`
- **拟定中文题目**：基于交易图谱特征与可解释机器学习的加密资产反洗钱风险识别及监管漂移研究
- **备选英文题目**：*Graph-Topology-Enhanced Explainable Machine Learning for Crypto Anti-Money Laundering and Regulatory Drift*
- **核心研究问题**：
  1. 交易网络图拓扑特征能否在基础交易属性之外，显著提升链上非法洗钱交易的识别能力？
  2. 链上洗钱模式是否存在跨时间步的“概念漂移”，动态滚动更新机制能否有效缓解静态监管模型的失效？
  3. 哪些具体的链上行为与网络结构特征驱动了模型的洗钱风险判断？
- **研究假说**：
  - **H1（图结构增量假说）**：引入交易网络图拓扑特征能够显著提升极度不平衡链上反洗钱任务的 ROC-AUC、PR-AUC 与 F1；
  - **H2（监管漂移与动态适应假说）**：静态历史模型在远期时间步上 Recall 与 PR-AUC 显著衰减，滑动窗口或增量重训练可显著改善跨期预警稳定性；
  - **H3（结构隐蔽机制假说）**：资金流向中心度、多跳聚合特征及手续费-金额比等结构异常是区分合法与非法交易的主要依据。
- **实证与工程约束**：纯 CPU 可运行（预计全流程 2–5 分钟）；严格按时间步内子图计算图特征并采用时间切分（如前 34 步训练、第 35–49 步测试）以防止未来信息泄露；模型覆盖 Logistic Regression、Random Forest、LightGBM、XGBoost、CatBoost；附多维度稳健性检验（更换时间切分点、调整代价敏感权重、剔除极端节点）。

---

## 五、核心参考论文（10 篇，均已核验出处并附本地 PDF 状态）

1. **Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019).** *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.* KDD '19 Workshop on Anomaly Detection in Finance. arXiv:1908.02591 / DOI: `10.48550/arXiv.1908.02591`.  
   - **关联**：Elliptic 比特币反洗钱基准数据集首发文献，同时记录了第 43 时间步暗网市场关闭引发的模型性能断崖式衰减，直接支撑本研究的数据基础与概念漂移现象。  
   - **本地文件**：[Weber_2019_Elliptic_GCN_Bitcoin_AML.pdf](papers/Weber_2019_Elliptic_GCN_Bitcoin_AML.pdf)

2. **Foley, S., Karlsen, J. R., & Putniņš, T. J. (2019).** *Sex, Drugs, and Bitcoin: How Much Illegal Activity Is Financed through Cryptocurrencies?* *The Review of Financial Studies*. DOI: `10.1093/rfs/hhz015`.  
   - **关联**：金融学顶刊代表作，系统量化比特币网络中的非法活动规模与交易结构特征，支撑加密资产洗钱风险的金融学背景。  
   - **本地文件**：[Foley_2019_Sex_Drugs_and_Bitcoin.pdf](papers/Foley_2019_Sex_Drugs_and_Bitcoin.pdf)

3. **Meiklejohn, S., Pomarole, M., Jordan, G., Levchenko, K., McCoy, D., Voelker, G. M., & Savage, S. (2013).** *A Fistful of Bitcoins: Characterizing Payments Among Men with No Names.* Proceedings of the 2013 Internet Measurement Conference (IMC '13). DOI: `10.1145/2504730.2504747`.  
   - **关联**：链上地址聚类与“剥离链（Peeling Chain）”等资金追踪机制的奠基文献，支撑“单笔交易属性不足以揭示隐蔽洗钱结构”的机制论证。  
   - **本地文件**：[Meiklejohn_2013_A_Fistful_of_Bitcoins.pdf](papers/Meiklejohn_2013_A_Fistful_of_Bitcoins.pdf)

4. **Lorenz, J., Silva, M. I., Aparício, D., Ascensão, J. T., & Bizarro, P. (2020).** *Machine learning methods to detect money laundering in the Bitcoin blockchain in the presence of label scarcity.* Proceedings of the First ACM International Conference on AI in Finance (ICAIF '20). DOI: `10.1145/3383455.3422549` (arXiv:2005.14635).  
   - **关联**：基于 Elliptic 数据集研究极端类别不平衡与标签稀缺下的链上反洗钱机器学习方法，直接对应本研究的不平衡评价与建模设计。  
   - **本地文件**：[Lorenz_2020_Bitcoin_AML_Label_Scarcity.pdf](papers/Lorenz_2020_Bitcoin_AML_Label_Scarcity.pdf)

5. **Li, R., & Laux, P. (2026).** *Directed-Hypergraph Analytics and Fragility Testing for Anti-Money Laundering.* arXiv:2610.24274 / DOI: `10.48550/arXiv.2610.24274`.（替代闭源文献 Vassallo et al., 2021 作为开放获取核心梯度提升+图特征文献）  
   - **关联**：构造 PageRank、共参与度与有向超图等无标签依赖图拓扑特征，并结合 XGBoost（Extreme Gradient Boosting）检验比特币分层与混币洗钱识别及特征脆弱性，直接支撑机制一与主流树集成路线。  
   - **本地文件**：[Li_2026_Directed_Hypergraph_AML_XGBoost.pdf](papers/Li_2026_Directed_Hypergraph_AML_XGBoost.pdf)

6. **Altman, E., Blanuša, J., Von Niederhäusern, L., Egressy, B., Anghel, A., & Atasu, K. (2023).** *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models.* NeurIPS '23 Datasets and Benchmarks / arXiv:2306.16424 / DOI: `10.48550/arXiv.2306.16424`.  
   - **关联**：在反洗钱交易图谱上系统对比梯度提升树（XGBoost、LightGBM）与图神经网络（GNN）的基准表现，为本文选用 GBDT 集成模型对比图特征增量提供直接实证依据。  
   - **本地文件**：[Altman_2023_Synthetic_Financial_Transactions_AML.pdf](papers/Altman_2023_Synthetic_Financial_Transactions_AML.pdf)

7. **Pareja, A., et al. (2020).** *EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs.* Proceedings of the AAAI Conference on Artificial Intelligence (AAAI '20). DOI: `10.1609/aaai.v34i04.5984`.  
   - **关联**：针对动态演化的交易图结构提出随时间更新的模型参数机制，并在 Elliptic 比特币交易图上验证跨期动态适应效果，直接支撑机制二。  
   - **本地文件**：[Pareja_2020_EvolveGCN_Dynamic_Graphs.pdf](papers/Pareja_2020_EvolveGCN_Dynamic_Graphs.pdf)

8. **Lo, W. W., Kulatilleke, G. K., Sarhan, M., Layeghy, S., & Portmann, M. (2023).** *Inspection-L: self-supervised GNN node embeddings for money laundering detection in bitcoin.* *Applied Intelligence*, 53(16), 19171–19182. DOI: `10.1007/s10489-023-04504-9`.  
   - **关联**：将图结构表示与随机森林等树模型结合用于 Elliptic 比特币洗钱检测，支撑“图结构特征 + 集成学习”的融合路线（机制一）。  
   - **本地文件**：[Lo_2023_Inspection_L_Bitcoin_AML.pdf](papers/Lo_2023_Inspection_L_Bitcoin_AML.pdf)

9. **Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014).** *A Survey on Concept Drift Adaptation.* *ACM Computing Surveys*. DOI: `10.1145/2523813`.  
   - **关联**：概念漂移类型界定与滑动窗口/增量自适应更新机制的经典综述，为本研究的监管漂移检验提供方法论基础。  
   - **本地文件**：[Gama_2014_Concept_Drift_Adaptation_Survey.pdf](papers/Gama_2014_Concept_Drift_Adaptation_Survey.pdf)

10. **Lundberg, S. M., & Lee, S.-I. (2017).** *A Unified Approach to Interpreting Model Predictions.* *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*. arXiv:1705.07874 / DOI: `10.48550/arXiv.1705.07874`.  
    - **关联**：SHAP 可解释归因框架奠基文献，支撑本研究对图拓扑与交易结构特征的机制解释（机制三）。  
    - **本地文件**：[Lundberg_2017_SHAP_Interpreting_Predictions.pdf](papers/Lundberg_2017_SHAP_Interpreting_Predictions.pdf)

> 注：  
> - 原列表中的 **Vassallo, D., Vella, V., & Ellul, J. (2021)**（*Application of Gradient Boosting Algorithms for Anti-money Laundering in Cryptocurrencies*, DOI: `10.1007/s42979-021-00558-z`）因出版商闭源未自动下载，如需引用原文可通过马耳他大学机构知识库获取：https://www.um.edu.mt/library/oar/handle/123456789/136467 ；当前已用开放获取的 **Li & Laux (2026)** 与 **Altman et al. (2023)** 完成梯度提升+图特征反洗钱文献的替代与补充。  
> - 若需进一步补充 RegTech 宏观监管框架文献，可参考 **Arner, D. W., Barberis, J., & Buckley, R. P. (2017)**, *FinTech, RegTech, and the Reconceptualization of Financial Regulation*, *Northwestern Journal of International Law & Business*。
