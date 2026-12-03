# 界面视觉注意与显著性稀释文献树

- 版本：v1（Gemini 起草，2026-12-02）
- 状态：草稿（待 Claude 抽查 10 条引用核验）
- 检索截至：2026-12-02。检索记录见文末「检索日志」小节。

**核心结论**：当前研究在（1）经典自然场景的视觉注意机制与拥挤测量、（2）面向网页/移动端/跨类 UI 的深度显著性预测模型与大型眼动基准（如 UEyes）、以及（3）用视觉语言模型（VLM）零样本逼近人类 UI 注视（如 UIGaze）三条线上已有扎实积累；但**在跨多类真实数字界面的大规模自由观看眼动数据上，正式检验“视觉拥挤是否以及何时稀释单元素自下而上显著性（显著性 × 拥挤度 × 时间进程）”这一可证伪认知机制仍属明显空白**。最值得做的核心课题正是将 Leiva 等（2020）“全都抢眼就都不抢眼”的事后推测转化为竞争性假设检验，并辅以非参数可解释 ML 与外部复现，以填补认知心理学理论与 UI 计算建模之间的解释断层。

---

## 怎么读

- **方法出处**：遵循彭思达的领域视野与选题方法（[learning_research](https://github.com/pengsida/learning_research)、[选题课件](https://pengsida.net/files/research_topic_selection.pdf)），先按时间线梳理里程碑论文与范式演进，再抽象出「难点—解法树」，最后用「四种情况」定位本课题创新空间。
- **覆盖的四条脉络**（覆盖 `docs/TASKS.md` G1 要求的全部 6 个必含主题）：
  1. **时间线一：视觉注意控制理论与时间进程**（覆盖：自下而上与自上而下注意、注意的时间进程）
  2. **时间线二：视觉拥挤测量与界面计算美学指标**（覆盖：视觉拥挤测量、界面计算美学指标）
  3. **时间线三：UI 视觉显著性建模与眼动基准**（覆盖：UI 视觉显著性、眼动数据集与扫描路径）
  4. **时间线四：视觉语言模型模拟人类视觉注意**（覆盖：VLM 模拟注意，如 UIGaze、Voila-A）
- **核对程度**：本树中所有带链接条目均于 2026-12-02 经网络检索核对标题、作者、年份、发表处及可访问链接（DOI / arXiv / 开放获取 PDF）；摘要与关键结论来自检索结果、论文摘要页及项目起点文献 `docs/LITERATURE_SEED.md`（未逐篇下载 PDF 精读正文，凡具体实验细节未经全文核验处均严格克制，不编造数字，不确定处标“待核实”）。

---

## 长远目标与路线图

**长远目标**：建立一套可解释、跨界面类型、经行为实验与大规模眼动数据检验的**数字界面视觉注意认知模型**，帮助认知心理学家理解人造高密度信息环境中的注意分配机制，并帮助 UI/UX 设计师获得超越经验法则的量化视觉层级原则。

| 里程碑任务 | 内容 | 现状 | 判断 |
| --- | --- | --- | --- |
| M0 | 建立可复用的自然场景/UI 视觉拥挤与计算美学量化指标体系 | 已做到（Rosenholtz 2007；Miniukovich & De Angeli 2015；AIM 2018） | 已做到，直接复用与移植核验 |
| M1 | 收集跨多类真实 UI 的大规模多时长眼动基准数据集 | 已做到（FiWI 2014；Mobile Saliency 2020；UEyes 2023） | 已做到，作为本研究主数据与外部复现集 |
| M2 | 用深度网络或 VLM 精准预测 UI 像素级显著图与扫描路径 | 部分解决（UMSI 2020；DeepGaze III 2022；EyeFormer 2024；UIGaze 2026），高密度移动端仍弱 | 热门且竞争激烈，偏 CV/HCI 预测而非心理学机制解释 |
| M3 | 在真实大规模 UI 眼动数据上形式化检验“拥挤度调节自下而上显著性（显著性稀释）”及其时间进程与跨界面边界 | **未见系统检验**（仅有实验室小样本或事后口头猜测） | **空白，最值得做（本研究核心目标）** |
| M4 | 基于认知机制构建“可干预、可因果验证”的自适应 UI 视觉层级优化系统 | 未见成熟闭环方案（需在线 A/B 或新眼动实验） | 较远，留作后续工作 |

---

## 领域视野六问

| 问题 | 回答 | 依据 |
| --- | --- | --- |
| 里程碑论文有哪些 | 视觉注意机制：Itti & Koch (2001)、Lavie (2005)、Fecteau & Munoz (2006)、Donk & van Zoest (2008)、Awh et al. (2012)、Henderson & Hayes (2017)、Wolfe (2021)；拥挤与界面指标：Rosenholtz et al. (2007)、Pieters et al. (2010)、Miniukovich & De Angeli (2015)、Oulasvirta et al. (2018)；UI 显著性：Shen & Zhao (2014)、Fosco et al. (2020)、Leiva et al. (2020)、Jiang et al. (2023)、Jiang et al. (2024)；VLM 注意：Yan et al. (2024)、UIGaze (2026)。 | 见下文四条时间线 |
| 技术如何演变 | 从手工低层特征图（Itti-Koch）→ 统计拥挤/美学指标（Rosenholtz、AIM）→ 端到端深度显著性/扫描路径网络（UMSI、DeepGaze IIE/III、EyeFormer）→ 零样本/对齐式多模态大模型模拟注意（Voila-A、UIGaze）。 | 时间线一至四 |
| 领域的终极目标 | 既能高精度预测人在任意复杂人造界面上的动态注视轨迹，又能以可证伪的认知心理机制解释“为什么看这里、什么时候看、受什么条件调节”。 | 心理学与 HCI 交叉共识 |
| 目前达到什么水平 | 像素级预测精度已很高（微调深度模型在 UEyes 上表现优异），但模型多为黑箱；关于“物理对比 vs 语义角色 vs 视觉拥挤”在真实 UI 中如何交互、何时失效的因果/推断证据仍极稀缺。 | Leiva et al. (2020)；Jiang et al. (2023)；UIGaze (2026) |
| 哪些重要问题未解决 | (1) “显著性稀释”在真实 UI 上是否普遍成立、呈线性还是阈值非线性？(2) 稀释效应在最初 0–1s 与后期 3–7s 如何演变？(3) 设计师让重要元素更显眼带来的“物理显著性—语义重要性”内生纠缠如何拆解？(4) VLM 在高拥挤移动端为何偏离人类注视？ | 见「难点—解法树」 |
| 当前热点 | 跨界面类型个性化扫描路径生成（EyeFormer 2024）、视觉语言模型零样本/微调逼近人类注意（Voila-A 2024；UIGaze 2026）、高负荷/高亮情境下的认知眼动研究（HCEye 2024）。 | 2024–2026 顶会与预印本 |

---

## 时间线一：视觉注意控制理论与时间进程

这条线近二十五年从“纯自下而上物理显著图”演进为“物理显著性 × 语义意义 × 选择历史”在注意优先级图上的动态博弈，但现有理论检验高度集中于自然照片与实验室合成阵，在真实数字界面上的元素级交互验证仍不足。

| 年份 | 工作（带链接） | 里程碑 / 后续 | 解决了什么 | 留下什么 |
| --- | --- | --- | --- | --- |
| 2001 | Itti & Koch. *Computational modelling of visual attention*. Nature Reviews Neuroscience. [DOI: 10.1038/35058500](https://doi.org/10.1038/35058500) | 里程碑 | 确立自下而上局部特征对比（颜色、亮度、方向）合成显著图的计算范式 | 忽略语义、任务目标与高密度背景竞争 |
| 2002 | Parkhurst, Law & Niebur. *Modeling the role of salience in the allocation of overt visual attention*. Vision Research. [DOI: 10.1016/S0042-6989(01)00250-4](https://doi.org/10.1016/S0042-6989(01)00250-4) | 里程碑 | 证明自由观看自然图像时物理显著性对注视有显著贡献，且在首次眼跳阶段最强 | 刺激限于自然/分形图像，未分离物理对比与语义物象的相关性 |
| 2005 | Lavie. *Distracted and confused? Selective attention under load*. Trends in Cognitive Sciences. [DOI: 10.1016/j.tics.2004.12.004](https://doi.org/10.1016/j.tics.2004.12.004) | 里程碑 | 提出知觉负载理论：高知觉负载削弱无关干扰项的加工，高工作记忆负荷反而增加干扰 | 主要基于实验室字符搜索，未直接等价于真实界面的视觉拥挤度 |
| 2006 | Fecteau & Munoz. *Salience, relevance, and firing: a priority map for target selection*. Trends in Cognitive Sciences. [DOI: 10.1016/j.tics.2006.06.011](https://doi.org/10.1016/j.tics.2006.06.011) | 里程碑 | 将物理显著性与行为相关性整合进统一的**注意优先级图（Priority Map）**神经认知框架 | 需要结合场景拥挤与时间动力学具体化其行为预测 |
| 2008 | Donk & van Zoest. *Effects of salience are short-lived*. Psychological Science. [DOI: 10.1111/j.1467-9280.2008.02149.x](https://doi.org/10.1111/j.1467-9280.2008.02149.x) | 里程碑 | 证明自下而上显著性对眼动的驱动极其短暂，随潜伏期增加迅速消退（时间进程核心依据） | 实验采用简化的定向条纹阵列，尚待在复杂多元素真实 UI 上验证时间衰减曲线 |
| 2011 | Tatler, Hayhoe, Land & Ballard. *Eye guidance in natural vision: Reinterpreting salience*. Journal of Vision. [DOI: 10.1167/11.5.5](https://doi.org/10.1167/11.5.5) | 里程碑 | 系统批评“仅靠物理显著性解释自然注视”，指出低层对比与高阶物象/语义在自然场景中高度共变 | 提出内生混淆警告，要求后续研究必须显式控制语义与空间先验 |
| 2012 | Awh, Belopolsky & Theeuwes. *Top-down versus bottom-up attentional control: a failed theoretical dichotomy*. Trends in Cognitive Sciences. [DOI: 10.1016/j.tics.2012.06.010](https://doi.org/10.1016/j.tics.2012.06.010) | 里程碑 | 推翻经典二分法，建立**物理显著性 + 目标引导 + 选择历史（Selection History）**三分控制架构 | 为解释 UI 中的左上偏置和阅读惯例提供理论支柱，但未给出 UI 量化交互检验 |
| 2012 | Milosavljevic, Navalpakkam, Koch & Rangel. *Relative visual saliency differences induce sizable bias in consumer choice*. Journal of Consumer Psychology, 22(1), 67–74. [DOI: 10.1016/j.jcps.2011.10.002](https://doi.org/10.1016/j.jcps.2011.10.002) · [SSRN](https://papers.ssrn.com/abstract=1998433) | 后续（应用迁移） | 在快速货架选择中发现相对视觉显著性对选择偏置显著，且高认知负荷下效应更强 | 聚焦消费货架快速抉择，与“拥挤稀释显著性”构成竞争性假设张力 |
| 2013 | Orquin & Mueller Loose. *Attention and choice: A review on eye movements in decision making*. Acta Psychologica. [DOI: 10.1016/j.actpsy.2013.06.003](https://doi.org/10.1016/j.actpsy.2013.06.003) | 后续（综述） | 系统综述视觉显著性、表面尺寸、位置与任务目标如何共同塑造决策中的眼动 | 强调尺寸与位置混淆的重要性，未覆盖现代多类型数字 UI |
| 2013 | Peschel & Orquin. *A review of the findings and theories on surface size effects on visual attention*. Frontiers in Psychology. [DOI: 10.3389/fpsyg.2013.00902](https://doi.org/10.3389/fpsyg.2013.00902) | 后续（方法论关键） | 拆解表面尺寸的“几何随机命中基线”与“竞争显著性效应”，提示面积效应必须单独控制 | 需在元素级 UI 模型中落地为面积剥离与密度偏移检验 |
| 2017 | Henderson & Hayes. *Meaning-based guidance of attention in scenes as revealed by meaning maps*. Nature Human Behaviour. [DOI: 10.1038/s41562-017-0208-0](https://doi.org/10.1038/s41562-017-0208-0) | 里程碑 | 提出 **Meaning Maps**，证明在自然场景中局部语义意义对注视的解释力远超图像显著性 | 人工众包构建 Meaning Map 成本高；在 UI 中可用开源 VLM 语义标注+人工核验低成本逼近 |
| 2021 | Wolfe. *Guided Search 6.0: An updated model of visual search*. Psychonomic Bulletin & Review. [DOI: 10.3758/s13423-020-01859-9](https://doi.org/10.3758/s13423-020-01859-9) | 里程碑 | 将视觉搜索引导整合为五大来源（自下而上显著性、自上而下特征、历史、场景结构与语义、价值）并汇入优先级图 | 模型主要用于目标搜索任务，在自由浏览 UI 中的权重随拥挤度如何变化仍待实证 |

**本线技术范式小结**：早期（2001–2008）建立物理显著图及其“短寿命”时间规律；中期（2011–2017）揭示物理对比与语义/尺寸/选择历史的强混淆，建立三分注意架构与 Meaning Maps 对照法；近期（2021）在 Guided Search 6.0 优先级图框架下统合五类引导源，但缺乏真实 UI 高拥挤情境下物理通道受压制的量化检验。

---

## 时间线二：视觉拥挤测量与界面计算美学指标

这条线已建立起覆盖低层统计（Feature Congestion、Subband Entropy、Edge Density）到 UI 计算美学（AIM、UIED）的成熟测量工具箱，并在自然场景与广告/小样本网页搜索中验证了拥挤的搜索代价，但尚未与真实 UI 元素级对比显著性联动做大样本交互推断。

| 年份 | 工作（带链接） | 里程碑 / 后续 | 解决了什么 | 留下什么 |
| --- | --- | --- | --- | --- |
| 2007 | Rosenholtz, Li & Nakano. *Measuring visual clutter*. Journal of Vision. [DOI: 10.1167/7.2.17](https://doi.org/10.1167/7.2.17) · [MATLAB 代码](https://dspace.mit.edu/handle/1721.1/37593) | 里程碑 | 提出 Feature Congestion、Subband Entropy、Edge Density 三大经典拥挤指标，将拥挤界定为自然图像中“集合大小（set size）”的替代量 | 最初用于地图与自然图像，需验证其在多类型 UI 上的适用性与 Python 移植精度 |
| 2008 | Bravo & Farid. *A scale invariant measure of clutter*. Journal of Vision. [DOI: 10.1167/8.1.23](https://doi.org/10.1167/8.1.23) | 后续 | 基于多尺度图像分割提出尺度不变拥挤度指标，预测视觉搜索时间 | 对多分辨率 UI 极具参考价值，适合作为稳健性对照指标 |
| 2009 | Henderson, Chanceaux & Smith. *The influence of clutter on real-world scene search: Evidence from search efficiency and eye movements*. Journal of Vision. [DOI: 10.1167/9.1.32](https://doi.org/10.1167/9.1.32) | 里程碑 | 用眼动实证表明更高视觉拥挤显著延长真实场景搜索时间并增加注视次数 | 聚焦自然场景目标搜索，未检验单元素局部对比显著性斜率是否随拥挤衰减 |
| 2009 | Tuch, Bargas-Avila, Opwis & Wilhelm. *Visual complexity of websites: Effects on users' experience, physiology, performance, and memory*. IJHCS. [DOI: 10.1016/j.ijhcs.2009.04.002](https://doi.org/10.1016/j.ijhcs.2009.04.002) | 后续 | 证明网页视觉复杂度影响用户情绪体验、生理反应、搜索效率与记忆 | 侧重整页感知与搜索结果，缺少元素级眼动建模 |
| 2010 | Pieters, Wedel & Batra. *The Stopping Power of Advertising: Measures and Effects of Visual Complexity*. Journal of Marketing. [DOI: 10.1509/jmkg.74.5.048](https://doi.org/10.1509/jmkg.74.5.048) | 里程碑 | 区分**特征复杂度（feature complexity，损注意）**与**设计复杂度（design complexity，助注意）** | 限于静态平面广告，未拆解交互数字界面的控件语义与多时间窗动态 |
| 2010 | Beck & Lohrenz. *Evidence of Clutter Avoidance in Complex Scenes*. HFES Annual Meeting. [DOI: 10.1177/154193121005401811](https://doi.org/10.1177/154193121005401811) | 后续 | 用眼动与 C3 拥挤指标发现观察者倾向先看低拥挤区域、回避高拥挤区域 | 提示高拥挤区域本身会被回避，支持探索局部拥挤与全局拥挤的差异 |
| 2011 | Neider & Zelinsky. *Cutting through the clutter: searching for targets in evolving complex scenes*. Journal of Vision. [DOI: 10.1167/11.14.7](https://doi.org/10.1167/11.14.7) | 后续 | 用演化场景（乡村→郊区→城市）控制性地检验拥挤作为集合大小替代量对搜索效率的影响 | 仍限于模拟城市场景目标搜索 |
| 2013 | Asher, Tolhurst, Troscianko & Gilchrist. *Regional effects of clutter on human target detection performance*. Journal of Vision. [DOI: 10.1167/13.5.25](https://doi.org/10.1167/13.5.25) | 后续 | 证明**局部/区域拥挤**（目标周边不同离心率处的拥挤）比整图均值更能决定目标检测表现 | 提示本研究须同时区分整图拥挤与元素周边局部拥挤 |
| 2013 | Reinecke et al. *Predicting Users' First Impressions of Website Aesthetics with a Quantification of Perceived Visual Complexity and Colorfulness*. CHI '13. [DOI: 10.1145/2470654.2481281](https://doi.org/10.1145/2470654.2481281) | 里程碑 | 用可计算视觉复杂度与色彩丰富度高准确预测用户对网页的第一印象（500 ms 美学判断） | 因变量是整页主观美学评分，而非元素级眼动注视 |
| 2015 | Miniukovich & De Angeli. *Computation of Interface Aesthetics*. CHI '15. [DOI: 10.1145/2702123.2702575](https://doi.org/10.1145/2702123.2702575) | 里程碑 | 系统构建并验证 GUI 视觉复杂度、色彩变化、轮廓密度、图底对比、对称性等自动美学指标 | 为 UI 整图特征提供标准工具，但未用于检验眼动“显著性稀释”交互 |
| 2018 | Oulasvirta et al. *Aalto Interface Metrics (AIM): A Service and Codebase for Computational GUI Evaluation*. UIST '18 Adjunct. [DOI: 10.1145/3266037.3266087](https://doi.org/10.1145/3266037.3266087) · [服务与代码](https://interfacemetrics.aalto.fi) | 里程碑 | 开源整合 17 个 GUI 计算视觉感知与美学评估指标（含拥挤、留白、色彩等） | 偏工程评估工具集，缺少大样本眼动上的认知假设检验 |
| 2019 | Hicks & Still. *Examining the Effects of Clutter and Target Salience in an E-Commerce Visual Search Task*. HFES Annual Meeting, 63(1), 1761–1765. [DOI: 10.1177/1071181319631213](https://doi.org/10.1177/1071181319631213) | 后续（最接近实验） | 在电商网页搜索任务中人为操纵背景拥挤与目标显著性：高显著目标找得更快，拥挤增加搜索时间，**但二者没有交互作用**（与 H3 直接相关的先前零结果） | 实验室人为构造页面、单一搜索任务，生态效度与跨界面泛化受限 |
| 2020 | Xie et al. *UIED: A Hybrid Tool for GUI Element Detection*. ESEC/FSE '20. [DOI: 10.1145/3368089.3409753](https://doi.org/10.1145/3368089.3409753) | 后续（基础设施） | 结合传统视觉与深度学习检测 GUI 文本与非文本元素边界框（UEyes 分割 JSON 的基础） | 在复杂海报/艺术字上存在过分割与父子框重叠问题，需清洗规则 |

**本线技术范式小结**：拥挤度测量已从自然图像统计（Feature Congestion/Subband Entropy/多尺度分割）发展为面向 GUI 的标准化计算指标库（Miniukovich 2015、AIM 2018）；但除极少数小样本实验（Hicks & Still 2019）外，这些指标多用于预测主观美学评分或整页搜索时间，尚未用来量化元素级“显著性稀释”效应。

---

## 时间线三：UI 视觉显著性建模与眼动基准

这条线十年间完成了从百图网页集（FiWI）到千图跨类集（UEyes）、从纯静态显著图到多时长/个性化扫描路径模型（UMSI、DeepGaze III、EyeFormer）的跨越，但在“机制解释”上仍以描述性统计与模型精度评测为主。

| 年份 | 工作（带链接） | 里程碑 / 后续 | 解决了什么 | 留下什么 |
| --- | --- | --- | --- | --- |
| 2014 | Shen & Zhao. *Webpage Saliency*. ECCV '14. [DOI: 10.1007/978-3-319-10599-2_3](https://doi.org/10.1007/978-3-319-10599-2_3) | 里程碑 | 推出早期网页眼动基准 **FiWI**（149 张网页、11 人、5 秒自由观看）并指出自然图像模型在网页上失灵 | 仅覆盖桌面网页，规模较小；可作为本研究网页端外部复现候选集 |
| 2016 | Borkin et al. *Beyond Memorability: Visualization Recognition and Recall*. IEEE TVCG (MASSVIS). [DOI: 10.1109/TVCG.2015.2467732](https://doi.org/10.1109/TVCG.2015.2467732) | 里程碑 | 建立信息可视化眼动与记忆基准 MASSVIS，揭示标题与文字对注视和回忆的核心作用 | 聚焦信息图/可视化，不包含通用交互控件 |
| 2017 | Bylinskii et al. *Learning Visual Importance for Graphic Designs and Data Visualizations*. UIST '17. [DOI: 10.1145/3126594.3126653](https://doi.org/10.1145/3126594.3126653) | 里程碑 | 用深度网络预测平面设计与数据可视化的视觉重要性图 | 标注以视觉重要性众包为主，与真实眼动自由观看存在差异 |
| 2018 | Zheng, Jiao, Cao, Lau & Rynson. *Task-driven Webpage Saliency*. ECCV '18. [CVF Open Access PDF](https://openaccess.thecvf.com/content_ECCV_2018/papers/Quanlong_Zheng_Task-driven_Webpage_Saliency_ECCV_2018_paper.pdf) | 后续 | 引入任务驱动网页眼动基准与模型，量化任务指令如何改变网页注视分布 | 仅限网页端，未量化拥挤对低层显著性的调节 |
| 2020 | Fosco et al. *Predicting Visual Importance Across Graphic Design Types*. UIST '20. [DOI: 10.1145/3379337.3415825](https://doi.org/10.1145/3379337.3415825) · [arXiv:2008.02912](https://arxiv.org/abs/2008.02912) | 里程碑 | 发布 **Imp1k** 数据集与跨设计类型统一模型 **UMSI**（同时覆盖网页、移动、海报、信息图与自然图） | 属于黑箱预测模型；适合作为本研究增量效度对照基准（而非主模型协变量） |
| 2020 | Leiva et al. *Understanding Visual Saliency in Mobile User Interfaces*. MobileHCI '20. [arXiv:2101.09176](https://arxiv.org/abs/2101.09176) · [项目页](https://userinterfaces.aalto.fi/mobile-saliency) | 里程碑（直接起点） | 采集 30 人、193 张移动 UI 眼动数据；发现颜色/尺寸等低层特征作用弱，**事后猜测“全都抢眼就都不抢眼”** | 仅移动端且未检验拥挤调节交互；是最重要的移动端外部复现候选集 |
| 2021 | Linardos, Kümmerer, Press & Bethge. *DeepGaze IIE: Calibrated Prediction in and Out-of-Domain for State-of-the-Art Saliency Modeling*. ICCV '21. [DOI: 10.1109/ICCV48922.2021.01268](https://doi.org/10.1109/ICCV48922.2021.01268) | 里程碑 | 提出校准良好的多骨干深度显著性模型，具有极强跨域泛化能力 | 预测自然图像为主，可作为本研究通用深度显著性对照模型 |
| 2022 | Kümmerer, Bethge & Wallis. *DeepGaze III: Modeling free-viewing human scanpaths with deep learning*. Journal of Vision. [DOI: 10.1167/jov.22.5.7](https://doi.org/10.1167/jov.22.5.7) | 里程碑 | 深度建模自由观看扫描路径与注视历史转移，推进动态时间进程预测 | 主要在自然图像训练，未针对 UI 语义角色与拥挤机制做推断 |
| 2023 | Jiang et al. *UEyes: Understanding Visual Saliency across User Interface Types*. CHI '23. [DOI: 10.1145/3544548.3581096](https://doi.org/10.1145/3544548.3581096) · [Zenodo 8010312](https://zenodo.org/record/8010312) · [代码](https://github.com/YueJiang-nj/UEyes-CHI2023) | 里程碑（本研究主数据） | 发布 **UEyes**（62 人、1,980 张图、4 类界面、1/3/7 秒多时长显著图、原始注视日志与 UIED/人脸分割）；揭示左上偏置、文字优势与短时亮色优势 | 以跨界面描述性分析与模型基准为主，**未做元素级拥挤度×显著性多层级交互检验** |
| 2024 | Jiang et al. *UEyes: An Eye-Tracking Dataset across User Interface Types*. [arXiv:2402.05202](https://arxiv.org/abs/2402.05202) | 后续（数据论文） | 补充 UEyes 数据采集规范细节（Gazepoint GP3 60 Hz、1920 × 1200 显示器、7 秒自由观看） | 每图精确观看人数分布及坐标缩放细节仍需 T1 从原始文件核实 |
| 2024 | Jiang et al. *EyeFormer: Predicting Personalized Scanpaths with Transformer-Guided Reinforcement Learning*. UIST '24. [DOI: 10.1145/3654777.3676436](https://doi.org/10.1145/3654777.3676436) | 里程碑 | 用 Transformer + 强化学习在 UEyes 等数据上预测个性化 UI 扫描路径 | 属于预测/生成范式，不回答拥挤如何调节认知通道权重的理论问题 |
| 2024 | Das et al. *HCEye: Visual Highlighting and Cognitive Load*（暂按起点文献简称；[arXiv:2404.14232](https://arxiv.org/abs/2404.14232)） | 后续 | 27 人、150 张网页，考察视觉高亮与认知负荷对网页注意的影响 | 可作为高负荷/高亮情境下的外部复现或对照讨论文献（需 T1 核查数据开放粒度） |

**本线技术范式小结**：UI 眼动基准已跨过规模门槛（UEyes 达 1,980 张跨 4 类界面且开源原始 60 Hz 日志与元素框），深度学习预测也已推进至个性化扫描路径（EyeFormer）；但**从大规模 UI 眼动数据反推可证伪认知机制（尤其拥挤调节效应）的研究仍明显滞后于预测模型**。

---

## 时间线四：视觉语言模型模拟人类视觉注意

这条线是 2024–2026 年的新兴热点，重点探索多模态大模型（VLM）能否对齐或零样本模拟人类注视；它与本研究的目标形成鲜明互补——**该线问“AI 像不像人”，本研究问“人在拥挤界面下怎么看”，并只用开源 VLM 做透明可核验的元素语义标注工具**。

| 年份 | 工作（带链接） | 里程碑 / 后续 | 解决了什么 | 留下什么 |
| --- | --- | --- | --- | --- |
| 2024 | Yan, Wang, Ji, Wang, Duan & Ma. *Voila-A: Aligning Vision-Language Models with User's Gaze Attention*. NeurIPS '24. [arXiv:2401.09454](https://arxiv.org/abs/2401.09454) | 里程碑 | 提出 Voila Perceiver 与 gaze 对齐数据管线，将人类注视轨迹融入 VLM 交互注意力机制 | 面向自然场景/AR 交互，不研究 UI 设计特征与拥挤对人类注意的调节 |
| 2026 | *UIGaze: How Closely Can VLMs Approximate Human Visual Attention on User Interfaces?* [arXiv:2604.26352](https://arxiv.org/abs/2604.26352) | 里程碑（需严格区隔） | 在 UEyes 上评测 9 个主流 VLM 的零样本 UI 注视预测能力；发现 VLM 与人类呈中等对齐、随观看时长（至 7 秒）提升、且在**高密度竖屏移动界面上显著落后于宽裕桌面布局** | 回答“AI 能否模拟人”，不做人类认知假设检验；但**其“高密度移动端 VLM 失效”发现恰好侧面呼应本研究对高拥挤竞争机制的关注** |

**本线技术范式小结**：VLM 正在成为模拟与评测 UI 注意的新范式，但现有工作聚焦“模型评测与对齐”（UIGaze、Voila-A）。本研究应明确与 UIGaze 切割定位：我们不评测 VLM 预测眼动的能力，而是借助开源 VLM（配合 400 样本人工核验）解决大规模 UI 元素语义编码的测量瓶颈，服务于心理学假设检验。

---

## 按里程碑任务归类的代表性 pipeline

| 里程碑任务 | 代表性 pipeline | 代表论文 |
| --- | --- | --- |
| M0 视觉拥挤与美学量化 | 图像多尺度滤波/色彩空间统计 → Feature Congestion / Subband Entropy / AIM 17 项指标 | Rosenholtz et al. (2007)；Miniukovich & De Angeli (2015)；Oulasvirta et al. (2018) |
| M1/M2 UI 显著性与扫描路径预测 | UI 截图 → CNN/Transformer 编码（UMSI / DeepGaze / EyeFormer）→ 像素级显著图或眼跳序列 | Fosco et al. (2020)；Jiang et al. (2023)；Jiang et al. (2024) |
| M2（新范式）VLM 零样本注意模拟 | UI 截图 + 坐标提示词 → 零样本 VLM 输出注视坐标 → 高斯核平滑成显著图 → 与 UEyes 计算 CC/SIM/KL | UIGaze (2026) |
| **M3 机制推断与可解释验证（本研究）** | UEyes 原始 60 Hz 注视日志 + UIED 元素框 → 局部特征对比 + 整图/局部拥挤度 + 开源 VLM 语义角色（人工 κ 核验）→ 互斥时间片 GLMM / GAMM 统计推断 + 分组交叉验证 LightGBM/SHAP 非参数交叉印证 + 外部数据集复现 | **本研究（拟投 *Behavioral Sciences* Cognition）** |

---

## 难点—解法树

当前 UI 眼动预测已有成熟深度解法，但在**大规模真实 UI 眼动数据的认知因果/机制推断**上，存在 5 个核心方法学难点，其中 3 项可借用邻域（自然场景心理学、混合效应统计、因果可解释 ML）的成熟内核迁移解决，2 项在 UI 领域仍属空白。

| 难点 | 现有解法 | 来自 | 在本方向上的空白 | 别的数据域里有没有同内核的解法 |
| --- | --- | --- | --- | --- |
| 1. 物理显著性与语义重要性内生纠缠（设计师让重要元素更显眼） | Meaning Maps 众包语义评分 + 偏相关/分层回归控制 | Henderson & Hayes (2017)；Tatler et al. (2011) | 真实 UI 元素语义角色复杂，千图级人工众包成本极高，尚无大规模“VLM 编码 + 人工 κ 校验 + 同角色内分层”标准管线 | 自然场景领域有 Meaning Maps；文本/社会科学已有 LLM 辅助标注 + 人工一致性校验范式 |
| 2. 表面面积几何命中偏差与 UI 嵌套重叠框 | 控制表面尺寸或计算单位面积注视密度；去重叶节点规则 | Peschel & Orquin (2013)；Xie et al. (2020) | UEyes 分割 JSON 含大量父子容器嵌套框，尚无统一清洗与叶节点归属基线 | 商业包装/货架眼动研究已区分面积基线暴露与显著性增益 |
| 3. 显著性效应的时间动态衰减与累积窗口非独立 | 互斥时间片 / 眼跳序数分层 / 离散时间生存分析（cloglog） | Donk & van Zoest (2008)；生存分析文献 | UI 眼动基准通常只给 1/3/7s 累积显著图，直接堆叠建模会破坏独立性 | 生物统计与实验心理学已有成熟的离散时间风险模型（discrete-time hazard） |
| 4. 跨被试 × 跨刺激高维交互模型的 I 类错误膨胀与非线性关系 | 节俭最大随机效应（Matuschek 2017）+ GAMM 平滑交互 + 留出折 SHAP 交互值 | Barr et al. (2013)；Matuschek et al. (2017) | UI 眼动研究普遍只做汇总显著图指标比较，极少在元素×观看者多层结构上同时做参数与非参数交互印证 | 心理语言学已标准化最大/节俭随机效应降阶流程 |
| 5. 拥挤调节显著性的真实边界（稀释 vs 高负载锚定） | 小样本电商搜索实验或自然场景搜索反应时 | Hicks & Still (2019)；Milosavljevic et al. (2012) | **跨 4 类真实 UI、1,980 张图、多时间窗的系统竞争性假设检验尚属空白** | 视觉搜索与消费决策领域分别提供了相反的理论预期，恰好构成竞争性检验基础 |

---

## 候选课题

| 候选 | 设定（输入 → 输出） | 要解决的问题或 failure case | 来源 |
| --- | --- | --- | --- |
| **C1（当前主选）：真实 UI 中的显著性稀释及其时间进程** | UEyes（1,980 图、4 类 UI、62 人 60 Hz 原始日志）→ 显著性 × 拥挤度 × 时间片交互效应估计 + SHAP 非参数印证 + 外部复现 | 正式检验 Leiva 等（2020）“全都抢眼就都不抢眼”的事后猜测，破解其是否成立、何时成立、跨界面如何分化 | 视野六问 + 工程/设计实践痛点 |
| C2：局部 vs 全局视觉拥挤对 UI 注意引导的机制拆解 | 元素周边局部拥挤 + 整图拥挤 + 语义角色 → 元素注视概率与首次注视风险 | 验证 Asher et al. (2013) 的区域拥挤效应是否主导 UI 显著性稀释（可作为 C1 的深层机制子分析） | 难点—解法树（自然场景内核迁移） |
| C3：为什么 VLM 在高拥挤移动 UI 上偏离人类注视？ | UEyes + 多个开源 VLM 注意/坐标输出 → 人类与 VLM 在高/低拥挤界面上的显著性稀释斜率对比 | 拆解 UIGaze (2026) 发现的“高密度移动端 VLM 失效”背后的认知机制原因 | Failure case（UIGaze 2026） |

---

## 按四种情况判断

四种情况的定义引用自彭思达选题课件（[research_topic_selection.pdf](https://pengsida.net/files/research_topic_selection.pdf)）：

1. “同样输入输出的任务，已经有了不错的解决方案，只是有些地方做得还不够好。”
2. “输入或输出有所变化的任务，已经有了不错的解决方案。或者在多个完全不同 data domain、技术问题内核相同的任务中，都有了不错的类似解决方案。”
3. “只有少数一两个完全不同 data domain、技术问题内核相同的任务，有不错的解决方案。”
4. “在各个不同领域的任务中，虽然有类似的技术问题，但都没有较好的解决方案。”

*(注：彭思达课件只指出“不同问题的创新空间区别很大”，未给四种情况排优劣顺序；下表结合心理学期刊定位与本项目约束作出我们自己的判断。)*

| 候选 | 属于哪种情况 | 理由 | 与已有工作的区别类型 | 初步结论 |
| --- | --- | --- | --- | --- |
| **C1：真实 UI 显著性稀释与时间进程** | **情况 2（向情况 3 过渡）** | 在自然场景搜索和平面广告领域已有类似的拥挤×显著性/复杂度分析内核，但在**跨 4 类真实数字界面（含控件语义与多时间片）**的大规模眼动数据上从未做过系统可证伪检验，且面临独特的 UI 内生混淆与嵌套结构挑战 | 在更大规模、新生态情境中正式检验并划定已有猜想的边界条件（tests & generalizes + reframes as competing hypotheses） | **优先（主论文核心）**：高度契合 *Behavioral Sciences* Cognition 栏目，数据与算力完备，避开了拥挤的 CV/VLM 刷榜赛道 |
| C2：局部 vs 全局拥挤机制拆解 | 情况 2 | 自然场景视觉搜索（Asher et al., 2013）已有成熟区域拥挤范式，直接迁移至 UI 元素层 | 跨数据域机制细化 | **备选 / 并入 C1 机制分析**：单立一篇体量偏薄，并入 C1 作为机制检验与稳健性分析价值最大 |
| C3：高拥挤 UI 下人类与 VLM 显著性稀释差异 | 情况 3 | 仅 UIGaze (2026) 刚揭示高密度移动端失效现象，尚未有机制层拆解 | 剖析最新 SOTA/VLM 的 failure case | **暂不作为本篇主线（留作下一篇 HCI/AI 论文）**：本篇投心理学期刊 *Behavioral Sciences*，写 AI 与人对比容易偏离“认知机制”定位且与 UIGaze 正面撞车 |

---

## 检索日志

| 日期 | 查询关键词（摘要） | 来源 / 数据库 | 核实收获 |
| --- | --- | --- | --- |
| 2026-12-02 | `"UEyes" "Understanding Visual Saliency across User Interface Types" Jiang CHI 2023` | Google / Semantic Scholar / arXiv / GitHub | 核实 Jiang et al. (2023) CHI DOI `10.1145/3544548.3581096` 与 arXiv:2402.05202 |
| 2026-12-02 | `"Understanding Visual Saliency in Mobile User Interfaces" Leiva MobileHCI 2020` | Google / arXiv / Aalto | 核实 Leiva et al. (2020) arXiv:2101.09176 与 30 人/193 图项目页 |
| 2026-12-02 | `"UIGaze" "UEyes" visual attention VLM 2026 arxiv` & `VLM scanpath saliency user interface 2024 2025 2026` | arXiv / NeurIPS | 核实 UIGaze (2026, arXiv:2604.26352) 与 Voila-A (Yan et al., NeurIPS 2024, arXiv:2401.09454) |
| 2026-12-02 | `Henderson Hayes 2017 Meaning maps` / `Donk van Zoest 2008` / `Wolfe 2021 Guided Search 6.0` / `Awh Belopolsky Theeuwes 2012` / `Itti Koch 2001` / `Fecteau Munoz 2006` / `Lavie 2005` / `Tatler 2011` / `Parkhurst 2002` | PubMed / DOI / Nature / TiCS / JOV | 全部 9 篇认知注意里程碑文献核实作者、年份、期刊与官方 DOI |
| 2026-12-02 | `Rosenholtz 2007` / `Bravo Farid 2008` / `Henderson Chanceaux Smith 2009` / `Neider Zelinsky 2011` / `Asher Tolhurst 2013` / `Pieters Wedel Batra 2010` / `Hicks Still 2019` | JOV / SAGE / Journal of Marketing / PubMed | 核实全部视觉拥挤与复杂度经典文献及最接近电商实验的完整作者与 DOI |
| 2026-12-02 | `Miniukovich De Angeli 2015` / `Oulasvirta 2018 AIM` / `Reinecke 2013` / `Tuch 2009` / `Xie 2020 UIED` / `Shen Zhao 2014 FiWI` / `Bylinskii 2017` / `Fosco 2020 UMSI` / `Zheng 2018` / `Borkin 2016 MASSVIS` / `Linardos 2021 DeepGaze IIE` / `Kümmerer 2022 DeepGaze III` / `Jiang 2024 EyeFormer` | ACM DL / CVF / IEEE / Springer / arXiv | 核实全部 GUI 美学指标、UI 眼动基准与深度显著性模型 DOI / 开放获取链接 |
| 2026-12-02 | `Milosavljevic 2012` / `Peschel Orquin 2013` / `Orquin Mueller Loose 2013` / `Barr 2013 Keep it maximal` / `Matuschek 2017` | ScienceDirect / Frontiers / JML | 核实尺寸效应、消费竞争显著性与混合模型随机效应方法学核心 DOI |

| 2026-12-03 | Crossref REST API 精确复核 Milosavljevic et al. (2012) 与 Beck & Lohrenz (2010) DOI | Crossref API / Google | 核实 Milosavljevic 2012 正确 DOI 为 `10.1016/j.jcps.2011.10.002`、Beck & Lohrenz 2010 DOI 为 `10.1177/154193121005401811` |

---

## 未核实事项与下一步

**未核实事项**：
- “尚未见跨多类真实 UI 大规模眼动数据检验显著性×拥挤×时间三阶交互”是基于 2026-12-02 针对 Google / arXiv / PubMed / ACM / JOV 的关键词检索结果；写作前需在 Web of Science 与 Google Scholar 对 Leiva et al. (2020) 和 Jiang et al. (2023) 的前向施引文献（cited-by list）做一次全面排查，确认无遗漏的同期工作。
- Das et al. (2024) HCEye（[arXiv:2404.14232](https://arxiv.org/abs/2404.14232)）及 FiWI（Shen & Zhao, 2014）、Leiva et al. (2020) 的具体数据集下载许可证与是否包含逐人原始注视点，待 T1 实测核查。
- 所有纳入本树的文献均核对了书目信息与核心结论摘要，具体统计量与实验参数在论文写作（T10）直接引用前须核对 PDF 原文。

**下一步**：
- [ ] 请 Claude 从本树中随机抽查 10 条引用链接，完成 G1 验收。
- [ ] 结合 G0 第 1 轮审阅意见与本树「难点—解法树」，修订 `docs/RESEARCH_PLAN.md` 升级至下一版本。
- [ ] 在 T1 同步排查 Mobile UI Saliency、FiWI、HCEye 等外部复现候选数据集的许可证与数据粒度。
