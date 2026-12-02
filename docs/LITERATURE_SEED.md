# 起点文献（Claude 已核实可访问）

> 这是方案起草时用到的文献，供 Gemini 做文献树（G1）时作为起点。完整文献树写在 `docs/LITERATURE_TREE.md`。

## 主数据与直接相关

| 文献 | 要点 | 链接 |
| --- | --- | --- |
| Jiang et al. (2023). UEyes: Understanding Visual Saliency across User Interface Types. CHI '23 | 主数据：62 人、1,980 张、四类界面；左上偏置、文字比图片更吸引注意、亮色在短时间内略吸引注意 | [ACM](https://doi.org/10.1145/3544548.3581096)、[数据 Zenodo 8010312](https://zenodo.org/record/8010312)、[代码](https://github.com/YueJiang-nj/UEyes-CHI2023) |
| Jiang et al. (2024). UEyes: An Eye-Tracking Dataset across User Interface Types（arXiv 2402.05202） | 数据采集细节：7 秒自由观看、Gazepoint GP3 60 Hz、1920 × 1200 显示器 | [arXiv](https://arxiv.org/abs/2402.05202) |
| Leiva et al. (2020). Understanding Visual Saliency in Mobile User Interfaces. MobileHCI '20 | 30 人、193 张移动界面；颜色、尺寸影响弱，"全都抢眼就都不抢眼"；外部复现候选数据 | [arXiv](https://arxiv.org/abs/2101.09176)、[项目页](https://userinterfaces.aalto.fi/mobile-saliency) |
| UIGaze (2026). How Closely Can VLMs Approximate Human Visual Attention on User Interfaces? | 在 UEyes 上评测 9 个视觉语言模型模拟注意；需与本研究区分 | [arXiv](https://arxiv.org/abs/2604.26352) |

## 视觉拥挤与计算指标

| 文献 | 要点 | 链接 |
| --- | --- | --- |
| Rosenholtz, Li & Nakano (2007). Measuring visual clutter. Journal of Vision | Feature Congestion、Subband Entropy、Edge Density；拥挤作为自然图像中集合大小的替代量 | [PubMed](https://pubmed.ncbi.nlm.nih.gov/18217832)、[MATLAB 代码](https://dspace.mit.edu/handle/1721.1/37593) |
| Oulasvirta et al. (2018). Aalto Interface Metrics (AIM). UIST '18 Adjunct | 17 个界面计算指标的开源服务与代码库 | [服务与代码](https://interfacemetrics.aalto.fi) |
| Miniukovich & De Angeli（视觉复杂度与美学的自动指标） | 视觉拥挤、对称、轮廓密度、图底对比、色彩变化等指标 | 待 Gemini 补全原文链接 |

## 拥挤、显著性与注意（实验研究）

| 文献 | 要点 | 链接 |
| --- | --- | --- |
| Examining the Effects of Clutter and Target Salience in an E-Commerce Visual Search Task (HFES 2019) | 人为操纵背景拥挤，考察拥挤与目标显著性 | [SAGE](https://journals.sagepub.com/doi/10.1177/1071181319631213) |
| Das et al. (2024). HCEye: visual highlighting and cognitive load | 27 人、150 张网页；高亮与认知负荷对注意的影响 | [arXiv](https://arxiv.org/abs/2404.14232) |
