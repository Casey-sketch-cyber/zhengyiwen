# T4 整图层视觉拥挤度与视觉复杂度特征报告（整图阶段）

- **日期**：2026-12-07
- **执行者**：Gemini（在 Google Colab 运行时 `runtimes/cadr-e6-cal-8f6fd9d9` 独立会话 `zhengyiwen-p2` 执行参考核对、全量 1,980 张图分片计算与 100 张图分辨率敏感性检验；本地完成单元测试、SHA-256 校验与诊断图绘制）
- **核心代码与脚本**：
  - 特征实现：[src/features/image_clutter.py](../src/features/image_clutter.py)
  - 批处理脚本：[scripts/run_t4_image_clutter.py](../scripts/run_t4_image_clutter.py)
  - 诊断图脚本：[scripts/plot_t4_diagnostics.py](../scripts/plot_t4_diagnostics.py)
  - 单元测试：[tests/test_image_clutter.py](../tests/test_image_clutter.py)
- **数据与清单**：
  - 全量特征表（本地持久化，不入 Git）：`data/interim/ueyes_image_clutter.parquet`（1,980 行 × 34 列，514,321 字节，SHA-256 `7a293b890c34d9382ed3370c81084f1208ea1e2a46923e2551bee1e8bb02c885`）
  - 校验清单：[outputs/manifest/t4_image_clutter_checksums.json](../outputs/manifest/t4_image_clutter_checksums.json)
  - 汇总表：[T4_rosenholtz_reference_check.csv](T4_rosenholtz_reference_check.csv)、[T4_image_clutter_summary.csv](T4_image_clutter_summary.csv)、[T4_image_clutter_corr.csv](T4_image_clutter_corr.csv)、[T4_resolution_sensitivity.csv](T4_resolution_sensitivity.csv)

---

## 0. 阶段范围说明（遵循关口 1b 并行授权边界）

按 `docs/reviews/claude-gate1b-review.md` 与 `docs/TASKS.md` 规定，在关口 **T1c-r（PR #9）** 审查通过前，本 PR 仅完成**不依赖元素框的 T4 整图层拥挤度与复杂度指标**：
1. Rosenholtz, Li, & Nakano (2007) **Feature Congestion（主拥挤度 `clutter_z` 及其三通道分量）** 与 **Subband Entropy** 的向量化移植与参考实现核对（要求相对误差 `< 5%`）；
2. **Edge Density**（Canny 边缘像素占比）与 **Bravo & Farid (2008) 多尺度图分割拥挤**；
3. **AIM（Aalto Interface Metrics）及方案 6.3 节整图复杂度指标**（色彩丰富度、留白比例、主背景占比、JPEG/PNG 压缩复杂度、左右对称性、视觉平衡度、亮度与饱和度统计）；
4. 全量 **1,980 张 UEyes 图像** 计算、呈现视角分辨率敏感性对照（100 张分层抽样）与整图层共线性（VIF）预检。

**待 T1c-r（PR #9）审查通过后继续补完的 T4 元素耦合项**（不在本 PR 中抢跑）：
- 基于 `compute_feature_congestion(..., return_maps=True)` 像素级 `fc_map` 计算**元素周边环带拥挤**；
- 联合 T2 元素层局部对比计算**全变量 VIF < 5 检验**；
- 深度显著性模型（UMSI++ / DeepGaze IIE）整图预测及元素层均值汇总；
- 用最终 `salience_z`（T2）与 `clutter_z`（T4）在 T1c-r 扩大基准（2,284 图 / 60,374 元素）上重估候选 A/B 选择函数与检出概率模型（替换 T1c 代理版供 T7 IPW 使用）。

---

## 1. Rosenholtz (2007) 移植核对（相对误差 < 5% 验收）

### 1.1 参考实现与加速设计
- **官方参考基线**：Aalto University AIM2 开源移植 [`kargaranamir/visual-clutter`](https://github.com/kargaranamir/visual-clutter)（MIT 许可证，精确移植自 Rosenholtz, Li, & Nakano 2007 MATLAB `VisualClutterJune07` 并内置原始示例图 `tests/test.jpg`、`tests/test2.jpg`）。
- **关键精度要点**：原 MATLAB `RGB2Lab.m` 将 `[0, 1]` 线性 sRGB 转为 D65 XYZ 后直接除以 `(95.047, 100.000, 108.833)`（未先乘 100），使其 L/a/b 通道与正则项 `deltaL2 = 0.0007²`、`deltaa2 = 0.1²`、`deltab2 = 0.05²` 及通道权重 `0.2088 / 0.0660 / 0.0269` 精确匹配。我们在 `_rgb_to_rosenholtz_lab` 中严格复现该口径。
- **无损向量化加速**：将原实现中纯 Python 嵌套循环（`collapse` 逐像素取最大值、`histc` 逐像素累计数）及慢速 2D 卷积（1D 核调用 `scipy.signal.convolve2d`）改写为 1D 可分离 `RRoverlapconv`（结合 `cv2.filter2D` SIMD 快速路径）、`@lru_cache` 缓存四方向二阶导数滤波器、NumPy `np.maximum` 跨尺度坍缩与 `np.bincount` 直方图熵；在 Colab 环境下直接复用 `pyrtools` 的 `GaussianPyramid`、`upConv` 与 `SteerablePyramidFreq`，在未安装 `pyrtools` 的本地环境自动回退至纯 NumPy/SciPy 等价实现以保障跨平台单元测试。

### 1.2 六图数值核对结果（2 张官方示例图 + 4 张真实 UEyes 界面图）

完整记录见 [T4_rosenholtz_reference_check.csv](T4_rosenholtz_reference_check.csv)：

| 图像 | 来源 | 尺寸 (W×H) | 参考 FC | 移植 FC | FC 相对误差 | 参考 SE | 移植 SE | SE 相对误差 | `fc_map` Pearson r | 加速比 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rosenholtz_test.jpg` | 官方示例 | 450×450 | 3.229508 | 3.229508 | **2.75e-14%** | 3.609643 | 3.609643 | **0.0%** | **1.000000** | **13.5×** |
| `rosenholtz_test2.jpg` | 官方示例 | 725×491 | 5.424302 | 5.424302 | **2.08e-10%** | 3.392667 | 3.392667 | **0.0%** | **1.000000** | **13.6×** |
| `15ac57.png` | UEyes desktop | 960×540 | 2.055547 | 2.055547 | **4.32e-14%** | 3.480120 | 3.480120 | **0.0%** | **1.000000** | **8.6×** |
| `c02580.jpg` | UEyes mobile | 338×600 | 3.735497 | 3.735497 | **2.97e-10%** | 2.193469 | 2.193469 | **0.0%** | **1.000000** | **15.1×** |
| `abc926.png` | UEyes poster | 301×600 | 6.106787 | 6.106787 | **2.76e-11%** | 3.676013 | 3.676013 | **0.0%** | **1.000000** | **9.7×** |
| `6e6737.png` | UEyes web | 540×600 | 6.059281 | 6.059281 | **1.74e-09%** | 3.533647 | 3.533647 | **0.0%** | **1.000000** | **14.3×** |

**验收结论**：全部 6 张核对图的 FC 相对误差均 `< 2 × 10⁻⁹%`（像素级 `fc_map` 相关系数 `1.000000`），SE 相对误差均为 `0.0%`，远远满足 T4 要求的 `< 5%` 相对误差门槛，同时实现 `8.6×–15.1×` 提速。

---

## 2. 呈现视角尺度标准化与分辨率敏感性检验

### 2.1 尺度选择理由
UEyes 原始图像分辨率差异极大：`poster` 宽跨度 `280–5,636 px`（最高 2,649 万像素），`mobile` 多为 `1080×1920`，而 `web` 中位数为 `1200×800`。但据 T1 核查，UEyes 眼动实验将**全部 1,980 张图等比缩放适配至 `1920×1200` 显示器呈现**（24 英寸屏、57.5 cm 视距，约 `39.4 px/deg`）。由于 Feature Congestion 与 Edge Density 的滤波器半径以像素为单位（如 `contrast_filt_sigma = 1 px`、`color_pool_sigma = 3 px`），若直接在原生像素尺度计算，高分辨率海报与竖屏手机的单位像素视角会显著小于网页，从而在不同界面类型间引入纯像素密度的系统混淆。

因此，主口径采用 **UEyes 呈现视口的精确 `0.5×` 等比缩放（`viewport = 960×600`）**：
- 所有 1,980 张图在 4 类界面间具有**完全一致的视网膜视角尺度（约 `19.7 px/deg`）**，与 Rosenholtz et al. (2007) 原始论文的刺激尺寸与视角密度（20–30 px/deg）直接对齐；
- 消除 2,600 万像素极端海报的分辨率畸变与内存膨胀。

### 2.2 分辨率敏感性对照（n = 100 分层抽样，每类 25 张，seed = 42）
在 100 张分层抽样图上比较主口径 `viewport 960×600` 与不放大截断口径 `native cap max_side=1280`（详见 [T4_resolution_sensitivity.csv](T4_resolution_sensitivity.csv) 与诊断图 Panel D）：

| 指标 | 全局 Pearson r | 全局 Spearman ρ | 主口径均值 (`vp960`) | 原生截断均值 (`nat1280`) |
| --- | ---: | ---: | ---: | ---: |
| `feature_congestion` | **0.9649** | **0.9702** | 5.0611 | 4.6683 |
| `subband_entropy` | **0.9959** | **0.9937** | 2.9009 | 2.9100 |
| `edge_density` | **0.9423** | **0.9538** | 0.0768 | 0.0649 |
| `bravo_farid_clutter` | **0.9985** | **0.9978** | 4.6239 | 4.6286 |
| `colorfulness` | **0.9998** | **0.9996** | 49.9892 | 50.2978 |
| `whitespace_ratio` | **0.9666** | **0.9717** | 0.6967 | 0.7417 |
| `jpeg_complexity_ratio` | **0.9364** | **0.9488** | 0.0599 | 0.0514 |

按界面类型拆分 `feature_congestion` 两种口径：
- `desktop`：`r = 0.9918`、`ρ = 0.9900`（`4.321` vs `4.131`）
- `mobile`：`r = 0.9881`、`ρ = 0.9608`（`4.525` vs `3.780`）
- `poster`：`r = 0.9652`、`ρ = 0.9577`（`5.640` vs `5.364`）
- `web`：`r = 0.9898`、`ρ = 0.9792`（`5.758` vs `5.398`）

**关键发现**：在每类界面内部两种口径的相关性极高（`r = 0.965–0.992`），但 `mobile` 在原生截断口径下均值系统偏低 `0.75`（因 `1080×1920` 竖屏原生像素密度高于 `web`，截断到 `720×1280` 仍比实验呈现的 `1200 px` 高度比例多出高像素平滑效应）。这从实证上印证了采用呈现视角标准化 `viewport = 960×600` 作为主口径的必要性。

---

## 3. 全量 1,980 张 UEyes 图像整图拥挤度分布

全量特征表 `data/interim/ueyes_image_clutter.parquet` 共 **1,980 行 × 34 列**，四类界面严格均衡（各 495 张），**缺失值 = 0**。主拥挤度 `clutter_z` 按全样本标准化（`Feature Congestion mean = 4.8692, SD = 1.8471`）。完整分类型统计见 [T4_image_clutter_summary.csv](T4_image_clutter_summary.csv)。

### 3.1 核心指标均值 ± 标准差（中位数）

| 指标 | 全局 (N=1,980) | desktop (n=495) | mobile (n=495) | poster (n=495) | web (n=495) |
| --- | --- | --- | --- | --- | --- |
| **Feature Congestion (FC)** | **4.87 ± 1.85** (4.72) | 4.01 ± 1.48 (3.76) | 4.60 ± 1.57 (4.28) | 5.38 ± 2.34 (5.33) | **5.48 ± 1.46** (5.42) |
| `fc_color` | 0.189 ± 0.107 (0.170) | 0.156 ± 0.084 (0.145) | 0.160 ± 0.093 (0.139) | 0.229 ± 0.137 (0.209) | 0.211 ± 0.086 (0.208) |
| `fc_contrast` | 0.097 ± 0.049 (0.093) | 0.075 ± 0.040 (0.067) | 0.097 ± 0.044 (0.089) | 0.101 ± 0.058 (0.099) | 0.116 ± 0.042 (0.116) |
| `fc_orientation` | 0.067 ± 0.020 (0.064) | 0.057 ± 0.016 (0.055) | 0.064 ± 0.016 (0.061) | 0.074 ± 0.026 (0.072) | 0.073 ± 0.015 (0.073) |
| **Subband Entropy (SE)** | **2.87 ± 0.72** (2.99) | 2.79 ± 0.69 (2.87) | 2.48 ± 0.61 (2.48) | 3.03 ± 0.81 (3.29) | **3.18 ± 0.55** (3.28) |
| **Edge Density (ED)** | **0.073 ± 0.039** (0.068) | 0.065 ± 0.037 (0.058) | 0.061 ± 0.034 (0.052) | **0.087 ± 0.048** (0.083) | 0.078 ± 0.029 (0.077) |
| **Bravo & Farid Clutter** | **4.61 ± 0.50** (4.70) | 4.58 ± 0.47 (4.63) | 4.53 ± 0.39 (4.54) | 4.53 ± 0.64 (4.76) | **4.81 ± 0.38** (4.87) |
| `bf_regions_mean` | 116.5 ± 48.8 (115.0) | 113.8 ± 48.5 (109.0) | 102.0 ± 37.8 (95.6) | 115.8 ± 57.3 (121.2) | 134.6 ± 43.8 (134.4) |
| **Colorfulness (AIM)** | **48.4 ± 28.7** (44.0) | 43.1 ± 28.7 (37.8) | 45.0 ± 29.6 (39.0) | **55.6 ± 28.9** (52.5) | 50.1 ± 25.9 (45.8) |
| **Whitespace Ratio** | **0.713 ± 0.149** (0.732) | 0.737 ± 0.149 (0.767) | **0.766 ± 0.123** (0.799) | 0.658 ± 0.179 (0.661) | 0.690 ± 0.112 (0.693) |
| `bg_dominant_ratio` | 0.485 ± 0.242 (0.468) | 0.462 ± 0.271 (0.420) | 0.534 ± 0.208 (0.545) | 0.477 ± 0.272 (0.455) | 0.466 ± 0.201 (0.430) |
| `jpeg_complexity_ratio` | 0.057 ± 0.025 (0.055) | 0.049 ± 0.021 (0.046) | 0.051 ± 0.021 (0.046) | 0.067 ± 0.031 (0.067) | 0.063 ± 0.019 (0.062) |
| `png_complexity_ratio` | 0.239 ± 0.149 (0.214) | 0.227 ± 0.166 (0.191) | 0.172 ± 0.112 (0.132) | 0.313 ± 0.171 (0.287) | 0.244 ± 0.100 (0.236) |
| `symmetry_lr` | 0.872 ± 0.086 (0.883) | 0.865 ± 0.088 (0.884) | **0.926 ± 0.069** (0.948) | 0.846 ± 0.093 (0.857) | 0.850 ± 0.068 (0.855) |
| `visual_balance` | 0.844 ± 0.126 (0.876) | **0.881 ± 0.116** (0.920) | 0.854 ± 0.110 (0.875) | 0.821 ± 0.133 (0.862) | 0.818 ± 0.134 (0.847) |

### 3.2 界面类型特征与极端样例核查
- **界面类型梯度**：`web` 与 `poster` 整体最拥挤（FC 中位数 `5.42` 与 `5.33`），其中 `poster` 内部变异最大（IQR `3.60`，跨度 `1.35–14.87`，同时包含极简纯底海报与高密度拼贴海报）；`mobile` 处于中等偏低拥挤度，具有最高留白比例（`0.766`）与最高左右对称性（`0.926`）；`desktop` 因大面积扁平软件画布与窗口留白，整体 FC 均值最低（`4.01`）。
- **极端值合理性**：
  - 最高 FC 前 5 图均为超密集信息图/拼贴海报与密集网格手机页：`e277d3.jpg`（poster, FC `14.87`, SE `4.63`, 留白 `0.245`）、`7c352d.jpg`（poster, FC `13.64`）、`01d4b9.jpg`（poster, FC `12.64`, 留白 `0.185`）、`509783.jpg`（mobile, FC `12.45`）、`e663f9.png`（poster, FC `11.81`）；
  - 最低 FC 前 5 图均为极简纯色底海报/留白率超 92% 的移动页，接近 Rosenholtz (2007) 理论空白画布下界 `1.248`：`dba9fe.png`（poster, FC `1.35`, 留白 `0.941`）、`c5fff6.png`（poster, FC `1.44`）、`70d755.jpg`（mobile, FC `1.44`, 留白 `0.971`）、`7c5f79.png`（poster, FC `1.48`）、`b92f85.jpg`（mobile, FC `1.54`）。

![T4 整图层拥挤度与复杂度分布诊断图](figures/T4_image_clutter_distributions.png)

---

## 4. 收敛效度、相关结构与整图层 VIF 预检

完整相关矩阵见 [T4_image_clutter_corr.csv](T4_image_clutter_corr.csv)。主指标 **Feature Congestion** 与其余指标的相关系数如下（N = 1,980）：

| 对比指标 | 与 FC 的 Pearson r | 与 FC 的 Spearman ρ | 理论解释 |
| --- | ---: | ---: | --- |
| `fc_orientation` / `fc_contrast` / `fc_color` | +0.965 / +0.949 / +0.842 | +0.969 / +0.961 / +0.860 | 三通道均衡贡献，无单一通道病态主导 |
| `subband_entropy` | **+0.819** | **+0.848** | 与频域编码复杂度高度收敛 |
| `jpeg_complexity_ratio` | **+0.837** | **+0.829** | 与 AIM 压缩率复杂度高度收敛 |
| `edge_density` | **+0.740** | **+0.763** | 与边缘密度强正相关 |
| `bravo_farid_clutter` | **+0.734** | **+0.781** | 与多尺度图分割区域数强正相关 |
| `whitespace_ratio` | **-0.713** | **-0.735** | 拥挤度越高，平滑留白占比越低 |
| `png_complexity_ratio` | +0.515 | +0.550 | 中等正相关（无损编码对矢量文字更敏感） |
| `symmetry_lr` | -0.437 | -0.497 | 拥挤界面对称性更低 |
| `colorfulness` | +0.295 | +0.338 | 弱至中等相关，色彩丰富度与结构拥挤度可良好区分 |
| `bg_dominant_ratio` / `visual_balance` | -0.312 / +0.262 | -0.319 / +0.201 | 区分度良好 |

### 整图层 VIF 预检（最终元素层 VIF 将在 T1c-r 通过后联同 T2 局部对比一并检验）
1. **Model 1 整图层核心组合**（`feature_congestion + colorfulness + whitespace_ratio`）：
   - `feature_congestion`：**VIF = 2.081**
   - `colorfulness`：**VIF = 1.104**
   - `whitespace_ratio`：**VIF = 2.048**
   - 全部远低于 `< 5` 门槛。
2. **备忘（供 T5 稳健性设定参考）**：`edge_density` 与 `whitespace_ratio` 呈强负相关（`r = -0.96`，因二者均直接度量像素梯度密度）；在 T7 稳健性检验中以 `edge_density` 替代 `clutter_z` 时，应避免同时纳入 `whitespace_ratio` 或以 `bg_dominant_ratio`（`r = -0.31`）替代，防止局部共线性超过 5。

---

## 5. 可复现命令与验证记录

- **本地单元测试与代码规范**：
  - `.\.venv\Scripts\pytest.exe -v`：**29/29 通过**（含 `tests/test_image_clutter.py` 5 项合成图像测试：空白画布理论下界 `1.24828` 验证、单调性、FC 线性恒等与 `fc_map` 形状、灰度/高饱和色彩丰富度、对称性与平衡度、尺度助手与 RGBA/灰度兼容性）；
  - `.\.venv\Scripts\ruff.exe check .`：全部通过（0 警告）。
- **Colab 一键复现全量整图指标**：
  ```bash
  python scripts/run_t4_image_clutter.py \
    --images-parquet data/interim/ueyes_images.parquet \
    --images-dir data/raw/ueyes/UEyes_dataset/images \
    --output-parquet data/interim/ueyes_image_clutter.parquet \
    --checkpoint-dir data/interim/t4_clutter_chunks \
    --ref-repo-dir prep_t4/visual-clutter \
    --viewport-w 960 --viewport-h 600 --chunk-size 100 --workers 2 --seed 42
  ```
- **本地绘制诊断图**：
  ```bash
  python scripts/plot_t4_diagnostics.py
  ```
