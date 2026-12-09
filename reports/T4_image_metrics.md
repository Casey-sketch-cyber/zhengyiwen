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

---

## 6. 补做核对：GNU Octave 8.4 运行 Rosenholtz (2007) 原始 MATLAB 代码（6 图核对）

按 `docs/reviews/claude-gate1c-r-review.md` 审查要求，为独立验证第三方 Python 移植（`kargaranamir/visual-clutter`）是否忠实于 Rosenholtz, Li, & Nakano (2007) 原始 MATLAB 代码，我们在**本项目专用 Colab 运行时 `runtimes/zhengyiwen-p2-cpu`** 上：
1. 通过 MIT DSpace 7 公开 REST API（`handle 1721.1/37593`，条目 UUID `cbf48538-96a8-401c-a82a-2179ade7e6a8`）直接下载官方原始归档 `VisualClutterJune07.zip`（95,909 字节，含 38 个原始 `.m` 文件及 `June01/Simoncelli/`）；
2. 安装 `GNU Octave 8.4.0` + `octave-image` + `octave-dev`，现编 `LabForComputationalVision/matlabPyrTools` 的 5 个 C MEX 扩展（`corrDn.mex`、`upConv.mex`［链接 `convolve.c`、`edges.c`、`wrap.c`］、`pointOp.mex`、`histo.mex`、`range2.mex`）；
3. 在与第 1 节完全相同的 **6 张图**（2 张官方示例图 + 4 类真实 UEyes 视口图）上直接运行未修改的原始 `getClutter_FC(path, 1)` 与 `getClutter_SE(path, 3, 0.0625)`（总耗时 `15.2 s`）。

完整核对结果见 [T4_octave_matlab_check.csv](T4_octave_matlab_check.csv)：

| 图像 | 来源 | 尺寸 (W×H) | 原始 MATLAB (Octave) FC | 本仓库移植 FC | FC 相对误差 | 原始 MATLAB (Octave) SE | 本仓库移植 SE | SE 相对误差 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rosenholtz_test.jpg` | 官方示例 | 450×450 | 3.195586 | 3.229508 | **1.06%** | 3.618017 | 3.609643 | **0.23%** |
| `rosenholtz_test2.jpg` | 官方示例 | 725×491 | 5.311007 | 5.424302 | **2.13%** | 3.413719 | 3.392667 | **0.62%** |
| `15ac57.png` | UEyes desktop | 960×540 | 2.048940 | 2.055547 | **0.32%** | 3.489710 | 3.480120 | **0.27%** |
| `c02580.jpg` | UEyes mobile | 338×600 | 3.651643 | 3.735497 | **2.30%** | 2.206386 | 2.193469 | **0.59%** |
| `abc926.png` | UEyes poster | 301×600 | 6.049926 | 6.106787 | **0.94%** | 3.665037 | 3.676013 | **0.30%** |
| `6e6737.png` | UEyes web | 540×600 | 5.937551 | 6.059281 | **2.05%** | 3.542713 | 3.533647 | **0.26%** |

**核对结论**：全部 6 张图相对原始 2007 MATLAB 代码的 **FC 相对误差为 `0.32%–2.30%`（均值 `1.47%`），SE 相对误差为 `0.23%–0.62%`（均值 `0.38%`）**，全部远低于 `< 5%` 验收标准。微小的 1%–2% 差异源于原 MATLAB `RRgaussianPyramid.m` 使用 5-tap `[0.05, 0.25, 0.4, 0.25, 0.05]` 而 `pyrtools.GaussianPyramid` 使用标准 `binom5` 核 `[0.0625, 0.25, 0.375, 0.25, 0.0625]`，以及 Octave `imrotate` 与 `skimage.transform.rotate` 边缘双三次插值细节差异。

---

## 7. 元素周边环带拥挤与 DeepGaze IIE 深度显著性（全量 103,959 元素）

在本项目专用 8 核运行时 `runtimes/zhengyiwen-p2-cpu` 上执行 [scripts/run_t4_element_phase.py](../scripts/run_t4_element_phase.py)（实现于 [src/features/element_clutter.py](../src/features/element_clutter.py)，单元测试见 [tests/test_element_clutter.py](../tests/test_element_clutter.py)），产出以下本地持久化表（校验和记录于 [outputs/manifest/t4_element_checksums.json](../outputs/manifest/t4_element_checksums.json)，全表 **0 缺失值**）：
- `data/interim/ueyes_element_clutter_saliency.parquet`（103,959 行，13.59 MB，SHA-256 `5b834ac8b159...`）
- `data/interim/ueyes_image_deep_saliency.parquet`（1,980 行，63.7 KB，SHA-256 `ca2eeda8cb0e...`）

### 7.1 元素周边环带拥挤（2% / 4% / 8% 矩形外扩环带）
基于 `960×600` 呈现视口的像素级 `fc_map` 与二维积分图精确求均值（与 T2 环带几何一致）：
- `ring_clutter_r04`（主局部拥挤）：均值 **`6.68 ± 2.60`**（中位数 `6.59`，范围 `[1.25, 20.27]`）；`ring_clutter_r02` 均值 `6.95 ± 2.80`、`ring_clutter_r08` 均值 `6.35 ± 2.38`；框内均值 `elem_fc_mean` 为 `8.97 ± 3.19`。
- **环带尺度稳定性**：`r(2%, 4%) = 0.965`，`r(4%, 8%) = 0.942`。
- **局部 vs 整图分离度**：`ring_clutter_z` 与整图 `clutter_z` 呈中等正相关（`r = +0.573, ρ = +0.542`），与 T2 局部显著性 `salience_z` 仅弱正相关（`r = +0.266, ρ = +0.322`），保留了充足独立变异供机制分析区分局部拥挤与整图拥挤。

### 7.2 DeepGaze IIE 深度显著性预测与元素层汇总（Model 2 增量效度用）
- **模型配置**：官方预训练 `deepgaze_pytorch.DeepGazeIIE(pretrained=True)`（集成 DenseNet-201 + ShapeNet ResNet-50 + EfficientNet-B5 + ResNeXt-50），输入按 UEyes 呈现视口等比适配 `320×200`（并对极窄海报施加短边 `>= 160 px` 保底以兼容 EfficientNet-B5 32× 下采样），采用**均匀中心偏置**（避免硬注入自然图像中央偏置；界面空间坐标已在 Model 1/2 显式控制）。
- **整图层汇总（N = 1,980）**：归一化显著图熵均值在 `0.959–0.965` 间，峰值相对密度 `4.38–4.96`。
- **元素层分布（N = 103,959）**：全图相对注视密度（随机均匀基线 = `1.0`）呈符合视觉语义预期的阶梯排序：
  - **`face`**（n = 2,200）：均值相对密度 **`1.435`**（中位对数密度 `+0.111`）
  - **`text`**（n = 68,572）：均值相对密度 **`1.131`**（中位对数密度 `-0.188`）
  - **`non_text`**（n = 33,187）：均值相对密度 **`0.978`**（中位对数密度 `-0.373`）
- **与底层显著性近乎正交**：`deep_saliency_z` 与 T2 `salience_z` 相关仅 **`r = +0.039`（`ρ = +0.062`）**，说明 DeepGaze IIE 捕获的高层语义显著性与底层物理局部对比高度互补，非常适合 Model 2 增量效度检验。

---

## 8. 全变量 VIF < 5 共线性检验（N = 103,959 元素）

完整 7 套自变量组合的 VIF 结果见 [T4_full_vif.csv](T4_full_vif.csv)（诊断图见 Panel B）：

| 模型变量组合 | 最高 VIF 变量及数值 | `salience_z` VIF | 主/替代拥挤 VIF | `ring_clutter_z` VIF | 是否全员 < 5 |
| --- | --- | ---: | ---: | ---: | :---: |
| **`M1_core_FC`**（Model 1 核心连续变量） | `y_norm` (**4.65**)、`reading_rank_norm` (4.59) | 1.02 | `clutter_z` **2.61** | — | **通过 ✅** |
| **`M1_plus_ring_clutter`**（含局部环带拥挤） | `y_norm` (**4.66**) | 1.10 | `clutter_z` **3.40** | **1.70** | **通过 ✅** |
| **`M2_plus_deep_saliency`**（Model 2 含 DeepGaze） | `y_norm` (**4.66**) | 1.10 | `clutter_z` **3.49** | **1.78** (`deep_sal` **1.09**) | **通过 ✅** |
| `Alt_subband_entropy`（替代拥挤 SE） | `subband_entropy_z` (**3.16**) | 1.11 | **3.16** | 1.35 | **通过 ✅** |
| `Alt_bravo_farid`（替代拥挤 Bravo-Farid） | `whitespace_ratio` (**2.64**) | 1.08 | **2.51** | 1.29 | **通过 ✅** |
| `Alt_edge_density_with_whitespace` | `whitespace_ratio` (**14.97**)、`edge_density_z` (**14.82**) | 1.10 | **14.82** | 1.31 | **超标 ⚠️** |
| **`Alt_edge_density_with_bg_dominant`**（修正组合） | `edge_density_z` (**1.47**) | 1.10 | **1.47** | 1.34 | **通过 ✅** |

**供 T5 冻结写入 `DECISIONS.md` 的明确处理规则**：
1. 主分析 Model 1、机制模型（含 `ring_clutter_z`）与 Model 2（含 `deep_saliency_z`）全部连续变量 VIF 均严格 `< 5`（最高为结构相关变量 `y_norm = 4.66` 与 `reading_rank_norm = 4.59`；核心交互变量 `salience_z = 1.10`、`clutter_z = 3.49`、`ring_clutter_z = 1.78`、`deep_saliency_z = 1.09` 均远低于 5）。
2. 当 T7 稳健性检验用 `edge_density_z` 替代 `clutter_z` 时，由于 `edge_density` 与基于梯度的 `whitespace_ratio` 几乎完全共线（`r = -0.96`，VIF = 14.82），必须将控制变量 `whitespace_ratio` 替换为基于主背景色的 `bg_dominant_ratio`（替换后全部 VIF 降至 `≤ 1.47`）。

---

## 9. 用最终 T2/T4 变量在 T1c-r 扩大基准（2,284 图）上重估 3×2 选择函数与 IPW 模型

在 `data/interim/t1cr_benchmark_elements.parquet`（1,234 Rico 唯一测试屏 + 1,050 WebUI 页，共 2,284 图；`L* std ≥ 3` 下 51,094 元素，无过滤 60,374 元素）上，重新逐图计算**最终 T2 `salience_z`**（4% 环带 `delta_e2000_r04` + `lum_rms_r04`）与**最终 T4 `clutter_z`**（Rosenholtz Feature Congestion，`960×600` 视口），重估全部 **3 种匹配口径 × 2 种过滤 × 2 套管线** 的图像聚类稳健逻辑回归。基准特征表持久化为 `data/interim/t4_t1cr_final_benchmark.parquet`（SHA-256 `0a4278f3af90...`），完整 36 组（合并/Rico/WebUI）结果见 [T4_selection_reestimation_3x2.csv](T4_selection_reestimation_3x2.csv)，替换 T1c 代理版的最终 IPW 检出概率模型已保存至 [outputs/t4/t4_final_ipw_models.json](../outputs/t4/t4_final_ipw_models.json)。

### 9.1 合并基准（2,284 图）3×2 重估结果（代理版 vs 最终版对比）

| 过滤 | 匹配口径 | 候选 A 代理 β (T1c-r) | **候选 A 最终 β（95% 聚类 CI）** | 候选 A 最终 p | **候选 B 最终 β（95% 聚类 CI）** | 95% CI 含 0? (A) |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `L* std ≥ 3` | **IoU ≥ 0.5（主）** | −0.011 | **−0.0648 [−0.1035, −0.0261]** | **0.0010** | −0.0769 [−0.1159, −0.0379] | **不含 0 ⚠️** |
| `L* std ≥ 3` | IoU ≥ 0.3 | −0.055 | **−0.0990 [−0.1410, −0.0571]** | 3.7e-6 | −0.1259 [−0.1680, −0.0838] | 不含 0 |
| `L* std ≥ 3` | 覆盖 ≥ 80% | +0.130 | **+0.0545 [+0.0142, +0.0948]** | 0.0080 | +0.0349 [−0.0069, +0.0767] | 不含 0 |
| 无过滤 | IoU ≥ 0.5 | −0.041 | **−0.0864 [−0.1288, −0.0440]** | 6.6e-5 | −0.0945 [−0.1354, −0.0536] | 不含 0 |
| 无过滤 | IoU ≥ 0.3 | −0.099 | **−0.1417 [−0.1908, −0.0926]** | 1.5e-8 | −0.1576 [−0.2040, −0.1112] | 不含 0 |
| 无过滤 | 覆盖 ≥ 80% | +0.097 | **+0.0232 [−0.0207, +0.0670]** | 0.3007 | −0.0019 [−0.0482, +0.0444] | 含 0 |

分数据集拆分（主管线 A，`L* std ≥ 3`）：
- **Rico（移动端，1,234 屏）**：`IoU ≥ 0.5` 为 `−0.0747`（`[−0.1195, −0.0300]`, `p = 0.0011`），`IoU ≥ 0.3` 为 `−0.1026`，`覆盖 ≥ 80%` 为 `+0.0056`（`p = 0.833`）；
- **WebUI（网页端，1,050 页）**：`IoU ≥ 0.5` 为 `−0.0125`（`[−0.0748, +0.0498]`, `p = 0.695`），`IoU ≥ 0.3` 为 `−0.0462`（`p = 0.167`），`覆盖 ≥ 80%` 为 **`+0.1302`**（`[+0.0658, +0.1945]`, `p = 7.3e-5`）。

### 9.2 关键结论与触发讨论机制说明
1. **触发 `docs/TASKS.md` T4 讨论条款，但不自动换管线**：用最终 T2 `salience_z` 与 T4 `clutter_z`（与 T1c-r 代理拥挤度相关 `r = 0.816`）重估后，主管线 A 在主口径（`L* std ≥ 3, IoU ≥ 0.5`）下的交互项为 **`−0.0648`（95% CI `[−0.1035, −0.0261]`，不含 0）**。按 `docs/TASKS.md` 规定：**不自动更换管线**（且候选 B 在所有 IoU 口径下 `|β|` 更大、召回率更低，A 仍显著占优），而是将上述完整 3×2 最终实测数据直接提交给正在进行的 **`docs/reviews/discussion-selection-bias.md`** 讨论，供 Claude 在第 2 轮回应中与 T5 预注册规则一并定案。
2. **覆盖口径翻转机制的直接实证**：在 `L* std ≥ 3` 基准中，仅靠 `覆盖 ≥ 80%` 命中但 `IoU < 0.3` 的 **4,751 个元素**，其真值框中位面积比为 **`0.0252`**（`size_log = −3.68`），是 `IoU ≥ 0.5` 命中元素（n = 18,802，中位面积比 **`0.0046`**，`size_log = −5.39`）的 **5.52 倍**！且这一正翻转集中发生在多嵌套容器的 WebUI 网页上（`+0.1302`），而在叶节点清晰的 Rico 移动端上 `覆盖 ≥ 80%` 交互接近零（`+0.0056`, `p = 0.833`），精确印证了 `discussion-selection-bias.md` 第 1 轮提出的"子元素碎片化/大框兜底命中"机制。

![T4 扩展阶段四联诊断图](figures/T4_element_clutter_and_reestimation.png)

---

## 10. 扩展阶段验证与复现命令

- 本地单元测试：`.\.venv\Scripts\pytest.exe -v`（**42/42 通过**，新增 `tests/test_element_clutter.py` 3 项理论值验证）；`.\.venv\Scripts\ruff.exe check .`（全部通过）。
- Colab 一键复现扩展阶段：
  ```bash
  python scripts/run_t4_element_phase.py --workers 8
  python scripts/plot_t4_element_diagnostics.py
  ```

---

## 11. T4-r 补做结果（原版金字塔核、DeepGaze IIE `960×600`、`salience_p90_z` 与分基准 IPW 模型）

按 `docs/reviews/claude-gate-t2-t4-review.md` 与 `docs/TASKS.md` 中 **T4-r 全部 4 项要求**，我们在**本项目专用 Colab 运行时**（CPU 8 核 `runtimes/zhengyiwen-p2-cpu` + NVIDIA L4 GPU `runtimes/zhengyiwen-p2-l4`，均不触碰其他项目运行时）完成全部重算，并在本地持久化全部 Parquet 与更新诊断图。此外，对 `docs/reviews/discussion-selection-bias.md` 第 2 轮 Claude 的 3 项补充（注视归属溢出表述、IPW 按基准分界面建模、`cloglog + offset` 网格对照）**无任何异议，完全同意**。

### 11.1 补做项 1：对齐 Rosenholtz (2007) 原版高斯金字塔核 `[0.05, 0.25, 0.4, 0.25, 0.05]`

- **代码改动**：在 [src/features/image_clutter.py](../src/features/image_clutter.py) 中将 `_build_gaussian_pyramid` 默认模式切换为 `pyramid_mode="rosenholtz"`（精确复现原 MATLAB `RRgaussianPyramid.m` 的 5-tap 核 `[0.05, 0.25, 0.4, 0.25, 0.05]`，同时保留 `pyramid_mode="pyrtools_binom5"` 作为可选参数供对比），并在 [tests/test_image_clutter.py](../tests/test_image_clutter.py) 新增双模式单测。
- **6 图 GNU Octave 8.4 原始 MATLAB 核对更新**（完整记录见 [T4_octave_matlab_check.csv](T4_octave_matlab_check.csv)，四联图 Panel A 已同步更新）：

| 图像 | 来源 | 原始 MATLAB (Octave) FC | 原版核移植 FC | 新相对误差 | 旧 `binom5` 相对误差 |
| --- | --- | ---: | ---: | ---: | ---: |
| `rosenholtz_test.jpg` | 官方示例 | 3.195586 | 3.191927 | **0.115%** | 1.062% |
| `rosenholtz_test2.jpg` | 官方示例 | 5.311007 | 5.307882 | **0.059%** | 2.133% |
| `15ac57.png` | UEyes desktop | 2.048940 | 2.048266 | **0.033%** | 0.322% |
| `c02580.jpg` | UEyes mobile | 3.651643 | 3.648273 | **0.092%** | 2.296% |
| `abc926.png` | UEyes poster | 6.049926 | 6.045401 | **0.075%** | 0.940% |
| `6e6737.png` | UEyes web | 5.937551 | 5.934922 | **0.044%** | 2.050% |

FC 相对误差从旧版 `0.32%–2.30%` 骤降约 **25 倍**至 **`0.033%–0.115%`**（SE 不变，仍为 `0.23%–0.62%`），几乎达到数值精确一致。
- **全量 1,980 张 UEyes 图像重算与新旧相关**：
  - 原版核 `feature_congestion` 与旧 `binom5` 版相关性为 **Pearson `r = 0.999731`、Spearman `ρ = 0.999723`**，平均相对变化 `2.34%`；
  - 全局均值由 `4.8692 ± 1.8471` 调整为 **`4.7584 ± 1.8206`**（四类均值：`desktop 3.920`、`mobile 4.477`、`poster 5.283`、`web 5.353`，中位数见更新后的 [T4_image_clutter_summary.csv](T4_image_clutter_summary.csv) 与 `T4_image_clutter_distributions.png`）；
  - 同步基于原版核像素级 `fc_map` 重算全部 103,959 个元素的 2%/4%/8% 环带拥挤（`corr(ring_clutter_z, clutter_z) = +0.5746`，0 缺失值）。

### 11.2 补做项 2：DeepGaze IIE 在 GPU 上改用 `960×600` 重跑 + `1920×1200` 分辨率敏感性

按审查要求，在专用 L4 GPU 运行时 `runtimes/zhengyiwen-p2-l4`（23 GB VRAM）上执行 [scripts/run_t4r_deepgaze_gpu.py](../scripts/run_t4r_deepgaze_gpu.py)（摘要见 [outputs/t4/t4r_deepgaze_gpu_summary.json](../outputs/t4/t4r_deepgaze_gpu_summary.json)）：
1. **主口径 `960×600`（`fp32`，与 FC 呈现视口尺度严格一致，全量 1,980 图 / 103,959 元素，0 缺失值）**：
   - 相对 `320×200` 版本，语义聚焦度显著增强（验证了 Claude 对低分辨率糊掉小字的判断）：
     - **`face`**（n = 2,200）：均值相对密度 **`2.351`**（中位数 `1.813`），对数均值 **`+0.405`**（中位数 `+0.536`，旧版为 `1.435`）；
     - **`text`**（n = 68,572）：均值相对密度 **`1.864`**（中位数 `1.294`），对数均值 **`+0.131`**（中位数 `+0.197`，旧版为 `1.131`）；
     - **`non_text`**（n = 33,187）：均值相对密度 **`1.669`**（中位数 `1.202`），对数均值 **`-0.025`**（中位数 `+0.043`，旧版为 `0.978`）。
   - **与底层局部对比的相关**：`corr(deep_saliency_z, salience_z)` 为 **`r = +0.1061`（`ρ = +0.1789`）**，`corr(deep_saliency_log_z, salience_z)` 为 **`r = +0.1509`（`ρ = +0.1810`）**；与 `salience_p90_z` 相关为 `r = +0.0828`（log 版 `+0.1405`）。相比 `320×200`（`r = +0.039`）有所回升，同时在 Model 2 中 `deep_saliency_z` 的 VIF 仅 `1.215`，保持良好增量效度分离。
2. **原生显示尺度敏感性 `1920×1200`（`bf16 autocast`，200 张分层抽样图 / 10,338 元素，峰值显存 `0.88 GB`）**：
   - `960×600` 与 `1920×1200` 元素级相关：`deep_saliency_mean` **Pearson `r = 0.7429`、Spearman `ρ = 0.7656`**；`deep_saliency_log_mean` **Pearson `r = 0.7734`、Spearman `ρ = 0.7643`**。
   - **说明**：UMSI++ 已按 `docs/DECISIONS.md` 因 UEyes 训练集泄漏风险永久移出 Model 2，本文深度显著性仅使用无界面眼动泄漏的 DeepGaze IIE。

### 11.3 补做项 3 & 4：更新全变量 VIF（含 `M2_p90_salience`）与分基准保存 IPW 模型

1. **全变量 VIF 更新**（见更新后的 [T4_full_vif.csv](T4_full_vif.csv) 与四联图 Panel B）：
   - `M1_core_FC`（最高 `y_norm = 4.65`，`clutter_z = 2.67`）、`M1_plus_ring_clutter`（最高 `4.66`）、`M2_plus_deep_saliency`（最高 `y_norm = 4.69`，`salience_z = 1.09`，`clutter_z = 3.70`，`ring_clutter_z = 1.78`，`deep_saliency_z = 1.22`）及新增的 **`M2_p90_salience`**（最高 `4.69`，`salience_p90_z = 1.06`）**全部严格 `< 5`**。
2. **按基准分别建模并保存 IPW 模型**（遵循 `discussion-selection-bias.md` 第 2 轮一致结论：`Rico → mobile`、`WebUI → web`，`desktop`/`poster` 不强行外推 IPW；见 [outputs/t4/t4_final_ipw_models.json](../outputs/t4/t4_final_ipw_models.json) 与 [T4_selection_reestimation_3x2.csv](T4_selection_reestimation_3x2.csv)）：

| 基准 → 目标界面 | 显著性口径 | `IoU ≥ 0.5`（主）`β_sal×clutter` (95% CI, p) | `IoU ≥ 0.3` `β` | `Cov ≥ 80%` `β` |
| --- | --- | ---: | ---: | ---: |
| **Rico → `mobile`** (1,234 屏) | `salience_z` | **−0.0790 [−0.1265, −0.0316]** (`p = 0.0011`) | −0.1085 | +0.0096 (`p = 0.736`) |
| **Rico → `mobile`** (1,234 屏) | `salience_p90_z` | **−0.0762 [−0.1275, −0.0249]** (`p = 0.0036`) | −0.1058 | +0.0231 (`p = 0.422`) |
| **WebUI → `web`** (1,050 页) | `salience_z` | **−0.0100 [−0.0705, +0.0504]** (`p = 0.745`) | −0.0415 (`p = 0.196`) | +0.1282 (`p = 5.4e-5`) |
| **WebUI → `web`** (1,050 页) | `salience_p90_z` | **−0.0525 [−0.1027, −0.0024]** (`p = 0.040`) | −0.0606 | +0.0616 (`p = 0.022`) |
| 合并对照 (2,284 图) | `salience_z` | −0.0625 [−0.1010, −0.0240] (`p = 0.0015`) | −0.0959 | +0.0572 (`p = 0.0053`) |

结果与第 9 节高度一致，且清楚呈现移动端（Rico）与网页端（WebUI）选择机制的异质性，印证分基准分别估计 IPW 的必要性。

### 11.4 更新后的本地持久化清单与验证

- `data/interim/ueyes_image_clutter.parquet`（1,980 行，SHA-256 `9d81a7795082...`，见 [outputs/manifest/t4_image_clutter_checksums.json](../outputs/manifest/t4_image_clutter_checksums.json)）
- `data/interim/ueyes_element_clutter_saliency.parquet`（103,959 行，SHA-256 `87e3837bb59f...`，见 [outputs/manifest/t4_element_checksums.json](../outputs/manifest/t4_element_checksums.json)）
- `data/interim/ueyes_image_deep_saliency.parquet`（1,980 行，SHA-256 `20b61039a49b...`）
- `data/interim/t4r_t1cr_final_benchmark.parquet`（60,374 行，SHA-256 `85759d3f0644...`）
- `data/interim/ueyes_element_deepgaze_1920_sens.parquet`（10,338 行，200 图敏感性对照）
- 本地 `.\.venv\Scripts\pytest.exe -v`（**43/43 通过**）与 `.\.venv\Scripts\ruff.exe check .` 全绿；两张更新诊断图已视觉检查无误。

---

## 12. T4-r2 补正：DeepGaze IIE 主版本改为官方训练尺度（`1728×1080`，约 `35 px/°`）全量重跑

按 `docs/reviews/claude-gate-t3-t4r-review.md` 与 `docs/DECISIONS.md`（2026-12-08）决定，经核查 DeepGaze IIE（Linardos et al., 2021）及 MIT1003 官方标准，模型训练尺度为 **`35 px/°`**；对照 UEyes 原生呈现尺度（`1920×1200`，约 `38.8–39.4 px/°`），等比缩放 `0.9×` 即 **`1728×1080`**（精确对齐 `35 px/°`）。我们在专用 L4 GPU 运行时 `runtimes/zhengyiwen-p2-l4` 上通过 [scripts/run_t4r2_deepgaze_primary.py](../scripts/run_t4r2_deepgaze_primary.py) 与 [scripts/merge_t4r2_deepgaze_primary.py](../scripts/merge_t4r2_deepgaze_primary.py) 完成全量 **1,980 张图 / 103,959 元素** 重跑，并将原 `960×600` 全量结果降级保留为敏感性列（`deep_saliency_*_960_sens`）。完整摘要见 [outputs/t4/t4r2_deepgaze_1728_summary.json](../outputs/t4/t4r2_deepgaze_1728_summary.json)。

- **计算精度与显存**：10 图先导核对显示 `bf16 autocast` 与 `fp32` 像素级最小相关高达 **`r = 0.999950`**，单图耗时 `1.02 s`（总耗时 `33.6 min`），峰值显存仅 **`1.21 GB`**，全表 **0 缺失值**。
- **跨分辨率相关性（印证 `1728×1080` 作为主版本的必要性）**：
  - **`1728×1080`（主）vs 原生 `1920×1200`**（200 图 / 10,338 元素）：**Pearson `r = 0.9723`、Spearman `ρ = 0.9633`**（对数密度 `r = 0.9689, ρ = 0.9628`），与原生显示尺度几乎等价；
  - **`1728×1080`（主）vs `960×600`（降级敏感性）**（全量 103,959 元素）：**Pearson `r = 0.7866`、Spearman `ρ = 0.7901`**（对数密度 `r = 0.8009, ρ = 0.7887`）。
- **元素类型相对注视密度进一步锐化（N = 103,959）**：
  - **`face`**（n = 2,200）：均值 **`3.459`**（中位数 `2.911`），对数均值 **`+0.785`**（中位数 `+0.940`；对比 `960×600` 为 `2.351`、`320×200` 为 `1.435`）；
  - **`text`**（n = 68,572）：均值 **`2.720`**（中位数 `2.040`），对数均值 **`+0.547`**（中位数 `+0.613`）；
  - **`non_text`**（n = 33,187）：均值 **`2.055`**（中位数 `1.507`），对数均值 **`+0.117`**（中位数 `+0.172`）。
- **与底层显著性相关及更新后全变量 VIF**：
  - `corr(deep_saliency_z, salience_z)` = **`r = +0.0904`（`ρ = +0.1808`）**，`deep_saliency_log_z` = **`r = +0.1351`（`ρ = +0.1793`）**；与 `salience_p90_z` 为 `r = +0.0914`（log 版 `+0.1853`）；
  - 更新后的全变量 [T4_full_vif.csv](T4_full_vif.csv) 显示 `M2_plus_deep_saliency`（`deep_saliency_z = 1.197`，最高 `y_norm = 4.683`）与 `M2_p90_salience` 全部连续变量严格 **`VIF < 5`**（四联图 Panel B & D 已同步重绘并视觉核验）。
- **更新持久化清单**（[outputs/manifest/t4_element_checksums.json](../outputs/manifest/t4_element_checksums.json)）：
  - `data/interim/ueyes_element_clutter_saliency.parquet`（103,959 行，含主版 `1728×1080` 及敏感性列 `*_960_sens`）；
  - `data/interim/ueyes_image_deep_saliency.parquet`（1,980 行，`1728×1080` 主版，SHA-256 `a63665034203...`）；
  - `data/interim/ueyes_image_deep_saliency_960_sens.parquet`（1,980 行，`960×600` 敏感性归档）。



