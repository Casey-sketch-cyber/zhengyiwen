# T1c 元素分割管线选型与 UEyes 全量分割报告

- **执行日期**：2026-12-04
- **执行环境**：Google Colab（Tesla T4 GPU，独立会话 `zhengyiwen-t1`，总耗时 3,125.9 s）
- **可复现脚本**：[run_t1c_segmentation.py](file:///d:/Agent-Project/zhegnyiwen/scripts/run_t1c_segmentation.py)、[segmentation.py](file:///d:/Agent-Project/zhegnyiwen/src/data/segmentation.py)
- **固定随机种子**：`42`
- **参考标准**：[discussion-gate1.md](file:///d:/Agent-Project/zhegnyiwen/docs/reviews/discussion-gate1.md) 结论第 1、3 条与 [TASKS.md](file:///d:/Agent-Project/zhegnyiwen/docs/TASKS.md) T1c 验收项

---

## 1. 选型结论摘要（预定规则直接判定）

严格遵循关口 1 达成一致的 T1c 选型规则（选择偏倚交互项 `|β_sal×clutter|` 更小者为主管线；两者 95% 置信区间重叠时按框级 F1 选）：

- **选定主管线**：**候选 A — RapidOCR + OmniParser v2 + OpenCV YuNet**（`candidate_a_omniparser`）
- **选定依据**：
  1. **选择偏倚交互几乎精确为零（解除核心方法学风险）**：在 Rico（200 图 / 3,004 元素）+ WebUI（200 图 / 5,848 元素）合计 **400 张图、8,852 个真实叶节点/渲染元素**上，按图像聚类稳健标准误估计 `detected ~ salience_z * clutter_z + size_log + is_text`：
     - 候选 A：`β_sal×clutter = -0.0086`（SE = `0.0382`，95% CI `[-0.0834, +0.0662]`，`p = 0.821`）
     - 候选 B：`β_sal×clutter = -0.0215`（SE = `0.0486`，95% CI `[-0.1169, +0.0738]`，`p = 0.658`）
     - 两者 95% CI 高度重叠且均包含 0（且点估计上 A 的 `|β|` 也更小）。
  2. **框级 F1 与召回率全面胜出**：在 Rico、WebUI 与合并基准上，候选 A 的框级 F1（IoU ≥ 0.5）均显著高于候选 B（合并基准 **F1 = 25.21% vs 20.55%**，**Recall = 36.67% vs 32.12%**）。
- **副管线与 T7 稳健性安排**：候选 B（RapidOCR + UIED + YuNet）进入 T7 稳健性检验（含单独检验与 A∪B 并集）；两套管线的检出概率逻辑回归模型均已保存至 `outputs/models/t1c_detection_prob_model.json`（SHA-256 `58fcd0e6...`），供 T7 逆概率加权（IPW）直接使用。

---

## 2. 候选管线组件版本、权重来源与许可证

| 组件 | 所属管线 | 版本 / 后端 | 权重文件与 SHA-256 | 来源与许可证 | 固定推理参数 |
|---|---|---|---|---|---|
| **RapidOCR** | A & B（文字） | `rapidocr 3.10.0` (`EngineType.TORCH`) | `PP-OCRv6_det_small.pth`（包内置官方下载） | `github.com/RapidAI/RapidOCR`，**Apache-2.0** | `use_det=True, use_cls=False, use_rec=False` |
| **OmniParser v2** | 候选 A（非文字） | `ultralytics 8.4.226` (YOLOv8) | `icon_detect/model.pt` (`dab3d4351ad00b035db829909a4db98354d5a90f6990e4ac00222a9a95d4bf57`) | `huggingface.co/microsoft/OmniParser-v2.0`，**GNU AGPL-3.0**（详见仓库 `icon_detect/LICENSE`；注：同仓库另提供 MIT 许可的 `icon_detect_v3/model.pt` TorchScript 权重） | `conf=0.15, iou=0.7` |
| **UIED** | 候选 B（非文字） | `MulongXie/UIED`（传统梯度+连通域+嵌套检测） | 无外部神经网络权重 | `github.com/MulongXie/UIED`，**MIT** | `min_grad=10, ffl_block=5, min_ele_area=50, merge_contained=True, resize_by_height=800` |
| **OpenCV YuNet** | A & B（人脸） | `opencv 5.1.0` (`cv2.FaceDetectorYN`) | `face_detection_yunet_2023mar.onnx` (`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`) | `github.com/opencv/opencv_zoo`，**MIT** | `score_threshold=0.6, nms_threshold=0.3, max_side=1024` |

**跨组件融合规则**（固定写死在 `src/data/segmentation.py:fuse_pipeline_boxes`）：过滤宽/高 `< 4 px` 或面积 `< 16 px²` 碎片；文字框内部 NMS（IoU ≥ 0.7）；人脸框内部 NMS（IoU ≥ 0.5）；非文字框先内部 NMS（IoU ≥ 0.7），再剔除与任意文字框 IoU ≥ 0.5 或被文字框覆盖率 ≥ 0.75 的框，以及与任意人脸框 IoU ≥ 0.5 的框。

---

## 3. 公开基准评测：Rico 与 WebUI

### 3.1 样本来源与质量过滤（严格剔除错位与无渲染节点）

- **Rico（移动端）**：采用 `bevaya/RICO-WidgetCaptioning` 测试集两个分片（含完整高清原图与原始递归 `semantic_annotations` JSON，共 1,265 张唯一 `screenId` 屏幕；前期核查确认 `creative-graphic-design/Rico` 仅含顶层容器而缺叶节点，故弃用）。递归提取全部前景叶节点（排除 `Background Image`、`Web View`、`Drawer`、`Modal`），剔除面积比 ≥ 0.50 及框内 CIELAB `L*` 标准差 `< 3.0` 的空框，并整图剔除 >50% 叶框无方差的截图-标注错位样本：扫描 205 张候选屏，剔除 5 张错位/空屏，保留 **200 张屏、3,004 个可见叶元素**。
- **WebUI（网页端）**：采用 `biglab/webui-7k-elements`（`train-00000-of-00004.parquet`，5,008 张图）。取裁剪至视口 `[0, W] × [0, H]` 内的 `borderBoxes`，剔除纯结构/不可见标签（`LineBreak`、`generic`、`list`、`DescriptionList`、`LayoutTableRow`、`separator`）、面积比 ≥ 0.50 及 `L*` 标准差 `< 3.0` 的无渲染内容节点，并按 IoU ≥ 0.85 去重嵌套重复 DOM 盒：扫描 215 张候选页，剔除 15 张，保留 **200 张网页、5,848 个可见渲染元素**。

### 3.2 框级 F1、召回率与选择偏倚逻辑回归结果

完整数值明细见 [T1c_benchmark_metrics.csv](file:///d:/Agent-Project/zhegnyiwen/reports/T1c_benchmark_metrics.csv)。

| 基准 | 管线 | GT 数 | 预测数 | Precision | Recall | **F1 (IoU≥0.5)** | `β_sal×clutter` | 聚类 SE | **95% 图像聚类 CI** | `p` 值 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Rico** (200 图) | **候选 A (OmniParser)** | 3,004 | 8,367 | 14.80% | **41.21%** | **21.77%** | `-0.0467` | 0.0505 | `[-0.1457, +0.0523]` | 0.355 |
| Rico (200 图) | 候选 B (UIED) | 3,004 | 9,071 | 12.31% | 37.18% | 18.50% | `+0.0216` | 0.0544 | `[-0.0849, +0.1282]` | 0.691 |
| **WebUI** (200 图) | **候选 A (OmniParser)** | 5,848 | 8,533 | 23.53% | **34.34%** | **27.93%** | `+0.0224` | 0.0633 | `[-0.1016, +0.1464]` | 0.723 |
| WebUI (200 图) | 候选 B (UIED) | 5,848 | 9,742 | 17.72% | 29.51% | 22.14% | `-0.0503` | 0.0702 | `[-0.1879, +0.0873]` | 0.474 |
| **合并基准 (400 图)** | **候选 A (OmniParser)** | **8,852** | **16,900** | **19.21%** | **36.67%** | **25.21%** | **`-0.0086`** | **0.0382** | **`[-0.0834, +0.0662]`** | **0.821** |
| 合并基准 (400 图) | 候选 B (UIED) | 8,852 | 18,813 | 15.11% | 32.12% | 20.55% | `-0.0215` | 0.0486 | `[-0.1169, +0.0738]` | 0.658 |

**选择函数完整主效应与方法学解读（合并基准，候选 A）**：
- `salience_z`：`+0.3717`（SE `0.0504`, `p < 1e-12`）——高对比度元素本身更易被检出（候选 B 更陡：`+0.4457`）；
- `clutter_z`：`-0.2125`（SE `0.0674`, `p = 0.0016`）——高拥挤度界面整体检出率略降；
- **`salience_z × clutter_z`：`-0.0086`（SE `0.0382`, `p = 0.821`）**——两项主效应在 log-odds 尺度上高度可加、**不存在显著交叉选择偏倚**，说明 H3 的 `显著性 × 拥挤` 交互检验不会被检测器选择偏倚伪造或系统性抵消；
- `size_log`：`+0.1417`（`p = 0.0002`），`is_text`：`+0.4576`（`p < 0.0001`）。
- 另注：DOM/Android 视图树标注常含横向留白（例如整行宽度的 `TextView` / `StaticText`），导致视觉紧贴文字的 OCR/检测框在严格 `IoU ≥ 0.5` 下产生偏低的绝对 Precision，这属于 UI 基准评测的已知几何特性，对 A 与 B 完全对称。

---

## 4. UEyes 跨管线一致率（重点覆盖桌面端与海报）

按固定随机种子 `42` 在 UEyes 四个界面类型上分层抽取 **700 张图像**（重点加强缺乏外部公开标注的 `desktop` 250 张与 `poster` 250 张，辅以 `mobile` 100 张与 `web` 100 张），同步运行候选 A 与候选 B，在 `IoU ≥ 0.5` 下做一对一匹配统计对称一致率：

| 界面类型 | 评估图数 | 候选 A 框数 | 候选 B 框数 | 一对一匹配数 | **Micro 对称一致率 F1** | 逐图 Macro 中位数 | A 被 B 匹配率 | B 被 A 匹配率 |
|---|---|---|---|---|---|---|---|---|
| **`desktop`** | **250** | 14,831 | 19,369 | 10,658 | **62.33%** | **66.24%** | 71.86% | 55.03% |
| **`poster`** | **250** | 9,721 | 13,585 | 8,595 | **73.76%** | **72.46%** | 88.42% | 63.27% |
| `mobile` | 100 | 4,217 | 4,463 | 3,100 | 71.43% | 72.14% | 73.51% | 69.46% |
| `web` | 100 | 7,214 | 8,085 | 5,863 | 76.65% | 76.31% | 81.27% | 72.52% |
| **总计** | **700** | **35,983** | **45,502** | **28,216** | **69.25%** | **71.29%** | **78.41%** | **62.01%** |

可见两套管线在海报（73.76%）、网页（76.65%）与移动端（71.43%）高度一致；桌面端一致率略低（62.33%）主要源于 UIED 在复杂桌面应用背景/窗口边框上产生更多碎片候选框（B 平均 77.5 框/图 vs A 平均 59.3 框/图），而 A 中仍有 71.9% 被 B 独立复现。

---

## 5. 全量 1,980 张 UEyes 主管线分割分布（供 T5 制定过滤阈值）

使用主管线（候选 A）对全部 **1,980 张 UEyes 图像**完成分割，产出 `data/interim/ueyes_elements.parquet`（**103,959 个元素**，每图汇总见 [T1c_image_element_summary.csv](file:///d:/Agent-Project/zhegnyiwen/reports/T1c_image_element_summary.csv)）。

### 5.1 元素构成与每图元素数分布

- **总元素数**：**103,959**（`text`: 68,572 [65.96%]；`non_text`: 33,187 [31.92%]；`face`: 2,200 [2.12%]）
- **零元素图像**：**15 / 1,980 张（0.76%）**（核查为纯游戏画面/纯摄影无控件图）

| 类别 | 图像数 | 均值 | SD | Min | P05 | P25 | **P50 (中位)** | P75 | P95 | P99 | Max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **全量** | **1,980** | **52.5** | **42.2** | 0 | 4 | 24 | **44** | 72 | 129 | 183 | 436 |
| `desktop` | 495 | 56.5 | 53.1 | 0 | 1 | 21 | **45** | 76 | 156 | 247 | 436 |
| `mobile` | 495 | 41.2 | 19.7 | 0 | 15 | 29 | **39** | 50 | 76 | 111 | 152 |
| `poster` | 495 | 40.5 | 42.7 | 0 | 3 | 7 | **25** | 62 | 127 | 164 | 286 |
| `web` | 495 | 71.8 | 37.9 | 4 | 23 | 42.5 | **67** | 95 | 139 | 170 | 332 |

### 5.2 面积比、嵌套深度与非包含重叠分布

| 指标 | 均值 | P05 | P10 | P25 | P50 | P75 | P90 | P95 | P99 | Max |
|---|---|---|---|---|---|---|---|---|---|---|
| 相对面积 `area_ratio` | 0.00877 | 0.00041 | 0.00062 | 0.00117 | 0.00242 | 0.00584 | 0.01606 | 0.03142 | 0.13735 | 0.99735 |
| 绝对面积 `area_px` (px²) | 11,336 | 351 | 537 | 1,050 | 2,430 | 6,106 | 19,224 | 42,729 | 188,297 | 5,114,300 |
| 非包含最大 IoU `max_iou_non_nested` | 0.038 | 0.000 | 0.000 | 0.000 | 0.000 | 0.039 | 0.124 | 0.192 | 0.425 | 0.700 |

- **嵌套深度（被更大元素 ≥ 90% 覆盖的层数）**：
  - 深度 `0`（顶层独立元素）：**71,071（68.36%）**
  - 深度 `1`（如卡片/按钮内部的文字或小图标）：**29,563（28.44%）**
  - 深度 `≥ 2`：**3,325（3.20%）**（深度 2: 3,026；深度 3: 250；深度 4–6: 49）
- **供 T5 参考的关键截断比例**：
  - `area_ratio < 0.0005`（万分之 5）：占 **7.00%**；`area_ratio < 0.001`（千分之 1）：占 **20.05%**；
  - `area_ratio > 0.25`：仅占 **0.29%**；`area_ratio > 0.50`：仅占 **0.018%**；
  - `max_iou_non_nested >= 0.30`：仅占 **2.23%**；`>= 0.50`：仅占 **0.50%**。
  - **对 T5 冻结阈值的建议参考**：建议在 T5 考虑过滤极小噪点（`area_ratio < 0.0005` 或 `area_px < 350`）、背景级全屏大框（`area_ratio > 0.50`）以及有效元素数 `< 3`（或 `< 5`）的纯非界面图像（约 2%–5%），并在注视归属重叠冲突时延续方案 5.4 的“面积最小（最内层叶元素）优先”原则。

---

## 6. 视觉核验图表与数据持久化校验清单

两张图表均已完成视觉核验（基准 3 联图布局无裁切；8 张跨四类界面分割样例中文字红框、非文字蓝框、人脸绿框定位精准）：

![T1c 基准选型与跨管线一致率 3 联图](figures/T1c_benchmark_selection.png)

![T1c 主管线 UEyes 跨四类界面分割视觉检查](figures/T1c_ueyes_overlays.png)

本地持久化与 SHA-256 校验清单见 `outputs/manifest/t1c_checksums.json`：
- `data/interim/ueyes_elements.parquet`（主管线 1,980 图，103,959 行，3,857,925 bytes，SHA-256 `b4c193c69b7376598e29707e5c175c75a4dd4c9ae1dface3ada349642d6d4ffb`）
- `data/interim/ueyes_elements_secondary.parquet`（副管线 700 图一致率集，45,502 行，1,119,250 bytes，SHA-256 `cf99d87ae5e3ee163cc65d271c0ee4cd497966194c1813ebdf594ffdcfcbc426`）
- `data/interim/ueyes_rapidocr_boxes.parquet`（1,980 图 RapidOCR 文字框，68,576 行，587,967 bytes，SHA-256 `f81ee9231b5acd4c237141708ea4fbd49c9348bdcb45c9d0b4aaafe9e3640010`）
- `outputs/models/t1c_detection_prob_model.json`（T7 IPW 检出概率模型参数，3,815 bytes，SHA-256 `58fcd0e602ffd19b9c7b60d07ef81c79ed2df04dca16933b667afce5df1c023c`）
