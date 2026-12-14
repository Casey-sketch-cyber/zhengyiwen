# T3 语义角色双 VLM 公开基准评测与 OCR 字号估计报告（基准与字号阶段）

- **日期**：2026-12-08
- **执行者**：Gemini（在本项目专用 Colab NVIDIA L4 GPU 运行时 `runtimes/zhengyiwen-p2-l4`［23.7 GB VRAM / 12 核 / 56.9 GB RAM］独立会话 `zhengyiwen-gpu` 执行全量 4,445 元素双 VLM 评测与 400 元素重复稳定性检验；本地完成 OCR 字号估计、单元测试、SHA-256 校验与四联图绘制）
- **当前关口状态**：**T3 B1 一次性留出验收已完成（停下等 Claude 审查定案）**——沿用 `main` 冻结 7 类提示词（`8ec9f60`）+ 确定性 7→3 折叠在第三个全新双零重叠 Rico `train` 留出集（1,300 屏 / 2,100 真值框）上，主模型 `Qwen3-VL-8B` 达未加权 $\kappa = 0.7107$（$\ge 0.70$ ✅）、加权 $\kappa = 0.7181$（$\ge 0.70$ ✅）、`text` F1 $= 0.7969$（$\ge 0.75$ ✅）、`visual_media` F1 $= 0.8825$（$\ge 0.75$ ✅），但 **`interactive_control` 未加权 F1 $= 0.7458 < 0.75$（差 `0.0042` ❌）**；主管线 A 检测框口径加权 $\kappa = 0.6880$（较真值框降幅 `0.0301 < 0.10`，未触发额外讨论）。严格按 [docs/reviews/discussion-t3-semantic-taxonomy.md](../docs/reviews/discussion-t3-semantic-taxonomy.md) 第 3–4 轮预注册硬门槛判定 **`passed = false`**，按规则 4 停止一切 VLM 尝试、触发确定性检测器元素类型退路（`text / non_text / face`），未运行 UEyes 全量标注，提交 PR 等待 Claude 审查定案。
- **核心代码与配置**：
  - 配置文件：[configs/t3_semantic_roles.yaml](../configs/t3_semantic_roles.yaml)
  - 基准映射与加权评测：[src/annotation/benchmark_prep.py](../src/annotation/benchmark_prep.py)
  - 双图提示与 OCR 字号估计：[src/annotation/vlm_annotator.py](../src/annotation/vlm_annotator.py)
  - 基准构建脚本：[scripts/prepare_t3_benchmarks.py](../scripts/prepare_t3_benchmarks.py)
  - 双 VLM 分片推理脚本：[scripts/run_t3_vlm_inference.py](../scripts/run_t3_vlm_inference.py)
  - 基准汇总与诊断绘图：[scripts/evaluate_t3_benchmarks.py](../scripts/evaluate_t3_benchmarks.py)、[scripts/plot_t3_diagnostics.py](../scripts/plot_t3_diagnostics.py)、[scripts/run_t3_ocr_font_sizes.py](../scripts/run_t3_ocr_font_sizes.py)
  - 单元测试：[tests/test_t3_benchmark_prep.py](../tests/test_t3_benchmark_prep.py)、[tests/test_t3_vlm_eval.py](../tests/test_t3_vlm_eval.py)
- **数据汇总与校验清单**：
  - 评测总摘要 JSON：[outputs/t3/t3_benchmark_eval_summary.json](../outputs/t3/t3_benchmark_eval_summary.json)
  - 基准 CSV：[T3_benchmark_label_dist.csv](T3_benchmark_label_dist.csv)、[T3_sampling_weights.csv](T3_sampling_weights.csv)、[T3_benchmark_overall.csv](T3_benchmark_overall.csv)、[T3_benchmark_per_class.csv](T3_benchmark_per_class.csv)、[T3_benchmark_clutter_tertiles.csv](T3_benchmark_clutter_tertiles.csv)
  - OCR 字号汇总与校验：[T3_ocr_font_size_summary.csv](T3_ocr_font_size_summary.csv)、[outputs/manifest/t3_ocr_checksums.json](../outputs/manifest/t3_ocr_checksums.json)、[outputs/manifest/t3_bench_checksums.json](../outputs/manifest/t3_bench_checksums.json)

---

## 1. 扩大公开基准构建与两项重大坐标系修复

按 `docs/TASKS.md` 与 `docs/reviews/claude-gate1c-r-review.md` 要求，评测集已从 PR #11 的 300+300 屏扩大至 **T1c-r 全部可用基准屏**（精确对齐 `t4r_t1cr_final_benchmark.parquet` 的图像清单，并挂接 T4-r 原版 Rosenholtz 金字塔核计算的整图拥挤度 `final_fc_orig` 与三分位）。

在冒烟阶段通过 AI 视觉检查错误样例裁剪图，发现了两套公开基准的**两项真实坐标系缺陷并完成修复**：
1. **Rico-Semantics（`bevaya/RICO-WidgetCaptioning`）约 27% 屏幕纵向/弹窗偏移修复**：约 25% 的 Rico 屏幕根 `bounds` 为 `[0, 0, 1440, 2392]`（排除底部 Android 导航栏）或弹窗子框（如 `[36, 508, 1403, 1967]`），但截图本身始终为完整 `1080×1920`（`1440×2560` 设备画布）。将节点坐标改为严格按固定 `1440×2560`（横屏 `2560×1440`）设备画布缩放后，视觉核对确认 100% 像素级精准对齐。
2. **WebUI（`biglab/webui-7k-elements`）25% Retina 截图 `devicePixelRatio` 修复**：1,050 页中 `iPhone-13 Pro`（141 页，截图 `1170×2532`，CSS 视口 `390×844`，`dpr = 3.0`）与 `iPad-Pro`（121 页，截图 `2048×2732`，CSS 视口 `1024×1366`，`dpr = 2.0`）的 `borderBoxes` 为 CSS 逻辑像素。乘以对应 `dpr` 并严格剔除首屏视口外的滚屏 DOM 节点（同时沿用 T1c-r 的 `L* std ≥ 3.0` 可见性过滤，剔除 354 条 Rico 与 2,939 条 WebUI 不可见纯色框）后，框位完全对齐。

### 扩大基准总体规模与分层抽样权重（完整见 [T3_sampling_weights.csv](T3_sampling_weights.csv)）

为覆盖全部基准屏同时控制推理成本，在两套全量基准上按 `语义角色 × 拥挤三分位` 固定种子 `42` 分层抽样（每类上限 400 条，稀疏类全取），并保存精确逆概率抽样权重 `w = N_stratum / n_stratum`（权重和精确还原总体元素数）：

| 基准 | 有效图像数 | 全量可见映射元素数 | 抽样覆盖图像数 | 抽样评测元素数 | 各类抽样权重范围 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Rico（主，移动端）** | **1,234** | **18,830** | 942 | **2,072** | `1.0`（navigation 全取 72 条）至 `19.22`（text_content 400/7,688） |
| **WebUI（次，网页端）** | **1,045** | **30,741** | 784 | **2,373** | `1.0`（navigation 22、input 351 全取）至 `62.79`（body_text 400/25,117） |

---

## 2. 零泄漏开源 VLM 筛选与双图提示迭代（全流程零人工）

严格排除可能使用 Rico/WebUI 微调的 GUI 专用模型（如 `UI-TARS`、`OS-Atlas`，避免基准数据泄漏），在 240 条 Rico + 262 条 WebUI 冒烟集上系统比较了 **5 个通用开源基础 VLM** 与 **4 种提示/解码范式**：
- **双图提示工程**：图 1 为全屏上下文图（外扩 2 px 红框 + 白边轮廓），图 2 为宽边距（45%，`28–96 px`）局部放大裁剪图（红框刻意**外扩 3 px**，避免压盖 Material Design 输入框下划线与按钮边框）；提示词仅附加基准与 UEyes 均可得的归一化几何坐标。
- **单次前向精确 logit 打分（`mode="logit"`）**：针对 7 个互斥选项字母 `A–G` 执行确定性单次前向（`use_cache=False, logits_to_keep=1`），消除自回归解码与 JSON 解析失败（**解析错误率 `0.00%`**），同时输出校准置信度 `pred_prob`；对比实验确认其高于语义首词元 prefill（Rico `0.691` vs `0.598`）及微思维链（Rico `0.691` vs `0.655`）。
- **模型筛选结果（冒烟集 Rico 总体加权 κ）**：
  - `Qwen/Qwen2.5-VL-7B-Instruct`（`bf16`）：`0.480`
  - `OpenGVLab/InternVL3_5-8B-HF`（`bf16`, Apache-2.0）：`0.539`
  - `OpenGVLab/InternVL3-14B-hf`（`4-bit NF4`）：`0.604`
  - `OpenGVLab/InternVL3-8B-hf`（`bf16`, 独立 InternViT 视觉主干）：**`0.616`**（WebUI 总体加权准确率 `79.6%`）→ 选定为**独立次模型**
  - `Qwen/Qwen3-VL-8B-Instruct`（`bf16`, Apache-2.0, `full=768, crop=336`）：**`0.705`** → 选定为**主模型**
  - （注：`Qwen/Qwen3-VL-30B-A3B-Instruct` 4-bit 超 L4 单卡 22 GB 显存上限无法单卡加载。）

锁定参与全量基准评测的两套独立开源模型精确版本：
- **主模型**：`Qwen/Qwen3-VL-8B-Instruct`（HF commit `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`，Apache-2.0，`bf16 + sdpa`，`full=768, crop=336, bs=8`）
- **次模型**：`OpenGVLab/InternVL3-8B-hf`（HF commit `259a3b64a14623c0ec91a045cb43f7c5af5fa6af`，独立 InternViT 视觉编码器，`bf16 + sdpa`，`full=448, crop=224, max_patches=1, bs=8`）

---

## 3. 全量扩大基准（4,445 元素）双 VLM 评测结果

全量推理耗时 `63.0 min`（主模型 `2.4 elem/s`、次模型 `3.0 elem/s`，全部 4,445 条解析错误均为 `0`），预测结果均已持久化至本地 `data/interim/t3_bench_preds/`。

### 3.1 总体准确率、Cohen's κ 与 Macro-F1（[T3_benchmark_overall.csv](T3_benchmark_overall.csv)）

| 基准 | 模型 | 加权口径 | 样本数（权重和） | 准确率 | Cohen's κ | Macro-F1 | 解析错误 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Rico（主，6 类折叠）** | **Qwen3-VL-8B（主）** | 未加权 | 2,072 | 70.27% | **0.6337** | 0.6798 | 0 |
| **Rico（主，6 类折叠）** | **Qwen3-VL-8B（主）** | **总体加权** | 2,072 (18,830) | **73.20%** | **0.6391** | 0.6219 | 0 |
| Rico（主，6 类折叠） | InternVL3-8B（次） | 未加权 | 2,072 | 63.13% | 0.5488 | 0.5947 | 0 |
| Rico（主，6 类折叠） | InternVL3-8B（次） | 总体加权 | 2,072 (18,830) | 70.57% | 0.5996 | 0.5656 | 0 |
| **WebUI（次，7 类）** | **Qwen3-VL-8B（主）** | 未加权 | 2,373 | 60.09% | 0.5226 | 0.5269 | 0 |
| **WebUI（次，7 类）** | **Qwen3-VL-8B（主）** | 总体加权 | 2,373 (30,741) | 64.54% | 0.3103 | 0.4359 | 0 |
| WebUI（次，7 类） | InternVL3-8B（次） | 未加权 | 2,373 | 56.68% | 0.4840 | 0.5113 | 0 |
| WebUI（次，7 类） | InternVL3-8B（次） | 总体加权 | 2,373 (30,741) | 69.85% | 0.3278 | 0.4072 | 0 |

### 3.2 主模型各类别 Precision / Recall / F1（[T3_benchmark_per_class.csv](T3_benchmark_per_class.csv)）

| 角色 | Rico 未加权 F1 (P / R) | **Rico 总体加权 F1** | WebUI 未加权 F1 (P / R) | WebUI 总体加权 F1 |
| --- | ---: | ---: | ---: | ---: |
| `text_content` *(Rico 合并)* | 0.731 (0.652 / 0.830) | **0.845 ✅** | — | — |
| `heading_title` | — | — | 0.577 (0.668 / 0.508) | 0.470 |
| `body_text` | — | — | 0.583 (0.517 / 0.668) | **0.783 ✅** |
| `input_control` | **0.840** (0.869 / 0.813) | **0.752 ✅** | **0.810** (0.943 / 0.709) | **0.777 ✅** |
| `icon` | 0.726 (0.645 / 0.830) | **0.759 ✅** | 0.545 (0.548 / 0.543) | 0.388 |
| `image_media` | 0.579 (0.839 / 0.443) | 0.578 ⚠️ | 0.560 (0.618 / 0.513) | 0.509 |
| `button_cta` | 0.628 (0.625 / 0.630) | 0.556 ⚠️ | 0.614 (0.539 / 0.713) | 0.125 |
| `navigation` *(稀疏叶节点)* | 0.576 (0.633 / 0.528) | 0.242 | 0.000 (0.000 / 0.000) | 0.000 |

### 3.3 拥挤三分位稳定性（验证高拥挤组无系统性误标，[T3_benchmark_clutter_tertiles.csv](T3_benchmark_clutter_tertiles.csv)）

基于 T4-r 原版 Rosenholtz Feature Congestion 对两套基准图像按低（T1）、中（T2）、高（T3）三分位分层：
- **Rico 主模型（总体加权）**：低拥挤 `Acc = 71.25% (κ = 0.621)` → 中拥挤 `72.13% (0.625)` → 高拥挤 **`74.94% (0.656)`**，**高减低 `ΔAcc = +3.68 pp`、`Δκ = +0.036`**（未加权 `70.76% → 71.31% → 69.21%`，`ΔAcc = -1.55 pp`、`Δκ = -0.019`）。**明确证实高拥挤移动端界面不存在系统性误标。**
- **WebUI 主模型（未加权）**：低拥挤 `67.32% (0.609)` → 中拥挤 `53.85% (0.445)` → 高拥挤 `60.94% (0.532)`（呈非单调波动；次模型 `InternVL3` 总体加权高减低 `ΔAcc = +4.17 pp`）。

### 3.4 双模型跨架构一致性与重复推理稳定性

- **两套独立模型一致性（`Qwen3-VL-8B` vs `InternVL3-8B`）**：
  - Rico 6 类评测口径：未加权一致率 **`78.52%`（κ = `0.731`）**，总体加权一致率 **`81.49%`（κ = `0.747`）**；
  - Rico 7 类原始口径：未加权一致率 **`76.11%`（κ = `0.710`）**，总体加权一致率 **`76.99%`（κ = `0.711`）**；
  - WebUI 7 类原始口径：未加权一致率 **`76.40%`（κ = `0.716`）**，总体加权一致率 **`77.63%`（κ = `0.619`）**。
- **主模型重复推理稳定性（n = 400，Rico 200 + WebUI 200）**：
  - 逆序且改变批次大小复跑（`bs=4` 逆序 vs `bs=8` 排序）：一致率 **`97.25%`（κ = `0.967`）**（仅 bf16 批内填充引起的极微小边界浮点差异）；
  - 视口缩放微扰复跑（`720/320` vs `768/336`）：一致率 **`92.25%`（κ = `0.906`）**。

### 3.5 分类粒度敏感性剖析（为何发起逻辑级讨论）

在零重训、直接基于现有 7 类输出事后折叠的条件下：
- 仅合并存在基准定义歧义的 `icon + image_media → visual_media`（6 类总体系 / Rico 5 类）：Rico 立即达 **未加权 `Acc = 77.85%, κ = 0.7022`、总体加权 `Acc = 80.20%, κ = 0.7094`**，`visual_media` 加权 F1 升至 **`0.887`**；
- 进一步收敛为 4 类功能角色（`heading_title` / `body_text` / `interactive_control` / `visual_media`）：Rico 3 类折算达 **加权 `Acc = 81.66%, κ = 0.7197`**，WebUI 3 类未加权达 **`Acc = 76.32%, κ = 0.6448`** 且三大类 F1 全部在 `0.75–0.78`。

详见 [docs/reviews/discussion-t3-semantic-taxonomy.md](../docs/reviews/discussion-t3-semantic-taxonomy.md)。

![T3 双 VLM 基准评测四联诊断图](figures/T3_benchmark_diagnostics.png)

---

## 4. UEyes 全量 OCR 字号估计（已完成并本地持久化）

调用 `src/annotation/vlm_annotator.py::estimate_ocr_font_sizes` 对主管线 A 全部 **103,959 个 UEyes 元素**（其中 RapidOCR 检出文字行 **68,572 个**）按 UEyes 实际呈现屏幕尺度（`1920×1200` 等比适配，`39.4 px/deg`）计算屏幕像素字号 `font_size_screen_px`、视角字号 `font_size_deg`、相对高度 `font_size_norm` 与对数字号 `font_size_log`（非文字元素为 `NaN` 伴 `has_font_size = False`）。

持久化文件：`data/interim/ueyes_ocr_font_sizes.parquet`（103,959 行，874,577 字节，SHA-256 `59386fee5aa6...`，清单见 [outputs/manifest/t3_ocr_checksums.json](../outputs/manifest/t3_ocr_checksums.json)）。完整分布见 [T3_ocr_font_size_summary.csv](T3_ocr_font_size_summary.csv)：

| 分组 | 文字元素数 | 均值 ± SD (screen px) | P5 / P25 / **中位数** / P75 / P95 (px) | 中位视角 (°) | `font_size_log` 均值 |
| --- | ---: | ---: | --- | ---: | ---: |
| **全量 (`overall`)** | **68,572** | **33.22 ± 26.13** | 15.0 / 23.0 / **28.12** / 35.7 / 64.1 | **0.714°** | 3.3773 |
| `desktop` | 16,913 | 36.24 ± 24.96 | 19.4 / 26.9 / **32.38** / 39.6 / 61.1 | 0.822° | 3.4987 |
| `mobile` | 10,100 | 30.30 ± 13.12 | 15.1 / 24.4 / **28.75** / 33.8 / 46.9 | 0.730° | 3.3475 |
| `poster` | 16,958 | 33.72 ± 37.01 | 12.1 / 17.4 / **23.58** / 34.9 / 90.0 | 0.598° | 3.2737 |
| `web` | 24,601 | 32.00 ± 21.16 | 19.5 / 24.0 / **27.00** / 33.0 / 58.5 | 0.685° | 3.3775 |

四类界面文字视角中位数集中在 `0.60°–0.82°`，其中 `poster` 呈现出符合海报排版特征的最大字号跨度（P5 `12.1 px` 小注脚至 P95 `90.0 px` 主标，SD `37.0 px`），`mobile` 字号规范最一致（SD `13.1 px`）。

---

## 5. 验证与未完成项

- **已验证**：
  - 本地单元测试：`.\.venv\Scripts\pytest.exe -v`（新增 `tests/test_t3_vlm_eval.py` 5 项测试：双图红框构建与放大、JSON/字母角色解析器、逆概率分层抽样权重守恒、加权分类指标与两模型一致性、OCR 视口等比字号缩放），全部通过；
  - 代码检查：`.\.venv\Scripts\ruff.exe check .`（0 警告）；
  - 视觉核验：`reports/figures/T3_benchmark_diagnostics.png` 及 Rico/WebUI 坐标系修正前后抽样图均已视觉检查无误。
- **按讨论机制暂缓（未完成）**：
  - UEyes 全量 103,959 元素的双 VLM 语义标注（`data/interim/ueyes_semantic_roles.parquet`）待 [docs/reviews/discussion-t3-semantic-taxonomy.md](../docs/reviews/discussion-t3-semantic-taxonomy.md) 与 Claude 达成一致后立即在专用 L4 GPU 上分片运行。

---

## 6. A3 三类冻结版全新 Rico 留出集验收与诊断（2026-12-08）

### 6.1 冻结协议与零重叠留出集构建

按 [docs/reviews/discussion-t3-semantic-taxonomy.md](../docs/reviews/discussion-t3-semantic-taxonomy.md) 双方一致达成的 A3 方案与严格留出验收规则执行：

1. **先冻结后评测**：在分支 `gemini/T3-a3-holdout-gate` 首个提交 **`8b34632e994aee73abfdc374e7513cb36bc37bf7`** 冻结 A3 三类直接提示词（`configs/t3_semantic_roles.yaml` `version: "2.0-A3-frozen"`，`src/annotation/vlm_annotator.py::build_role_prompt_texts_a3`）、双模型精确版本（`Qwen/Qwen3-VL-8B-Instruct` `rev=0c351dd0...`、`OpenGVLab/InternVL3-8B-hf` `rev=259a3b64...`）与双图预处理参数，评测全程未作任何改动。
2. **全新零重叠 Rico 留出集（`val` 分片）**：脚本 [scripts/prepare_t3_holdout_and_crello.py](../scripts/prepare_t3_holdout_and_crello.py) 从 `bevaya/RICO-WidgetCaptioning` 独立 `val` 分片（`val-00000` + `val-00001`）提取全部 **1,292 个唯一 `screenId`**（19,260 个可见叶节点，剔除 408 个 `L* std < 3.0` 不可见框），硬断言确认与历史 `test` 分片（1,265 屏）**零重叠（交集 = 0）**。并行计算全部 1,292 屏的原版 Rosenholtz FC 拥挤度并划分三分位后，按 `role_a3 × clutter_tertile` 固定种子（`42`）分层抽取 **2,100 个均衡元素**（`700 text / 700 interactive_control / 700 visual_media`，覆盖 927 屏），记录精确逆概率抽样权重（见 [T3_a3_sampling_weights.csv](T3_a3_sampling_weights.csv)）。
3. **Crello 平面海报补充集（`cdla-permissive-2.0`）**：从 `cyberagent/crello` `test-00000-of-00004.parquet`（493 张海报，已核实许可证 `cdla-permissive-2.0` 允许二次研究使用）提取 490 张有效海报、3,544 个可见前景元素（`TextElement -> text`；`ImageElement / SvgElement / SvgMaskElement -> visual_media`；剔除 `ColoredBackground`、透明度 `< 0.5`、旋转角 `> 5°` 及面积占比 `>= 0.45` 的背景层），分层抽样 **600 个元素**（`300 text + 300 visual_media`，覆盖 330 张海报）用于检验静态平面海报场景下 `text` 与 `visual_media` 的分辨力以及 `interactive_control` 误报率。
4. **计算与产物校验**：在专用 Colab L4 运行时 `runtimes/zhengyiwen-p2-l4` 上分片完成全部 9 组推理（总计 12,146 元素推理，总耗时 85.9 分钟，解析错误率 `0.00%`），结果持久化至 `data/interim/t3_a3_preds/`，SHA-256 清单见 [outputs/manifest/t3_a3_holdout_checksums.json](../outputs/manifest/t3_a3_holdout_checksums.json) 与 [outputs/manifest/t3_a3_holdout_bench_checksums.json](../outputs/manifest/t3_a3_holdout_bench_checksums.json)。

### 6.2 全套定量指标汇总（关口判定：主模型未通过）

完整结构化指标见 [outputs/t3/t3_a3_holdout_eval_summary.json](../outputs/t3/t3_a3_holdout_eval_summary.json)、[T3_a3_holdout_overall.csv](T3_a3_holdout_overall.csv) 与 [T3_a3_holdout_per_class.csv](T3_a3_holdout_per_class.csv)：

| 基准集 | 模型（冻结提交 `8b34632`） | 图像 / 元素 | 未加权 Acc | **未加权 $\kappa$** | 未加权 Macro-F1 | 加权 Acc | **加权 $\kappa$** | `text` Unw F1 | `interactive` Unw F1 | `visual_media` Unw F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **全新 Rico 留出集（主验收关口）** | **`Qwen3-VL-8B`（主）** | 927 / 2,100 | 64.90% | **0.4736** | 0.6469 | 60.72% | **0.4416** | 0.7279 | 0.6391 | 0.5737 |
| **全新 Rico 留出集（次模型）** | **`InternVL3-8B`（次）** | 927 / 2,100 | 79.67% | **0.6950** | 0.7971 | 80.83% | **0.7058** | 0.8076 | 0.7405 | 0.8432 |
| Rico 开发集（直接 3 类对照，非验收） | `Qwen3-VL-8B` | 942 / 2,072 | 65.54% | **0.4511** | 0.6514 | 61.42% | **0.4484** | 0.7010 | 0.6845 | 0.5688 |
| WebUI 3 类（次要基准） | `Qwen3-VL-8B` | 784 / 2,373 | 71.34% | 0.5715 | 0.7125 | 53.88% | 0.1819 | 0.6427 | 0.7090 | 0.7857 |
| WebUI 3 类（次要基准） | `InternVL3-8B` | 784 / 2,373 | 80.15% | **0.7021** | 0.8009 | 85.04% | 0.4823 | 0.8165 | 0.7834 | 0.8027 |
| Crello 静态海报（补充，无控件） | `Qwen3-VL-8B` | 330 / 600 | 68.33% | 0.4501（条件二类 0.615） | 0.7369 | 69.12% | 0.4549 | 0.7556 | FP **15.17%** | 0.7182 |
| Crello 静态海报（补充，无控件） | `InternVL3-8B` | 330 / 600 | 75.67% | 0.5237（条件二类 0.547） | 0.7534 | 77.20% | 0.5385 | 0.8072 | FP **2.17%** | 0.6996 |

- **关口核验结果**：主模型 `Qwen3-VL-8B-Instruct` 未达到预注册门槛（未加权 $\kappa = 0.4736 < 0.70$，加权 $\kappa = 0.4416 < 0.70$，三类未加权 F1 均低于 `0.75`），**关口判定为不通过**，已立即停下进入第 3 轮讨论，未在留出集上做任何提示词修改，也未运行 UEyes 全量标注。
- **重复推理稳定性（400 个留出集分层元素）**：
  - 逆序输入 + `batch_size = 4` 确定性复测：与基线完全一致率 **`96.75%`**（$\kappa = 0.9407$，平均置信度绝对差 `0.0208`）；
  - 分辨率微扰（`720 / 320 / 104` vs `768 / 336 / 112`）：一致率 **`93.75%`**（$\kappa = 0.8839$，平均置信度绝对差 `0.0426`）。
- **双模型跨架构一致率**：因 `Qwen3-VL-8B` 发生显著的 `interactive_control` 过度预测，两模型在全新 Rico 留出集上的一致率降至 `69.57%`（未加权 $\kappa = 0.5425$；加权 `67.62%`, $\kappa = 0.5287$），在 Crello 上为 `81.83%`（$\kappa = 0.6561$）。

### 6.3 跨拥挤三分位稳定性（原版 Rosenholtz FC）

明细见 [T3_a3_holdout_clutter_tertiles.csv](T3_a3_holdout_clutter_tertiles.csv)：

| 基准 | 模型 | Low FC 三分位（Unw / W $\kappa$） | Medium FC 三分位（Unw / W $\kappa$） | High FC 三分位（Unw / W $\kappa$） | 高减低 $\Delta\kappa$（Unw / W） |
| --- | --- | --- | --- | --- | --- |
| **全新 Rico 留出集** | `Qwen3-VL-8B` | 0.4487 / 0.4061 | 0.4908 / 0.4597 | 0.4647 / 0.4401 | `+0.0160 / +0.0341` |
| **全新 Rico 留出集** | **`InternVL3-8B`** | **0.6771 / 0.6694** | **0.7016 / 0.7209** | **0.6938 / 0.7100** | **`+0.0167 / +0.0406`** |
| WebUI 3 类 | `InternVL3-8B` | 0.7417 / 0.5431 | 0.6699 / 0.4630 | 0.6976 / 0.4490 | `-0.0441 / -0.0941` |

两模型在全新 Rico 留出集上均无高拥挤系统性性能滑坡（高拥挤三分位反略高于低拥挤三分位）。

### 6.4 根因解剖与诊断图

![T3 A3 三类冻结版留出验收四联诊断图](figures/T3_a3_holdout_diagnostics.png)

1. **排除了留出集过拟合**：`Qwen3-VL-8B` 冻结直接 3 类提示词在全新留出集（未加权 $\kappa = 0.4736$，加权 `0.4416`）与原 Rico 开发集（未加权 $\kappa = 0.4511$，加权 `0.4484`）表现完全一致（$\Delta\kappa = +0.0225 / -0.0069$），说明并非从开发集到留出集的泛化衰减。
2. **定位到直接 3 类提示词在 `Qwen3-VL-8B` 上的“交互控件引力陷阱”**：
   - 混淆矩阵显示 `Qwen3-VL-8B` 将 `60.1%`（1,262/2,100）的留出元素以中位置信度 `0.99999` 判为 `interactive_control`，其中 `Icon` 类的 **67.3%（255/379）**、`Image` 类的 **42.0%（134/319）** 与 `Text` 类的 **34.9%（244/700）** 被吸进 `interactive_control`；在无交互控件的 Crello 静态海报上也出现 **15.17%（91/600）** 的 `interactive_control` 误报。
   - 当推理提示词去掉显式视觉形式选项 `F. icon` 和 `G. image_media` 后，具备强 GUI 点击先验的 `Qwen3-VL-8B` 按功能可点击性压倒了边界规则说明；而独立视觉编码器架构的 `InternVL3-8B` 未受此陷阱影响（Rico 留出加权 $\kappa = 0.7058$、未加权 `0.6950`；WebUI 未加权 `0.7021`；Crello 误报仅 `2.17%`，`TextElement` 召回 `97.0%`，`ImageElement+SvgMaskElement` 召回 `86.4%`）。
3. **方法局限性披露**：通用开源 VLM（`Qwen3-VL-8B-Instruct` 与 `OpenGVLab/InternVL3-8B-hf`）的预训练语料未公开逐图清单，**无法完全排除其预训练阶段曾见过部分公开 Rico 截图的可能性**；独立划分 `val`/`train` 留出集可严格避免本项目提示词调优带来的过拟合，但不能等价于绝对未见预训练域外数据，因此在方法与局限章节中必须如实披露，并配合 WebUI 与 Crello 跨领域基准共同呈现。
4. **下一步**：已在 [docs/reviews/discussion-t3-semantic-taxonomy.md](../docs/reviews/discussion-t3-semantic-taxonomy.md) 发起第 3 轮讨论，建议优先评估 **方案 B1**（沿用 PR #17 在 `main` 已冻结的 7 类细粒度视觉形式提示词 `8ec9f60` 保持 `icon`/`image_media` 锚点，经确定性 7→3 折叠输出 A3 三类，并在与 `test`/`val` 双零重叠的全新 Rico `train` 留出集上做一次性验收），停下等待 Claude 审查并定案。

---

## 7. B1 冻结 7→3 折叠在第三个全新 Rico `train` 留出集（真值框 + 检测框）的一次性验收（2026-12-14）

### 7.1 冻结协议、零重叠核验与检测框口径构建

严格执行 [docs/reviews/discussion-t3-semantic-taxonomy.md](../docs/reviews/discussion-t3-semantic-taxonomy.md) 第 3–4 轮双方达成一致的 5 条规则，全程零提示词改动、零留出集调优：

1. **双冻结校验**：
   - 7 类视觉形式推理提示词与双图预处理函数严格沿用 `main` 提交 **`8ec9f60`**（程序硬断言 `src/annotation/vlm_annotator.py::build_role_prompt_texts` 与 `build_dual_images` 与 `8ec9f60` 逐字节一致）；
   - B1 抽样规则、模型版本、检测框口径与失败退路在触碰任何 `train` 留出数据前已冻结于提交 **`7a94c8ffbea67ff4e998f9d26b1a719f2782aaa4`**（[configs/t3_semantic_roles.yaml](../configs/t3_semantic_roles.yaml) `version: "2.1-B1-frozen"`）与 **`6bf7394ef43a66881e19e112ba6008028d05cf4d`**（[scripts/prepare_t3_b1_train_holdout.py](../scripts/prepare_t3_b1_train_holdout.py)）。
2. **双零重叠 Rico `train` 留出集（真值框口径）**：
   - 合并 `bevaya/RICO-WidgetCaptioning` 全部历史 `test`（1,265 屏）与 `val`（1,292 屏）形成 **2,557 屏强制排除集**，扫描 `train-00000..00002` 中 2,060 个候选未见屏，按固定种子 `42` 抽取 **1,300 个有效未见屏幕**（`dropped_screens = 0`；硬断言与 `test` 和 `val` 交集均为 `0`），提取 **20,437 个可见叶节点**（剔除 363 个 `L* std < 3.0` 不可见框：`text 8,581`、`visual_media 7,926`、`interactive_control 3,930`）。
   - 计算全部 1,300 屏原版 Rosenholtz FC（`960×600`）并划分三分位后，按 `role_a3 × clutter_tertile` 固定种子 `42` 分层均衡抽取 **2,100 个真值框元素**（每类 700，覆盖 962 屏），精确逆概率权重见 [T3_b1_sampling_weights.csv](T3_b1_sampling_weights.csv)。
3. **主管线 A 检测框口径（规则 3 新增）**：
   - 在上述同一批 1,300 屏上运行与 UEyes 全量分割参数完全一致的 T1c 主管线 A（`RapidOCR + OmniParser v2 + YuNet`），共检出 `51,695` 个预测框，按贪心一对一 `IoU >= 0.50` 匹配真值成功 **`10,768 / 20,437`**（框级 `Recall = 52.69%`, `Precision = 20.83%`, `F1 = 29.86%`；按真值类为 `text 4,941`、`visual_media 3,366`、`interactive_control 2,461`；按检测器类型为 `non_text 5,666`、`text 5,089`、`face 13`）。
   - 从 10,768 个匹配检测框中按 `role_a3 × clutter_tertile` 固定种子 `142` 分层均衡抽取 **2,100 个检测框**（每类 700，覆盖 931 屏），输入 VLM 的几何坐标严格为**主管线 A 预测框坐标**。
4. **执行环境、复现命令与校验和**：
   - 第 1 阶段留出集与主管线 A 检测在 Colab `T4`（`906.6 s`）完成并经 SHA-256 持久化（[outputs/manifest/t3_b1_bench_checksums.json](../outputs/manifest/t3_b1_bench_checksums.json)）；
   - 第 2 阶段全部 6 组冻结 `bf16 + sdpa` 双 VLM 推理（共 9,200 元素推理，离线加载精确 HF 冻结权重 `Qwen/Qwen3-VL-8B-Instruct@0c351dd0...` 与 `OpenGVLab/InternVL3-8B-hf@259a3b64...`）因 Colab 高阶 GPU 配额受限，按用户指示在 AutoDL `RTX 3090 24 GB` 数据盘隔离环境中完成（总耗时 `2,561.5 s` / `42.7 min`，解析错误率 **`0.00%`**），全部 6 份预测表均通过 SHA-256 校验持久化至本地 `data/interim/t3_b1_preds/`（清单见 [outputs/manifest/t3_b1_holdout_checksums.json](../outputs/manifest/t3_b1_holdout_checksums.json)）。
   - **一键复现命令**（全部脚本已入库）：
     ```bash
     # 1. 构建双零重叠 Rico train 留出集（真值框 2,100 + 主管线 A 检测框 2,100）
     python scripts/prepare_t3_b1_train_holdout.py --n-screens 1300 --max-per-role 700 --seed 42
     # 2. 若在独立 GPU 环境接续推理，还原 1,163 张留出截图并校验像素尺寸
     python scripts/restore_t3_b1_images.py --interim-dir data/interim --rico-dir <rico_cache_dir> --image-dir <b1_img_dir>
     # 3. 顺序执行全部 6 组冻结 roles_7 双 VLM 推理并自动调用 evaluate_t3_b1_holdout.py 产出汇总与四联图
     python scripts/run_t3_b1_vlm_suite.py --interim-dir data/interim --image-dir <b1_img_dir> --preds-dir data/interim/t3_b1_preds --offline
     ```

### 7.2 主模型门控核验与真值框 vs 检测框对比

完整结构化指标见 [outputs/t3/t3_b1_holdout_eval_summary.json](../outputs/t3/t3_b1_holdout_eval_summary.json)、[T3_b1_holdout_overall.csv](T3_b1_holdout_overall.csv) 与 [T3_b1_holdout_per_class.csv](T3_b1_holdout_per_class.csv)：

| 评测口径（冻结 7 类提示 `8ec9f60` → 确定性 7→3 折叠） | 模型 | 图像 / 元素 | 未加权 Acc | **未加权 $\kappa$** | 加权 Acc | **加权 $\kappa$** | `text` Unw F1 | `interactive` Unw F1 | `visual_media` Unw F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Rico `train` 真值框（主模型验收关口）** | **`Qwen3-VL-8B`（主）** | 962 / 2,100 | 80.71% | **0.7107 ✅** | 81.67% | **0.7181 ✅** | **0.7969 ✅** | **0.7458 ❌** | **0.8825 ✅** |
| Rico `train` 真值框（次模型，不设门槛） | `InternVL3-8B`（次） | 962 / 2,100 | 76.00% | 0.6400 | 78.88% | 0.6716 | 0.7836 | 0.6627 | 0.8313 |
| **Rico `train` 主管线 A 检测框（规则 3 检查）** | **`Qwen3-VL-8B`（主）** | 931 / 2,100 | 79.29% | **0.6893** | 79.64% | **0.6880** | 0.8186 | 0.7382 | 0.8288 |
| Rico `train` 主管线 A 检测框（次模型） | `InternVL3-8B`（次） | 931 / 2,100 | 77.05% | 0.6557 | 79.48% | 0.6787 | 0.8083 | 0.6944 | 0.8082 |

- **关口硬门槛核验（严格按规则 1 执行，判定：`passed = false`）**：
  - 冻结 7 类视觉形式锚点彻底消除了 `val` 直接 3 类提示词的“交互控件引力陷阱”：主模型 `Qwen3-VL-8B` 在全新 `train` 真值框上的预测分布高度均衡（`text 723 / interactive_control 724 / visual_media 653`），未加权 $\kappa = 0.7107$ 与加权 $\kappa = 0.7181$ 均稳健跨过 `0.70` 门槛（较直接 3 类暴涨 `+0.237 / +0.276`），`text`（`0.7969`，加权 `0.8405`）与 `visual_media`（`0.8825`，加权 `0.8933`）大幅超过 `0.75`；
  - 但 **`interactive_control` 未加权 F1 $= 0.7458$**（Precision `0.7334`, Recall `0.7586`；加权 F1 `0.6479`），低于 `0.7500` 硬门槛 **`0.0042`**（相当于 700 个样本中差约 3 个样本）。根因仍与 PR #17 一致：静态截图上无边框纯文字 `Text Button` 与普通 `Text` 的双向混淆（133/700 真实交互控件被判为 `text`，113/700 真实文本被判为 `interactive_control`）；
  - **严格遵守预注册纪律（不事后松口、不修改门槛、不重跑）**：`gate_checks.passed = false`，按第 3 轮规则 4 **停止一切 VLM 尝试**，触发确定性退路（`role` 改用检测器元素类型 `text / non_text / face`），待 Claude 审阅本 PR 后正式定案。
- **规则 3 检测框口径检查（未触发额外讨论）**：
  - 主模型 `Qwen3-VL-8B` 在主管线 A 检测框上的加权 $\kappa$ 为 `0.6880`，较真值框（`0.7181`）仅下降 **`-0.0301`**（未加权 `-0.0214`），远低于 `0.10` 触发讨论阈值；次模型 `InternVL3-8B` 在检测框上反略升 `+0.0071`（加权）/ `+0.0157`（未加权）。
  - 按 `match_iou` 区间细分，主模型检测框加权 $\kappa$ 随框对齐精度单调微升：`0.50–0.70`（n=575）`0.6521` → `0.70–0.85`（n=821）`0.6752` → `>=0.85`（n=704）`0.7039`。按 `det_element_type` 细分：`face`（n=3）`100%` 归入 `visual_media`、`non_text`（n=1,299）准确率 `80.45%`、`text`（n=798）准确率 `77.32%`（其中 100/798 为 RapidOCR 检出的纯文字按钮）。

### 7.3 拥挤三分位稳定性、双模型一致率与重复推理稳定性

明细见 [T3_b1_holdout_clutter_tertiles.csv](T3_b1_holdout_clutter_tertiles.csv)：

| 口径 | 模型 | Low FC（Unw / W $\kappa$） | Medium FC（Unw / W $\kappa$） | High FC（Unw / W $\kappa$） | 高减低 $\Delta\kappa$（Unw / W） |
| --- | --- | --- | --- | --- | --- |
| **真值框** | **`Qwen3-VL-8B`** | 0.7141 / 0.7091 | 0.6933 / 0.7031 | **0.7189 / 0.7323** | **`+0.0048 / +0.0231`** |
| 真值框 | `InternVL3-8B` | 0.6390 / 0.6691 | 0.6272 / 0.6666 | 0.6475 / 0.6746 | `+0.0085 / +0.0056` |
| **检测框** | **`Qwen3-VL-8B`** | 0.6701 / 0.6659 | 0.6841 / 0.6806 | **0.7009 / 0.7039** | **`+0.0307 / +0.0379`** |
| 检测框 | `InternVL3-8B` | 0.6262 / 0.6466 | 0.6423 / 0.6678 | 0.6795 / 0.7030 | `+0.0534 / +0.0563` |

- **高拥挤组零滑坡**：真值框与检测框双口径、双模型在高拥挤三分位均略高于低拥挤三分位。
- **双模型跨架构一致率**：真值框口径未加权一致率 **`81.62%`（$\kappa = 0.7237$）**、加权 **`81.81%`（$\kappa = 0.7213$）**；检测框口径更高，未加权 **`84.10%`（$\kappa = 0.7603$）**、加权 **`84.89%`（$\kappa = 0.7663$）**。
- **重复推理稳定性（n = 400 真值框分层元素）**：
  - 逆序 + `bs = 4` 复跑：7→3 折叠一致率 **`99.25%`（$\kappa = 0.9887$**，置信度均差 `0.0081`；原始 7 类 `99.00%`, $\kappa = 0.9874$）；
  - 分辨率微扰（`720 / 320 / 104` vs `768 / 336 / 112`）：7→3 折叠一致率 **`93.25%`（$\kappa = 0.8987$**，置信度均差 `0.0411`；原始 7 类 `91.00%`, $\kappa = 0.8865$）。

![T3 B1 冻结 7→3 折叠留出验收四联诊断图](figures/T3_b1_holdout_diagnostics.png)

### 7.4 全部三次语义标注验收时间顺序总览（按规则 5 完整入档并进补充材料）

| 次序 | 日期 / PR | 冻结提交哈希 | 评测集与样本量 | 提示词与折叠方案 | 主模型（`Qwen3-VL-8B`）未加权 / 加权 $\kappa$ | 主模型关键类未加权 F1 | 关口判定 |
| :---: | --- | --- | --- | --- | --- | --- | --- |
| **1** | 2026-12-08 / PR #17 | `8ec9f60` | Rico 开发集 `test`（1,234 屏 / 2,072 真值框） | 7 类提示词，原 Rico 6 类评测 | `0.6337 / 0.6391` | `image_media 0.579`、`button_cta 0.628`、`nav 0.576` | **未通过**（发起第 1 轮讨论） |
| **2** | 2026-12-08 / PR #19 | `8b34632` | 全新 Rico `val` 留出集（1,292 屏 / 2,100 真值框，与 `test` 零重叠） | A3 直接 3 类提示词（无 `icon`/`image` 锚点） | `0.4736 / 0.4416` | `text 0.728` / `interactive 0.639` / `visual_media 0.574` | **未通过**（引力陷阱，发起第 3 轮讨论） |
| **3** | 2026-12-14 / 本 PR | 提示 `8ec9f60` / 协议 `7a94c8f` | 全新 Rico `train` 留出集（1,300 屏 / 2,100 真值框 + 2,100 主管线 A 检测框，与 `test`∪`val` 双零重叠） | **B1**：沿用 `8ec9f60` 7 类提示词 + 确定性 7→3 折叠 | 真值框 **`0.7107 / 0.7181`**；检测框 `0.6893 / 0.6880`（$\Delta\kappa_w = -0.0301$） | `text 0.7969` / **`interactive 0.7458`** / `visual_media 0.8825` | **未通过（差 `0.0042`）→ 按规则 4 停止 VLM、触发检测器类型退路，待 Claude 审阅定案** |
