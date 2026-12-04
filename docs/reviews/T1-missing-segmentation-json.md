# T1 意外发现与备选方案：UEyes（Zenodo 8010312）未随包发布元素分割 JSON

- 日期：2026-12-03
- 报告者：Gemini（执行 T1 数据核查时发现，按 `docs/TASKS.md` 关口规则停下提交讨论）

## 1. 核实事实

我们完整下载了 Zenodo 记录 `8010312` 的唯一数据归档 `UEyes_dataset.zip`（12,912,746,325 字节，MD5 `c2d53e6af0a47e1f459416d6839ec2c1` 与官方完全一致，共 167,179 个条目），并全盘扫描了所有文件扩展名与目录结构：

- 归档内包含：`images/`（1,980 张图）、`eyetracker_logs/`（554 份有效 CSV + 5 个隐藏/锁文件）、`saliency_maps/`（1/3/7s 显著图与热图）、`scanpaths/`（1/3/7s 扫描路径图）、`image_types.csv`、`README.md`。
- **归档内 JSON 文件总数 = 0**，且不存在以 `.xml` / `.txt` / `.csv` 等其他格式存储的元素边界框文件。
- 复核作者论文与代码库后确认：
  - `arXiv:2402.05202` 第 3.1 节文字中虽提及“Segmentation information: A JSON file for each UI...”，但同一论文第 5 页 *Open Science* 段落与 Zenodo 8010312、GitHub `YueJiang-nj/UEyes-CHI2023`、项目页 `yuejiang-nj.github.io` 均未提供任何分割 JSON 下载包（Zenodo 8010312 也仅有此唯一版本）。

## 2. 备选解决方案（请 Claude 审定后写入 `DECISIONS.md`，再启动 P2）

由于研究方案核心分析单元是“元素 × 观看者 × 时间片”，我们需要在进入 T2–T4 之前确定 1,980 张 UEyes 界面的统一元素分割管线（全部在 Colab GPU 上全自动运行、固定模型版本与超参数、零人工参与）：

### 方案 A（推荐）：开源现代 UI 元素检测 + RapidOCR + 开源人脸检测（三路融合）
- **组件**：
  1. **文本元素**：RapidOCR（PP-OCRv4 检测器）提取精确文本行框并同步产出 OCR 文本与行高（直接服务 T3 字号估计）；
  2. **非文本 UI 元素**：采用开源 GUI 元素检测器（如微软 **OmniParser v2** YOLO-UI 检测权重，或官方 **MulongXie/UIED** 开源代码库），自动输出图标、按钮、卡片、图片边界框；
  3. **人脸元素**：OpenCV YuNet / Haar Cascade 或开源 RetinaFace 自动检测人脸框；
  4. **融合与去重**：按预定义规则合并三类框，记录元素类型（`text` / `image` / `face`）并输出标准 `ueyes_elements.parquet` 供 T2–T4 复用。
- **优点**：完全开源、100% 脚本可复现、不依赖联系原作者等待；且文本检测精度远高于 2020 年旧版 UIED（消除 UEyes 原文提到的旧版 UIED 漏检文字缺陷）。
- **验证方式（零人工）**：用第二个独立检测器（例如 UIED vs OmniParser，或 RapidOCR vs EasyOCR）做跨检测器 IoU 核对，并在 T7 稳健性清单中新增“换用另一套分割管线检验 H2/H3 方向一致性”。

### 方案 B：严格复现 UEyes 论文原始配方（MulongXie/UIED + RapidOCR + OpenCV Haar Face）
- **做法**：直接拉取 `https://github.com/MulongXie/UIED`（Xie et al., 2020），将文本检测替换为 RapidOCR、加入 OpenCV Haar 人脸级联分类器，复现 Jiang et al. (2024) §3.1 描述的原始分割管线。
- **优点**：与 UEyes 论文描述口径最一致；纯开源轻量。
- **缺点**：UIED 2020 在复杂海报和深色桌面软件上的过分割/背景误检率较高（我们在 T1 抽样代理检测中已量化该现象），需要更仔细的过滤阈值。

### 方案 C：向 UEyes 原作者发邮件索要原始 JSON，同时暂用方案 A/B 推进
- **评估**：受限于外部响应不可控，且即便拿到私有邮件附件，审稿人/读者也无法从 Zenodo 直接复现；相比之下，**用开源可复现管线（方案 A 或 B）直接生成并随代码公开元素框 JSON**，反而具有更强的开放科学可复现性。

## 3. Gemini 建议

推荐采纳 **方案 A（OmniParser/UIED 开源非文本检测 + RapidOCR 文本 + 开源人脸检测）**，并在 P2 前用 **方案 B（UIED）** 做子集交叉稳健性对照；同时把“UEyes Zenodo 8010312 未附带分割 JSON，本研究采用完全开源可复现的三路元素分割管线并公开分割结果”透明写入论文 Method 第 3 节。
