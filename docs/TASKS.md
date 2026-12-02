# 任务清单（给 Codex / Gemini 执行）

> 每个任务一个分支、一个 PR，按 `AGENTS.md` 的工作规则执行。任务按编号顺序推进，前一个合并后再开下一个（标注"可并行"的除外）。
> **P0 没通过之前（方案未定稿 v1.0），Codex 只能做 T0 和 T1，不得开始特征提取和分析。**

## 角色分工

| 角色 | 负责 |
| --- | --- |
| Claude | 方案起草与修订、审查并合并 PR、论文图的最终润色 |
| Gemini | 方案多轮审阅（P0）、文献树、遇到问题时的原因分析、论文初稿写作；**也可以执行 T0–T10 的任何任务**，在 Codex 额度不够时接力 |
| Codex | 代码、数据处理、建模、出图初稿（默认执行者） |

> 下文 T 系列任务写的"Codex"指"默认执行者"，Gemini 接手时同样适用。接手方式见 `AGENTS.md` 的"接力规则"。
> 唯一例外：同一轮里，Gemini 不审阅自己执行的代码；代码审查一律由 Claude 负责。
| 用户 | 只处理明确标为"需用户决定"的事项 |

---

## P0 方案审阅（Gemini）

### G0 方案审阅（多轮）
- 输入：`docs/RESEARCH_PLAN.md`、`docs/GEMINI_REVIEW.md`
- 做法：按 `GEMINI_REVIEW.md` 的提示逐项审阅，意见写入 `docs/reviews/gemini-round-<N>.md`，推送分支 `gemini/plan-review-<N>` 并创建 PR。
- 验收：Claude 逐条回应并修订方案；至少两轮；双方无重大分歧后，Claude 把方案版本升为 v1.0，交用户确认。

### G1 文献树（可与 T0、T1 并行）
- 按彭思达老师的 literature tree 方法（共享技能仓库 `Casey-sketch-cyber/findInnovation`）整理本课题的文献树，写入 `docs/LITERATURE_TREE.md`。
- 必须覆盖：UI 视觉显著性、视觉拥挤测量、自下而上与自上而下注意、注意的时间进程、界面计算美学指标、视觉语言模型模拟注意（如 UIGaze）。
- 每篇文献附可访问链接；不确定的条目标"待核实"，不得编造。
- 验收：Claude 抽查 10 条引用全部真实可查。

---

## P1 数据

### T0 项目骨架与环境
- 建立目录结构（见 `docs/ARCHITECTURE.md`）、Python 环境文件（`environment.yml` 或 `pyproject.toml`）、R 依赖说明（`renv` 或 `R/requirements.md`）。
- 加入代码检查与测试框架（`ruff` + `pytest`），在 `AGENTS.md` 补全真实命令。
- 验收：`pytest` 能跑通（哪怕只有 1 个冒烟测试）；`AGENTS.md` 里的命令全部可执行。

### T1 数据下载与核实
- 写 `scripts/download_ueyes.py`：从 Zenodo 记录 8010312 下载，校验 MD5（`c2d53e6af0a47e1f459416d6839ec2c1`），解压到 `data/raw/ueyes/`。
- 写 `src/data/load_ueyes.py`：读取注视日志、显著图、扫描路径、分割 JSON，统一成表格（parquet，放 `data/interim/`，不进 Git）。
- 产出 `reports/T1_data_audit.md`，必须回答：
  1. 有效参与者数、图像数、每类图像数；
  2. 每张图的观看人数分布（最小、中位、最大）；
  3. 注视坐标的坐标系与缩放方式，如何映射到截图像素；
  4. 每张图的元素数量分布、元素类型比例；
  5. 超界注视比例是否与原文（6.8%）一致；
  6. 发现的任何数据问题。
- 同时核实外部复现数据集（`RESEARCH_PLAN.md` 5.2）：许可证、能否下载、数据粒度。写入同一报告。
- 验收：报告数字可由脚本复现；Claude 审查通过。

---

## P2 特征（P0 通过后才能开始）

### T2 元素层图像特征
- 实现 `RESEARCH_PLAN.md` 6.2 表中的图像计算特征：局部颜色对比（CIELAB ΔE，环带宽度作为参数）、局部亮度对比、元素内特征拥挤、相对尺寸、位置、阅读顺序位次。
- 每个特征写单元测试（用合成图像验证，例如纯色块对白底的 ΔE 应等于理论值）。
- 产出 `reports/T2_feature_qc.md`：各特征分布、缺失率、相关矩阵、异常值样例图。
- 验收：测试通过；Claude 抽查 20 个元素的特征值合理。

### T3 语义角色标注
- 用开源视觉语言模型给每个元素标语义角色（类别表见 `RESEARCH_PLAN.md` 6.2），模型、版本、提示词、推理参数全部入库并记入 `DECISIONS.md`。
- 加 OCR 估计字号。
- 生成分层抽样的 400 个元素的人工标注表（`data/annotation/sample_400.csv` 的模板进库，标注结果由作者填写）。
- **需用户处理**：安排作者完成 400 个元素的人工标注。
- 验收：Cohen's κ ≥ 0.6（按类别分别报告）；不达标则迭代。

### T4 整图层特征（可与 T2 并行）
- 实现或移植 Feature Congestion、Subband Entropy、Edge Density（参考 Rosenholtz 2007 的 MATLAB 实现，移植后要用其示例图核对数值），接入 AIM 的相关指标。
- 计算深度显著性模型（UEyes 发布的模型或 DeepGaze 系列）在每张图上的预测，并汇总到元素层。
- 验收：移植的拥挤度指标与参考实现在示例图上的相对误差 < 5%；产出 `reports/T4_image_metrics.md`。

---

## P3 主分析

### T5 冻结假设与模型设定（Claude 主导，Codex 协助）
- 在看任何结果之前，把 H1–H5 的检验量、模型公式、变量定义、排除规则、多重比较方法写进 `DECISIONS.md`，打上 Git 标签 `prereg-v1`。
- 验收：标签已推送；之后对主分析设定的任何修改都必须在 `DECISIONS.md` 中说明理由，并在论文中披露。

### T6 GLMM 与可解释 ML
- 按 `RESEARCH_PLAN.md` 7.1–7.4 建模。GLMM 推荐用 R（`lme4`/`glmmTMB`），ML 用 Python（LightGBM + SHAP）。
- 交叉验证必须按图像分组，禁止同一张图跨训练集和测试集。
- 产出 `reports/T6_main_results.md`：每个假设一节，写明系数、置信区间、效应量、是否支持；附边际效应图和 SHAP 图初稿。
- 验收：结果可由 `make` 或单个脚本一键复现；Claude 审查统计设定无误。

---

## P4 稳健性

### T7 稳健性清单
- 完成 `RESEARCH_PLAN.md` 7.6 的 1–5、7 项，汇总成一张表：每项检验下 H2、H3 的系数方向和显著性。
- 验收：清单全部完成，不得挑选性报告。

### T8 外部复现
- 在 T1 核实可用的外部数据集上复现 H2、H3。
- 验收：`reports/T8_replication.md`。

### 遇到不利结果时
- 不砍范围，不改假设迁就结果。先请 Gemini 详细分析原因并提方案（写入 `docs/reviews/`），Claude 与 Gemini 讨论定下来后，再交 Codex 执行。

---

## P5 图表与写作

### T9 图表
- 按 `RESEARCH_PLAN.md` 第 11 节出数据图初稿（统一配色、字体、尺寸，矢量格式）。
- 图 1（框架图）由 Claude 在 PowerPoint 中绘制，不由 Codex 生成。

### T10 论文初稿（Gemini 主写，Claude 修改）
- 遵循共享写作技能仓库 `Casey-sketch-cyber/paperwrite` 中的 `research-paper-story-writing`。
- 要求：一篇只讲清楚一个核心点（显著性稀释）；句子简洁，逻辑闭环；参照 *Behavioral Sciences* Cognition 栏目已发表文章的写法。
- 验收：Claude 按写作技能清单自查后交用户。
