# 架构说明（T0 已落实）

## 目录结构

```
zhengyiwen/
├── AGENTS.md / CLAUDE.md / GEMINI.md   # AI 说明书与指针
├── README.md
├── pyproject.toml           # Python 3.11+ 依赖、pytest 与 ruff 配置
├── .env.example             # Colab MCP 环境变量示例（不含任何真实凭据）
├── docs/
│   ├── RESEARCH_PLAN.md     # 研究方案（v1.0 已定稿）
│   ├── TASKS.md             # 任务与验收标准
│   ├── GEMINI_REVIEW.md     # 方案审阅说明
│   ├── LITERATURE_SEED.md   # 已核实的起点文献
│   ├── LITERATURE_TREE.md   # 文献树（G1 产出）
│   ├── reviews/             # Gemini 审阅意见与 Claude 回应
│   ├── PROGRESS.md          # 交接记录
│   └── DECISIONS.md         # 决策与假设冻结记录
├── scripts/                 # 下载、Colab MCP 桥接与一键运行脚本
│   └── colab_bridge.py      # Google Colab 远端 MCP CLI（读取环境变量）
├── src/
│   ├── data/                # 读取与清洗 UEyes、外部数据集
│   ├── features/            # 元素层、整图层特征
│   ├── annotation/          # 视觉语言模型语义标注、OCR、κ 计算
│   ├── models/              # 可解释 ML（LightGBM + SHAP）
│   ├── viz/                 # 出图
│   └── utils/               # 复现性工具（随机种子、配置、校验和清单）
├── R/                       # GLMM、GAMM、Cox 与边际效应（含 requirements.md 与 install_packages.R）
├── tests/                   # 单元测试（pytest）
├── configs/                 # 特征参数、模型设定、提示词（含 default.yaml）
├── reports/                 # 各任务的报告（Markdown，进 Git）
├── figures/                 # 论文图（矢量格式，进 Git）
├── data/                    # 原始与中间数据（不进 Git）
│   ├── raw/  interim/  processed/  annotation/
└── outputs/                 # 缓存与模型（不进 Git）
    ├── cache/  models/
```

## 数据流

UEyes 原始文件 → `src/data`（统一为元素 × 观看者 × 互斥时间片表）→ `src/features` 与 `src/annotation`（加特征和语义角色）→ `data/processed/analysis_table.parquet` → `R/`（离散时间风险 GLMM、GAMM、两阶段元回归、Cox）与 `src/models`（LightGBM + SHAP）→ `reports/` 与 `figures/`

## 外部依赖

- 数据：UEyes（Zenodo 8010312，CC-BY-4.0）；外部复现数据集（T1 核实）。
- 模型：开源视觉语言模型、OCR、深度显著性模型（版本在 T3、T4 中记录）。
- 远端算力：通过 `scripts/colab_bridge.py` 调度 Google Colab MCP（需本地授权 gcloud ADC 与 `COLAB_QUOTA_PROJECT` 环境变量，绝不将凭据入库）。
