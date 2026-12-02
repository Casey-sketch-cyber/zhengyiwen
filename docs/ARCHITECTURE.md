# 架构说明（规划版，T0 落实后更新）

## 目录结构

```
zhengyiwen/
├── AGENTS.md / CLAUDE.md / GEMINI.md   # AI 说明书与指针
├── README.md
├── docs/
│   ├── RESEARCH_PLAN.md     # 研究方案（核心）
│   ├── TASKS.md             # 任务与验收标准
│   ├── GEMINI_REVIEW.md     # 方案审阅说明
│   ├── LITERATURE_SEED.md   # 已核实的起点文献
│   ├── LITERATURE_TREE.md   # 文献树（G1 产出）
│   ├── reviews/             # Gemini 审阅意见与 Claude 回应
│   ├── PROGRESS.md          # 交接记录
│   └── DECISIONS.md         # 决策与假设冻结记录
├── scripts/                 # 下载、一键运行脚本
├── src/
│   ├── data/                # 读取与清洗 UEyes、外部数据集
│   ├── features/            # 元素层、整图层特征
│   ├── annotation/          # 视觉语言模型语义标注、OCR、κ 计算
│   ├── models/              # 可解释 ML（LightGBM + SHAP）
│   └── viz/                 # 出图
├── R/                       # GLMM 与边际效应
├── tests/                   # 单元测试
├── configs/                 # 特征参数、模型设定、提示词
├── reports/                 # 各任务的报告（Markdown，进 Git）
├── figures/                 # 论文图（矢量格式，进 Git）
├── data/                    # 原始与中间数据（不进 Git）
│   ├── raw/  interim/  processed/  annotation/
└── outputs/                 # 缓存与模型（不进 Git）
```

## 数据流

UEyes 原始文件 → `src/data`（统一为元素 × 观看者 × 时间窗表）→ `src/features` 与 `src/annotation`（加特征和语义角色）→ `data/processed/analysis_table.parquet` → `R/`（GLMM）与 `src/models`（LightGBM + SHAP）→ `reports/` 与 `figures/`

## 外部依赖

- 数据：UEyes（Zenodo 8010312，CC-BY-4.0）；外部复现数据集（T1 核实）。
- 模型：开源视觉语言模型、OCR、深度显著性模型（版本在 T3、T4 中记录）。
- 无需任何 API 密钥；如后续需要，变量名写进 `.env.example`。
