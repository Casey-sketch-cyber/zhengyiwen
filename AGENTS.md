# AGENTS.md：给所有 AI 助手的项目说明

> Codex、Gemini、Cursor、Claude、Grok 等所有 AI 工具在本项目工作前，必须先读完本文件。
> 通用协作规范来自共享仓库 `Casey-sketch-cyber/ai-workflow`，开工前请先 `git pull` 该仓库，并按其中的 `skills/agent-session/SKILL.md` 工作。

## 项目概述

一篇投 MDPI *Behavioral Sciences*（Cognition 栏目）的论文的代码与文档：用公开眼动数据 UEyes 检验"界面越拥挤，元素靠颜色和大小抢眼的效果越弱"（显著性稀释），并分析其时间进程和界面类型差异。

- 完整方案：`docs/RESEARCH_PLAN.md`
- 任务与验收标准：`docs/TASKS.md`
- 方案审阅说明（Gemini）：`docs/GEMINI_REVIEW.md`

## 研究硬约束（任何任务都不能违反）

1. **只用公开数据，全流程零人工参与**：不做问卷、访谈或新的用户实验，也不安排任何人工标注、人工打分或人工抽检。需要验证 AI 标注或数据质量时，只能用已有的公开标注数据集或自动化方法（必要时可由 AI 做视觉检查）。
2. **假设冻结**：主分析设定在 T5 打标签 `prereg-v1` 后冻结。之后任何修改都必须在 `docs/DECISIONS.md` 中写明理由，不得事后挑选结果。
3. **交叉验证按图像分组**，同一张图不得同时出现在训练集和测试集。
4. **不编造**：文献、数字、数据集信息必须可查；查不到就写"待核实"。
5. **遇到不利结果不砍范围**：先请 Gemini 分析原因并提方案，再与 Claude 讨论决定。
6. 方案 v1.0 已确认（2026-12-03）。主分析设定在 T5 打标签前仍可按 `DECISIONS.md` 记录的理由调整，打标签后冻结。

## 技术栈（T0 中落实并更新本节）

- Python 3.11+：数据处理、图像特征、视觉语言模型标注、LightGBM、SHAP、出图。
- R 4.x：GLMM（`lme4` / `glmmTMB`）、边际效应（`emmeans` / `marginaleffects`）。
- 计算资源：GPU 训练与推理按用户指示优先在 Colab（通过 Colab MCP）上执行；用户另有指示时以最新指示为准。时间和算力充足，不要为省算力降低方案质量。长任务必须分片、可断点续跑，产出文件记录校验和。

## 环境与命令（T0 已落实）

- 创建虚拟环境并安装核心与开发依赖：
  - Windows PowerShell：`python -m venv .venv && .\.venv\Scripts\python.exe -m pip install -e ".[dev]"`
  - Linux / Colab：`pip install -e ".[dev]"`（需要 ML / 视觉依赖时附加 `.[ml,vision]`）
- 安装 R 统计包：`Rscript R/install_packages.R`（详见 `R/requirements.md`）
- 检查 Colab MCP 连通性：`python -B scripts/colab_bridge.py check`（需按 `.env.example` 设置环境变量）
- 下载数据：`python scripts/download_ueyes.py`（T1 实现）
- 运行测试：`.\.venv\Scripts\pytest.exe`（Linux/Colab 下为 `pytest`，每次改完代码都必须运行并通过）
- 代码检查：`.\.venv\Scripts\ruff.exe check .`（Linux/Colab 下为 `ruff check .`）
- 一键复现主分析：`bash scripts/run_t6_main.sh`（Linux / AutoDL，详见脚本顶部环境变量说明）

## 目录结构

见 `docs/ARCHITECTURE.md`。数据放 `data/`（不进 Git），报告放 `reports/`，图放 `figures/`。

## 代码规范

- 代码注释和文档使用中文；变量名、函数名用英文。
- 所有随机过程固定种子；所有模型、版本、提示词、超参数写进代码或配置文件，不能只存在于对话里。
- 每个产出数字都要能由脚本复现。

## 工作规则（所有 AI 必须遵守）

1. **开始前**：先读 `docs/PROGRESS.md`、`docs/ARCHITECTURE.md`、`docs/DECISIONS.md`、`docs/TASKS.md`。
2. **分支与合并**：每个任务新建分支 `<工具名>/<任务编号>-<简述>`（例如 `codex/T1-data-audit`、`gemini/plan-review-1`），做完后推送并创建 PR；不能创建 PR 时只推送分支也可以。**不要自己合并到 `main`，也不用等用户**：Claude 会审查，通过就合并，没通过就在 PR 里留言并在 `docs/PROGRESS.md` 的待办里登记原因。开工前先看有没有自己之前被退回的 PR，先把它改完。不要强制推送，不要改写已推送的历史。
3. **范围**：只做当前任务编号范围内的事，不要顺手大改别的模块。
4. **依赖**：不要随意新增依赖；确实需要时，在提交说明里写明理由。
5. **安全**：不要提交密钥、`.env`、数据文件、模型权重、AI 工具的缓存或对话记录。
6. **验证**：提交前运行测试，确认通过；PR 说明里写清楚怎么验证的、哪些没验证。
7. **结束时**：更新 `docs/PROGRESS.md`（做了什么、没做完什么、遇到的坑）；重要的设计取舍写进 `docs/DECISIONS.md`。
8. **沟通**：始终用中文回复用户。

## 逻辑级问题的讨论机制

凡是可能动摇论文整体逻辑的问题（核心假设能否检验、分析单位或主模型要改、出现系统性偏差、结果与预期相反等），一律先讨论、后执行：

1. 发现者把问题写进 `docs/reviews/discussion-<主题>.md`：问题是什么、证据、对论文逻辑的影响、备选方案。
2. Claude 与 Gemini 在同一文件中逐轮回应，直到双方对方案达成一致，在文件末尾写明"已达成一致"及最终方案。
3. 把一致方案写进 `RESEARCH_PLAN.md` 和 `DECISIONS.md`，再开始执行。
4. 讨论期间，只能做不影响结论的准备工作（例如下载数据、搭环境），不得按未达成一致的方案出结果。

普通的执行问题（报错、环境、参数小调整）照常在 PR 中处理，不需要走这个流程。

## 接力规则（Codex 和 Gemini 可以互相接手）

Codex 和 Gemini 都能执行 `docs/TASKS.md` 里的任何任务。一方额度用完时，另一方接着干。为了保证接得上：

1. **随时留档**：每完成一个小步骤就提交并推送，不要攒到最后。额度可能随时用完，没推送的工作等于丢了。
2. **实时更新"进行中"**：开始一个任务时，在 `docs/PROGRESS.md` 的"进行中"表里登记任务编号、分支、执行者；每次推送都更新"下一步"一栏，写到另一个 AI 只看这一行就能接着干的程度。
3. **接手时**：先看 `docs/PROGRESS.md` 的"进行中"表。任务已有分支的，直接切到那个分支继续（`git fetch && git checkout <分支> && git pull`），在原分支上追加提交，不要另起分支，不要重写对方的提交。提交说明开头写 `[接力 <你的工具名>]`。
4. **交接说明**：在"进行中"表里把执行者改成自己，并在工作记录里写一条，注明从谁手里接过来、接手时的状态。
5. **PR 照旧**：一个任务一个 PR，不管中间换了几个 AI。PR 说明里列出参与过的 AI。
6. **审查照旧**：无论谁执行，都由 Claude 审查合并。

## 当前注意事项

- 当前阶段：方案 v1.0 已于 2026-12-03 经用户确认，进入执行阶段（P1 起）。**默认执行者为 Gemini**。按 `docs/TASKS.md` 依次执行，到"必须停下等 Claude 审查的关口"时停下。
- 论文框架图（图 1）由 Claude 用 PowerPoint 绘制，Codex 不要生成。
