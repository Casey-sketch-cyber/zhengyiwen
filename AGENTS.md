# AGENTS.md：给所有 AI 助手的项目说明

> Codex、Gemini、Cursor、Claude、Grok 等所有 AI 工具在本项目工作前，必须先读完本文件。
> 通用协作规范来自共享仓库 `Casey-sketch-cyber/ai-workflow`，开工前请先 `git pull` 该仓库，并按其中的 `skills/agent-session/SKILL.md` 工作。

## 项目概述

一篇投 MDPI *Behavioral Sciences*（Cognition 栏目）的论文的代码与文档：用公开眼动数据 UEyes 检验"界面越拥挤，元素靠颜色和大小抢眼的效果越弱"（显著性稀释），并分析其时间进程和界面类型差异。

- 完整方案：`docs/RESEARCH_PLAN.md`
- 任务与验收标准：`docs/TASKS.md`
- 方案审阅说明（Gemini）：`docs/GEMINI_REVIEW.md`

## 研究硬约束（任何任务都不能违反）

1. **只用公开数据**，不做问卷、访谈或新的用户实验。作者自己做的数据标注（如 400 个元素的语义角色核验）不算人类调研，可以做。
2. **假设冻结**：主分析设定在 T5 打标签 `prereg-v1` 后冻结。之后任何修改都必须在 `docs/DECISIONS.md` 中写明理由，不得事后挑选结果。
3. **交叉验证按图像分组**，同一张图不得同时出现在训练集和测试集。
4. **不编造**：文献、数字、数据集信息必须可查；查不到就写"待核实"。
5. **遇到不利结果不砍范围**：先请 Gemini 分析原因并提方案，再与 Claude 讨论决定。
6. 方案未定稿 v1.0 之前，Codex 只能做 T0、T1。

## 技术栈（T0 中落实并更新本节）

- Python 3.11+：数据处理、图像特征、视觉语言模型标注、LightGBM、SHAP、出图。
- R 4.x：GLMM（`lme4` / `glmmTMB`）、边际效应（`emmeans` / `marginaleffects`）。
- 计算资源：单卡 GPU（视觉语言模型推理、深度显著性模型）。时间和算力充足，不要为省算力降低方案质量。

## 环境与命令（T0 完成后替换为真实命令）

- 安装依赖：`待 T0 补充`
- 下载数据：`python scripts/download_ueyes.py`
- 运行测试：`pytest`（每次改完代码都必须运行并通过）
- 代码检查：`ruff check .`
- 一键复现主分析：`待 T6 补充`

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

## 当前注意事项

- 当前阶段：P0（方案审阅）。Gemini 先按 `docs/GEMINI_REVIEW.md` 审阅方案；Codex 可以先做 T0、T1。
- 论文框架图（图 1）由 Claude 用 PowerPoint 绘制，Codex 不要生成。
