# 界面设计特征如何驱动视觉注意

*How Interface Design Features Drive Visual Attention: An Interpretable Machine-Learning Analysis of Eye-Tracking Data Across Interface Types*

目标期刊：MDPI *Behavioral Sciences*（Cognition 栏目）。只用公开眼动数据 UEyes，不做新的人类调研。

核心问题：**界面越拥挤，元素靠颜色和大小抢眼的效果是否越弱？**（显著性稀释）

## 文档导航

| 文件 | 内容 |
| --- | --- |
| `AGENTS.md` | 所有 AI 的工作规则（必读） |
| `docs/RESEARCH_PLAN.md` | 完整研究方案 |
| `docs/TASKS.md` | 任务拆分、分工与验收标准 |
| `docs/GEMINI_REVIEW.md` | Gemini 审阅方案的说明 |
| `docs/LITERATURE_SEED.md` | 已核实的起点文献 |
| `docs/PROGRESS.md` / `docs/DECISIONS.md` | 进度交接与决策记录 |

## 怎么开工：直接复制发给 AI

### 发给 Gemini（第一步：审阅方案）

```
请先更新 ~/ai-workflow（没有就 git clone https://github.com/Casey-sketch-cyber/ai-workflow.git ~/ai-workflow，有就 git pull），
阅读 ~/ai-workflow/skills/agent-session/SKILL.md 并按流程工作。
项目仓库：https://github.com/Casey-sketch-cyber/zhengyiwen
本次任务：按 docs/GEMINI_REVIEW.md 完成第 1 轮方案审阅（docs/TASKS.md 的 G0），
意见写入 docs/reviews/gemini-round-1.md，推送分支 gemini/plan-review-1 并创建 PR。全程用中文。
```

### 发给 Codex（可与 Gemini 同时开始）

```
请先更新 ~/ai-workflow（没有就 git clone https://github.com/Casey-sketch-cyber/ai-workflow.git ~/ai-workflow，有就 git pull），
阅读 ~/ai-workflow/skills/agent-session/SKILL.md 并按流程工作。
项目仓库：https://github.com/Casey-sketch-cyber/zhengyiwen
本次任务：完成 docs/TASKS.md 中的 T0（项目骨架与环境），完成后另开分支做 T1（数据下载与核实）。
方案尚未定稿，不要开始 T2 及之后的任务。全程用中文。
```

### Codex 额度不够时，让 Gemini 接力（反过来也一样，把工具名对调即可）

```
请先更新 ~/ai-workflow（没有就 git clone https://github.com/Casey-sketch-cyber/ai-workflow.git ~/ai-workflow，有就 git pull），
阅读 ~/ai-workflow/skills/agent-session/SKILL.md 并按流程工作。
项目仓库：https://github.com/Casey-sketch-cyber/zhengyiwen
本次任务：接替 Codex 继续执行。按 AGENTS.md 的"接力规则"，先看 docs/PROGRESS.md 的"进行中"表，
切到对应分支接着做，完成后更新 PR。如果"进行中"表是空的，就做 docs/TASKS.md 里下一个未完成的任务。全程用中文。
```

### 让 Claude 审查

```
审查一下 zhengyiwen 仓库的未合并 PR。
```

## 流程

P0 方案审阅（Gemini ⇄ Claude 多轮，用户确认定稿）→ P1 数据 → P2 特征 → P3 冻结假设与主分析 → P4 稳健性与外部复现 → P5 图表与写作。
