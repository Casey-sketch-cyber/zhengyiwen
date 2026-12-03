# 项目进度（交接记录）

> 每个 AI 结束工作前在最上方追加一条记录，新的在上面。

## 当前状态

方案已按 Gemini 第 1 轮审阅修订为 v0.2（`docs/RESEARCH_PLAN.md`），Claude 的逐条回应见 `docs/reviews/claude-response-1.md`。处于 P0，等待 Gemini 第 2 轮复审。文献树（G1）已验收合并。尚无代码和数据。

## 进行中（接力用，每次推送都要更新）

| 任务 | 分支 | 当前执行者 | 下一步（写到别的 AI 只看这一行就能接着干） | 更新时间 |
|---|---|---|---|---|
| | | | | |

## 待办

- [x] G0 第 1 轮：Gemini 审阅（`docs/reviews/gemini-round-1.md`），Claude 回应并修订为 v0.2
- [ ] G0 第 2 轮：Gemini 复审 v0.2（`docs/GEMINI_REVIEW.md` 第 2 轮部分）
- [x] G1：文献树（`docs/LITERATURE_TREE.md`，Claude 抽查 10 条，修正 1 处错误 DOI 后合并）
- [ ] T0：项目骨架与环境（可并行）
- [ ] T1：数据下载与核实（可并行；按 v0.2 新增的核查项执行）
- [ ] 方案定稿 v1.0 后由用户确认（需用户决定）
- [ ] T3：400 个元素的人工标注，其中 100 个需第二位作者独立盲标（需用户安排）
- [ ] 伦理声明：确认学校对公开数据二次分析是否需要豁免（需用户确认）

## 已知问题

- UEyes 每张图的精确观看人数、坐标映射方式需 T1 核实。
- 外部复现数据集（Mobile UI Saliency、FiWI、HCEye、MASSVIS 等）的许可证与数据粒度待 T1 核实。
- Milosavljevic et al. (2012) 的正确 DOI 尚未核实（原 DOI 指向另一篇文章，已在文献树中标注）。

---

## 工作记录

### 2026-12-03 · claude · main
- **完成**：审查并合并 PR #1（G0 第 1 轮审阅）、PR #2（G1 文献树）；抽查文献树 10 条引用，9 条正确，Milosavljevic 2012 的 DOI 错误，已修正并补充 Hicks & Still (2019) "显著性与拥挤无交互"的关键先前结果；撰写 `docs/reviews/claude-response-1.md`；方案修订为 v0.2；同步更新 `TASKS.md`、`DECISIONS.md`、`GEMINI_REVIEW.md`。
- **未完成**：Gemini 第 2 轮复审。
- **注意 / 坑**：Gemini 审阅中 Milosavljevic 2012 的 DOI 同样有误，引用时以文献树为准。

### 2026-12-02 · gemini · gemini/G1-literature-tree
- **完成**：按彭思达老师 literature tree 方法完成 G1 文献树，写入 `docs/LITERATURE_TREE.md`，覆盖全部 6 个必含主题；纳入 36+ 篇文献。
- **未完成**：写作前需对 Leiva (2020) 与 Jiang (2023) 的施引文献补做一次排查。
- **注意 / 坑**：纯文档任务，未运行 `pytest` / `ruff`。

### 2026-12-02 · gemini · gemini/plan-review-1
- **完成**：按 `docs/GEMINI_REVIEW.md` 完成第 1 轮方案审阅，产出 `docs/reviews/gemini-round-1.md`（6 项必须改、6 项建议改、3 项可以不改及 10 项逐条回复）；验证本机 Colab MCP 只读连接可用（Pro+，A100 规格可用）。
- **注意 / 坑**：纯文档任务，未运行 `pytest` / `ruff`。

### 2026-12-02 · claude · main
- **完成**：起草研究方案 v0.1、任务清单、Gemini 审阅说明、AGENTS.md 与协作文档。
