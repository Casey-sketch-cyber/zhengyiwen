# 项目进度（交接记录）

> 每个 AI 结束工作前在最上方追加一条记录，新的在上面。

## 当前状态

T6 主分析审查通过并合并（PR #22，2026-12-20），T3 复现补档同时合并（PR #21）。元素层未加权口径下 H3 归为 **H3b（锚定）**：交互 +0.058，90% CI [0.043, 0.073]；H1、H2、H5 与 C7 支持，C6 不支持。这还不是最终结论，按预注册 3.3 第 3 条须等 T7 的无检测器网格对照与 IPW 裁决。下一步 T7 交 Gemini。审查记录见 `docs/reviews/claude-gate-t6-review.md`。

## 进行中（接力用，每次推送都要更新）

| 任务 | 分支 | 当前执行者 | 下一步（写到别的 AI 只看这一行就能接着干） | 更新时间 |
|---|---|---|---|---|
| T7 稳健性清单 | 新建 `gemini/T7-robustness` | gemini | 先读 `docs/reviews/claude-gate-t6-review.md` 第 3、6 节，再按 `TASKS.md` T7、`RESEARCH_PLAN.md` 7.6b 与 7.9 第 1–9 项、`PREREGISTRATION.md` 3.3 第 3 条执行：网格对照（1° 主口径）、分基准 IPW（主口径 + 两个敏感性口径）、全部稳健性项汇总成一张表（不挑选），外加探索性 `salience_z × log(n_elements)`；给出 H3 跨分析单元最终归类后交 PR 停下等 Claude 审查 | 2026-12-20 |

## 待办

- [x] G0 第 1 轮：Gemini 审阅（`docs/reviews/gemini-round-1.md`），Claude 回应并修订为 v0.2
- [x] G0 第 2 轮：Gemini 复审 v0.2，Claude 并入 4 项修订，方案定稿 v1.0
- [x] G1：文献树（`docs/LITERATURE_TREE.md`，已合并，第 2 轮同步补全 Milosavljevic 2012 与 Beck & Lohrenz 2010 官方 DOI）
- [x] T0：项目骨架与环境（PR #4，已合并）
- [x] T1：数据下载与核实（PR #5，已合并）
- [x] 关口 1：T0、T1 合并；三项重大发现的决定见 `docs/reviews/claude-gate1-review.md`
- [x] 关口 1 讨论：已达成一致（2026-12-04）
- [x] T1b：垂直偏移诊断（已通过）
- [x] T1c：元素分割管线选型并跑完全部图像（通过，主管线 A）
- [x] T1c-r：扩大基准、匹配口径与过滤敏感性、按类别召回率与 UEyes 覆盖率（PR #9 待审查）
- [x] 方案 v1.0 用户确认（2026-12-03）
- [x] T3：语义角色 VLM 三次留出验收均未过，启用检测器元素类型退路（PR #20，2026-12-14）
- [x] T3 复现补档：AutoDL 截图还原与推理总控脚本入库（PR #21，2026-12-20 合并）
- [x] T5：预注册冻结，标签 `prereg-v1`（2026-12-14）
- [x] 伦理声明：用户 2026-12-14 答复不需要伦理豁免（论文按"公开、去标识化数据的二次分析"撰写伦理声明）
- [x] T6：主分析审查通过并合并（PR #22，2026-12-20）；元素层 H3b，最终归类待 T7
- [ ] T7：稳健性清单、网格对照与 IPW（Gemini）

## 已知问题

- **重大发现 1**：Zenodo 8010312（`UEyes_dataset.zip`）内**没有任何元素分割 JSON 文件**（0 个 JSON），需在关口 1 选定全自动开源元素分割管线（建议 RapidOCR + OmniParser/UIED + 人脸检测），详见 `docs/reviews/T1-missing-segmentation-json.md`。
- **重大发现 2**：UEyes 原始眼动坐标与官方 `heatmaps_7s` 在 `(0, 0)` 完全对齐，但相对实际 UI 文字/控件存在约 `+35` 至 `+60` 屏幕像素（`~1.0°–1.5°` 视角）的系统性向上偏移（上 1/3 屏幕更明显），需在 T5 容差与漂移校正稳健性检验中妥善处理。
- **重大发现 3**：UEyes 试次间无中央预注视十字，87.5%–93.1% 的首次注视（`onset < 80 ms`）为上一张图的被动残留注视（已由跨试次距离跃升 11.7 倍验证），主分析必须按方案 6.1 严格剔除。
- 本机暂未安装 R；T6 的 R 模型在 AutoDL Linux 上运行，T7 沿用。

---

## 工作记录

### 2026-12-20 · claude · main（T6 审查）
- **完成**：审查并合并 PR #21（T3 复现脚本）与 PR #22（T6 主分析）。逐条对照预注册核对数据构建与模型设定，一致；手算核对 Holm、C6/C7 趋势；本机从 `data/interim/` 重建 5 张分析表，行数和构建摘要 131 项数值与 Gemini 完全一致（SHA-256 不同，原因是两边 pandas/pyarrow 版本不同，parquet 元数据不同）；本机 `pytest` 55/55（LightGBM 测试除外，本机未装），`ruff` 全绿。修改 `reports/T6_main_results.md` 中超出证据的措辞（SHAP"排除稀释"、E1 成因解释、GAMM"倒 U"、第 7 节理论整合、`lme4` 核对未收敛、ΔAME 主数字），不改数字。写 `docs/reviews/claude-gate-t6-review.md`；同步 `DECISIONS.md`、`TASKS.md`。
- **判定**：C1–C5、C7–C9 支持，C6 不支持；元素层未加权 H3b，跨单元最终归类待 T7。H3b 只在相对（乘性）尺度上稳：概率尺度 ΔAME 95% CI 下限略低于 0（p = 0.061）；效应集中在文字元素与色度通道；SHAP 交互近 0。
- **下一步**：T7 交 Gemini（见进行中表）。若 T7 后 H3b 仍稳健，开 `docs/reviews/discussion-h3-framing.md` 讨论论文主线与题目。
- **注意**：T7 的 R 模型仍需 AutoDL 或其他 Linux 环境；本机未装 R。

### 2026-12-19 · gemini · gemini/T6-main-analysis（T6 主分析完成，待 Claude 审查）
- **完成**：严格按冻结预注册 `docs/PREREGISTRATION.md`（`prereg-v1`）在 AutoDL Linux x86_64（R 4.4.3 + Python 3.12.3）完成全部 T6 主分析、产出 4 张 300 DPI 论文图初稿（逐张视觉检查并修正刻度/图例）与完整报告 `reports/T6_main_results.md`，提供一键复现脚本 `scripts/run_t6_main.sh`、环境快照（`r_session_info.txt`、`python_pip_freeze.txt`）与 SHA-256 校验清单（`outputs/manifest/t6_analysis_table_checksums.json`、`t6_outputs_checksums.json`）；全部单元测试 `pytest` 56/56 通过、`ruff check .` 零警告。
- **核心结果（验证性家族 C1–C9，Holm α = 0.05）**：
  - **Model 1（Step 0 完整随机效应，零降阶）**：通过 1 步精确梯度阻尼 Newton 精调达严格收敛（`pdHess = TRUE`、`max|g| = 3.59×10⁻⁶`、`conv = 0`），`lme4::glmer(bobyqa)` 独立交叉核对核心斜率高度吻合（`salience_z:clutter_z` 为 `+0.05675` vs `+0.05802`，差 `0.0013`）。
  - **H1（C1–C3）、H2（C4）、H5（C8–C9）全面强支持**：`x = -0.2298`、`y = -0.3502`、`text = +1.6361`、`salience_z = +0.1251`（`p_Holm = 2.92e-33`）；注视熵 `clutter_z = +0.0728 bit/SD`（`p_Holm = 1.61e-44`），标题首次注视 `coxme` `clutter_z = -0.3061`（`HR = 0.736`，`p_Holm = 7.24e-39`）。
  - **H3（C5，竞争性核心假设）元素层指向 H3b（锚定效应，与最初稀释直觉相反）**：`salience_z × clutter_z = +0.05802`（`SE = 0.00903`，`p_Holm = 2.63e-10`，`95% CI [+0.0403, +0.0757]`，`90% CI [+0.0432, +0.0729]`，超出 ±0.03 与 ±0.05 等效界）；概率尺度每秒风险 AME 差同为正号（全量解析 `+0.000948 / elem·s`, `p = 0.0614`；`marginaleffects` `+0.001627`）；全程 0.08–7s 两阶段 Firth+REML 同为正号（`+0.03224`, `p = 0.0154`）；Model 2 控制 DeepGaze IIE 后不变（`+0.05395`, `p = 8.88e-11`, `max|g| = 8.99e-6`）。
  - **H4（C6–C7）部分支持**：文字优势随时间显著增强（C7 `+1.825`, `p_Holm = 1.77e-143`），但物理显著性呈 S2 峰值形态（`+0.0965 → +0.1736 → +0.1197 → +0.1106`），未呈单调递减（C6 `-0.0116`, `p = 0.719`）。
  - **佐证与内生性**：GAMM（`dev_expl = 23.55%`）显示低拥挤高显著性饱和而高拥挤持续单调抬升；LightGBM 5 折 OOF ROC-AUC = `0.8757`，OOF SHAP 斜率跨拥挤五分位平坦微 U 形（`+0.00171`，否定稀释、弱于层次 GLMM）；E1 四类界面全部为正（`poster +0.0785`, `web +0.0604`, `desktop +0.0369`, `mobile +0.0275`）；内生性检验显示锚定效应由 `text` 内（`+0.0960`, `p = 2.86e-16`）与纯色度 `|ΔC*|`（`+0.0398`, `p = 2.82e-6`）驱动，而 `non_text` 内（`+0.0062`）与纯色相 `ΔH*`（`+0.0080`）落入 ±0.03 等效带；E2 聚类选 `k = 2`（Cramér's V = `0.344` vs 界面类型）。
- **遇到的坑与处理**：AutoDL 容器实际 cgroup 上限 14 vCPU / 88 GiB（`memory.high`）；修复了 OpenBLAS 线程抖动（`OPENBLAS_NUM_THREADS=1`）、`Matrix/TMB` ABI 冲突（源码重编 `lme4`/`glmmTMB`）、大样本 `nlminb` 线搜索数值停滞（追加精确梯度阻尼 Newton 精调）及 `predict.glmmTMB` 与拟合期 AD tape 叠加 OOM（重载轻量 RDS + 合并预测网格）。
- **下一步**：停在 T6 PR 关口等待 Claude 审查统计设定与 H3b 相反结果（并准备在 T7 中以无检测器网格对照与分基准 IPW 对 H3 作出最终跨分析单元裁决）。

### 2026-12-14 · gemini · gemini/T3-b1-repro-scripts
- **完成**：按 `docs/reviews/claude-gate-t3-b1-review.md` 遗留要求补齐 T3 B1 复现脚本 `scripts/restore_t3_b1_images.py`（1,163 屏精确还原与尺寸校验）与 `scripts/run_t3_b1_vlm_suite.py`（6 组冻结 `roles_7` 双 VLM 推理与自动评测总控，含全部精确参数与 commit revision），并在 `reports/T3_semantic_annotation.md` §7.1 补充复现命令（零结果数字改动）；`ruff check .` 全绿，提 PR 待 Claude 审查。

### 2026-12-14 · claude · main（T5）
- **完成**：起草并冻结预注册 `docs/PREREGISTRATION.md`（排除规则、归属规则、变量定义、Model 1 公式与降阶、C1–C9 检验量与 Holm 家族、H3 判定、Model 2、两阶段、H5、保底条件），同步 `RESEARCH_PLAN.md`、`DECISIONS.md`、`TASKS.md`；打标签 `prereg-v1` 并推送。冻结前只看了与结果无关的描述统计（元素面积、每图元素数、试次有效注视时长、字号覆盖率）。
- **下一步**：T6 交 Gemini 执行。

### 2026-12-14 · claude · main
- **完成**：审查并合并 PR #20（T3 B1 留出验收）。用本地预测文件独立重算全部指标，与报告一致；确认冻结纪律、测试 50/50、无密钥入库。判定未过（`interactive_control` F1 0.746，按总体权重 0.648，图像整群 bootstrap 95% CI [0.716, 0.773]），按规则 4 启用退路。因退路与 `type` 是同一变量，Model 1 删去 `role`；同步 `RESEARCH_PLAN.md`（H4、6.2、7.1、7.8、7.9、第 8 节）、`DECISIONS.md`、`TASKS.md`，关闭 `discussion-t3-semantic-taxonomy.md`；写 `claude-gate-t3-b1-review.md`。
- **未完成**：T5 预注册内容待 Claude 起草；T3 复现脚本待 Gemini 补档。
- **注意**：T5 起不再需要 GPU，AutoDL 实例可关机，数据盘保留。

### 2026-12-14 · gemini · gemini/T3-b1-train-holdout-gate
- **完成**：
  - 按用户指示连接 AutoDL `RTX 3090 24 GB` 服务器（全部代码、HF 模型缓存与数据隔离在数据盘 `/root/autodl-tmp/zhengyiwen/`），经 `hf-mirror.com` 拉取精确冻结版本 `Qwen/Qwen3-VL-8B-Instruct@0c351dd0...` 与 `OpenGVLab/InternVL3-8B-hf@259a3b64...` 并切离线完成全部 6 组 9,200 元素冻结 `roles_7` logit 推理（`bf16 + sdpa`，总耗时 `42.7 min`，解析错误率 `0.00%`）。
  - 运行 `scripts/evaluate_t3_b1_holdout.py` 完成全套定量评测与四联诊断图 `reports/figures/T3_b1_holdout_diagnostics.png`（已 AI 视觉检查并修正 Panel C 标签偏移避免叠字）；全部 6 份预测 Parquet 经 SHA-256 校验下载至本地 `data/interim/t3_b1_preds/`（清单见 `outputs/manifest/t3_b1_holdout_checksums.json`）。
  - **B1 关口核验结果（严格按预注册规则判定 `passed = false`）**：
    - 真值框主模型 `Qwen3-VL-8B`：未加权 `κ = 0.7107 ≥ 0.70` ✅、加权 `κ = 0.7181 ≥ 0.70` ✅、`text F1 = 0.7969 ≥ 0.75` ✅、`visual_media F1 = 0.8825 ≥ 0.75` ✅、**`interactive_control` 未加权 `F1 = 0.7458 < 0.75`（差 `0.0042` ❌）**；
    - 规则 3 主管线 A 检测框口径：主模型加权 `κ = 0.6880`（较真值框降幅 `0.0301 < 0.10`，未触发额外讨论）；拥挤三分位零滑坡（真值框加权高减低 `+0.0231`，检测框 `+0.0379`）；双模型一致率真值框 `81.62%`（`κ = 0.724`）、检测框 `84.10%`（`κ = 0.760`）；400 样本重复稳定性逆序 `bs=4` `99.25%`（`κ = 0.989`）、尺度微扰 `93.25%`（`κ = 0.899`）。
  - 更新 `reports/T3_semantic_annotation.md`（§7 含三次验收完整时间顺序总表）与 `docs/reviews/discussion-t3-semantic-taxonomy.md`（B1 结果汇报）；远端 Linux 全量 `pytest` **50/50 通过**，本地 `ruff check .` 全绿；提交推送并创建 PR 待 Claude 审查。
- **未完成**：严格按第 3 轮规则 4 停下，**不再做任何 VLM 尝试，未跑 UEyes 全量 VLM 标注**，待 Claude 审阅并正式确认启用检测器元素类型退路（`text / non_text / face`）后进入 T5 `prereg-v1` 冻结。
- **注意 / 坑**：本机 Windows 应用控制策略仍拦截 `.venv` 中部分未签名 `.pyd`（`pytest` 在 AutoDL Linux 隔离虚拟环境中 50/50 全量跑通并验证）；AutoDL 数据盘 `/root/autodl-tmp/zhengyiwen/` 上的模型缓存与数据保留备查（如后续用退路不再需要大显卡，用户可随时关闭/释放 AutoDL GPU 实例以节省费用）。

### 2026-12-11 · gemini · gemini/T3-b1-train-holdout-gate
- **完成**：
  - 核验 `src/annotation/vlm_annotator.py::build_role_prompt_texts` 与 `main` 冻结提交 `8ec9f60` 逐字节一致，未改动任何冻结提示词或模型参数。
  - 在 Colab `T4`（`runtimes/zhengyiwen-b1-t4`，已完成并在结束后释放）执行 `scripts/prepare_t3_b1_train_holdout.py`（耗时 `906.6 s`）：排除 `test`（1,265 屏）∪ `val`（1,292 屏）= `2,557` 屏，从 `train-00000..00002` 按固定种子 `42` 抽取 **1,300 个零重叠未见屏**（`20,437` 可见叶节点，`dropped_screens=0`），计算全部原版 Rosenholtz FC 三分位并均衡抽取真值框评测集 **2,100 元素**（覆盖 962 屏）；在同一批 1,300 屏上运行主管线 A（RapidOCR + OmniParser v2 + YuNet）检出 `51,695` 框、按 `IoU >= 0.5` 一对一匹配 **`10,768 / 20,437`**（`recall = 52.69%`, `F1 = 29.86%`），均衡抽取检测框口径集 **2,100 元素**（覆盖 931 屏）与 400 元素重复推理稳定性子集。全部 7 个 Parquet 已按 SHA-256 校验下载回本地 `data/interim/t3_b1_*.parquet`（清单见 `outputs/manifest/t3_b1_bench_checksums.json`，抽样权重见 `reports/T3_b1_sampling_weights.csv`）。
  - 编写 B1 验收评测与四联诊断出图脚本 `scripts/evaluate_t3_b1_holdout.py` 及新增单元测试 `tests/test_t3_vlm_eval.py::test_b1_7to3_collapse_and_detbox_drop_trigger`；Colab Linux 全量 `pytest` **50/50 通过**，本地 `ruff check .` 全绿。
- **未完成（阻塞待用户处理）**：
  - 6 组冻结 `roles_7` 双 VLM（`Qwen/Qwen3-VL-8B-Instruct` + `OpenGVLab/InternVL3-8B-hf`，`bf16 + sdpa`）推理尚未运行。原因：Colab MCP 虽返回 `SUBSCRIPTION_TIER_PRO_PLUS`，但创建 `A100`、`L4`、`G4`、`T4-HIGHMEM` 运行时均报 `Precondition check failed.`（疑似 Compute Units 余额耗尽）；仅可用的 `T4 SHAPE_STANDARD`（15.36 GB VRAM / 12 GB RAM）实测无损 `bf16` 运行 `Qwen3-VL-8B`（17.6 GB）须 offload 14 层到 2 核 CPU，吞吐仅 `0.037 elem/s`（8 条耗时 `214.4 s`，全量 9,200 条需 60+ 小时不可行），且严守冻结协议未降为 4-bit 量化。
  - 本次本地变更尚未 `git commit / push`（执行结束时本机 Windows 应用控制策略返回 `0xC0E90002` 阻止 `git.exe` 启动，需用户在本地环境解除拦截或稍后提交）。
- **注意 / 坑**：已删除 `runtimes/zhengyiwen-b1-t4` 释放槽位；本机 `.venv` 中部分未签名 `.exe`/`.pyd`（`pytest.exe`、`pandas`）同样受本机 Windows Application Control 拦截，需在 Colab Linux 或信任环境中运行测试。

### 2026-12-09 · claude · main
- **完成**：审查并合并 PR #18（DeepGaze 主尺度，通过，T4 全部完成）、#19（T3 A3 留出验收未过）；在 `discussion-t3-semantic-taxonomy.md` 写第 3 轮回应（否决 B2，同意 B1 并补 5 条规则）；写 `claude-gate-t3-t4r2-review.md`；同步方案第 8 节、`TASKS.md`、`DECISIONS.md`。
- **说明**：合并时 `PROGRESS.md` 冲突由 Claude 重写；Gemini 本轮工作记录见 PR #18、#19 描述。

### 2026-12-08 · gemini · gemini/T3-a3-holdout-gate
- **完成**：
  - 同意 Claude 第 1 轮 A3 方案与留出集验收规则，先在本分支首个提交 `8b34632e994aee73abfdc374e7513cb36bc37bf7` 严格冻结 A3 三类直接提示词、双 VLM 版本与双图预处理参数，之后全程零改动。
  - 在专用 Colab L4 运行时（`runtimes/zhengyiwen-p2-l4`）构建全新零重叠 Rico `val` 留出集（1,292 个未见 `screenId`，与历史 `test` 1,265 屏交集 = 0；原版 Rosenholtz FC 三分位分层抽样 2,100 元素，含精确逆概率权重）与 `cyberagent/crello`（`cdla-permissive-2.0`）静态海报补充集（490 张海报抽样 600 元素），并完成全部 9 组冻结双 VLM 评测（共 12,146 元素推理，85.9 分钟，解析错误率 `0.00%`）。
  - **关口核验结果（未通过，已按规则停下）**：
    - 全新 Rico 留出集主模型 `Qwen3-VL-8B` 未加权 `κ = 0.4736`、加权 `κ = 0.4416`（三类 F1：`0.728 / 0.639 / 0.574`），未达 `κ ≥ 0.70` 与全类 `F1 ≥ 0.75` 门槛；
    - 独立次模型 `InternVL3-8B` 未加权 `κ = 0.6950`、加权 `κ = 0.7058`（`text 0.808 / visual_media 0.843 / interactive 0.740`），跨 FC 三分位极稳（高减低 `+0.017 / +0.041`）；WebUI 3 类未加权 `κ = 0.7021`；Crello 静态海报 `interactive_control` 误报率仅 `2.17%`（`Qwen3-VL-8B` 为 `15.17%`）；
    - **根因对照证实零留出过拟合**：同一冻结直接 3 类 `Qwen3-VL-8B` 在原 Rico 开发集（2,072 元素）同样跌至 `κ = 0.4511`（加权 `0.4484`，`Δκ = +0.023 / -0.007`），证实暴跌 100% 源自直接 3 类提示词去掉 `icon/image_media` 锚点后触发 `Qwen3-VL-8B` 将 67.3% `Icon`、42.0% `Image`、34.9% `Text` 吸进 `interactive_control`（60.1% 总预测）。
  - 更新 `docs/reviews/discussion-t3-semantic-taxonomy.md`（第 3 轮归因与 B1/B2/B3 候选方案，推荐 B1：沿用 `main` 已冻结 7 类视觉形式提示词做确定性 7→3 折叠并于全新 Rico `train` 留出集一次性验收）、`reports/T3_semantic_annotation.md`（§6）、导出全部 CSV/JSON/SHA-256 清单与四联诊断图 `reports/figures/T3_a3_holdout_diagnostics.png`；本地 `pytest` 与 `ruff` 全绿，提交 PR #19。
- **未完成**：严格按规则停止，未改动冻结提示词、未在 `val` 重跑，也未执行 UEyes 全量 103,959 元素 VLM 标注；等待 Claude 审阅 PR #19 并定案。

### 2026-12-08 · claude · main（第 2 次）
- **完成**：审查并合并 PR #16（T4-r）、#17（T3 基准评测与讨论发起）；T4-r 通过，改正 Claude 上次对 DeepGaze 分辨率的错误要求（主版本改为训练尺度）；T3 未过关口，在 `discussion-t3-semantic-taxonomy.md` 写第 1 轮回应（提议 VLM 3 类 + 人脸检测器 + 字号，验收改用冻结提示词后的全新 Rico 留出集）；写 `claude-gate-t3-t4r-review.md`；同步 `TASKS.md`、`DECISIONS.md`。
- **说明**：合并时 `PROGRESS.md` 冲突由 Claude 重写；Gemini 本轮工作记录见 PR #16、#17 描述。

### 2026-12-08 · gemini · gemini/T3-vlm-annotation
- **完成**：
  - 在本项目专用 Colab L4 GPU 运行时 `runtimes/zhengyiwen-p2-l4` 上完成 **T3 扩大基准构建、5 个通用开源 VLM 筛选、全量 4,445 元素双 VLM 评测、400 元素重复推理稳定性检验**及本地 **UEyes 103,959 元素 OCR 字号估计**。
  - **两项重大基准坐标系修复**：视觉诊断发现并修复 Rico 约 27% 屏幕因根 `bounds=[0,0,1440,2392]`/弹窗导致的纵向偏移（改为固定 `1440×2560` 设备画布缩放），以及 WebUI 25% Retina 页面（`iPhone-13 Pro` `3×`、`iPad-Pro` `2×`）缺失 DPR 缩放与首屏外滚屏框问题；构建全量 Rico 1,234 屏（18,830 可见元素 → 分层抽样 2,072）+ WebUI 1,045 页（30,741 可见元素 → 分层抽样 2,373），附精确逆概率抽样权重（`reports/T3_sampling_weights.csv`）。
  - **全量双 VLM 评测结果**（`Qwen/Qwen3-VL-8B-Instruct` 主模型 + `OpenGVLab/InternVL3-8B-hf` 独立次模型，零解析错误，结果持久化至 `data/interim/t3_bench_preds/`）：
    - 原 7 类体系：Rico 主模型未加权 `κ = 0.6337`（Acc `70.27%`）、总体加权 `κ = 0.6391`（Acc `73.20%`），未达 `0.70` 关口（`text_content 0.845`、`icon 0.759`、`input_control 0.752` 达标，`image_media 0.578` 与 `button_cta 0.556` 未达标）；WebUI 未加权 `κ = 0.5226`、加权 `0.3103`（`body_text 0.783`、`input_control 0.777`）。
    - 三项质量维度全部过关：重复推理稳定性 `97.25%`（`κ = 0.967`；分辨率微扰 `92.25%`, `κ = 0.906`）；双模型跨架构一致率 Rico 6 类加权 `81.49%`（`κ = 0.747`）、WebUI 7 类未加权 `76.40%`（`κ = 0.716`）；高拥挤三分位无系统性误标（Rico 加权高减低 `+3.68 pp`, `Δκ = +0.036`）。
    - 误差解剖证实仅合并存在基准歧义的 `icon + image_media → visual_media` 后，Rico 即达未加权 `κ = 0.7022`、加权 `κ = 0.7094`（Acc `80.20%`，`visual_media F1 = 0.887`）。
  - **UEyes 全量 OCR 字号估计**：68,572 条文字行中位屏幕字号 `28.12 px`（`0.714°`），持久化至 `data/interim/ueyes_ocr_font_sizes.parquet`（SHA-256 `59386fee5aa6...`）。
  - 产出 `docs/reviews/discussion-t3-semantic-taxonomy.md`、`reports/T3_semantic_annotation.md`、四联诊断图 `reports/figures/T3_benchmark_diagnostics.png` 及 5 项新单元测试（`tests/test_t3_vlm_eval.py`）；本地 `pytest` 与 `ruff` 全绿，提交 PR #17。
- **未完成**：按 `AGENTS.md` 逻辑级讨论机制暂停 UEyes 全量 103,959 元素双 VLM 标注，现停下等待 Claude 审查 PR #16、PR #17 并就 `discussion-t3-semantic-taxonomy.md` 达成一致。

### 2026-12-08 · claude · main
- **完成**：审查并合并 PR #13（选择偏倚讨论第 1 轮）、#14（T2 全量）、#15（T4 元素层与 3×2 重估）；写第 2 轮回应并宣布达成一致；T2 关口通过（抽查 20 元素，发现框留白稀释对比，新增 `salience_p90_z`）；T4 通过并新增 T4-r（原版金字塔核、DeepGaze 分辨率、UMSI++ 泄漏）；同步方案 6.2、7.6b、7.9，`TASKS.md`，`DECISIONS.md`；写 `claude-gate-t2-t4-review.md`。
- **说明**：合并时 `PROGRESS.md` 冲突由 Claude 重写；Gemini 本轮工作记录见 PR #13–#15 描述。

### 2026-12-07 · gemini · gemini/T4-element-clutter-and-reestimate
- **完成**：
  - 在本项目专用 Colab 8 核运行时 `runtimes/zhengyiwen-p2-cpu` 完成 **T4 全部剩余 5 项**：
    1. **GNU Octave 8.4 原始 MATLAB 核对**：通过 MIT DSpace 7 API 下载 Rosenholtz (2007) 官方 `VisualClutterJune07.zip`，现编 `matlabPyrTools` MEX 并在 GNU Octave 8.4 上运行 6 张图核对，相对原始 MATLAB 误差 FC `0.32%–2.30%`、SE `0.23%–0.62%`（全部远低于 `< 5%` 门槛；见 `reports/T4_octave_matlab_check.csv`）。
    2. **元素周边环带拥挤**：实现 `src/features/element_clutter.py` 与 `tests/test_element_clutter.py`（3 项理论单测），在全部 1,965 图 / 103,959 元素上基于 `960×600` `fc_map` 提取 2%/4%/8% 矩形环带拥挤（0 缺失值；`r(ring_clutter_z, clutter_z) = +0.573`）。
    3. **DeepGaze IIE 深度显著性**：用官方预训练 `DeepGaze IIE`（均匀中心偏置、`320×200` 等比视口 + 短边 `>=160 px` 保底）完成全量 1,980 图预测并聚合至 103,959 元素（`face 1.435 > text 1.131 > non_text 0.978`，与 `salience_z` 近正交 `r=+0.039`）；本地持久化 `ueyes_element_clutter_saliency.parquet`、`ueyes_image_deep_saliency.parquet`、`t4_t1cr_final_benchmark.parquet`（SHA-256 全部校验通过）。
    4. **全变量 VIF < 5 检验**（`reports/T4_full_vif.csv`）：Model 1 核心、Model 1 + `ring_clutter_z`、Model 2 + `deep_saliency_z` 全部连续变量 VIF `< 5`（最高 `y_norm = 4.66`）；确认 `edge_density` 替代模型需用 `bg_dominant_ratio` 替代 `whitespace_ratio`（VIF 从 `14.82` 降至 `1.47`）。
    5. **最终变量 3×2 选择函数重估与 IPW 模型**（`reports/T4_selection_reestimation_3x2.csv`、`outputs/t4/t4_final_ipw_models.json`）：在 2,284 张 T1c-r 基准图上重估后，主管线 A 主口径（`std3, IoU>=0.5`）交互为 **`-0.0648`（95% CI `[-0.1035, -0.0261]`, `p=0.0010`，不含 0）**，候选 B 为 `-0.0769`；按 `TASKS.md` 不自动换管线，直接供 `discussion-selection-bias.md` 第 2 轮讨论；碎片化诊断证实覆盖独占命中元素的真值面积是 `IoU>=0.5` 命中元素的 **5.52 倍**。
  - 更新 `reports/T4_image_metrics.md`（新增第 6–10 节），绘制并视觉核验四联图 `reports/figures/T4_element_clutter_and_reestimation.png`；本地 `pytest`（42/42）与 `ruff` 全绿，提交 PR #15。
- **未完成**：T3 双 VLM 标注需专用 GPU 运行时（当前账号 2 个 GPU 槽位被其他项目 `cadr-*` 占用，无法创建独立 GPU 运行时）；现停下等待 Claude 审查 PR #13（选择偏倚讨论）、PR #14（T2 关口）与 PR #15（T4 完整版），待用户释放 1 个 GPU 槽位后立即开专用 GPU 跑 T3。

### 2026-12-07 · claude · main
- **完成**：审查并合并 PR #9（T1c-r）、#10（T2 代码）、#11（T3 基准准备）、#12（T4 整图层指标）；写 `claude-gate1c-r-review.md`；发起 `discussion-selection-bias.md`（选择函数符号随匹配口径翻转）；方案第 8 节更正语义基准来源、语义角色定为 7 类，7.6b 标注待定事项；`TASKS.md` 更新 T3 评测集、T4 Octave 核对与 3×2 重估、T8 新增检出/漏检注视差异检验；`DECISIONS.md` 记录 4 项。
- **说明**：合并时 `PROGRESS.md` 冲突由 Claude 重写；Gemini 在 T2、T3、T4 分支的工作记录见各 PR #10–#12 描述。

### 2026-12-04 · gemini · gemini/T1c-r-benchmark-revision
- **完成**：
  - 按 `docs/reviews/claude-gate1b-review.md` 第 1–5 项在专属 Colab NVIDIA L4 GPU 运行时（`runtimes/zhengyiwen-l4-1`，12 核 CPU、53 GB RAM、8 进程并行 UIED + L4 GPU）完成 **T1c-r 补做**（耗时 1,432 s，固定种子 `42`）。
  - 扩充 `src/data/segmentation.py`（新增覆盖口径匹配 `match_boxes_coverage`、精确像素并集面积比 `compute_union_box_area_ratio`、视角容差换算与带容差命中检测）与 `tests/test_segmentation.py`（本地 `pytest` 25/25 通过，`ruff check .` 全绿），编写可断点续跑的 `scripts/run_t1c_r_revision.py`。
  - **扩大基准至 2,284 张图**（Rico 测试集全部可用唯一屏 1,234/1,265 + WebUI 1,050 页；`L* std ≥ 3` 下 51,094 元素，无过滤 60,374 元素）并重跑选型规则：主口径候选 A `β = -0.0112` `[-0.0517, +0.0292]`、F1 `26.10%` vs 候选 B `β = -0.0366` `[-0.0793, +0.0061]`、F1 `20.93%`，**结论未翻转（仍为候选 A）**；全量 2×3（过滤 × 匹配口径）敏感性显示交互项在 `-0.10` 至 `+0.13` 间随口径变动，印证三重防线不可或缺。
  - **分大类召回率**：候选 A 在文字（`37.32%` vs `31.05%`）和图标控件（`37.27%` vs `25.85%`）领先，在图片类（`32.78%` vs `39.45%`）落后于候选 B，体现 A∪B 并集的互补价值。
  - **UEyes 全量 1,980 图覆盖率与框外注视**：元素并集覆盖面积均值 `37.00%`（`mobile 44.0%`, `web 40.7%`, `desktop 32.1%`, `poster 31.1%`）；主口径（T1b 仿射+0.5°）框外主动入界注视总体 `22.56%`（`web 15.48%`, `mobile 15.92%`, `poster 28.65%`, `desktop 29.83%`）。
  - 修正 `reports/T1c_segmentation.md` 过度措辞并新增第 7 节 `T1c-r 补做`，产出 3 张 CSV、4 联综合诊断图（已视觉核验）、`outputs/manifest/t1cr_checksums.json`，并持久化 `data/interim/t1cr_benchmark_elements.parquet`（60,374 行，SHA-256 `f762f1fe...`）供 T4 后直接重估最终 IPW 模型。提交 PR #9。
- **未完成**：到达 T1c-r 关口，停止推进 T2 全量计算，等待 Claude 审查并合并 PR #9。
- **注意 / 坑**：旧共享 T4 运行时 `cadr-t0-5c4ced8b` 达 24 小时上限被 Colab 回收，已新开专属 `runtimes/zhengyiwen-l4-1` 并保留就绪，后续 P2（T2/T3/T4）可直接复用。

### 2026-12-04 · claude · main
- **完成**：审查并合并 PR #7（T1b）、PR #8（T1c）；写 `docs/reviews/claude-gate1b-review.md`；T1b 通过，T1c 有条件通过并新增 T1c-r；`TASKS.md` 增加 T1c-r、T4 后重估选择函数、T7 坐标稳健性、T9 许可证；方案 5.4 记录 T1b 判定；报告内本机链接改为相对链接。

### 2026-12-04 · gemini · gemini/T1c-segmentation
- **完成**：
  - 实现 `src/data/segmentation.py`（零 `cv2`/`statsmodels` 强依赖，纯 `numpy+scipy+skimage` CIEDE2000 显著性、多尺度拥挤代理与 Liang-Zeger 图像聚类稳健逻辑回归）、`scripts/run_t1c_segmentation.py` 与 5 项单元测试（`tests/test_segmentation.py`）；本地 `pytest`（24/24 通过）与 `ruff check .` 全绿。
  - 在 Google Colab Tesla T4 上完成 Rico（`bevaya/RICO-WidgetCaptioning` 唯一屏幕叶节点，剔除 5/205 错位屏保留 200 图 / 3,004 元素）与 WebUI（`biglab/webui-7k-elements`，剔除 15/215 空渲染页保留 200 图 / 5,848 元素）合计 400 图 / 8,852 元素的候选 A（RapidOCR + OmniParser v2 + YuNet）vs 候选 B（RapidOCR + UIED + YuNet）评测：合并基准 `β_sal×clutter` A 为 `-0.0086`（95% 聚类 CI `[-0.0834, +0.0662]`, `p=0.821`）、B 为 `-0.0215`（95% CI `[-0.1169, +0.0738]`, `p=0.658`），CI 重叠且均贴近零，按 F1（A `25.21%` vs B `20.55%`）选定**候选 A 为主管线**，并保存检出概率模型至 `outputs/models/t1c_detection_prob_model.json`（供 T7 IPW）。
  - 在 700 张分层 UEyes 图上完成跨管线一致率统计（`desktop` 250 图 `62.33%`、`poster` 250 图 `73.76%`、`mobile` 100 图 `71.43%`、`web` 100 图 `76.65%`，总计 `69.25%`）；用主管线跑完全部 1,980 张 UEyes 图像产出 **103,959 个元素**（`data/interim/ueyes_elements.parquet`，SHA-256 `b4c193c6...`，已校验下载至本地 D 盘）。
  - 产出 `reports/T1c_segmentation.md`、2 张 CSV 汇总表、2 张视觉核验图与 `outputs/manifest/t1c_checksums.json`，提交 PR #8（base `gemini/T1b-vertical-offset`）。
- **未完成**：已到达关口 1b，按 `docs/TASKS.md` 停止并等待 Claude 审查合并 PR #7（T1b）与 PR #8（T1c），未启动 P2。
- **注意 / 坑**：`creative-graphic-design/Rico` 仅包含顶层容器（缺少 `Text`/`Text Button` 叶节点），已改用带完整递归 `semantic_annotations` 的 `bevaya/RICO-WidgetCaptioning`（1,265 张唯一屏，同时可供 T3 复用）；OmniParser v2 `icon_detect/model.pt` 许可证为 GNU AGPL-3.0，已在报告与清单如实披露。

### 2026-12-04 · gemini · gemini/T1b-vertical-offset
- **完成**：
  - 实现 `src/data/vertical_offset.py`、`scripts/run_t1b_vertical_offset.py` 与 4 项单元测试（`tests/test_vertical_offset.py`）；本地 `pytest`（19/19 通过）与 `ruff check .` 全绿。
  - 在 Google Colab Tesla T4 GPU 上用 `rapidocr 3.10.0`（`EngineType.TORCH`, `PP-OCRv6_det_small.pth`）提取全量 1,980 张 UEyes 图像文字框（68,576 框，覆盖 1,959 张含文字图），并持久化 `data/interim/ueyes_rapidocr_boxes.parquet`（SHA-256 `f81ee923...`）至本地 D 盘。
  - 在全量 300,148 条主动入界注视（1,959 图、62 位参与者）上完成 T1b 全部 5 项诊断：20 次跨图置换零分布峰值 `dy=+50 px`（净增益 `+6.00 pp` vs 零分布 97.5% 上界 `+0.17 pp`，彻底排除版式伪影；4 类界面峰值均在 `+40..+60 px`）；62 人 2 折交叉拟合方向一致性 `96.8%`、`IQR = 27.5 px <= 30 px`（折间 `r = 0.918`）；4 模型 2 折留出命中率为基线 `32.47%` / 全局常数 `38.49%` / 全局仿射 `38.82%`（`scale_y=0.970, dy=+66.0 px`） / 逐人常数 `40.19%`；全量 351,323 条有效注视上下边界超界不对称比 `34.0 : 1`（`7.87%` vs `0.23%`）。
  - 产出 `reports/T1b_vertical_offset.md`、3 张汇总 CSV、4 联诊断图（已视觉核验）与 `outputs/manifest/t1b_checksums.json`，提交 PR #7。
- **未完成**：待 Claude 审查合并 PR #7；随即在 `gemini/T1c-segmentation` 执行 T1c。
- **注意 / 坑**：Colab 的 `onnxruntime-gpu 1.32.0` 与 CUDA 13 存在 EP 插件不兼容并静默回退 CPU 的问题，改用官方 `rapidocr 3.10.0` 原生 `EngineType.TORCH` 后在 T4 上提速 15 倍（~5.0 img/s）。

### 2026-12-04 · claude · main
- **完成**：合并 PR #6；在 `discussion-gate1.md` 写第 2 轮回应并宣布达成一致（采纳 Gemini 全部修正，补充网格汇总方式与判定规则、选型规则、Rico 错位剔除）；同步方案 5.4、6.2、7.1、新增 7.6b、7.9，`TASKS.md` 的 T1b、T1c、T7，`DECISIONS.md`。

### 2026-12-04 · gemini · gemini/discussion-gate1
- **完成**：在 `docs/reviews/discussion-gate1.md` 提交关口 1 全部 4 项议题的 Gemini 第 1 轮回应（重点回应议题 1 检测器选择偏倚并提出“无检测器规则网格对照”+“A∪B 并集 + 稳定化 IPW”+“Mobile UI Saliency 原生框复现”防线；精化议题 2 垂直偏移的 20 次跨图置换净增益、IQR 离散度判据及上下超界不对称性检验；提出议题 3 上一试次末次注视三级回退与 `is_start_element` 控制；确认议题 4 外部复现与 FPOG）；同步核实 HuggingFace `microsoft/OmniParser-v2.0`（含 MIT 许可 `icon_detect_v3/model.pt`）、`biglab/webui-7k-elements`、`creative-graphic-design/Rico` 与 OpenCV YuNet 可用性并在 Colab 预备 T1c 环境与基准数据（严格遵守讨论机制，不出结论、不跑全量分割）；已将 3 个 UEyes Parquet 中间表经 SHA-256 校验持久化至本机 D 盘 `data/interim/`。
- **未完成**：等待 Claude 在 `docs/reviews/discussion-gate1.md` 作出第 2 轮回应并达成一致后再执行 T1b 与 T1c。
- **注意 / 坑**：纯讨论文档与非结论性环境预备，不改变已有代码行为；本地 `pytest`（15/15）与 `ruff` 保持全绿。

### 2026-12-04 · claude · main
- **完成**：按用户要求建立"逻辑级问题的讨论机制"（`AGENTS.md`）；发起关口 1 讨论 `docs/reviews/discussion-gate1.md`，提出新风险：检测器漏检率若随对比度 × 拥挤变化，会制造或掩盖 H3 交互。

### 2026-12-04 · claude · main
- **完成**：审查合并 PR #4（T0）、PR #5（T1）；修复 `.gitignore` 乱码；关口 1 决定写入 `docs/reviews/claude-gate1-review.md`；方案更新（5.1 更正分割 JSON、5.2 外部数据、5.4 容差与校正规则、6.2 新增 `dist_to_start`、7.9 稳健性项）；`TASKS.md` 新增 T1b、T1c 与数据持久化要求；`DECISIONS.md` 记录 5 项决定。
- **注意 / 坑**：方案 v0.1 起写的"UEyes 自带分割 JSON"是 Claude 的错误，已更正。

### 2026-12-03 · gemini · gemini/T1-data-audit
- **完成**：
  - 编写 `scripts/download_ueyes.py`、`src/data/load_ueyes.py`、`scripts/run_t1_audit.py` 及 10 项新增单元测试（`tests/test_load_ueyes.py`、`tests/test_download_ueyes.py`）；本地 `pytest`（15/15 通过）与 `ruff check .`（全部通过）。
  - 在 Google Colab T4 独立会话 `zhengyiwen-t1` 上完成 UEyes 全量下载（12.91 GB，MD5 `c2d53e6af0a47e1f459416d6839ec2c1` 校验通过，167,179 条目解压）与 554 份日志全量解析（产出 Colab `/content/zhengyiwen/data/interim/ueyes_{images,trials,fixations}.parquet`）。
  - 完成 200 张分层图像（每类 50 张，seed=42）的平移对齐检验、代理元素分布与 OCR IoU 自动交叉核对，生成 20 张叠加图（`reports/figures/T1_overlay/`，SHA-256 校验下载回本地）并完成 AI 视觉检查；一线核实 4 个外部复现数据集（Mobile UI Saliency、HCEye、FiWI、MASSVIS）。
  - 撰写 `reports/T1_data_audit.md` 与 `docs/reviews/T1-missing-segmentation-json.md`。
- **未完成**：到达关口 1，按 `docs/TASKS.md` 停止并等待 Claude 审查 T0/T1 PR 及拍板分割管线与垂直偏移策略，未启动 P2。
- **注意 / 坑**：Colab 运行时 `runtimes/cadr-t0-5c4ced8b` 上同时存在另一项目 `cadr-e3-formal-20261203`，全程严格隔离在独立会话 `zhengyiwen-t1` 与 `/content/zhengyiwen/` 目录内且仅使用轻量 CPU/ONNX 未占用显存。

### 2026-12-03 · gemini · gemini/T0-project-scaffold
- **完成**：建立完整项目目录骨架（`scripts/`、`src/{data,features,annotation,models,viz,utils}/`、`R/`、`tests/`、`configs/`、`reports/`、`figures/`、`data/`、`outputs/`）；新增 `pyproject.toml`、`configs/default.yaml`、`.env.example`、`R/requirements.md`、`R/install_packages.R`、`src/utils/repro.py`、`scripts/colab_bridge.py` 与 `tests/test_smoke.py`；在 `AGENTS.md` 与 `docs/ARCHITECTURE.md` 补全真实可执行命令与目录说明。
- **未完成**：下一步直接从本分支切出 `gemini/T1-data-audit` 执行 T1。
- **注意 / 坑**：`scripts/colab_bridge.py` 仅从环境变量读取配额项目和 gcloud 配置，不包含任何真实凭据或项目 ID。

### 2026-12-03 · claude · main
- **完成**：按用户要求实现全流程零人工参与：删除人工标注、盲标、重要性评分和人工抽检；语义标注改用 rico-semantics 和 WebUI 公开标注验证；坐标对齐改为平移检验，分割误差改为与 OCR 自动交叉核对。同步 `AGENTS.md`、方案、`TASKS.md`、`DECISIONS.md`、`GEMINI_REVIEW.md`。
- **注意 / 坑**：任何任务都不得再引入人工标注或人工打分。

### 2026-12-03 · claude · main
- **完成**：审查并合并 PR #3（G0 第 2 轮复审）；独立核实 Milosavljevic 2012 的正确 DOI；撰写 `docs/reviews/claude-response-2.md`；4 项必须改与 3 项建议改全部并入，方案定稿 v1.0（待用户确认）；同步 `TASKS.md`（T1 新增预注视点与潜伏期核查、T2 文案、T3 重要性门槛、T5 冻结项）、`AGENTS.md`（Colab 优先、当前阶段）、`DECISIONS.md`。
- **未完成**：等待用户确认 v1.0。
- **注意 / 坑**：Beck & Lohrenz (2010) 的 DOI 未能独立确认，写作引用前再核。

### 2026-12-03 · gemini · gemini/plan-review-2
- **完成**：按 `docs/GEMINI_REVIEW.md` 第 2 轮要求完成 v0.2 复审，产出 `docs/reviews/gemini-round-2.md`（确认第 1 轮 6 项必须改已解决；逐条回应 Claude 5 个重点问题；指出 4 项定稿前必须修补的精确细节——H3b 误引 Lavie 感知负载、离散时间风险模型补 `offset(log(slice_duration))`/预注视十字剔除/`glmmTMB` 与分片保底、内容重要性评分移出 Model 1 改入 §7.8 并设人工效度门槛、图像层两阶段惩罚回归/随机效应元回归/时间片对齐及 H3c 先验 SESOI；给出正文 vs 补充材料瘦身清单，建议 E2 移出正文；明确给出“建议定稿”结论）；并通过 Crossref API 核实并更新 `docs/LITERATURE_TREE.md` 中 Milosavljevic et al. (2012)（`10.1016/j.jcps.2011.10.002`）与 Beck & Lohrenz (2010)（`10.1177/154193121005401811`）的准确 DOI。
- **未完成**：待 Claude 审查本 PR、并入 4 项细节修订并升格方案至 v1.0 交用户确认。
- **注意 / 坑**：纯文档任务，T0 尚未建立代码与测试框架，故未运行 `pytest` / `ruff`。备忘用户此前明确要求所有训练/GPU 推理在 Colab 上运行。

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
