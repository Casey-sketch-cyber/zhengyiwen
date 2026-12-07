# T3 公开语义标注基准准备与标签映射说明

- **执行日期**：2026-12-06
- **执行环境**：Google Colab（隔离会话 `zhengyiwen-p2`）
- **配置文件与脚本**：[t3_semantic_roles.yaml](../configs/t3_semantic_roles.yaml)、[benchmark_prep.py](../src/annotation/benchmark_prep.py)、[prepare_t3_benchmarks.py](../scripts/prepare_t3_benchmarks.py)
- **固定随机种子**：`42`
- **参考标准**：[RESEARCH_PLAN.md](../docs/RESEARCH_PLAN.md) §6.2 & §8、[TASKS.md](../docs/TASKS.md) T3

---

## 1. 统一语义角色分类体系（7 类互斥）

为同时支持 Model 1 控制变量、§7.8 同语义角色内分层内生性检验（如“只在正文块之间、只在图片之间”）以及与 Rico-Semantics、WebUI 双公开基准的无歧义对齐，本阶段固定采用以下 7 类语义角色（详见 [t3_semantic_roles.yaml](../configs/t3_semantic_roles.yaml)）：

| 角色 ID | 中文名称 | 定义 |
|---|---|---|
| `heading_title` | 标题/大标 | 页面标题、卡片标题、海报主副标题、章节标题等层级标题文本 |
| `body_text` | 正文/普通文本 | 段落正文、列表项描述、说明文字、常规文本链接与标签文字 |
| `button_cta` | 按钮/行动号召 | 可点击文本按钮、CTA 按钮、提交/购买/登录等操作触发器 |
| `navigation` | 导航/菜单/标签栏 | 工具栏、底部导航、侧边抽屉菜单、标签页切换栏、分页指示器 |
| `input_control` | 表单输入与控件 | 输入框、搜索框、复选框、单选钮、开关、滑块、步进器、日期选择 |
| `icon` | 图标/徽标 | 功能图标、矢量小徽标、品牌 Logo 与非照片类小符号 |
| `image_media` | 图片/插图/媒体 | 照片、产品图、插图、头像、视频预览、地图视图、横幅广告图 |

---

## 2. 双公开基准映射规则与粒度差异说明

1. **Rico-Semantics（主基准，移动端人工语义标注）**：
   - 来源：HuggingFace `bevaya/RICO-WidgetCaptioning` 测试集两个分片（含完整高清原图与递归 `semantic_annotations` JSON，共 1,265 张唯一 `screenId` 屏幕）。
   - 25 类官方 `componentLabel` 全覆盖映射至上述角色（5 类容器/背景组件 `Background Image`、`List Item`、`Card`、`Web View`、`Modal` 在叶节点提取中剔除）。
   - **重要粒度差异处理**：Rico-Semantics 原标注不区分标题与正文（统一标为 `Text`）。因此，在 Rico 公开基准上评测 VLM 准确率时，通过确定性折叠函数 `collapse_role_for_rico_eval` 将模型预测的 `heading_title` 与 `body_text` 统一合并为 `text_content`（6 类评测口径）；`heading_title` 与 `body_text` 的区分度则在带有明确 WAI-ARIA `heading` 标签的 WebUI 基准上直接评测。
2. **WebUI（次要基准，网页端无障碍树自动提取）**：
   - 来源：HuggingFace `biglab/webui-7k-elements`（`train-00000-of-00004.parquet`，5,008 页）。
   - 按固定优先级规则映射多标签节点（`heading` > `button` > `navigation` > `input_control` > `image_media` > `body_text`），对面积比 `< 0.0025` 的 `svg`/`img` 细分为 `icon`，剔除纯结构/不可见标签（`LineBreak`、`generic`、`list` 等）。

---

## 3. 已构建标准化公开验证集统计

完整类别分布见 [T3_benchmark_label_dist.csv](T3_benchmark_label_dist.csv)：

- **Rico-Semantics（`t3_benchmark_rico.parquet`）**：扫描 305 屏、剔除 5 屏，保留 **300 屏 / 4,863 个映射叶元素**（SHA-256 `72f0d62e0b327b6e76875a432224324a3e6d824c1cc9fed6a6b1bfe5a17ac943`）。
- **WebUI（`t3_benchmark_webui.parquet`）**：扫描 314 页、剔除 14 页，保留 **300 页 / 10,585 个映射元素**（SHA-256 `725f1ac58a32caa63a54253abba32d4b8ae3340bb650a5d017a2a54cee492d50`）。

| 语义角色 (`role_7`) | Rico 元素数 | Rico 占比 | WebUI 元素数 | WebUI 占比 |
|---|---:|---:|---:|---:|
| `body_text` *(Rico 折为 `text_content`)* | 2,037 | 41.89% | 8,459 | 79.92% |
| `heading_title` | — *(并入 Text)* | — | 885 | 8.36% |
| `icon` | 955 | 19.64% | 517 | 4.88% |
| `image_media` | 876 | 18.01% | 426 | 4.02% |
| `button_cta` | 652 | 13.41% | 177 | 1.67% |
| `input_control` | 320 | 6.58% | 103 | 0.97% |
| `navigation` | 23 | 0.47% | 18 | 0.17% |
| **合计** | **4,863** | **100.00%** | **10,585** | **100.00%** |

**对后续 T3 正式 VLM 评测的提示**：
- 两个基准在叶节点粒度下 `navigation` 占比均较低（< 0.5%，因导航栏常为包含图标与文字的父容器），且 WebUI 中 `body_text` 占 79.9%。正式跑双 VLM 评测时，将在上述基准表上按语义类别分层抽样（确保主要类别样本均衡）后计算 Cohen's κ（门槛 ≥ 0.70）、主要类别 F1（门槛 ≥ 0.75）、混淆矩阵，并结合 T4 整图拥挤度调用 `evaluate_by_clutter_tertiles` 检验高拥挤组是否存在系统性误标。
- 本阶段仅完成公开基准下载、标签映射与评测框架单元测试，**尚未运行任何 VLM 推理**。
