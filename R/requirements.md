# R 统计环境依赖说明（方案 v1.0）

本项目主推断模型（GLMM、GAMM、混合效应 Cox 模型、随机效应元回归、Firth 惩罚逻辑回归与边际效应）使用 **R 4.x** 实现（本地或 Colab R 环境均可）。

## 核心包清单

| R 包 | 用途 | 对应方案章节 |
| --- | --- | --- |
| `glmmTMB` | 首选离散时间风险 GLMM（`cloglog` + 复杂随机斜率）与负二项 GLMM | §7.1, §7.9 |
| `lme4` | GLMM 交叉核对（`bobyqa` 优化器）与线性混合模型（H5 注视熵） | §7.1, §7.7 |
| `marginaleffects` | 概率尺度平均边际效应（AME）与斜率交互检验 | §7.1, §7.6 |
| `emmeans` | 边际均值与多重比较辅助校验 | §7.1 |
| `mgcv` | 广义加性混合模型 `bam` + 二维张量积平滑 `te(salience_z, clutter_z)` | §7.4 |
| `logistf` | 图像层两阶段检验（阶段 1 Firth 惩罚 logistic 回归，防完全分离） | §7.3 |
| `metafor` | 图像层两阶段检验（阶段 2 随机效应元回归 `rma`） | §7.3 |
| `coxme` / `survival` | H5 关键元素首次注视时间的右删失混合效应 Cox 模型 | §7.7 |
| `arrow` | 读取 Python 生成的 Parquet 分析表 | §6–§7 |
| `dplyr` / `tidyr` / `jsonlite` | 数据整理与结果 JSON 导出 | §7 |

## 安装方式

```bash
Rscript R/install_packages.R
```
