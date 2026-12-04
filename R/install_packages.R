# 安装本项目所需的 R 统计包（R 4.x）

required_packages <- c(
  "glmmTMB",
  "lme4",
  "marginaleffects",
  "emmeans",
  "mgcv",
  "logistf",
  "metafor",
  "coxme",
  "survival",
  "arrow",
  "dplyr",
  "tidyr",
  "ggplot2",
  "jsonlite"
)

installed <- rownames(installed.packages())
missing <- setdiff(required_packages, installed)

if (length(missing) > 0) {
  message("正在安装缺失的 R 包: ", paste(missing, collapse = ", "))
  install.packages(missing, repos = "https://cloud.r-project.org")
} else {
  message("所有必需的 R 包均已安装。")
}
