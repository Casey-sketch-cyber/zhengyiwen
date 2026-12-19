#!/usr/bin/env Rscript
# T6 主推断 R 脚本（2/2）：
# 1. §3.5 图像层两阶段检验（Firth 惩罚 logistic + metafor REML/knha 元回归，全程与 0.08-0.5s / 0.08-1s）；
# 2. §3.6 H5 整图层注视熵（lme4::lmer + lmerTest，C8）与关键元素首次注视时间（coxme，C9）；
# 3. §3.7 GAMM 非线性稀释曲面（mgcv::bam cloglog + te(salience_z, clutter_z, by = slice)）；
# 4. §3.2 C1–C9 联合 Holm 多重比较校正与 §3.3 H3 元素层判定汇总。

suppressPackageStartupMessages({
  library(arrow)
  library(parallel)
  library(logistf)
  library(metafor)
  library(lme4)
  library(lmerTest)
  library(coxme)
  library(survival)
  library(mgcv)
  library(splines)
  library(jsonlite)
  library(dplyr)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) {
  idx <- which(args == flag)
  if (length(idx) == 0 || idx[1] == length(args)) return(default)
  args[idx[1] + 1]
}

DATA_DIR <- get_arg("--data-dir", "data/processed")
OUT_DIR <- get_arg("--out-dir", "outputs/t6")
REPORTS_DIR <- get_arg("--reports-dir", "reports")
N_THREADS <- as.integer(get_arg("--threads", "8"))

dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(REPORTS_DIR, recursive = TRUE, showWarnings = FALSE)

# ==============================================================================
# 1. §3.5 图像层两阶段检验（Firth logistic + metafor::rma REML/knha）
# ==============================================================================
ts_ckpt <- file.path(OUT_DIR, "ckpt_two_stage.rds")
if (file.exists(ts_ckpt)) {
  cat("[SKIP] Loading cached §3.5 Two-Stage results...\n")
  two_stage_results <- readRDS(ts_ckpt)
} else {
cat(sprintf("[%s] === 1. Running §3.5 Image-level Two-Stage Firth + REML Meta-Regression ===\n",
            format(Sys.time(), "%H:%M:%S")))
ts_df <- as.data.frame(read_parquet(file.path(DATA_DIR, "t6_two_stage_element_trials.parquet")))

# 每张图保留元素数与图像级元数据
img_info <- ts_df %>%
  group_by(image) %>%
  summarise(
    ui_type = first(ui_type),
    clutter_z = first(clutter_z),
    n_elements = n_distinct(element_id),
    n_trials = n_distinct(participant),
    .groups = "drop"
  )

kept_imgs_ts <- img_info %>% filter(n_elements >= 10)
dropped_lt10 <- img_info %>% filter(n_elements < 10)
cat(sprintf("  Two-stage images: total=%d, kept(>=10 elem)=%d, dropped(<10 elem)=%d\n",
            nrow(img_info), nrow(kept_imgs_ts), nrow(dropped_lt10)))

ts_sub <- ts_df[ts_df$image %in% kept_imgs_ts$image, , drop = FALSE]
ts_by_img <- split(ts_sub, ts_sub$image)
img_names_ts <- names(ts_by_img)

fit_one_image_firth <- function(im_name, y_col) {
  d <- ts_by_img[[im_name]]
  y <- d[[y_col]]
  if (all(y == 0) || all(y == 1)) {
    return(data.frame(image = im_name, slope = NA_real_, se = NA_real_, status = "constant_y", stringsAsFactors = FALSE))
  }
  has_var_text <- length(unique(d$is_text)) >= 2
  fml <- if (has_var_text) {
    as.formula(paste(y_col, "~ salience_z + size_log + dist_topleft + is_text"))
  } else {
    as.formula(paste(y_col, "~ salience_z + size_log + dist_topleft"))
  }
  res <- tryCatch({
    # pl = FALSE 使用 Firth 惩罚最大似然的 Wald SE（大批量逐图高速且精确）
    m <- logistf(fml, data = d, pl = FALSE, control = logistf.control(maxit = 100, maxstep = 5))
    b <- unname(coef(m)["salience_z"])
    se <- sqrt(unname(vcov(m)["salience_z", "salience_z"]))
    if (!is.finite(b) || !is.finite(se) || se <= 0) {
      data.frame(image = im_name, slope = NA_real_, se = NA_real_, status = "nonfinite_se", stringsAsFactors = FALSE)
    } else {
      data.frame(image = im_name, slope = b, se = se, status = "ok", stringsAsFactors = FALSE)
    }
  }, error = function(e) {
    data.frame(image = im_name, slope = NA_real_, se = NA_real_, status = "fit_error", stringsAsFactors = FALSE)
  })
  res
}

windows_spec <- list(
  list(name = "full_0.08_7s", col = "fix_0_70"),
  list(name = "early_0.08_0.5s", col = "fix_0_05"),
  list(name = "early_0.08_1.0s", col = "fix_0_10")
)

two_stage_results <- list()
two_stage_table_rows <- list()

for (ws in windows_spec) {
  t0 <- proc.time()[["elapsed"]]
  cat(sprintf("  Fitting Firth logistic across %d images for %s (%d cores)...\n",
              length(img_names_ts), ws$name, min(32L, N_THREADS)))
  fits_list <- mclapply(img_names_ts, fit_one_image_firth, y_col = ws$col, mc.cores = min(32L, N_THREADS))
  s1_df <- do.call(rbind, fits_list)
  s1_df <- merge(s1_df, kept_imgs_ts, by = "image", all.x = TRUE)

  valid_s1 <- s1_df[s1_df$status == "ok" & is.finite(s1_df$slope) & is.finite(s1_df$se) & s1_df$se > 0, , drop = FALSE]
  dropped_fit <- s1_df[!(s1_df$image %in% valid_s1$image), , drop = FALSE]

  valid_s1$ui_type <- factor(valid_s1$ui_type, levels = c("desktop", "mobile", "poster", "web"))
  contrasts(valid_s1$ui_type) <- contr.sum(4)

  # 阶段 2：metafor::rma(REML, knha)（严格按 PREREGISTRATION §3.5 第 3 条）
  rma_fit <- rma(yi = slope, sei = se, mods = ~ clutter_z + ui_type,
                 data = valid_s1, method = "REML", test = "knha")
  # 同时拟合无协变量基线随机效应荟萃，报告整图平均显著性斜率
  rma_base <- rma(yi = slope, sei = se, data = valid_s1, method = "REML", test = "knha")

  idx_c <- which(rownames(rma_fit$beta) == "clutter_z")
  b_c <- as.numeric(rma_fit$beta[idx_c, 1])
  se_c <- as.numeric(rma_fit$se[idx_c])
  t_c <- as.numeric(rma_fit$zval[idx_c])
  p_c <- as.numeric(rma_fit$pval[idx_c])
  ci_l <- as.numeric(rma_fit$ci.lb[idx_c])
  ci_u <- as.numeric(rma_fit$ci.ub[idx_c])
  # 90% CI（knha t 分布自由度 ddf）
  ddf_c <- as.numeric(rma_fit$ddf[1])
  ci90_l <- b_c - qt(0.95, df = ddf_c) * se_c
  ci90_u <- b_c + qt(0.95, df = ddf_c) * se_c

  two_stage_results[[ws$name]] <- list(
    window = ws$name,
    n_images_total_elem = nrow(img_info),
    n_dropped_lt10 = nrow(dropped_lt10),
    dropped_lt10_by_ui = as.list(table(dropped_lt10$ui_type)),
    n_dropped_fit_or_se = nrow(dropped_fit),
    dropped_fit_by_status = as.list(table(dropped_fit$status)),
    dropped_fit_by_ui = as.list(table(dropped_fit$ui_type)),
    n_images_in_meta = nrow(valid_s1),
    mean_salience_slope = as.numeric(rma_base$beta[1, 1]),
    mean_salience_se = as.numeric(rma_base$se[1]),
    mean_salience_p = as.numeric(rma_base$pval[1]),
    clutter_meta_slope = b_c,
    clutter_meta_se = se_c,
    clutter_meta_t = t_c,
    clutter_meta_ddf = ddf_c,
    clutter_meta_p = p_c,
    clutter_ci95_low = ci_l,
    clutter_ci95_high = ci_u,
    clutter_ci90_low = ci90_l,
    clutter_ci90_high = ci90_u,
    tau2 = as.numeric(rma_fit$tau2),
    I2 = as.numeric(rma_fit$I2),
    R2 = as.numeric(rma_fit$R2),
    elapsed_sec = round(proc.time()[["elapsed"]] - t0, 1)
  )
  two_stage_table_rows[[ws$name]] <- data.frame(
    window = ws$name,
    n_images = nrow(valid_s1),
    n_dropped_lt10 = nrow(dropped_lt10),
    n_dropped_fit = nrow(dropped_fit),
    mean_salience_slope = as.numeric(rma_base$beta[1, 1]),
    mean_salience_se = as.numeric(rma_base$se[1]),
    clutter_slope = b_c,
    clutter_se = se_c,
    t_val = t_c,
    ddf = ddf_c,
    p_value = p_c,
    ci95_low = ci_l,
    ci95_high = ci_u,
    ci90_low = ci90_l,
    ci90_high = ci90_u,
    tau2 = as.numeric(rma_fit$tau2),
    I2 = as.numeric(rma_fit$I2),
    stringsAsFactors = FALSE
  )
  # 保存全程逐图斜率供画图
  if (ws$name == "full_0.08_7s") {
    write.csv(valid_s1, file.path(OUT_DIR, "t6_two_stage_full_image_slopes.csv"), row.names = FALSE)
  }
  cat(sprintf("  Two-stage %-16s (k=%d): mean_sal=%+.4f, clutter_mod=%+.5f (SE=%.5f, 95%%CI=[%+.5f, %+.5f], p=%.3g, %.1fs)\n",
              ws$name, nrow(valid_s1), as.numeric(rma_base$beta[1, 1]), b_c, se_c, ci_l, ci_u, p_c,
              proc.time()[["elapsed"]] - t0))
}
write.csv(do.call(rbind, two_stage_table_rows), file.path(REPORTS_DIR, "T6_two_stage_meta.csv"), row.names = FALSE)
saveRDS(two_stage_results, ts_ckpt)
rm(ts_df, ts_sub, ts_by_img); gc(verbose = FALSE)
}

# ==============================================================================
# 2. §3.6 H5 整图层：注视熵 lmer（C8）+ 关键元素首次注视时间 coxme（C9）
# ==============================================================================
h5_ckpt <- file.path(OUT_DIR, "ckpt_h5.rds")
if (file.exists(h5_ckpt)) {
  cat("[SKIP] Loading cached §3.6 H5 results...\n")
  h5_loaded <- readRDS(h5_ckpt)
  c8_res <- h5_loaded$c8_res
  c9_res <- h5_loaded$c9_res
} else {
cat(sprintf("[%s] === 2. Running §3.6 H5 Entropy LMM (C8) & Key Element Coxme (C9) ===\n",
            format(Sys.time(), "%H:%M:%S")))

ent_df <- as.data.frame(read_parquet(file.path(DATA_DIR, "t6_h5_trial_entropy.parquet")))
ent_df$ui_type <- factor(ent_df$ui_type, levels = c("desktop", "mobile", "poster", "web"))
contrasts(ent_df$ui_type) <- contr.sum(4)
colnames(contrasts(ent_df$ui_type)) <- c("desktop", "mobile", "poster")
ent_df$participant <- factor(ent_df$participant)
ent_df$image <- factor(ent_df$image)
ent_df$log_n_elem_p1 <- log(ent_df$n_elements + 1)
ent_df$log_disp_area <- log(ent_df$displayed_area)

m_ent <- lmerTest::lmer(
  entropy ~ clutter_z * ui_type + log_n_elem_p1 + log_disp_area + (1 | participant) + (1 | image),
  data = ent_df,
  REML = TRUE
)
ent_sum <- summary(m_ent)$coefficients
c8_est <- as.numeric(ent_sum["clutter_z", "Estimate"])
c8_se <- as.numeric(ent_sum["clutter_z", "Std. Error"])
c8_df <- as.numeric(ent_sum["clutter_z", "df"])
c8_t <- as.numeric(ent_sum["clutter_z", "t value"])
c8_p <- as.numeric(ent_sum["clutter_z", "Pr(>|t|)"])
  # 计算各界面类型的 clutter_z 简单斜率（供辅助描述）
  b_ent <- lme4::fixef(m_ent)
  V_ent <- as.matrix(vcov(m_ent))
  n_ent <- names(b_ent)
  ui_lvls <- c("desktop", "mobile", "poster", "web")
  ui_mat <- rbind(
    desktop = c(1, 0, 0),
    mobile  = c(0, 1, 0),
    poster  = c(0, 0, 1),
    web     = c(-1, -1, -1)
  )
  ent_by_ui <- list()
  for (u in ui_lvls) {
    L <- rep(0, length(n_ent))
    L[which(n_ent == "clutter_z")] <- 1
    for (k in 1:3) {
      cname <- paste0("clutter_z:ui_type", c("desktop", "mobile", "poster")[k])
      L[which(n_ent == cname)] <- ui_mat[u, k]
    }
    est_u <- as.numeric(sum(L * b_ent))
    se_u <- sqrt(as.numeric(t(L) %*% V_ent %*% L))
    z_u <- est_u / se_u
    ent_by_ui[[u]] <- list(
      ui_type = u,
      estimate = est_u,
      se = se_u,
      p_approx = 2 * pnorm(-abs(z_u)),
      ci95_low = est_u - qnorm(0.975) * se_u,
      ci95_high = est_u + qnorm(0.975) * se_u
    )
  }

  c8_res <- list(
    term = "C8_H5_entropy_clutter",
    estimate = c8_est,
    se = c8_se,
    df = c8_df,
    t_or_z = c8_t,
    p_value = c8_p,
    ci95_low = c8_est - qt(0.975, df = c8_df) * c8_se,
    ci95_high = c8_est + qt(0.975, df = c8_df) * c8_se,
    n_trials = nrow(ent_df),
    n_images = length(unique(ent_df$image)),
    n_participants = length(unique(ent_df$participant)),
    entropy_mean = mean(ent_df$entropy, na.rm = TRUE),
    entropy_sd = sd(ent_df$entropy, na.rm = TRUE),
    prop_elements_fixated_mean = mean(ent_df$prop_elements_fixated, na.rm = TRUE),
    prop_elements_fixated_sd = sd(ent_df$prop_elements_fixated, na.rm = TRUE),
    clutter_slope_by_ui_type = ent_by_ui
  )
ent_fe_df <- data.frame(term = rownames(ent_sum), ent_sum, row.names = NULL, check.names = FALSE)
write.csv(ent_fe_df, file.path(REPORTS_DIR, "T6_h5_entropy_fixed_effects.csv"), row.names = FALSE)
cat(sprintf("  H5 Entropy (C8): clutter_z=%+.5f (SE=%.5f, df=%.1f, t=%+.2f, p=%.3g)\n",
            c8_est, c8_se, c8_df, c8_t, c8_p))

cox_df <- as.data.frame(read_parquet(file.path(DATA_DIR, "t6_h5_key_element_cox.parquet")))
cox_df$ui_type <- factor(cox_df$ui_type, levels = c("desktop", "mobile", "poster", "web"))
contrasts(cox_df$ui_type) <- contr.sum(4)
colnames(contrasts(cox_df$ui_type)) <- c("desktop", "mobile", "poster")
cox_df$participant <- factor(cox_df$participant)
cox_df$image <- factor(cox_df$image)

t0_cox <- proc.time()[["elapsed"]]
m_cox <- coxme(
  Surv(t, event) ~ clutter_z + ui_type + key_size_log + key_x + key_y + key_salience_z +
    (1 | participant) + (1 | image),
  data = cox_df
)
cox_b <- fixef(m_cox)
cox_V <- as.matrix(vcov(m_cox))
cox_se <- sqrt(diag(cox_V))
cox_z <- cox_b / cox_se
cox_p <- 2 * pnorm(-abs(cox_z))
cox_fe_df <- data.frame(
  term = names(cox_b),
  estimate = as.numeric(cox_b),
  hazard_ratio = exp(as.numeric(cox_b)),
  se = as.numeric(cox_se),
  z = as.numeric(cox_z),
  p_value = as.numeric(cox_p),
  ci95_low = as.numeric(cox_b - qnorm(0.975) * cox_se),
  ci95_high = as.numeric(cox_b + qnorm(0.975) * cox_se),
  stringsAsFactors = FALSE
)
write.csv(cox_fe_df, file.path(REPORTS_DIR, "T6_h5_cox_fixed_effects.csv"), row.names = FALSE)

c9_est <- as.numeric(cox_b["clutter_z"])
c9_se <- as.numeric(cox_se["clutter_z"])
c9_z <- as.numeric(cox_z["clutter_z"])
c9_p <- as.numeric(cox_p["clutter_z"])
c9_res <- list(
  term = "C9_H5_cox_key_element_clutter",
  estimate = c9_est,
  hazard_ratio = exp(c9_est),
  se = c9_se,
  t_or_z = c9_z,
  p_value = c9_p,
  ci95_low = c9_est - qnorm(0.975) * c9_se,
  ci95_high = c9_est + qnorm(0.975) * c9_se,
  n_trials = nrow(cox_df),
  n_events = sum(cox_df$event),
  event_rate = mean(cox_df$event),
  n_images = length(unique(cox_df$image)),
  elapsed_sec = round(proc.time()[["elapsed"]] - t0_cox, 1)
)
cat(sprintf("  H5 Cox Key Element (C9): clutter_z=%+.5f (HR=%.4f, SE=%.5f, z=%+.2f, p=%.3g, %.1fs)\n",
            c9_est, exp(c9_est), c9_se, c9_z, c9_p, proc.time()[["elapsed"]] - t0_cox))
saveRDS(list(c8_res = c8_res, c9_res = c9_res), h5_ckpt)
}

# ==============================================================================
# 3. §3.7 GAMM 非线性稀释曲面（mgcv::bam cloglog）
# ==============================================================================
gam_ckpt <- file.path(OUT_DIR, "ckpt_gamm.rds")
if (file.exists(gam_ckpt)) {
  cat("[SKIP] Loading cached §3.7 GAMM summary...\n")
  gam_loaded <- readRDS(gam_ckpt)
  gam_elapsed <- gam_loaded$elapsed_sec
  gam_dev_expl <- gam_loaded$dev_expl
  gam_r_sq <- gam_loaded$r_sq_adj
  gam_smooth_df <- gam_loaded$smooth_terms
} else {
cat(sprintf("[%s] === 3. Running §3.7 GAMM (mgcv::bam cloglog, %d threads) ===\n",
            format(Sys.time(), "%H:%M:%S"), min(10L, N_THREADS)))
risk_df <- as.data.frame(read_parquet(file.path(DATA_DIR, "analysis_table.parquet")))
risk_df$slice <- factor(risk_df$slice, levels = c("S1", "S2", "S3", "S4"))
contrasts(risk_df$slice) <- contr.sum(4)
colnames(contrasts(risk_df$slice)) <- c("S1", "S2", "S3")
risk_df$ui_type <- factor(risk_df$ui_type, levels = c("desktop", "mobile", "poster", "web"))
contrasts(risk_df$ui_type) <- contr.sum(4)
colnames(contrasts(risk_df$ui_type)) <- c("desktop", "mobile", "poster")
risk_df$type <- factor(risk_df$type, levels = c("non_text", "text", "face"))
risk_df$participant <- factor(risk_df$participant)
risk_df$image <- factor(risk_df$image)
risk_df$log_dur <- log(as.numeric(risk_df$slice_eff_duration))

# 显式预计算自然样条基（与 ns(dist_to_start, df = 3) 数学等价，避免 mgcv::predict 重算节点报错）
ns_dist_obj <- ns(risk_df$dist_to_start, df = 3)
risk_df$dist_ns1 <- as.numeric(ns_dist_obj[, 1])
risk_df$dist_ns2 <- as.numeric(ns_dist_obj[, 2])
risk_df$dist_ns3 <- as.numeric(ns_dist_obj[, 3])

t0_gam <- proc.time()[["elapsed"]]
gamm_fit <- bam(
  first_fix ~ te(salience_z, clutter_z, by = slice, k = c(5, 5)) +
    slice + (type + reading_rank) * slice +
    size_log + x + y + font_z +
    (dist_ns1 + dist_ns2 + dist_ns3) * slice + is_start_element +
    ui_type +
    s(participant, bs = "re") + s(image, bs = "re"),
  data = risk_df,
  family = binomial(link = "cloglog"),
  offset = risk_df$log_dur,
  method = "fREML",
  discrete = TRUE,
  nthreads = min(10L, N_THREADS)
)
gam_elapsed <- proc.time()[["elapsed"]] - t0_gam
gam_sum <- summary(gamm_fit)
gam_dev_expl <- as.numeric(gam_sum$dev.expl)
gam_r_sq <- as.numeric(gam_sum$r.sq)
gam_smooth_df <- data.frame(
  term = rownames(gam_sum$s.table),
  edf = as.numeric(gam_sum$s.table[, "edf"]),
  ref_df = as.numeric(gam_sum$s.table[, "Ref.df"]),
  chi_sq = as.numeric(gam_sum$s.table[, "Chi.sq"]),
  p_value = as.numeric(gam_sum$s.table[, "p-value"]),
  stringsAsFactors = FALSE
)
write.csv(gam_smooth_df, file.path(REPORTS_DIR, "T6_gamm_smooth_terms.csv"), row.names = FALSE)
cat(sprintf("  GAMM bam done in %.1fs | dev_expl=%.4f\n", gam_elapsed, gam_dev_expl))
print(gam_smooth_df)

# 在规则网格上导出每个时间片的预测曲面（控制其他协变量在典型中心值，排除随机效应）
sal_grid <- seq(-1.5, 2.5, length.out = 41)
clut_grid <- seq(-2.0, 2.5, length.out = 46)
med_dist <- median(risk_df$dist_to_start, na.rm = TRUE)
grid_df <- expand.grid(
  salience_z = sal_grid,
  clutter_z = clut_grid,
  slice = factor(c("S1", "S2", "S3", "S4"), levels = c("S1", "S2", "S3", "S4"))
)
grid_df$type <- factor("non_text", levels = c("non_text", "text", "face"))
grid_df$reading_rank <- 0.0
grid_df$size_log <- 0.0
grid_df$x <- 0.0
grid_df$y <- 0.0
grid_df$font_z <- 0.0
ns_med <- predict(ns_dist_obj, med_dist)
grid_df$dist_ns1 <- as.numeric(ns_med[1, 1])
grid_df$dist_ns2 <- as.numeric(ns_med[1, 2])
grid_df$dist_ns3 <- as.numeric(ns_med[1, 3])
grid_df$is_start_element <- 0
grid_df$ui_type <- factor("web", levels = c("desktop", "mobile", "poster", "web"))
grid_df$participant <- levels(risk_df$participant)[1]
grid_df$image <- levels(risk_df$image)[1]
grid_df$log_dur <- 0.0

# 在 4 个界面类型上等权平均线性预测值，得到真正的跨界面平均 1s 风险曲面
eta_acc <- rep(0.0, nrow(grid_df))
se_acc <- rep(0.0, nrow(grid_df))
for (ut in c("desktop", "mobile", "poster", "web")) {
  grid_df$ui_type <- factor(ut, levels = c("desktop", "mobile", "poster", "web"))
  pg <- predict(
    gamm_fit,
    newdata = grid_df,
    type = "link",
    se.fit = TRUE,
    exclude = c("s(participant)", "s(image)")
  )
  eta_acc <- eta_acc + as.numeric(pg$fit) / 4.0
  se_acc <- se_acc + as.numeric(pg$se.fit) / 4.0
}
grid_df$eta_per_sec <- eta_acc
grid_df$se_eta <- se_acc
grid_df$hazard_per_sec <- 1.0 - exp(-exp(grid_df$eta_per_sec))
write.csv(
  grid_df[, c("slice", "salience_z", "clutter_z", "eta_per_sec", "se_eta", "hazard_per_sec")],
  file.path(REPORTS_DIR, "T6_gamm_surface_grid.csv"),
  row.names = FALSE
)
saveRDS(list(elapsed_sec = round(gam_elapsed, 1), dev_expl = gam_dev_expl, r_sq_adj = gam_r_sq, smooth_terms = gam_smooth_df), gam_ckpt)
rm(gamm_fit, risk_df); gc(verbose = FALSE)
}

# ==============================================================================
# 4. §3.2 C1–C9 联合 Holm 多重比较校正 & §3.3 H3 元素层判定总汇
# ==============================================================================
part1_path <- file.path(OUT_DIR, "t6_r_part1_summary.json")
if (!file.exists(part1_path)) {
  cat(sprintf("[%s] Part 1 summary not yet present (%s); Sections 1-3 cached cleanly. Re-run after Part 1 completes to finalize C1-C9 Holm.\n",
              format(Sys.time(), "%H:%M:%S"), part1_path))
  quit(save = "no", status = 0)
}
p1 <- fromJSON(part1_path, simplifyVector = FALSE)

c_ids <- c("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9")
c_items <- list(
  C1 = p1$model1_c1_c7$C1,
  C2 = p1$model1_c1_c7$C2,
  C3 = p1$model1_c1_c7$C3,
  C4 = p1$model1_c1_c7$C4,
  C5 = p1$model1_c1_c7$C5,
  C6 = p1$model1_c1_c7$C6,
  C7 = p1$model1_c1_c7$C7,
  C8 = c8_res,
  C9 = c9_res
)
raw_ps <- sapply(c_ids, function(k) as.numeric(c_items[[k]]$p_value))
holm_ps <- p.adjust(raw_ps, method = "holm")

s1_sal <- as.numeric(p1$model1_slice_effects$S1$salience_z$estimate)
s4_sal <- as.numeric(p1$model1_slice_effects$S4$salience_z$estimate)

# §3.3 H3 判定逻辑（元素层未加权 + 附加条件；注：跨单元网格与 IPW 在 T7 完成最终稳健性裁决）
c5 <- c_items$C5
c5_est <- as.numeric(c5$estimate)
c5_p_holm <- as.numeric(holm_ps["C5"])
c5_ci90_l <- as.numeric(c5$ci90_low)
c5_ci90_u <- as.numeric(c5$ci90_high)
ame_diff <- as.numeric(p1$model1_ame_analytic$diff_plus1_minus_minus1$estimate)
ts_full_slope <- as.numeric(two_stage_results$full_0.08_7s$clutter_meta_slope)

classify_h3 <- function(est, p_h, ci90_l, ci90_u, sesoi = 0.03) {
  # 注意 §3.3 第 1 条：“90% CI 完全落在 (-sesoi, sesoi) 内（含‘显著但实质可忽略’的情况）” -> H3c 优先于显著但可忽略
  if (ci90_l > -sesoi && ci90_u < sesoi) {
    return("H3c_independent_equivalent")
  }
  if (p_h < 0.05 && est < 0) return("H3a_dilution")
  if (p_h < 0.05 && est > 0) return("H3b_anchoring")
  "inconclusive"
}

h3_raw_003 <- classify_h3(c5_est, c5_p_holm, c5_ci90_l, c5_ci90_u, sesoi = 0.03)
h3_raw_005 <- classify_h3(c5_est, c5_p_holm, c5_ci90_l, c5_ci90_u, sesoi = 0.05)

ame_same_sign <- sign(ame_diff) == sign(c5_est)
ts_same_sign <- sign(ts_full_slope) == sign(c5_est)

h3_final_elem_003 <- h3_raw_003
if (h3_raw_003 %in% c("H3a_dilution", "H3b_anchoring") && !(ame_same_sign && ts_same_sign)) {
  h3_final_elem_003 <- "inconclusive_failed_direction_consistency"
}
h3_final_elem_005 <- h3_raw_005
if (h3_raw_005 %in% c("H3a_dilution", "H3b_anchoring") && !(ame_same_sign && ts_same_sign)) {
  h3_final_elem_005 <- "inconclusive_failed_direction_consistency"
}

# Model 2 增量效度归类（与 Model 1 对比，不进 Holm）
m2_c5 <- p1$model2$salience_x_clutter
m2_h3_003 <- classify_h3(
  as.numeric(m2_c5$estimate),
  as.numeric(m2_c5$p_value),
  as.numeric(m2_c5$ci90_low),
  as.numeric(m2_c5$ci90_high),
  sesoi = 0.03
)

support_flag <- function(id, est, p_h) {
  if (id == "C1") return(est < 0 && p_h < 0.05)
  if (id == "C2") return(est < 0 && p_h < 0.05)
  if (id == "C3") return(est > 0 && p_h < 0.05)
  if (id == "C4") return(est > 0 && p_h < 0.05)
  if (id == "C5") return(h3_final_elem_003 %in% c("H3a_dilution", "H3b_anchoring", "H3c_independent_equivalent"))
  if (id == "C6") return(est < 0 && p_h < 0.05 && s1_sal > s4_sal)
  if (id == "C7") return(est > 0 && p_h < 0.05)
  if (id == "C8") return(est > 0 && p_h < 0.05)
  if (id == "C9") return(est < 0 && p_h < 0.05)
  FALSE
}

hyp_map <- c(
  C1 = "H1 (left bias: x < 0)",
  C2 = "H1 (top bias: y < 0)",
  C3 = "H1 (text > non_text)",
  C4 = "H2 (salience > 0)",
  C5 = "H3 (salience x clutter competing)",
  C6 = "H4 (salience decays over slice)",
  C7 = "H4 (text-nontext rises over slice)",
  C8 = "H5 (entropy rises with clutter)",
  C9 = "H5 (key-element hazard drops with clutter)"
)

conf_rows <- lapply(c_ids, function(id) {
  it <- c_items[[id]]
  est <- as.numeric(it$estimate)
  se <- as.numeric(it$se)
  stat <- if (!is.null(it$z)) as.numeric(it$z) else as.numeric(it$t_or_z)
  p_raw <- as.numeric(it$p_value)
  p_h <- as.numeric(holm_ps[id])
  data.frame(
    id = id,
    hypothesis = unname(hyp_map[id]),
    term = it$term,
    estimate = est,
    se = se,
    stat = stat,
    ci95_low = as.numeric(it$ci95_low),
    ci95_high = as.numeric(it$ci95_high),
    ci90_low = if (!is.null(it$ci90_low)) as.numeric(it$ci90_low) else NA_real_,
    ci90_high = if (!is.null(it$ci90_high)) as.numeric(it$ci90_high) else NA_real_,
    p_raw = p_raw,
    p_holm = p_h,
    supported = support_flag(id, est, p_h),
    stringsAsFactors = FALSE
  )
})
conf_df <- do.call(rbind, conf_rows)
write.csv(conf_df, file.path(REPORTS_DIR, "T6_confirmatory_c1_c9.csv"), row.names = FALSE)

cat("\n=== CONFIRMATORY FAMILY C1-C9 (Holm alpha = 0.05) ===\n")
print(conf_df[, c("id", "estimate", "se", "p_raw", "p_holm", "supported")])
cat(sprintf("\nH3 Verdict (SESOI=0.03): raw=%s | final_element_level=%s | AME_same_sign=%s | TwoStage_same_sign=%s\n",
            h3_raw_003, h3_final_elem_003, ame_same_sign, ts_same_sign))
cat(sprintf("H3 Verdict (SESOI=0.05): raw=%s | final_element_level=%s | Model2_0.03=%s\n",
            h3_raw_005, h3_final_elem_005, m2_h3_003))

part2_out <- list(
  prereg_tag = "prereg-v1",
  two_stage = two_stage_results,
  h5_entropy_c8 = c8_res,
  h5_cox_c9 = c9_res,
  gamm_summary = list(
    elapsed_sec = round(gam_elapsed, 1),
    dev_expl = gam_dev_expl,
    r_sq_adj = gam_r_sq,
    smooth_terms = gam_smooth_df
  ),
  confirmatory_c1_c9 = conf_df,
  h3_verdict = list(
    c5_estimate = c5_est,
    c5_p_holm = c5_p_holm,
    c5_ci90 = c(c5_ci90_l, c5_ci90_u),
    ame_diff_plus1_minus_minus1 = ame_diff,
    two_stage_full_clutter_slope = ts_full_slope,
    ame_same_sign = ame_same_sign,
    two_stage_same_sign = ts_same_sign,
    element_level_raw_sesoi_0.03 = h3_raw_003,
    element_level_final_sesoi_0.03 = h3_final_elem_003,
    element_level_raw_sesoi_0.05 = h3_raw_005,
    element_level_final_sesoi_0.05 = h3_final_elem_005,
    model2_classification_sesoi_0.03 = m2_h3_003,
    note = "Cross-unit robustness (detector-free grid control + IPW) will finalize H3 verdict in T7 per PREREGISTRATION.md §3.3(3)."
  ),
  r_session_info = capture.output(sessionInfo())
)
writeLines(
  c("=== R Part 1 (glmmTMB / lme4 / marginaleffects) ===", unlist(p1$r_session_info), "",
    "=== R Part 2 (logistf / metafor / lmerTest / coxme / mgcv) ===", capture.output(sessionInfo())),
  file.path(OUT_DIR, "r_session_info.txt")
)
write_json(part2_out, file.path(OUT_DIR, "t6_r_part2_summary.json"), auto_unbox = TRUE, pretty = TRUE, digits = 8)
cat(sprintf("[%s] R Part 2 COMPLETED!\n", format(Sys.time(), "%H:%M:%S")))
