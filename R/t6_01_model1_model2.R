#!/usr/bin/env Rscript
# T6 主推断 R 脚本（1/2）：Model 1（预注册降阶）、lme4 交叉核对、概率尺度每秒风险 AME、
# Model 2（增量效度）、E1（分界面类型）与内生性检验（同元素类型分层 + 纯色度/色相对比）。
# 严格遵循 docs/PREREGISTRATION.md (prereg-v1) §3.1–§3.4, §3.7。

suppressPackageStartupMessages({
  library(arrow)
  library(glmmTMB)
  library(lme4)
  library(splines)
  library(marginaleffects)
  library(jsonlite)
  library(dplyr)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) {
  idx <- which(trimws(args) == flag)
  if (length(idx) == 0 || idx[1] == length(args)) return(default)
  trimws(args[idx[1] + 1])
}

DATA_PATH <- get_arg("--data", "data/processed/analysis_table.parquet")
OUT_DIR <- get_arg("--out-dir", "outputs/t6")
REPORTS_DIR <- get_arg("--reports-dir", "reports")
N_THREADS <- as.integer(get_arg("--threads", "4"))
RUN_LME4 <- tolower(get_arg("--run-lme4", "true")) == "true"
WARM_PAR_JSON <- get_arg("--warm-par-json", "")

dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(REPORTS_DIR, recursive = TRUE, showWarnings = FALSE)

lock_path <- file.path(OUT_DIR, ".t6_part1.lock")
if (file.exists(lock_path)) {
  cat("[SKIP] Another t6_01_model1_model2.R process holds lock; exiting cleanly.\n")
  quit(save = "no", status = 0)
}
writeLines(as.character(Sys.getpid()), lock_path)
on.exit(unlink(lock_path), add = TRUE)

cat(sprintf("[%s] Loading %s ...\n", format(Sys.time(), "%H:%M:%S"), DATA_PATH))
keep_cols <- c(
  "first_fix", "salience_z", "clutter_z", "slice", "type", "reading_rank",
  "size_log", "x", "y", "font_z", "dist_to_start", "is_start_element",
  "ui_type", "slice_eff_duration", "participant", "image", "element_uid",
  "deep_sal_z", "delta_c_abs_z", "delta_h_z"
)
df <- as.data.frame(read_parquet(DATA_PATH, col_select = all_of(keep_cols)))
cat(sprintf("Loaded %d rows, %d cols\n", nrow(df), ncol(df))); flush.console()

# 严格按 PREREGISTRATION.md §2.2 & §3.1 设置因子水平与编码
prepare_factors <- function(d) {
  d$slice <- factor(d$slice, levels = c("S1", "S2", "S3", "S4"))
  contrasts(d$slice) <- contr.sum(4)
  colnames(contrasts(d$slice)) <- c("S1", "S2", "S3")

  if ("ui_type" %in% names(d) && length(unique(d$ui_type)) == 4) {
    d$ui_type <- factor(d$ui_type, levels = c("desktop", "mobile", "poster", "web"))
    contrasts(d$ui_type) <- contr.sum(4)
    colnames(contrasts(d$ui_type)) <- c("desktop", "mobile", "poster")
  } else if ("ui_type" %in% names(d)) {
    d$ui_type <- factor(d$ui_type)
  }

  if ("type" %in% names(d)) {
    lvls <- intersect(c("non_text", "text", "face"), unique(as.character(d$type)))
    d$type <- factor(d$type, levels = lvls)
  }
  d$participant <- factor(d$participant)
  d$image <- factor(d$image)
  d$element_uid <- factor(d$element_uid)
  d$log_dur <- log(as.numeric(d$slice_eff_duration))
  d
}

df <- prepare_factors(df)

# 精确单行/组合线性对比计算工具（支持 95% CI 与 90% CI）
lin_contrast <- function(beta, V, L, label) {
  est <- as.numeric(sum(L * beta))
  se <- sqrt(as.numeric(t(L) %*% V %*% L))
  z <- est / se
  p <- 2 * pnorm(-abs(z))
  list(
    term = label,
    estimate = est,
    se = se,
    z = z,
    p_value = p,
    ci95_low = est - qnorm(0.975) * se,
    ci95_high = est + qnorm(0.975) * se,
    ci90_low = est - qnorm(0.95) * se,
    ci90_high = est + qnorm(0.95) * se
  )
}

# 找到两个交互项名（兼容 a:b 与 b:a 顺序）
find_coef_idx <- function(nms, parts) {
  target <- sort(parts)
  for (i in seq_along(nms)) {
    p_i <- sort(strsplit(nms[i], ":", fixed = TRUE)[[1]])
    if (length(p_i) == length(target) && all(p_i == target)) return(i)
  }
  NA_integer_
}

build_slice_contrast_rows <- function(nms, base_parts) {
  # contr.sum(4) 下 S1=(+1,0,0), S2=(0,+1,0), S3=(0,0,+1), S4=(-1,-1,-1)
  idx_base <- find_coef_idx(nms, base_parts)
  idx_s1 <- find_coef_idx(nms, c(base_parts, "sliceS1"))
  idx_s2 <- find_coef_idx(nms, c(base_parts, "sliceS2"))
  idx_s3 <- find_coef_idx(nms, c(base_parts, "sliceS3"))
  stopifnot(!is.na(idx_base), !is.na(idx_s1), !is.na(idx_s2), !is.na(idx_s3))

  M <- matrix(0, nrow = 4, ncol = length(nms))
  rownames(M) <- c("S1", "S2", "S3", "S4")
  M[, idx_base] <- 1
  M[1, idx_s1] <- 1
  M[2, idx_s2] <- 1
  M[3, idx_s3] <- 1
  M[4, c(idx_s1, idx_s2, idx_s3)] <- -1
  M
}

extract_glmmtmb_diagnostics <- function(fit) {
  pd_hess <- isTRUE(fit$sdr$pdHess)
  grads <- fit$sdr$gradient.fixed
  max_grad <- if (is.null(grads) || length(grads) == 0) Inf else max(abs(grads))
  fe <- fixef(fit)$cond
  V <- as.matrix(vcov(fit)$cond)
  se_ok <- all(is.finite(sqrt(diag(V))))
  conv_code <- if (!is.null(fit$fit$convergence)) as.integer(fit$fit$convergence) else NA_integer_

  # 提取各随机效应方差
  vc <- VarCorr(fit)$cond
  re_vars <- list()
  for (grp_nm in names(vc)) {
    mat <- as.matrix(vc[[grp_nm]])
    v_diag <- diag(mat)
    names(v_diag) <- colnames(mat)
    re_vars[[grp_nm]] <- as.list(v_diag)
  }
  list(
    # 严格按 PREREGISTRATION.md §3.1：pdHess = TRUE 且最大绝对梯度 < 0.001（并记录 nlminb 收敛码）
    converged_strict = isTRUE(pd_hess && is.finite(max_grad) && max_grad < 0.001 && se_ok),
    pdHess = pd_hess,
    max_abs_grad = max_grad,
    convergence_code = conv_code,
    se_all_finite = se_ok,
    logLik = as.numeric(logLik(fit)),
    AIC = as.numeric(AIC(fit)),
    BIC = as.numeric(BIC(fit)),
    nobs = as.integer(nobs(fit)),
    random_effect_variances = re_vars
  )
}

extract_fixed_table <- function(beta, V) {
  se <- sqrt(diag(V))
  z <- beta / se
  p <- 2 * pnorm(-abs(z))
  data.frame(
    term = names(beta),
    estimate = as.numeric(beta),
    se = as.numeric(se),
    z = as.numeric(z),
    p_value = as.numeric(p),
    ci95_low = as.numeric(beta - qnorm(0.975) * se),
    ci95_high = as.numeric(beta + qnorm(0.975) * se),
    ci90_low = as.numeric(beta - qnorm(0.95) * se),
    ci90_high = as.numeric(beta + qnorm(0.95) * se),
    stringsAsFactors = FALSE
  )
}

# ==============================================================================
# 1. Model 1 预注册随机效应降阶拟合（§3.1）
# ==============================================================================
m1_fixed_str <- paste(
  "first_fix ~ salience_z * clutter_z * slice",
  "+ (type + reading_rank) * slice",
  "+ size_log + x + y + font_z",
  "+ splines::ns(dist_to_start, df = 3) * slice + is_start_element",
  "+ ui_type + offset(log_dur)"
)

re_steps <- list(
  list(
    step = 0L,
    name = "full_prereg",
    re_str = "diag(1 + salience_z + clutter_z + salience_z:clutter_z | participant) + diag(1 + salience_z | image) + (1 | element_uid)",
    theta_init = c(-2.0, -2.5, -2.5, -2.5, -1.2, -1.5, -0.25)
  ),
  list(
    step = 1L,
    name = "drop_participant_interaction_slope",
    re_str = "diag(1 + salience_z + clutter_z | participant) + diag(1 + salience_z | image) + (1 | element_uid)",
    theta_init = c(-2.0, -2.5, -2.5, -1.2, -1.5, -0.25)
  ),
  list(
    step = 2L,
    name = "floor_prereg_drop_participant_clutter_slope",
    re_str = "diag(1 + salience_z | participant) + diag(1 + salience_z | image) + (1 | element_uid)",
    theta_init = c(-2.0, -2.5, -1.2, -1.5, -0.25)
  )
)

# 极速 GLM 热启动（仅加速收敛、不改变精确 Laplace 极大似然目标函数）
glm_warm_beta <- function(fixed_str, dat) {
  t0 <- proc.time()[["elapsed"]]
  g <- glm(as.formula(fixed_str), data = dat, family = binomial(link = "cloglog"))
  b <- unname(coef(g))
  b[!is.finite(b)] <- 0.0
  cat(sprintf("  GLM warm-start ready (%d params) in %.1fs\n", length(b), proc.time()[["elapsed"]] - t0))
  flush.console()
  b
}

# 标准 nlminb + 1–3 步精确梯度阻尼 Newton 精调（解决大样本 f~4.6e5 下 nlminb 双精度线搜索
# 停在 max|g|~0.01 的数值下限问题；严格优化同一个 glmmTMB 拉普拉斯边际似然函数）
nlminb_newton_polish <- function(start, objective, gradient, hessian = NULL,
                                 control = list(), lower = -Inf, upper = Inf) {
  res <- nlminb(
    start = start, objective = objective, gradient = gradient,
    hessian = hessian, control = control, lower = lower, upper = upper
  )
  par <- res$par
  g <- as.numeric(gradient(par))
  max_g <- if (length(g) > 0 && all(is.finite(g))) max(abs(g)) else Inf
  cat(sprintf("  [polish] post-nlminb max|g|=%.3e, obj=%.6f, conv=%d\n",
              max_g, res$objective, res$convergence))
  flush.console()
  if (is.finite(max_g) && max_g >= 5e-4 && max_g < 10.0) {
    cat(sprintf("  [polish] computing exact Hessian via optimHess (%d params)...\n", length(par)))
    flush.console()
    t_h <- proc.time()[["elapsed"]]
    H <- tryCatch(optimHess(par, objective, gradient), error = function(e) NULL)
    cat(sprintf("  [polish] optimHess finished in %.1fs (ok=%s)\n",
                proc.time()[["elapsed"]] - t_h, !is.null(H) && all(is.finite(H))))
    flush.console()
    if (!is.null(H) && all(is.finite(H))) {
      H <- 0.5 * (H + t(H))
      for (step_i in 1:3) {
        delta <- tryCatch(solve(H, g), error = function(e) NULL)
        if (is.null(delta) || any(!is.finite(delta))) break
        improved <- FALSE
        for (alpha in c(1.0, 0.5, 0.25, 0.1)) {
          cand <- par - alpha * delta
          if (any(cand < lower) || any(cand > upper)) next
          g_cand <- tryCatch(as.numeric(gradient(cand)), error = function(e) rep(Inf, length(g)))
          mg_cand <- if (all(is.finite(g_cand))) max(abs(g_cand)) else Inf
          if (is.finite(mg_cand) && mg_cand < max_g) {
            par <- cand
            g <- g_cand
            max_g <- mg_cand
            res$par <- par
            res$objective <- as.numeric(objective(par))
            improved <- TRUE
            cat(sprintf("  [polish] newton step %d (alpha=%.2f): max|g|=%.3e, obj=%.6f\n",
                        step_i, alpha, max_g, res$objective))
            flush.console()
            break
          }
        }
        if (!improved || max_g < 1e-4) break
      }
      if (max_g < 1e-3) res$convergence <- 0L
    }
  }
  res
}

m1_rds <- file.path(OUT_DIR, "model1_glmmtmb.rds")
m1_log_json <- file.path(OUT_DIR, "model1_reduction_log.json")
m1_ame_ckpt <- file.path(OUT_DIR, "ckpt_model1_ame.rds")
reduction_log <- list()
m1_fit <- NULL
m1_selected_step <- NULL
theta_m1_converged <- NULL

if (file.exists(m1_ame_ckpt) && file.exists(m1_log_json)) {
  cat("[SKIP] Loading cached Model 1 + AME checkpoint (avoiding 45GB RDS reload)...\n")
  m1_bundle <- readRDS(m1_ame_ckpt)
  reduction_log <- fromJSON(m1_log_json, simplifyVector = FALSE)
  m1_selected_step <- m1_bundle$m1_selected_step
  beta1 <- m1_bundle$beta1
  V1 <- m1_bundle$V1
  nms1 <- names(beta1)
  theta_m1_converged <- m1_bundle$theta_m1_converged
  c1_c7 <- m1_bundle$c1_c7
  slice_effects <- m1_bundle$slice_effects
  interaction_linear_trend <- m1_bundle$interaction_linear_trend
  reading_linear_trend <- m1_bundle$reading_linear_trend
  ame_analytic <- m1_bundle$ame_analytic
  ame_me_res <- m1_bundle$ame_me_res
} else {
if (file.exists(m1_rds) && file.exists(m1_log_json)) {
  cat("[SKIP] Loading cached Model 1 RDS...\n")
  m1_fit <- readRDS(m1_rds)
  reduction_log <- fromJSON(m1_log_json, simplifyVector = FALSE)
  m1_selected_step <- reduction_log[[length(reduction_log)]]$name
  theta_m1_converged <- unname(m1_fit$fit$par[names(m1_fit$fit$par) == "theta"])
} else {
  beta_warm_m1 <- NULL
  theta_warm_override <- NULL
  if (nzchar(WARM_PAR_JSON) && file.exists(WARM_PAR_JSON)) {
    wp <- fromJSON(WARM_PAR_JSON, simplifyVector = TRUE)
    beta_warm_m1 <- as.numeric(wp$beta)
    theta_warm_override <- as.numeric(wp$theta)
    cat(sprintf("  Loaded external warm-start par (%d beta, %d theta) from %s\n",
                length(beta_warm_m1), length(theta_warm_override), WARM_PAR_JSON))
    flush.console()
  } else {
    beta_warm_m1 <- glm_warm_beta(m1_fixed_str, df)
  }
  ctrl <- glmmTMBControl(
    parallel = N_THREADS,
    optimizer = nlminb_newton_polish,
    optCtrl = list(trace = 10, rel.tol = 1e-10, iter.max = 500, eval.max = 1000)
  )
  prev_theta <- NULL
  for (st in re_steps) {
    fml <- as.formula(paste(m1_fixed_str, "+", st$re_str))
    th_start <- st$theta_init
    if (st$step == 0L && !is.null(theta_warm_override) && length(theta_warm_override) == length(th_start)) {
      th_start <- theta_warm_override
    } else if (!is.null(prev_theta)) {
      if (st$step == 1L && length(prev_theta) == 7L) th_start <- prev_theta[c(1, 2, 3, 5, 6, 7)]
      if (st$step == 2L && length(prev_theta) == 6L) th_start <- prev_theta[c(1, 2, 4, 5, 6)]
      if (st$step == 2L && length(prev_theta) == 7L) th_start <- prev_theta[c(1, 2, 5, 6, 7)]
    }
    cat(sprintf("[%s] Fitting Model 1 step %d (%s) with %d threads...\n",
                format(Sys.time(), "%H:%M:%S"), st$step, st$name, N_THREADS))
    flush.console()
    t0 <- proc.time()[["elapsed"]]
    fit_try <- tryCatch(
      glmmTMB(
        fml,
        data = df,
        family = binomial(link = "cloglog"),
        start = list(beta = beta_warm_m1, theta = th_start),
        control = ctrl
      ),
      error = function(e) e
    )
    elapsed <- proc.time()[["elapsed"]] - t0

    if (inherits(fit_try, "error")) {
      entry <- list(
        step = st$step,
        name = st$name,
        re_str = st$re_str,
        elapsed_sec = elapsed,
        error = conditionMessage(fit_try),
        converged_strict = FALSE
      )
      reduction_log[[length(reduction_log) + 1]] <- entry
      write_json(reduction_log, m1_log_json, auto_unbox = TRUE, pretty = TRUE, digits = 8)
      cat(sprintf("  ERROR in %.1fs: %s\n", elapsed, conditionMessage(fit_try))); flush.console()
      rm(fit_try); gc(verbose = FALSE)
      next
    }

    diag_info <- extract_glmmtmb_diagnostics(fit_try)
    # 无论是否达严格门槛，立刻缓存当前步参数用于下一步热启动并即时释放 45GB 内存
    par_b <- unname(fixef(fit_try)$cond)
    par_t <- unname(fit_try$fit$par[names(fit_try$fit$par) == "theta"])
    if (all(is.finite(par_b))) beta_warm_m1 <- par_b
    if (all(is.finite(par_t))) prev_theta <- par_t
    write_json(
      list(step = st$step, name = st$name, beta = par_b, theta = par_t),
      file.path(OUT_DIR, sprintf("model1_step%d_par.json", st$step)),
      auto_unbox = TRUE, pretty = TRUE, digits = 10
    )

    near_zero <- character(0)
    for (g_nm in names(diag_info$random_effect_variances)) {
      vv <- diag_info$random_effect_variances[[g_nm]]
      for (t_nm in names(vv)) {
        if (t_nm != "(Intercept)" && is.finite(vv[[t_nm]]) && vv[[t_nm]] < 1e-6) {
          near_zero <- c(near_zero, paste0(g_nm, ":", t_nm))
        }
      }
    }
    entry <- c(
      list(
        step = st$step,
        name = st$name,
        re_str = st$re_str,
        elapsed_sec = round(elapsed, 1),
        near_zero_slopes = near_zero
      ),
      diag_info
    )
    reduction_log[[length(reduction_log) + 1]] <- entry
    write_json(reduction_log, m1_log_json, auto_unbox = TRUE, pretty = TRUE, digits = 8)
    cat(sprintf("  Finished step %d in %.1fs | pdHess=%s | max_grad=%.6g | conv=%s | strict=%s | near_zero=%s\n",
                st$step, elapsed, diag_info$pdHess, diag_info$max_abs_grad, diag_info$convergence_code,
                diag_info$converged_strict, paste(near_zero, collapse = ",")))
    flush.console()

    if (isTRUE(diag_info$converged_strict)) {
      m1_fit <- fit_try
      m1_selected_step <- st$name
      theta_m1_converged <- par_t
      break
    } else {
      # 关键：进入下一步降阶前立刻释放当前 45GB glmmTMB 对象防止双倍常驻 OOM
      rm(fit_try); gc(verbose = FALSE)
    }
  }

  write_json(reduction_log, m1_log_json, auto_unbox = TRUE, pretty = TRUE, digits = 8)
  if (is.null(m1_fit)) {
    stop("Model 1 reached floor structure without strict convergence; inspect reduction_log and enable §3.1 per-slice fallback.")
  }
  saveRDS(m1_fit, m1_rds)
  # 释放拟合期约 45GB 的 C++ AD tape，重新加载轻量 RDS 对象（~4.8GB）以避免后续 predict 叠加 OOM
  rm(m1_fit); gc(verbose = FALSE)
  m1_fit <- readRDS(m1_rds)
}

# ==============================================================================
# 2. 提取 Model 1 固定效应、C1–C7 检验量、各时间片简单斜率与阅读顺序描述
# ==============================================================================
beta1 <- fixef(m1_fit)$cond
V1 <- as.matrix(vcov(m1_fit)$cond)
nms1 <- names(beta1)

fe1_df <- extract_fixed_table(beta1, V1)
write.csv(fe1_df, file.path(REPORTS_DIR, "T6_model1_fixed_effects.csv"), row.names = FALSE)

# 构造精确对比：C1..C7
make_unit <- function(term_parts) {
  idx <- find_coef_idx(nms1, term_parts)
  stopifnot(!is.na(idx))
  L <- rep(0, length(nms1))
  L[idx] <- 1
  L
}

M_sal <- build_slice_contrast_rows(nms1, c("salience_z"))
M_int <- build_slice_contrast_rows(nms1, c("salience_z", "clutter_z"))
M_txt <- build_slice_contrast_rows(nms1, c("typetext"))
M_face <- build_slice_contrast_rows(nms1, c("typeface"))
M_read <- build_slice_contrast_rows(nms1, c("reading_rank"))
w_lin <- c(-3, -1, 1, 3)

c1_c7 <- list(
  C1 = lin_contrast(beta1, V1, make_unit(c("x")), "C1_H1_x_left_bias"),
  C2 = lin_contrast(beta1, V1, make_unit(c("y")), "C2_H1_y_top_bias"),
  C3 = lin_contrast(beta1, V1, make_unit(c("typetext")), "C3_H1_text_vs_nontext"),
  C4 = lin_contrast(beta1, V1, make_unit(c("salience_z")), "C4_H2_salience_main"),
  C5 = lin_contrast(beta1, V1, make_unit(c("salience_z", "clutter_z")), "C5_H3_salience_x_clutter"),
  C6 = lin_contrast(beta1, V1, as.numeric(w_lin %*% M_sal), "C6_H4_salience_linear_trend"),
  C7 = lin_contrast(beta1, V1, as.numeric(w_lin %*% M_txt), "C7_H4_type_text_linear_trend")
)

slice_effects <- list()
for (s_i in 1:4) {
  sl <- c("S1", "S2", "S3", "S4")[s_i]
  slice_effects[[sl]] <- list(
    salience_z = lin_contrast(beta1, V1, M_sal[s_i, ], paste0("salience_", sl)),
    salience_x_clutter = lin_contrast(beta1, V1, M_int[s_i, ], paste0("sal_x_clut_", sl)),
    text_vs_nontext = lin_contrast(beta1, V1, M_txt[s_i, ], paste0("text_vs_nontext_", sl)),
    face_vs_nontext = lin_contrast(beta1, V1, M_face[s_i, ], paste0("face_vs_nontext_", sl)),
    reading_rank = lin_contrast(beta1, V1, M_read[s_i, ], paste0("reading_rank_", sl))
  )
}
interaction_linear_trend <- lin_contrast(beta1, V1, as.numeric(w_lin %*% M_int), "salience_x_clutter_linear_trend")
reading_linear_trend <- lin_contrast(beta1, V1, as.numeric(w_lin %*% M_read), "reading_rank_linear_trend_descriptive")

cat("\n=== Model 1 Core Confirmatory Estimates (C1-C7, raw p before C1-C9 Holm) ===\n")
for (k in names(c1_c7)) {
  r <- c1_c7[[k]]
  cat(sprintf("  %s (%s): est=%+.5f, SE=%.5f, z=%+.2f, p=%.3g, 95%%CI=[%+.5f, %+.5f], 90%%CI=[%+.5f, %+.5f]\n",
              k, r$term, r$estimate, r$se, r$z, r$p_value, r$ci95_low, r$ci95_high, r$ci90_low, r$ci90_high))
}

# ==============================================================================
# 3. 概率尺度每秒首次注视风险 AME（§3.3 第 2 条：marginaleffects + 全样本解析 Delta 法）
# ==============================================================================
cat(sprintf("[%s] Computing probability-scale per-second hazard AMEs...\n", format(Sys.time(), "%H:%M:%S")))

# 3a. 全量 359 万行精确解析 Delta-method AME（固定效应边际，slice_eff_duration = 1s，按 4 片等权平均）
# cloglog 1 秒风险：h1(eta0) = 1 - exp(-exp(eta0))
# dh1/dsal = exp(eta0 - exp(eta0)) * (d eta0 / d sal)
# 通过 model.frame(terms_cond, data = df) 严格保留训练期 ns(dist_to_start, df = 3) 的全部节点
terms_cond <- delete.response(terms(m1_fit, component = "cond"))
X_design <- model.matrix(terms_cond, data = model.frame(terms_cond, data = df))
stopifnot(identical(colnames(X_design), nms1))

# 校验设计矩阵与 glmmTMB::predict(re.form = NA) 在涵盖全部 4 类界面与 4 个时间片的样本上完全一致
# （合并原值与 clutter=-1/0/+1 一次性调用 predict，避免 glmmTMB 重复构建 TMB 对象）
set.seed(42)
chk_idx <- unlist(lapply(split(seq_len(nrow(df)), interaction(df$slice, df$ui_type)), function(ix) {
  sample(ix, min(length(ix), 25L))
}))
df_chk_base <- df[chk_idx, , drop = FALSE]
df_chk_base$log_dur <- 0.0
df_chk_stack <- rbind(
  df_chk_base,
  transform(df_chk_base, clutter_z = -1),
  transform(df_chk_base, clutter_z = 0),
  transform(df_chk_base, clutter_z = 1)
)
eta_pred_stack <- as.numeric(predict(m1_fit, newdata = df_chk_stack, type = "link", re.form = NA))
n_chk <- nrow(df_chk_base)
eta_pred0 <- eta_pred_stack[seq_len(n_chk)]
eta_pred_by_c <- list(
  "-1" = eta_pred_stack[(n_chk + 1):(2 * n_chk)],
  "0"  = eta_pred_stack[(2 * n_chk + 1):(3 * n_chk)],
  "1"  = eta_pred_stack[(3 * n_chk + 1):(4 * n_chk)]
)
eta_mat0 <- as.numeric(X_design[chk_idx, , drop = FALSE] %*% beta1)
max_err0 <- max(abs(eta_pred0 - eta_mat0))
cat(sprintf("  AME design-matrix verification max |eta_pred - X*beta| = %.3e\n", max_err0))
flush.console()
stopifnot(max_err0 < 1e-6)

# 预先解析每个含 clutter_z 列的替换映射（线性项直接替换，避免重复复制 359 万行数据框）
clut_col_idx <- grep("clutter_z", nms1, fixed = TRUE)
clut_base_mult <- vector("list", length(clut_col_idx))
for (k in seq_along(clut_col_idx)) {
  j <- clut_col_idx[k]
  parts <- setdiff(strsplit(nms1[j], ":", fixed = TRUE)[[1]], "clutter_z")
  if (length(parts) == 0) {
    clut_base_mult[[k]] <- rep(1.0, nrow(df))
  } else {
    mult <- rep(1.0, nrow(df))
    for (p_nm in parts) {
      stopifnot(p_nm %in% nms1)
      mult <- mult * X_design[, p_nm]
    }
    clut_base_mult[[k]] <- mult
  }
}

compute_analytic_ame_grid <- function(clut_vals = c(-1, 0, 1)) {
  out_list <- list()
  grad_by_clut <- list()
  est_by_clut <- numeric(length(clut_vals))
  names(est_by_clut) <- as.character(clut_vals)

  base_slice <- as.character(df$slice)
  slice_idx_list <- lapply(c("S1", "S2", "S3", "S4"), function(s) which(base_slice == s))
  names(slice_idx_list) <- c("S1", "S2", "S3", "S4")

  X_c <- X_design
  for (ci in seq_along(clut_vals)) {
    c_val <- clut_vals[ci]
    for (k in seq_along(clut_col_idx)) {
      X_c[, clut_col_idx[k]] <- c_val * clut_base_mult[[k]]
    }
    # 校验替换后的 X_c 与 predict(clutter_z = c_val) 完全一致
    eta_pred_c <- eta_pred_by_c[[as.character(c_val)]]
    eta_mat_c <- as.numeric(X_c[chk_idx, , drop = FALSE] %*% beta1)
    max_err_c <- max(abs(eta_pred_c - eta_mat_c))
    stopifnot(max_err_c < 1e-6)

    eta0 <- as.numeric(X_c %*% beta1)
    eta0_clip <- pmin(pmax(eta0, -30), 10)
    exp_eta <- exp(eta0_clip)
    w_d1 <- exp(eta0_clip - exp_eta)          # dh1 / d(eta0)
    w_d2 <- w_d1 * (1.0 - exp_eta)            # d^2 h1 / d(eta0)^2

    slice_ames <- list()
    avg_est <- 0.0
    avg_grad <- rep(0.0, length(beta1))

    for (s_i in 1:4) {
      sl <- c("S1", "S2", "S3", "S4")[s_i]
      idx_s <- slice_idx_list[[sl]]
      L_sal_c <- M_sal[s_i, ] + c_val * M_int[s_i, ]
      slope_eta <- as.numeric(sum(L_sal_c * beta1))
      ame_vec <- w_d1[idx_s] * slope_eta
      est_s <- mean(ame_vec)
      g_s <- mean(w_d1[idx_s]) * L_sal_c +
        slope_eta * as.numeric(crossprod(w_d2[idx_s], X_c[idx_s, , drop = FALSE]) / length(idx_s))
      se_s <- sqrt(as.numeric(t(g_s) %*% V1 %*% g_s))
      slice_ames[[sl]] <- list(
        clutter_z = c_val,
        slice = sl,
        ame_per_sec = est_s,
        se = se_s,
        ci95_low = est_s - qnorm(0.975) * se_s,
        ci95_high = est_s + qnorm(0.975) * se_s
      )
      avg_est <- avg_est + est_s / 4.0
      avg_grad <- avg_grad + g_s / 4.0
    }
    avg_se <- sqrt(as.numeric(t(avg_grad) %*% V1 %*% avg_grad))
    est_by_clut[ci] <- avg_est
    grad_by_clut[[as.character(c_val)]] <- avg_grad
    out_list[[as.character(c_val)]] <- list(
      clutter_z = c_val,
      ame_per_sec_slice_avg = avg_est,
      se = avg_se,
      ci95_low = avg_est - qnorm(0.975) * avg_se,
      ci95_high = avg_est + qnorm(0.975) * avg_se,
      by_slice = slice_ames
    )
  }
  rm(X_c); gc(verbose = FALSE)

  # 计算核心交互差：AME(clutter = +1) - AME(clutter = -1)
  diff_est <- est_by_clut[["1"]] - est_by_clut[["-1"]]
  diff_grad <- grad_by_clut[["1"]] - grad_by_clut[["-1"]]
  diff_se <- sqrt(as.numeric(t(diff_grad) %*% V1 %*% diff_grad))
  diff_z <- diff_est / diff_se
  diff_p <- 2 * pnorm(-abs(diff_z))

  list(
    method = "full_sample_analytic_delta_re_na_1sec_hazard",
    n_rows = nrow(df),
    design_matrix_max_err = max_err0,
    by_clutter = out_list,
    diff_plus1_minus_minus1 = list(
      estimate = diff_est,
      se = diff_se,
      z = diff_z,
      p_value = diff_p,
      ci95_low = diff_est - qnorm(0.975) * diff_se,
      ci95_high = diff_est + qnorm(0.975) * diff_se
    )
  )
}

ame_analytic <- compute_analytic_ame_grid(c(-1, 0, 1))
rm(X_design, clut_base_mult); gc(verbose = FALSE)

# 3b. 同时用 marginaleffects::avg_slopes 在 40,000 分层代表样本上独立交叉核对（log_dur = 0 即 1s 风险）
# 合并 clutter=-1/+1 网格并设 vcov=FALSE（标准误已由上方全量 359 万行精确解析 Delta 法给出），
# 仅触发 2 次 predict.glmmTMB 调用（~6 分钟）即可独立复核全部 8 个 (clutter × slice) 点估计
set.seed(42)
sub_idx <- unlist(lapply(split(seq_len(nrow(df)), interaction(df$slice, df$ui_type)), function(ix) {
  sample(ix, min(length(ix), 2500L))
}))
df_me <- df[sub_idx, , drop = FALSE]
df_me$log_dur <- 0.0  # 1 秒风险尺度

ame_me_res <- tryCatch({
  grid_both <- rbind(
    transform(df_me, clutter_z = -1),
    transform(df_me, clutter_z = 1)
  )
  s_both <- avg_slopes(
    m1_fit,
    variables = "salience_z",
    newdata = grid_both,
    by = c("clutter_z", "slice"),
    re.form = NA,
    vcov = FALSE
  )
  s_df <- as.data.frame(s_both[, c("clutter_z", "slice", "estimate")])
  s_m1 <- s_df[s_df$clutter_z == -1, c("slice", "estimate"), drop = FALSE]
  s_p1 <- s_df[s_df$clutter_z == 1, c("slice", "estimate"), drop = FALSE]
  est_m1_avg <- mean(s_m1$estimate)
  est_p1_avg <- mean(s_p1$estimate)
  list(
    status = "ok",
    n_stratified_sample = nrow(df_me),
    clutter_minus1_by_slice = s_m1,
    clutter_plus1_by_slice = s_p1,
    ame_clutter_minus1_avg = est_m1_avg,
    ame_clutter_plus1_avg = est_p1_avg,
    diff_plus1_minus_minus1 = est_p1_avg - est_m1_avg
  )
}, error = function(e) {
  list(status = "error", message = conditionMessage(e))
})

cat(sprintf("  Analytic AME diff (clut +1 vs -1): %+.6f (SE=%.6f, p=%.3g)\n",
            ame_analytic$diff_plus1_minus_minus1$estimate,
            ame_analytic$diff_plus1_minus_minus1$se,
            ame_analytic$diff_plus1_minus_minus1$p_value))
if (identical(ame_me_res$status, "ok")) {
  cat(sprintf("  marginaleffects avg_slopes diff (+1 vs -1): %+.6f\n",
              ame_me_res$diff_plus1_minus_minus1))
}

# 导出 AME 绘图数据 CSV（4 时间片 × 3 拥挤水平）
ame_plot_rows <- list()
for (c_str in c("-1", "0", "1")) {
  for (sl in c("S1", "S2", "S3", "S4")) {
    ame_plot_rows[[length(ame_plot_rows) + 1]] <- as.data.frame(
      ame_analytic$by_clutter[[c_str]]$by_slice[[sl]]
    )
  }
}
write.csv(do.call(rbind, ame_plot_rows), file.path(REPORTS_DIR, "T6_model1_ame_by_slice_clutter.csv"), row.names = FALSE)

# 持久化 Model 1 + AME 轻量断点，并立刻释放 45GB m1_fit 内存再拟合 Model 2
saveRDS(
  list(
    m1_selected_step = m1_selected_step,
    beta1 = beta1,
    V1 = V1,
    theta_m1_converged = theta_m1_converged,
    c1_c7 = c1_c7,
    slice_effects = slice_effects,
    interaction_linear_trend = interaction_linear_trend,
    reading_linear_trend = reading_linear_trend,
    ame_analytic = ame_analytic,
    ame_me_res = ame_me_res
  ),
  m1_ame_ckpt
)
rm(m1_fit); gc(verbose = FALSE)
}

# ==============================================================================
# 4. Model 2（§3.4 增量效度：Model 1 + deep_sal_z * slice）
# ==============================================================================
m2_ckpt <- file.path(OUT_DIR, "ckpt_model2.rds")
sel_idx <- which(sapply(re_steps, function(x) x$name == m1_selected_step))
sel_re_str <- re_steps[[sel_idx]]$re_str
m2_fixed_str <- paste(m1_fixed_str, "+ deep_sal_z * slice")
m2_fml <- as.formula(paste(m2_fixed_str, "+", sel_re_str))

if (file.exists(m2_ckpt)) {
  cat("[SKIP] Loading cached Model 2 checkpoint...\n")
  m2_b <- readRDS(m2_ckpt)
  m2_diag <- m2_b$m2_diag
  m2_c4 <- m2_b$m2_c4
  m2_c5 <- m2_b$m2_c5
  m2_deep <- m2_b$m2_deep
} else {
  cat(sprintf("[%s] Fitting Model 2 (incremental validity with deep_sal_z * slice)...\n",
              format(Sys.time(), "%H:%M:%S")))
  flush.console()
  # 用 Model 1 已收敛的 beta1（共享项）+ GLM 初值（新增 deep_sal_z*slice 项）与 theta 热启动 Model 2
  # 仅加速优化收敛，严格优化同一个 glmmTMB 拉普拉斯极大似然目标函数
  g_m2 <- glm(as.formula(m2_fixed_str), data = df, family = binomial(link = "cloglog"))
  beta_warm_m2 <- coef(g_m2)
  beta_warm_m2[!is.finite(beta_warm_m2)] <- 0.0
  shared_nms <- intersect(names(beta_warm_m2), names(beta1))
  beta_warm_m2[shared_nms] <- beta1[shared_nms]
  beta_warm_m2 <- unname(beta_warm_m2)
  rm(g_m2); gc(verbose = FALSE)
  cat(sprintf("  Model 2 warm-start ready (%d params, %d inherited from Model 1)\n",
              length(beta_warm_m2), length(shared_nms)))
  flush.console()
  theta_warm_m2 <- theta_m1_converged
  if (is.null(theta_warm_m2) || length(theta_warm_m2) != length(re_steps[[sel_idx]]$theta_init)) {
    theta_warm_m2 <- re_steps[[sel_idx]]$theta_init
  }
  t0 <- proc.time()[["elapsed"]]
  m2_fit <- glmmTMB(
    m2_fml,
    data = df,
    family = binomial(link = "cloglog"),
    start = list(beta = beta_warm_m2, theta = theta_warm_m2),
    control = glmmTMBControl(parallel = N_THREADS, optimizer = nlminb_newton_polish, optCtrl = list(trace = 10, rel.tol = 1e-10, iter.max = 500, eval.max = 1000))
  )
  cat(sprintf("  Model 2 done in %.1fs\n", proc.time()[["elapsed"]] - t0)); flush.console()
  saveRDS(m2_fit, file.path(OUT_DIR, "model2_glmmtmb.rds"))
  m2_diag <- extract_glmmtmb_diagnostics(m2_fit)
  beta2 <- fixef(m2_fit)$cond
  V2 <- as.matrix(vcov(m2_fit)$cond)
  nms2 <- names(beta2)
  write.csv(extract_fixed_table(beta2, V2), file.path(REPORTS_DIR, "T6_model2_fixed_effects.csv"), row.names = FALSE)

  make_unit2 <- function(parts) {
    idx <- find_coef_idx(nms2, parts); stopifnot(!is.na(idx))
    L <- rep(0, length(nms2)); L[idx] <- 1; L
  }
  m2_c4 <- lin_contrast(beta2, V2, make_unit2(c("salience_z")), "M2_salience_main")
  m2_c5 <- lin_contrast(beta2, V2, make_unit2(c("salience_z", "clutter_z")), "M2_salience_x_clutter")
  m2_deep <- lin_contrast(beta2, V2, make_unit2(c("deep_sal_z")), "M2_deep_sal_main")
  saveRDS(list(m2_diag = m2_diag, m2_c4 = m2_c4, m2_c5 = m2_c5, m2_deep = m2_deep), m2_ckpt)
  # 立刻释放 45GB m2_fit 内存再跑 E1 与内生性
  rm(m2_fit); gc(verbose = FALSE)
}
cat(sprintf("  Model 2 C5 (sal x clut): %+.5f (SE=%.5f, p=%.3g) | deep_sal_z=%+.5f (p=%.3g) | pdHess=%s, max_grad=%.3e\n",
            m2_c5$estimate, m2_c5$se, m2_c5$p_value, m2_deep$estimate, m2_deep$p_value,
            m2_diag$pdHess, m2_diag$max_abs_grad))
flush.console()

# ==============================================================================
# 5. E1：按界面类型（desktop / mobile / poster / web）分别估计 H2 & H3（§3.7）
# ==============================================================================
e1_csv_path <- file.path(REPORTS_DIR, "T6_e1_by_ui_type.csv")
if (file.exists(e1_csv_path)) {
  cat("[SKIP] Loading cached E1 CSV...\n")
  e1_df <- read.csv(e1_csv_path, stringsAsFactors = FALSE)
} else {
  cat(sprintf("[%s] Running E1 (per ui_type GLMMs)...\n", format(Sys.time(), "%H:%M:%S")))
  e1_fixed_str <- paste(
    "first_fix ~ salience_z * clutter_z * slice",
    "+ (type + reading_rank) * slice",
    "+ size_log + x + y + font_z",
    "+ splines::ns(dist_to_start, df = 3) * slice + is_start_element",
    "+ offset(log_dur)"
  )
  e1_fml <- as.formula(paste(e1_fixed_str, "+ diag(1 + salience_z | participant) + diag(1 + salience_z | image) + (1 | element_uid)"))

  e1_rows <- list()
  for (ut in c("desktop", "mobile", "poster", "web")) {
    e1_u_ckpt <- file.path(OUT_DIR, sprintf("ckpt_e1_%s.rds", ut))
    if (file.exists(e1_u_ckpt)) {
      cat(sprintf("  [SKIP] Loading cached E1 %s...\n", ut))
      e1_rows[[ut]] <- readRDS(e1_u_ckpt)
      next
    }
    sub_d <- prepare_factors(df[df$ui_type == ut, , drop = FALSE])
    t0 <- proc.time()[["elapsed"]]
    bw_u <- glm_warm_beta(e1_fixed_str, sub_d)
    fit_u <- glmmTMB(
      e1_fml,
      data = sub_d,
      family = binomial(link = "cloglog"),
      start = list(beta = bw_u, theta = c(-2.5, -3.0, -1.1, -1.4, -0.2)),
      control = glmmTMBControl(parallel = min(4L, N_THREADS), optimizer = nlminb_newton_polish, optCtrl = list(trace = 20, rel.tol = 1e-10, iter.max = 500, eval.max = 1000))
    )
    bu <- fixef(fit_u)$cond
    Vu <- as.matrix(vcov(fit_u)$cond)
    nu <- names(bu)
    du <- extract_glmmtmb_diagnostics(fit_u)
    idx_sal <- find_coef_idx(nu, c("salience_z"))
    idx_int <- find_coef_idx(nu, c("salience_z", "clutter_z"))
    L_sal <- rep(0, length(nu)); L_sal[idx_sal] <- 1
    L_int <- rep(0, length(nu)); L_int[idx_int] <- 1
    r_sal <- lin_contrast(bu, Vu, L_sal, "salience_z")
    r_int <- lin_contrast(bu, Vu, L_int, "salience_z:clutter_z")
    e1_rows[[ut]] <- data.frame(
      ui_type = ut,
      n_rows = nrow(sub_d),
      n_images = length(unique(sub_d$image)),
      n_events = sum(sub_d$first_fix),
      pdHess = du$pdHess,
      max_grad = du$max_abs_grad,
      salience_est = r_sal$estimate,
      salience_se = r_sal$se,
      salience_p = r_sal$p_value,
      interaction_est = r_int$estimate,
      interaction_se = r_int$se,
      interaction_ci95_low = r_int$ci95_low,
      interaction_ci95_high = r_int$ci95_high,
      interaction_ci90_low = r_int$ci90_low,
      interaction_ci90_high = r_int$ci90_high,
      interaction_p = r_int$p_value,
      elapsed_sec = round(proc.time()[["elapsed"]] - t0, 1),
      stringsAsFactors = FALSE
    )
    saveRDS(e1_rows[[ut]], e1_u_ckpt)
    cat(sprintf("  E1 %-8s: sal=%+.4f, sal*clut=%+.4f [%+.4f, %+.4f], p=%.3g (pdHess=%s, grad=%.2e, %.1fs)\n",
                ut, r_sal$estimate, r_int$estimate, r_int$ci95_low, r_int$ci95_high,
                r_int$p_value, du$pdHess, du$max_abs_grad, proc.time()[["elapsed"]] - t0))
    flush.console()
    rm(fit_u, sub_d); gc(verbose = FALSE)
  }
  e1_df <- do.call(rbind, e1_rows)
  write.csv(e1_df, e1_csv_path, row.names = FALSE)
}

# ==============================================================================
# 6. 内生性检验（§3.7 & RESEARCH_PLAN §7.8）：同元素类型分层 + 纯色度/色相 ΔC*, ΔH*
# ==============================================================================
endo_csv_path <- file.path(REPORTS_DIR, "T6_endogeneity_checks.csv")
if (file.exists(endo_csv_path)) {
  cat("[SKIP] Loading cached Endogeneity CSV...\n")
  endo_df <- read.csv(endo_csv_path, stringsAsFactors = FALSE)
} else {
  cat(sprintf("[%s] Running endogeneity checks (within-type stratified + chroma/hue)...\n", format(Sys.time(), "%H:%M:%S")))
  endo_rows <- list()

  # 6a. 同元素类型分层：text only & non_text only
  for (tp in c("text", "non_text")) {
    ek_ckpt <- file.path(OUT_DIR, sprintf("ckpt_endo_strat_%s.rds", tp))
    if (file.exists(ek_ckpt)) {
      cat(sprintf("  [SKIP] Loading cached Endo strat %s...\n", tp))
      endo_rows[[paste0("strat_", tp)]] <- readRDS(ek_ckpt)
      next
    }
    sub_t <- prepare_factors(df[df$type == tp, , drop = FALSE])
    font_term <- if (tp == "text") "+ font_z" else ""
    fml_t_fixed <- paste(
      "first_fix ~ salience_z * clutter_z * slice",
      "+ reading_rank * slice + size_log + x + y", font_term,
      "+ splines::ns(dist_to_start, df = 3) * slice + is_start_element + ui_type + offset(log_dur)"
    )
    fml_t <- as.formula(paste(
      fml_t_fixed,
      "+ diag(1 + salience_z | participant) + diag(1 + salience_z | image) + (1 | element_uid)"
    ))
    t0 <- proc.time()[["elapsed"]]
    bw_t <- glm_warm_beta(fml_t_fixed, sub_t)
    fit_t <- glmmTMB(
      fml_t,
      data = sub_t,
      family = binomial(link = "cloglog"),
      start = list(beta = bw_t, theta = c(-2.5, -3.0, -1.1, -1.4, -0.2)),
      control = glmmTMBControl(parallel = N_THREADS, optimizer = nlminb_newton_polish, optCtrl = list(trace = 20, rel.tol = 1e-10, iter.max = 500, eval.max = 1000))
    )
    bt <- fixef(fit_t)$cond; Vt <- as.matrix(vcov(fit_t)$cond); nt <- names(bt)
    dt <- extract_glmmtmb_diagnostics(fit_t)
    Ls <- rep(0, length(nt)); Ls[find_coef_idx(nt, c("salience_z"))] <- 1
    Li <- rep(0, length(nt)); Li[find_coef_idx(nt, c("salience_z", "clutter_z"))] <- 1
    rs <- lin_contrast(bt, Vt, Ls, "salience_z")
    ri <- lin_contrast(bt, Vt, Li, "salience_z:clutter_z")
    endo_rows[[paste0("strat_", tp)]] <- data.frame(
      check = paste0("within_type_", tp),
      predictor = "salience_z",
      n_rows = nrow(sub_t),
      n_events = sum(sub_t$first_fix),
      pdHess = dt$pdHess,
      main_est = rs$estimate,
      main_se = rs$se,
      main_p = rs$p_value,
      inter_est = ri$estimate,
      inter_se = ri$se,
      inter_ci95_low = ri$ci95_low,
      inter_ci95_high = ri$ci95_high,
      inter_ci90_low = ri$ci90_low,
      inter_ci90_high = ri$ci90_high,
      inter_p = ri$p_value,
      stringsAsFactors = FALSE
    )
    saveRDS(endo_rows[[paste0("strat_", tp)]], ek_ckpt)
    cat(sprintf("  Endo within %-8s: main=%+.4f, inter=%+.4f [%+.4f, %+.4f], p=%.3g (grad=%.2e, %.1fs)\n",
                tp, rs$estimate, ri$estimate, ri$ci95_low, ri$ci95_high, ri$p_value, dt$max_abs_grad, proc.time()[["elapsed"]] - t0))
    flush.console()
    rm(fit_t, sub_t); gc(verbose = FALSE)
  }

  # 6b. 纯色度对比 ΔC* (delta_c_abs_z) 与纯色相对比 ΔH* (delta_h_z) × clutter_z
  for (ccol in c("delta_c_abs_z", "delta_h_z")) {
    ec_ckpt <- file.path(OUT_DIR, sprintf("ckpt_endo_%s.rds", ccol))
    if (file.exists(ec_ckpt)) {
      cat(sprintf("  [SKIP] Loading cached Endo %s...\n", ccol))
      endo_rows[[ccol]] <- readRDS(ec_ckpt)
      next
    }
    fml_c_fixed <- paste(
      "first_fix ~", ccol, "* clutter_z * slice",
      "+ (type + reading_rank) * slice + size_log + x + y + font_z",
      "+ splines::ns(dist_to_start, df = 3) * slice + is_start_element + ui_type + offset(log_dur)"
    )
    fml_c <- as.formula(paste(
      fml_c_fixed,
      "+ diag(1 +", ccol, "| participant) + diag(1 +", ccol, "| image) + (1 | element_uid)"
    ))
    t0 <- proc.time()[["elapsed"]]
    g_c <- glm(as.formula(fml_c_fixed), data = df, family = binomial(link = "cloglog"))
    bw_c <- coef(g_c)
    bw_c[!is.finite(bw_c)] <- 0.0
    shared_c <- intersect(names(bw_c), names(beta1))
    bw_c[shared_c] <- beta1[shared_c]
    bw_c <- unname(bw_c)
    rm(g_c); gc(verbose = FALSE)
    th_c <- if (!is.null(theta_m1_converged) && length(theta_m1_converged) == 7L) {
      theta_m1_converged[c(1, 2, 5, 6, 7)]
    } else {
      c(-2.5, -3.0, -1.1, -1.4, -0.2)
    }
    fit_c <- glmmTMB(
      fml_c,
      data = df,
      family = binomial(link = "cloglog"),
      start = list(beta = bw_c, theta = th_c),
      control = glmmTMBControl(parallel = N_THREADS, optimizer = nlminb_newton_polish, optCtrl = list(trace = 20, rel.tol = 1e-10, iter.max = 500, eval.max = 1000))
    )
    bc <- fixef(fit_c)$cond; Vc <- as.matrix(vcov(fit_c)$cond); nc <- names(bc)
    dc <- extract_glmmtmb_diagnostics(fit_c)
    Ls <- rep(0, length(nc)); Ls[find_coef_idx(nc, c(ccol))] <- 1
    Li <- rep(0, length(nc)); Li[find_coef_idx(nc, c(ccol, "clutter_z"))] <- 1
    rs <- lin_contrast(bc, Vc, Ls, ccol)
    ri <- lin_contrast(bc, Vc, Li, paste0(ccol, ":clutter_z"))
    endo_rows[[ccol]] <- data.frame(
      check = paste0("pure_color_", ccol),
      predictor = ccol,
      n_rows = nrow(df),
      n_events = sum(df$first_fix),
      pdHess = dc$pdHess,
      main_est = rs$estimate,
      main_se = rs$se,
      main_p = rs$p_value,
      inter_est = ri$estimate,
      inter_se = ri$se,
      inter_ci95_low = ri$ci95_low,
      inter_ci95_high = ri$ci95_high,
      inter_ci90_low = ri$ci90_low,
      inter_ci90_high = ri$ci90_high,
      inter_p = ri$p_value,
      stringsAsFactors = FALSE
    )
    saveRDS(endo_rows[[ccol]], ec_ckpt)
    cat(sprintf("  Endo %-14s: main=%+.4f, inter=%+.4f [%+.4f, %+.4f], p=%.3g (grad=%.2e, %.1fs)\n",
                ccol, rs$estimate, ri$estimate, ri$ci95_low, ri$ci95_high, ri$p_value, dc$max_abs_grad, proc.time()[["elapsed"]] - t0))
    flush.console()
    rm(fit_c); gc(verbose = FALSE)
  }
  endo_df <- do.call(rbind, endo_rows)
  write.csv(endo_df, endo_csv_path, row.names = FALSE)
}

# ==============================================================================
# 7. 先落盘不含 lme4 的 Part 1 汇总，再执行 lme4::glmer(bobyqa) 独立交叉核对（§3.1）
# ==============================================================================
write_part1_summary <- function(lme4_obj) {
  summary_out <- list(
    prereg_tag = "prereg-v1",
    model1_selected_step = m1_selected_step,
    model1_reduction_log = reduction_log,
    model1_c1_c7 = c1_c7,
    model1_slice_effects = slice_effects,
    model1_interaction_linear_trend = interaction_linear_trend,
    model1_reading_rank_linear_trend_descriptive = reading_linear_trend,
    model1_ame_analytic = ame_analytic,
    model1_ame_marginaleffects = ame_me_res,
    model1_lme4_crosscheck = lme4_obj,
    model2 = list(
      diagnostics = m2_diag,
      salience_main = m2_c4,
      salience_x_clutter = m2_c5,
      deep_sal_main = m2_deep
    ),
    e1_by_ui_type = e1_df,
    endogeneity = endo_df,
    r_session_info = capture.output(sessionInfo())
  )
  write_json(summary_out, file.path(OUT_DIR, "t6_r_part1_summary.json"), auto_unbox = TRUE, pretty = TRUE, digits = 8)
}

lme4_check <- list(status = if (RUN_LME4) "pending" else "skipped")
write_part1_summary(lme4_check)

if (RUN_LME4) {
  lme4_json <- file.path(OUT_DIR, "model1_lme4_check.json")
  if (file.exists(lme4_json)) {
    cat("[SKIP] Loading cached lme4 cross-check...\n")
    lme4_check <- fromJSON(lme4_json, simplifyVector = FALSE)
  } else {
    cat(sprintf("[%s] Fitting lme4::glmer(bobyqa) independent cross-check...\n", format(Sys.time(), "%H:%M:%S")))
    flush.console()
    lme4_re <- gsub("diag\\(([^|]+)\\|([^)]+)\\)", "(\\1 || \\2)", sel_re_str)
    lme4_fml <- as.formula(paste(m1_fixed_str, "+", lme4_re))
    t0 <- proc.time()[["elapsed"]]
    fit_l4 <- tryCatch(
      glmer(
        lme4_fml,
        data = df,
        family = binomial(link = "cloglog"),
        nAGQ = 1L,
        verbose = 1L,
        control = glmerControl(
          optimizer = "bobyqa",
          optCtrl = list(maxfun = 5e4),
          calc.derivs = FALSE
        )
      ),
      error = function(e) e
    )
    elapsed_l4 <- proc.time()[["elapsed"]] - t0
    if (inherits(fit_l4, "error")) {
      lme4_check <- list(status = "error", elapsed_sec = elapsed_l4, message = conditionMessage(fit_l4))
    } else {
      fe_l4 <- fixef(fit_l4)
      common <- intersect(names(beta1), names(fe_l4))
      max_diff <- max(abs(beta1[common] - fe_l4[common]))
      core_terms <- c("x", "y", "typetext", "salience_z", "clutter_z", "salience_z:clutter_z")
      core_cmp <- lapply(core_terms, function(tm) {
        idx1 <- find_coef_idx(names(beta1), strsplit(tm, ":")[[1]])
        idx4 <- find_coef_idx(names(fe_l4), strsplit(tm, ":")[[1]])
        list(
          term = tm,
          glmmTMB = as.numeric(beta1[idx1]),
          lme4 = as.numeric(fe_l4[idx4]),
          abs_diff = abs(as.numeric(beta1[idx1]) - as.numeric(fe_l4[idx4]))
        )
      })
      lme4_check <- list(
        status = "ok",
        elapsed_sec = round(elapsed_l4, 1),
        max_abs_diff_all_fixed = max_diff,
        core_comparison = core_cmp
      )
      cat(sprintf("  lme4 cross-check done in %.1fs | max_abs_diff=%.5f\n", elapsed_l4, max_diff))
    }
    write_json(lme4_check, lme4_json, auto_unbox = TRUE, pretty = TRUE, digits = 8)
  }
}

# 8. 导出最终完整结构化结果 JSON（供脚本 2 合并 C8-C9 做联合 Holm 校正）
write_part1_summary(lme4_check)
cat(sprintf("[%s] R Part 1 COMPLETED!\n", format(Sys.time(), "%H:%M:%S")))
