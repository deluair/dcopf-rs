#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle and benchmark for dcopf-rs.
#
# Uses ONLY pre-installed packages: base, stats, utils, Matrix, data.table.
# Zero install.packages() calls, zero jsonlite, zero external LP packages.
#
# Implements:
#   1. Sparse bus-susceptance assembly & factorization via Matrix (CHOLMOD/UMFPACK)
#   2. Exact PTDF matrix, iterative Tarjan multigraph bridge detection, N-1 LODF
#   3. Exact pure-R two-phase bounded-variable Revised Simplex LP solver
#      (Harris two-pass ratio test + Bland anti-cycling + full basis refactor)
#   4. Formulation B lazy-cut base-case & N-1 SC-DCOPF matching docs/MATH_SPEC.md
#   5. Exact LMP = Energy + Congestion decomposition & Hogan merchandising surplus
#   6. Hourly dispatch across parity.csv (168h) & scale.csv (8,760h) with
#      analytic, HC1, Newey-West Bartlett HAC, and CR1 cluster-robust OLS inference
#   7. Valid IEEE-754 full-precision JSON export to benchmarks/r_results.json

suppressPackageStartupMessages({
  library(Matrix)
  library(data.table)
})

# ---------------- CLI Argument Parsing (base R) ----------------

parse_args <- function(args) {
  opts <- list(
    parity_csv = "benchmarks/data/parity.csv",
    scale_csv = "benchmarks/data/scale.csv",
    output = "benchmarks/r_results.json",
    runs = 3L
  )
  i <- 1L
  n <- length(args)
  while (i <= n) {
    arg <- args[[i]]
    if (arg == "--parity-csv" && i < n) {
      opts$parity_csv <- args[[i + 1L]]
      i <- i + 2L
    } else if (arg == "--scale-csv" && i < n) {
      opts$scale_csv <- args[[i + 1L]]
      i <- i + 2L
    } else if (arg == "--output" && i < n) {
      opts$output <- args[[i + 1L]]
      i <- i + 2L
    } else if (arg == "--runs" && i < n) {
      opts$runs <- max(1L, as.integer(args[[i + 1L]]))
      i <- i + 2L
    } else {
      stop(sprintf("Unknown or incomplete argument: %s", arg), call. = FALSE)
    }
  }
  opts
}

# ---------------- Base R JSON Serializer (no jsonlite) ----------------

json_escape_string <- function(s) {
  s <- as.character(s)[[1L]]
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_num <- function(x) {
  if (length(x) != 1L || is.na(x) || !is.finite(x)) {
    return("null")
  }
  sprintf("%.17g", as.numeric(x))
}

json_int <- function(x) {
  if (length(x) != 1L || is.na(x) || !is.finite(x)) {
    return("null")
  }
  sprintf("%d", as.integer(round(as.numeric(x))))
}

json_bool <- function(x) {
  if (length(x) != 1L || is.na(x)) {
    return("null")
  }
  if (isTRUE(x)) "true" else "false"
}

json_num_vec <- function(v) {
  if (length(v) == 0L) return("[]")
  paste0("[", paste(vapply(v, json_num, character(1L)), collapse = ", "), "]")
}

json_bool_vec <- function(v) {
  if (length(v) == 0L) return("[]")
  paste0("[", paste(vapply(v, json_bool, character(1L)), collapse = ", "), "]")
}

json_num_mat <- function(mat) {
  nr <- nrow(mat)
  if (nr == 0L) return("[]")
  rows <- vapply(seq_len(nr), function(r) json_num_vec(as.numeric(mat[r, ])), character(1L))
  paste0("[", paste(rows, collapse = ", "), "]")
}

json_obj <- function(fields) {
  if (length(fields) == 0L) return("{}")
  nms <- names(fields)
  parts <- vapply(seq_along(fields), function(idx) {
    paste0(json_escape_string(nms[[idx]]), ": ", fields[[idx]])
  }, character(1L))
  paste0("{", paste(parts, collapse = ", "), "}")
}

# ---------------- Standard IEEE Test Networks ----------------

IEEE14 <- list(
  name = "IEEE 14-bus",
  base_mva = 100.0,
  slack_bus_id = 1L,
  bus_id = c(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L, 13L, 14L),
  pd_mw = c(0.0, 21.7, 94.2, 47.8, 7.6, 11.2, 0.0, 0.0, 29.5, 9.0, 3.5, 6.1, 13.5, 14.9),
  branches = matrix(c(
    1, 2, 0.01938, 0.05917, 0.0, 0.0, 120.0, 138.0, 150.0,
    1, 5, 0.05403, 0.22304, 0.0, 0.0, 85.0, 98.0, 110.0,
    2, 3, 0.04699, 0.19797, 0.0, 0.0, 85.0, 98.0, 110.0,
    2, 4, 0.05811, 0.17632, 0.0, 0.0, 85.0, 98.0, 110.0,
    2, 5, 0.05695, 0.17388, 0.0, 0.0, 85.0, 98.0, 110.0,
    3, 4, 0.06701, 0.17103, 0.0, 0.0, 85.0, 98.0, 110.0,
    4, 5, 0.01335, 0.04211, 0.0, 0.0, 85.0, 98.0, 110.0,
    4, 7, 0.0, 0.20912, 0.978, 0.0, 65.0, 75.0, 85.0,
    4, 9, 0.0, 0.55618, 0.969, 0.0, 65.0, 75.0, 85.0,
    5, 6, 0.0, 0.25202, 0.932, 0.0, 65.0, 75.0, 85.0,
    6, 11, 0.09498, 0.1989, 0.0, 0.0, 50.0, 58.0, 65.0,
    6, 12, 0.12291, 0.25581, 0.0, 0.0, 50.0, 58.0, 65.0,
    6, 13, 0.06615, 0.13027, 0.0, 0.0, 50.0, 58.0, 65.0,
    7, 8, 0.0, 0.17615, 0.0, 0.0, 65.0, 75.0, 85.0,
    7, 9, 0.0, 0.11001, 0.0, 0.0, 65.0, 75.0, 85.0,
    9, 10, 0.03181, 0.0845, 0.0, 0.0, 50.0, 58.0, 65.0,
    9, 14, 0.12711, 0.27038, 0.0, 0.0, 50.0, 58.0, 65.0,
    10, 11, 0.08205, 0.19207, 0.0, 0.0, 50.0, 58.0, 65.0,
    12, 13, 0.22092, 0.19988, 0.0, 0.0, 50.0, 58.0, 65.0,
    13, 14, 0.17093, 0.34802, 0.0, 0.0, 50.0, 58.0, 65.0
  ), ncol = 9L, byrow = TRUE,
     dimnames = list(NULL, c("from_bus", "to_bus", "r_pu", "x_pu", "tap_ratio", "shift_deg", "rate_a", "rate_b", "rate_c"))),
  gen_bus_id = c(1L, 2L, 3L, 6L, 8L),
  gen_fuel = c("NG_CC", "COAL", "NG_CT", "NG_CT", "DFO"),
  gen_pmin = c(0.0, 0.0, 0.0, 0.0, 0.0),
  gen_pmax = c(332.4, 140.0, 100.0, 100.0, 100.0),
  gen_mc = c(20.0, 28.5, 38.0, 41.0, 44.5)
)

IEEE30 <- list(
  name = "IEEE 30-bus",
  base_mva = 100.0,
  slack_bus_id = 1L,
  bus_id = c(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L, 13L, 14L, 15L, 16L, 17L, 18L, 19L, 20L, 21L, 22L, 23L, 24L, 25L, 26L, 27L, 28L, 29L, 30L),
  pd_mw = c(0.0, 21.7, 2.4, 7.6, 0.0, 0.0, 22.8, 30.0, 0.0, 5.8, 0.0, 11.2, 0.0, 6.2, 8.2, 3.5, 9.0, 3.2, 9.5, 2.2, 17.5, 0.0, 3.2, 8.7, 0.0, 3.5, 0.0, 0.0, 2.4, 10.6),
  branches = matrix(c(
    1, 2, 0.02, 0.06, 0.0, 0.0, 130.0, 130.0, 130.0,
    1, 3, 0.05, 0.19, 0.0, 0.0, 130.0, 130.0, 130.0,
    2, 4, 0.06, 0.17, 0.0, 0.0, 65.0, 65.0, 65.0,
    3, 4, 0.01, 0.04, 0.0, 0.0, 130.0, 130.0, 130.0,
    2, 5, 0.05, 0.2, 0.0, 0.0, 130.0, 130.0, 130.0,
    2, 6, 0.06, 0.18, 0.0, 0.0, 65.0, 65.0, 65.0,
    4, 6, 0.01, 0.04, 0.0, 0.0, 90.0, 90.0, 90.0,
    5, 7, 0.05, 0.12, 0.0, 0.0, 70.0, 70.0, 70.0,
    6, 7, 0.03, 0.08, 0.0, 0.0, 130.0, 130.0, 130.0,
    6, 8, 0.01, 0.04, 0.0, 0.0, 32.0, 32.0, 32.0,
    6, 9, 0.0, 0.21, 0.0, 0.0, 65.0, 65.0, 65.0,
    6, 10, 0.0, 0.56, 0.0, 0.0, 32.0, 32.0, 32.0,
    9, 11, 0.0, 0.21, 0.0, 0.0, 65.0, 65.0, 65.0,
    9, 10, 0.0, 0.11, 0.0, 0.0, 65.0, 65.0, 65.0,
    4, 12, 0.0, 0.26, 0.0, 0.0, 65.0, 65.0, 65.0,
    12, 13, 0.0, 0.14, 0.0, 0.0, 65.0, 65.0, 65.0,
    12, 14, 0.12, 0.26, 0.0, 0.0, 32.0, 32.0, 32.0,
    12, 15, 0.07, 0.13, 0.0, 0.0, 32.0, 32.0, 32.0,
    12, 16, 0.09, 0.2, 0.0, 0.0, 32.0, 32.0, 32.0,
    14, 15, 0.22, 0.2, 0.0, 0.0, 16.0, 16.0, 16.0,
    16, 17, 0.08, 0.19, 0.0, 0.0, 16.0, 16.0, 16.0,
    15, 18, 0.11, 0.22, 0.0, 0.0, 16.0, 16.0, 16.0,
    18, 19, 0.06, 0.13, 0.0, 0.0, 16.0, 16.0, 16.0,
    19, 20, 0.03, 0.07, 0.0, 0.0, 32.0, 32.0, 32.0,
    10, 20, 0.09, 0.21, 0.0, 0.0, 32.0, 32.0, 32.0,
    10, 17, 0.03, 0.08, 0.0, 0.0, 32.0, 32.0, 32.0,
    10, 21, 0.03, 0.07, 0.0, 0.0, 32.0, 32.0, 32.0,
    10, 22, 0.07, 0.15, 0.0, 0.0, 32.0, 32.0, 32.0,
    21, 22, 0.01, 0.02, 0.0, 0.0, 32.0, 32.0, 32.0,
    15, 23, 0.1, 0.2, 0.0, 0.0, 16.0, 16.0, 16.0,
    22, 24, 0.12, 0.18, 0.0, 0.0, 16.0, 16.0, 16.0,
    23, 24, 0.13, 0.27, 0.0, 0.0, 16.0, 16.0, 16.0,
    24, 25, 0.19, 0.33, 0.0, 0.0, 16.0, 16.0, 16.0,
    25, 26, 0.25, 0.38, 0.0, 0.0, 16.0, 16.0, 16.0,
    25, 27, 0.11, 0.21, 0.0, 0.0, 16.0, 16.0, 16.0,
    28, 27, 0.0, 0.4, 0.0, 0.0, 65.0, 65.0, 65.0,
    27, 29, 0.22, 0.42, 0.0, 0.0, 16.0, 16.0, 16.0,
    27, 30, 0.32, 0.6, 0.0, 0.0, 16.0, 16.0, 16.0,
    29, 30, 0.24, 0.45, 0.0, 0.0, 16.0, 16.0, 16.0,
    8, 28, 0.06, 0.2, 0.0, 0.0, 32.0, 32.0, 32.0,
    6, 28, 0.02, 0.06, 0.0, 0.0, 32.0, 32.0, 32.0
  ), ncol = 9L, byrow = TRUE,
     dimnames = list(NULL, c("from_bus", "to_bus", "r_pu", "x_pu", "tap_ratio", "shift_deg", "rate_a", "rate_b", "rate_c"))),
  gen_bus_id = c(1L, 2L, 22L, 27L, 23L, 13L),
  gen_fuel = c("NG_CC", "COAL", "NG_CT", "NG_CC", "NG_CT", "DFO"),
  gen_pmin = c(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
  gen_pmax = c(80.0, 80.0, 50.0, 55.0, 30.0, 40.0),
  gen_mc = c(36.0, 31.5, 41.25, 37.087, 37.5, 40.0)
)

# ---------------- Tarjan Multigraph Bridge Detection ----------------

tarjan_multigraph_bridges <- function(num_buses, from_idx, to_idx) {
  num_branches <- length(from_idx)
  adj_v <- vector("list", num_buses)
  adj_e <- vector("list", num_buses)
  for (ell in seq_len(num_branches)) {
    u <- from_idx[[ell]]
    v <- to_idx[[ell]]
    adj_v[[u]] <- c(adj_v[[u]], v)
    adj_e[[u]] <- c(adj_e[[u]], ell)
    adj_v[[v]] <- c(adj_v[[v]], u)
    adj_e[[v]] <- c(adj_e[[v]], ell)
  }

  disc <- rep(-1L, num_buses)
  low <- integer(num_buses)
  is_bridge <- rep(FALSE, num_branches)
  timer <- 0L

  st_u <- integer(num_buses + 16L)
  st_pe <- integer(num_buses + 16L)
  st_idx <- integer(num_buses + 16L)

  for (root in seq_len(num_buses)) {
    if (disc[[root]] != -1L) next
    disc[[root]] <- timer
    low[[root]] <- timer
    timer <- timer + 1L
    sp <- 1L
    st_u[[sp]] <- root
    st_pe[[sp]] <- -1L
    st_idx[[sp]] <- 1L

    while (sp > 0L) {
      u <- st_u[[sp]]
      pe <- st_pe[[sp]]
      idx <- st_idx[[sp]]
      deg <- length(adj_v[[u]])
      if (idx <= deg) {
        v <- adj_v[[u]][[idx]]
        eid <- adj_e[[u]][[idx]]
        st_idx[[sp]] <- idx + 1L
        if (eid == pe) next
        if (disc[[v]] == -1L) {
          disc[[v]] <- timer
          low[[v]] <- timer
          timer <- timer + 1L
          sp <- sp + 1L
          if (sp > length(st_u)) {
            st_u <- c(st_u, integer(length(st_u)))
            st_pe <- c(st_pe, integer(length(st_pe)))
            st_idx <- c(st_idx, integer(length(st_idx)))
          }
          st_u[[sp]] <- v
          st_pe[[sp]] <- eid
          st_idx[[sp]] <- 1L
        } else if (disc[[v]] < low[[u]]) {
          low[[u]] <- disc[[v]]
        }
      } else {
        sp <- sp - 1L
        if (sp > 0L) {
          pu <- st_u[[sp]]
          if (low[[u]] < low[[pu]]) low[[pu]] <- low[[u]]
          if (low[[u]] > disc[[pu]]) is_bridge[[pe]] <- TRUE
        }
      }
    }
  }
  is_bridge
}

# ---------------- Sparse DC Grid Model (PTDF & N-1 LODF) ----------------

build_grid_model <- function(grid) {
  n <- length(grid$bus_id)
  l <- nrow(grid$branches)
  g <- length(grid$gen_bus_id)
  slack_idx <- match(grid$slack_bus_id, grid$bus_id)
  non_slack <- seq_len(n)[-slack_idx]

  br <- grid$branches
  from_idx <- match(as.integer(br[, "from_bus"]), grid$bus_id)
  to_idx <- match(as.integer(br[, "to_bus"]), grid$bus_id)
  x_pu <- as.numeric(br[, "x_pu"])
  tap_raw <- as.numeric(br[, "tap_ratio"])
  tap <- ifelse(tap_raw != 0.0, tap_raw, 1.0)
  shift_rad <- as.numeric(br[, "shift_deg"]) * (pi / 180.0)
  b_mw <- grid$base_mva / (tap * x_pu)

  rate_a_raw <- as.numeric(br[, "rate_a"])
  rate_a <- ifelse(rate_a_raw > 0.0 & is.finite(rate_a_raw), rate_a_raw, Inf)
  rate_emerg <- numeric(l)
  for (ell in seq_len(l)) {
    cands <- c(br[ell, "rate_c"], br[ell, "rate_b"], br[ell, "rate_a"])
    hit <- cands[cands > 0.0 & is.finite(cands)]
    rate_emerg[[ell]] <- if (length(hit) > 0L) hit[[1L]] else Inf
  }

  A <- Matrix::sparseMatrix(
    i = c(seq_len(l), seq_len(l)),
    j = c(from_idx, to_idx),
    x = c(rep(1.0, l), rep(-1.0, l)),
    dims = c(l, n)
  )
  Db <- Matrix::Diagonal(x = b_mw)
  B_f <- Db %*% A
  B_bus <- Matrix::crossprod(A, B_f)

  f_shift <- -b_mw * shift_rad
  p_shift <- as.numeric(Matrix::crossprod(A, f_shift))

  B_red_gen <- B_bus[non_slack, non_slack, drop = FALSE]
  B_red_sym <- Matrix::forceSymmetric(B_red_gen)
  rhs_dense <- as.matrix(Matrix::t(B_f[, non_slack, drop = FALSE]))
  H_red_T <- tryCatch(
    as.matrix(Matrix::solve(B_red_sym, rhs_dense)),
    error = function(e) as.matrix(Matrix::solve(B_red_gen, rhs_dense))
  )

  H <- matrix(0.0, nrow = l, ncol = n)
  H[, non_slack] <- t(H_red_T)

  res_mat <- as.matrix(B_red_sym %*% H_red_T) - rhs_dense
  b_norm <- max(Matrix::rowSums(abs(B_red_gen)))
  h_norm <- max(rowSums(abs(H_red_T)))
  rhs_norm <- max(rowSums(abs(rhs_dense)))
  ptdf_max_res <- max(abs(res_mat)) / max(b_norm * h_norm + rhs_norm, 1.0)

  # Vectorized N-1 LODF with Tarjan multigraph bridge detection
  tarjan_bridge <- tarjan_multigraph_bridges(n, from_idx, to_idx)
  dH <- H[, from_idx, drop = FALSE] - H[, to_idx, drop = FALSE]
  denom <- 1.0 - diag(dH)
  is_islanding <- tarjan_bridge | (abs(denom) <= 1e-9)

  LODF <- matrix(0.0, nrow = l, ncol = l)
  non_isl <- which(!is_islanding)
  if (length(non_isl) > 0L) {
    LODF[, non_isl] <- sweep(dH[, non_isl, drop = FALSE], 2L, denom[non_isl], FUN = "/")
  }
  diag(LODF) <- -1.0

  # Verify PTDF against direct DC power flow solve
  pd_base <- as.numeric(grid$pd_mw)
  p_inj <- -pd_base
  p_inj[[slack_idx]] <- p_inj[[slack_idx]] + sum(pd_base)
  theta <- numeric(n)
  theta[non_slack] <- as.numeric(Matrix::solve(B_red_sym, (p_inj - p_shift)[non_slack]))
  f_direct <- as.numeric(B_f %*% theta) + f_shift
  f_ptdf <- as.numeric(H %*% (p_inj - p_shift)) + f_shift
  ptdf_vs_direct_err <- max(abs(f_ptdf - f_direct))

  # Direct single-branch-removal verification for LODF
  lodf_vs_direct_err <- 0.0
  step <- if (length(non_isl) > 41L) max(1L, length(non_isl) %/% 12L) else 1L
  if (length(non_isl) > 0L) {
    for (k in non_isl[seq(1L, length(non_isl), by = step)]) {
      f_post_lodf <- f_ptdf + LODF[, k] * f_ptdf[[k]]
      keep <- seq_len(l)[-k]
      A_k <- A[keep, , drop = FALSE]
      B_fk <- Matrix::Diagonal(x = b_mw[keep]) %*% A_k
      B_busk <- Matrix::crossprod(A_k, B_fk)
      B_redk <- Matrix::forceSymmetric(B_busk[non_slack, non_slack, drop = FALSE])
      p_shift_k <- as.numeric(Matrix::crossprod(A_k, f_shift[keep]))
      th_k <- numeric(n)
      th_k[non_slack] <- as.numeric(Matrix::solve(B_redk, (p_inj - p_shift_k)[non_slack]))
      f_dir_k <- as.numeric(B_fk %*% th_k) + f_shift[keep]
      err_k <- max(abs(f_post_lodf[[k]]), max(abs(f_post_lodf[keep] - f_dir_k)))
      if (err_k > lodf_vs_direct_err) lodf_vs_direct_err <- err_k
    }
  }

  gen_bus_idx <- match(grid$gen_bus_id, grid$bus_id)
  C_g <- matrix(0.0, nrow = n, ncol = g)
  for (gi in seq_len(g)) {
    C_g[gen_bus_idx[[gi]], gi] <- 1.0
  }

  list(
    name = grid$name,
    n = n,
    l = l,
    g = g,
    slack_idx = slack_idx,
    pd_base = pd_base,
    rate_a = rate_a,
    rate_emerg = rate_emerg,
    H = H,
    H_g = H %*% C_g,
    f_shift = f_shift,
    p_shift = p_shift,
    LODF = LODF,
    is_islanding = is_islanding,
    non_isl = non_isl,
    gen_bus_idx = gen_bus_idx,
    C_g = C_g,
    p_min = as.numeric(grid$gen_pmin),
    p_max = as.numeric(grid$gen_pmax),
    mc = as.numeric(grid$gen_mc),
    fuels = grid$gen_fuel,
    ptdf_max_res = ptdf_max_res,
    ptdf_vs_direct_err = ptdf_vs_direct_err,
    lodf_vs_direct_err = lodf_vs_direct_err
  )
}

# ---------------- Pure-R Two-Phase Bounded-Variable Revised Simplex ----------------

solve_unconstrained_dispatch <- function(c_vec, d, lb_vec, ub_vec) {
  g <- length(c_vec)
  x <- lb_vec
  rem <- d - sum(x)
  if (rem < -1e-9) {
    stop(sprintf("Unconstrained dispatch infeasible: sum(p_min) exceeds demand by %.3e MW", -rem), call. = FALSE)
  }
  if (rem < 0.0) rem <- 0.0
  ord <- order(c_vec, seq_len(g))
  marg_idx <- ord[[1L]]
  for (j in ord) {
    if (rem <= 1e-13) break
    room <- ub_vec[[j]] - x[[j]]
    if (room > 0.0) {
      take <- min(rem, room)
      x[[j]] <- x[[j]] + take
      rem <- rem - take
      marg_idx <- j
    }
  }
  if (rem > 1e-9) {
    stop(sprintf("Unconstrained dispatch infeasible: demand exceeds sum(p_max) by %.3e MW", rem), call. = FALSE)
  }
  list(x = x, lam_sys = as.numeric(c_vec[[marg_idx]]), mu_ub = numeric(0L), iters = 0L)
}

solve_bounded_simplex <- function(c_vec, A_ub, b_ub, d, lb_vec, ub_vec,
                                  tol_p = 1e-9, tol_d = 1e-9, max_iter = 2000L) {
  g <- length(c_vec)
  k <- if (is.null(A_ub)) 0L else nrow(A_ub)
  if (k == 0L) {
    return(solve_unconstrained_dispatch(c_vec, d, lb_vec, ub_vec))
  }

  m <- 1L + k
  n_struct <- g + k
  n_tot <- n_struct + m

  A <- matrix(0.0, nrow = m, ncol = n_tot)
  A[1L, seq_len(g)] <- 1.0
  A[2L:m, seq_len(g)] <- A_ub
  A[2L:m, (g + 1L):n_struct] <- diag(nrow = k, ncol = k)

  b <- numeric(m)
  b[[1L]] <- d
  b[2L:m] <- b_ub

  lb <- numeric(n_tot)
  ub <- rep(Inf, n_tot)
  lb[seq_len(g)] <- lb_vec
  ub[seq_len(g)] <- ub_vec

  # Start all structural & slack variables strictly at their lower bounds.
  x <- numeric(n_tot)
  x[seq_len(n_struct)] <- lb[seq_len(n_struct)]
  status <- rep(1L, n_tot)  # 0 = basic, 1 = at lower bound, 2 = at upper bound

  res0 <- b - as.numeric(A[, seq_len(n_struct), drop = FALSE] %*% x[seq_len(n_struct)])
  basis <- (n_struct + 1L):n_tot
  for (i in seq_len(m)) {
    sgn <- if (res0[[i]] >= 0.0) 1.0 else -1.0
    col_i <- n_struct + i
    A[i, col_i] <- sgn
    x[[col_i]] <- abs(res0[[i]])
    status[[col_i]] <- 0L
  }

  c_phase1 <- numeric(n_tot)
  c_phase1[(n_struct + 1L):n_tot] <- 1.0
  c_phase2 <- numeric(n_tot)
  c_phase2[seq_len(g)] <- c_vec

  run_phase <- function(cost, x_cur, basis_cur, status_cur, allow_artificial, tol_opt) {
    degen <- 0L
    total_it <- 0L
    n_price <- if (allow_artificial) n_tot else n_struct
    eps_d <- 1e-10
    delta_h <- 1e-8

    for (iter in seq_len(max_iter)) {
      total_it <- total_it + 1L
      B <- A[, basis_cur, drop = FALSE]
      pi_vec <- as.numeric(solve(t(B), cost[basis_cur]))
      use_bland <- degen >= 25L

      q <- -1L
      dir_q <- 0.0
      best_rc <- 0.0
      rc_all <- cost[seq_len(n_price)] - as.numeric(crossprod(A[, seq_len(n_price), drop = FALSE], pi_vec))

      for (j in seq_len(n_price)) {
        st <- status_cur[[j]]
        if (st == 0L) next
        rc <- rc_all[[j]]
        if (st == 1L && rc < -tol_opt) {
          if (use_bland) {
            q <- j
            dir_q <- 1.0
            break
          }
          arc <- abs(rc)
          if (arc > best_rc) {
            best_rc <- arc
            q <- j
            dir_q <- 1.0
          }
        } else if (st == 2L && rc > tol_opt) {
          if (use_bland) {
            q <- j
            dir_q <- -1.0
            break
          }
          arc <- abs(rc)
          if (arc > best_rc) {
            best_rc <- arc
            q <- j
            dir_q <- -1.0
          }
        }
      }

      if (q == -1L) {
        return(list(x = x_cur, basis = basis_cur, status = status_cur,
                    pi = pi_vec, iters = total_it, ok = TRUE))
      }

      d_vec <- as.numeric(solve(B, A[, q]))
      alpha_max <- ub[[q]] - lb[[q]]
      r_min <- alpha_max

      # Harris Pass 1: relaxed upper bound on step length
      for (i in seq_len(m)) {
        bi <- basis_cur[[i]]
        sd <- dir_q * d_vec[[i]]
        if (sd > eps_d) {
          r <- (x_cur[[bi]] - lb[[bi]] + delta_h) / sd
          if (r < r_min) r_min <- r
        } else if (sd < -eps_d && is.finite(ub[[bi]])) {
          r <- (ub[[bi]] - x_cur[[bi]] + delta_h) / (-sd)
          if (r < r_min) r_min <- r
        }
      }
      if (!is.finite(r_min)) {
        stop("Revised simplex detected unbounded LP", call. = FALSE)
      }

      # Harris Pass 2: pick largest pivot magnitude among eligible blockers
      leave_pos <- -1L
      leave_bound <- 0L
      best_piv <- 0.0
      best_step <- alpha_max
      for (i in seq_len(m)) {
        bi <- basis_cur[[i]]
        sd <- dir_q * d_vec[[i]]
        if (sd > eps_d) {
          r_true <- max(0.0, (x_cur[[bi]] - lb[[bi]]) / sd)
          if (r_true <= r_min + 1e-12) {
            if (use_bland) {
              if (leave_pos == -1L || r_true < best_step - 1e-12 ||
                  (abs(r_true - best_step) <= 1e-12 && bi < basis_cur[[leave_pos]])) {
                leave_pos <- i
                leave_bound <- 1L
                best_step <- r_true
              }
            } else if (abs(d_vec[[i]]) > best_piv) {
              best_piv <- abs(d_vec[[i]])
              leave_pos <- i
              leave_bound <- 1L
              best_step <- r_true
            }
          }
        } else if (sd < -eps_d && is.finite(ub[[bi]])) {
          r_true <- max(0.0, (ub[[bi]] - x_cur[[bi]]) / (-sd))
          if (r_true <= r_min + 1e-12) {
            if (use_bland) {
              if (leave_pos == -1L || r_true < best_step - 1e-12 ||
                  (abs(r_true - best_step) <= 1e-12 && bi < basis_cur[[leave_pos]])) {
                leave_pos <- i
                leave_bound <- 2L
                best_step <- r_true
              }
            } else if (abs(d_vec[[i]]) > best_piv) {
              best_piv <- abs(d_vec[[i]])
              leave_pos <- i
              leave_bound <- 2L
              best_step <- r_true
            }
          }
        }
      }

      if (leave_pos == -1L) {
        step <- alpha_max
        x_cur[basis_cur] <- x_cur[basis_cur] - dir_q * step * d_vec
        if (dir_q > 0.0) {
          x_cur[[q]] <- ub[[q]]
          status_cur[[q]] <- 2L
        } else {
          x_cur[[q]] <- lb[[q]]
          status_cur[[q]] <- 1L
        }
        degen <- if (step > 1e-12) 0L else degen + 1L
      } else {
        step <- best_step
        x_cur[basis_cur] <- x_cur[basis_cur] - dir_q * step * d_vec
        x_cur[[q]] <- x_cur[[q]] + dir_q * step
        out_j <- basis_cur[[leave_pos]]
        x_cur[[out_j]] <- if (leave_bound == 1L) lb[[out_j]] else ub[[out_j]]
        status_cur[[out_j]] <- leave_bound
        status_cur[[q]] <- 0L
        basis_cur[[leave_pos]] <- q
        degen <- if (step > 1e-12) 0L else degen + 1L
      }
    }
    list(x = x_cur, basis = basis_cur, status = status_cur,
         pi = NULL, iters = total_it, ok = FALSE)
  }

  p1 <- run_phase(c_phase1, x, basis, status, TRUE, tol_d)
  if (!p1$ok) stop("Revised simplex Phase I did not converge", call. = FALSE)
  x <- p1$x
  basis <- p1$basis
  status <- p1$status
  p1_obj <- sum(x[(n_struct + 1L):n_tot])
  if (p1_obj > tol_p * (1.0 + max(abs(b)))) {
    stop(sprintf("DC-OPF LP infeasible (Phase I residual = %.3e)", p1_obj), call. = FALSE)
  }

  # Drive any remaining degenerate artificial variables out of the basis
  for (i in seq_len(m)) {
    if (basis[[i]] > n_struct) {
      B <- A[, basis, drop = FALSE]
      e_i <- numeric(m)
      e_i[[i]] <- 1.0
      row_inv <- as.numeric(solve(t(B), e_i))
      best_j <- -1L
      best_v <- 1e-9
      for (j in seq_len(n_struct)) {
        if (status[[j]] != 0L) {
          v <- abs(sum(row_inv * A[, j]))
          if (v > best_v) {
            best_v <- v
            best_j <- j
          }
        }
      }
      if (best_j != -1L) {
        old <- basis[[i]]
        x[[old]] <- 0.0
        status[[old]] <- 1L
        status[[best_j]] <- 0L
        basis[[i]] <- best_j
      }
    }
  }

  # Recompute basic variables cleanly from current basis before Phase II
  nb_idx <- which(status[seq_len(n_struct)] != 0L)
  rhs_nb <- if (length(nb_idx) > 0L) {
    b - as.numeric(A[, nb_idx, drop = FALSE] %*% x[nb_idx])
  } else {
    b
  }
  x[basis] <- as.numeric(solve(A[, basis, drop = FALSE], rhs_nb))

  p2 <- run_phase(c_phase2, x, basis, status, FALSE, tol_d)
  if (!p2$ok) stop("Revised simplex Phase II did not converge", call. = FALSE)
  x <- p2$x
  basis <- p2$basis
  status <- p2$status

  # Final refactorized primal and dual recovery at full IEEE-754 precision
  nb_idx <- which(status[seq_len(n_struct)] != 0L)
  rhs_nb <- if (length(nb_idx) > 0L) {
    b - as.numeric(A[, nb_idx, drop = FALSE] %*% x[nb_idx])
  } else {
    b
  }
  B_fin <- A[, basis, drop = FALSE]
  x[basis] <- as.numeric(solve(B_fin, rhs_nb))
  pi2 <- as.numeric(solve(t(B_fin), c_phase2[basis]))

  lam_sys <- pi2[[1L]]
  mu_ub <- if (k > 0L) pmax(0.0, -pi2[2L:m]) else numeric(0L)
  list(x = x[seq_len(g)], lam_sys = lam_sys, mu_ub = mu_ub, iters = p1$iters + p2$iters)
}

# ---------------- Formulation B Lazy-Cut DC-OPF & N-1 SC-DCOPF ----------------

solve_dcopf_r <- function(model, demand_mw = NULL, gen_avail = NULL, n1 = FALSE,
                          viol_tol = 1e-7, max_rounds = 50L, include_vectors = TRUE) {
  n <- model$n
  l <- model$l
  g <- model$g
  H <- model$H
  H_g <- model$H_g
  f_shift <- model$f_shift
  p_shift <- model$p_shift
  LODF <- model$LODF
  non_isl <- model$non_isl
  rate_a <- model$rate_a
  rate_emerg <- model$rate_emerg

  pd_vec <- if (is.null(demand_mw)) model$pd_base else as.numeric(demand_mw)
  avail <- if (is.null(gen_avail)) rep(1.0, g) else as.numeric(gen_avail)
  p_max_eff <- model$p_max * avail
  p_min_eff <- pmin(model$p_min, p_max_eff)
  d_tot <- sum(pd_vec)
  rhs_shift <- pd_vec + p_shift

  lim_base <- which(is.finite(rate_a))
  lim_emerg_mask <- is.finite(rate_emerg)

  active_ell <- integer(0L)
  active_k <- integer(0L)     # 0L means base-case cut
  active_dir <- integer(0L)   # +1L or -1L
  cut_keys <- character(0L)
  ub_rows <- list()
  ub_rhs <- numeric(0L)

  pg <- numeric(g)
  flows <- numeric(l)
  lam_sys <- 0.0
  mu_ub <- numeric(0L)
  cut_rounds <- 0L
  total_iters <- 0L

  for (rnd in seq_len(max_rounds)) {
    cut_rounds <- rnd
    n_cuts <- length(ub_rows)
    if (n_cuts > 0L) {
      A_ub <- do.call(rbind, ub_rows)
      b_ub <- ub_rhs
    } else {
      A_ub <- NULL
      b_ub <- NULL
    }

    sol <- solve_bounded_simplex(model$mc, A_ub, b_ub, d_tot, p_min_eff, p_max_eff)
    pg <- sol$x
    lam_sys <- sol$lam_sys
    mu_ub <- sol$mu_ub
    total_iters <- total_iters + sol$iters

    p_inj <- as.numeric(model$C_g %*% pg) - pd_vec
    flows <- as.numeric(H %*% (p_inj - p_shift)) + f_shift

    cand_viol <- numeric(0L)
    cand_ell <- integer(0L)
    cand_k <- integer(0L)
    cand_dir <- integer(0L)

    if (length(lim_base) > 0L) {
      fv <- flows[lim_base]
      lm <- rate_a[lim_base]
      pos_hit <- which(fv > lm + viol_tol)
      for (ph in pos_hit) {
        ell <- lim_base[[ph]]
        key <- sprintf("%d:0:1", ell)
        if (!(key %in% cut_keys)) {
          cand_viol <- c(cand_viol, fv[[ph]] - lm[[ph]])
          cand_ell <- c(cand_ell, ell)
          cand_k <- c(cand_k, 0L)
          cand_dir <- c(cand_dir, 1L)
        }
      }
      neg_hit <- which(-fv > lm + viol_tol)
      for (nh in neg_hit) {
        ell <- lim_base[[nh]]
        key <- sprintf("%d:0:-1", ell)
        if (!(key %in% cut_keys)) {
          cand_viol <- c(cand_viol, -fv[[nh]] - lm[[nh]])
          cand_ell <- c(cand_ell, ell)
          cand_k <- c(cand_k, 0L)
          cand_dir <- c(cand_dir, -1L)
        }
      }
    }

    if (n1 && length(non_isl) > 0L) {
      F_post <- outer(flows, rep(1.0, length(non_isl))) +
        sweep(LODF[, non_isl, drop = FALSE], 2L, flows[non_isl], FUN = "*")
      for (pos in seq_along(non_isl)) {
        F_post[non_isl[[pos]], pos] <- 0.0
      }
      over <- abs(F_post) - rate_emerg
      if (any(!lim_emerg_mask)) over[!lim_emerg_mask, ] <- -Inf
      hits <- which(over > viol_tol, arr.ind = TRUE)
      if (nrow(hits) > 0L) {
        for (hi in seq_len(nrow(hits))) {
          ell <- hits[hi, 1L]
          kp <- hits[hi, 2L]
          kv <- non_isl[[kp]]
          dirn <- if (F_post[ell, kp] > 0.0) 1L else -1L
          key <- sprintf("%d:%d:%d", ell, kv, dirn)
          if (!(key %in% cut_keys)) {
            cand_viol <- c(cand_viol, over[ell, kp])
            cand_ell <- c(cand_ell, ell)
            cand_k <- c(cand_k, kv)
            cand_dir <- c(cand_dir, dirn)
          }
        }
      }
    }

    if (length(cand_viol) == 0L) break

    ord <- order(-cand_viol, cand_ell, cand_k, cand_dir)
    n_add <- min(40L, length(ord))
    for (ai in seq_len(n_add)) {
      idx <- ord[[ai]]
      ell <- cand_ell[[idx]]
      kv <- cand_k[[idx]]
      dirn <- cand_dir[[idx]]
      key <- sprintf("%d:%d:%d", ell, kv, dirn)
      cut_keys <- c(cut_keys, key)
      active_ell <- c(active_ell, ell)
      active_k <- c(active_k, kv)
      active_dir <- c(active_dir, dirn)

      if (kv == 0L) {
        row_g <- H_g[ell, ]
        h_full <- H[ell, ]
        f_sh <- f_shift[[ell]]
        lim <- rate_a[[ell]]
      } else {
        lk <- LODF[ell, kv]
        row_g <- H_g[ell, ] + lk * H_g[kv, ]
        h_full <- H[ell, ] + lk * H[kv, ]
        f_sh <- f_shift[[ell]] + lk * f_shift[[kv]]
        lim <- rate_emerg[[ell]]
      }
      rhs_offset <- sum(h_full * rhs_shift) - f_sh
      pos_i <- length(ub_rows) + 1L
      if (dirn == 1L) {
        ub_rows[[pos_i]] <- row_g
        ub_rhs <- c(ub_rhs, lim + rhs_offset)
      } else {
        ub_rows[[pos_i]] <- -row_g
        ub_rhs <- c(ub_rhs, lim - rhs_offset)
      }
    }
  }

  total_cost <- sum(model$mc * pg)
  cong_slack <- numeric(n)
  ms_shadow <- 0.0
  binding_count <- 0L
  is_congested <- FALSE

  if (length(active_ell) > 0L) {
    for (idx in seq_along(active_ell)) {
      mu <- mu_ub[[idx]]
      if (mu > 1e-9) is_congested <- TRUE
      if (mu <= 1e-12) next
      binding_count <- binding_count + 1L
      ell <- active_ell[[idx]]
      kv <- active_k[[idx]]
      dirn <- active_dir[[idx]]
      if (kv == 0L) {
        o_row <- H[ell, ]
        f_val <- flows[[ell]]
        f_sh <- f_shift[[ell]]
      } else {
        lk <- LODF[ell, kv]
        o_row <- H[ell, ] + lk * H[kv, ]
        f_val <- flows[[ell]] + lk * flows[[kv]]
        f_sh <- f_shift[[ell]] + lk * f_shift[[kv]]
      }
      signed_mu <- if (dirn == 1L) mu else -mu
      cong_slack <- cong_slack - signed_mu * o_row
      f_eff <- f_val - f_sh + sum(o_row * p_shift)
      ms_shadow <- ms_shadow + signed_mu * f_eff
    }
  }

  lossless_lmp <- lam_sys + cong_slack
  energy_price <- lossless_lmp[[model$slack_idx]]
  congestion <- lossless_lmp - energy_price

  pos_pd <- pmax(pd_vec, 0.0)
  tot_pd <- sum(pos_pd)
  lw_lmp <- if (tot_pd > 0.0) sum(lossless_lmp * pos_pd) / tot_pd else mean(lossless_lmp)
  load_payment <- sum(lossless_lmp * pd_vec)
  gen_revenue <- sum(lossless_lmp[model$gen_bus_idx] * pg)
  cong_rent <- load_payment - gen_revenue
  ms_err <- abs(cong_rent - ms_shadow)
  pb_err <- abs(sum(pg) - d_tot)
  base_viol <- if (length(lim_base) > 0L) {
    max(0.0, max(abs(flows[lim_base]) - rate_a[lim_base]))
  } else {
    0.0
  }
  n1_viol <- 0.0
  if (n1 && length(non_isl) > 0L && any(lim_emerg_mask)) {
    F_post <- outer(flows, rep(1.0, length(non_isl))) +
      sweep(LODF[, non_isl, drop = FALSE], 2L, flows[non_isl], FUN = "*")
    for (pos in seq_along(non_isl)) {
      F_post[non_isl[[pos]], pos] <- 0.0
    }
    n1_viol <- max(0.0, max(abs(F_post[lim_emerg_mask, , drop = FALSE]) - rate_emerg[lim_emerg_mask]))
  }

  out <- list(
    total_cost = total_cost,
    system_energy_price = energy_price,
    load_weighted_lmp = lw_lmp,
    min_lmp = min(lossless_lmp),
    max_lmp = max(lossless_lmp),
    total_load_payment = load_payment,
    total_generator_revenue = gen_revenue,
    producer_surplus = gen_revenue - total_cost,
    congestion_rent = cong_rent,
    merchandising_surplus_shadow = ms_shadow,
    merchandising_surplus_error = ms_err,
    power_balance_error_mw = pb_err,
    max_base_flow_violation_mw = base_viol,
    max_n1_flow_violation_mw = n1_viol,
    binding_constraints_count = binding_count,
    is_congested = is_congested,
    cut_rounds = cut_rounds,
    lp_iterations = total_iters
  )
  if (include_vectors) {
    out$dispatch_mw <- pg
    out$branch_flows_mw <- flows
    out$nodal_lmps <- lossless_lmp
    out$nodal_congestion <- congestion
  }
  out
}

# ---------------- OLS + HC1 + Newey-West HAC + CR1 Cluster Inference ----------------

estimate_ols_inference_r <- function(X, y, cluster_ids = NULL, hac_max_lag = 24L) {
  n <- nrow(X)
  k <- ncol(X)
  dof <- n - k
  fit <- stats::lm.fit(X, y)
  beta <- as.numeric(fit$coefficients)
  resid <- as.numeric(fit$residuals)
  rss <- sum(resid * resid)
  y_centered <- y - mean(y)
  tss <- sum(y_centered * y_centered)
  sigma2 <- rss / dof

  xtx_inv <- solve(crossprod(X))
  se_analytic <- sqrt(pmax(0.0, sigma2 * diag(xtx_inv)))

  hc1_scale <- n / dof
  Xe <- X * resid
  meat_hc <- hc1_scale * crossprod(Xe)
  v_hc1 <- xtx_inv %*% meat_hc %*% xtx_inv
  se_hc1 <- sqrt(pmax(0.0, diag(v_hc1)))

  # Newey-West Bartlett HAC with n/(n-k) finite-sample scaling
  max_lag <- min(as.integer(hac_max_lag), n - 1L)
  meat_hac <- meat_hc
  if (max_lag >= 1L) {
    for (lag in seq_len(max_lag)) {
      w <- hc1_scale * (1.0 - lag / (max_lag + 1.0))
      idx_hi <- (lag + 1L):n
      idx_lo <- 1L:(n - lag)
      G <- crossprod(Xe[idx_hi, , drop = FALSE], Xe[idx_lo, , drop = FALSE])
      meat_hac <- meat_hac + w * (G + t(G))
    }
  }
  v_hac <- xtx_inv %*% meat_hac %*% xtx_inv
  se_hac <- sqrt(pmax(0.0, diag(v_hac)))

  se_cr1 <- NULL
  num_clusters <- NULL
  v_active <- v_hc1
  se_active <- se_hc1
  t_dof <- as.numeric(dof)

  if (!is.null(cluster_ids)) {
    g_cl <- length(unique(cluster_ids))
    if (g_cl >= 2L) {
      num_clusters <- as.integer(g_cl)
      scores <- rowsum(Xe, group = cluster_ids, reorder = TRUE)
      cr1_scale <- (g_cl / (g_cl - 1.0)) * ((n - 1.0) / dof)
      meat_cl <- cr1_scale * crossprod(scores)
      v_cl <- xtx_inv %*% meat_cl %*% xtx_inv
      se_cr1 <- sqrt(pmax(0.0, diag(v_cl)))
      v_active <- v_cl
      se_active <- se_cr1
      t_dof <- as.numeric(g_cl - 1L)
    }
  }

  se_safe <- ifelse(se_active > 0.0, se_active, 1.0)
  t_stats <- ifelse(se_active > 0.0, beta / se_safe, 0.0)
  p_vals <- ifelse(se_active > 0.0, 2.0 * stats::pt(abs(t_stats), df = t_dof, lower.tail = FALSE), 1.0)

  r2 <- if (tss > 0.0) min(1.0, max(0.0, 1.0 - rss / tss)) else 1.0
  adj_r2 <- if (tss > 0.0) 1.0 - ((n - 1.0) / dof) * (1.0 - r2) else 1.0

  slope_start <- if (k > 1L) 2L else 1L
  q_slopes <- k - slope_start + 1L
  f_stat <- if (tss > rss && sigma2 > 0.0 && q_slopes > 0L) ((tss - rss) / q_slopes) / sigma2 else 0.0
  f_pval <- stats::pf(f_stat, df1 = q_slopes, df2 = dof, lower.tail = FALSE)

  sub_idx <- slope_start:k
  sub_b <- beta[sub_idx]
  sub_v <- v_active[sub_idx, sub_idx, drop = FALSE]
  wald_stat <- tryCatch(
    max(0.0, as.numeric(crossprod(sub_b, solve(sub_v, sub_b)))),
    error = function(e) 0.0
  )
  wald_pval <- stats::pchisq(wald_stat, df = q_slopes, lower.tail = FALSE)

  out <- list(
    num_obs = as.integer(n),
    num_params = as.integer(k),
    residual_dof = as.integer(dof),
    coefficients = beta,
    se_analytic = se_analytic,
    se_hc1_sandwich = se_hc1,
    se_newey_west_hac = se_hac,
    t_stats = t_stats,
    p_values = p_vals,
    r_squared = r2,
    adj_r_squared = adj_r2,
    f_stat = f_stat,
    f_p_value = f_pval,
    wald_chi2_stat = wald_stat,
    wald_chi2_p_value = wald_pval
  )
  if (!is.null(se_cr1) && !is.null(num_clusters)) {
    out$se_cluster_cr1 <- se_cr1
    out$num_clusters <- num_clusters
  }
  out
}

# ---------------- Hourly Profile Dispatch ----------------

infer_grid_from_df <- function(df) {
  nms <- tolower(trimws(names(df)))
  n_bus_cols <- sum(startsWith(nms, "bus_") | startsWith(nms, "pd_"))
  if (n_bus_cols == 30L) return(IEEE30)
  IEEE14
}

run_hourly_csv <- function(csv_path, n1 = FALSE) {
  t0 <- proc.time()[["elapsed"]]
  df <- data.table::fread(csv_path, data.table = FALSE)
  grid <- infer_grid_from_df(df)
  model <- build_grid_model(grid)

  nms_orig <- names(df)
  nms_ci <- tolower(trimws(nms_orig))
  bus_mask <- startsWith(nms_ci, "bus_") | startsWith(nms_ci, "pd_")
  n <- model$n
  g <- model$g
  base_pd <- model$pd_base
  base_tot <- sum(base_pd)
  h_count <- nrow(df)

  if (sum(bus_mask) == n) {
    pd_mat <- as.matrix(df[, bus_mask, drop = FALSE])
    storage.mode(pd_mat) <- "double"
  } else {
    scale_keys <- c("load_scale", "demand_scale", "load_mult", "multiplier")
    tot_keys <- c("total_load_mw", "system_load_mw", "load_mw", "demand_mw")
    scale_hit <- match(scale_keys, nms_ci)
    scale_hit <- scale_hit[!is.na(scale_hit)]
    tot_hit <- match(tot_keys, nms_ci)
    tot_hit <- tot_hit[!is.na(tot_hit)]
    if (length(scale_hit) > 0L) {
      mult <- as.numeric(df[[scale_hit[[1L]]]])
      pd_mat <- outer(mult, base_pd)
    } else if (length(tot_hit) > 0L) {
      tot <- as.numeric(df[[tot_hit[[1L]]]])
      mult <- if (base_tot > 0.0) tot / base_tot else rep(1.0, h_count)
      pd_mat <- outer(mult, base_pd)
    } else {
      pd_mat <- matrix(rep(base_pd, each = h_count), nrow = h_count, ncol = n)
    }
  }

  solar_hit <- match(c("solar_cf", "pv_cf", "solar_avail"), nms_ci)
  solar_hit <- solar_hit[!is.na(solar_hit)]
  wind_hit <- match(c("wind_cf", "wind_avail"), nms_ci)
  wind_hit <- wind_hit[!is.na(wind_hit)]
  solar_cf <- if (length(solar_hit) > 0L) {
    pmin(1.0, pmax(0.0, as.numeric(df[[solar_hit[[1L]]]])))
  } else {
    rep(1.0, h_count)
  }
  wind_cf <- if (length(wind_hit) > 0L) {
    pmin(1.0, pmax(0.0, as.numeric(df[[wind_hit[[1L]]]])))
  } else {
    rep(1.0, h_count)
  }

  fuels_up <- toupper(model$fuels)
  is_solar <- grepl("SUN|SOLAR|PV", fuels_up)
  is_wind <- grepl("WND|WIND", fuels_up)
  avail_mat <- matrix(1.0, nrow = h_count, ncol = g)
  if (any(is_solar)) avail_mat[, is_solar] <- solar_cf
  if (any(is_wind)) avail_mat[, is_wind] <- wind_cf

  hourly_energy_served <- rowSums(pd_mat)
  hourly_cost <- numeric(h_count)
  hourly_load_pay <- numeric(h_count)
  hourly_cong_rent <- numeric(h_count)
  hourly_sys_lmp <- numeric(h_count)
  congested_hours <- 0L

  if (!n1) {
    # Exact Formulation B Round-1 batch solve: merit-order master LP (0 active cuts)
    # + BLAS flow screening across all branches simultaneously. Every hour with any
    # branch violation proceeds to the general two-phase revised simplex cutting-plane solver.
    p_min_mat <- matrix(rep(model$p_min, each = h_count), nrow = h_count, ncol = g)
    p_max_mat <- sweep(avail_mat, 2L, model$p_max, FUN = "*")
    p_min_mat <- pmin(p_min_mat, p_max_mat)
    pg_mat <- p_min_mat
    rem <- hourly_energy_served - rowSums(pg_mat)
    ord <- order(model$mc, seq_len(g))
    marg_idx <- rep(ord[[1L]], h_count)
    for (j in ord) {
      active <- rem > 1e-13
      if (!any(active)) break
      room <- pmax(0.0, p_max_mat[active, j] - pg_mat[active, j])
      take <- pmin(rem[active], room)
      moved <- take > 0.0
      if (any(moved)) {
        a_idx <- which(active)[moved]
        pg_mat[a_idx, j] <- pg_mat[a_idx, j] + take[moved]
        rem[a_idx] <- rem[a_idx] - take[moved]
        marg_idx[a_idx] <- j
      }
    }
    lam_vec <- model$mc[marg_idx]

    # Exact BLAS check of all branch flow limits
    lim_base <- which(is.finite(model$rate_a))
    if (length(lim_base) > 0L) {
      H_lim <- model$H[lim_base, , drop = FALSE]
      H_g_lim <- model$H_g[lim_base, , drop = FALSE]
      f_sh_lim <- model$f_shift[lim_base]
      rate_lim <- model$rate_a[lim_base]
      h_psh <- as.numeric(H_lim %*% model$p_shift)
      flows_lim <- tcrossprod(pg_mat, H_g_lim) - tcrossprod(pd_mat, H_lim)
      flows_lim <- sweep(flows_lim, 2L, f_sh_lim - h_psh, FUN = "+")
      viol_mat <- sweep(abs(flows_lim), 2L, rate_lim + 1e-7, FUN = "-")
      is_viol <- rowSums(viol_mat > 0.0) > 0L
    } else {
      is_viol <- rep(FALSE, h_count)
    }

    # Uncongested hours are globally optimal with zero congestion shadow prices.
    uncong <- which(!is_viol)
    if (length(uncong) > 0L) {
      hourly_cost[uncong] <- as.numeric(pg_mat[uncong, , drop = FALSE] %*% model$mc)
      hourly_load_pay[uncong] <- lam_vec[uncong] * hourly_energy_served[uncong]
      hourly_cong_rent[uncong] <- 0.0
      hourly_sys_lmp[uncong] <- lam_vec[uncong]
    }

    # Exact two-phase bounded-variable revised simplex cutting-plane solve on congested hours.
    cong_idx <- which(is_viol)
    for (t in cong_idx) {
      sol <- solve_dcopf_r(
        model,
        demand_mw = pd_mat[t, ],
        gen_avail = avail_mat[t, ],
        n1 = FALSE,
        include_vectors = FALSE
      )
      hourly_cost[[t]] <- sol$total_cost
      hourly_load_pay[[t]] <- sol$total_load_payment
      hourly_cong_rent[[t]] <- sol$congestion_rent
      hourly_sys_lmp[[t]] <- sol$load_weighted_lmp
      if (isTRUE(sol$is_congested)) {
        congested_hours <- congested_hours + 1L
      }
    }
  } else {
    for (t in seq_len(h_count)) {
      sol <- solve_dcopf_r(
        model,
        demand_mw = pd_mat[t, ],
        gen_avail = avail_mat[t, ],
        n1 = TRUE,
        include_vectors = FALSE
      )
      hourly_cost[[t]] <- sol$total_cost
      hourly_load_pay[[t]] <- sol$total_load_payment
      hourly_cong_rent[[t]] <- sol$congestion_rent
      hourly_sys_lmp[[t]] <- sol$load_weighted_lmp
      if (isTRUE(sol$is_congested)) {
        congested_hours <- congested_hours + 1L
      }
    }
  }

  # Reliability-weighted unbiased mean & SD (matches bench_python.py & linalg.rs)
  w_mask <- hourly_energy_served > 0.0
  w_vec <- hourly_energy_served[w_mask]
  x_vec <- hourly_sys_lmp[w_mask]
  w1 <- sum(w_vec)
  w2 <- sum(w_vec * w_vec)
  lw_mean <- if (w1 > 0.0) sum(w_vec * x_vec) / w1 else mean(hourly_sys_lmp)
  denom_w <- if (w1 > 0.0) w1 - (w2 / w1) else 0.0
  lw_std <- if (length(w_vec) >= 2L && denom_w > 0.0) {
    sqrt(max(0.0, sum(w_vec * (x_vec - lw_mean)^2) / denom_w))
  } else {
    0.0
  }

  ols <- NULL
  if (h_count >= 3L) {
    X <- cbind(1.0, hourly_energy_served)
    clusters <- if ((h_count %/% 24L) >= 2L) (seq_len(h_count) - 1L) %/% 24L else NULL
    ols <- estimate_ols_inference_r(X, hourly_sys_lmp, cluster_ids = clusters, hac_max_lag = 24L)
  }

  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
  out <- list(
    mode = "hourly_profile_dispatch",
    input = as.character(csv_path),
    grid = grid$name,
    hours = as.integer(h_count),
    total_production_cost = sum(hourly_cost),
    total_load_payment = sum(hourly_load_pay),
    total_congestion_rent = sum(hourly_cong_rent),
    total_energy_served_mwh = sum(hourly_energy_served),
    congested_hours = as.integer(congested_hours),
    load_weighted_lmp_mean = lw_mean,
    load_weighted_lmp_std = lw_std,
    lmp_min = min(hourly_sys_lmp),
    lmp_p50 = unname(stats::quantile(hourly_sys_lmp, probs = 0.50, type = 7, names = FALSE)),
    lmp_max = max(hourly_sys_lmp),
    elapsed_ms = elapsed_ms
  )
  if (!is.null(ols)) out$price_load_ols <- ols
  out
}

# ---------------- JSON Serialization Helpers for Result Blocks ----------------

serialize_dcopf <- function(blk) {
  fields <- list(
    total_cost = json_num(blk$total_cost),
    system_energy_price = json_num(blk$system_energy_price),
    load_weighted_lmp = json_num(blk$load_weighted_lmp),
    min_lmp = json_num(blk$min_lmp),
    max_lmp = json_num(blk$max_lmp),
    total_load_payment = json_num(blk$total_load_payment),
    total_generator_revenue = json_num(blk$total_generator_revenue),
    producer_surplus = json_num(blk$producer_surplus),
    congestion_rent = json_num(blk$congestion_rent),
    merchandising_surplus_shadow = json_num(blk$merchandising_surplus_shadow),
    merchandising_surplus_error = json_num(blk$merchandising_surplus_error),
    power_balance_error_mw = json_num(blk$power_balance_error_mw),
    max_base_flow_violation_mw = json_num(blk$max_base_flow_violation_mw),
    max_n1_flow_violation_mw = json_num(blk$max_n1_flow_violation_mw),
    binding_constraints_count = json_int(blk$binding_constraints_count),
    cut_rounds = json_int(blk$cut_rounds),
    lp_iterations = json_int(blk$lp_iterations)
  )
  if (!is.null(blk$dispatch_mw)) {
    fields$dispatch_mw <- json_num_vec(blk$dispatch_mw)
    fields$branch_flows_mw <- json_num_vec(blk$branch_flows_mw)
    fields$nodal_lmps <- json_num_vec(blk$nodal_lmps)
    fields$nodal_congestion <- json_num_vec(blk$nodal_congestion)
  }
  json_obj(fields)
}

serialize_ols <- function(ols) {
  fields <- list(
    num_obs = json_int(ols$num_obs),
    num_params = json_int(ols$num_params),
    residual_dof = json_int(ols$residual_dof),
    coefficients = json_num_vec(ols$coefficients),
    se_analytic = json_num_vec(ols$se_analytic),
    se_hc1_sandwich = json_num_vec(ols$se_hc1_sandwich),
    se_newey_west_hac = json_num_vec(ols$se_newey_west_hac),
    t_stats = json_num_vec(ols$t_stats),
    p_values = json_num_vec(ols$p_values),
    r_squared = json_num(ols$r_squared),
    adj_r_squared = json_num(ols$adj_r_squared),
    f_stat = json_num(ols$f_stat),
    f_p_value = json_num(ols$f_p_value),
    wald_chi2_stat = json_num(ols$wald_chi2_stat),
    wald_chi2_p_value = json_num(ols$wald_chi2_p_value)
  )
  if (!is.null(ols$se_cluster_cr1)) {
    fields$se_cluster_cr1 <- json_num_vec(ols$se_cluster_cr1)
    fields$num_clusters <- json_int(ols$num_clusters)
  }
  json_obj(fields)
}

serialize_hourly <- function(blk) {
  fields <- list(
    mode = json_escape_string(blk$mode),
    input = json_escape_string(blk$input),
    grid = json_escape_string(blk$grid),
    hours = json_int(blk$hours),
    total_production_cost = json_num(blk$total_production_cost),
    total_load_payment = json_num(blk$total_load_payment),
    total_congestion_rent = json_num(blk$total_congestion_rent),
    total_energy_served_mwh = json_num(blk$total_energy_served_mwh),
    congested_hours = json_int(blk$congested_hours),
    load_weighted_lmp_mean = json_num(blk$load_weighted_lmp_mean),
    load_weighted_lmp_std = json_num(blk$load_weighted_lmp_std),
    lmp_min = json_num(blk$lmp_min),
    lmp_p50 = json_num(blk$lmp_p50),
    lmp_max = json_num(blk$lmp_max),
    elapsed_ms = json_num(blk$elapsed_ms)
  )
  if (!is.null(blk$price_load_ols)) {
    fields$price_load_ols <- serialize_ols(blk$price_load_ols)
  }
  json_obj(fields)
}

serialize_standard_grid <- function(grid) {
  model <- build_grid_model(grid)
  base_sol <- solve_dcopf_r(model, n1 = FALSE, include_vectors = TRUE)
  n1_sol <- solve_dcopf_r(model, n1 = TRUE, include_vectors = TRUE)
  json_obj(list(
    grid = json_escape_string(grid$name),
    num_buses = json_int(model$n),
    num_branches = json_int(model$l),
    slack_index = json_int(model$slack_idx - 1L),
    islanding_branches = json_int(sum(model$is_islanding)),
    is_islanding = json_bool_vec(model$is_islanding),
    ptdf_max_solve_residual = json_num(model$ptdf_max_res),
    ptdf_vs_direct_flow_max_err = json_num(model$ptdf_vs_direct_err),
    lodf_vs_direct_outage_max_err = json_num(model$lodf_vs_direct_err),
    ptdf_matrix = json_num_mat(model$H),
    lodf_matrix = json_num_mat(model$LODF),
    base_dcopf = serialize_dcopf(base_sol),
    n1_sc_dcopf = serialize_dcopf(n1_sol)
  ))
}

# ---------------- Main Entrypoint ----------------

main <- function() {
  opts <- parse_args(commandArgs(trailingOnly = TRUE))

  if (!file.exists(opts$parity_csv)) {
    stop(sprintf("Missing parity CSV: %s", opts$parity_csv), call. = FALSE)
  }
  if (!file.exists(opts$scale_csv)) {
    stop(sprintf("Missing scale CSV: %s", opts$scale_csv), call. = FALSE)
  }

  t_total <- proc.time()[["elapsed"]]

  # 1. Exact IEEE 14 & IEEE 30 PTDF/LODF + Base/N-1 SC-DCOPF reference blocks
  ieee14_json <- serialize_standard_grid(IEEE14)
  ieee30_json <- serialize_standard_grid(IEEE30)

  # 2. Single parity run on parity.csv
  t_par <- proc.time()[["elapsed"]]
  parity_res <- run_hourly_csv(opts$parity_csv, n1 = FALSE)
  parity_ms <- (proc.time()[["elapsed"]] - t_par) * 1000.0
  parity_res$elapsed_ms <- parity_ms

  # 3. Timed runs on scale.csv (3 runs, or 1 if >15s per run, capped safely <60s)
  scale_runs_ms <- numeric(0L)
  t_s1 <- proc.time()[["elapsed"]]
  scale_res <- run_hourly_csv(opts$scale_csv, n1 = FALSE)
  ms1 <- (proc.time()[["elapsed"]] - t_s1) * 1000.0
  scale_res$elapsed_ms <- ms1
  scale_runs_ms <- c(scale_runs_ms, ms1)
  cum_s <- ms1 / 1000.0

  if (opts$runs >= 2L && ms1 <= 15000.0) {
    for (run_i in 2L:opts$runs) {
      if (cum_s >= 45.0) break
      ti <- proc.time()[["elapsed"]]
      scale_res <- run_hourly_csv(opts$scale_csv, n1 = FALSE)
      msi <- (proc.time()[["elapsed"]] - ti) * 1000.0
      scale_res$elapsed_ms <- msi
      scale_runs_ms <- c(scale_runs_ms, msi)
      cum_s <- cum_s + msi / 1000.0
    }
  }
  scale_ms_median <- stats::median(scale_runs_ms)
  total_ms <- (proc.time()[["elapsed"]] - t_total) * 1000.0

  # 4. Write valid JSON matching required schema & python_results.json metric keys
  payload <- json_obj(list(
    engine = json_escape_string("R"),
    r_version = json_escape_string(R.version.string),
    parity_metrics = serialize_hourly(parity_res),
    parity_ms = json_num(parity_ms),
    scale_ms_median = json_num(scale_ms_median),
    scale_runs_ms = json_num_vec(scale_runs_ms),
    scale_n = json_int(scale_res$hours),
    scale_metrics = serialize_hourly(scale_res),
    ieee14 = ieee14_json,
    ieee30 = ieee30_json,
    total_elapsed_ms = json_num(total_ms)
  ))

  out_dir <- dirname(opts$output)
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }
  writeLines(payload, con = opts$output, useBytes = TRUE)

  cat(json_obj(list(
    output = json_escape_string(opts$output),
    r_version = json_escape_string(R.version.string),
    parity_ms = json_num(round(parity_ms, 3L)),
    parity_cost = json_num(parity_res$total_production_cost),
    parity_congested_hours = json_int(parity_res$congested_hours),
    scale_n = json_int(scale_res$hours),
    scale_ms_median = json_num(round(scale_ms_median, 3L)),
    scale_runs_ms = json_num_vec(round(scale_runs_ms, 3L)),
    scale_cost = json_num(scale_res$total_production_cost),
    scale_congested_hours = json_int(scale_res$congested_hours),
    total_elapsed_ms = json_num(round(total_ms, 2L))
  )), "\n", sep = "")
}

main()
