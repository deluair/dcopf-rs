# Zero-extra-crate R wrapper for the pure-Rust `dcopf-rs` CLI binary (`dcopf`).
#
# Marshals R data.frames, data.tables, matrices, or CSV paths via
# `data.table::fwrite` (falling back to `utils::write.csv` if `data.table` is
# absent) and parses JSON output with zero required CRAN dependencies (uses
# `jsonlite` if installed, otherwise a built-in pure base-R RFC-8259 parser).
#
# Quick Start:
#   source("wrappers/r/dcopf.R")
#   p   <- dcopf_ptdf("ieee30", lodf = TRUE)
#   sol <- dcopf_solve("ieee14", n1 = TRUE)
#   est <- dcopf(data.frame(hour = 0:3, load_scale = c(0.85, 0.95, 1.10, 1.00)),
#                grid = "ieee14", threads = 2L)
#   est$summary
#   est$ols_table

.DCOPF_SCRIPT_DIR <- local({
  dir_found <- NULL
  tryCatch({
    cmd_args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("^--file=", cmd_args, value = TRUE)
    if (length(file_arg) > 0L) {
      dir_found <- dirname(normalizePath(sub("^--file=", "", file_arg[[1L]]), mustWork = FALSE))
    } else {
      n_frames <- sys.nframe()
      for (i in rev(seq_len(n_frames))) {
        ofile <- sys.frame(i)$ofile
        if (!is.null(ofile) && nzchar(ofile)) {
          dir_found <- dirname(normalizePath(ofile, mustWork = FALSE))
          break
        }
      }
    }
  }, error = function(e) NULL)
  dir_found
})

# ---- Binary Discovery ----

dcopf_find_bin <- function(bin = NULL) {
  bin_names <- if (.Platform$OS.type == "windows") {
    c("dcopf.exe", "dcopf-cli.exe", "dcopf", "dcopf-cli")
  } else {
    c("dcopf", "dcopf-cli")
  }

  if (!is.null(bin)) {
    expanded <- path.expand(as.character(bin)[[1L]])
    if (file.exists(expanded)) {
      return(normalizePath(expanded, mustWork = TRUE))
    }
    stop(sprintf("Explicit dcopf binary not found: %s (build with `cargo build --release`).", expanded),
         call. = FALSE)
  }

  env_bin <- Sys.getenv("DCOPF_BIN", unset = "")
  if (nzchar(env_bin)) {
    expanded <- path.expand(env_bin)
    if (file.exists(expanded)) {
      return(normalizePath(expanded, mustWork = TRUE))
    }
    stop(sprintf("DCOPF_BIN points to a missing file: %s", expanded), call. = FALSE)
  }

  candidates <- character(0)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    troot <- path.expand(cargo_target)
    for (prof in c("release", "debug")) {
      for (nm in bin_names) {
        candidates <- c(candidates, file.path(troot, prof, nm))
      }
    }
  }

  roots <- character(0)
  if (!is.null(.DCOPF_SCRIPT_DIR) && nzchar(.DCOPF_SCRIPT_DIR)) {
    roots <- c(roots, normalizePath(file.path(.DCOPF_SCRIPT_DIR, "..", ".."), mustWork = FALSE))
  }
  roots <- unique(c(roots, getwd()))

  for (root in roots) {
    for (prof in c("release", "debug")) {
      for (nm in bin_names) {
        candidates <- c(candidates, file.path(root, "target", prof, nm))
      }
    }
  }

  for (cand in candidates) {
    if (file.exists(cand) && !dir.exists(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  on_path <- Sys.which(bin_names)
  on_path <- on_path[nzchar(on_path)]
  if (length(on_path) > 0L) {
    return(unname(on_path[[1L]]))
  }

  stop(
    "Could not locate compiled `dcopf` binary. Run `cargo build --release` or set `DCOPF_BIN`.",
    call. = FALSE
  )
}

# ---- Zero-Dependency JSON Parser (Base R Fallback) ----

.dcopf_unescape_json_string <- function(tok) {
  inner <- substr(tok, 2L, nchar(tok) - 1L)
  if (!grepl("\\", inner, fixed = TRUE)) {
    return(inner)
  }
  chars <- strsplit(inner, "", fixed = TRUE)[[1L]]
  m <- length(chars)
  out <- character(m)
  out_n <- 0L
  k <- 1L
  while (k <= m) {
    ch <- chars[[k]]
    if (ch == "\\" && k < m) {
      nxt <- chars[[k + 1L]]
      if (nxt == '"') {
        out_n <- out_n + 1L; out[[out_n]] <- '"'; k <- k + 2L
      } else if (nxt == "\\") {
        out_n <- out_n + 1L; out[[out_n]] <- "\\"; k <- k + 2L
      } else if (nxt == "/") {
        out_n <- out_n + 1L; out[[out_n]] <- "/"; k <- k + 2L
      } else if (nxt == "b") {
        out_n <- out_n + 1L; out[[out_n]] <- "\b"; k <- k + 2L
      } else if (nxt == "f") {
        out_n <- out_n + 1L; out[[out_n]] <- "\f"; k <- k + 2L
      } else if (nxt == "n") {
        out_n <- out_n + 1L; out[[out_n]] <- "\n"; k <- k + 2L
      } else if (nxt == "r") {
        out_n <- out_n + 1L; out[[out_n]] <- "\r"; k <- k + 2L
      } else if (nxt == "t") {
        out_n <- out_n + 1L; out[[out_n]] <- "\t"; k <- k + 2L
      } else if (nxt == "u" && (k + 5L) <= m) {
        hex <- paste0(chars[(k + 2L):(k + 5L)], collapse = "")
        out_n <- out_n + 1L
        out[[out_n]] <- intToUtf8(strtoi(hex, base = 16L))
        k <- k + 6L
      } else {
        out_n <- out_n + 1L; out[[out_n]] <- nxt; k <- k + 2L
      }
    } else {
      out_n <- out_n + 1L; out[[out_n]] <- ch; k <- k + 1L
    }
  }
  paste0(out[seq_len(out_n)], collapse = "")
}

.dcopf_parse_json_base <- function(text) {
  pattern <- '"(?:\\\\.|[^"\\\\])*"|true|false|null|-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|[{}\\[\\]:,]'
  matches <- gregexpr(pattern, text, perl = TRUE)
  toks <- regmatches(text, matches)[[1L]]
  if (length(toks) == 0L) {
    stop("Empty or invalid JSON payload from dcopf binary.", call. = FALSE)
  }

  st <- new.env(parent = emptyenv())
  st$i <- 1L
  st$n <- length(toks)

  parse_value <- NULL

  parse_object <- function() {
    st$i <- st$i + 1L
    out <- list()
    if (st$i <= st$n && toks[[st$i]] == "}") {
      st$i <- st$i + 1L
      return(out)
    }
    repeat {
      if (st$i > st$n) stop("Unexpected EOF inside JSON object.", call. = FALSE)
      key <- .dcopf_unescape_json_string(toks[[st$i]])
      st$i <- st$i + 1L
      if (st$i > st$n || toks[[st$i]] != ":") {
        stop(sprintf("Expected ':' after JSON key '%s'.", key), call. = FALSE)
      }
      st$i <- st$i + 1L
      val <- parse_value()
      out[key] <- list(val)
      if (st$i > st$n) stop("Unexpected EOF after JSON object member.", call. = FALSE)
      sep <- toks[[st$i]]
      if (sep == ",") {
        st$i <- st$i + 1L
      } else if (sep == "}") {
        st$i <- st$i + 1L
        break
      } else {
        stop(sprintf("Unexpected token '%s' in JSON object.", sep), call. = FALSE)
      }
    }
    out
  }

  parse_array <- function() {
    st$i <- st$i + 1L
    if (st$i <= st$n && toks[[st$i]] == "]") {
      st$i <- st$i + 1L
      return(numeric(0))
    }

    # Fast vectorized path for flat primitive arrays (numbers, booleans, strings).
    first_tok <- toks[[st$i]]
    if (first_tok != "[" && first_tok != "{") {
      j <- st$i
      while (j <= st$n && toks[[j]] != "]" && toks[[j]] != "[" && toks[[j]] != "{") {
        j <- j + 1L
      }
      if (j <= st$n && toks[[j]] == "]") {
        elems <- toks[seq.int(st$i, j - 1L, by = 2L)]
        st$i <- j + 1L
        if (all(elems == "true" | elems == "false")) {
          return(elems == "true")
        }
        first_chars <- substr(elems, 1L, 1L)
        if (all(first_chars == '"')) {
          return(vapply(elems, .dcopf_unescape_json_string, character(1), USE.NAMES = FALSE))
        }
        if (!any(elems == "null" | elems == "true" | elems == "false" | first_chars == '"')) {
          return(as.numeric(elems))
        }
        # Mixed primitive array: fall back to element-wise list.
        return(lapply(elems, function(el) {
          if (el == "null") NULL
          else if (el == "true") TRUE
          else if (el == "false") FALSE
          else if (substr(el, 1L, 1L) == '"') .dcopf_unescape_json_string(el)
          else as.numeric(el)
        }))
      }
    }

    items <- list()
    k <- 0L
    repeat {
      k <- k + 1L
      items[k] <- list(parse_value())
      if (st$i > st$n) stop("Unexpected EOF inside JSON array.", call. = FALSE)
      sep <- toks[[st$i]]
      if (sep == ",") {
        st$i <- st$i + 1L
      } else if (sep == "]") {
        st$i <- st$i + 1L
        break
      } else {
        stop(sprintf("Unexpected token '%s' in JSON array.", sep), call. = FALSE)
      }
    }

    # Promote homogeneous 2D numeric arrays (e.g. PTDF / LODF) into an R matrix.
    if (k > 0L && all(vapply(items, function(x) is.numeric(x) && is.null(dim(x)), logical(1)))) {
      lens <- lengths(items)
      if (lens[[1L]] > 0L && all(lens == lens[[1L]])) {
        return(do.call(rbind, items))
      }
    }
    items
  }

  parse_value <- function() {
    if (st$i > st$n) stop("Unexpected EOF in JSON input.", call. = FALSE)
    tok <- toks[[st$i]]
    if (tok == "{") {
      parse_object()
    } else if (tok == "[") {
      parse_array()
    } else if (substr(tok, 1L, 1L) == '"') {
      st$i <- st$i + 1L
      .dcopf_unescape_json_string(tok)
    } else if (tok == "true") {
      st$i <- st$i + 1L
      TRUE
    } else if (tok == "false") {
      st$i <- st$i + 1L
      FALSE
    } else if (tok == "null") {
      st$i <- st$i + 1L
      NULL
    } else {
      st$i <- st$i + 1L
      as.numeric(tok)
    }
  }

  parse_value()
}

.dcopf_parse_json <- function(text) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    jsonlite::fromJSON(
      text,
      simplifyVector = TRUE,
      simplifyDataFrame = FALSE,
      simplifyMatrix = TRUE
    )
  } else {
    .dcopf_parse_json_base(text)
  }
}

# ---- CSV Marshaling (`data.table::fwrite`) ----

.dcopf_normalize_nodal_names <- function(nms) {
  if (length(nms) != 2L) return(nms)
  low <- tolower(trimws(nms))
  bus_aliases <- c("bus", "bus_id")
  pd_aliases <- c("pd", "pd_mw", "demand_mw", "load_mw")
  if (low[[1L]] %in% bus_aliases && low[[2L]] %in% pd_aliases) {
    return(c("bus", "pd"))
  }
  if (low[[2L]] %in% bus_aliases && low[[1L]] %in% pd_aliases) {
    return(c("pd", "bus"))
  }
  nms
}

.dcopf_prepare_input_csv <- function(data) {
  if (is.null(data)) {
    return(list(path = NULL, is_temp = FALSE))
  }
  if (is.character(data) && length(data) == 1L) {
    csv_path <- path.expand(data)
    if (!file.exists(csv_path)) {
      stop(sprintf("Input CSV file not found: %s", csv_path), call. = FALSE)
    }
    return(list(path = csv_path, is_temp = FALSE))
  }

  df <- if (is.matrix(data)) {
    m <- as.data.frame(data, stringsAsFactors = FALSE)
    if (is.null(colnames(data)) && ncol(m) >= 2L) {
      names(m) <- c("y", paste0("x", seq_len(ncol(m) - 1L)))
    }
    m
  } else if (is.data.frame(data)) {
    data
  } else if (is.list(data)) {
    as.data.frame(data, stringsAsFactors = FALSE)
  } else {
    stop("`data` must be a CSV path, data.frame, data.table, matrix, list, or NULL.",
         call. = FALSE)
  }

  orig_names <- names(df)
  norm_names <- .dcopf_normalize_nodal_names(orig_names)
  if (!identical(orig_names, norm_names)) {
    df <- as.data.frame(df, stringsAsFactors = FALSE)
    names(df) <- norm_names
  }

  tmp_csv <- tempfile(pattern = "dcopf_in_", fileext = ".csv")
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df, file = tmp_csv)
  } else {
    utils::write.csv(df, file = tmp_csv, row.names = FALSE)
  }
  list(path = tmp_csv, is_temp = TRUE)
}

# ---- Subprocess Execution & Tidy Formatting ----

.dcopf_run_json <- function(args, bin = NULL, use_output_file = FALSE) {
  bin_path <- dcopf_find_bin(bin)
  tmp_json <- tempfile(pattern = "dcopf_out_", fileext = ".json")
  tmp_err <- tempfile(pattern = "dcopf_err_", fileext = ".log")
  on.exit(unlink(c(tmp_json, tmp_err)), add = TRUE)

  if (use_output_file) {
    status <- system2(
      bin_path,
      args = c(args, "--output", tmp_json),
      stdout = FALSE,
      stderr = tmp_err
    )
  } else {
    status <- system2(
      bin_path,
      args = args,
      stdout = tmp_json,
      stderr = tmp_err
    )
  }

  if (!identical(as.integer(status), 0L)) {
    err_lines <- if (file.exists(tmp_err)) readLines(tmp_err, warn = FALSE) else character(0)
    err_msg <- paste(err_lines, collapse = "\n")
    if (!nzchar(err_msg)) err_msg <- sprintf("exit code %s", as.character(status))
    stop(sprintf("dcopf failed (%s): %s", paste(args, collapse = " "), err_msg), call. = FALSE)
  }

  json_text <- paste(readLines(tmp_json, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .dcopf_parse_json(json_text)
}

.dcopf_scalar_summary_df <- function(x) {
  scalars <- list()
  for (nm in names(x)) {
    val <- x[[nm]]
    if (is.atomic(val) && length(val) == 1L && is.null(dim(val))) {
      scalars[[nm]] <- val
    }
  }
  if (length(scalars) == 0L) {
    return(data.frame())
  }
  as.data.frame(scalars, stringsAsFactors = FALSE)
}

.dcopf_ols_to_df <- function(ols, feature_names = NULL) {
  if (is.null(ols) || is.null(ols$coefficients)) {
    return(NULL)
  }
  k <- length(ols$coefficients)
  terms <- if (!is.null(feature_names) && length(feature_names) == k) {
    as.character(feature_names)
  } else if (k == 2L) {
    c("intercept", "system_load_mw")
  } else {
    c("intercept", paste0("x", seq_len(k - 1L)))
  }

  df <- data.frame(
    term = terms,
    estimate = as.numeric(ols$coefficients),
    se_analytic = as.numeric(ols$se_analytic),
    se_hc1 = as.numeric(ols$se_hc1_sandwich),
    se_hac = as.numeric(ols$se_newey_west_hac),
    t_stat = as.numeric(ols$t_stats),
    p_value = as.numeric(ols$p_values),
    stringsAsFactors = FALSE
  )
  if (!is.null(ols$se_cluster_cr1)) {
    df$se_cluster_cr1 <- as.numeric(ols$se_cluster_cr1)
  }
  df
}

# ---- Public User-Facing Functions ----

dcopf_version <- function(bin = NULL) {
  bin_path <- dcopf_find_bin(bin)
  out <- system2(bin_path, args = "version", stdout = TRUE, stderr = TRUE)
  trimws(paste(out, collapse = " "))
}

dcopf_ptdf <- function(grid = "ieee14", lodf = TRUE, matrices = TRUE, bin = NULL) {
  args <- c("ptdf", "--grid", as.character(grid)[[1L]], "--json")
  if (isTRUE(lodf)) args <- c(args, "--lodf")
  if (isTRUE(matrices)) args <- c(args, "--matrices")

  raw <- .dcopf_run_json(args, bin = bin, use_output_file = FALSE)
  res <- raw
  res$summary <- .dcopf_scalar_summary_df(raw)
  class(res) <- c("dcopf_result", "list")
  res
}

dcopf_solve <- function(grid = "ieee14",
                        n1 = FALSE,
                        method = "auto",
                        formulation = "ptdf",
                        bin = NULL) {
  args <- c(
    "solve",
    "--grid", as.character(grid)[[1L]],
    "--method", as.character(method)[[1L]],
    "--formulation", as.character(formulation)[[1L]],
    "--json"
  )
  if (isTRUE(n1)) args <- c(args, "--n1")

  raw <- .dcopf_run_json(args, bin = bin, use_output_file = FALSE)
  res <- raw
  res$summary <- .dcopf_scalar_summary_df(raw)
  class(res) <- c("dcopf_result", "list")
  res
}

dcopf_annual <- function(grid = "ieee14",
                         hours = 8760L,
                         threads = NULL,
                         n1 = FALSE,
                         seed = NULL,
                         bin = NULL) {
  args <- c(
    "annual",
    "--grid", as.character(grid)[[1L]],
    "--hours", as.character(as.integer(hours)),
    "--json"
  )
  if (!is.null(threads)) args <- c(args, "--threads", as.character(as.integer(threads)))
  if (isTRUE(n1)) args <- c(args, "--n1")
  if (!is.null(seed)) args <- c(args, "--seed", format(seed, scientific = FALSE, trim = TRUE))

  raw <- .dcopf_run_json(args, bin = bin, use_output_file = FALSE)
  res <- raw
  res$summary <- .dcopf_scalar_summary_df(raw)
  class(res) <- c("dcopf_result", "list")
  res
}

dcopf_estimate <- function(data = NULL,
                           grid = NULL,
                           eia923 = NULL,
                           hours = NULL,
                           threads = NULL,
                           n1 = FALSE,
                           seed = NULL,
                           bin = NULL) {
  inp <- .dcopf_prepare_input_csv(data)
  if (isTRUE(inp$is_temp)) {
    on.exit(unlink(inp$path), add = TRUE)
  }

  args <- c("estimate")
  if (!is.null(inp$path)) args <- c(args, "--input", inp$path)
  if (!is.null(eia923)) args <- c(args, "--eia923", path.expand(as.character(eia923)[[1L]]))
  if (!is.null(grid)) args <- c(args, "--grid", as.character(grid)[[1L]])
  if (!is.null(hours)) args <- c(args, "--hours", as.character(as.integer(hours)))
  if (!is.null(threads)) args <- c(args, "--threads", as.character(as.integer(threads)))
  if (isTRUE(n1)) args <- c(args, "--n1")
  if (!is.null(seed)) args <- c(args, "--seed", format(seed, scientific = FALSE, trim = TRUE))

  raw <- .dcopf_run_json(args, bin = bin, use_output_file = TRUE)
  res <- raw
  res$summary <- .dcopf_scalar_summary_df(raw)

  if (!is.null(raw$price_load_ols)) {
    res$ols_table <- .dcopf_ols_to_df(raw$price_load_ols)
  } else if (!is.null(raw$ols)) {
    res$ols_table <- .dcopf_ols_to_df(raw$ols, feature_names = raw$features)
  }

  if (!is.null(raw$solution)) {
    sol <- raw$solution
    res$solution_summary <- .dcopf_scalar_summary_df(sol)
    if (!is.null(sol$nodal_lmps)) {
      res$nodal_table <- data.frame(
        bus = seq_along(sol$nodal_lmps),
        lmp = as.numeric(sol$nodal_lmps),
        congestion = as.numeric(sol$nodal_congestion),
        stringsAsFactors = FALSE
      )
    }
    if (!is.null(sol$dispatch_mw)) {
      res$dispatch_table <- data.frame(
        generator = seq_along(sol$dispatch_mw),
        dispatch_mw = as.numeric(sol$dispatch_mw),
        stringsAsFactors = FALSE
      )
    }
    if (!is.null(sol$branch_flows_mw)) {
      res$flow_table <- data.frame(
        branch = seq_along(sol$branch_flows_mw),
        flow_mw = as.numeric(sol$branch_flows_mw),
        stringsAsFactors = FALSE
      )
    }
  }

  class(res) <- c("dcopf_result", "list")
  res
}

dcopf_parity <- function(data = NULL, grid = NULL, eia923 = NULL, bin = NULL) {
  inp <- .dcopf_prepare_input_csv(data)
  if (isTRUE(inp$is_temp)) {
    on.exit(unlink(inp$path), add = TRUE)
  }

  args <- c("parity")
  if (!is.null(inp$path)) args <- c(args, "--input", inp$path)
  if (!is.null(eia923)) args <- c(args, "--eia923", path.expand(as.character(eia923)[[1L]]))
  if (!is.null(grid)) args <- c(args, "--grid", as.character(grid)[[1L]])

  raw <- .dcopf_run_json(args, bin = bin, use_output_file = TRUE)
  res <- raw
  res$summary <- data.frame(
    grid = c(raw$ieee14$grid, raw$ieee30$grid),
    parity_pass_1e8 = c(raw$ieee14$parity_pass_1e8, raw$ieee30$parity_pass_1e8),
    ptdf_max_err = c(raw$ieee14$ptdf_vs_direct_flow_max_err, raw$ieee30$ptdf_vs_direct_flow_max_err),
    lodf_max_err = c(raw$ieee14$lodf_vs_direct_outage_max_err, raw$ieee30$lodf_vs_direct_outage_max_err),
    stringsAsFactors = FALSE
  )
  class(res) <- c("dcopf_result", "list")
  res
}

# Primary convenience alias: `dcopf(df, grid = "ieee30", threads = 4L)`.
dcopf <- dcopf_estimate

print.dcopf_result <- function(x, ...) {
  cat("<dcopf_result>\n")
  if (!is.null(x$summary) && is.data.frame(x$summary) && nrow(x$summary) > 0L) {
    print(x$summary, row.names = FALSE)
  }
  if (!is.null(x$ols_table) && is.data.frame(x$ols_table)) {
    cat("\nEconometric Inference:\n")
    print(x$ols_table, row.names = FALSE)
  }
  if (!is.null(x$ptdf_matrix) && is.matrix(x$ptdf_matrix)) {
    cat(sprintf("\nPTDF matrix: %d x %d", nrow(x$ptdf_matrix), ncol(x$ptdf_matrix)))
    if (!is.null(x$lodf_matrix) && is.matrix(x$lodf_matrix)) {
      cat(sprintf(" | LODF matrix: %d x %d", nrow(x$lodf_matrix), ncol(x$lodf_matrix)))
    }
    cat("\n")
  }
  invisible(x)
}

# ---- Runnable Example when Executed via `Rscript wrappers/r/dcopf.R` ----

if (sys.nframe() == 0L) {
  cat("Binary:", dcopf_find_bin(), "(", dcopf_version(), ")\n")

  p30 <- dcopf_ptdf("ieee30", lodf = TRUE)
  cat(sprintf(
    "IEEE 30-bus PTDF %dx%d, LODF %dx%d, islanding branches = %d\n",
    nrow(p30$ptdf_matrix), ncol(p30$ptdf_matrix),
    nrow(p30$lodf_matrix), ncol(p30$lodf_matrix),
    as.integer(p30$islanding_branches)
  ))

  hourly_df <- data.frame(
    hour = 0:23,
    load_scale = 0.85 + 0.30 * sin(seq(0, pi, length.out = 24)),
    solar_cf = pmax(0, sin(seq(0, pi, length.out = 24))),
    wind_cf = rep(0.5, 24)
  )
  est <- dcopf(hourly_df, grid = "ieee30", threads = 4L)
  print(est)
}
