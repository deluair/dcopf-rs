*! version 0.1.0  29dec2026
*! Zero-extra-crate Stata wrapper for the pure-Rust dcopf-rs CLI binary (dcopf)
*!
*! Syntax:
*!   dcopf [varlist] [if] [in] [, Grid(string) Mode(string) N1 Hours(integer 0)
*!       Threads(integer 0) Seed(string) Method(string) Formulation(string)
*!       Input(string) Eia923(string) Bin(string) LODF MATrices NOIsily
*!       Keepjson(string)]
*!
*! Modes:
*!   estimate (default) : exports [varlist] [if] [in] to a temp CSV (or uses
*!                        input() / built-in grid), runs `dcopf estimate` via
*!                        shell, and stores scalars/macros/matrices in e() & r().
*!   solve              : single-period DC-OPF / N-1 SC-DCOPF on grid().
*!   annual             : parallel multi-hour dispatch on grid().
*!   ptdf               : exact sparse PTDF (and optional N-1 LODF) matrices.
*!   parity             : IEEE 14/30 + optional CSV numerical parity suite.
*!
*! Examples:
*!   * 1. Estimate hourly dispatch & OLS/HAC/CR1 inference from data in memory:
*!   import delimited "benchmarks/data/parity.csv", clear
*!   dcopf, grid(ieee30) threads(4)
*!   display e(total_production_cost)
*!   display e(load_weighted_lmp_mean)
*!   matrix list e(b)
*!   matrix list e(se_hac)
*!   return list
*!
*!   * 2. Run directly on a CSV file or built-in network without loading data:
*!   dcopf, mode(solve) grid(ieee14) n1
*!   dcopf, mode(ptdf) grid(ieee30) lodf matrices
*!   dcopf, mode(annual) grid(ieee30) hours(8760) threads(8)
*!
*!   * 3. Tabular OLS with Analytic, HC1, and Newey-West HAC SEs:
*!   dcopf y x1 x2 if sample == 1

program define dcopf, eclass
    version 16.0

    syntax [varlist(numeric default=none)] [if] [in] [, ///
        Grid(string) ///
        Mode(string) ///
        N1 ///
        Hours(integer 0) ///
        Threads(integer 0) ///
        Seed(string) ///
        Method(string) ///
        Formulation(string) ///
        Input(string) ///
        Eia923(string) ///
        Bin(string) ///
        LODF ///
        MATrices ///
        NOIsily ///
        Keepjson(string) ///
    ]

    local orig_cmdline `"dcopf `0'"'

    * ---- 1. Validate mode ----
    if `"`mode'"' == "" {
        local mode "estimate"
    }
    local mode = lower(trim(`"`mode'"'))
    if !inlist(`"`mode'"', "estimate", "solve", "annual", "ptdf", "parity") {
        display as error `"dcopf: invalid mode(`mode'); expected estimate, solve, annual, ptdf, or parity"'
        exit 198
    }

    * ---- 2. Resolve compiled Rust binary (`dcopf` / `dcopf-cli`) ----
    local bin_path ""
    local env_bin : environment DCOPF_BIN
    local cargo_target : environment CARGO_TARGET_DIR
    local cwd `"`c(pwd)'"'
    local is_win = (`"`c(os)'"' == "Windows")

    if `"`bin'"' != "" {
        capture confirm file `"`bin'"'
        if _rc != 0 {
            display as error `"dcopf: explicit bin() not found: `bin'"'
            exit 601
        }
        local bin_path `"`bin'"'
    }
    else if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc != 0 {
            display as error `"dcopf: DCOPF_BIN not found: `env_bin'"'
            exit 601
        }
        local bin_path `"`env_bin'"'
    }
    else {
        local bnames "dcopf dcopf-cli"
        if `is_win' {
            local bnames "dcopf.exe dcopf-cli.exe dcopf dcopf-cli"
        }
        if `"`cargo_target'"' != "" {
            foreach prof in release debug {
                foreach nm of local bnames {
                    if `"`bin_path'"' == "" {
                        local cand `"`cargo_target'/`prof'/`nm'"'
                        capture confirm file `"`cand'"'
                        if _rc == 0 local bin_path `"`cand'"'
                    }
                }
            }
        }
        if `"`bin_path'"' == "" {
            local roots `""`cwd'""'
            capture quietly findfile dcopf.ado
            if _rc == 0 {
                local ado_norm = subinstr(`"`r(fn)'"', char(92), "/", .)
                local slash_pos = strrpos(`"`ado_norm'"', "/")
                if `slash_pos' > 1 {
                    local ado_dir = substr(`"`ado_norm'"', 1, `slash_pos' - 1)
                    local roots `""`ado_dir'/../.." "`cwd'""'
                }
            }
            foreach rt of local roots {
                foreach prof in release debug {
                    foreach nm of local bnames {
                        if `"`bin_path'"' == "" {
                            local cand `"`rt'/target/`prof'/`nm'"'
                            capture confirm file `"`cand'"'
                            if _rc == 0 local bin_path `"`cand'"'
                        }
                    }
                }
            }
        }
        if `"`bin_path'"' == "" {
            * Fall back to PATH lookup via shell (`dcopf`)
            local bin_path "dcopf"
        }
    }

    * ---- 3. Prepare temporary CSV / JSON / log paths ----
    tempfile tmp_csv tmp_json tmp_err tmp_rc
    local json_out `"`tmp_json'"'
    if `"`keepjson'"' != "" {
        local json_out `"`keepjson'"'
    }

    local input_path ""
    if `"`input'"' != "" {
        capture confirm file `"`input'"'
        if _rc != 0 {
            display as error `"dcopf: input() file not found: `input'"'
            exit 601
        }
        local input_path `"`input'"'
    }
    else if inlist(`"`mode'"', "estimate", "parity") {
        local has_data = (`c(k)' > 0 & _N > 0)
        if `"`varlist'"' != "" {
            quietly export delimited `varlist' `if' `in' using `"`tmp_csv'"', replace
            mata: _dcopf_normalize_csv_header(st_local("tmp_csv"))
            local input_path `"`tmp_csv'"'
        }
        else if `has_data' & `"`mode'"' == "estimate" {
            quietly export delimited `if' `in' using `"`tmp_csv'"', replace
            mata: _dcopf_normalize_csv_header(st_local("tmp_csv"))
            local input_path `"`tmp_csv'"'
        }
    }

    * ---- 4. Assemble CLI arguments ----
    local cli_args `"`mode'"'
    local uses_output_flag = inlist(`"`mode'"', "estimate", "parity")

    if inlist(`"`mode'"', "estimate", "parity") {
        if `"`input_path'"' != "" {
            local cli_args `"`cli_args' --input "`input_path'""'
        }
        if `"`eia923'"' != "" {
            local cli_args `"`cli_args' --eia923 "`eia923'""'
        }
    }

    if `"`grid'"' != "" {
        local cli_args `"`cli_args' --grid `grid'"'
    }
    else if inlist(`"`mode'"', "solve", "annual", "ptdf") {
        local cli_args `"`cli_args' --grid ieee14"'
    }

    if "`n1'" != "" & inlist(`"`mode'"', "estimate", "solve", "annual") {
        local cli_args `"`cli_args' --n1"'
    }
    if `hours' > 0 & inlist(`"`mode'"', "estimate", "annual") {
        local cli_args `"`cli_args' --hours `hours'"'
    }
    if `threads' > 0 & inlist(`"`mode'"', "estimate", "annual") {
        local cli_args `"`cli_args' --threads `threads'"'
    }
    if `"`seed'"' != "" & inlist(`"`mode'"', "estimate", "annual") {
        local cli_args `"`cli_args' --seed `seed'"'
    }
    if `"`method'"' != "" & `"`mode'"' == "solve" {
        local cli_args `"`cli_args' --method `method'"'
    }
    if `"`formulation'"' != "" & `"`mode'"' == "solve" {
        local cli_args `"`cli_args' --formulation `formulation'"'
    }
    if `"`mode'"' == "ptdf" {
        if "`lodf'" != "" local cli_args `"`cli_args' --lodf"'
        if "`matrices'" != "" local cli_args `"`cli_args' --matrices"'
    }

    if `uses_output_flag' {
        local cli_args `"`cli_args' --output "`json_out'""'
    }
    else {
        local cli_args `"`cli_args' --json"'
    }

    * ---- 5. Execute compiled Rust binary via Stata `shell` ----
    if `is_win' {
        if `uses_output_flag' {
            local sh_cmd `""`bin_path'" `cli_args' > NUL 2> "`tmp_err'" & echo %ERRORLEVEL% > "`tmp_rc'""'
        }
        else {
            local sh_cmd `""`bin_path'" `cli_args' > "`json_out'" 2> "`tmp_err'" & echo %ERRORLEVEL% > "`tmp_rc'""'
        }
    }
    else {
        if `uses_output_flag' {
            local sh_cmd `""`bin_path'" `cli_args' > /dev/null 2> "`tmp_err'"; printf '%s\n' $? > "`tmp_rc'""'
        }
        else {
            local sh_cmd `""`bin_path'" `cli_args' > "`json_out'" 2> "`tmp_err'"; printf '%s\n' $? > "`tmp_rc'""'
        }
    }

    if "`noisily'" != "" {
        display as text `"Running: `bin_path' `cli_args'"'
        shell `sh_cmd'
    }
    else {
        quietly shell `sh_cmd'
    }

    * Check shell exit code and error log
    local exit_code = 1
    capture confirm file `"`tmp_rc'"'
    if _rc == 0 {
        tempname fh_rc
        file open `fh_rc' using `"`tmp_rc'"', read text
        file read `fh_rc' rc_line
        file close `fh_rc'
        local exit_code = real(trim(`"`rc_line'"'))
        if missing(`exit_code') local exit_code = 1
    }

    capture confirm file `"`json_out'"'
    local json_ok = (_rc == 0)

    if `exit_code' != 0 | !`json_ok' {
        display as error `"dcopf: Rust binary returned exit code `exit_code'"'
        capture confirm file `"`tmp_err'"'
        if _rc == 0 {
            tempname fh_err
            file open `fh_err' using `"`tmp_err'"', read text
            file read `fh_err' err_line
            while r(eof) == 0 {
                display as error `"`err_line'"'
                file read `fh_err' err_line
            }
            file close `fh_err'
        }
        display as error "Hint: build the binary with `cargo build --release` or pass bin(/path/to/dcopf)."
        exit 198
    }

    * ---- 6. Parse JSON output in pure Mata and store into e() ----
    ereturn clear
    ereturn local cmd "dcopf"
    ereturn local subcmd `"`mode'"'
    ereturn local cmdline `"`orig_cmdline'"'
    ereturn local binary `"`bin_path'"'

    mata: _dcopf_parse_and_store(st_local("json_out"))

    * ---- 7. Display concise summary ----
    _dcopf_display_summary

    * ---- 8. Mirror e() scalars/macros/matrices into r() as final step ----
    _dcopf_copy_e_to_r
end


* ---- Helper: concise summary display ----
program define _dcopf_display_summary
    version 16.0
    local show_mode `"`e(mode)'"'
    if `"`show_mode'"' == "" local show_mode `"`e(subcmd)'"'
    display as text ""
    display as text "dcopf-rs (Pure-Rust Engine)" _col(40) "Mode : " as result `"`show_mode'"'
    if `"`e(grid)'"' != "" {
        display as text _col(40) "Grid : " as result `"`e(grid)'"'
    }
    display as text "{hline 66}"

    if !missing(e(total_production_cost)) {
        display as text "Total production cost ($)" _col(36) as result %16.4f e(total_production_cost)
    }
    if !missing(e(total_cost)) {
        display as text "Total dispatch cost ($/h)" _col(36) as result %16.4f e(total_cost)
    }
    if !missing(e(load_weighted_lmp_mean)) {
        display as text "Load-weighted LMP mean ($/MWh)" _col(36) as result %16.6f e(load_weighted_lmp_mean)
    }
    else if !missing(e(load_weighted_lmp)) {
        display as text "Load-weighted LMP ($/MWh)" _col(36) as result %16.6f e(load_weighted_lmp)
    }
    if !missing(e(total_congestion_rent)) {
        display as text "Total congestion rent ($)" _col(36) as result %16.4f e(total_congestion_rent)
    }
    else if !missing(e(congestion_rent)) {
        display as text "Congestion rent ($/h)" _col(36) as result %16.4f e(congestion_rent)
    }
    if !missing(e(hours)) {
        display as text "Hours solved" _col(36) as result %16.0f e(hours)
    }
    if !missing(e(congested_hours)) {
        display as text "Congested hours" _col(36) as result %16.0f e(congested_hours)
    }
    if !missing(e(branches)) & !missing(e(buses)) {
        display as text "Network dimensions (L x N)" _col(36) as result %7.0f e(branches) " x " %-6.0f e(buses)
    }
    if !missing(e(r2)) {
        display as text "OLS R-squared (N = " as result %6.0f e(N) as text ")" _col(36) as result %16.6f e(r2)
    }
    if !missing(e(elapsed_ms)) {
        display as text "Rust elapsed time (ms)" _col(36) as result %16.3f e(elapsed_ms)
    }
    else if !missing(e(elapsed_secs)) {
        display as text "Rust elapsed time (s)" _col(36) as result %16.6f e(elapsed_secs)
    }
    display as text "{hline 66}"
end


* ---- Helper: mirror e() scalars, macros, and matrices into r() ----
program define _dcopf_copy_e_to_r, rclass
    version 16.0
    local escalars : e(scalars)
    foreach s of local escalars {
        return scalar `s' = e(`s')
    }
    local emacros : e(macros)
    foreach m of local emacros {
        return local `m' `"`e(`m')'"'
    }
    local emats : e(matrices)
    foreach M of local emats {
        tempname tmpM
        matrix `tmpM' = e(`M')
        return matrix `M' = `tmpM'
    }
end


* ---- Pure Built-In Mata JSON Parser & CSV Header Normalizer ----
mata:

void _dcopf_normalize_csv_header(string scalar csv_path)
{
    string colvector lines
    string rowvector cols
    string scalar hdr, c1, c2
    real scalar fh, i, is_b1, is_p1, is_b2, is_p2

    lines = cat(csv_path)
    if (rows(lines) < 1) return

    hdr = subinstr(lines[1], char(13), "", .)
    cols = tokens(subinstr(hdr, ",", " "))
    if (cols(cols) != 2) return

    c1 = strlower(strtrim(cols[1]))
    c2 = strlower(strtrim(cols[2]))
    is_b1 = (c1 == "bus" | c1 == "bus_id")
    is_p1 = (c1 == "pd" | c1 == "pd_mw" | c1 == "demand_mw" | c1 == "load_mw")
    is_b2 = (c2 == "bus" | c2 == "bus_id")
    is_p2 = (c2 == "pd" | c2 == "pd_mw" | c2 == "demand_mw" | c2 == "load_mw")

    if ((is_b1 & is_p2) | (is_p1 & is_b2)) {
        lines[1] = (is_b1 ? "bus,pd" : "pd,bus")
        unlink(csv_path)
        fh = fopen(csv_path, "w")
        for (i = 1; i <= rows(lines); i++) {
            fput(fh, subinstr(lines[i], char(13), "", .))
        }
        fclose(fh)
    }
}

string scalar _dcopf_map_stata_name(string scalar full_key)
{
    string scalar s, out, ch
    real scalar i, n, code

    /* Explicit <= 32-char idiomatic Stata estimation names */
    if (full_key == "price_load_ols.coefficients" | full_key == "ols.coefficients") return("b")
    if (full_key == "price_load_ols.se_analytic" | full_key == "ols.se_analytic") return("se_analytic")
    if (full_key == "price_load_ols.se_hc1_sandwich" | full_key == "ols.se_hc1_sandwich") return("se_hc1")
    if (full_key == "price_load_ols.se_newey_west_hac" | full_key == "ols.se_newey_west_hac") return("se_hac")
    if (full_key == "price_load_ols.se_cluster_cr1" | full_key == "ols.se_cluster_cr1") return("se_cr1")
    if (full_key == "price_load_ols.t_stats" | full_key == "ols.t_stats") return("t_stats")
    if (full_key == "price_load_ols.p_values" | full_key == "ols.p_values") return("p_values")
    if (full_key == "price_load_ols.num_obs" | full_key == "ols.num_obs") return("N")
    if (full_key == "price_load_ols.num_params" | full_key == "ols.num_params") return("df_m")
    if (full_key == "price_load_ols.residual_dof" | full_key == "ols.residual_dof") return("df_r")
    if (full_key == "price_load_ols.r_squared" | full_key == "ols.r_squared") return("r2")
    if (full_key == "price_load_ols.adj_r_squared" | full_key == "ols.adj_r_squared") return("r2_a")
    if (full_key == "price_load_ols.f_stat" | full_key == "ols.f_stat") return("F")
    if (full_key == "price_load_ols.f_p_value" | full_key == "ols.f_p_value") return("F_p")
    if (full_key == "price_load_ols.wald_chi2_stat" | full_key == "ols.wald_chi2_stat") return("chi2")
    if (full_key == "price_load_ols.wald_chi2_p_value" | full_key == "ols.wald_chi2_p_value") return("chi2_p")
    if (full_key == "price_load_ols.num_clusters" | full_key == "ols.num_clusters") return("N_clust")

    if (full_key == "ptdf_matrix") return("ptdf")
    if (full_key == "lodf_matrix") return("lodf")

    if (full_key == "solution.total_cost") return("total_cost")
    if (full_key == "solution.system_energy_price") return("system_energy_price")
    if (full_key == "solution.load_weighted_lmp") return("load_weighted_lmp")
    if (full_key == "solution.min_lmp") return("min_lmp")
    if (full_key == "solution.max_lmp") return("max_lmp")
    if (full_key == "solution.total_load_payment") return("total_load_payment")
    if (full_key == "solution.total_generator_revenue") return("total_generator_revenue")
    if (full_key == "solution.producer_surplus") return("producer_surplus")
    if (full_key == "solution.congestion_rent") return("congestion_rent")
    if (full_key == "solution.merchandising_surplus_shadow") return("ms_shadow")
    if (full_key == "solution.merchandising_surplus_error") return("ms_error")
    if (full_key == "solution.power_balance_error_mw") return("pb_error")
    if (full_key == "solution.max_base_flow_violation_mw") return("max_base_flow_viol")
    if (full_key == "solution.max_n1_flow_violation_mw") return("max_n1_flow_viol")
    if (full_key == "solution.binding_constraints_count") return("binding_constraints")
    if (full_key == "solution.cut_rounds") return("cut_rounds")
    if (full_key == "solution.lp_iterations") return("lp_iters")
    if (full_key == "solution.dispatch_mw") return("dispatch_mw")
    if (full_key == "solution.branch_flows_mw") return("branch_flows_mw")
    if (full_key == "solution.nodal_lmps") return("nodal_lmps")
    if (full_key == "solution.nodal_congestion") return("nodal_congestion")

    if (full_key == "base_dcopf.total_cost") return("base_total_cost")
    if (full_key == "base_dcopf.load_weighted_lmp") return("base_lw_lmp")
    if (full_key == "base_dcopf.congestion_rent") return("base_cong_rent")
    if (full_key == "base_dcopf.merchandising_surplus_error") return("base_ms_error")
    if (full_key == "n1_sc_dcopf.total_cost") return("n1_total_cost")
    if (full_key == "n1_sc_dcopf.load_weighted_lmp") return("n1_lw_lmp")
    if (full_key == "n1_sc_dcopf.congestion_rent") return("n1_cong_rent")
    if (full_key == "n1_sc_dcopf.merchandising_surplus_error") return("n1_ms_error")

    if (full_key == "annual_dispatch.hours") return("ann_hours")
    if (full_key == "annual_dispatch.threads") return("ann_threads")
    if (full_key == "annual_dispatch.total_production_cost") return("ann_total_cost")
    if (full_key == "annual_dispatch.total_congestion_rent") return("ann_cong_rent")
    if (full_key == "annual_dispatch.congested_hours") return("ann_congested_hours")
    if (full_key == "annual_dispatch.load_weighted_lmp_mean") return("ann_lw_lmp_mean")
    if (full_key == "annual_dispatch.load_weighted_lmp_std") return("ann_lw_lmp_std")
    if (full_key == "annual_dispatch.time_weighted_lmp_mean") return("ann_tw_lmp_mean")
    if (full_key == "annual_dispatch.lmp_p50") return("ann_lmp_p50")
    if (full_key == "annual_dispatch.lmp_p95") return("ann_lmp_p95")

    if (full_key == "ieee14.parity_pass_1e8") return("ieee14_parity_pass")
    if (full_key == "ieee30.parity_pass_1e8") return("ieee30_parity_pass")
    if (full_key == "ieee14.ptdf_vs_direct_flow_max_err") return("ieee14_ptdf_err")
    if (full_key == "ieee30.ptdf_vs_direct_flow_max_err") return("ieee30_ptdf_err")
    if (full_key == "ieee14.lodf_vs_direct_outage_max_err") return("ieee14_lodf_err")
    if (full_key == "ieee30.lodf_vs_direct_outage_max_err") return("ieee30_lodf_err")

    /* Generic sanitizer: keep [A-Za-z0-9_], max 32 chars */
    s = subinstr(full_key, ".", "_")
    n = strlen(s)
    out = ""
    for (i = 1; i <= n; i++) {
        ch = substr(s, i, 1)
        code = ascii(ch)
        if ((code >= 48 & code <= 57) | (code >= 65 & code <= 90) | ///
            (code >= 97 & code <= 122) | code == 95) {
            out = out + ch
        }
        else {
            out = out + "_"
        }
    }
    if (strlen(out) == 0) out = "v"
    code = ascii(substr(out, 1, 1))
    if (code >= 48 & code <= 57) out = "_" + out
    if (strlen(out) > 32) out = substr(out, 1, 32)
    return(out)
}

void _dcopf_tokenize_json(
    string scalar txt,
    string colvector toks,
    real colvector kinds,
    real scalar nt
)
{
    real scalar n, i, cap, code, start, j
    string scalar ch, nxt, sbuf

    n = strlen(txt)
    cap = 512
    toks = J(cap, 1, "")
    kinds = J(cap, 1, 0)
    nt = 0
    i = 1

    while (i <= n) {
        ch = substr(txt, i, 1)
        code = ascii(ch)

        /* Skip ASCII whitespace */
        if (code == 32 | code == 9 | code == 10 | code == 13) {
            i = i + 1
            continue
        }

        if (nt >= cap) {
            cap = cap * 2
            toks = toks \ J(cap - rows(toks), 1, "")
            kinds = kinds \ J(cap - rows(kinds), 1, 0)
        }

        if (ch == "{") {
            nt = nt + 1; toks[nt] = "{"; kinds[nt] = 1; i = i + 1
        }
        else if (ch == "}") {
            nt = nt + 1; toks[nt] = "}"; kinds[nt] = 2; i = i + 1
        }
        else if (ch == "[") {
            nt = nt + 1; toks[nt] = "["; kinds[nt] = 3; i = i + 1
        }
        else if (ch == "]") {
            nt = nt + 1; toks[nt] = "]"; kinds[nt] = 4; i = i + 1
        }
        else if (ch == ":") {
            nt = nt + 1; toks[nt] = ":"; kinds[nt] = 5; i = i + 1
        }
        else if (ch == ",") {
            nt = nt + 1; toks[nt] = ","; kinds[nt] = 6; i = i + 1
        }
        else if (ch == char(34)) {
            /* Quoted JSON string */
            i = i + 1
            sbuf = ""
            while (i <= n) {
                ch = substr(txt, i, 1)
                if (ch == char(34)) {
                    i = i + 1
                    break
                }
                if (ch == char(92) & i < n) {
                    nxt = substr(txt, i + 1, 1)
                    if (nxt == "n") sbuf = sbuf + char(10)
                    else if (nxt == "r") sbuf = sbuf + char(13)
                    else if (nxt == "t") sbuf = sbuf + char(9)
                    else sbuf = sbuf + nxt
                    i = i + 2
                }
                else {
                    sbuf = sbuf + ch
                    i = i + 1
                }
            }
            nt = nt + 1; toks[nt] = sbuf; kinds[nt] = 7
        }
        else if (ch == "t" & substr(txt, i, 4) == "true") {
            nt = nt + 1; toks[nt] = "1"; kinds[nt] = 9; i = i + 4
        }
        else if (ch == "f" & substr(txt, i, 5) == "false") {
            nt = nt + 1; toks[nt] = "0"; kinds[nt] = 10; i = i + 5
        }
        else if (ch == "n" & substr(txt, i, 4) == "null") {
            nt = nt + 1; toks[nt] = ""; kinds[nt] = 11; i = i + 4
        }
        else {
            /* Numeric literal */
            start = i
            j = i
            while (j <= n) {
                ch = substr(txt, j, 1)
                code = ascii(ch)
                if ((code >= 48 & code <= 57) | ch == "-" | ch == "+" | ///
                    ch == "." | ch == "e" | ch == "E") {
                    j = j + 1
                }
                else {
                    break
                }
            }
            if (j == start) {
                i = i + 1
            }
            else {
                nt = nt + 1
                toks[nt] = substr(txt, start, j - start)
                kinds[nt] = 8
                i = j
            }
        }
    }

    if (nt > 0) {
        toks = toks[1::nt]
        kinds = kinds[1::nt]
    }
}

real scalar _dcopf_skip_value(
    real colvector kinds,
    real scalar nt,
    real scalar pos
)
{
    real scalar depth

    if (pos > nt) return(pos)
    if (kinds[pos] == 1 | kinds[pos] == 3) {
        depth = 0
        while (pos <= nt) {
            if (kinds[pos] == 1 | kinds[pos] == 3) depth = depth + 1
            else if (kinds[pos] == 2 | kinds[pos] == 4) depth = depth - 1
            pos = pos + 1
            if (depth == 0) break
        }
        return(pos)
    }
    return(pos + 1)
}

real scalar _dcopf_handle_array(
    string colvector toks,
    real colvector kinds,
    real scalar nt,
    real scalar pos,
    string scalar full_key
)
{
    real scalar p, count, nrows, ncols, r, c, ok2d, cur_c, depth
    string scalar sname, joined
    real rowvector vec
    real matrix mat

    /* Consume '[' */
    pos = pos + 1
    if (pos > nt) return(pos)
    if (kinds[pos] == 4) return(pos + 1)

    sname = _dcopf_map_stata_name(full_key)

    /* Case 1: 1D numeric or boolean array */
    if (kinds[pos] == 8 | kinds[pos] == 9 | kinds[pos] == 10) {
        p = pos
        count = 0
        while (p <= nt & kinds[p] != 4) {
            if (kinds[p] == 8 | kinds[p] == 9 | kinds[p] == 10) {
                count = count + 1
            }
            else if (kinds[p] != 6) {
                /* Non-homogeneous array: skip cleanly */
                return(_dcopf_skip_value(kinds, nt, pos - 1))
            }
            p = p + 1
        }
        vec = J(1, count, 0.0)
        c = 0
        while (pos <= nt & kinds[pos] != 4) {
            if (kinds[pos] == 8) {
                c = c + 1; vec[1, c] = strtoreal(toks[pos])
            }
            else if (kinds[pos] == 9) {
                c = c + 1; vec[1, c] = 1.0
            }
            else if (kinds[pos] == 10) {
                c = c + 1; vec[1, c] = 0.0
            }
            pos = pos + 1
        }
        if (pos <= nt & kinds[pos] == 4) pos = pos + 1
        st_matrix("e(" + sname + ")", vec)
        return(pos)
    }

    /* Case 2: 1D string array (e.g., features) */
    if (kinds[pos] == 7) {
        joined = ""
        while (pos <= nt & kinds[pos] != 4) {
            if (kinds[pos] == 7) {
                joined = (joined == "" ? toks[pos] : joined + " " + toks[pos])
            }
            else if (kinds[pos] != 6) {
                return(_dcopf_skip_value(kinds, nt, pos - 1))
            }
            pos = pos + 1
        }
        if (pos <= nt & kinds[pos] == 4) pos = pos + 1
        st_global("e(" + sname + ")", joined)
        return(pos)
    }

    /* Case 3: 2D homogeneous numeric matrix (e.g., ptdf_matrix, lodf_matrix) */
    if (kinds[pos] == 3) {
        p = pos
        nrows = 0
        ncols = -1
        ok2d = 1
        while (p <= nt & kinds[p] != 4) {
            if (kinds[p] == 3) {
                p = p + 1
                cur_c = 0
                while (p <= nt & kinds[p] != 4) {
                    if (kinds[p] == 8 | kinds[p] == 9 | kinds[p] == 10) {
                        cur_c = cur_c + 1
                    }
                    else if (kinds[p] != 6) {
                        ok2d = 0
                        break
                    }
                    p = p + 1
                }
                if (!ok2d | p > nt | kinds[p] != 4) {
                    ok2d = 0
                    break
                }
                if (ncols == -1) ncols = cur_c
                else if (cur_c != ncols) {
                    ok2d = 0
                    break
                }
                nrows = nrows + 1
                p = p + 1
            }
            else if (kinds[p] == 6) {
                p = p + 1
            }
            else {
                ok2d = 0
                break
            }
        }
        if (ok2d & nrows > 0 & ncols > 0) {
            mat = J(nrows, ncols, 0.0)
            r = 0
            while (pos <= nt & kinds[pos] != 4) {
                if (kinds[pos] == 3) {
                    r = r + 1
                    pos = pos + 1
                    c = 0
                    while (pos <= nt & kinds[pos] != 4) {
                        if (kinds[pos] == 8) {
                            c = c + 1; mat[r, c] = strtoreal(toks[pos])
                        }
                        else if (kinds[pos] == 9) {
                            c = c + 1; mat[r, c] = 1.0
                        }
                        else if (kinds[pos] == 10) {
                            c = c + 1; mat[r, c] = 0.0
                        }
                        pos = pos + 1
                    }
                    if (pos <= nt & kinds[pos] == 4) pos = pos + 1
                }
                else {
                    pos = pos + 1
                }
            }
            if (pos <= nt & kinds[pos] == 4) pos = pos + 1
            st_matrix("e(" + sname + ")", mat)
            return(pos)
        }
    }

    /* Fallback: skip unknown nested array cleanly */
    depth = 1
    while (pos <= nt & depth > 0) {
        if (kinds[pos] == 3) depth = depth + 1
        else if (kinds[pos] == 4) depth = depth - 1
        pos = pos + 1
    }
    return(pos)
}

real scalar _dcopf_walk_object(
    string colvector toks,
    real colvector kinds,
    real scalar nt,
    real scalar pos,
    string scalar prefix
)
{
    string scalar key, full_key, sname
    real scalar val

    if (pos > nt | kinds[pos] != 1) return(pos)
    pos = pos + 1
    if (pos <= nt & kinds[pos] == 2) return(pos + 1)

    while (pos <= nt) {
        if (kinds[pos] != 7) break
        key = toks[pos]
        pos = pos + 1
        if (pos > nt | kinds[pos] != 5) break
        pos = pos + 1
        if (pos > nt) break

        full_key = (prefix == "" ? key : prefix + "." + key)
        if (kinds[pos] == 1) {
            /* Keep parity sub-solutions concise to stay well inside Stata limits */
            if (strpos(full_key, ".base_dcopf") > 0 | strpos(full_key, ".n1_sc_dcopf") > 0) {
                pos = _dcopf_skip_value(kinds, nt, pos)
            }
            else {
                pos = _dcopf_walk_object(toks, kinds, nt, pos, full_key)
            }
        }
        else if (kinds[pos] == 3) {
            pos = _dcopf_handle_array(toks, kinds, nt, pos, full_key)
        }
        else if (kinds[pos] == 8) {
            val = strtoreal(toks[pos])
            sname = _dcopf_map_stata_name(full_key)
            st_numscalar("e(" + sname + ")", val)
            pos = pos + 1
        }
        else if (kinds[pos] == 9 | kinds[pos] == 10) {
            val = (kinds[pos] == 9 ? 1.0 : 0.0)
            sname = _dcopf_map_stata_name(full_key)
            st_numscalar("e(" + sname + ")", val)
            pos = pos + 1
        }
        else if (kinds[pos] == 7) {
            sname = _dcopf_map_stata_name(full_key)
            st_global("e(" + sname + ")", toks[pos])
            pos = pos + 1
        }
        else if (kinds[pos] == 11) {
            pos = pos + 1
        }
        else {
            pos = pos + 1
        }

        if (pos <= nt & kinds[pos] == 6) {
            pos = pos + 1
        }
        else if (pos <= nt & kinds[pos] == 2) {
            pos = pos + 1
            break
        }
        else {
            break
        }
    }

    return(pos)
}

void _dcopf_label_ols_matrices()
{
    real matrix b
    real scalar k, i
    string colvector cnames
    string rowvector feats, mnames
    string matrix stripe
    string scalar feat_str

    b = st_matrix("e(b)")
    if (rows(b) == 0 | cols(b) == 0) return

    k = cols(b)
    feat_str = strtrim(st_global("e(features)"))
    feats = tokens(feat_str)
    if (cols(feats) == k) {
        cnames = feats'
    }
    else if (k == 2) {
        cnames = ("intercept" \ "system_load_mw")
    }
    else {
        cnames = J(k, 1, "")
        cnames[1] = "intercept"
        for (i = 2; i <= k; i++) {
            cnames[i] = "x" + strofreal(i - 1)
        }
    }

    stripe = (J(k, 1, ""), cnames)
    mnames = ("b", "se_analytic", "se_hc1", "se_hac", "se_cr1", "t_stats", "p_values")
    for (i = 1; i <= cols(mnames); i++) {
        if (rows(st_matrix("e(" + mnames[i] + ")")) == 1 & ///
            cols(st_matrix("e(" + mnames[i] + ")")) == k) {
            st_matrixcolstripe("e(" + mnames[i] + ")", stripe)
        }
    }
}

void _dcopf_parse_and_store(string scalar json_path)
{
    string colvector lines, toks
    real colvector kinds
    string scalar txt
    real scalar nt

    lines = cat(json_path)
    if (rows(lines) == 0) {
        errprintf("dcopf: empty JSON payload in %s\n", json_path)
        _error(601)
    }
    txt = invtokens(lines', " ")

    toks = J(0, 1, "")
    kinds = J(0, 1, 0)
    nt = 0
    _dcopf_tokenize_json(txt, toks, kinds, nt)
    if (nt == 0 | kinds[1] != 1) {
        errprintf("dcopf: failed to parse JSON object from %s\n", json_path)
        _error(601)
    }

    (void) _dcopf_walk_object(toks, kinds, nt, 1, "")
    _dcopf_label_ols_matrices()
}

end
