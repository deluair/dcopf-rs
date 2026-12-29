*! bench_stata.do — Independent StataNow 19.5 SE reference oracle & benchmark for dcopf-rs.
*! Implements from primary mathematical definitions (docs/MATH_SPEC.md & benchmarks/bench_python.py):
*!   - Exact DC susceptance assembly, Cholesky/LU factorization, PTDF, Tarjan multigraph
*!     bridge detection, and N-1 LODF matrices (IEEE 14-, 30-, and 118-bus test networks)
*!   - Two-phase bounded-variable Revised Simplex LP solver (Harris two-pass ratio test +
*!     Bland cycling guard) with iterative lazy N-1 contingency cutting planes
*!   - Exact Schweppe (1988) LMP = System Energy + Congestion decomposition & Hogan (1992)
*!     merchandising surplus audit
*!   - Multi-hour dispatch on parity.csv (168h) & scale.csv (8,760h) with reliability-weighted
*!     moments and OLS (Analytic, HC1, Newey-West Bartlett HAC, CR1 cluster) inference
*!   - Cross-checks using built-in Mata LinearProgram() and Stata regress / newey commands
*!   - Real U.S. EIA Form 860/923 empirical calibration when $REAL_DATA_DIR is available

clear all
set more off
set seed 42
set type double
timer clear

* ---------------------------------------------------------------------------
* Mata Reference Engine (Pure Built-In Mata, Zero External Packages)
* ---------------------------------------------------------------------------
mata:
mata set matastrict on

// ---------- JSON Buffer Utilities ----------

struct JsonBuf {
    string colvector lines
    real scalar n
    real scalar cap
}

struct JsonBuf scalar jb_init()
{
    struct JsonBuf scalar jb
    jb.cap = 256
    jb.lines = J(jb.cap, 1, "")
    jb.n = 0
    return(jb)
}

void jb_add(struct JsonBuf scalar jb, string scalar line)
{
    if (jb.n >= jb.cap) {
        jb.cap = jb.cap * 2
        jb.lines = jb.lines \ J(jb.cap - rows(jb.lines), 1, "")
    }
    jb.n = jb.n + 1
    jb.lines[jb.n] = line
}

string scalar json_esc(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    return(`"""' + out + `"""')
}

string scalar json_num(real scalar x)
{
    real scalar v
    if (missing(x)) return("null")
    v = (x == 0.0) ? 0.0 : x
    return(strtrim(sprintf("%25.17e", v)))
}

string scalar json_int(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(sprintf("%20.0f", round(x))))
}

string scalar json_bool(real scalar b)
{
    return(b != 0 ? "true" : "false")
}

void jb_write_num_vec(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                      real vector v, real scalar comma)
{
    real scalar n, i
    string scalar line, sep, c
    n = length(v)
    c = (comma != 0) ? "," : ""
    if (n == 0) {
        jb_add(jb, ind + json_esc(key) + ": []" + c)
        return
    }
    jb_add(jb, ind + json_esc(key) + ": [")
    line = ind + "  "
    for (i = 1; i <= n; i++) {
        sep = (i < n) ? ", " : ""
        line = line + json_num(v[i]) + sep
        if (i == n || mod(i, 6) == 0) {
            jb_add(jb, line)
            line = ind + "  "
        }
    }
    jb_add(jb, ind + "]" + c)
}

void jb_write_bool_vec(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                       real vector v, real scalar comma)
{
    real scalar n, i
    string scalar line, sep, c
    n = length(v)
    c = (comma != 0) ? "," : ""
    jb_add(jb, ind + json_esc(key) + ": [")
    line = ind + "  "
    for (i = 1; i <= n; i++) {
        sep = (i < n) ? ", " : ""
        line = line + json_bool(v[i]) + sep
        if (i == n || mod(i, 12) == 0) {
            jb_add(jb, line)
            line = ind + "  "
        }
    }
    jb_add(jb, ind + "]" + c)
}

void jb_write_mat(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                  real matrix M, real scalar comma)
{
    real scalar nr, nc, r, col_i
    string scalar line, sep, r_tail, c
    nr = rows(M)
    nc = cols(M)
    c = (comma != 0) ? "," : ""
    jb_add(jb, ind + json_esc(key) + ": [")
    for (r = 1; r <= nr; r++) {
        r_tail = (r < nr) ? "," : ""
        jb_add(jb, ind + "  [")
        line = ind + "    "
        for (col_i = 1; col_i <= nc; col_i++) {
            sep = (col_i < nc) ? ", " : ""
            line = line + json_num(M[r, col_i]) + sep
            if (col_i == nc || mod(col_i, 6) == 0) {
                jb_add(jb, line)
                line = ind + "    "
            }
        }
        jb_add(jb, ind + "  ]" + r_tail)
    }
    jb_add(jb, ind + "]" + c)
}

// ---------- Data Structures ----------

struct GridSpec {
    string scalar name
    real scalar base_mva
    real scalar slack_bus_id
    real matrix buses       // N x 2: (id, pd_mw)
    real matrix branches    // L x 9: (from_bus, to_bus, r_pu, x_pu, tap, shift_deg, rate_a, rate_b, rate_c)
    real matrix generators  // G x 3: (bus_id, p_min_mw, p_max_mw, mc) -> G x 4
    string colvector fuels  // G x 1
}

struct GridModel {
    string scalar name
    real scalar n
    real scalar l
    real scalar g
    real scalar slack_idx   // 1-based index
    real colvector pd_base
    real colvector rate_a
    real colvector rate_emerg
    real matrix H
    real matrix H_g
    real colvector f_shift
    real colvector p_shift
    real matrix LODF
    real colvector is_islanding
    real colvector gen_bus_idx
    real matrix C_g
    real colvector p_min
    real colvector p_max
    real colvector mc
    string colvector fuels
    real scalar ptdf_max_res
    real scalar ptdf_vs_direct_err
    real scalar lodf_vs_direct_err
}

struct LpResult {
    real scalar status      // 0 = optimal, 1 = infeasible, 2 = unbounded, 3 = max_iter
    real colvector x
    real scalar obj
    real colvector pi       // duals (1 x m)' = c_B' * B_inv
    real scalar iters
}

struct DcOpfSol {
    real scalar total_cost
    real scalar system_energy_price
    real scalar load_weighted_lmp
    real scalar min_lmp
    real scalar max_lmp
    real scalar total_load_payment
    real scalar total_generator_revenue
    real scalar producer_surplus
    real scalar congestion_rent
    real scalar merchandising_surplus_shadow
    real scalar merchandising_surplus_error
    real scalar power_balance_error_mw
    real scalar max_base_flow_violation_mw
    real scalar max_n1_flow_violation_mw
    real scalar binding_constraints_count
    real scalar cut_rounds
    real scalar lp_iterations
    real colvector dispatch_mw
    real colvector branch_flows_mw
    real colvector nodal_lmps
    real colvector nodal_congestion
}

struct GridParitySummary {
    string scalar grid
    real scalar num_buses
    real scalar num_branches
    real scalar slack_index // 0-based to match Python/Rust JSON
    real scalar islanding_branches
    real colvector is_islanding
    real scalar ptdf_max_solve_residual
    real scalar ptdf_vs_direct_flow_max_err
    real scalar lodf_vs_direct_outage_max_err
    real matrix ptdf_matrix
    real matrix lodf_matrix
    struct DcOpfSol scalar base_dcopf
    struct DcOpfSol scalar n1_sc_dcopf
}

struct OlsResult {
    real scalar num_obs
    real scalar num_params
    real scalar residual_dof
    real colvector coefficients
    real colvector se_analytic
    real colvector se_hc1_sandwich
    real colvector se_newey_west_hac
    real colvector t_stats
    real colvector p_values
    real scalar r_squared
    real scalar adj_r_squared
    real scalar f_stat
    real scalar f_p_value
    real scalar wald_chi2_stat
    real scalar wald_chi2_p_value
    real colvector se_cluster_cr1
    real scalar num_clusters
    real scalar has_clusters
}

struct HourlySummary {
    string scalar mode
    string scalar input_path
    string scalar grid
    real scalar hours
    real scalar total_production_cost
    real scalar total_load_payment
    real scalar total_congestion_rent
    real scalar total_energy_served_mwh
    real scalar congested_hours
    real scalar load_weighted_lmp_mean
    real scalar load_weighted_lmp_std
    real scalar lmp_min
    real scalar lmp_p50
    real scalar lmp_max
    real scalar elapsed_ms
    struct OlsResult scalar ols
    real scalar has_ols
    real colvector hourly_lmp
    real colvector hourly_load
}

struct EiaGridResult {
    string scalar grid
    real scalar calibrated_units
    real scalar total_capacity_mw
    real scalar weighted_mean_mc
    struct DcOpfSol scalar base_dcopf
    struct DcOpfSol scalar n1_sc_dcopf
}

// ---------- Built-in Standard IEEE 14-, 30-, and 118-Bus Test Grids ----------

struct GridSpec scalar dcopf_grid_ieee14()
{
    struct GridSpec scalar g
    g.name = "IEEE 14-bus"
    g.base_mva = 100.0
    g.slack_bus_id = 1
    g.buses = (
        1, 0.0 \ 2, 21.7 \ 3, 94.2 \ 4, 47.8 \ 5, 7.6 \
        6, 11.2 \ 7, 0.0 \ 8, 0.0 \ 9, 29.5 \ 10, 9.0 \
        11, 3.5 \ 12, 6.1 \ 13, 13.5 \ 14, 14.9
    )
    g.branches = (
        1, 2, 0.01938, 0.05917, 0.0, 0.0, 120.0, 138.0, 150.0 \
        1, 5, 0.05403, 0.22304, 0.0, 0.0, 85.0, 98.0, 110.0 \
        2, 3, 0.04699, 0.19797, 0.0, 0.0, 85.0, 98.0, 110.0 \
        2, 4, 0.05811, 0.17632, 0.0, 0.0, 85.0, 98.0, 110.0 \
        2, 5, 0.05695, 0.17388, 0.0, 0.0, 85.0, 98.0, 110.0 \
        3, 4, 0.06701, 0.17103, 0.0, 0.0, 85.0, 98.0, 110.0 \
        4, 5, 0.01335, 0.04211, 0.0, 0.0, 85.0, 98.0, 110.0 \
        4, 7, 0.0, 0.20912, 0.978, 0.0, 65.0, 75.0, 85.0 \
        4, 9, 0.0, 0.55618, 0.969, 0.0, 65.0, 75.0, 85.0 \
        5, 6, 0.0, 0.25202, 0.932, 0.0, 65.0, 75.0, 85.0
    )
    g.branches = g.branches \ (
        6, 11, 0.09498, 0.1989, 0.0, 0.0, 50.0, 58.0, 65.0 \
        6, 12, 0.12291, 0.25581, 0.0, 0.0, 50.0, 58.0, 65.0 \
        6, 13, 0.06615, 0.13027, 0.0, 0.0, 50.0, 58.0, 65.0 \
        7, 8, 0.0, 0.17615, 0.0, 0.0, 65.0, 75.0, 85.0 \
        7, 9, 0.0, 0.11001, 0.0, 0.0, 65.0, 75.0, 85.0 \
        9, 10, 0.03181, 0.0845, 0.0, 0.0, 50.0, 58.0, 65.0 \
        9, 14, 0.12711, 0.27038, 0.0, 0.0, 50.0, 58.0, 65.0 \
        10, 11, 0.08205, 0.19207, 0.0, 0.0, 50.0, 58.0, 65.0 \
        12, 13, 0.22092, 0.19988, 0.0, 0.0, 50.0, 58.0, 65.0 \
        13, 14, 0.17093, 0.34802, 0.0, 0.0, 50.0, 58.0, 65.0
    )
    g.generators = (
        1, 0.0, 332.4, 20.0 \
        2, 0.0, 140.0, 28.5 \
        3, 0.0, 100.0, 38.0 \
        6, 0.0, 100.0, 41.0 \
        8, 0.0, 100.0, 44.5
    )
    g.fuels = ("NG_CC" \ "COAL" \ "NG_CT" \ "NG_CT" \ "DFO")
    return(g)
}

struct GridSpec scalar dcopf_grid_ieee30()
{
    struct GridSpec scalar g
    g.name = "IEEE 30-bus"
    g.base_mva = 100.0
    g.slack_bus_id = 1
    g.buses = (
        1, 0.0 \ 2, 21.7 \ 3, 2.4 \ 4, 7.6 \ 5, 0.0 \ 6, 0.0 \
        7, 22.8 \ 8, 30.0 \ 9, 0.0 \ 10, 5.8 \ 11, 0.0 \ 12, 11.2 \
        13, 0.0 \ 14, 6.2 \ 15, 8.2
    )
    g.buses = g.buses \ (
        16, 3.5 \ 17, 9.0 \ 18, 3.2 \ 19, 9.5 \ 20, 2.2 \
        21, 17.5 \ 22, 0.0 \ 23, 3.2 \ 24, 8.7 \ 25, 0.0 \
        26, 3.5 \ 27, 0.0 \ 28, 0.0 \ 29, 2.4 \ 30, 10.6
    )
    g.branches = (
        1, 2, 0.02, 0.06, 0.0, 0.0, 130.0, 130.0, 130.0 \
        1, 3, 0.05, 0.19, 0.0, 0.0, 130.0, 130.0, 130.0 \
        2, 4, 0.06, 0.17, 0.0, 0.0, 65.0, 65.0, 65.0 \
        3, 4, 0.01, 0.04, 0.0, 0.0, 130.0, 130.0, 130.0 \
        2, 5, 0.05, 0.2, 0.0, 0.0, 130.0, 130.0, 130.0 \
        2, 6, 0.06, 0.18, 0.0, 0.0, 65.0, 65.0, 65.0 \
        4, 6, 0.01, 0.04, 0.0, 0.0, 90.0, 90.0, 90.0 \
        5, 7, 0.05, 0.12, 0.0, 0.0, 70.0, 70.0, 70.0 \
        6, 7, 0.03, 0.08, 0.0, 0.0, 130.0, 130.0, 130.0 \
        6, 8, 0.01, 0.04, 0.0, 0.0, 32.0, 32.0, 32.0
    )
    g.branches = g.branches \ (
        6, 9, 0.0, 0.21, 0.0, 0.0, 65.0, 65.0, 65.0 \
        6, 10, 0.0, 0.56, 0.0, 0.0, 32.0, 32.0, 32.0 \
        9, 11, 0.0, 0.21, 0.0, 0.0, 65.0, 65.0, 65.0 \
        9, 10, 0.0, 0.11, 0.0, 0.0, 65.0, 65.0, 65.0 \
        4, 12, 0.0, 0.26, 0.0, 0.0, 65.0, 65.0, 65.0 \
        12, 13, 0.0, 0.14, 0.0, 0.0, 65.0, 65.0, 65.0 \
        12, 14, 0.12, 0.26, 0.0, 0.0, 32.0, 32.0, 32.0 \
        12, 15, 0.07, 0.13, 0.0, 0.0, 32.0, 32.0, 32.0 \
        12, 16, 0.09, 0.2, 0.0, 0.0, 32.0, 32.0, 32.0 \
        14, 15, 0.22, 0.2, 0.0, 0.0, 16.0, 16.0, 16.0
    )
    g.branches = g.branches \ (
        16, 17, 0.08, 0.19, 0.0, 0.0, 16.0, 16.0, 16.0 \
        15, 18, 0.11, 0.22, 0.0, 0.0, 16.0, 16.0, 16.0 \
        18, 19, 0.06, 0.13, 0.0, 0.0, 16.0, 16.0, 16.0 \
        19, 20, 0.03, 0.07, 0.0, 0.0, 32.0, 32.0, 32.0 \
        10, 20, 0.09, 0.21, 0.0, 0.0, 32.0, 32.0, 32.0 \
        10, 17, 0.03, 0.08, 0.0, 0.0, 32.0, 32.0, 32.0 \
        10, 21, 0.03, 0.07, 0.0, 0.0, 32.0, 32.0, 32.0 \
        10, 22, 0.07, 0.15, 0.0, 0.0, 32.0, 32.0, 32.0 \
        21, 22, 0.01, 0.02, 0.0, 0.0, 32.0, 32.0, 32.0 \
        15, 23, 0.1, 0.2, 0.0, 0.0, 16.0, 16.0, 16.0
    )
    g.branches = g.branches \ (
        22, 24, 0.12, 0.18, 0.0, 0.0, 16.0, 16.0, 16.0 \
        23, 24, 0.13, 0.27, 0.0, 0.0, 16.0, 16.0, 16.0 \
        24, 25, 0.19, 0.33, 0.0, 0.0, 16.0, 16.0, 16.0 \
        25, 26, 0.25, 0.38, 0.0, 0.0, 16.0, 16.0, 16.0 \
        25, 27, 0.11, 0.21, 0.0, 0.0, 16.0, 16.0, 16.0 \
        28, 27, 0.0, 0.4, 0.0, 0.0, 65.0, 65.0, 65.0 \
        27, 29, 0.22, 0.42, 0.0, 0.0, 16.0, 16.0, 16.0 \
        27, 30, 0.32, 0.6, 0.0, 0.0, 16.0, 16.0, 16.0 \
        29, 30, 0.24, 0.45, 0.0, 0.0, 16.0, 16.0, 16.0 \
        8, 28, 0.06, 0.2, 0.0, 0.0, 32.0, 32.0, 32.0 \
        6, 28, 0.02, 0.06, 0.0, 0.0, 32.0, 32.0, 32.0
    )
    g.generators = (
        1, 0.0, 80.0, 36.0 \
        2, 0.0, 80.0, 31.5 \
        22, 0.0, 50.0, 41.25 \
        27, 0.0, 55.0, 37.087 \
        23, 0.0, 30.0, 37.5 \
        13, 0.0, 40.0, 40.0
    )
    g.fuels = ("NG_CC" \ "COAL" \ "NG_CT" \ "NG_CC" \ "NG_CT" \ "DFO")
    return(g)
}

struct GridSpec scalar dcopf_grid_ieee118()
{
    struct GridSpec scalar g
    g.name = "IEEE 118-bus"
    g.base_mva = 100.0
    g.slack_bus_id = 69
    g.buses = (
        1, 51.0 \ 2, 20.0 \ 3, 39.0 \ 4, 39.0 \ 5, 0.0 \ 6, 52.0 \
        7, 19.0 \ 8, 28.0 \ 9, 0.0 \ 10, 0.0 \ 11, 70.0 \ 12, 47.0 \
        13, 34.0 \ 14, 14.0 \ 15, 90.0 \ 16, 25.0 \ 17, 11.0 \ 18, 60.0 \
        19, 45.0 \ 20, 18.0
    )
    g.buses = g.buses \ (
        21, 14.0 \ 22, 10.0 \ 23, 7.0 \ 24, 13.0 \ 25, 0.0 \ 26, 0.0 \
        27, 71.0 \ 28, 17.0 \ 29, 24.0 \ 30, 0.0 \ 31, 43.0 \ 32, 59.0 \
        33, 23.0 \ 34, 59.0 \ 35, 33.0 \ 36, 31.0 \ 37, 0.0 \ 38, 0.0 \
        39, 27.0 \ 40, 66.0
    )
    g.buses = g.buses \ (
        41, 37.0 \ 42, 96.0 \ 43, 18.0 \ 44, 16.0 \ 45, 53.0 \ 46, 28.0 \
        47, 34.0 \ 48, 20.0 \ 49, 87.0 \ 50, 17.0 \ 51, 17.0 \ 52, 18.0 \
        53, 23.0 \ 54, 113.0 \ 55, 63.0 \ 56, 84.0 \ 57, 12.0 \ 58, 12.0 \
        59, 277.0 \ 60, 78.0
    )
    g.buses = g.buses \ (
        61, 0.0 \ 62, 77.0 \ 63, 0.0 \ 64, 0.0 \ 65, 0.0 \ 66, 39.0 \
        67, 28.0 \ 68, 0.0 \ 69, 0.0 \ 70, 66.0 \ 71, 0.0 \ 72, 12.0 \
        73, 6.0 \ 74, 68.0 \ 75, 47.0 \ 76, 68.0 \ 77, 61.0 \ 78, 71.0 \
        79, 39.0 \ 80, 130.0
    )
    g.buses = g.buses \ (
        81, 0.0 \ 82, 54.0 \ 83, 20.0 \ 84, 11.0 \ 85, 24.0 \ 86, 21.0 \
        87, 0.0 \ 88, 48.0 \ 89, 0.0 \ 90, 163.0 \ 91, 10.0 \ 92, 65.0 \
        93, 12.0 \ 94, 30.0 \ 95, 42.0 \ 96, 38.0 \ 97, 15.0 \ 98, 34.0 \
        99, 42.0 \ 100, 37.0
    )
    g.buses = g.buses \ (
        101, 22.0 \ 102, 5.0 \ 103, 23.0 \ 104, 38.0 \ 105, 31.0 \ 106, 43.0 \
        107, 50.0 \ 108, 2.0 \ 109, 8.0 \ 110, 39.0 \ 111, 0.0 \ 112, 68.0 \
        113, 6.0 \ 114, 8.0 \ 115, 22.0 \ 116, 184.0 \ 117, 20.0 \ 118, 33.0
    )
    g.branches = (
        1, 2, 0.0303, 0.0999, 0.0, 0.0, 200.0, 230.0, 260.0 \
        1, 3, 0.0129, 0.0424, 0.0, 0.0, 200.0, 230.0, 260.0 \
        4, 5, 0.00176, 0.00798, 0.0, 0.0, 200.0, 230.0, 260.0 \
        3, 5, 0.0241, 0.108, 0.0, 0.0, 200.0, 230.0, 260.0 \
        5, 6, 0.0119, 0.054, 0.0, 0.0, 200.0, 230.0, 260.0 \
        6, 7, 0.00459, 0.0208, 0.0, 0.0, 200.0, 230.0, 260.0 \
        8, 9, 0.00244, 0.0305, 0.0, 0.0, 500.0, 550.0, 600.0 \
        8, 5, 0.0, 0.0267, 0.985, 0.0, 360.0, 415.0, 450.0 \
        9, 10, 0.00258, 0.0322, 0.0, 0.0, 500.0, 550.0, 600.0 \
        4, 11, 0.0209, 0.0688, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        5, 11, 0.0203, 0.0682, 0.0, 0.0, 200.0, 230.0, 260.0 \
        11, 12, 0.00595, 0.0196, 0.0, 0.0, 200.0, 230.0, 260.0 \
        2, 12, 0.0187, 0.0616, 0.0, 0.0, 200.0, 230.0, 260.0 \
        3, 12, 0.0484, 0.16, 0.0, 0.0, 200.0, 230.0, 260.0 \
        7, 12, 0.00862, 0.034, 0.0, 0.0, 200.0, 230.0, 260.0 \
        11, 13, 0.02225, 0.0731, 0.0, 0.0, 200.0, 230.0, 260.0 \
        12, 14, 0.0215, 0.0707, 0.0, 0.0, 200.0, 230.0, 260.0 \
        13, 15, 0.0744, 0.2444, 0.0, 0.0, 200.0, 230.0, 260.0 \
        14, 15, 0.0595, 0.195, 0.0, 0.0, 200.0, 230.0, 260.0 \
        12, 16, 0.0212, 0.0834, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        15, 17, 0.0132, 0.0437, 0.0, 0.0, 200.0, 230.0, 260.0 \
        16, 17, 0.0454, 0.1801, 0.0, 0.0, 200.0, 230.0, 260.0 \
        17, 18, 0.0123, 0.0505, 0.0, 0.0, 200.0, 230.0, 260.0 \
        18, 19, 0.01119, 0.0493, 0.0, 0.0, 200.0, 230.0, 260.0 \
        19, 20, 0.0252, 0.117, 0.0, 0.0, 200.0, 230.0, 260.0 \
        15, 19, 0.012, 0.0394, 0.0, 0.0, 200.0, 230.0, 260.0 \
        20, 21, 0.0183, 0.0849, 0.0, 0.0, 200.0, 230.0, 260.0 \
        21, 22, 0.0209, 0.097, 0.0, 0.0, 200.0, 230.0, 260.0 \
        22, 23, 0.0342, 0.159, 0.0, 0.0, 200.0, 230.0, 260.0 \
        23, 24, 0.0135, 0.0492, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        23, 25, 0.0156, 0.08, 0.0, 0.0, 200.0, 230.0, 260.0 \
        26, 25, 0.0, 0.0382, 0.96, 0.0, 360.0, 415.0, 450.0 \
        25, 27, 0.0318, 0.163, 0.0, 0.0, 200.0, 230.0, 260.0 \
        27, 28, 0.01913, 0.0855, 0.0, 0.0, 200.0, 230.0, 260.0 \
        28, 29, 0.0237, 0.0943, 0.0, 0.0, 200.0, 230.0, 260.0 \
        30, 17, 0.0, 0.0388, 0.96, 0.0, 360.0, 415.0, 450.0 \
        8, 30, 0.00431, 0.0504, 0.0, 0.0, 360.0, 415.0, 450.0 \
        26, 30, 0.00799, 0.086, 0.0, 0.0, 360.0, 415.0, 450.0 \
        17, 31, 0.0474, 0.1563, 0.0, 0.0, 200.0, 230.0, 260.0 \
        29, 31, 0.0108, 0.0331, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        23, 32, 0.0317, 0.1153, 0.0, 0.0, 200.0, 230.0, 260.0 \
        31, 32, 0.0298, 0.0985, 0.0, 0.0, 200.0, 230.0, 260.0 \
        27, 32, 0.0229, 0.0755, 0.0, 0.0, 200.0, 230.0, 260.0 \
        15, 33, 0.038, 0.1244, 0.0, 0.0, 200.0, 230.0, 260.0 \
        19, 34, 0.0752, 0.247, 0.0, 0.0, 200.0, 230.0, 260.0 \
        35, 36, 0.00224, 0.0102, 0.0, 0.0, 200.0, 230.0, 260.0 \
        35, 37, 0.011, 0.0497, 0.0, 0.0, 200.0, 230.0, 260.0 \
        33, 37, 0.0415, 0.142, 0.0, 0.0, 200.0, 230.0, 260.0 \
        34, 36, 0.00871, 0.0268, 0.0, 0.0, 200.0, 230.0, 260.0 \
        34, 37, 0.00256, 0.0094, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        38, 37, 0.0, 0.0375, 0.935, 0.0, 360.0, 415.0, 450.0 \
        37, 39, 0.0321, 0.106, 0.0, 0.0, 200.0, 230.0, 260.0 \
        37, 40, 0.0593, 0.168, 0.0, 0.0, 200.0, 230.0, 260.0 \
        30, 38, 0.00464, 0.054, 0.0, 0.0, 360.0, 415.0, 450.0 \
        39, 40, 0.0184, 0.0605, 0.0, 0.0, 200.0, 230.0, 260.0 \
        40, 41, 0.0145, 0.0487, 0.0, 0.0, 200.0, 230.0, 260.0 \
        40, 42, 0.0555, 0.183, 0.0, 0.0, 200.0, 230.0, 260.0 \
        41, 42, 0.041, 0.135, 0.0, 0.0, 200.0, 230.0, 260.0 \
        43, 44, 0.0608, 0.2454, 0.0, 0.0, 200.0, 230.0, 260.0 \
        34, 43, 0.0413, 0.1681, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        44, 45, 0.0224, 0.0901, 0.0, 0.0, 200.0, 230.0, 260.0 \
        45, 46, 0.04, 0.1356, 0.0, 0.0, 200.0, 230.0, 260.0 \
        46, 47, 0.038, 0.127, 0.0, 0.0, 200.0, 230.0, 260.0 \
        46, 48, 0.0601, 0.189, 0.0, 0.0, 200.0, 230.0, 260.0 \
        47, 49, 0.0191, 0.0625, 0.0, 0.0, 200.0, 230.0, 260.0 \
        42, 49, 0.0715, 0.323, 0.0, 0.0, 200.0, 230.0, 260.0 \
        42, 49, 0.0715, 0.323, 0.0, 0.0, 200.0, 230.0, 260.0 \
        45, 49, 0.0684, 0.186, 0.0, 0.0, 200.0, 230.0, 260.0 \
        48, 49, 0.0179, 0.0505, 0.0, 0.0, 200.0, 230.0, 260.0 \
        49, 50, 0.0267, 0.0752, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        49, 51, 0.0486, 0.137, 0.0, 0.0, 200.0, 230.0, 260.0 \
        51, 52, 0.0203, 0.0588, 0.0, 0.0, 200.0, 230.0, 260.0 \
        52, 53, 0.0405, 0.1635, 0.0, 0.0, 200.0, 230.0, 260.0 \
        53, 54, 0.0263, 0.122, 0.0, 0.0, 200.0, 230.0, 260.0 \
        49, 54, 0.073, 0.289, 0.0, 0.0, 200.0, 230.0, 260.0 \
        49, 54, 0.0869, 0.291, 0.0, 0.0, 200.0, 230.0, 260.0 \
        54, 55, 0.0169, 0.0707, 0.0, 0.0, 200.0, 230.0, 260.0 \
        54, 56, 0.00275, 0.00955, 0.0, 0.0, 200.0, 230.0, 260.0 \
        55, 56, 0.00488, 0.0151, 0.0, 0.0, 200.0, 230.0, 260.0 \
        56, 57, 0.0343, 0.0966, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        50, 57, 0.0474, 0.134, 0.0, 0.0, 200.0, 230.0, 260.0 \
        56, 58, 0.0343, 0.0966, 0.0, 0.0, 200.0, 230.0, 260.0 \
        51, 58, 0.0255, 0.0719, 0.0, 0.0, 200.0, 230.0, 260.0 \
        54, 59, 0.0503, 0.2293, 0.0, 0.0, 200.0, 230.0, 260.0 \
        56, 59, 0.0825, 0.251, 0.0, 0.0, 200.0, 230.0, 260.0 \
        56, 59, 0.0803, 0.239, 0.0, 0.0, 200.0, 230.0, 260.0 \
        55, 59, 0.04739, 0.2158, 0.0, 0.0, 200.0, 230.0, 260.0 \
        59, 60, 0.0317, 0.145, 0.0, 0.0, 200.0, 230.0, 260.0 \
        59, 61, 0.0328, 0.15, 0.0, 0.0, 200.0, 230.0, 260.0 \
        60, 61, 0.00264, 0.0135, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        60, 62, 0.0123, 0.0561, 0.0, 0.0, 200.0, 230.0, 260.0 \
        61, 62, 0.00824, 0.0376, 0.0, 0.0, 200.0, 230.0, 260.0 \
        63, 59, 0.0, 0.0386, 0.96, 0.0, 360.0, 415.0, 450.0 \
        63, 64, 0.00172, 0.02, 0.0, 0.0, 360.0, 415.0, 450.0 \
        64, 61, 0.0, 0.0268, 0.985, 0.0, 360.0, 415.0, 450.0 \
        38, 65, 0.00901, 0.0986, 0.0, 0.0, 360.0, 415.0, 450.0 \
        64, 65, 0.00269, 0.0302, 0.0, 0.0, 360.0, 415.0, 450.0 \
        49, 66, 0.018, 0.0919, 0.0, 0.0, 200.0, 230.0, 260.0 \
        49, 66, 0.018, 0.0919, 0.0, 0.0, 200.0, 230.0, 260.0 \
        62, 66, 0.0482, 0.218, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        62, 67, 0.0258, 0.117, 0.0, 0.0, 200.0, 230.0, 260.0 \
        65, 66, 0.0, 0.037, 0.935, 0.0, 360.0, 415.0, 450.0 \
        66, 67, 0.0224, 0.1015, 0.0, 0.0, 200.0, 230.0, 260.0 \
        65, 68, 0.00138, 0.016, 0.0, 0.0, 360.0, 415.0, 450.0 \
        47, 69, 0.0844, 0.2778, 0.0, 0.0, 200.0, 230.0, 260.0 \
        49, 69, 0.0985, 0.324, 0.0, 0.0, 200.0, 230.0, 260.0 \
        68, 69, 0.0, 0.037, 0.935, 0.0, 360.0, 415.0, 450.0 \
        69, 70, 0.03, 0.127, 0.0, 0.0, 200.0, 230.0, 260.0 \
        24, 70, 0.00221, 0.4115, 0.0, 0.0, 200.0, 230.0, 260.0 \
        70, 71, 0.00882, 0.0355, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        24, 72, 0.0488, 0.196, 0.0, 0.0, 200.0, 230.0, 260.0 \
        71, 72, 0.0446, 0.18, 0.0, 0.0, 200.0, 230.0, 260.0 \
        71, 73, 0.00866, 0.0454, 0.0, 0.0, 200.0, 230.0, 260.0 \
        70, 74, 0.0401, 0.1323, 0.0, 0.0, 200.0, 230.0, 260.0 \
        70, 75, 0.0428, 0.141, 0.0, 0.0, 200.0, 230.0, 260.0 \
        69, 75, 0.0405, 0.122, 0.0, 0.0, 200.0, 230.0, 260.0 \
        74, 75, 0.0123, 0.0406, 0.0, 0.0, 200.0, 230.0, 260.0 \
        76, 77, 0.0444, 0.148, 0.0, 0.0, 200.0, 230.0, 260.0 \
        69, 77, 0.0309, 0.101, 0.0, 0.0, 200.0, 230.0, 260.0 \
        75, 77, 0.0601, 0.1999, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        77, 78, 0.00376, 0.0124, 0.0, 0.0, 200.0, 230.0, 260.0 \
        78, 79, 0.00546, 0.0244, 0.0, 0.0, 200.0, 230.0, 260.0 \
        77, 80, 0.017, 0.0485, 0.0, 0.0, 200.0, 230.0, 260.0 \
        77, 80, 0.0294, 0.105, 0.0, 0.0, 200.0, 230.0, 260.0 \
        79, 80, 0.0156, 0.0704, 0.0, 0.0, 200.0, 230.0, 260.0 \
        68, 81, 0.00175, 0.0202, 0.0, 0.0, 360.0, 415.0, 450.0 \
        81, 80, 0.0, 0.037, 0.935, 0.0, 360.0, 415.0, 450.0 \
        77, 82, 0.0298, 0.0853, 0.0, 0.0, 200.0, 230.0, 260.0 \
        82, 83, 0.0112, 0.03665, 0.0, 0.0, 200.0, 230.0, 260.0 \
        83, 84, 0.0625, 0.132, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        83, 85, 0.043, 0.148, 0.0, 0.0, 200.0, 230.0, 260.0 \
        84, 85, 0.0302, 0.0641, 0.0, 0.0, 200.0, 230.0, 260.0 \
        85, 86, 0.035, 0.123, 0.0, 0.0, 200.0, 230.0, 260.0 \
        86, 87, 0.02828, 0.2074, 1.0, 0.0, 200.0, 230.0, 260.0 \
        85, 88, 0.02, 0.102, 0.0, 0.0, 200.0, 230.0, 260.0 \
        85, 89, 0.0239, 0.173, 0.0, 0.0, 200.0, 230.0, 260.0 \
        88, 89, 0.0139, 0.0712, 0.0, 0.0, 200.0, 230.0, 260.0 \
        89, 90, 0.0518, 0.188, 0.0, 0.0, 200.0, 230.0, 260.0 \
        89, 90, 0.0238, 0.0997, 0.0, 0.0, 200.0, 230.0, 260.0 \
        90, 91, 0.0254, 0.0836, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        89, 92, 0.0099, 0.0505, 0.0, 0.0, 200.0, 230.0, 260.0 \
        89, 92, 0.0393, 0.1581, 0.0, 0.0, 200.0, 230.0, 260.0 \
        91, 92, 0.0387, 0.1272, 0.0, 0.0, 200.0, 230.0, 260.0 \
        92, 93, 0.0258, 0.0848, 0.0, 0.0, 200.0, 230.0, 260.0 \
        92, 94, 0.0481, 0.158, 0.0, 0.0, 200.0, 230.0, 260.0 \
        93, 94, 0.0223, 0.0732, 0.0, 0.0, 200.0, 230.0, 260.0 \
        94, 95, 0.0132, 0.0434, 0.0, 0.0, 200.0, 230.0, 260.0 \
        80, 96, 0.0356, 0.182, 0.0, 0.0, 200.0, 230.0, 260.0 \
        82, 96, 0.0162, 0.053, 0.0, 0.0, 200.0, 230.0, 260.0 \
        94, 96, 0.0269, 0.0869, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        80, 97, 0.0183, 0.0934, 0.0, 0.0, 200.0, 230.0, 260.0 \
        80, 98, 0.0238, 0.108, 0.0, 0.0, 200.0, 230.0, 260.0 \
        80, 99, 0.0454, 0.206, 0.0, 0.0, 200.0, 230.0, 260.0 \
        92, 100, 0.0648, 0.295, 0.0, 0.0, 200.0, 230.0, 260.0 \
        94, 100, 0.0178, 0.058, 0.0, 0.0, 200.0, 230.0, 260.0 \
        95, 96, 0.0171, 0.0547, 0.0, 0.0, 200.0, 230.0, 260.0 \
        96, 97, 0.0173, 0.0885, 0.0, 0.0, 200.0, 230.0, 260.0 \
        98, 100, 0.0397, 0.179, 0.0, 0.0, 200.0, 230.0, 260.0 \
        99, 100, 0.018, 0.0813, 0.0, 0.0, 200.0, 230.0, 260.0 \
        100, 101, 0.0277, 0.1262, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        92, 102, 0.0123, 0.0559, 0.0, 0.0, 200.0, 230.0, 260.0 \
        101, 102, 0.0246, 0.112, 0.0, 0.0, 200.0, 230.0, 260.0 \
        100, 103, 0.016, 0.0525, 0.0, 0.0, 200.0, 230.0, 260.0 \
        100, 104, 0.0451, 0.204, 0.0, 0.0, 200.0, 230.0, 260.0 \
        103, 104, 0.0466, 0.1584, 0.0, 0.0, 200.0, 230.0, 260.0 \
        103, 105, 0.0535, 0.1625, 0.0, 0.0, 200.0, 230.0, 260.0 \
        100, 106, 0.0605, 0.229, 0.0, 0.0, 200.0, 230.0, 260.0 \
        104, 105, 0.00994, 0.0378, 0.0, 0.0, 200.0, 230.0, 260.0 \
        105, 106, 0.014, 0.0547, 0.0, 0.0, 200.0, 230.0, 260.0 \
        105, 107, 0.053, 0.183, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        105, 108, 0.0261, 0.0703, 0.0, 0.0, 200.0, 230.0, 260.0 \
        106, 107, 0.053, 0.183, 0.0, 0.0, 200.0, 230.0, 260.0 \
        108, 109, 0.0105, 0.0288, 0.0, 0.0, 200.0, 230.0, 260.0 \
        103, 110, 0.03906, 0.1813, 0.0, 0.0, 200.0, 230.0, 260.0 \
        109, 110, 0.0278, 0.0762, 0.0, 0.0, 200.0, 230.0, 260.0 \
        110, 111, 0.022, 0.0755, 0.0, 0.0, 200.0, 230.0, 260.0 \
        110, 112, 0.0247, 0.064, 0.0, 0.0, 200.0, 230.0, 260.0 \
        17, 113, 0.00913, 0.0301, 0.0, 0.0, 200.0, 230.0, 260.0 \
        32, 113, 0.0615, 0.203, 0.0, 0.0, 200.0, 230.0, 260.0 \
        32, 114, 0.0135, 0.0612, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.branches = g.branches \ (
        27, 115, 0.0164, 0.0741, 0.0, 0.0, 200.0, 230.0, 260.0 \
        114, 115, 0.0023, 0.0104, 0.0, 0.0, 200.0, 230.0, 260.0 \
        68, 116, 0.00034, 0.00405, 1.0, 0.0, 360.0, 415.0, 450.0 \
        12, 117, 0.0329, 0.14, 0.0, 0.0, 200.0, 230.0, 260.0 \
        75, 118, 0.0145, 0.0481, 0.0, 0.0, 200.0, 230.0, 260.0 \
        76, 118, 0.0164, 0.0544, 0.0, 0.0, 200.0, 230.0, 260.0
    )
    g.generators = (
        1, 0.0, 100.0, 40.35 \
        4, 0.0, 100.0, 40.38 \
        6, 0.0, 100.0, 40.41 \
        8, 0.0, 100.0, 40.44 \
        10, 0.0, 550.0, 24.3978 \
        12, 0.0, 185.0, 27.7676 \
        15, 0.0, 100.0, 40.53 \
        18, 0.0, 100.0, 40.56 \
        19, 0.0, 100.0, 40.59 \
        24, 0.0, 100.0, 40.62 \
        25, 0.0, 320.0, 25.3909 \
        26, 0.0, 414.0, 24.9446 \
        27, 0.0, 100.0, 40.71 \
        31, 0.0, 107.0, 73.89 \
        32, 0.0, 100.0, 40.77 \
        34, 0.0, 100.0, 40.8 \
        36, 0.0, 100.0, 40.83 \
        40, 0.0, 100.0, 40.86
    )
    g.generators = g.generators \ (
        42, 0.0, 100.0, 40.89 \
        46, 0.0, 119.0, 42.4911 \
        49, 0.0, 304.0, 25.8157 \
        54, 0.0, 148.0, 31.4217 \
        55, 0.0, 100.0, 41.01 \
        56, 0.0, 100.0, 41.04 \
        59, 0.0, 255.0, 26.4781 \
        61, 0.0, 260.0, 26.4375 \
        62, 0.0, 100.0, 41.13 \
        65, 0.0, 491.0, 25.2051 \
        66, 0.0, 492.0, 25.2329 \
        69, 0.0, 805.2, 26.3274 \
        70, 0.0, 100.0, 41.25 \
        72, 0.0, 100.0, 41.28 \
        73, 0.0, 100.0, 41.31 \
        74, 0.0, 100.0, 41.34 \
        76, 0.0, 100.0, 41.37 \
        77, 0.0, 100.0, 41.4
    )
    g.generators = g.generators \ (
        80, 0.0, 577.0, 25.3138 \
        85, 0.0, 100.0, 41.46 \
        87, 0.0, 104.0, 112.14 \
        89, 0.0, 707.0, 25.2466 \
        90, 0.0, 100.0, 41.55 \
        91, 0.0, 100.0, 41.58 \
        92, 0.0, 100.0, 41.61 \
        99, 0.0, 100.0, 41.64 \
        100, 0.0, 352.0, 26.2089 \
        103, 0.0, 140.0, 33.6 \
        104, 0.0, 100.0, 41.73 \
        105, 0.0, 100.0, 41.76 \
        107, 0.0, 100.0, 41.79 \
        110, 0.0, 100.0, 41.82 \
        111, 0.0, 136.0, 34.7222 \
        112, 0.0, 100.0, 41.88 \
        113, 0.0, 100.0, 41.91 \
        116, 0.0, 100.0, 41.94
    )
    g.fuels = (
        "WND" \ "NG_CT" \ "NG_CT" \ "NG_CT" \ "COAL" \ "NG_CT" \ "NG_CT" \ "WND" \ "NG_CT" \ "NG_CT" \
        "NG_CC" \ "NG_CC" \ "NG_CT" \ "NG_CT" \ "WND" \ "NG_CT" \ "NG_CT" \ "NG_CT"
    )
    g.fuels = g.fuels \ (
        "NG_CT" \ "NG_CT" \ "NG_CC" \ "WND" \ "SUN" \ "NG_CT" \ "NG_CC" \ "NG_CC" \ "NG_CT" \ "COAL" \
        "COAL" \ "COAL" \ "NG_CT" \ "NG_CT" \ "NG_CT" \ "SUN" \ "NG_CT" \ "WND"
    )
    g.fuels = g.fuels \ (
        "COAL" \ "NG_CT" \ "NG_CT" \ "COAL" \ "NG_CT" \ "NG_CT" \ "WND" \ "NG_CT" \ "NG_CC" \ "NG_CT" \
        "NG_CT" \ "NG_CT" \ "NG_CT" \ "WND" \ "NG_CT" \ "NG_CT" \ "NG_CT" \ "NG_CT"
    )
    return(g)
}

// ---------- Tarjan Multigraph Bridge Detection ----------

real colvector dcopf_tarjan_bridges(real scalar n, real colvector from_idx, real colvector to_idx)
{
    real scalar l, m2, e, u, v, root, timer, top, edge_id, pe, idx_cur, pu
    real colvector head, to_v, eid, next_e, disc, low, is_bridge
    real colvector stk_u, stk_pe, stk_ptr

    l = rows(from_idx)
    m2 = 2 * l
    head = J(n, 1, 0)
    to_v = J(m2, 1, 0)
    eid = J(m2, 1, 0)
    next_e = J(m2, 1, 0)

    e = 0
    for (idx_cur = 1; idx_cur <= l; idx_cur++) {
        u = from_idx[idx_cur]
        v = to_idx[idx_cur]
        e = e + 1
        to_v[e] = v; eid[e] = idx_cur; next_e[e] = head[u]; head[u] = e
        e = e + 1
        to_v[e] = u; eid[e] = idx_cur; next_e[e] = head[v]; head[v] = e
    }

    disc = J(n, 1, -1)
    low = J(n, 1, 0)
    is_bridge = J(l, 1, 0)
    stk_u = J(n + 5, 1, 0)
    stk_pe = J(n + 5, 1, 0)
    stk_ptr = J(n + 5, 1, 0)
    timer = 0

    for (root = 1; root <= n; root++) {
        if (disc[root] != -1) continue
        disc[root] = timer
        low[root] = timer
        timer = timer + 1
        top = 1
        stk_u[top] = root
        stk_pe[top] = -1
        stk_ptr[top] = head[root]

        while (top > 0) {
            u = stk_u[top]
            pe = stk_pe[top]
            e = stk_ptr[top]
            if (e != 0) {
                stk_ptr[top] = next_e[e]
                edge_id = eid[e]
                if (edge_id == pe) continue
                v = to_v[e]
                if (disc[v] == -1) {
                    disc[v] = timer
                    low[v] = timer
                    timer = timer + 1
                    top = top + 1
                    stk_u[top] = v
                    stk_pe[top] = edge_id
                    stk_ptr[top] = head[v]
                }
                else if (disc[v] < low[u]) {
                    low[u] = disc[v]
                }
            }
            else {
                top = top - 1
                if (top > 0) {
                    pu = stk_u[top]
                    if (low[u] < low[pu]) low[pu] = low[u]
                    if (low[u] > disc[pu]) is_bridge[pe] = 1
                }
            }
        }
    }
    return(is_bridge)
}

// ---------- Linear System Helper (Cholesky SPD with LU fallback) ----------

real matrix dcopf_spd_or_lu_solve(real matrix B_red, real matrix rhs)
{
    real matrix C, out
    C = cholesky(B_red)
    if (!hasmissing(C)) {
        out = solveupper(C', solvelower(C, rhs))
        return(out)
    }
    return(lusolve(B_red, rhs))
}

real scalar dcopf_inf_norm(real matrix M)
{
    if (rows(M) == 0 || cols(M) == 0) return(0.0)
    return(max(rowsum(abs(M))))
}

// ---------- Grid Model Assembly (PTDF, N-1 LODF, Direct Verification) ----------

struct GridModel scalar dcopf_build_grid_model(struct GridSpec scalar grid)
{
    struct GridModel scalar gm
    real scalar n, l, g, i, ell, bi, slack_idx, pos, step, k_val, err_k
    real scalar b_norm, h_norm, rhs_norm, r1, r2, r3, lim_e
    real colvector bus_ids, from_idx, to_idx, x_pu, tap, shift_rad, b_mw
    real colvector non_slack, f_shift, p_shift, rhs_pf, theta, f_direct, f_ptdf
    real colvector tarjan_bridge, denom, non_isl_idx, th_k, f_post_k, f_dir_k
    real colvector keep_idx, b_k, f_sh_k, p_sh_k, p_inj
    real matrix A, B_f, B_bus, B_red, rhs, H_red_T, H, dH, LODF
    real matrix A_k, B_fk, B_busk, B_redk, C_g

    n = rows(grid.buses)
    l = rows(grid.branches)
    g = rows(grid.generators)
    bus_ids = grid.buses[, 1]

    slack_idx = 0
    for (i = 1; i <= n; i++) {
        if (bus_ids[i] == grid.slack_bus_id) {
            slack_idx = i
            break
        }
    }
    if (slack_idx == 0) _error("Invalid slack bus ID")

    non_slack = J(n - 1, 1, 0)
    pos = 0
    for (i = 1; i <= n; i++) {
        if (i != slack_idx) {
            pos = pos + 1
            non_slack[pos] = i
        }
    }

    from_idx = J(l, 1, 0)
    to_idx = J(l, 1, 0)
    for (ell = 1; ell <= l; ell++) {
        from_idx[ell] = selectindex(bus_ids :== grid.branches[ell, 1])[1]
        to_idx[ell] = selectindex(bus_ids :== grid.branches[ell, 2])[1]
    }

    x_pu = grid.branches[, 4]
    tap = J(l, 1, 1.0)
    for (ell = 1; ell <= l; ell++) {
        if (grid.branches[ell, 5] != 0.0) tap[ell] = grid.branches[ell, 5]
    }
    shift_rad = grid.branches[, 6] :* (pi() / 180.0)
    b_mw = grid.base_mva :/ (tap :* x_pu)

    gm.rate_a = J(l, 1, .)
    gm.rate_emerg = J(l, 1, .)
    for (ell = 1; ell <= l; ell++) {
        r1 = grid.branches[ell, 7]
        r2 = grid.branches[ell, 8]
        r3 = grid.branches[ell, 9]
        if (r1 > 0.0 && !missing(r1)) gm.rate_a[ell] = r1
        lim_e = .
        if (r3 > 0.0 && !missing(r3)) lim_e = r3
        else if (r2 > 0.0 && !missing(r2)) lim_e = r2
        else if (r1 > 0.0 && !missing(r1)) lim_e = r1
        gm.rate_emerg[ell] = lim_e
    }

    A = J(l, n, 0.0)
    for (ell = 1; ell <= l; ell++) {
        A[ell, from_idx[ell]] = 1.0
        A[ell, to_idx[ell]] = -1.0
    }
    B_f = b_mw :* A
    B_bus = A' * B_f
    f_shift = -b_mw :* shift_rad
    p_shift = A' * f_shift

    B_red = B_bus[non_slack, non_slack]
    rhs = B_f[, non_slack]'
    H_red_T = dcopf_spd_or_lu_solve(B_red, rhs)
    H = J(l, n, 0.0)
    H[, non_slack] = H_red_T'

    b_norm = dcopf_inf_norm(B_red)
    h_norm = dcopf_inf_norm(H_red_T)
    rhs_norm = dcopf_inf_norm(rhs)
    gm.ptdf_max_res = max(abs(B_red * H_red_T - rhs)) / max((b_norm * h_norm + rhs_norm, 1.0))

    tarjan_bridge = dcopf_tarjan_bridges(n, from_idx, to_idx)
    dH = H[, from_idx] - H[, to_idx]
    denom = 1.0 :- diagonal(dH)
    gm.is_islanding = tarjan_bridge :| (abs(denom) :<= 1e-9)

    LODF = J(l, l, 0.0)
    for (ell = 1; ell <= l; ell++) {
        if (!gm.is_islanding[ell]) {
            LODF[, ell] = dH[, ell] :/ denom[ell]
        }
        LODF[ell, ell] = -1.0
    }

    // Verify PTDF and N-1 LODF against direct B_bus solves
    gm.pd_base = grid.buses[, 2]
    p_inj = -gm.pd_base
    p_inj[slack_idx] = p_inj[slack_idx] + quadsum(gm.pd_base)
    theta = J(n, 1, 0.0)
    theta[non_slack] = dcopf_spd_or_lu_solve(B_red, (p_inj - p_shift)[non_slack])
    f_direct = B_f * theta + f_shift
    f_ptdf = H * (p_inj - p_shift) + f_shift
    gm.ptdf_vs_direct_err = max(abs(f_ptdf - f_direct))

    non_isl_idx = selectindex(!gm.is_islanding)
    step = (rows(non_isl_idx) > 41) ? max((1, floor(rows(non_isl_idx) / 12))) : 1
    gm.lodf_vs_direct_err = 0.0
    for (pos = 1; pos <= rows(non_isl_idx); pos = pos + step) {
        k_val = non_isl_idx[pos]
        f_post_k = f_ptdf + LODF[, k_val] * f_ptdf[k_val]
        keep_idx = selectindex((1::l) :!= k_val)
        A_k = A[keep_idx, .]
        b_k = b_mw[keep_idx]
        B_fk = b_k :* A_k
        B_busk = A_k' * B_fk
        B_redk = B_busk[non_slack, non_slack]
        f_sh_k = f_shift[keep_idx]
        p_sh_k = A_k' * f_sh_k
        th_k = J(n, 1, 0.0)
        th_k[non_slack] = dcopf_spd_or_lu_solve(B_redk, (p_inj - p_sh_k)[non_slack])
        f_dir_k = B_fk * th_k + f_sh_k
        err_k = max((abs(f_post_k[k_val]), max(abs(f_post_k[keep_idx] - f_dir_k))))
        if (err_k > gm.lodf_vs_direct_err) gm.lodf_vs_direct_err = err_k
    }

    gm.gen_bus_idx = J(g, 1, 0)
    C_g = J(n, g, 0.0)
    for (i = 1; i <= g; i++) {
        bi = selectindex(bus_ids :== grid.generators[i, 1])[1]
        gm.gen_bus_idx[i] = bi
        C_g[bi, i] = 1.0
    }

    gm.name = grid.name
    gm.n = n
    gm.l = l
    gm.g = g
    gm.slack_idx = slack_idx
    gm.H = H
    gm.H_g = H * C_g
    gm.f_shift = f_shift
    gm.p_shift = p_shift
    gm.LODF = LODF
    gm.C_g = C_g
    gm.p_min = grid.generators[, 2]
    gm.p_max = grid.generators[, 3]
    gm.mc = grid.generators[, 4]
    gm.fuels = grid.fuels
    return(gm)
}

// ---------- Two-Phase Bounded-Variable Revised Simplex LP Solver ----------

real scalar dcopf_simplex_core(
    real matrix A,
    real colvector b,
    real colvector lb,
    real colvector ub,
    real colvector has_ub,
    real colvector c,
    real colvector basis,
    real colvector state,
    real colvector x,
    real matrix B_inv,
    real scalar max_iters,
    real scalar iters_out)
{
    real scalar m, n_tot, tol_d, tol_piv, delta_h, refac_freq
    real scalar p_since_refac, deg_streak, iter, q, dir, j, best_score, score
    real scalar alpha_q, alpha_max, delta, i, cand, leave_row, leave_to_ub
    real scalar max_piv_abs, ratio, best_bidx, alpha_step, piv, leave_var, use_bland
    real colvector col_norm2, nb_idx, rhs_rem, d, d_eff, elig_mask
    real rowvector pi_row, rc_all, row_p

    m = rows(A)
    n_tot = cols(A)
    tol_d = 1e-10
    tol_piv = 1e-10
    delta_h = 1e-8
    refac_freq = 20

    col_norm2 = J(1, n_tot, 1.0)
    for (j = 1; j <= n_tot; j++) {
        score = quadcross(A[, j], A[, j])
        if (score > 1.0) col_norm2[j] = score
    }

    p_since_refac = 0
    deg_streak = 0
    iters_out = 0

    for (iter = 1; iter <= max_iters; iter++) {
        if (p_since_refac >= refac_freq) {
            B_inv = luinv(A[, basis])
            if (hasmissing(B_inv)) return(3)
            nb_idx = selectindex(state :>= 0)
            rhs_rem = (rows(nb_idx) > 0) ? (b - A[, nb_idx] * x[nb_idx]) : b
            x[basis] = B_inv * rhs_rem
            p_since_refac = 0
        }

        pi_row = c[basis]' * B_inv
        rc_all = c' - pi_row * A

        use_bland = (deg_streak >= 20)
        q = 0
        dir = 0
        best_score = -1.0

        for (j = 1; j <= n_tot; j++) {
            if (state[j] == 0) {
                if (rc_all[j] < -tol_d) {
                    if (use_bland) {
                        q = j; dir = 1; break
                    }
                    score = (rc_all[j] * rc_all[j]) / col_norm2[j]
                    if (score > best_score) {
                        best_score = score; q = j; dir = 1
                    }
                }
            }
            else if (state[j] == 1) {
                if (rc_all[j] > tol_d) {
                    if (use_bland) {
                        q = j; dir = -1; break
                    }
                    score = (rc_all[j] * rc_all[j]) / col_norm2[j]
                    if (score > best_score) {
                        best_score = score; q = j; dir = -1
                    }
                }
            }
        }

        if (q == 0) {
            if (p_since_refac > 0) {
                B_inv = luinv(A[, basis])
                if (hasmissing(B_inv)) return(3)
                nb_idx = selectindex(state :>= 0)
                rhs_rem = (rows(nb_idx) > 0) ? (b - A[, nb_idx] * x[nb_idx]) : b
                x[basis] = B_inv * rhs_rem
                p_since_refac = 0
                pi_row = c[basis]' * B_inv
                rc_all = c' - pi_row * A
                for (j = 1; j <= n_tot; j++) {
                    if ((state[j] == 0 && rc_all[j] < -tol_d) ||
                        (state[j] == 1 && rc_all[j] > tol_d)) {
                        q = j
                        dir = (state[j] == 0) ? 1 : -1
                        break
                    }
                }
            }
            if (q == 0) {
                if (p_since_refac > 0) {
                    B_inv = luinv(A[, basis])
                    nb_idx = selectindex(state :>= 0)
                    rhs_rem = (rows(nb_idx) > 0) ? (b - A[, nb_idx] * x[nb_idx]) : b
                    x[basis] = B_inv * rhs_rem
                }
                return(0)
            }
        }

        iters_out = iters_out + 1
        d = B_inv * A[, q]
        d_eff = dir * d

        // Pass 1: Harris relaxed upper bound on step length
        alpha_q = (has_ub[q] != 0) ? (ub[q] - lb[q]) : .
        alpha_max = alpha_q
        delta = use_bland ? 0.0 : delta_h

        for (i = 1; i <= m; i++) {
            if (d_eff[i] > tol_piv) {
                cand = (x[basis[i]] - lb[basis[i]] + delta) / d_eff[i]
                if (missing(alpha_max) || cand < alpha_max) alpha_max = cand
            }
            else if (d_eff[i] < -tol_piv && has_ub[basis[i]] != 0) {
                cand = (ub[basis[i]] - x[basis[i]] + delta) / (-d_eff[i])
                if (missing(alpha_max) || cand < alpha_max) alpha_max = cand
            }
        }

        if (missing(alpha_max)) return(2)

        // Pass 2: Choose blocking row with largest |d_eff[i]| (or min basis idx under Bland)
        leave_row = 0
        leave_to_ub = 0
        max_piv_abs = -1.0
        best_bidx = n_tot + 100
        alpha_step = 0.0

        for (i = 1; i <= m; i++) {
            if (d_eff[i] > tol_piv) {
                ratio = (x[basis[i]] - lb[basis[i]]) / d_eff[i]
                if (ratio <= alpha_max) {
                    if (use_bland) {
                        if (basis[i] < best_bidx) {
                            best_bidx = basis[i]
                            leave_row = i; leave_to_ub = 0; alpha_step = ratio
                        }
                    }
                    else if (abs(d_eff[i]) > max_piv_abs) {
                        max_piv_abs = abs(d_eff[i])
                        leave_row = i; leave_to_ub = 0; alpha_step = ratio
                    }
                }
            }
            else if (d_eff[i] < -tol_piv && has_ub[basis[i]] != 0) {
                ratio = (ub[basis[i]] - x[basis[i]]) / (-d_eff[i])
                if (ratio <= alpha_max) {
                    if (use_bland) {
                        if (basis[i] < best_bidx) {
                            best_bidx = basis[i]
                            leave_row = i; leave_to_ub = 1; alpha_step = ratio
                        }
                    }
                    else if (abs(d_eff[i]) > max_piv_abs) {
                        max_piv_abs = abs(d_eff[i])
                        leave_row = i; leave_to_ub = 1; alpha_step = ratio
                    }
                }
            }
        }

        // Bound flip if no basic row blocked before u_q - l_q
        if (leave_row == 0) {
            if (missing(alpha_q)) return(2)
            x[basis] = x[basis] - (dir * alpha_q) * d
            x[q] = (dir == 1) ? ub[q] : lb[q]
            state[q] = (dir == 1) ? 1 : 0
            deg_streak = 0
            continue
        }

        if (alpha_step < 0.0) alpha_step = 0.0

        // Guard against stale eta pivot
        if (abs(d[leave_row]) < 1e-9 && p_since_refac > 0) {
            B_inv = luinv(A[, basis])
            if (hasmissing(B_inv)) return(3)
            nb_idx = selectindex(state :>= 0)
            rhs_rem = (rows(nb_idx) > 0) ? (b - A[, nb_idx] * x[nb_idx]) : b
            x[basis] = B_inv * rhs_rem
            p_since_refac = 0
            d = B_inv * A[, q]
            d_eff = dir * d
            if (abs(d[leave_row]) < 1e-11) return(3)
        }

        x[basis] = x[basis] - (dir * alpha_step) * d
        x[q] = x[q] + dir * alpha_step
        leave_var = basis[leave_row]
        x[leave_var] = (leave_to_ub != 0) ? ub[leave_var] : lb[leave_var]
        state[leave_var] = leave_to_ub
        state[q] = -1
        basis[leave_row] = q

        piv = d[leave_row]
        row_p = B_inv[leave_row, .] / piv
        B_inv = B_inv - d * row_p
        B_inv[leave_row, .] = row_p
        p_since_refac = p_since_refac + 1

        if (alpha_step <= 1e-13) deg_streak = deg_streak + 1
        else deg_streak = 0
    }
    return(3)
}

struct LpResult scalar dcopf_lp_solve(
    real colvector c_in,
    real matrix A_eq,
    real colvector b_eq,
    real matrix A_ub,
    real colvector b_ub,
    real colvector lb_in,
    real colvector ub_in)
{
    struct LpResult scalar out
    real scalar g, m_eq, m_ub, m, n_real, n_art, n_tot, i, j, s, idx_a
    real scalar st1, st2, p1_obj, it1, it2, piv_j, piv_val
    real colvector b, lb, ub, has_ub, c_p1, c_p2, x, state, basis, r, art_col, piv_d, nb_idx, rhs_rem
    real rowvector d_row, row_i
    real matrix A_main, A_full, B_inv

    g = rows(c_in)
    m_eq = rows(A_eq)
    m_ub = rows(A_ub)
    m = m_eq + m_ub
    n_real = g + m_ub

    if (m_eq > 0 && m_ub > 0) {
        A_main = (A_eq, J(m_eq, m_ub, 0.0)) \ (A_ub, I(m_ub))
        b = b_eq \ b_ub
    }
    else if (m_eq > 0) {
        A_main = A_eq
        b = b_eq
    }
    else {
        A_main = (A_ub, I(m_ub))
        b = b_ub
    }

    lb = lb_in \ J(m_ub, 1, 0.0)
    ub = ub_in \ J(m_ub, 1, .)
    has_ub = J(g, 1, 1) \ J(m_ub, 1, 0)
    c_p2 = c_in \ J(m_ub, 1, 0.0)
    x = J(n_real, 1, 0.0)
    state = J(n_real, 1, 0)

    for (j = 1; j <= g; j++) {
        x[j] = lb[j]
        if (ub[j] - lb[j] <= 1e-14) state[j] = 2
    }

    r = b - A_main[, 1..g] * x[1..g]
    basis = J(m, 1, 0)
    n_art = 0
    art_col = J(m, 1, 0)

    for (i = 1; i <= m; i++) {
        if (i > m_eq && r[i] >= -1e-12) {
            s = g + (i - m_eq)
            x[s] = max((0.0, r[i]))
            state[s] = -1
            basis[i] = s
        }
        else {
            n_art = n_art + 1
            art_col[n_art] = i
        }
    }

    it1 = 0
    it2 = 0
    if (n_art > 0) {
        n_tot = n_real + n_art
        A_full = (A_main, J(m, n_art, 0.0))
        lb = lb \ J(n_art, 1, 0.0)
        ub = ub \ J(n_art, 1, .)
        has_ub = has_ub \ J(n_art, 1, 0)
        c_p1 = J(n_real, 1, 0.0) \ J(n_art, 1, 1.0)
        x = x \ J(n_art, 1, 0.0)
        state = state \ J(n_art, 1, -1)

        for (j = 1; j <= n_art; j++) {
            i = art_col[j]
            idx_a = n_real + j
            A_full[i, idx_a] = (r[i] >= 0.0) ? 1.0 : -1.0
            x[idx_a] = abs(r[i])
            basis[i] = idx_a
        }

        B_inv = luinv(A_full[, basis])
        st1 = dcopf_simplex_core(A_full, b, lb, ub, has_ub, c_p1, basis, state, x, B_inv, 2000, it1)
        if (st1 != 0) {
            out.status = st1
            out.iters = it1
            return(out)
        }
        p1_obj = quadcross(c_p1, x)
        if (p1_obj > 1e-7 * (1.0 + quadsum(abs(b)))) {
            out.status = 1
            out.iters = it1
            return(out)
        }

        // Drive any remaining zero-valued artificial variable out of basis
        for (i = 1; i <= m; i++) {
            if (basis[i] > n_real) {
                d_row = B_inv[i, .] * A_full[, 1..n_real]
                piv_j = 0
                piv_val = 1e-9
                for (j = 1; j <= n_real; j++) {
                    if ((state[j] == 0 || state[j] == 1) && abs(d_row[j]) > piv_val) {
                        piv_val = abs(d_row[j])
                        piv_j = j
                    }
                }
                if (piv_j > 0) {
                    piv_d = B_inv * A_full[, piv_j]
                    row_i = B_inv[i, .] / piv_d[i]
                    B_inv = B_inv - piv_d * row_i
                    B_inv[i, .] = row_i
                    state[basis[i]] = 0
                    basis[i] = piv_j
                    state[piv_j] = -1
                }
            }
        }

        // Remove artificial columns; keep real basis
        if (max(basis) > n_real) {
            // Redundant row(s) with stuck zero artificials: keep safe via fallback
            out.status = 1
            out.iters = it1
            return(out)
        }
        A_main = A_full[, 1..n_real]
        lb = lb[1..n_real]
        ub = ub[1..n_real]
        has_ub = has_ub[1..n_real]
        x = x[1..n_real]
        state = state[1..n_real]
    }
    else {
        B_inv = I(m)
    }

    st2 = dcopf_simplex_core(A_main, b, lb, ub, has_ub, c_p2, basis, state, x, B_inv, 2000, it2)
    out.status = st2
    out.iters = it1 + it2
    if (st2 != 0) return(out)

    B_inv = luinv(A_main[, basis])
    nb_idx = selectindex(state :>= 0)
    rhs_rem = (rows(nb_idx) > 0) ? (b - A_main[, nb_idx] * x[nb_idx]) : b
    x[basis] = B_inv * rhs_rem
    out.x = x[1..g]
    out.obj = quadcross(c_p2, x)
    out.pi = (c_p2[basis]' * B_inv)'
    return(out)
}

// ---------- Single-Period SC-DCOPF Solver with Lazy N-1 Cuts ----------

struct DcOpfSol scalar dcopf_solve_sc(
    struct GridModel scalar gm,
    real colvector demand_mw,
    real colvector gen_avail,
    real scalar n1,
    real scalar viol_tol,
    real scalar max_rounds)
{
    struct DcOpfSol scalar sol
    struct LpResult scalar lp_res
    real scalar n, l, g, round_idx, total_iters, cut_rounds
    real scalar ell, k_val, dir, f_val, lim, n_cuts, idx, pos, n_add, rhs_shift_val
    real scalar mu, signed_mu, f_sh, f_eff, ms_shadow, energy_price
    real scalar tot_pd, lw_lmp, load_pay, gen_rev, cong_rent, max_base_v, max_n1_v
    real colvector pd_vec, avail, p_max_eff, p_min_eff, rhs_shift, b_eq
    real colvector pg, p_inj, flows, cong_slack, lossless_lmp, pos_pd
    real colvector non_isl, lim_base, lim_emerg, post_k, over_k
    real matrix A_eq, A_ub, cuts, new_cuts, F_post
    real colvector b_ub, o_row, h_full

    n = gm.n
    l = gm.l
    g = gm.g
    pd_vec = demand_mw
    avail = gen_avail
    p_max_eff = gm.p_max :* avail
    p_min_eff = rowmin((gm.p_min, p_max_eff))

    A_eq = J(1, g, 1.0)
    b_eq = quadsum(pd_vec)
    rhs_shift = pd_vec + gm.p_shift

    non_isl = selectindex(!gm.is_islanding)
    lim_base = (gm.rate_a :< .)
    lim_emerg = (gm.rate_emerg :< .)

    // cuts columns: (ell, k_val [0=base], dir [+1/-1])
    cuts = J(0, 3, 0)
    A_ub = J(0, g, 0.0)
    b_ub = J(0, 1, 0.0)

    total_iters = 0
    cut_rounds = 0
    pg = J(g, 1, 0.0)
    flows = J(l, 1, 0.0)

    for (round_idx = 1; round_idx <= max_rounds; round_idx++) {
        cut_rounds = round_idx
        lp_res = dcopf_lp_solve(gm.mc, A_eq, b_eq, A_ub, b_ub, p_min_eff, p_max_eff)
        if (lp_res.status != 0) _error("Mata simplex LP failed in SC-DCOPF")
        total_iters = total_iters + lp_res.iters
        pg = lp_res.x
        p_inj = gm.C_g * pg - pd_vec
        flows = gm.H * (p_inj - gm.p_shift) + gm.f_shift

        // Screen violations: (viol, ell, k_val, dir)
        new_cuts = J(0, 4, 0.0)
        for (ell = 1; ell <= l; ell++) {
            if (!lim_base[ell]) continue
            f_val = flows[ell]
            lim = gm.rate_a[ell]
            if (f_val > lim + viol_tol) {
                if (rows(cuts) == 0 || sum((cuts[,1]:==ell) :& (cuts[,2]:==0) :& (cuts[,3]:==1)) == 0) {
                    new_cuts = new_cuts \ (f_val - lim, ell, 0, 1)
                }
            }
            else if (-f_val > lim + viol_tol) {
                if (rows(cuts) == 0 || sum((cuts[,1]:==ell) :& (cuts[,2]:==0) :& (cuts[,3]:==-1)) == 0) {
                    new_cuts = new_cuts \ (-f_val - lim, ell, 0, -1)
                }
            }
        }

        if (n1 != 0 && rows(non_isl) > 0) {
            F_post = flows :+ gm.LODF[, non_isl] :* flows[non_isl]'
            for (pos = 1; pos <= rows(non_isl); pos++) {
                k_val = non_isl[pos]
                F_post[k_val, pos] = 0.0
                post_k = abs(F_post[, pos])
                for (ell = 1; ell <= l; ell++) {
                    if (!lim_emerg[ell]) continue
                    if (post_k[ell] > gm.rate_emerg[ell] + viol_tol) {
                        dir = (F_post[ell, pos] > 0.0) ? 1 : -1
                        if (rows(cuts) == 0 ||
                            sum((cuts[,1]:==ell) :& (cuts[,2]:==k_val) :& (cuts[,3]:==dir)) == 0) {
                            new_cuts = new_cuts \ (post_k[ell] - gm.rate_emerg[ell], ell, k_val, dir)
                        }
                    }
                }
            }
        }

        if (rows(new_cuts) == 0) break

        // Sort deterministically: (-viol, ell, k_val, dir)
        new_cuts = sort((-new_cuts[, 1], new_cuts[, 2], new_cuts[, 3], new_cuts[, 4]), (1, 2, 3, 4))
        n_add = min((40, rows(new_cuts)))
        for (idx = 1; idx <= n_add; idx++) {
            ell = new_cuts[idx, 2]
            k_val = new_cuts[idx, 3]
            dir = new_cuts[idx, 4]
            cuts = cuts \ (ell, k_val, dir)
            if (k_val == 0) {
                o_row = gm.H_g[ell, .]'
                f_sh = gm.f_shift[ell]
                lim = gm.rate_a[ell]
                h_full = gm.H[ell, .]'
            }
            else {
                o_row = (gm.H_g[ell, .] + gm.LODF[ell, k_val] * gm.H_g[k_val, .])'
                f_sh = gm.f_shift[ell] + gm.LODF[ell, k_val] * gm.f_shift[k_val]
                lim = gm.rate_emerg[ell]
                h_full = (gm.H[ell, .] + gm.LODF[ell, k_val] * gm.H[k_val, .])'
            }
            rhs_shift_val = quadcross(h_full, rhs_shift) - f_sh
            if (dir == 1) {
                A_ub = A_ub \ o_row'
                b_ub = b_ub \ (lim + rhs_shift_val)
            }
            else {
                A_ub = A_ub \ (-o_row')
                b_ub = b_ub \ (lim - rhs_shift_val)
            }
        }
    }

    sol.total_cost = lp_res.obj
    sol.dispatch_mw = pg
    sol.branch_flows_mw = flows
    sol.cut_rounds = cut_rounds
    sol.lp_iterations = total_iters

    cong_slack = J(n, 1, 0.0)
    ms_shadow = 0.0
    sol.binding_constraints_count = 0
    n_cuts = rows(cuts)

    for (idx = 1; idx <= n_cuts; idx++) {
        mu = -lp_res.pi[1 + idx]
        if (mu <= 1e-12) continue
        sol.binding_constraints_count = sol.binding_constraints_count + 1
        ell = cuts[idx, 1]
        k_val = cuts[idx, 2]
        dir = cuts[idx, 3]
        if (k_val == 0) {
            h_full = gm.H[ell, .]'
            f_val = flows[ell]
            f_sh = gm.f_shift[ell]
        }
        else {
            h_full = (gm.H[ell, .] + gm.LODF[ell, k_val] * gm.H[k_val, .])'
            f_val = flows[ell] + gm.LODF[ell, k_val] * flows[k_val]
            f_sh = gm.f_shift[ell] + gm.LODF[ell, k_val] * gm.f_shift[k_val]
        }
        signed_mu = (dir == 1) ? mu : -mu
        cong_slack = cong_slack - signed_mu * h_full
        f_eff = f_val - f_sh + quadcross(h_full, gm.p_shift)
        ms_shadow = ms_shadow + signed_mu * f_eff
    }

    lossless_lmp = lp_res.pi[1] :+ cong_slack
    energy_price = lossless_lmp[gm.slack_idx]
    sol.system_energy_price = energy_price
    sol.nodal_lmps = lossless_lmp
    sol.nodal_congestion = lossless_lmp :- energy_price
    sol.min_lmp = min(lossless_lmp)
    sol.max_lmp = max(lossless_lmp)

    pos_pd = rowmax((pd_vec, J(n, 1, 0.0)))
    tot_pd = quadsum(pos_pd)
    lw_lmp = (tot_pd > 0.0) ? (quadcross(lossless_lmp, pos_pd) / tot_pd) : (quadsum(lossless_lmp) / n)
    load_pay = quadcross(lossless_lmp, pd_vec)
    gen_rev = quadcross(lossless_lmp[gm.gen_bus_idx], pg)
    cong_rent = load_pay - gen_rev

    sol.load_weighted_lmp = lw_lmp
    sol.total_load_payment = load_pay
    sol.total_generator_revenue = gen_rev
    sol.producer_surplus = gen_rev - sol.total_cost
    sol.congestion_rent = cong_rent
    sol.merchandising_surplus_shadow = ms_shadow
    sol.merchandising_surplus_error = abs(cong_rent - ms_shadow)
    sol.power_balance_error_mw = abs(quadsum(pg) - quadsum(pd_vec))

    max_base_v = 0.0
    for (ell = 1; ell <= l; ell++) {
        if (lim_base[ell]) {
            max_base_v = max((max_base_v, abs(flows[ell]) - gm.rate_a[ell]))
        }
    }
    sol.max_base_flow_violation_mw = max_base_v

    max_n1_v = 0.0
    if (n1 != 0 && rows(non_isl) > 0) {
        F_post = flows :+ gm.LODF[, non_isl] :* flows[non_isl]'
        for (pos = 1; pos <= rows(non_isl); pos++) {
            F_post[non_isl[pos], pos] = 0.0
            for (ell = 1; ell <= l; ell++) {
                if (lim_emerg[ell]) {
                    max_n1_v = max((max_n1_v, abs(F_post[ell, pos]) - gm.rate_emerg[ell]))
                }
            }
        }
    }
    sol.max_n1_flow_violation_mw = max_n1_v
    return(sol)
}

// ---------- Standard Grid Parity Summary ----------

struct GridParitySummary scalar dcopf_summarize_grid(struct GridSpec scalar grid)
{
    struct GridModel scalar gm
    struct GridParitySummary scalar out
    real colvector avail

    gm = dcopf_build_grid_model(grid)
    avail = J(gm.g, 1, 1.0)
    out.grid = gm.name
    out.num_buses = gm.n
    out.num_branches = gm.l
    out.slack_index = gm.slack_idx - 1
    out.islanding_branches = sum(gm.is_islanding)
    out.is_islanding = gm.is_islanding
    out.ptdf_max_solve_residual = gm.ptdf_max_res
    out.ptdf_vs_direct_flow_max_err = gm.ptdf_vs_direct_err
    out.lodf_vs_direct_outage_max_err = gm.lodf_vs_direct_err
    out.ptdf_matrix = gm.H
    out.lodf_matrix = gm.LODF
    out.base_dcopf = dcopf_solve_sc(gm, gm.pd_base, avail, 0, 1e-7, 50)
    out.n1_sc_dcopf = dcopf_solve_sc(gm, gm.pd_base, avail, 1, 1e-7, 50)
    return(out)
}

// ---------- Quantile & OLS / HC1 / Newey-West HAC / CR1 Inference ----------

real scalar dcopf_type7_quantile(real colvector vals, real scalar q)
{
    real colvector sv
    real scalar n, pos, lo, hi, frac
    n = rows(vals)
    if (n == 0) return(0.0)
    if (n == 1) return(vals[1])
    sv = sort(vals, 1)
    pos = min((1.0, max((0.0, q)))) * (n - 1.0)
    lo = floor(pos) + 1
    hi = min((n, lo + 1))
    frac = pos - floor(pos)
    return(sv[lo] + frac * (sv[hi] - sv[lo]))
}

struct OlsResult scalar dcopf_ols_inference(
    real matrix X,
    real colvector y,
    real colvector cluster_ids,
    real scalar has_clusters_in,
    real scalar hac_max_lag)
{
    struct OlsResult scalar out
    real scalar n, k, dof, rss, tss, sigma2, hc1_scale, max_lag, lag, w
    real scalar g_cl, cr1_scale, t_dof, r2, adj_r2, slope_start, q_slopes
    real scalar f_stat, f_pval, wald_stat, wald_pval, i
    real matrix Q, R, xtx_inv, Xe, meat_hc, v_hc1, meat_hac, G, v_hac
    real matrix scores, meat_cl, v_cl, v_active, sub_v
    real colvector beta, y_hat, resid, y_c, se_an, se_hc1, se_hac, se_cr1
    real colvector se_active, uniq_c, sub_b, t_stats, p_vals

    n = rows(X)
    k = cols(X)
    dof = n - k
    qrd(X, Q = ., R = .)
    beta = solveupper(R[1..k, 1..k], Q[, 1..k]' * y)
    y_hat = X * beta
    resid = y - y_hat
    rss = quadcross(resid, resid)
    y_c = y :- (quadsum(y) / n)
    tss = quadcross(y_c, y_c)
    sigma2 = rss / dof

    xtx_inv = invsym(quadcross(X, X))
    se_an = sqrt(rowmax((J(k, 1, 0.0), sigma2 * diagonal(xtx_inv))))

    hc1_scale = n / dof
    Xe = X :* resid
    meat_hc = hc1_scale * (Xe' * Xe)
    v_hc1 = xtx_inv * meat_hc * xtx_inv
    se_hc1 = sqrt(rowmax((J(k, 1, 0.0), diagonal(v_hc1))))

    max_lag = min((hac_max_lag, n - 1))
    meat_hac = meat_hc
    for (lag = 1; lag <= max_lag; lag++) {
        w = hc1_scale * (1.0 - lag / (max_lag + 1.0))
        G = Xe[(lag + 1)::n, .]' * Xe[1::(n - lag), .]
        meat_hac = meat_hac + w * (G + G')
    }
    v_hac = xtx_inv * meat_hac * xtx_inv
    se_hac = sqrt(rowmax((J(k, 1, 0.0), diagonal(v_hac))))

    v_active = v_hc1
    se_active = se_hc1
    t_dof = dof
    out.has_clusters = 0
    out.num_clusters = 0
    se_cr1 = J(k, 1, 0.0)

    if (has_clusters_in != 0) {
        uniq_c = uniqrows(cluster_ids)
        g_cl = rows(uniq_c)
        if (g_cl >= 2) {
            out.has_clusters = 1
            out.num_clusters = g_cl
            scores = J(g_cl, k, 0.0)
            for (i = 1; i <= g_cl; i++) {
                scores[i, .] = quadcolsum(select(Xe, cluster_ids :== uniq_c[i]))
            }
            cr1_scale = (g_cl / (g_cl - 1.0)) * ((n - 1.0) / dof)
            meat_cl = cr1_scale * (scores' * scores)
            v_cl = xtx_inv * meat_cl * xtx_inv
            se_cr1 = sqrt(rowmax((J(k, 1, 0.0), diagonal(v_cl))))
            v_active = v_cl
            se_active = se_cr1
            t_dof = g_cl - 1.0
        }
    }

    t_stats = J(k, 1, 0.0)
    p_vals = J(k, 1, 1.0)
    for (i = 1; i <= k; i++) {
        if (se_active[i] > 0.0) {
            t_stats[i] = beta[i] / se_active[i]
            p_vals[i] = 2.0 * ttail(t_dof, abs(t_stats[i]))
        }
    }

    r2 = (tss > 0.0) ? min((1.0, max((0.0, 1.0 - rss / tss)))) : 1.0
    adj_r2 = (tss > 0.0) ? (1.0 - ((n - 1.0) / dof) * (1.0 - r2)) : 1.0
    slope_start = (k > 1) ? 2 : 1
    q_slopes = k - slope_start + 1
    f_stat = (tss > rss && sigma2 > 0.0 && q_slopes > 0) ? (((tss - rss) / q_slopes) / sigma2) : 0.0
    f_pval = Ftail(q_slopes, dof, f_stat)

    sub_b = beta[slope_start::k]
    sub_v = v_active[slope_start::k, slope_start::k]
    wald_stat = max((0.0, quadcross(sub_b, lusolve(sub_v, sub_b))))
    wald_pval = chi2tail(q_slopes, wald_stat)

    out.num_obs = n
    out.num_params = k
    out.residual_dof = dof
    out.coefficients = beta
    out.se_analytic = se_an
    out.se_hc1_sandwich = se_hc1
    out.se_newey_west_hac = se_hac
    out.t_stats = t_stats
    out.p_values = p_vals
    out.r_squared = r2
    out.adj_r_squared = adj_r2
    out.f_stat = f_stat
    out.f_p_value = f_pval
    out.wald_chi2_stat = wald_stat
    out.wald_chi2_p_value = wald_pval
    out.se_cluster_cr1 = se_cr1
    return(out)
}

// ---------- Multi-Hour Dispatch on Imported Hourly CSV Matrix ----------

struct HourlySummary scalar dcopf_run_hourly(
    struct GridModel scalar gm,
    string scalar input_path,
    real matrix pd_mat,
    real colvector solar_cf,
    real colvector wind_cf)
{
    struct HourlySummary scalar out
    struct LpResult scalar lp_res
    real scalar h_count, n, g, l, n_lim, t, idx, ell, dir, round_idx
    real scalar mu, cost, lam_sys, lw_lmp, load_pay, gen_rev, tot_pos, f_val, lim
    real scalar w1, w2, lw_mean, denom, lw_std, has_cl, any_bind
    real colvector is_solar, is_wind, lim_idx, f_sh_lim, rate_lim
    real colvector p_max_eff, p_min_eff, pd_t, pos_pd, avail_t, pg, flows, cong, lmp
    real colvector hourly_cost, hourly_load_pay, hourly_cong_rent, hourly_energy, hourly_lmp
    real colvector b_eq, b_ub, b_ub_all_t, w_vec, x_vec, diff, cl_ids
    real matrix H_lim, H_g_lim, h_pd_shift, b_ub_pos, b_ub_neg, A_eq, A_ub, cuts, new_cuts
    real matrix avail_mat, X_ols

    h_count = rows(pd_mat)
    n = gm.n
    g = gm.g
    l = gm.l

    is_solar = J(g, 1, 0)
    is_wind = J(g, 1, 0)
    for (idx = 1; idx <= g; idx++) {
        if (strpos(strupper(gm.fuels[idx]), "SUN") > 0 ||
            strpos(strupper(gm.fuels[idx]), "SOLAR") > 0 ||
            strpos(strupper(gm.fuels[idx]), "PV") > 0) is_solar[idx] = 1
        if (strpos(strupper(gm.fuels[idx]), "WND") > 0 ||
            strpos(strupper(gm.fuels[idx]), "WIND") > 0) is_wind[idx] = 1
    }

    avail_mat = J(h_count, g, 1.0)
    for (idx = 1; idx <= g; idx++) {
        if (is_solar[idx]) avail_mat[, idx] = solar_cf
        else if (is_wind[idx]) avail_mat[, idx] = wind_cf
    }

    lim_idx = selectindex(gm.rate_a :< .)
    n_lim = rows(lim_idx)
    H_lim = gm.H[lim_idx, .]
    H_g_lim = gm.H_g[lim_idx, .]
    f_sh_lim = gm.f_shift[lim_idx]
    rate_lim = gm.rate_a[lim_idx]

    h_pd_shift = (pd_mat :+ gm.p_shift') * H_lim' :- f_sh_lim'
    b_ub_pos = rate_lim' :+ h_pd_shift
    b_ub_neg = rate_lim' :- h_pd_shift

    A_eq = J(1, g, 1.0)
    hourly_cost = J(h_count, 1, 0.0)
    hourly_load_pay = J(h_count, 1, 0.0)
    hourly_cong_rent = J(h_count, 1, 0.0)
    hourly_energy = rowsum(pd_mat)
    hourly_lmp = J(h_count, 1, 0.0)
    out.congested_hours = 0

    for (t = 1; t <= h_count; t++) {
        p_max_eff = gm.p_max :* avail_mat[t, .]'
        p_min_eff = rowmin((gm.p_min, p_max_eff))
        b_eq = hourly_energy[t]

        // Lazy base-case cutting plane: 76% of hours finish in Round 1 with m=1!
        cuts = J(0, 2, 0) // (pos_in_lim, dir)
        A_ub = J(0, g, 0.0)
        b_ub = J(0, 1, 0.0)
        pg = J(g, 1, 0.0)

        for (round_idx = 1; round_idx <= 30; round_idx++) {
            lp_res = dcopf_lp_solve(gm.mc, A_eq, b_eq, A_ub, b_ub, p_min_eff, p_max_eff)
            if (lp_res.status != 0) _error("Hourly Mata simplex failed")
            pg = lp_res.x
            flows = H_g_lim * pg - h_pd_shift[t, .]'

            new_cuts = J(0, 3, 0.0)
            for (ell = 1; ell <= n_lim; ell++) {
                f_val = flows[ell]
                lim = rate_lim[ell]
                if (f_val > lim + 1e-7) {
                    if (rows(cuts) == 0 || sum((cuts[,1]:==ell) :& (cuts[,2]:==1)) == 0) {
                        new_cuts = new_cuts \ (f_val - lim, ell, 1)
                    }
                }
                else if (-f_val > lim + 1e-7) {
                    if (rows(cuts) == 0 || sum((cuts[,1]:==ell) :& (cuts[,2]:==-1)) == 0) {
                        new_cuts = new_cuts \ (-f_val - lim, ell, -1)
                    }
                }
            }
            if (rows(new_cuts) == 0) break
            new_cuts = sort((-new_cuts[, 1], new_cuts[, 2], new_cuts[, 3]), (1, 2, 3))
            for (idx = 1; idx <= rows(new_cuts); idx++) {
                ell = new_cuts[idx, 2]
                dir = new_cuts[idx, 3]
                cuts = cuts \ (ell, dir)
                if (dir == 1) {
                    A_ub = A_ub \ H_g_lim[ell, .]
                    b_ub = b_ub \ b_ub_pos[t, ell]
                }
                else {
                    A_ub = A_ub \ (-H_g_lim[ell, .])
                    b_ub = b_ub \ b_ub_neg[t, ell]
                }
            }
        }

        cost = lp_res.obj
        lam_sys = lp_res.pi[1]
        cong = J(n, 1, 0.0)
        any_bind = 0
        for (idx = 1; idx <= rows(cuts); idx++) {
            mu = -lp_res.pi[1 + idx]
            if (mu > 1e-9) any_bind = 1
            if (mu > 1e-12) {
                ell = cuts[idx, 1]
                dir = cuts[idx, 2]
                cong = cong - ((dir == 1) ? mu : -mu) * H_lim[ell, .]'
            }
        }
        if (any_bind != 0) out.congested_hours = out.congested_hours + 1

        lmp = lam_sys :+ cong
        pd_t = pd_mat[t, .]'
        pos_pd = rowmax((pd_t, J(n, 1, 0.0)))
        tot_pos = quadsum(pos_pd)
        lw_lmp = (tot_pos > 0.0) ? (quadcross(lmp, pos_pd) / tot_pos) : (quadsum(lmp) / n)
        load_pay = quadcross(lmp, pd_t)
        gen_rev = quadcross(lmp[gm.gen_bus_idx], pg)

        hourly_cost[t] = cost
        hourly_load_pay[t] = load_pay
        hourly_cong_rent[t] = load_pay - gen_rev
        hourly_lmp[t] = lw_lmp
    }

    w_vec = select(hourly_energy, hourly_energy :> 0.0)
    x_vec = select(hourly_lmp, hourly_energy :> 0.0)
    w1 = quadsum(w_vec)
    w2 = quadcross(w_vec, w_vec)
    lw_mean = (w1 > 0.0) ? (quadcross(w_vec, x_vec) / w1) : (quadsum(hourly_lmp) / h_count)
    denom = (w1 > 0.0) ? (w1 - w2 / w1) : 0.0
    diff = x_vec :- lw_mean
    lw_std = (rows(w_vec) >= 2 && denom > 0.0) ? sqrt(max((0.0, quadcross(w_vec, diff :* diff) / denom))) : 0.0

    out.mode = "hourly_profile_dispatch"
    out.input_path = input_path
    out.grid = gm.name
    out.hours = h_count
    out.total_production_cost = quadsum(hourly_cost)
    out.total_load_payment = quadsum(hourly_load_pay)
    out.total_congestion_rent = quadsum(hourly_cong_rent)
    out.total_energy_served_mwh = quadsum(hourly_energy)
    out.load_weighted_lmp_mean = lw_mean
    out.load_weighted_lmp_std = lw_std
    out.lmp_min = min(hourly_lmp)
    out.lmp_p50 = dcopf_type7_quantile(hourly_lmp, 0.50)
    out.lmp_max = max(hourly_lmp)
    out.hourly_lmp = hourly_lmp
    out.hourly_load = hourly_energy
    out.has_ols = 0

    if (h_count >= 3) {
        X_ols = (J(h_count, 1, 1.0), hourly_energy)
        cl_ids = floor((0::(h_count - 1)) :/ 24.0)
        has_cl = (floor(h_count / 24.0) >= 2) ? 1 : 0
        out.ols = dcopf_ols_inference(X_ols, hourly_lmp, cl_ids, has_cl, 24)
        out.has_ols = 1
    }
    return(out)
}

// ---------- Built-in Stata Mata LinearProgram() Cross-Check ----------

real rowvector dcopf_check_builtin_lp(struct GridModel scalar gm)
{
    class LinearProgram scalar q
    real colvector lim_idx, h_pd_shift, rhs_pos, rhs_neg, rhs_ub, p_lp, nz_rows
    real matrix A_ub
    real scalar n_lim, conv, val, cost_diff, disp_diff
    struct DcOpfSol scalar ref

    lim_idx = selectindex(gm.rate_a :< .)
    n_lim = rows(lim_idx)
    h_pd_shift = (gm.H[lim_idx, .] * (gm.pd_base + gm.p_shift)) - gm.f_shift[lim_idx]
    rhs_pos = gm.rate_a[lim_idx] + h_pd_shift
    rhs_neg = gm.rate_a[lim_idx] - h_pd_shift
    A_ub = gm.H_g[lim_idx, .] \ (-gm.H_g[lim_idx, .])
    rhs_ub = rhs_pos \ rhs_neg
    nz_rows = selectindex(rowsum(abs(A_ub)) :> 1e-12)

    q = LinearProgram()
    q.setCoefficients(gm.mc')
    q.setMaxOrMin("min")
    q.setEquality(J(1, gm.g, 1.0), quadsum(gm.pd_base))
    if (rows(nz_rows) > 0) {
        q.setInequality(A_ub[nz_rows, .], rhs_ub[nz_rows])
    }
    q.setBounds(gm.p_min', gm.p_max')
    q.setTol(1e-10)
    q.setMaxiter(2000)
    val = q.optimize()
    conv = q.converged()
    p_lp = q.parameters()'

    ref = dcopf_solve_sc(gm, gm.pd_base, J(gm.g, 1, 1.0), 0, 1e-7, 50)
    cost_diff = abs(val - ref.total_cost)
    disp_diff = max(abs(p_lp - ref.dispatch_mw))
    return((conv, val, cost_diff, disp_diff))
}

// ---------- Real EIA Form 860 & Form 923 RFC-4180 Reader & Calibration ----------

string rowvector rfc4180_split_row(string scalar raw_line)
{
    string scalar s, ch, tok
    string rowvector out
    real scalar len, i, in_q, n_cols, cap

    s = raw_line
    len = strlen(s)
    cap = 16
    out = J(1, cap, "")
    n_cols = 0
    tok = ""
    in_q = 0
    i = 1
    while (i <= len) {
        ch = substr(s, i, 1)
        if (in_q) {
            if (ch == `"""') {
                if (i < len && substr(s, i + 1, 1) == `"""') {
                    tok = tok + `"""'
                    i = i + 2
                    continue
                }
                else {
                    in_q = 0
                    i = i + 1
                    continue
                }
            }
            else {
                tok = tok + ch
                i = i + 1
                continue
            }
        }
        else {
            if (ch == `"""' && tok == "") {
                in_q = 1
                i = i + 1
                continue
            }
            else if (ch == ",") {
                n_cols = n_cols + 1
                if (n_cols > cap) {
                    cap = cap * 2
                    out = out, J(1, cap - cols(out), "")
                }
                out[n_cols] = tok
                tok = ""
                i = i + 1
                continue
            }
            else {
                tok = tok + ch
                i = i + 1
                continue
            }
        }
    }
    n_cols = n_cols + 1
    if (n_cols > cols(out)) out = out, J(1, n_cols - cols(out), "")
    out[n_cols] = tok
    return(out[1..n_cols])
}

string matrix rfc4180_read_selected(string scalar path, string rowvector target_headers, real scalar skip_rows)
{
    real scalar fh, r_idx, qcnt, i, k, n_targ, col_i, nrows, cap, len
    string scalar line, next_l, ch, h_norm
    string rowvector fields, norm_hdrs
    real rowvector col_pos
    string matrix out

    fh = fopen(path, "r")
    r_idx = 0
    n_targ = cols(target_headers)
    col_pos = J(1, n_targ, 0)
    cap = 16384
    out = J(cap, n_targ, "")
    nrows = 0

    while ((line = fget(fh)) != J(0, 0, "")) {
        if (r_idx == 0 && substr(line, 1, 3) == char(239) + char(187) + char(191)) {
            line = substr(line, 4, .)
        }
        // Merge embedded newlines inside quoted CSV cells by counting quote parity
        qcnt = 0
        len = strlen(line)
        for (i = 1; i <= len; i++) {
            if (substr(line, i, 1) == `"""') qcnt = qcnt + 1
        }
        while (mod(qcnt, 2) == 1) {
            next_l = fget(fh)
            if (next_l == J(0, 0, "")) break
            len = strlen(next_l)
            for (i = 1; i <= len; i++) {
                if (substr(next_l, i, 1) == `"""') qcnt = qcnt + 1
            }
            line = line + " " + next_l
        }

        r_idx = r_idx + 1
        if (r_idx <= skip_rows) continue

        fields = rfc4180_split_row(line)
        if (r_idx == skip_rows + 1) {
            norm_hdrs = J(1, cols(fields), "")
            for (i = 1; i <= cols(fields); i++) {
                h_norm = strtrim(stritrim(subinstr(subinstr(fields[i], char(10), " ", .), char(13), " ", .)))
                norm_hdrs[i] = h_norm
            }
            for (k = 1; k <= n_targ; k++) {
                for (i = 1; i <= cols(norm_hdrs); i++) {
                    if (norm_hdrs[i] == target_headers[k]) {
                        col_pos[k] = i
                        break
                    }
                }
                if (col_pos[k] == 0) _error("Missing expected EIA CSV column: " + target_headers[k])
            }
            continue
        }

        nrows = nrows + 1
        if (nrows > cap) {
            cap = cap * 2
            out = out \ J(cap - rows(out), n_targ, "")
        }
        for (k = 1; k <= n_targ; k++) {
            col_i = col_pos[k]
            if (col_i <= cols(fields)) out[nrows, k] = fields[col_i]
        }
    }
    fclose(fh)
    return(out[1..nrows, .])
}

real scalar eia_clean_num(string scalar raw)
{
    string scalar s
    s = strtrim(subinstr(raw, ",", "", .))
    if (s == "" || s == "." || s == "nan" || s == "NM" || s == "nm" || s == "NA" || s == "N/A") return(.)
    return(strtoreal(s))
}

real scalar eia_is_zero_fuel(string scalar f)
{
    return(f == "SUN" || f == "WND" || f == "WAT" || f == "MWH" || f == "GEO")
}

real scalar eia_marginal_cost(string scalar fuel, string scalar pm, real scalar hr)
{
    real scalar vom
    if (eia_is_zero_fuel(fuel)) return(0.0)
    if (fuel == "NUC") return(8.50)
    if (fuel == "NG" || fuel == "OG" || fuel == "BFG") {
        vom = (pm == "CA" || pm == "CC" || pm == "CS" || pm == "CT") ? 2.50 : 5.00
        return(hr * 3.50 + vom)
    }
    if (fuel == "BIT" || fuel == "RC" || fuel == "WC" || fuel == "ANT") return(hr * 2.50 + 4.50)
    if (fuel == "SUB" || fuel == "LIG" || fuel == "SGC") return(hr * 2.10 + 4.50)
    if (fuel == "DFO" || fuel == "RFO" || fuel == "KER" || fuel == "JF" ||
        fuel == "PC" || fuel == "WO" || fuel == "PET") return(hr * 16.50 + 5.00)
    if (fuel == "LFG" || fuel == "OBG" || fuel == "WDS" || fuel == "AB" ||
        fuel == "BLQ" || fuel == "MSW" || fuel == "OBS" || fuel == "SLW" || fuel == "WDL") return(hr * 2.00 + 4.50)
    return(hr * 3.50 + 5.00)
}

void dcopf_calibrate_eia_and_solve(
    string scalar p860,
    string scalar p923,
    struct EiaGridResult scalar res30,
    struct EiaGridResult scalar res118)
{
    real scalar fh, skip860, n923, n860, i, j, k, n_val, n_u, pid, mm, mw, hr
    real scalar s_mm, s_mw, np_cap, sum_cap, cap_v, mc_v, total_cap, w_mc
    real scalar idx_lo, idx_hi, idx_mid
    real scalar g_cnt, rank_pos, gen_idx, q_val, target, chosen_idx, allow_vre, found
    string scalar first_l, pm, fu, gid, cf_str, pid_s
    string matrix raw923, raw860, u_str
    real matrix num_ex, num_pf, u_num, rank_tbl
    real colvector p9_id, p9_mm, p9_mw, p9_hr, keep9, ord_ex, ord_pf, med_vals
    real colvector perm_u, caps_u, mcs_u, cum_cap, g_ranked, avail_cal
    string colvector p9_pm, p9_fu, f_uniq, keys_ex, keys_pf, sort_keys
    transmorphic scalar map_ex, map_pf, map_fm
    struct GridSpec scalar g_base, g_cal
    struct GridModel scalar gm_cal

    fh = fopen(p860, "r")
    first_l = fget(fh)
    fclose(fh)
    skip860 = (strpos(first_l, "Plant Code") > 0) ? 0 : 1

    raw860 = rfc4180_read_selected(p860, (
        "Plant Code", "Generator ID", "Prime Mover", "Energy Source 1",
        "Nameplate Capacity (MW)", "Summer Capacity (MW)"
    ), skip860)
    raw923 = rfc4180_read_selected(p923, (
        "Plant Id", "Reported Prime Mover", "Reported Fuel Type Code",
        "Elec Fuel Consumption MMBtu", "Net Generation (Megawatthours)"
    ), 0)

    n923 = rows(raw923)
    p9_id = J(n923, 1, .)
    p9_pm = J(n923, 1, "")
    p9_fu = J(n923, 1, "")
    p9_mm = J(n923, 1, 0.0)
    p9_mw = J(n923, 1, 0.0)
    p9_hr = J(n923, 1, .)
    keep9 = J(n923, 1, 0)

    for (i = 1; i <= n923; i++) {
        pid = eia_clean_num(raw923[i, 1])
        pm = strupper(strtrim(raw923[i, 2]))
        fu = strupper(strtrim(raw923[i, 3]))
        mm = eia_clean_num(raw923[i, 4])
        mw = eia_clean_num(raw923[i, 5])
        if (missing(mm)) mm = 0.0
        if (missing(mw)) mw = 0.0
        if (!missing(pid) && !eia_is_zero_fuel(fu) && mw > 100.0 && mm > 0.0) {
            hr = mm / mw
            if (hr >= 3.0 && hr <= 25.0) {
                p9_id[i] = round(pid)
                p9_pm[i] = pm
                p9_fu[i] = fu
                p9_mm[i] = mm
                p9_mw[i] = mw
                p9_hr[i] = hr
                keep9[i] = 1
            }
        }
    }

    p9_id = select(p9_id, keep9)
    p9_pm = select(p9_pm, keep9)
    p9_fu = select(p9_fu, keep9)
    p9_mm = select(p9_mm, keep9)
    p9_mw = select(p9_mw, keep9)
    p9_hr = select(p9_hr, keep9)
    n_val = rows(p9_id)

    // Group (plant_id, pm, fuel)
    keys_ex = (strtrim(strofreal(p9_id, "%20.0f")) :+ "|" :+ p9_pm :+ "|" :+ p9_fu)
    ord_ex = order(keys_ex, 1)
    keys_ex = keys_ex[ord_ex]
    num_ex = (p9_mm[ord_ex], p9_mw[ord_ex])

    map_ex = asarray_create()
    map_pf = asarray_create()
    map_fm = asarray_create()

    i = 1
    while (i <= n_val) {
        j = i + 1
        s_mm = num_ex[i, 1]; s_mw = num_ex[i, 2]
        while (j <= n_val) {
            if (keys_ex[j] != keys_ex[i]) break
            s_mm = s_mm + num_ex[j, 1]
            s_mw = s_mw + num_ex[j, 2]
            j = j + 1
        }
        hr = s_mm / s_mw
        if (hr >= 3.0 && hr <= 25.0) asarray(map_ex, keys_ex[i], hr)
        i = j
    }

    keys_pf = (strtrim(strofreal(p9_id, "%20.0f")) :+ "|" :+ p9_fu)
    ord_pf = order(keys_pf, 1)
    keys_pf = keys_pf[ord_pf]
    num_pf = (p9_mm[ord_pf], p9_mw[ord_pf])
    i = 1
    while (i <= n_val) {
        j = i + 1
        s_mm = num_pf[i, 1]; s_mw = num_pf[i, 2]
        while (j <= n_val) {
            if (keys_pf[j] != keys_pf[i]) break
            s_mm = s_mm + num_pf[j, 1]
            s_mw = s_mw + num_pf[j, 2]
            j = j + 1
        }
        hr = s_mm / s_mw
        if (hr >= 3.0 && hr <= 25.0) asarray(map_pf, keys_pf[i], hr)
        i = j
    }

    f_uniq = uniqrows(p9_fu)
    for (i = 1; i <= rows(f_uniq); i++) {
        med_vals = sort(select(p9_hr, p9_fu :== f_uniq[i]), 1)
        idx_hi = rows(med_vals)
        if (mod(idx_hi, 2) == 1) {
            hr = med_vals[(idx_hi + 1) / 2]
        }
        else {
            hr = 0.5 * (med_vals[idx_hi / 2] + med_vals[idx_hi / 2 + 1])
        }
        asarray(map_fm, f_uniq[i], hr)
    }

    // Join EIA-860 units
    n860 = rows(raw860)
    u_num = J(n860, 3, 0.0) // (mc, plant_code, cap)
    u_str = J(n860, 2, "")  // (generator_id, fuel)
    n_u = 0

    for (i = 1; i <= n860; i++) {
        pid = eia_clean_num(raw860[i, 1])
        if (missing(pid)) continue
        pid = round(pid)
        gid = strtrim(raw860[i, 2])
        pm = strupper(strtrim(raw860[i, 3]))
        fu = strupper(strtrim(raw860[i, 4]))
        np_cap = eia_clean_num(raw860[i, 5])
        if (missing(np_cap)) np_cap = 0.0
        sum_cap = eia_clean_num(raw860[i, 6])
        cap_v = missing(sum_cap) ? np_cap : sum_cap
        if (cap_v <= 0.0) continue

        pid_s = strtrim(strofreal(pid, "%20.0f"))
        if (eia_is_zero_fuel(fu) || fu == "NUC") {
            hr = 0.0
        }
        else if (asarray_contains(map_ex, pid_s + "|" + pm + "|" + fu)) {
            hr = asarray(map_ex, pid_s + "|" + pm + "|" + fu)
        }
        else if (asarray_contains(map_pf, pid_s + "|" + fu)) {
            hr = asarray(map_pf, pid_s + "|" + fu)
        }
        else if (asarray_contains(map_fm, fu)) {
            hr = asarray(map_fm, fu)
        }
        else {
            continue
        }

        mc_v = eia_marginal_cost(fu, pm, hr)
        n_u = n_u + 1
        u_num[n_u, .] = (mc_v, pid, cap_v)
        u_str[n_u, .] = (gid, fu)
    }

    u_num = u_num[1..n_u, .]
    u_str = u_str[1..n_u, .]

    sort_keys = J(n_u, 1, "")
    for (i = 1; i <= n_u; i++) {
        sort_keys[i] = sprintf("%025.12f|%012.0f|", u_num[i, 1], u_num[i, 2]) + u_str[i, 1]
    }
    perm_u = order(sort_keys, 1)
    u_num = u_num[perm_u, .]
    u_str = u_str[perm_u, .]

    caps_u = u_num[, 3]
    mcs_u = u_num[, 1]
    total_cap = quadsum(caps_u)
    w_mc = (total_cap > 0.0) ? (quadcross(caps_u, mcs_u) / total_cap) : 0.0
    cum_cap = runningsum(caps_u)

    for (k = 1; k <= 2; k++) {
        g_base = (k == 1) ? dcopf_grid_ieee30() : dcopf_grid_ieee118()
        g_cnt = rows(g_base.generators)
        rank_tbl = (g_base.generators[, 4], (1::g_cnt))
        g_ranked = sort(rank_tbl, (1, 2))[, 2]
        g_cal = g_base
        g_cal.name = g_base.name + " (EIA-860/923 Calibrated)"

        for (rank_pos = 1; rank_pos <= g_cnt; rank_pos++) {
            gen_idx = g_ranked[rank_pos]
            q_val = (rank_pos - 0.5) / g_cnt
            target = q_val * max((total_cap, 1.0))

            // Binary search lower_bound in cum_cap >= target
            idx_lo = 1; idx_hi = n_u
            while (idx_lo < idx_hi) {
                idx_mid = floor((idx_lo + idx_hi) / 2)
                if (cum_cap[idx_mid] < target) idx_lo = idx_mid + 1
                else idx_hi = idx_mid
            }
            chosen_idx = idx_lo
            cf_str = u_str[chosen_idx, 2]
            allow_vre = (g_cnt >= 12 && (rank_pos - 1) < floor(g_cnt / 4))
            if ((cf_str == "SUN" || cf_str == "WND") && !allow_vre) {
                found = 0
                for (j = chosen_idx; j <= n_u; j++) {
                    if (u_str[j, 2] != "SUN" && u_str[j, 2] != "WND") {
                        chosen_idx = j; found = 1; break
                    }
                }
                if (!found) {
                    for (j = chosen_idx - 1; j >= 1; j--) {
                        if (u_str[j, 2] != "SUN" && u_str[j, 2] != "WND") {
                            chosen_idx = j; found = 1; break
                        }
                    }
                }
            }
            g_cal.generators[gen_idx, 4] = u_num[chosen_idx, 1] + 1e-4 * (rank_pos - 1)
            g_cal.fuels[gen_idx] = u_str[chosen_idx, 2]
        }

        gm_cal = dcopf_build_grid_model(g_cal)
        avail_cal = J(gm_cal.g, 1, 1.0)
        if (k == 1) {
            res30.grid = g_cal.name
            res30.calibrated_units = n_u
            res30.total_capacity_mw = total_cap
            res30.weighted_mean_mc = w_mc
            res30.base_dcopf = dcopf_solve_sc(gm_cal, gm_cal.pd_base, avail_cal, 0, 1e-7, 50)
            res30.n1_sc_dcopf = dcopf_solve_sc(gm_cal, gm_cal.pd_base, avail_cal, 1, 1e-7, 50)
        }
        else {
            res118.grid = g_cal.name
            res118.calibrated_units = n_u
            res118.total_capacity_mw = total_cap
            res118.weighted_mean_mc = w_mc
            res118.base_dcopf = dcopf_solve_sc(gm_cal, gm_cal.pd_base, avail_cal, 0, 1e-7, 50)
            res118.n1_sc_dcopf = dcopf_solve_sc(gm_cal, gm_cal.pd_base, avail_cal, 1, 1e-7, 50)
        }
    }
}

// ---------- JSON Writers for Domain Structs ----------

void jb_write_dcopf_sol(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                        struct DcOpfSol scalar sol, real scalar include_vec, string scalar tail)
{
    string scalar s2
    s2 = ind + "  "
    jb_add(jb, ind + json_esc(key) + ": {")
    jb_add(jb, s2 + json_esc("total_cost") + ": " + json_num(sol.total_cost) + ",")
    jb_add(jb, s2 + json_esc("system_energy_price") + ": " + json_num(sol.system_energy_price) + ",")
    jb_add(jb, s2 + json_esc("load_weighted_lmp") + ": " + json_num(sol.load_weighted_lmp) + ",")
    jb_add(jb, s2 + json_esc("min_lmp") + ": " + json_num(sol.min_lmp) + ",")
    jb_add(jb, s2 + json_esc("max_lmp") + ": " + json_num(sol.max_lmp) + ",")
    jb_add(jb, s2 + json_esc("total_load_payment") + ": " + json_num(sol.total_load_payment) + ",")
    jb_add(jb, s2 + json_esc("total_generator_revenue") + ": " + json_num(sol.total_generator_revenue) + ",")
    jb_add(jb, s2 + json_esc("producer_surplus") + ": " + json_num(sol.producer_surplus) + ",")
    jb_add(jb, s2 + json_esc("congestion_rent") + ": " + json_num(sol.congestion_rent) + ",")
    jb_add(jb, s2 + json_esc("merchandising_surplus_shadow") + ": " + json_num(sol.merchandising_surplus_shadow) + ",")
    jb_add(jb, s2 + json_esc("merchandising_surplus_error") + ": " + json_num(sol.merchandising_surplus_error) + ",")
    jb_add(jb, s2 + json_esc("power_balance_error_mw") + ": " + json_num(sol.power_balance_error_mw) + ",")
    jb_add(jb, s2 + json_esc("max_base_flow_violation_mw") + ": " + json_num(sol.max_base_flow_violation_mw) + ",")
    jb_add(jb, s2 + json_esc("max_n1_flow_violation_mw") + ": " + json_num(sol.max_n1_flow_violation_mw) + ",")
    jb_add(jb, s2 + json_esc("binding_constraints_count") + ": " + json_int(sol.binding_constraints_count) + ",")
    jb_add(jb, s2 + json_esc("cut_rounds") + ": " + json_int(sol.cut_rounds) + ",")
    jb_add(jb, s2 + json_esc("lp_iterations") + ": " + json_int(sol.lp_iterations) + (include_vec ? "," : ""))
    if (include_vec != 0) {
        jb_write_num_vec(jb, s2, "dispatch_mw", sol.dispatch_mw, 1)
        jb_write_num_vec(jb, s2, "branch_flows_mw", sol.branch_flows_mw, 1)
        jb_write_num_vec(jb, s2, "nodal_lmps", sol.nodal_lmps, 1)
        jb_write_num_vec(jb, s2, "nodal_congestion", sol.nodal_congestion, 0)
    }
    jb_add(jb, ind + "}" + tail)
}

void jb_write_grid_parity(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                          struct GridParitySummary scalar gp, string scalar tail)
{
    string scalar s2
    s2 = ind + "  "
    jb_add(jb, ind + json_esc(key) + ": {")
    jb_add(jb, s2 + json_esc("grid") + ": " + json_esc(gp.grid) + ",")
    jb_add(jb, s2 + json_esc("num_buses") + ": " + json_int(gp.num_buses) + ",")
    jb_add(jb, s2 + json_esc("num_branches") + ": " + json_int(gp.num_branches) + ",")
    jb_add(jb, s2 + json_esc("slack_index") + ": " + json_int(gp.slack_index) + ",")
    jb_add(jb, s2 + json_esc("islanding_branches") + ": " + json_int(gp.islanding_branches) + ",")
    jb_write_bool_vec(jb, s2, "is_islanding", gp.is_islanding, 1)
    jb_add(jb, s2 + json_esc("ptdf_max_solve_residual") + ": " + json_num(gp.ptdf_max_solve_residual) + ",")
    jb_add(jb, s2 + json_esc("ptdf_vs_direct_flow_max_err") + ": " + json_num(gp.ptdf_vs_direct_flow_max_err) + ",")
    jb_add(jb, s2 + json_esc("lodf_vs_direct_outage_max_err") + ": " + json_num(gp.lodf_vs_direct_outage_max_err) + ",")
    jb_write_mat(jb, s2, "ptdf_matrix", gp.ptdf_matrix, 1)
    jb_write_mat(jb, s2, "lodf_matrix", gp.lodf_matrix, 1)
    jb_write_dcopf_sol(jb, s2, "base_dcopf", gp.base_dcopf, 1, ",")
    jb_write_dcopf_sol(jb, s2, "n1_sc_dcopf", gp.n1_sc_dcopf, 1, "")
    jb_add(jb, ind + "}" + tail)
}

void jb_write_ols(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                  struct OlsResult scalar ols, string scalar tail)
{
    string scalar s2
    s2 = ind + "  "
    jb_add(jb, ind + json_esc(key) + ": {")
    jb_add(jb, s2 + json_esc("num_obs") + ": " + json_int(ols.num_obs) + ",")
    jb_add(jb, s2 + json_esc("num_params") + ": " + json_int(ols.num_params) + ",")
    jb_add(jb, s2 + json_esc("residual_dof") + ": " + json_int(ols.residual_dof) + ",")
    jb_write_num_vec(jb, s2, "coefficients", ols.coefficients, 1)
    jb_write_num_vec(jb, s2, "se_analytic", ols.se_analytic, 1)
    jb_write_num_vec(jb, s2, "se_hc1_sandwich", ols.se_hc1_sandwich, 1)
    jb_write_num_vec(jb, s2, "se_newey_west_hac", ols.se_newey_west_hac, 1)
    jb_write_num_vec(jb, s2, "t_stats", ols.t_stats, 1)
    jb_write_num_vec(jb, s2, "p_values", ols.p_values, 1)
    jb_add(jb, s2 + json_esc("r_squared") + ": " + json_num(ols.r_squared) + ",")
    jb_add(jb, s2 + json_esc("adj_r_squared") + ": " + json_num(ols.adj_r_squared) + ",")
    jb_add(jb, s2 + json_esc("f_stat") + ": " + json_num(ols.f_stat) + ",")
    jb_add(jb, s2 + json_esc("f_p_value") + ": " + json_num(ols.f_p_value) + ",")
    jb_add(jb, s2 + json_esc("wald_chi2_stat") + ": " + json_num(ols.wald_chi2_stat) + ",")
    jb_add(jb, s2 + json_esc("wald_chi2_p_value") + ": " + json_num(ols.wald_chi2_p_value) +
           (ols.has_clusters != 0 ? "," : ""))
    if (ols.has_clusters != 0) {
        jb_write_num_vec(jb, s2, "se_cluster_cr1", ols.se_cluster_cr1, 1)
        jb_add(jb, s2 + json_esc("num_clusters") + ": " + json_int(ols.num_clusters))
    }
    jb_add(jb, ind + "}" + tail)
}

void jb_write_hourly(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                     struct HourlySummary scalar hs, real rowvector runs_ms,
                     real scalar include_runs, string scalar tail)
{
    string scalar s2
    real scalar need_comma
    s2 = ind + "  "
    need_comma = (hs.has_ols != 0 || include_runs != 0)
    jb_add(jb, ind + json_esc(key) + ": {")
    jb_add(jb, s2 + json_esc("mode") + ": " + json_esc(hs.mode) + ",")
    jb_add(jb, s2 + json_esc("input") + ": " + json_esc(hs.input_path) + ",")
    jb_add(jb, s2 + json_esc("grid") + ": " + json_esc(hs.grid) + ",")
    jb_add(jb, s2 + json_esc("hours") + ": " + json_int(hs.hours) + ",")
    jb_add(jb, s2 + json_esc("total_production_cost") + ": " + json_num(hs.total_production_cost) + ",")
    jb_add(jb, s2 + json_esc("total_load_payment") + ": " + json_num(hs.total_load_payment) + ",")
    jb_add(jb, s2 + json_esc("total_congestion_rent") + ": " + json_num(hs.total_congestion_rent) + ",")
    jb_add(jb, s2 + json_esc("total_energy_served_mwh") + ": " + json_num(hs.total_energy_served_mwh) + ",")
    jb_add(jb, s2 + json_esc("congested_hours") + ": " + json_int(hs.congested_hours) + ",")
    jb_add(jb, s2 + json_esc("load_weighted_lmp_mean") + ": " + json_num(hs.load_weighted_lmp_mean) + ",")
    jb_add(jb, s2 + json_esc("load_weighted_lmp_std") + ": " + json_num(hs.load_weighted_lmp_std) + ",")
    jb_add(jb, s2 + json_esc("lmp_min") + ": " + json_num(hs.lmp_min) + ",")
    jb_add(jb, s2 + json_esc("lmp_p50") + ": " + json_num(hs.lmp_p50) + ",")
    jb_add(jb, s2 + json_esc("lmp_max") + ": " + json_num(hs.lmp_max) + ",")
    jb_add(jb, s2 + json_esc("elapsed_ms") + ": " + json_num(hs.elapsed_ms) + (need_comma ? "," : ""))
    if (hs.has_ols != 0) {
        jb_write_ols(jb, s2, "price_load_ols", hs.ols, (include_runs != 0 ? "," : ""))
    }
    if (include_runs != 0) {
        jb_write_num_vec(jb, s2, "runs_ms", runs_ms, 1)
        jb_add(jb, s2 + json_esc("median_ms") + ": " + json_num(sort(runs_ms', 1)[ceil(cols(runs_ms) / 2.0)]) + ",")
        jb_add(jb, s2 + json_esc("min_ms") + ": " + json_num(min(runs_ms)) + ",")
        jb_add(jb, s2 + json_esc("max_ms") + ": " + json_num(max(runs_ms)))
    }
    jb_add(jb, ind + "}" + tail)
}

void jb_write_eia_grid(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                       struct EiaGridResult scalar er, real scalar include_vec, string scalar tail)
{
    string scalar s2
    s2 = ind + "  "
    jb_add(jb, ind + json_esc(key) + ": {")
    jb_add(jb, s2 + json_esc("grid") + ": " + json_esc(er.grid) + ",")
    jb_add(jb, s2 + json_esc("calibrated_units") + ": " + json_int(er.calibrated_units) + ",")
    jb_add(jb, s2 + json_esc("total_capacity_mw") + ": " + json_num(er.total_capacity_mw) + ",")
    jb_add(jb, s2 + json_esc("weighted_mean_mc") + ": " + json_num(er.weighted_mean_mc) + ",")
    jb_write_dcopf_sol(jb, s2, "base_dcopf", er.base_dcopf, include_vec, ",")
    jb_write_dcopf_sol(jb, s2, "n1_sc_dcopf", er.n1_sc_dcopf, include_vec, "")
    jb_add(jb, ind + "}" + tail)
}

end

* ---------------------------------------------------------------------------
* 1. Exact IEEE 14- & 30-Bus PTDF/LODF & SC-DCOPF Reference + LinearProgram() Check
* ---------------------------------------------------------------------------
timer on 31
mata:
_gp14 = dcopf_summarize_grid(dcopf_grid_ieee14())
_gp30 = dcopf_summarize_grid(dcopf_grid_ieee30())
end
timer off 31
quietly timer list 31
scalar _std_grids_ms = r(t31) * 1000.0

mata:
_gm14_chk = dcopf_build_grid_model(dcopf_grid_ieee14())
_gm30_chk = dcopf_build_grid_model(dcopf_grid_ieee30())
_lpchk14 = dcopf_check_builtin_lp(_gm14_chk)
_lpchk30 = dcopf_check_builtin_lp(_gm30_chk)
end

* ---------------------------------------------------------------------------
* 2. Parity Dataset Benchmark (benchmarks/data/parity.csv)
* ---------------------------------------------------------------------------
timer on 10
import delimited using "benchmarks/data/parity.csv", clear
timer off 10
quietly timer list 10
scalar _par_load_ms = r(t10) * 1000.0

unab _par_busvars : bus_*
mata:
_par_pd = st_data(., tokens(st_local("_par_busvars")))
_par_sol_cf = st_data(., "solar_cf")
_par_wnd_cf = st_data(., "wind_cf")
_gm30 = dcopf_build_grid_model(dcopf_grid_ieee30())
end

timer on 1
mata:
_par_res = dcopf_run_hourly(_gm30, "benchmarks/data/parity.csv", _par_pd, _par_sol_cf, _par_wnd_cf)
end
timer off 1
quietly timer list 1
scalar _par_cold_ms = r(t1) * 1000.0
mata: _par_res.elapsed_ms = st_numscalar("_par_cold_ms")

matrix _par_runs_ms = J(1, 3, .)
forvalues rep = 1/3 {
    local tid = 10 + `rep'
    timer on `tid'
    mata: _par_tmp = dcopf_run_hourly(_gm30, "benchmarks/data/parity.csv", _par_pd, _par_sol_cf, _par_wnd_cf)
    timer off `tid'
    quietly timer list `tid'
    matrix _par_runs_ms[1, `rep'] = r(t`tid') * 1000.0
}
mata: st_numscalar("_par_ms_median", sort(st_matrix("_par_runs_ms")', 1)[2])

* Cross-check built-in Stata regress / robust / newey / cluster on parity.csv LMP vs load
quietly {
    clear
    set obs 168
    gen long _hour_id = _n - 1
    gen long _day_id = floor(_hour_id / 24)
    gen double _lmp_h = .
    gen double _load_mw = .
    mata: st_store(., "_lmp_h", _par_res.hourly_lmp)
    mata: st_store(., "_load_mw", _par_res.hourly_load)

    regress _lmp_h _load_mw
    scalar _st_ols_b0 = _b[_cons]
    scalar _st_ols_b1 = _b[_load_mw]
    scalar _st_ols_se0 = _se[_cons]
    scalar _st_ols_se1 = _se[_load_mw]
    scalar _st_ols_r2 = e(r2)
    scalar _st_ols_f = e(F)

    regress _lmp_h _load_mw, vce(robust)
    scalar _st_hc1_se0 = _se[_cons]
    scalar _st_hc1_se1 = _se[_load_mw]

    tsset _hour_id
    newey _lmp_h _load_mw, lag(24)
    scalar _st_hac_se0 = _se[_cons]
    scalar _st_hac_se1 = _se[_load_mw]

    regress _lmp_h _load_mw, vce(cluster _day_id)
    scalar _st_cr1_se0 = _se[_cons]
    scalar _st_cr1_se1 = _se[_load_mw]
    scalar _st_cr1_t1 = _b[_load_mw] / _se[_load_mw]

    mata:
        _ols_chk_diff = max((
            abs(st_numscalar("_st_ols_b0") - _par_res.ols.coefficients[1]),
            abs(st_numscalar("_st_ols_b1") - _par_res.ols.coefficients[2]),
            abs(st_numscalar("_st_ols_se0") - _par_res.ols.se_analytic[1]),
            abs(st_numscalar("_st_ols_se1") - _par_res.ols.se_analytic[2]),
            abs(st_numscalar("_st_hc1_se0") - _par_res.ols.se_hc1_sandwich[1]),
            abs(st_numscalar("_st_hc1_se1") - _par_res.ols.se_hc1_sandwich[2]),
            abs(st_numscalar("_st_hac_se0") - _par_res.ols.se_newey_west_hac[1]),
            abs(st_numscalar("_st_hac_se1") - _par_res.ols.se_newey_west_hac[2]),
            abs(st_numscalar("_st_cr1_se0") - _par_res.ols.se_cluster_cr1[1]),
            abs(st_numscalar("_st_cr1_se1") - _par_res.ols.se_cluster_cr1[2])
        ))
    end
}

* ---------------------------------------------------------------------------
* 3. Scale Dataset Benchmark (benchmarks/data/scale.csv)
* ---------------------------------------------------------------------------
timer on 20
import delimited using "benchmarks/data/scale.csv", clear
timer off 20
quietly timer list 20
scalar _scl_load_ms = r(t20) * 1000.0

unab _scl_busvars : bus_*
mata:
_scl_pd = st_data(., tokens(st_local("_scl_busvars")))
_scl_sol_cf = st_data(., "solar_cf")
_scl_wnd_cf = st_data(., "wind_cf")
end

timer on 2
mata:
_scl_res = dcopf_run_hourly(_gm30, "benchmarks/data/scale.csv", _scl_pd, _scl_sol_cf, _scl_wnd_cf)
end
timer off 2
quietly timer list 2
scalar _scl_cold_ms = r(t2) * 1000.0
mata: _scl_res.elapsed_ms = st_numscalar("_scl_cold_ms")

if scalar(_scl_cold_ms) <= 15000.0 {
    matrix _scl_runs_ms = J(1, 3, .)
    forvalues rep = 1/3 {
        local tid = 20 + `rep'
        timer on `tid'
        mata: _scl_tmp = dcopf_run_hourly(_gm30, "benchmarks/data/scale.csv", _scl_pd, _scl_sol_cf, _scl_wnd_cf)
        timer off `tid'
        quietly timer list `tid'
        matrix _scl_runs_ms[1, `rep'] = r(t`tid') * 1000.0
    }
    mata: st_numscalar("_scl_ms_median", sort(st_matrix("_scl_runs_ms")', 1)[2])
    local _scale_note "Full uncapped 8,760-hour IEEE 30-bus annual dispatch, 3 warm iterations"
}
else {
    matrix _scl_runs_ms = J(1, 1, scalar(_scl_cold_ms))
    scalar _scl_ms_median = scalar(_scl_cold_ms)
    local _scale_note "Capped to 1 iteration because single 8,760h scale pass exceeded 15s threshold"
}

* ---------------------------------------------------------------------------
* 4. Real EIA Form 860 / 923 Empirical Calibration (if $REAL_DATA_DIR available)
* ---------------------------------------------------------------------------
local _real_dir : env REAL_DATA_DIR
if "`_real_dir'" == "" {
    local _real_dir "/tmp/rust-econ-fleet/real_data"
}
capture confirm file "`_real_dir'/eia_form860_generators_real.csv"
local _has_860 = (_rc == 0)
capture confirm file "`_real_dir'/eia_form923_gen_fuel_real.csv"
local _has_923 = (_rc == 0)
local _has_eia = (`_has_860' == 1 & `_has_923' == 1)

mata:
    _eia_p860 = ""
    _eia_p923 = ""
    _eia30 = EiaGridResult()
    _eia118 = EiaGridResult()
end

if `_has_eia' == 1 {
    timer on 41
    mata:
        _eia_p860 = st_local("_real_dir") + "/eia_form860_generators_real.csv"
        _eia_p923 = st_local("_real_dir") + "/eia_form923_gen_fuel_real.csv"
        dcopf_calibrate_eia_and_solve(_eia_p860, _eia_p923, _eia30, _eia118)
    end
    timer off 41
    quietly timer list 41
    scalar _eia_ms = r(t41) * 1000.0
}

* ---------------------------------------------------------------------------
* 5. Assemble Valid JSON & Write via Stata `file open` / `file write`
* ---------------------------------------------------------------------------
local _st_ver = strtrim(string(c(stata_version), "%9.1f"))
local _st_ed "`c(edition_real)'"

mata:
    _jb = jb_init()
    _par_rvec = st_matrix("_par_runs_ms")
    _scl_rvec = st_matrix("_scl_runs_ms")

    jb_add(_jb, "{")
    jb_add(_jb, "  " + json_esc("engine") + ": " + json_esc("StataNow 19.5 SE") + ",")
    jb_add(_jb, "  " + json_esc("stata_version") + ": " + json_esc(st_local("_st_ver")) + ",")
    jb_add(_jb, "  " + json_esc("stata_edition") + ": " + json_esc(st_local("_st_ed")) + ",")
    jb_add(_jb, "  " + json_esc("parity_ms") + ": " + json_num(st_numscalar("_par_ms_median")) + ",")
    jb_add(_jb, "  " + json_esc("parity_load_ms") + ": " + json_num(st_numscalar("_par_load_ms")) + ",")
    jb_add(_jb, "  " + json_esc("parity_e2e_ms") + ": " + json_num(st_numscalar("_par_load_ms") + st_numscalar("_par_ms_median")) + ",")
    jb_add(_jb, "  " + json_esc("parity_cold_ms") + ": " + json_num(st_numscalar("_par_cold_ms")) + ",")
    jb_write_num_vec(_jb, "  ", "parity_runs_ms", _par_rvec, 1)
    jb_add(_jb, "  " + json_esc("scale_ms_median") + ": " + json_num(st_numscalar("_scl_ms_median")) + ",")
    jb_add(_jb, "  " + json_esc("scale_load_ms") + ": " + json_num(st_numscalar("_scl_load_ms")) + ",")
    jb_add(_jb, "  " + json_esc("scale_e2e_ms") + ": " + json_num(st_numscalar("_scl_load_ms") + st_numscalar("_scl_ms_median")) + ",")
    jb_add(_jb, "  " + json_esc("scale_cold_ms") + ": " + json_num(st_numscalar("_scl_cold_ms")) + ",")
    jb_write_num_vec(_jb, "  ", "scale_runs_ms", _scl_rvec, 1)
    jb_add(_jb, "  " + json_esc("scale_n") + ": " + json_int(_scl_res.hours) + ",")
    jb_add(_jb, "  " + json_esc("scale_note") + ": " + json_esc(st_local("_scale_note")) + ",")
    jb_add(_jb, "  " + json_esc("standard_grids_ms") + ": " + json_num(st_numscalar("_std_grids_ms")) + ",")

    jb_write_grid_parity(_jb, "  ", "ieee14", _gp14, ",")
    jb_write_grid_parity(_jb, "  ", "ieee30", _gp30, ",")
    jb_write_hourly(_jb, "  ", "parity_metrics", _par_res, _par_rvec, 0, ",")
    jb_write_hourly(_jb, "  ", "scale", _scl_res, _scl_rvec, 1, ",")

    if (strtoreal(st_local("_has_eia")) == 1) {
        jb_add(_jb, "  " + json_esc("eia_real") + ": {")
        jb_add(_jb, "    " + json_esc("source_860") + ": " + json_esc(_eia_p860) + ",")
        jb_add(_jb, "    " + json_esc("source_923") + ": " + json_esc(_eia_p923) + ",")
        jb_write_eia_grid(_jb, "    ", "ieee30", _eia30, 1, ",")
        jb_write_eia_grid(_jb, "    ", "ieee118", _eia118, 0, ",")
        jb_add(_jb, "    " + json_esc("elapsed_ms") + ": " + json_num(st_numscalar("_eia_ms")))
        jb_add(_jb, "  },")
    }
    else {
        jb_add(_jb, "  " + json_esc("eia_real") + ": null,")
    }

    jb_add(_jb, "  " + json_esc("stata_builtin_checks") + ": {")
    jb_add(_jb, "    " + json_esc("lp_ieee14_converged") + ": " + json_int(_lpchk14[1]) + ",")
    jb_add(_jb, "    " + json_esc("lp_ieee14_obj") + ": " + json_num(_lpchk14[2]) + ",")
    jb_add(_jb, "    " + json_esc("lp_ieee14_cost_abs_diff") + ": " + json_num(_lpchk14[3]) + ",")
    jb_add(_jb, "    " + json_esc("lp_ieee14_dispatch_max_diff") + ": " + json_num(_lpchk14[4]) + ",")
    jb_add(_jb, "    " + json_esc("lp_ieee30_converged") + ": " + json_int(_lpchk30[1]) + ",")
    jb_add(_jb, "    " + json_esc("lp_ieee30_obj") + ": " + json_num(_lpchk30[2]) + ",")
    jb_add(_jb, "    " + json_esc("lp_ieee30_cost_abs_diff") + ": " + json_num(_lpchk30[3]) + ",")
    jb_add(_jb, "    " + json_esc("lp_ieee30_dispatch_max_diff") + ": " + json_num(_lpchk30[4]) + ",")
    jb_add(_jb, "    " + json_esc("regress_newey_cluster_max_diff") + ": " + json_num(_ols_chk_diff) + ",")
    jb_add(_jb, "    " + json_esc("stata_regress_r2") + ": " + json_num(st_numscalar("_st_ols_r2")) + ",")
    jb_add(_jb, "    " + json_esc("stata_regress_f") + ": " + json_num(st_numscalar("_st_ols_f")) + ",")
    jb_add(_jb, "    " + json_esc("stata_newey_lag24_se_slope") + ": " + json_num(st_numscalar("_st_hac_se1")) + ",")
    jb_add(_jb, "    " + json_esc("stata_cluster_cr1_t_slope") + ": " + json_num(st_numscalar("_st_cr1_t1")))
    jb_add(_jb, "  }")
    jb_add(_jb, "}")
    st_numscalar("_json_nlines", _jb.n)
end

capture file close fh
file open fh using "benchmarks/stata_results.json", write replace
local _n_jlines = scalar(_json_nlines)
forvalues _jl = 1/`_n_jlines' {
    mata: st_local("_jline", _jb.lines[`_jl'])
    file write fh `"`macval(_jline)'"' _n
}
file close fh

display as text "STATA_BENCH_COMPLETE parity_ms=" %9.3f scalar(_par_ms_median) " scale_ms_median=" %9.3f scalar(_scl_ms_median)
exit, clear
