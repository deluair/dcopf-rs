//! Worked PhD Empirical Replication & Monte Carlo Finite-Sample Power Study for `dcopf-rs`.
//!
//! Run from the repository root with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Structure:
//! - **Part A (Monte Carlo Finite-Sample Inference):** Parallel deterministic simulation
//!   (`std::thread::scope` + per-replication `Xoshiro256PlusPlus`) evaluating bias, RMSE,
//!   empirical SD vs. mean reported SE, 95% CI coverage, empirical size ($\alpha = 0.05$),
//!   and power curves across sample sizes $H \in \{168, 720, 2160, 8760\}$ hours
//!   ($G \in \{7, 30, 90, 365\}$ daily clusters) for Analytic, HC1, Newey-West HAC ($L=24$),
//!   and CR1 day-clustered ($G - 1$ DOF) standard errors.
//! - **Part B (Empirical-Style Policy Counterfactual on IEEE 30-Bus, 8,760 Hours):**
//!   Peak-hour structural invariance & Hogan merchandising-surplus verification, followed by
//!   four full 8,760-hour policy regimes (Baseline N-0, N-1 Reliability Standard, \$25/tCO$_2$
//!   carbon price, and \$25/tCO$_2$ + 25% rating upgrade on the top-3 congested corridors),
//!   circular block bootstrap 95% CIs, post-dispatch OLS/HC1/HAC/CR1 regressions, and exact
//!   two-sample permutation tests.
//! - **Part C (Publication-Ready LaTeX Tables):** Prints three complete booktabs tables
//!   ready to drop directly into a journal manuscript or replication appendix.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::thread;
use std::time::Instant;

use dcopf_core::{
    estimate_ols_inference, ieee30, permutation_test_two_sample, run_annual_dispatch, solve_dcopf,
    student_t_inv_cdf, AnnualDispatchConfig, AnnualDispatchResult, BootstrapConfig,
    ContingencySpec, CostCurve, DcopfError, DenseMatrix, HourlyProfile, LodfConfig, LodfMatrix,
    NeumaierSum, OlsInferenceReport, PermutationTestResult, PtdfConfig, PtdfMatrix, ReferenceHub,
    Result, ScDcOpfConfig, WelfordStats, Xoshiro256PlusPlus,
};

// ============================================================================
// Constants & DGP Parameters
// ============================================================================

const HOURS_PER_DAY: usize = 24;
const SAMPLE_SIZES: [usize; 4] = [168, 720, 2160, 8760];
const POWER_EFFECTS: [f64; 5] = [0.00, -0.02, -0.04, -0.06, -0.10];
const MC_REPLICATIONS: usize = 400;
const HAC_MAX_LAG: usize = 24;
const ALPHA: f64 = 0.05;

const BETA_0: f64 = 28.0;
const BETA_1: f64 = 0.080;
const BASE_LOAD_MW: f64 = 189.2;
const RHO_LOAD: f64 = 0.75;
const RHO_WIND: f64 = 0.70;
const RHO_ERR: f64 = 0.70;
const SIGMA_DAY_ERR: f64 = 0.50;

const CARBON_PRICE_PER_TCO2: f64 = 25.0;
const TX_UPGRADE_MULTIPLIER: f64 = 1.25;
const TX_TOP_K_CORRIDORS: usize = 3;
const PERM_REPLICATES: usize = 2000;

// ============================================================================
// Part A: Monte Carlo Finite-Sample Size, Coverage & Power Simulation
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct SeSummary {
    mean_se: f64,
    coverage_95: f64,
    rejection_rate: f64,
}

#[derive(Debug, Clone, Copy)]
struct McCellSummary {
    hours: usize,
    clusters: usize,
    beta1_bias: f64,
    beta1_rmse: f64,
    beta2_bias: f64,
    beta2_rmse: f64,
    beta2_emp_sd: f64,
    analytic: SeSummary,
    hc1: SeSummary,
    hac: SeSummary,
    cr1: SeSummary,
}

#[derive(Debug, Clone, Copy)]
struct McRepOutcome {
    beta1_hat: f64,
    beta2_hat: f64,
    se_analytic: f64,
    se_hc1: f64,
    se_hac: f64,
    se_cr1: f64,
}

fn simulate_single_replication(hours: usize, beta2_true: f64, seed: u64) -> Result<McRepOutcome> {
    let days = hours / HOURS_PER_DAY;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);

    let mut x_data = Vec::with_capacity(hours * 3);
    let mut y = Vec::with_capacity(hours);
    let mut cluster_ids = Vec::with_capacity(hours);

    let load_innov_scale = 10.0 * (1.0 - RHO_LOAD * RHO_LOAD).sqrt();
    let wind_innov_scale = 6.0 * (1.0 - RHO_WIND * RHO_WIND).sqrt();
    let err_innov_scale = (1.0 - RHO_ERR * RHO_ERR).sqrt();
    let two_pi = 2.0 * std::f64::consts::PI;

    for day in 0..days {
        let load_day_shift = 12.0 * rng.next_standard_normal();
        let wind_day_shift = 8.0 * rng.next_standard_normal();
        let gamma_day = SIGMA_DAY_ERR * rng.next_standard_normal();

        let mut load_ar = 10.0 * rng.next_standard_normal();
        let mut wind_ar = 6.0 * rng.next_standard_normal();
        let mut eta_ar = rng.next_standard_normal();

        for h in 0..HOURS_PER_DAY {
            if h > 0 {
                load_ar = RHO_LOAD * load_ar + load_innov_scale * rng.next_standard_normal();
                wind_ar = RHO_WIND * wind_ar + wind_innov_scale * rng.next_standard_normal();
                eta_ar = RHO_ERR * eta_ar + err_innov_scale * rng.next_standard_normal();
            }

            let angle = two_pi * (h as f64 - 4.0) / 24.0;
            let diurnal = -20.0 * angle.cos();
            let load_t = BASE_LOAD_MW + diurnal + load_day_shift + load_ar;
            let wind_t = 22.0 + wind_day_shift + wind_ar;

            let excess = ((load_t - BASE_LOAD_MW) / 20.0).max(0.0);
            let sigma_t = 2.0 * (1.0 + 0.9 * excess);
            let u_t = sigma_t * (gamma_day + eta_ar);

            x_data.push(1.0);
            x_data.push(load_t);
            x_data.push(wind_t);
            y.push(BETA_0 + BETA_1 * load_t + beta2_true * wind_t + u_t);
            cluster_ids.push(day);
        }
    }

    let x_mat = DenseMatrix::from_row_major(hours, 3, x_data)?;
    let report = estimate_ols_inference(&x_mat, &y, Some(&cluster_ids), HAC_MAX_LAG)?;
    let se_cr1 =
        report
            .se_cluster_cr1
            .as_ref()
            .map(|v| v[2])
            .ok_or(DcopfError::NumericalFailure {
                context: "missing CR1 cluster standard error in Monte Carlo replication",
                residual: f64::NAN,
            })?;

    Ok(McRepOutcome {
        beta1_hat: report.coefficients[1],
        beta2_hat: report.coefficients[2],
        se_analytic: report.se_analytic[2],
        se_hc1: report.se_hc1_sandwich[2],
        se_hac: report.se_newey_west_hac[2],
        se_cr1,
    })
}

fn summarize_se(
    outcomes: &[McRepOutcome],
    beta2_true: f64,
    t_crit: f64,
    extract: impl Fn(&McRepOutcome) -> f64,
) -> SeSummary {
    let mut se_sum = NeumaierSum::new();
    let mut covered = 0usize;
    let mut rejected = 0usize;

    for out in outcomes {
        let se = extract(out);
        se_sum.add(se);
        let half_width = t_crit * se;
        if (out.beta2_hat - beta2_true).abs() <= half_width {
            covered += 1;
        }
        if out.beta2_hat.abs() > half_width {
            rejected += 1;
        }
    }

    let n = outcomes.len() as f64;
    SeSummary {
        mean_se: se_sum.total() / n,
        coverage_95: (covered as f64) / n,
        rejection_rate: (rejected as f64) / n,
    }
}

fn run_mc_cell(
    hours: usize,
    beta2_true: f64,
    replications: usize,
    base_seed: u64,
    num_threads: usize,
) -> Result<McCellSummary> {
    let clusters = hours / HOURS_PER_DAY;
    let workers = num_threads.max(1).min(replications);
    let chunk_size = replications.div_ceil(workers);
    let mut chunk_results: Vec<Result<Vec<McRepOutcome>>> = Vec::with_capacity(workers);

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for tid in 0..workers {
            let start = tid * chunk_size;
            if start >= replications {
                break;
            }
            let end = (start + chunk_size).min(replications);
            handles.push(scope.spawn(move || -> Result<Vec<McRepOutcome>> {
                let mut local = Vec::with_capacity(end - start);
                for r in start..end {
                    let seed =
                        base_seed.wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    local.push(simulate_single_replication(hours, beta2_true, seed)?);
                }
                Ok(local)
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(res) => chunk_results.push(res),
                Err(_) => chunk_results.push(Err(DcopfError::NumericalFailure {
                    context: "Monte Carlo worker thread panicked",
                    residual: f64::NAN,
                })),
            }
        }
    });

    let mut outcomes = Vec::with_capacity(replications);
    for chunk in chunk_results {
        outcomes.extend(chunk?);
    }

    let mut b1_stats = WelfordStats::new();
    let mut b2_stats = WelfordStats::new();
    let mut b1_sq_err = NeumaierSum::new();
    let mut b2_sq_err = NeumaierSum::new();

    for out in &outcomes {
        b1_stats.push(out.beta1_hat)?;
        b2_stats.push(out.beta2_hat)?;
        let e1 = out.beta1_hat - BETA_1;
        let e2 = out.beta2_hat - beta2_true;
        b1_sq_err.add(e1 * e1);
        b2_sq_err.add(e2 * e2);
    }

    let n = outcomes.len() as f64;
    let t_crit_obs = student_t_inv_cdf(1.0 - 0.5 * ALPHA, (hours - 3) as f64)?;
    let t_crit_cl = student_t_inv_cdf(1.0 - 0.5 * ALPHA, (clusters - 1) as f64)?;

    Ok(McCellSummary {
        hours,
        clusters,
        beta1_bias: b1_stats.mean()? - BETA_1,
        beta1_rmse: (b1_sq_err.total() / n).sqrt(),
        beta2_bias: b2_stats.mean()? - beta2_true,
        beta2_rmse: (b2_sq_err.total() / n).sqrt(),
        beta2_emp_sd: b2_stats.sample_std_dev()?,
        analytic: summarize_se(&outcomes, beta2_true, t_crit_obs, |o| o.se_analytic),
        hc1: summarize_se(&outcomes, beta2_true, t_crit_obs, |o| o.se_hc1),
        hac: summarize_se(&outcomes, beta2_true, t_crit_obs, |o| o.se_hac),
        cr1: summarize_se(&outcomes, beta2_true, t_crit_cl, |o| o.se_cr1),
    })
}

// ============================================================================
// Part B: Worked IEEE 30-Bus 8,760-Hour Policy Counterfactual
// ============================================================================

fn emission_factor_tco2_per_mwh(fuel_type: &str) -> f64 {
    match fuel_type.to_ascii_uppercase().as_str() {
        "COAL" => 0.95,
        "DFO" => 0.73,
        "NG_CT" => 0.55,
        "NG_CC" => 0.40,
        _ => 0.0,
    }
}

fn compute_annual_emissions_tco2(result: &AnnualDispatchResult) -> f64 {
    let mut acc = NeumaierSum::new();
    for g in &result.generator_summaries {
        acc.add(g.total_mwh * emission_factor_tco2_per_mwh(&g.fuel_type));
    }
    acc.total()
}

struct PeakHourDiagnostic {
    peak_hour: usize,
    peak_load_mw: f64,
    num_buses: usize,
    num_branches: usize,
    num_gens: usize,
    num_islanding: usize,
    base_cost: f64,
    base_lw_lmp: f64,
    base_ms_err: f64,
    base_hub_invariance_err: f64,
    base_power_balance_err: f64,
    base_max_viol_mw: f64,
    n1_cost: f64,
    n1_lw_lmp: f64,
    n1_ms_err: f64,
    n1_hub_invariance_err: f64,
    n1_power_balance_err: f64,
    n1_max_viol_mw: f64,
    n1_cut_rounds: usize,
}

fn with_iso_emergency_ratings(grid: &dcopf_core::PowerGrid) -> dcopf_core::PowerGrid {
    let mut calibrated = grid.clone();
    for br in &mut calibrated.branches {
        if br.rate_a_mw > 0.0 && br.rate_a_mw.is_finite() {
            br.rate_b_mw = (1.15 * br.rate_a_mw).max(br.rate_b_mw);
            br.rate_c_mw = (1.30 * br.rate_a_mw).max(br.rate_c_mw);
        }
    }
    calibrated
}

fn run_peak_hour_diagnostic(
    base_grid: &dcopf_core::PowerGrid,
    profile: &HourlyProfile,
) -> Result<PeakHourDiagnostic> {
    let ptdf = PtdfMatrix::compute(base_grid, &PtdfConfig::default())?;
    let lodf = LodfMatrix::compute(&ptdf, &LodfConfig::default())?;
    let num_islanding = lodf.is_islanding.iter().filter(|&&flag| flag).count();

    let mut peak_hour = 0usize;
    let mut peak_load_mw = f64::NEG_INFINITY;
    for (h, dem) in profile.nodal_demand_mw.iter().enumerate() {
        let total: f64 = dem.iter().sum();
        if total > peak_load_mw {
            peak_load_mw = total;
            peak_hour = h;
        }
    }

    let mut peak_grid = base_grid.clone();
    for (bus, &pd) in peak_grid
        .buses
        .iter_mut()
        .zip(profile.nodal_demand_mw[peak_hour].iter())
    {
        bus.pd_mw = pd;
    }

    let base_slack_cfg = ScDcOpfConfig {
        contingencies: ContingencySpec::None,
        reference_hub: ReferenceHub::SlackBus,
        ..ScDcOpfConfig::default()
    };
    let base_hub_cfg = ScDcOpfConfig {
        contingencies: ContingencySpec::None,
        reference_hub: ReferenceHub::LoadWeightedHub,
        ..ScDcOpfConfig::default()
    };
    let base_slack = solve_dcopf(&peak_grid, &base_slack_cfg)?;
    let base_hub = solve_dcopf(&peak_grid, &base_hub_cfg)?;

    let max_lmp_diff = |a: &[dcopf_core::BusLmp], b: &[dcopf_core::BusLmp]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x.total - y.total).abs())
            .fold(0.0f64, f64::max)
    };
    let base_hub_invariance_err = max_lmp_diff(&base_slack.lmp.bus_lmps, &base_hub.lmp.bus_lmps);

    let peak_n1_grid = with_iso_emergency_ratings(&peak_grid);
    let n1_slack_cfg = ScDcOpfConfig {
        contingencies: ContingencySpec::AllNonIslanding,
        reference_hub: ReferenceHub::SlackBus,
        ..ScDcOpfConfig::default()
    };
    let n1_hub_cfg = ScDcOpfConfig {
        contingencies: ContingencySpec::AllNonIslanding,
        reference_hub: ReferenceHub::LoadWeightedHub,
        ..ScDcOpfConfig::default()
    };
    let n1_slack = solve_dcopf(&peak_n1_grid, &n1_slack_cfg)?;
    let n1_hub = solve_dcopf(&peak_n1_grid, &n1_hub_cfg)?;
    let n1_hub_invariance_err = max_lmp_diff(&n1_slack.lmp.bus_lmps, &n1_hub.lmp.bus_lmps);

    if base_hub_invariance_err >= 1e-10 || n1_hub_invariance_err >= 1e-10 {
        return Err(DcopfError::NumericalFailure {
            context: "reference-bus LMP invariance exceeded 1e-10",
            residual: base_hub_invariance_err.max(n1_hub_invariance_err),
        });
    }
    if base_slack.audit.merchandising_surplus_error >= 1e-9
        || n1_slack.audit.merchandising_surplus_error >= 1e-9
    {
        return Err(DcopfError::NumericalFailure {
            context: "Hogan merchandising surplus error exceeded 1e-9",
            residual: base_slack
                .audit
                .merchandising_surplus_error
                .max(n1_slack.audit.merchandising_surplus_error),
        });
    }

    Ok(PeakHourDiagnostic {
        peak_hour,
        peak_load_mw,
        num_buses: base_grid.buses.len(),
        num_branches: base_grid.branches.len(),
        num_gens: base_grid.generators.len(),
        num_islanding,
        base_cost: base_slack.total_cost,
        base_lw_lmp: base_slack.lmp.load_weighted_lmp,
        base_ms_err: base_slack.audit.merchandising_surplus_error,
        base_hub_invariance_err,
        base_power_balance_err: base_slack.audit.power_balance_error_mw,
        base_max_viol_mw: base_slack.audit.max_base_flow_violation_mw,
        n1_cost: n1_slack.total_cost,
        n1_lw_lmp: n1_slack.lmp.load_weighted_lmp,
        n1_ms_err: n1_slack.audit.merchandising_surplus_error,
        n1_hub_invariance_err,
        n1_power_balance_err: n1_slack.audit.power_balance_error_mw,
        n1_max_viol_mw: n1_slack
            .audit
            .max_base_flow_violation_mw
            .max(n1_slack.audit.max_n1_flow_violation_mw),
        n1_cut_rounds: n1_slack.cut_rounds,
    })
}

struct RegimeOutcome {
    label: &'static str,
    dispatch: AnnualDispatchResult,
    emissions_tco2: f64,
    carbon_tax_rev: f64,
    private_resource_cost: f64,
}

fn apply_carbon_price(grid: &dcopf_core::PowerGrid, price_per_tco2: f64) -> dcopf_core::PowerGrid {
    let mut carbon_grid = grid.clone();
    for gen in &mut carbon_grid.generators {
        let adder = price_per_tco2 * emission_factor_tco2_per_mwh(&gen.fuel_type);
        if let CostCurve::Linear { c1, .. } = &mut gen.cost {
            *c1 += adder;
        }
    }
    carbon_grid
}

fn select_top_congested_corridors(
    primary: &AnnualDispatchResult,
    fallback: &AnnualDispatchResult,
    k: usize,
) -> Vec<usize> {
    let mut chosen = Vec::new();
    let mut seen = HashSet::new();
    for freq in primary
        .congestion_frequencies
        .iter()
        .chain(fallback.congestion_frequencies.iter())
    {
        if seen.insert(freq.monitored_branch) {
            chosen.push(freq.monitored_branch);
            if chosen.len() == k {
                break;
            }
        }
    }
    chosen
}

fn upgrade_corridors(
    grid: &dcopf_core::PowerGrid,
    corridors: &[usize],
    mult: f64,
) -> dcopf_core::PowerGrid {
    let mut upgraded = grid.clone();
    for &br_idx in corridors {
        if let Some(br) = upgraded.branches.get_mut(br_idx) {
            br.rate_a_mw *= mult;
            br.rate_b_mw *= mult;
            br.rate_c_mw *= mult;
        }
    }
    upgraded
}

struct PolicyEconometrics {
    spec1_price_load: OlsInferenceReport,
    spec2_cong_premium: OlsInferenceReport,
    spec3_carbon_passthrough: OlsInferenceReport,
    spec4_tx_upgrade: OlsInferenceReport,
    perm_n1_lmp: PermutationTestResult,
    perm_n1_rent: PermutationTestResult,
    perm_carbon_lmp: PermutationTestResult,
    perm_carbon_rent: PermutationTestResult,
    perm_tx_lmp: PermutationTestResult,
    perm_tx_rent: PermutationTestResult,
}

fn run_policy_econometrics(
    profile: &HourlyProfile,
    baseline: &RegimeOutcome,
    n1: &RegimeOutcome,
    carbon: &RegimeOutcome,
    carbon_tx: &RegimeOutcome,
) -> Result<PolicyEconometrics> {
    let h = profile.num_hours;
    let hourly_load: Vec<f64> = profile
        .nodal_demand_mw
        .iter()
        .map(|row| row.iter().sum())
        .collect();
    let day_clusters: Vec<usize> = (0..h).map(|t| t / HOURS_PER_DAY).collect();

    // Spec 1: Baseline Price-Load
    let mut x1 = Vec::with_capacity(h * 2);
    for &load in &hourly_load {
        x1.push(1.0);
        x1.push(load);
    }
    let spec1_price_load = estimate_ols_inference(
        &DenseMatrix::from_row_major(h, 2, x1)?,
        &baseline.dispatch.hourly_system_lmp,
        Some(&day_clusters),
        HAC_MAX_LAG,
    )?;

    // Spec 2: Baseline Congestion Premium
    let mut x2 = Vec::with_capacity(h * 3);
    for (t, &load) in hourly_load.iter().enumerate() {
        let is_cong = if baseline.dispatch.hourly_congestion_rent[t] > 1e-6 {
            1.0
        } else {
            0.0
        };
        x2.push(1.0);
        x2.push(load);
        x2.push(is_cong);
    }
    let spec2_cong_premium = estimate_ols_inference(
        &DenseMatrix::from_row_major(h, 3, x2)?,
        &baseline.dispatch.hourly_system_lmp,
        Some(&day_clusters),
        HAC_MAX_LAG,
    )?;

    // Helper for pooled two-regime regression clustered by calendar weather day.
    let run_pooled = |control: &AnnualDispatchResult,
                      treated: &AnnualDispatchResult|
     -> Result<OlsInferenceReport> {
        let n_pool = 2 * h;
        let mut x = Vec::with_capacity(n_pool * 3);
        let mut y = Vec::with_capacity(n_pool);
        let mut clusters = Vec::with_capacity(n_pool);
        for (t, &load) in hourly_load.iter().enumerate() {
            x.push(1.0);
            x.push(0.0);
            x.push(load);
            y.push(control.hourly_system_lmp[t]);
            clusters.push(t / HOURS_PER_DAY);
        }
        for (t, &load) in hourly_load.iter().enumerate() {
            x.push(1.0);
            x.push(1.0);
            x.push(load);
            y.push(treated.hourly_system_lmp[t]);
            clusters.push(t / HOURS_PER_DAY);
        }
        estimate_ols_inference(
            &DenseMatrix::from_row_major(n_pool, 3, x)?,
            &y,
            Some(&clusters),
            HAC_MAX_LAG,
        )
    };

    let spec3_carbon_passthrough = run_pooled(&baseline.dispatch, &carbon.dispatch)?;
    let spec4_tx_upgrade = run_pooled(&carbon.dispatch, &carbon_tx.dispatch)?;

    let perm_n1_lmp = permutation_test_two_sample(
        &n1.dispatch.hourly_system_lmp,
        &baseline.dispatch.hourly_system_lmp,
        PERM_REPLICATES,
        0x1001,
    )?;
    let perm_n1_rent = permutation_test_two_sample(
        &n1.dispatch.hourly_congestion_rent,
        &baseline.dispatch.hourly_congestion_rent,
        PERM_REPLICATES,
        0x1002,
    )?;
    let perm_carbon_lmp = permutation_test_two_sample(
        &carbon.dispatch.hourly_system_lmp,
        &baseline.dispatch.hourly_system_lmp,
        PERM_REPLICATES,
        0x2001,
    )?;
    let perm_carbon_rent = permutation_test_two_sample(
        &carbon.dispatch.hourly_congestion_rent,
        &baseline.dispatch.hourly_congestion_rent,
        PERM_REPLICATES,
        0x2002,
    )?;
    let perm_tx_lmp = permutation_test_two_sample(
        &carbon_tx.dispatch.hourly_system_lmp,
        &carbon.dispatch.hourly_system_lmp,
        PERM_REPLICATES,
        0x3001,
    )?;
    let perm_tx_rent = permutation_test_two_sample(
        &carbon_tx.dispatch.hourly_congestion_rent,
        &carbon.dispatch.hourly_congestion_rent,
        PERM_REPLICATES,
        0x3002,
    )?;

    Ok(PolicyEconometrics {
        spec1_price_load,
        spec2_cong_premium,
        spec3_carbon_passthrough,
        spec4_tx_upgrade,
        perm_n1_lmp,
        perm_n1_rent,
        perm_carbon_lmp,
        perm_carbon_rent,
        perm_tx_lmp,
        perm_tx_rent,
    })
}

// ============================================================================
// Part C: Terminal Summaries & Publication-Ready LaTeX Tables
// ============================================================================

fn fmt_p_latex(p: f64) -> String {
    if p < 0.001 {
        String::from("$<0.001$")
    } else {
        format!("{p:.4}")
    }
}

fn fmt_commas(val: f64, decimals: usize) -> String {
    let neg = val < 0.0;
    let abs = val.abs();
    let raw = format!("{abs:.decimals$}");
    let (int_part, frac_part) = match raw.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (raw.as_str(), None),
    };
    let mut out = String::with_capacity(raw.len() + int_part.len() / 3 + 1);
    if neg {
        out.push('-');
    }
    let bytes = int_part.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    if let Some(f) = frac_part {
        out.push('.');
        out.push_str(f);
    }
    out
}

fn print_latex_table_1(cells: &[McCellSummary]) {
    println!("%%% BEGIN LATEX TABLE 1 %%%");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Bias, RMSE, 95\% CI Coverage, and Size ($\beta_2 = 0$, $R = {MC_REPLICATIONS}$ Replications)}}"
    );
    println!(r"\label{{tab:mc_size_coverage}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{rrrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"$H$ & $G$ & Bias($\hat{{\beta}}_2$) & RMSE($\hat{{\beta}}_2$) & Emp.\ SD & Estimator & Mean SE & 95\% Cov. & Size ($\alpha{{=}}0.05$) \\"
    );
    println!(r"\midrule");
    for (idx, c) in cells.iter().enumerate() {
        let rows: [(&str, SeSummary); 4] = [
            ("Analytic (i.i.d.)", c.analytic),
            ("HC1 Sandwich", c.hc1),
            ("Newey-West ($L{=}24$)", c.hac),
            ("CR1 (Day, $G{-}1$)", c.cr1),
        ];
        for (ri, (label, s)) in rows.iter().enumerate() {
            if ri == 0 {
                println!(
                    r"{} & {} & {:+.5} & {:.5} & {:.5} & {} & {:.5} & {:.3} & {:.3} \\",
                    c.hours,
                    c.clusters,
                    c.beta2_bias,
                    c.beta2_rmse,
                    c.beta2_emp_sd,
                    label,
                    s.mean_se,
                    s.coverage_95,
                    s.rejection_rate
                );
            } else {
                println!(
                    r" & & & & & {} & {:.5} & {:.3} & {:.3} \\",
                    label, s.mean_se, s.coverage_95, s.rejection_rate
                );
            }
        }
        if idx + 1 < cells.len() {
            println!(r"\addlinespace");
        }
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}\footnotesize");
    println!(
        r"\item \textit{{Notes:}} DGP is $\mathrm{{LMP}}_t = 28.0 + 0.080 L_t + \beta_2 W_t + u_t$ with $u_t = \sigma(L_t)(\gamma_{{d(t)}} + \eta_t)$, day effect $\gamma_d \sim \mathcal{{N}}(0, 0.50^2)$, within-day AR(1) $\rho_u = 0.70$, and congestion heteroskedasticity $\sigma(L_t) = 2.0(1 + 0.9 \max(0, (L_t - 189.2)/20.0))$. Critical values use Student-$t_{{H-3}}$ for Analytic, HC1, and Newey-West HAC, and $t_{{G-1}}$ for CR1 day-clustered inference. All cells computed deterministically via \texttt{{dcopf\_core::estimate\_ols\_inference}}."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!("%%% END LATEX TABLE 1 %%%");
    println!();
}

fn print_latex_table_2(power_grid: &[Vec<McCellSummary>]) {
    println!("%%% BEGIN LATEX TABLE 2 %%%");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Monte Carlo Empirical Rejection Rates ($\alpha = 0.05$, $R = {MC_REPLICATIONS}$ Replications): Newey-West HAC vs.\ CR1 Day-Clustered $t$-Tests}}"
    );
    println!(r"\label{{tab:mc_power}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{lrrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r" & \multicolumn{{2}}{{c}}{{$H=168$ ($G=7$)}} & \multicolumn{{2}}{{c}}{{$H=720$ ($G=30$)}} & \multicolumn{{2}}{{c}}{{$H=2160$ ($G=90$)}} & \multicolumn{{2}}{{c}}{{$H=8760$ ($G=365$)}} \\"
    );
    println!(
        r"\cmidrule(lr){{2-3}} \cmidrule(lr){{4-5}} \cmidrule(lr){{6-7}} \cmidrule(lr){{8-9}}"
    );
    println!(r"True $\beta_2$ & HAC & CR1 & HAC & CR1 & HAC & CR1 & HAC & CR1 \\");
    println!(r"\midrule");
    for (ei, &beta2) in POWER_EFFECTS.iter().enumerate() {
        let row = &power_grid[ei];
        println!(
            r"${beta2:+.2}$ & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} & {:.3} \\",
            row[0].hac.rejection_rate,
            row[0].cr1.rejection_rate,
            row[1].hac.rejection_rate,
            row[1].cr1.rejection_rate,
            row[2].hac.rejection_rate,
            row[2].cr1.rejection_rate,
            row[3].hac.rejection_rate,
            row[3].cr1.rejection_rate,
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Row $\beta_2 = 0.00$ reports empirical test size (nominal $\alpha = 0.05$); rows $\beta_2 < 0$ report empirical power. HAC uses Bartlett kernel with truncation lag $L = 24$ and $t_{{H-3}}$ DOF; CR1 clusters by calendar day ($G$ clusters) with $\frac{{G}}{{G-1}}\frac{{H-1}}{{H-3}}$ scaling and $t_{{G-1}}$ DOF."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!("%%% END LATEX TABLE 2 %%%");
    println!();
}

fn print_latex_table_3(
    regimes: &[&RegimeOutcome; 4],
    econ: &PolicyEconometrics,
    corridors: &[usize],
) {
    let base = regimes[0];
    let carbon = regimes[2];
    let carbon_tx = regimes[3];
    let abated_r3 = base.emissions_tco2 - carbon.emissions_tco2;
    let abated_r4 = base.emissions_tco2 - carbon_tx.emissions_tco2;
    let mac_r3 = if abated_r3.abs() > 1e-6 {
        (carbon.private_resource_cost - base.private_resource_cost) / abated_r3
    } else {
        0.0
    };
    let mac_r4 = if abated_r4.abs() > 1e-6 {
        (carbon_tx.private_resource_cost - base.private_resource_cost) / abated_r4
    } else {
        0.0
    };
    let corridor_str = corridors
        .iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    println!("%%% BEGIN LATEX TABLE 3 %%%");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{IEEE 30-Bus 8,760-Hour Policy Counterfactual: Reliability, Carbon Pricing, and Transmission Expansion}}"
    );
    println!(r"\label{{tab:ieee30_policy}}");
    println!(r"\footnotesize");
    println!(r"\begin{{tabular}}{{lrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"\multicolumn{{7}}{{l}}{{\textit{{Panel A: Annual Market Outcomes (8,760 Hours, Circular Block Bootstrap 95\% CIs, $B=500$, $b=24$h)}}}} \\"
    );
    println!(r"\midrule");
    println!(
        r"Policy Regime & Priv.\ Cost (\$) & Load Pay (\$) & LW LMP (\$/MWh) & Cong.\ Rent (\$) & Cong.\ Hrs & CO$_2$ (t) \\"
    );
    println!(r"\midrule");
    for r in regimes {
        let d = &r.dispatch;
        let lmp_ci = d
            .system_lmp_ci
            .map(|ci| format!("[{:.2}, {:.2}]", ci.lower, ci.upper))
            .unwrap_or_else(|| String::from("--"));
        let rent_ci = d
            .congestion_rent_ci
            .map(|ci| format!("[{:.2}, {:.2}]", ci.lower, ci.upper))
            .unwrap_or_else(|| String::from("--"));
        println!(
            r"{} & {} & {} & {:.3} & {} & {} & {} \\",
            r.label,
            fmt_commas(r.private_resource_cost, 0),
            fmt_commas(d.total_load_payment, 0),
            d.system_lmp_moments.load_weighted_mean,
            fmt_commas(d.total_congestion_rent, 0),
            d.congested_hours,
            fmt_commas(r.emissions_tco2, 0),
        );
        println!(
            r"\quad \textit{{TW mean 95\% CI}} & & & \textit{{{lmp_ci}}} & \textit{{{rent_ci}}} & & \\"
        );
    }
    println!(r"\midrule");
    println!(
        r"\multicolumn{{7}}{{l}}{{\textit{{Panel B: Post-Dispatch Econometric Regressions (Day-Clustered CR1 SEs, $G=365$) and Exact Permutation Tests ($B={PERM_REPLICATES}$)}}}} \\"
    );
    println!(r"\midrule");
    println!(
        r"Specification / Contrast & Coef.\ / $\Delta$ & Analytic SE & HC1 SE & HAC ($L{{=}}24$) & CR1 SE & $p$-value \\"
    );
    println!(r"\midrule");

    let print_ols_row = |name: &str, rep: &OlsInferenceReport, idx: usize| {
        let cr1 = rep
            .se_cluster_cr1
            .as_ref()
            .map(|v| v[idx])
            .unwrap_or(f64::NAN);
        println!(
            r"{} & {:+.4} & {:.4} & {:.4} & {:.4} & {:.4} & {} \\",
            name,
            rep.coefficients[idx],
            rep.se_analytic[idx],
            rep.se_hc1_sandwich[idx],
            rep.se_newey_west_hac[idx],
            cr1,
            fmt_p_latex(rep.p_values[idx]),
        );
    };

    print_ols_row(
        r"(1) Base: Load ($\beta_1$, \$/MWh per MW)",
        &econ.spec1_price_load,
        1,
    );
    print_ols_row(
        r"(2) Base: Cong.\ Dummy ($\beta_2$, \$/MWh)",
        &econ.spec2_cong_premium,
        2,
    );
    print_ols_row(
        r"(3) Pooled: Carbon \$25 ($\delta$, \$/MWh)",
        &econ.spec3_carbon_passthrough,
        1,
    );
    print_ols_row(
        r"(4) Pooled: Tx Upgrade ($\tau$, \$/MWh)",
        &econ.spec4_tx_upgrade,
        1,
    );
    println!(r"\addlinespace");
    let print_perm_row = |name: &str, pr: &PermutationTestResult| {
        println!(
            r"{} & {:+.4} & -- & -- & -- & {:.4} (perm) & {} \\",
            name,
            pr.observed_diff,
            pr.permutation_se,
            fmt_p_latex(pr.p_value),
        );
    };
    print_perm_row(r"Perm: N-1 vs Base LMP (\$/MWh)", &econ.perm_n1_lmp);
    print_perm_row(r"Perm: Carbon vs Base LMP (\$/MWh)", &econ.perm_carbon_lmp);
    print_perm_row(r"Perm: Tx+C vs Carbon LMP (\$/MWh)", &econ.perm_tx_lmp);
    print_perm_row(r"Perm: Tx+C vs Carbon Rent (\$/h)", &econ.perm_tx_rent);
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Priv.\ Cost excludes carbon tax transfers ($\tau \cdot \mathrm{{CO}}_2$); tax revenue is \${} (Regime 3) and \${} (Regime 4). Average private abatement cost is \${:.2}/tCO$_2$ in Regime 3 ({} t abated, {:.2}\%) and \${:.2}/tCO$_2$ in Regime 4 ({} t abated, {:.2}\%). Bootstrap 95\% CIs report the time-weighted (TW) hourly mean (slightly below LW LMP when $\operatorname{{Cov}}(L_t, \mathrm{{LMP}}_t) > 0$). Regime 4 scales ratings by $+25\%$ on top-3 congested branches (0-based indices: {{{corridor_str}}}). Pooled regressions ($n=17{{,}}520$) cluster on the $G=365$ matched calendar days. Permutation tests report Phipson-Smyth exact two-sided $p$-values.",
        fmt_commas(carbon.carbon_tax_rev, 0),
        fmt_commas(carbon_tx.carbon_tax_rev, 0),
        mac_r3,
        fmt_commas(abated_r3, 0),
        100.0 * abated_r3 / base.emissions_tco2,
        mac_r4,
        fmt_commas(abated_r4, 0),
        100.0 * abated_r4 / base.emissions_tco2,
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!("%%% END LATEX TABLE 3 %%%");
}

// ============================================================================
// Main Orchestrator
// ============================================================================

fn main() -> Result<()> {
    let total_start = Instant::now();
    let num_threads = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);

    println!("==========================================================================");
    println!(" dcopf-rs: Worked PhD Empirical Replication & Monte Carlo Power Study");
    println!(" Threads: {num_threads} | MC replications/cell: {MC_REPLICATIONS} | Bootstrap B: 500 | Perm B: {PERM_REPLICATES}");
    println!("==========================================================================\n");

    // ------------------------------------------------------------------------
    // Part A: Monte Carlo Size, Coverage & Power Simulation
    // ------------------------------------------------------------------------
    let mc_start = Instant::now();
    let mut power_grid: Vec<Vec<McCellSummary>> = Vec::with_capacity(POWER_EFFECTS.len());

    for (ei, &beta2) in POWER_EFFECTS.iter().enumerate() {
        let mut row = Vec::with_capacity(SAMPLE_SIZES.len());
        for (si, &hours) in SAMPLE_SIZES.iter().enumerate() {
            let cell_seed = 0xD0CF_2026_0000_0000u64
                .wrapping_add(((ei * 16 + si) as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            row.push(run_mc_cell(
                hours,
                beta2,
                MC_REPLICATIONS,
                cell_seed,
                num_threads,
            )?);
        }
        power_grid.push(row);
    }
    let null_cells = &power_grid[0];
    let mc_elapsed = mc_start.elapsed().as_secs_f64();

    println!("--- Part A1: Monte Carlo Finite-Sample Size & 95% CI Coverage (beta_2 = 0.00) ---");
    println!(
        "{:>6} {:>4} {:>10} {:>10} {:>10} | {:>16} {:>16} {:>16} {:>16}",
        "H",
        "G",
        "Bias(b2)",
        "RMSE(b2)",
        "Emp SD",
        "Analytic C/Sz",
        "HC1 C/Sz",
        "HAC24 C/Sz",
        "CR1 C/Sz"
    );
    for c in null_cells {
        println!(
            "{:>6} {:>4} {:>+10.5} {:>10.5} {:>10.5} | {:>7.3} / {:<6.3} {:>7.3} / {:<6.3} {:>7.3} / {:<6.3} {:>7.3} / {:<6.3}",
            c.hours,
            c.clusters,
            c.beta2_bias,
            c.beta2_rmse,
            c.beta2_emp_sd,
            c.analytic.coverage_95,
            c.analytic.rejection_rate,
            c.hc1.coverage_95,
            c.hc1.rejection_rate,
            c.hac.coverage_95,
            c.hac.rejection_rate,
            c.cr1.coverage_95,
            c.cr1.rejection_rate,
        );
    }
    println!(
        "  (beta_1 bias/RMSE at H=8760: {:+.5} / {:.5})",
        null_cells[3].beta1_bias, null_cells[3].beta1_rmse
    );

    // Sanity checks on Monte Carlo convergence and inference hierarchy.
    for w in null_cells.windows(2) {
        if w[1].beta2_rmse >= w[0].beta2_rmse {
            return Err(DcopfError::NumericalFailure {
                context: "Monte Carlo RMSE failed to decrease with sample size",
                residual: w[1].beta2_rmse - w[0].beta2_rmse,
            });
        }
    }
    println!("\n--- Part A2: Monte Carlo Power Curve (alpha = 0.05, HAC-24 / CR1) ---");
    println!(
        "{:>8} | {:>16} {:>16} {:>16} {:>16}",
        "beta_2", "H=168 (G=7)", "H=720 (G=30)", "H=2160 (G=90)", "H=8760 (G=365)"
    );
    for (ei, &beta2) in POWER_EFFECTS.iter().enumerate() {
        let r = &power_grid[ei];
        println!(
            "{:>+8.2} | {:>7.3} / {:<6.3} {:>7.3} / {:<6.3} {:>7.3} / {:<6.3} {:>7.3} / {:<6.3}",
            beta2,
            r[0].hac.rejection_rate,
            r[0].cr1.rejection_rate,
            r[1].hac.rejection_rate,
            r[1].cr1.rejection_rate,
            r[2].hac.rejection_rate,
            r[2].cr1.rejection_rate,
            r[3].hac.rejection_rate,
            r[3].cr1.rejection_rate,
        );
    }
    println!("Part A elapsed: {mc_elapsed:.3} s\n");

    // ------------------------------------------------------------------------
    // Part B: IEEE 30-Bus 8,760-Hour Policy Counterfactual
    // ------------------------------------------------------------------------
    let emp_start = Instant::now();
    let base_grid = ieee30()?;
    let profile = HourlyProfile::generate_synthetic_year(&base_grid, 8760, 2026)?;
    let diag = run_peak_hour_diagnostic(&base_grid, &profile)?;

    println!("--- Part B1: Structural Grid & Peak-Hour Invariance Audit ---");
    println!(
        "  Grid: {} buses, {} branches ({} Tarjan islanding), {} generators",
        diag.num_buses, diag.num_branches, diag.num_islanding, diag.num_gens
    );
    println!(
        "  Peak hour: t = {} | System load = {:.3} MW",
        diag.peak_hour, diag.peak_load_mw
    );
    println!(
        "  Base N-0: cost = ${:.4}/h | LW LMP = ${:.4}/MWh | hub inv err = {:.2e} | MS err = {:.2e} | bal err = {:.2e} MW | max viol = {:.2e} MW",
        diag.base_cost,
        diag.base_lw_lmp,
        diag.base_hub_invariance_err,
        diag.base_ms_err,
        diag.base_power_balance_err,
        diag.base_max_viol_mw,
    );
    println!(
        "  Note: legacy MATPOWER case30 sets rate_c == rate_a; N-1 solves apply 1.15x/1.30x STE/emergency ratings (matching IEEE-14's 65/50 ratio) while base N-0 rate_a stays unchanged."
    );
    println!(
        "  SC N-1  : cost = ${:.4}/h | LW LMP = ${:.4}/MWh | hub inv err = {:.2e} | MS err = {:.2e} | bal err = {:.2e} MW | max viol = {:.2e} MW | cuts = {}",
        diag.n1_cost,
        diag.n1_lw_lmp,
        diag.n1_hub_invariance_err,
        diag.n1_ms_err,
        diag.n1_power_balance_err,
        diag.n1_max_viol_mw,
        diag.n1_cut_rounds,
    );

    let boot = BootstrapConfig {
        num_replicates: 500,
        block_length_hours: 24,
        confidence_level: 0.95,
        seed: 2026_8760,
    };

    let cfg_n0 = AnnualDispatchConfig {
        num_threads: Some(num_threads),
        sc_dcopf: ScDcOpfConfig {
            contingencies: ContingencySpec::None,
            ..ScDcOpfConfig::default()
        },
        bootstrap: Some(boot),
        ..AnnualDispatchConfig::default()
    };
    let cfg_n1 = AnnualDispatchConfig {
        num_threads: Some(num_threads),
        sc_dcopf: ScDcOpfConfig {
            contingencies: ContingencySpec::AllNonIslanding,
            ..ScDcOpfConfig::default()
        },
        bootstrap: Some(boot),
        ..AnnualDispatchConfig::default()
    };

    // Regime 1: Baseline (N-0)
    let r1_disp = run_annual_dispatch(&base_grid, &profile, &cfg_n0)?;
    let r1_co2 = compute_annual_emissions_tco2(&r1_disp);
    let r1_cost = r1_disp.total_production_cost;
    let r1 = RegimeOutcome {
        label: "Baseline (N-0)",
        dispatch: r1_disp,
        emissions_tco2: r1_co2,
        carbon_tax_rev: 0.0,
        private_resource_cost: r1_cost,
    };

    // Regime 2: N-1 Reliability Standard (SC-DCOPF with 1.30x emergency thermal ratings)
    let n1_grid = with_iso_emergency_ratings(&base_grid);
    let r2_disp = run_annual_dispatch(&n1_grid, &profile, &cfg_n1)?;
    let r2_co2 = compute_annual_emissions_tco2(&r2_disp);
    let r2_cost = r2_disp.total_production_cost;
    let r2 = RegimeOutcome {
        label: "N-1 Security",
        dispatch: r2_disp,
        emissions_tco2: r2_co2,
        carbon_tax_rev: 0.0,
        private_resource_cost: r2_cost,
    };

    // Regime 3: $25/tCO2 Carbon Price (N-0)
    let carbon_grid = apply_carbon_price(&base_grid, CARBON_PRICE_PER_TCO2);
    let r3_disp = run_annual_dispatch(&carbon_grid, &profile, &cfg_n0)?;
    let r3_co2 = compute_annual_emissions_tco2(&r3_disp);
    let r3_tax = CARBON_PRICE_PER_TCO2 * r3_co2;
    let r3_priv = r3_disp.total_production_cost - r3_tax;
    let r3 = RegimeOutcome {
        label: r"Carbon \$25/t",
        dispatch: r3_disp,
        emissions_tco2: r3_co2,
        carbon_tax_rev: r3_tax,
        private_resource_cost: r3_priv,
    };

    // Regime 4: $25/tCO2 + +25% Thermal Rating on Top-3 Congested Corridors
    let top_corridors =
        select_top_congested_corridors(&r3.dispatch, &r1.dispatch, TX_TOP_K_CORRIDORS);
    let carbon_tx_grid = upgrade_corridors(&carbon_grid, &top_corridors, TX_UPGRADE_MULTIPLIER);
    let r4_disp = run_annual_dispatch(&carbon_tx_grid, &profile, &cfg_n0)?;
    let r4_co2 = compute_annual_emissions_tco2(&r4_disp);
    let r4_tax = CARBON_PRICE_PER_TCO2 * r4_co2;
    let r4_priv = r4_disp.total_production_cost - r4_tax;
    let r4 = RegimeOutcome {
        label: r"Carbon + Tx +25\%",
        dispatch: r4_disp,
        emissions_tco2: r4_co2,
        carbon_tax_rev: r4_tax,
        private_resource_cost: r4_priv,
    };

    let econ = run_policy_econometrics(&profile, &r1, &r2, &r3, &r4)?;
    let emp_elapsed = emp_start.elapsed().as_secs_f64();

    println!("\n--- Part B2: Annual Policy Regimes (IEEE 30-Bus, 8,760 Hours) ---");
    for r in [&r1, &r2, &r3, &r4] {
        let d = &r.dispatch;
        let lmp_ci = d
            .system_lmp_ci
            .map(|ci| format!("[{:.3}, {:.3}]", ci.lower, ci.upper))
            .unwrap_or_default();
        let rent_ci = d
            .congestion_rent_ci
            .map(|ci| format!("[{:.3}, {:.3}]", ci.lower, ci.upper))
            .unwrap_or_default();
        println!(
            "  {:<18} | PrivCost=${:>12} | TaxRev=${:>10} | LoadPay=${:>12} | LWLMP=${:.4} (CI {}) | Rent=${:>11} (hrCI {}) | CongHrs={:>4} | CO2={:>10} t | {:.3}s",
            r.label.replace(r"\", ""),
            fmt_commas(r.private_resource_cost, 2),
            fmt_commas(r.carbon_tax_rev, 2),
            fmt_commas(d.total_load_payment, 2),
            d.system_lmp_moments.load_weighted_mean,
            lmp_ci,
            fmt_commas(d.total_congestion_rent, 2),
            rent_ci,
            d.congested_hours,
            fmt_commas(r.emissions_tco2, 1),
            d.elapsed_secs,
        );
    }

    let abated_r3 = r1.emissions_tco2 - r3.emissions_tco2;
    let abated_r4 = r1.emissions_tco2 - r4.emissions_tco2;
    let mac_r3 = (r3.private_resource_cost - r1.private_resource_cost) / abated_r3;
    let mac_r4 = (r4.private_resource_cost - r1.private_resource_cost) / abated_r4;
    println!(
        "  Total energy served (Baseline): {} MWh",
        fmt_commas(r1.dispatch.total_energy_served_mwh, 2)
    );
    println!(
        "  N-1 reliability premium: ΔCost=${} | ΔLWLMP=${:+.4}/MWh | ΔRent=${} | ΔCongHrs={:+}",
        fmt_commas(r2.private_resource_cost - r1.private_resource_cost, 2),
        r2.dispatch.system_lmp_moments.load_weighted_mean
            - r1.dispatch.system_lmp_moments.load_weighted_mean,
        fmt_commas(
            r2.dispatch.total_congestion_rent - r1.dispatch.total_congestion_rent,
            2
        ),
        (r2.dispatch.congested_hours as i64) - (r1.dispatch.congested_hours as i64),
    );
    println!(
        "  Carbon $25/tCO2 abatement: {} t ({:.2}%) | Avg private abatement cost: ${:.2}/tCO2",
        fmt_commas(abated_r3, 1),
        100.0 * abated_r3 / r1.emissions_tco2,
        mac_r3,
    );
    println!(
        "  Upgraded top-{} congested corridors (0-based branch indices, +25% ratings): {:?}",
        top_corridors.len(),
        top_corridors
    );
    for &br_idx in &top_corridors {
        let br = &base_grid.branches[br_idx];
        let freq = r3
            .dispatch
            .congestion_frequencies
            .iter()
            .find(|f| f.monitored_branch == br_idx)
            .or_else(|| {
                r1.dispatch
                    .congestion_frequencies
                    .iter()
                    .find(|f| f.monitored_branch == br_idx)
            });
        if let Some(f) = freq {
            println!(
                "    Branch {:>2} (bus {} -> {}, base {:.1} MW): {} bind hrs ({:.1}%), mean |mu|=${:.3}/MWh, rent=${}",
                br_idx,
                br.from_bus,
                br.to_bus,
                br.rate_a_mw,
                f.binding_hours,
                100.0 * f.binding_fraction,
                f.mean_binding_shadow_price,
                fmt_commas(f.total_congestion_rent, 2),
            );
        }
    }
    println!(
        "  Carbon + Tx +25% abatement: {} t ({:.2}%) | Avg private abatement cost: ${:.2}/tCO2 | ΔPrivCost vs C=${} | ΔRent vs C=${}",
        fmt_commas(abated_r4, 1),
        100.0 * abated_r4 / r1.emissions_tco2,
        mac_r4,
        fmt_commas(r4.private_resource_cost - r3.private_resource_cost, 2),
        fmt_commas(r4.dispatch.total_congestion_rent - r3.dispatch.total_congestion_rent, 2),
    );

    println!("\n--- Part B3: Econometric Regressions & Exact Two-Sample Permutation Tests ---");
    let print_ols = |title: &str, rep: &OlsInferenceReport, idx: usize| {
        let cr1 = rep
            .se_cluster_cr1
            .as_ref()
            .map(|v| v[idx])
            .unwrap_or(f64::NAN);
        println!(
            "  {:<30} | coef={:>+9.5} | An={:.5} HC1={:.5} HAC24={:.5} CR1={:.5} | t={:>+7.2} p={:.4e} R2={:.4} n={} G={:?}",
            title,
            rep.coefficients[idx],
            rep.se_analytic[idx],
            rep.se_hc1_sandwich[idx],
            rep.se_newey_west_hac[idx],
            cr1,
            rep.t_stats[idx],
            rep.p_values[idx],
            rep.r_squared,
            rep.num_obs,
            rep.num_clusters,
        );
    };
    print_ols("(1) Base: Load (beta_1)", &econ.spec1_price_load, 1);
    print_ols("(2) Base: Cong Dummy (beta_2)", &econ.spec2_cong_premium, 2);
    print_ols("(3) Carbon $25 (delta)", &econ.spec3_carbon_passthrough, 1);
    print_ols("(4) Tx +25% Upgrade (tau)", &econ.spec4_tx_upgrade, 1);

    let print_perm = |title: &str, pr: &PermutationTestResult| {
        println!(
            "  {:<30} | diff={:>+10.4} | perm_se={:.4} | z={:>+8.2} | p={:.4e}",
            title, pr.observed_diff, pr.permutation_se, pr.z_stat, pr.p_value
        );
    };
    print_perm("Perm: N-1 vs Base LMP", &econ.perm_n1_lmp);
    print_perm("Perm: N-1 vs Base Rent", &econ.perm_n1_rent);
    print_perm("Perm: Carbon vs Base LMP", &econ.perm_carbon_lmp);
    print_perm("Perm: Carbon vs Base Rent", &econ.perm_carbon_rent);
    print_perm("Perm: Tx+C vs Carbon LMP", &econ.perm_tx_lmp);
    print_perm("Perm: Tx+C vs Carbon Rent", &econ.perm_tx_rent);

    println!("\n--- Part B4: Baseline Generator Fleet Summary ---");
    for g in &r1.dispatch.generator_summaries {
        println!(
            "  Gen {:>2} ({:<5}): {:>10} MWh | CF={:.3} | Rev=${:>12} | Cost=${:>12} | Surplus=${:>11}",
            g.generator_id,
            g.fuel_type,
            fmt_commas(g.total_mwh, 1),
            g.capacity_factor,
            fmt_commas(g.total_revenue, 0),
            fmt_commas(g.total_cost, 0),
            fmt_commas(g.producer_surplus, 0),
        );
    }

    println!("\nPart B elapsed: {emp_elapsed:.3} s\n");

    // ------------------------------------------------------------------------
    // Part C: Publication-Ready Booktabs LaTeX Tables
    // ------------------------------------------------------------------------
    println!("==========================================================================");
    println!(" Publication-Ready LaTeX Tables (copy-paste with booktabs + threeparttable)");
    println!("==========================================================================\n");
    print_latex_table_1(null_cells);
    print_latex_table_2(&power_grid);
    print_latex_table_3(&[&r1, &r2, &r3, &r4], &econ, &top_corridors);

    println!(
        "\nTotal elapsed wall-clock time: {:.3} s",
        total_start.elapsed().as_secs_f64()
    );
    Ok(())
}
