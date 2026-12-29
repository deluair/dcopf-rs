//! 8,760-hour parallel annual grid dispatch engine using `std::thread::scope`.
//!
//! Precomputes sparse $B'$, [`crate::ptdf::PtdfMatrix`], and [`crate::ptdf::LodfMatrix`]
//! once and distributes hourly or rolling-horizon SC-DCOPF solves across CPU cores with
//! Neumaier compensated totals, Welford/Pébay exact unbiased moments, reliability-weighted
//! load-weighted LMP statistics, and optional circular block bootstrap confidence intervals.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::thread;
use std::time::Instant;

use crate::dcopf::{
    solve_multi_period_precomputed, solve_sc_dcopf_annual_hour, AnnualHourSummary, ContingencySpec,
    MultiPeriodConfig, MultiPeriodProblem, ScDcOpfConfig, ScDcOpfContext, ScDcOpfWorkspace,
};
use crate::error::{DcopfError, Result};
use crate::linalg::{
    chi2_sf, dot_unrolled4, f_sf, student_t_two_sided_pvalue, sum_unrolled4, DenseMatrix,
    NeumaierSum, WeightedStats, WelfordStats,
};
use crate::lmp::BindingConstraint;
use crate::network::PowerGrid;
use crate::ptdf::{LodfMatrix, PtdfMatrix};
use crate::rng::Xoshiro256PlusPlus;

/// Multi-hour (typically $H = 8{,}760$) nodal load and generator renewable availability profiles.
#[derive(Debug, Clone, PartialEq)]
pub struct HourlyProfile {
    /// Number of hourly periods $H$.
    pub num_hours: usize,
    /// Nodal active power demand $P_{d,i,t}$ in MW, shape `[H][N]`.
    pub nodal_demand_mw: Vec<Vec<f64>>,
    /// Per-generator availability / capacity factor $\alpha_{g,t} \in [0, 1]$, shape `[H][G]`.
    pub gen_availability: Vec<Vec<f64>>,
}

impl HourlyProfile {
    /// Generates a deterministic synthetic 8,760-hour diurnal + seasonal + renewable profile
    /// calibrated around `grid`'s base nodal loads (seeded via [`crate::rng::Xoshiro256PlusPlus`]).
    pub fn generate_synthetic_year(grid: &PowerGrid, num_hours: usize, seed: u64) -> Result<Self> {
        if num_hours == 0 {
            return Err(DcopfError::InvalidParameter {
                name: "num_hours",
                detail: String::from("num_hours must be > 0"),
            });
        }
        let n = grid.buses.len();
        let active_gens: Vec<_> = grid.generators.iter().filter(|g| g.in_service).collect();
        let g_count = active_gens.len();
        let base_demand: Vec<f64> = grid.buses.iter().map(|b| b.pd_mw).collect();
        let base_total_pd: f64 = base_demand.iter().sum();

        // Precompute local N-1 import caps for ungenerated radial (degree-1) and degree-2 load
        // buses (e.g., IEEE 30 Bus 8 with Pd=30 MW and two 32 MW lines) so synthetic peak hours
        // never violate physical single-contingency cut-set limits.
        let bus_map = grid.bus_index_map()?;
        let mut has_local_gen = vec![false; n];
        for g in &active_gens {
            has_local_gen[bus_map[&g.bus_id]] = true;
        }
        let mut incident_emerg: Vec<Vec<Option<f64>>> = vec![Vec::new(); n];
        for br in grid.branches.iter().filter(|b| b.in_service) {
            let u = bus_map[&br.from_bus];
            let v = bus_map[&br.to_bus];
            let lim = br.emergency_limit_mw();
            incident_emerg[u].push(lim);
            incident_emerg[v].push(lim);
        }
        let mut nodal_max_pd = vec![f64::INFINITY; n];
        for i in 0..n {
            if has_local_gen[i] {
                continue;
            }
            let deg = incident_emerg[i].len();
            if deg == 1 {
                if let Some(lim) = incident_emerg[i][0] {
                    nodal_max_pd[i] = (0.95 * lim).max(base_demand[i]);
                }
            } else if deg == 2 {
                // Under N-1 outage of the larger line, the smaller line must carry all of Pd_i.
                if let (Some(l1), Some(l2)) = (incident_emerg[i][0], incident_emerg[i][1]) {
                    nodal_max_pd[i] = (0.95 * l1.min(l2)).max(base_demand[i]);
                }
            }
        }

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut nodal_demand_mw = Vec::with_capacity(num_hours);
        let mut gen_availability = Vec::with_capacity(num_hours);

        // Identify solar and wind units by fuel tag.
        let is_solar: Vec<bool> = active_gens
            .iter()
            .map(|g| {
                let f = g.fuel_type.to_ascii_uppercase();
                f.contains("SUN") || f.contains("SOLAR") || f.contains("PV")
            })
            .collect();
        let is_wind: Vec<bool> = active_gens
            .iter()
            .map(|g| {
                let f = g.fuel_type.to_ascii_uppercase();
                f.contains("WND") || f.contains("WIND")
            })
            .collect();

        // Smooth AR(1) weather states for demand shock, cloud cover, and synoptic wind.
        let mut load_ar = 0.0f64;
        let mut cloud_ar = 0.0f64;
        let mut wind_ar = 0.0f64;

        for h in 0..num_hours {
            let hour_of_day = (h % 24) as f64;
            let day_of_year = ((h / 24) % 365) as f64;
            let is_weekend = ((h / 24) % 7) >= 5;

            // Diurnal double-peak curve (morning ramp + evening peak) + seasonal summer/winter wave.
            let diurnal = 0.88 - 0.14 * (2.0 * PI * (hour_of_day - 4.0) / 24.0).cos()
                + 0.06 * (4.0 * PI * (hour_of_day - 18.0) / 24.0).cos();
            let seasonal = 1.0
                + 0.10 * (2.0 * PI * (day_of_year - 200.0) / 365.0).cos()
                + 0.04 * (4.0 * PI * (day_of_year - 15.0) / 365.0).cos();
            let weekend_factor = if is_weekend { 0.94 } else { 1.0 };

            load_ar = 0.85 * load_ar + 0.03 * rng.next_standard_normal();
            cloud_ar = 0.80 * cloud_ar + 0.15 * rng.next_standard_normal();
            wind_ar = 0.90 * wind_ar + 0.12 * rng.next_standard_normal();

            // Compute generator availabilities first so we can ensure strict hourly feasibility.
            let mut avail = Vec::with_capacity(g_count);
            let mut avail_cap_sum = 0.0f64;

            let day_length_shift = 0.15 * (2.0 * PI * (day_of_year - 172.0) / 365.0).cos();
            let solar_elev = ((hour_of_day - 6.0) / 12.0 * PI).sin() + day_length_shift;
            let clear_sky = solar_elev.clamp(0.0, 1.0);
            let cloud_attenuation = (1.0 - 0.25 * cloud_ar.abs()).clamp(0.25, 1.0);

            let base_wind = (0.38 + 0.12 * (2.0 * PI * (day_of_year - 30.0) / 365.0).cos()
                - 0.08 * (2.0 * PI * (hour_of_day - 14.0) / 24.0).cos()
                + 0.18 * wind_ar)
                .clamp(0.05, 0.95);

            for g_idx in 0..g_count {
                let cf = if is_solar[g_idx] {
                    (clear_sky * cloud_attenuation).clamp(0.0, 1.0)
                } else if is_wind[g_idx] {
                    let jitter = 0.04 * rng.next_standard_normal();
                    (base_wind + jitter).clamp(0.05, 0.95)
                } else {
                    1.0
                };
                avail.push(cf);
                avail_cap_sum += active_gens[g_idx].p_max_mw * cf;
            }

            let raw_mult =
                (diurnal * seasonal * weekend_factor * (1.0 + load_ar)).clamp(0.55, 1.25);
            // Cap system multiplier to stay strictly inside available online capacity (with 5% headroom).
            let max_safe_mult = if base_total_pd > 0.0 {
                (0.95 * avail_cap_sum / base_total_pd).max(0.1)
            } else {
                raw_mult
            };
            let mult = raw_mult.min(max_safe_mult);

            let mut pd_hour = Vec::with_capacity(n);
            for (i, &pd0) in base_demand.iter().enumerate() {
                let bus_noise = 1.0 + 0.015 * rng.next_standard_normal();
                let v = if pd0 > 0.0 {
                    (pd0 * mult * bus_noise).max(0.0).min(nodal_max_pd[i])
                } else {
                    pd0 * mult
                };
                pd_hour.push(v);
            }

            // Guarantee aggregate nodal load remains <= 0.96 * available capacity after per-bus jitter.
            let pd_sum: f64 = pd_hour.iter().sum();
            if pd_sum > 0.96 * avail_cap_sum && pd_sum > 0.0 {
                let rescale = (0.96 * avail_cap_sum) / pd_sum;
                for v in &mut pd_hour {
                    *v *= rescale;
                }
            }

            nodal_demand_mw.push(pd_hour);
            gen_availability.push(avail);
        }

        Ok(Self {
            num_hours,
            nodal_demand_mw,
            gen_availability,
        })
    }
}

/// Temporal coupling mode for annual 8,760-hour simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchMode {
    /// Solve each hour independently in parallel across worker threads (embarrassingly parallel).
    IndependentHours,
    /// Partition the year into overlapping rolling-horizon ramp-coupled blocks solved concurrently.
    RollingHorizonBlocks {
        /// Committed window length in hours (e.g., `24` or `168`).
        block_hours: usize,
        /// Lookahead overlap length in hours (e.g., `6` or `24`).
        overlap_hours: usize,
    },
}

/// Optional circular block bootstrap settings (Politis & Romano, 1994) for annual
/// mean LMP and congestion rent confidence intervals under diurnal/weekly autocorrelation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapConfig {
    /// Number of bootstrap replicates $B$ (e.g., `500` or `1000`).
    pub num_replicates: usize,
    /// Contiguous circular block length in hours (default `24`).
    pub block_length_hours: usize,
    /// Two-sided confidence level (e.g., `0.95`).
    pub confidence_level: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        Self {
            num_replicates: 500,
            block_length_hours: 24,
            confidence_level: 0.95,
            seed: 2026_8760,
        }
    }
}

/// Configuration for [`run_annual_dispatch`].
#[derive(Debug, Clone, PartialEq)]
pub struct AnnualDispatchConfig {
    /// Number of worker threads (`None` defaults to `std::thread::available_parallelism()`).
    pub num_threads: Option<usize>,
    /// Independent-hour vs rolling-horizon ramp-coupled execution mode.
    pub mode: DispatchMode,
    /// Underlying SC-DCOPF solver settings.
    pub sc_dcopf: ScDcOpfConfig,
    /// Optional circular block bootstrap configuration for uncertainty quantification.
    pub bootstrap: Option<BootstrapConfig>,
}

impl Default for AnnualDispatchConfig {
    fn default() -> Self {
        Self {
            num_threads: None,
            mode: DispatchMode::IndependentHours,
            sc_dcopf: ScDcOpfConfig::default(),
            bootstrap: None,
        }
    }
}

/// Percentile confidence interval estimated via circular block bootstrap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfidenceInterval {
    /// Point estimate.
    pub estimate: f64,
    /// Bootstrap standard error (with $B - 1$ DOF).
    pub std_error: f64,
    /// Lower confidence bound.
    pub lower: f64,
    /// Upper confidence bound.
    pub upper: f64,
    /// Confidence level (e.g., `0.95`).
    pub confidence_level: f64,
}

/// Annual LMP distribution moments (exact $H - 1$ / reliability-weighted DOF corrections).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LmpMomentSummary {
    /// Time-weighted arithmetic mean (\$/MWh).
    pub time_weighted_mean: f64,
    /// Unbiased sample standard deviation ($H - 1$ DOF, \$/MWh).
    pub time_weighted_std_dev: f64,
    /// Load-weighted mean LMP (\$/MWh).
    pub load_weighted_mean: f64,
    /// Reliability-weighted unbiased standard deviation (\$/MWh).
    pub load_weighted_std_dev: f64,
    /// Adjusted Fisher-Pearson sample skewness $G_1$.
    pub skewness: f64,
    /// Unbiased excess kurtosis $G_2$.
    pub excess_kurtosis: f64,
    /// Minimum hourly price (\$/MWh).
    pub min: f64,
    /// 5th percentile (\$/MWh).
    pub p05: f64,
    /// Median (50th percentile, \$/MWh).
    pub p50: f64,
    /// 95th percentile (\$/MWh).
    pub p95: f64,
    /// 99th percentile (\$/MWh).
    pub p99: f64,
    /// Maximum hourly price (\$/MWh).
    pub max: f64,
}

/// Annual generation, revenue, and capacity-factor summary for one unit.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratorAnnualSummary {
    /// External generator ID.
    pub generator_id: usize,
    /// Fuel/technology tag.
    pub fuel_type: String,
    /// Total annual energy generated (MWh).
    pub total_mwh: f64,
    /// Realized annual capacity factor $\frac{\sum_t p_{g,t}}{H P_g^{\max}} \in [0, 1]$.
    pub capacity_factor: f64,
    /// Total annual market revenue $\sum_t \text{LMP}_{b(g),t} p_{g,t}$ (\$).
    pub total_revenue: f64,
    /// Total annual production cost (\$).
    pub total_cost: f64,
    /// Annual producer surplus (\$).
    pub producer_surplus: f64,
}

/// Frequency and economic impact of a congested transmission branch over the year.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CongestionFrequency {
    /// 0-based monitored branch index $\ell$.
    pub monitored_branch: usize,
    /// `None` for base-case congestion; `Some(k)` for N-1 contingency branch $k$.
    pub contingency_branch: Option<usize>,
    /// Number of hours this constraint was binding.
    pub binding_hours: usize,
    /// Fraction of simulated hours binding.
    pub binding_fraction: f64,
    /// Mean absolute shadow price conditioned on binding hours (\$/MWh).
    pub mean_binding_shadow_price: f64,
    /// Total annual congestion rent attributable to this constraint (\$).
    pub total_congestion_rent: f64,
}

/// Complete output of an 8,760-hour (or $H$-hour) parallel annual grid dispatch run.
#[derive(Debug, Clone, PartialEq)]
pub struct AnnualDispatchResult {
    /// Number of hours simulated $H$.
    pub num_hours: usize,
    /// Worker threads used.
    pub threads_used: usize,
    /// Total annual system production cost (\$) accumulated with Neumaier summation.
    pub total_production_cost: f64,
    /// Total annual load payment (\$).
    pub total_load_payment: f64,
    /// Total annual merchandising surplus / congestion rent (\$).
    pub total_congestion_rent: f64,
    /// Total annual energy served (MWh).
    pub total_energy_served_mwh: f64,
    /// Total annual renewable/available capacity curtailed (MWh).
    pub total_curtailment_mwh: f64,
    /// Number of hours with at least one binding transmission constraint.
    pub congested_hours: usize,
    /// Hourly system load-weighted LMP time series (length $H$, \$/MWh).
    pub hourly_system_lmp: Vec<f64>,
    /// Hourly system energy component time series (length $H$, \$/MWh).
    pub hourly_energy_price: Vec<f64>,
    /// Hourly congestion rent time series (length $H$, \$/h).
    pub hourly_congestion_rent: Vec<f64>,
    /// System-wide annual LMP statistical summary.
    pub system_lmp_moments: LmpMomentSummary,
    /// Per-bus annual LMP statistical summaries (length $N$).
    pub bus_lmp_moments: Vec<LmpMomentSummary>,
    /// Optional circular block bootstrap CI for annual mean system LMP.
    pub system_lmp_ci: Option<ConfidenceInterval>,
    /// Optional circular block bootstrap CI for annual mean hourly congestion rent.
    pub congestion_rent_ci: Option<ConfidenceInterval>,
    /// Per-generator annual dispatch and market settlement summaries (length $G$).
    pub generator_summaries: Vec<GeneratorAnnualSummary>,
    /// Top congested base-case and N-1 transmission constraints sorted by binding hours.
    pub congestion_frequencies: Vec<CongestionFrequency>,
    /// Wall-clock elapsed time in seconds.
    pub elapsed_secs: f64,
}

/// Linear-interpolated quantile (Hyndman & Fan Type 7) on a sorted non-empty slice.
fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Computes `(lo, hi, frac)` indices for Hyndman & Fan Type-7 quantile interpolation.
#[inline]
fn quantile_bounds(n: usize, p: f64) -> (usize, usize, f64) {
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    (lo, hi, pos - (lo as f64))
}

/// Selects `[p05, p50, p95, p99]` Hyndman & Fan Type-7 quantiles in place in $O(H)$ time.
fn select_quantiles_in_place(scratch: &mut [f64]) -> [f64; 4] {
    let n = scratch.len();
    if n == 0 {
        return [0.0; 4];
    }
    if n == 1 {
        return [scratch[0]; 4];
    }
    let mut start = 0usize;
    let mut last_lo = usize::MAX;
    let mut last_v_lo = 0.0f64;
    let mut last_v_hi = 0.0f64;
    let mut q = [0.0f64; 4];
    for (idx, &p) in [0.05f64, 0.50, 0.95, 0.99].iter().enumerate() {
        let (lo, hi, frac) = quantile_bounds(n, p);
        let (v_lo, v_hi) = if lo == last_lo {
            (last_v_lo, last_v_hi)
        } else {
            let rel = lo - start;
            let (_, v_lo_ref, right) = scratch[start..].select_nth_unstable_by(rel, f64::total_cmp);
            let v_lo_val = *v_lo_ref;
            let v_hi_val = if hi == lo {
                v_lo_val
            } else {
                right
                    .iter()
                    .copied()
                    .min_by(f64::total_cmp)
                    .unwrap_or(v_lo_val)
            };
            start = lo + 1;
            last_lo = lo;
            last_v_lo = v_lo_val;
            last_v_hi = v_hi_val;
            (v_lo_val, v_hi_val)
        };
        q[idx] = v_lo + frac * (v_hi - v_lo);
    }
    q
}

/// Computes complete unbiased moment and quantile summary for a price series and load weights
/// using $O(H)$ cascading `select_nth_unstable_by` order statistics (bit-identical to full sort).
fn summarize_lmp_series_with_buf(
    values: &[f64],
    weights: &[f64],
    scratch: &mut Vec<f64>,
) -> Result<LmpMomentSummary> {
    let mut wf = WelfordStats::new();
    let mut wt = WeightedStats::new();
    for (&x, &w) in values.iter().zip(weights.iter()) {
        wf.push(x)?;
        if w > 0.0 {
            wt.push(x, w)?;
        }
    }

    let tw_mean = wf.mean()?;
    let tw_std = if wf.count() >= 2 {
        wf.sample_std_dev()?
    } else {
        0.0
    };
    let lw_mean = wt.mean().unwrap_or(tw_mean);
    let lw_std = wt.unbiased_variance().map(f64::sqrt).unwrap_or(0.0);
    let skewness = if wf.count() >= 3 {
        wf.sample_skewness()?
    } else {
        0.0
    };
    let excess_kurtosis = if wf.count() >= 4 {
        wf.sample_excess_kurtosis()?
    } else {
        0.0
    };

    scratch.clear();
    scratch.extend_from_slice(values);
    let [p05, p50, p95, p99] = select_quantiles_in_place(scratch);

    Ok(LmpMomentSummary {
        time_weighted_mean: tw_mean,
        time_weighted_std_dev: tw_std,
        load_weighted_mean: lw_mean,
        load_weighted_std_dev: lw_std,
        skewness,
        excess_kurtosis,
        min: wf.min()?,
        p05,
        p50,
        p95,
        p99,
        max: wf.max()?,
    })
}

/// Circular block bootstrap (Politis & Romano, 1994) for the sample mean of a time series.
/// Parallelizes replicates across `num_threads` via `std::thread::scope` with deterministic
/// per-batch seeding so results are strictly invariant to thread count.
fn circular_block_bootstrap_mean(
    series: &[f64],
    cfg: &BootstrapConfig,
    seed_offset: u64,
    num_threads: usize,
) -> Result<ConfidenceInterval> {
    let h = series.len();
    if h == 0 {
        return Err(DcopfError::InsufficientSampleSize {
            statistic: "circular_block_bootstrap",
            required: 1,
            actual: 0,
        });
    }
    if cfg.num_replicates < 2 {
        return Err(DcopfError::InvalidParameter {
            name: "num_replicates",
            detail: format!(
                "bootstrap requires >= 2 replicates, got {}",
                cfg.num_replicates
            ),
        });
    }
    if !cfg.confidence_level.is_finite()
        || cfg.confidence_level <= 0.0
        || cfg.confidence_level >= 1.0
    {
        return Err(DcopfError::InvalidParameter {
            name: "confidence_level",
            detail: format!(
                "confidence_level must lie in (0, 1), got {}",
                cfg.confidence_level
            ),
        });
    }

    let estimate = sum_unrolled4(series) / (h as f64);

    let block_len = cfg.block_length_hours.max(1).min(h);
    let num_blocks = h.div_ceil(block_len);
    let inv_h = 1.0 / (h as f64);
    let total_reps = cfg.num_replicates;
    let base_seed = cfg.seed.wrapping_add(seed_offset);

    // Precompute centered circular prefix sums (length 2*h + 1) so every block draw is O(1)
    // while centering by `estimate` prevents catastrophic cancellation on large-mean series.
    let mut prefix = Vec::with_capacity(2 * h + 1);
    prefix.push(0.0f64);
    let mut running = NeumaierSum::new();
    for &x in series {
        running.add(x - estimate);
        prefix.push(running.total());
    }
    for &x in series {
        running.add(x - estimate);
        prefix.push(running.total());
    }

    const BATCH: usize = 64;
    let num_batches = total_reps.div_ceil(BATCH);
    let workers = if total_reps >= 256 && num_threads > 1 {
        num_threads.min(num_batches)
    } else {
        1
    };

    let run_batch = |batch_id: usize, out: &mut Vec<f64>| -> Result<()> {
        let start_rep = batch_id * BATCH;
        let end_rep = (start_rep + BATCH).min(total_reps);
        let batch_seed =
            base_seed.wrapping_add((batch_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(batch_seed);
        for _ in start_rep..end_rep {
            let mut acc = NeumaierSum::new();
            let mut taken = 0usize;
            for _ in 0..num_blocks {
                let start = rng.next_usize_below(h)?;
                let take = block_len.min(h - taken);
                acc.add(prefix[start + take] - prefix[start]);
                taken += take;
                if taken >= h {
                    break;
                }
            }
            out.push(estimate + acc.total() * inv_h);
        }
        Ok(())
    };

    let mut boot_means = Vec::with_capacity(total_reps);
    if workers <= 1 {
        for batch_id in 0..num_batches {
            run_batch(batch_id, &mut boot_means)?;
        }
    } else {
        let batches_per_worker = num_batches.div_ceil(workers);
        let mut chunk_results: Vec<Result<Vec<f64>>> = Vec::with_capacity(workers);
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for tid in 0..workers {
                let b_start = tid * batches_per_worker;
                if b_start >= num_batches {
                    break;
                }
                let b_end = (b_start + batches_per_worker).min(num_batches);
                handles.push(scope.spawn(move || -> Result<Vec<f64>> {
                    let mut local = Vec::with_capacity((b_end - b_start) * BATCH);
                    for batch_id in b_start..b_end {
                        run_batch(batch_id, &mut local)?;
                    }
                    Ok(local)
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(res) => chunk_results.push(res),
                    Err(_) => chunk_results.push(Err(DcopfError::NumericalFailure {
                        context: "circular_block_bootstrap worker panicked",
                        residual: f64::NAN,
                    })),
                }
            }
        });
        for chunk in chunk_results {
            boot_means.extend(chunk?);
        }
    }

    let mut boot_stats = WelfordStats::new();
    for &mean_b in &boot_means {
        boot_stats.push(mean_b)?;
    }

    boot_means.sort_unstable_by(f64::total_cmp);
    let alpha = 1.0 - cfg.confidence_level;
    let lower = quantile_sorted(&boot_means, 0.5 * alpha);
    let upper = quantile_sorted(&boot_means, 1.0 - 0.5 * alpha);

    Ok(ConfidenceInterval {
        estimate,
        std_error: boot_stats.sample_std_dev()?,
        lower,
        upper,
        confidence_level: cfg.confidence_level,
    })
}

/// Flat contiguous per-chunk output transferred from worker threads to the main aggregator
/// (eliminates per-hour `Vec` heap allocations across 8,760-hour parallel dispatch).
struct FlatHourlyOutcomes {
    summaries: Vec<AnnualHourSummary>,
    bus_lmps: Vec<f64>,
    dispatch_mw: Vec<f64>,
    binding: Vec<BindingConstraint>,
    binding_ptr: Vec<usize>,
}

impl FlatHourlyOutcomes {
    fn with_capacity(num_hours: usize, n: usize, g_count: usize) -> Self {
        let mut binding_ptr = Vec::with_capacity(num_hours + 1);
        binding_ptr.push(0);
        Self {
            summaries: Vec::with_capacity(num_hours),
            bus_lmps: vec![0.0; num_hours * n],
            dispatch_mw: vec![0.0; num_hours * g_count],
            binding: Vec::with_capacity(num_hours / 2),
            binding_ptr,
        }
    }
}

/// Executes parallel multi-hour (e.g., 8,760-hour) SC-DCOPF dispatch across CPU cores
/// using `std::thread::scope`.
pub fn run_annual_dispatch(
    grid: &PowerGrid,
    profile: &HourlyProfile,
    config: &AnnualDispatchConfig,
) -> Result<AnnualDispatchResult> {
    let start_time = Instant::now();
    let h = profile.num_hours;
    if h == 0 {
        return Err(DcopfError::InvalidParameter {
            name: "num_hours",
            detail: String::from("HourlyProfile must contain at least 1 hour"),
        });
    }
    let n = grid.buses.len();
    let active_gens: Vec<_> = grid.generators.iter().filter(|g| g.in_service).collect();
    let g_count = active_gens.len();
    if profile.nodal_demand_mw.len() != h || profile.gen_availability.len() != h {
        return Err(DcopfError::DimensionMismatch {
            context: "run_annual_dispatch (profile hours)",
            expected: h,
            actual: if profile.nodal_demand_mw.len() != h {
                profile.nodal_demand_mw.len()
            } else {
                profile.gen_availability.len()
            },
        });
    }

    // Amortize sparse B' factorization, PTDF, LODF, and SC-DCOPF topology context once before spawning threads.
    let ptdf = PtdfMatrix::compute(grid, &config.sc_dcopf.ptdf)?;
    let lodf = if config.sc_dcopf.contingencies != ContingencySpec::None {
        Some(LodfMatrix::compute(&ptdf, &config.sc_dcopf.lodf)?)
    } else {
        None
    };
    let sc_ctx = ScDcOpfContext::build(grid, &ptdf, lodf.as_ref(), &config.sc_dcopf)?;

    let avail_cpus = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let requested = config.num_threads.unwrap_or(avail_cpus).max(1);
    let threads_used = requested.min(h);

    let outcome_chunks: Vec<FlatHourlyOutcomes> = match config.mode {
        DispatchMode::IndependentHours => {
            let chunk_size = h.div_ceil(threads_used);
            let mut chunk_results: Vec<Result<FlatHourlyOutcomes>> =
                Vec::with_capacity(threads_used);
            let num_branches = ptdf.matrix.nrows();

            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads_used);
                for tid in 0..threads_used {
                    let h_start = tid * chunk_size;
                    if h_start >= h {
                        break;
                    }
                    let h_end = (h_start + chunk_size).min(h);
                    let ptdf_ref = &ptdf;
                    let lodf_ref = lodf.as_ref();
                    let ctx_ref = &sc_ctx;
                    let cfg_ref = &config.sc_dcopf;
                    let dem_slice = &profile.nodal_demand_mw[h_start..h_end];
                    let av_slice = &profile.gen_availability[h_start..h_end];

                    handles.push(scope.spawn(move || -> Result<FlatHourlyOutcomes> {
                        let chunk_len = h_end - h_start;
                        let mut local = FlatHourlyOutcomes::with_capacity(chunk_len, n, g_count);
                        let mut ws = ScDcOpfWorkspace::new(n, num_branches);
                        let mut hour_lmp_buf = vec![0.0f64; n];
                        for idx in 0..chunk_len {
                            let disp_dst =
                                &mut local.dispatch_mw[idx * g_count..(idx + 1) * g_count];
                            let summary = solve_sc_dcopf_annual_hour(
                                grid,
                                ptdf_ref,
                                lodf_ref,
                                ctx_ref,
                                &dem_slice[idx],
                                &av_slice[idx],
                                cfg_ref,
                                &mut ws,
                                &mut hour_lmp_buf,
                                disp_dst,
                                &mut local.binding,
                            )?;
                            for (b, &lmp_val) in hour_lmp_buf.iter().enumerate() {
                                local.bus_lmps[b * chunk_len + idx] = lmp_val;
                            }
                            local.summaries.push(summary);
                            local.binding_ptr.push(local.binding.len());
                        }
                        Ok(local)
                    }));
                }

                for handle in handles {
                    match handle.join() {
                        Ok(res) => chunk_results.push(res),
                        Err(_) => chunk_results.push(Err(DcopfError::NumericalFailure {
                            context: "run_annual_dispatch worker thread panicked",
                            residual: f64::NAN,
                        })),
                    }
                }
            });

            let mut chunks = Vec::with_capacity(chunk_results.len());
            for chunk in chunk_results {
                chunks.push(chunk?);
            }
            chunks
        }
        DispatchMode::RollingHorizonBlocks {
            block_hours,
            overlap_hours,
        } => {
            if block_hours == 0 {
                return Err(DcopfError::InvalidParameter {
                    name: "block_hours",
                    detail: String::from("rolling-horizon block_hours must be > 0"),
                });
            }
            let mut blocks: Vec<(usize, usize, usize)> = Vec::new(); // (start, commit_end, horizon_end)
            let mut start = 0usize;
            while start < h {
                let commit_end = (start + block_hours).min(h);
                let horizon_end = (commit_end + overlap_hours).min(h);
                blocks.push((start, commit_end, horizon_end));
                start = commit_end;
            }
            let mp_cfg = MultiPeriodConfig {
                base: config.sc_dcopf.clone(),
                dt_hours: 1.0,
                enforce_ramps: true,
                enforce_storage: !grid.storage.is_empty(),
                enforce_reserves: false,
            };

            // Chain rolling-horizon blocks sequentially with exact terminal generator dispatch
            // and storage state-of-charge handover so inter-block physical continuity holds
            // and results are strictly invariant to `num_threads` (reusing precomputed PTDF/LODF).
            let mut flat = FlatHourlyOutcomes::with_capacity(h, n, g_count);
            let mut out_idx = 0usize;
            let mut prev_dispatch: Option<Vec<f64>> = None;
            let mut prev_soc: Option<Vec<f64>> = None;
            for &(s, commit_end, horizon_end) in &blocks {
                let prob = MultiPeriodProblem {
                    grid: grid.clone(),
                    demand_mw: profile.nodal_demand_mw[s..horizon_end].to_vec(),
                    gen_availability: Some(profile.gen_availability[s..horizon_end].to_vec()),
                    initial_dispatch_mw: prev_dispatch.clone(),
                    spinning_reserve_req_mw: None,
                    terminal_soc_min_mwh: None,
                };
                let sol = solve_multi_period_precomputed(
                    &prob,
                    &ptdf,
                    lodf.as_ref(),
                    prev_soc.as_deref(),
                    &mp_cfg,
                )?;
                let commit_len = commit_end - s;
                for t in 0..commit_len {
                    let lmp = &sol.hourly_lmps[t];
                    let gen_sum: f64 = sol.dispatch_mw[t].iter().sum();
                    let st_net: f64 = sol.storage_discharge_mw[t]
                        .iter()
                        .zip(sol.storage_charge_mw[t].iter())
                        .map(|(&dis, &ch)| dis - ch)
                        .sum();
                    let served = gen_sum + st_net;
                    flat.summaries.push(AnnualHourSummary {
                        production_cost: lmp.settlement.total_production_cost,
                        load_payment: lmp.settlement.total_load_payment,
                        congestion_rent: lmp.settlement.merchandising_surplus_settlement,
                        energy_served_mw: served,
                        system_lmp: lmp.load_weighted_lmp,
                        energy_price: lmp.system_energy_price,
                    });
                    for (b, br) in lmp.bus_lmps.iter().enumerate() {
                        flat.bus_lmps[b * h + out_idx] = br.total;
                    }
                    flat.dispatch_mw[out_idx * g_count..(out_idx + 1) * g_count]
                        .copy_from_slice(&sol.dispatch_mw[t]);
                    flat.binding.extend_from_slice(&lmp.binding_constraints);
                    flat.binding_ptr.push(flat.binding.len());
                    out_idx += 1;
                }
                if commit_len > 0 {
                    prev_dispatch = Some(sol.dispatch_mw[commit_len - 1].clone());
                    if !grid.storage.is_empty() {
                        prev_soc = Some(sol.storage_soc_mwh[commit_len - 1].clone());
                    }
                }
            }
            vec![flat]
        }
    };

    // Aggregate annual totals with Neumaier compensated summation in exact deterministic hour order.
    let mut tot_cost = NeumaierSum::new();
    let mut tot_load_pay = NeumaierSum::new();
    let mut tot_cong_rent = NeumaierSum::new();
    let mut tot_energy_served = NeumaierSum::new();
    let mut tot_curtailment = NeumaierSum::new();
    let mut congested_hours = 0usize;

    let mut hourly_system_lmp = Vec::with_capacity(h);
    let mut hourly_energy_price = Vec::with_capacity(h);
    let mut hourly_congestion_rent = Vec::with_capacity(h);
    let mut hourly_total_load = Vec::with_capacity(h);

    let gen_bus_idx = &sc_ctx.gen_bus_idx;
    let is_renewable: Vec<bool> = active_gens
        .iter()
        .map(|g| {
            let f = g.fuel_type.to_ascii_uppercase();
            f.contains("SUN")
                || f.contains("SOLAR")
                || f.contains("WND")
                || f.contains("WIND")
                || f.contains("PV")
        })
        .collect();

    let mut gen_mwh = vec![NeumaierSum::new(); g_count];
    let mut gen_rev = vec![NeumaierSum::new(); g_count];
    let mut gen_cost = vec![NeumaierSum::new(); g_count];

    // Flat base-case congestion accumulator (zero HashMap lookups) + fallback map for N-1 cuts.
    let num_branches = ptdf.matrix.nrows();
    let mut base_cong: Vec<(usize, NeumaierSum, NeumaierSum)> =
        vec![(0, NeumaierSum::new(), NeumaierSum::new()); num_branches];
    let mut cong_map: HashMap<(usize, Option<usize>), (usize, NeumaierSum, NeumaierSum)> =
        HashMap::new();
    let mut otdf_rent_buf = vec![0.0; n];

    let mut t = 0usize;
    for chunk in &outcome_chunks {
        let chunk_len = chunk.summaries.len();
        for local_i in 0..chunk_len {
            let out = chunk.summaries[local_i];
            let dispatch_mw = &chunk.dispatch_mw[local_i * g_count..(local_i + 1) * g_count];
            let b_start = chunk.binding_ptr[local_i];
            let b_end = chunk.binding_ptr[local_i + 1];
            let binding = &chunk.binding[b_start..b_end];

            tot_cost.add(out.production_cost);
            tot_load_pay.add(out.load_payment);
            tot_cong_rent.add(out.congestion_rent);
            tot_energy_served.add(out.energy_served_mw);

            hourly_system_lmp.push(out.system_lmp);
            hourly_energy_price.push(out.energy_price);
            hourly_congestion_rent.push(out.congestion_rent);
            hourly_total_load.push(out.energy_served_mw);

            let avail_t = &profile.gen_availability[t];
            for g_idx in 0..g_count {
                let pg = dispatch_mw[g_idx];
                let gen = active_gens[g_idx];
                gen_mwh[g_idx].add(pg);
                gen_rev[g_idx].add(chunk.bus_lmps[gen_bus_idx[g_idx] * chunk_len + local_i] * pg);
                gen_cost[g_idx].add(gen.cost.evaluate(pg, gen.p_min_mw));
                if is_renewable[g_idx] {
                    let avail_mw = gen.p_max_mw * avail_t[g_idx];
                    tot_curtailment.add((avail_mw - pg).max(0.0));
                }
            }

            let mut any_binding = false;
            for bc in binding {
                let mu_abs = bc.mu_pos + bc.mu_neg;
                if mu_abs > 1e-9 {
                    any_binding = true;
                    match bc.contingency_branch {
                        None => {
                            let h_row = ptdf.matrix.row_slice(bc.monitored_branch)?;
                            let f_eff = bc.flow_mw - ptdf.f_shift_mw[bc.monitored_branch]
                                + dot_unrolled4(h_row, &ptdf.p_shift_mw);
                            let entry = &mut base_cong[bc.monitored_branch];
                            entry.0 += 1;
                            entry.1.add(mu_abs);
                            entry.2.add((bc.mu_pos - bc.mu_neg) * f_eff);
                        }
                        Some(k) => {
                            let entry = cong_map
                                .entry((bc.monitored_branch, Some(k)))
                                .or_insert_with(|| (0, NeumaierSum::new(), NeumaierSum::new()));
                            entry.0 += 1;
                            entry.1.add(mu_abs);
                            let f_eff = if let Some(ref lmat) = lodf {
                                let lodf_lk = lmat.otdf_row_into(
                                    &ptdf,
                                    bc.monitored_branch,
                                    k,
                                    &mut otdf_rent_buf,
                                )?;
                                let f_sh = ptdf.f_shift_mw[bc.monitored_branch]
                                    + lodf_lk * ptdf.f_shift_mw[k];
                                bc.flow_mw - f_sh + dot_unrolled4(&otdf_rent_buf, &ptdf.p_shift_mw)
                            } else {
                                bc.flow_mw
                            };
                            entry.2.add((bc.mu_pos - bc.mu_neg) * f_eff);
                        }
                    }
                }
            }
            if any_binding {
                congested_hours += 1;
            }
            t += 1;
        }
    }

    let summarize_bus_from_chunks =
        |b: usize, scratch: &mut Vec<f64>| -> Result<LmpMomentSummary> {
            let mut wf = WelfordStats::new();
            let mut wt = WeightedStats::new();
            scratch.clear();
            let mut hour_base = 0usize;
            for chunk in &outcome_chunks {
                let clen = chunk.summaries.len();
                let vals = &chunk.bus_lmps[b * clen..(b + 1) * clen];
                for (li, &x) in vals.iter().enumerate() {
                    wf.push(x)?;
                    let w = profile.nodal_demand_mw[hour_base + li][b];
                    if w > 0.0 {
                        wt.push(x, w)?;
                    }
                }
                scratch.extend_from_slice(vals);
                hour_base += clen;
            }
            let tw_mean = wf.mean()?;
            let tw_std = if wf.count() >= 2 {
                wf.sample_std_dev()?
            } else {
                0.0
            };
            let lw_mean = wt.mean().unwrap_or(tw_mean);
            let lw_std = wt.unbiased_variance().map(f64::sqrt).unwrap_or(0.0);
            let skewness = if wf.count() >= 3 {
                wf.sample_skewness()?
            } else {
                0.0
            };
            let excess_kurtosis = if wf.count() >= 4 {
                wf.sample_excess_kurtosis()?
            } else {
                0.0
            };
            let [p05, p50, p95, p99] = select_quantiles_in_place(scratch);
            Ok(LmpMomentSummary {
                time_weighted_mean: tw_mean,
                time_weighted_std_dev: tw_std,
                load_weighted_mean: lw_mean,
                load_weighted_std_dev: lw_std,
                skewness,
                excess_kurtosis,
                min: wf.min()?,
                p05,
                p50,
                p95,
                p99,
                max: wf.max()?,
            })
        };

    let (system_lmp_moments, bus_lmp_moments) = if threads_used > 1 && n >= 4 && h >= 128 {
        let total_series = n + 1;
        let workers = threads_used.min(total_series);
        let chunk = total_series.div_ceil(workers);
        let mut results: Vec<Result<(usize, Vec<LmpMomentSummary>)>> = Vec::with_capacity(workers);
        let sys_lmp_ref = &hourly_system_lmp;
        let sys_load_ref = &hourly_total_load;
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for tid in 0..workers {
                let s_start = tid * chunk;
                if s_start >= total_series {
                    break;
                }
                let s_end = (s_start + chunk).min(total_series);
                handles.push(
                    scope.spawn(move || -> Result<(usize, Vec<LmpMomentSummary>)> {
                        let mut scratch = Vec::with_capacity(h);
                        let mut local = Vec::with_capacity(s_end - s_start);
                        for idx in s_start..s_end {
                            let summary = if idx == 0 {
                                summarize_lmp_series_with_buf(
                                    sys_lmp_ref,
                                    sys_load_ref,
                                    &mut scratch,
                                )?
                            } else {
                                summarize_bus_from_chunks(idx - 1, &mut scratch)?
                            };
                            local.push(summary);
                        }
                        Ok((s_start, local))
                    }),
                );
            }
            for handle in handles {
                match handle.join() {
                    Ok(res) => results.push(res),
                    Err(_) => results.push(Err(DcopfError::NumericalFailure {
                        context: "run_annual_dispatch bus_moments worker panicked",
                        residual: f64::NAN,
                    })),
                }
            }
        });
        let mut sys_m: Option<LmpMomentSummary> = None;
        let mut bus_m = Vec::with_capacity(n);
        for chunk_res in results {
            let (s_start, local) = chunk_res?;
            for (offset, item) in local.into_iter().enumerate() {
                if s_start + offset == 0 {
                    sys_m = Some(item);
                } else {
                    bus_m.push(item);
                }
            }
        }
        (
            sys_m.ok_or(DcopfError::NumericalFailure {
                context: "run_annual_dispatch missing system moments",
                residual: f64::NAN,
            })?,
            bus_m,
        )
    } else {
        let mut scratch = Vec::with_capacity(h);
        let sys_m =
            summarize_lmp_series_with_buf(&hourly_system_lmp, &hourly_total_load, &mut scratch)?;
        let mut bus_m = Vec::with_capacity(n);
        for i in 0..n {
            bus_m.push(summarize_bus_from_chunks(i, &mut scratch)?);
        }
        (sys_m, bus_m)
    };

    let (system_lmp_ci, congestion_rent_ci) = match config.bootstrap {
        Some(ref bcfg) => (
            Some(circular_block_bootstrap_mean(
                &hourly_system_lmp,
                bcfg,
                0,
                threads_used,
            )?),
            Some(circular_block_bootstrap_mean(
                &hourly_congestion_rent,
                bcfg,
                0x9E37_79B9_7F4A_7C15,
                threads_used,
            )?),
        ),
        None => (None, None),
    };

    let mut generator_summaries = Vec::with_capacity(g_count);
    for (g_idx, gen) in active_gens.iter().enumerate() {
        let mwh = gen_mwh[g_idx].total();
        let rev = gen_rev[g_idx].total();
        let cost = gen_cost[g_idx].total();
        let cap_denom = (h as f64) * gen.p_max_mw;
        let cf = if cap_denom > 0.0 {
            mwh / cap_denom
        } else {
            0.0
        };
        generator_summaries.push(GeneratorAnnualSummary {
            generator_id: gen.id,
            fuel_type: gen.fuel_type.clone(),
            total_mwh: mwh,
            capacity_factor: cf,
            total_revenue: rev,
            total_cost: cost,
            producer_surplus: rev - cost,
        });
    }

    let mut congestion_frequencies: Vec<CongestionFrequency> =
        Vec::with_capacity(base_cong.len().min(8) + cong_map.len());
    for (mon, (cnt, mu_sum, rent_sum)) in base_cong.into_iter().enumerate() {
        if cnt > 0 {
            congestion_frequencies.push(CongestionFrequency {
                monitored_branch: mon,
                contingency_branch: None,
                binding_hours: cnt,
                binding_fraction: (cnt as f64) / (h as f64),
                mean_binding_shadow_price: mu_sum.total() / (cnt as f64),
                total_congestion_rent: rent_sum.total(),
            });
        }
    }
    for ((mon, cont), (cnt, mu_sum, rent_sum)) in cong_map {
        congestion_frequencies.push(CongestionFrequency {
            monitored_branch: mon,
            contingency_branch: cont,
            binding_hours: cnt,
            binding_fraction: (cnt as f64) / (h as f64),
            mean_binding_shadow_price: mu_sum.total() / (cnt as f64),
            total_congestion_rent: rent_sum.total(),
        });
    }
    congestion_frequencies.sort_by(|a, b| {
        b.binding_hours
            .cmp(&a.binding_hours)
            .then_with(|| b.total_congestion_rent.total_cmp(&a.total_congestion_rent))
            .then_with(|| a.monitored_branch.cmp(&b.monitored_branch))
    });

    Ok(AnnualDispatchResult {
        num_hours: h,
        threads_used,
        total_production_cost: tot_cost.total(),
        total_load_payment: tot_load_pay.total(),
        total_congestion_rent: tot_cong_rent.total(),
        total_energy_served_mwh: tot_energy_served.total(),
        total_curtailment_mwh: tot_curtailment.total(),
        congested_hours,
        hourly_system_lmp,
        hourly_energy_price,
        hourly_congestion_rent,
        system_lmp_moments,
        bus_lmp_moments,
        system_lmp_ci,
        congestion_rent_ci,
        generator_summaries,
        congestion_frequencies,
        elapsed_secs: start_time.elapsed().as_secs_f64(),
    })
}

/// Complete OLS point estimation and multi-estimator covariance/standard-error report
/// (classical homoskedastic, HC1 Huber-White sandwich, Newey-West Bartlett HAC, and
/// CR1 cluster-robust standard errors, $t$-statistics, and exact $p$-values) for empirical
/// nodal price-load and congestion regressions.
#[derive(Debug, Clone, PartialEq)]
pub struct OlsInferenceReport {
    /// Sample size $n$.
    pub num_obs: usize,
    /// Number of regressors $k$ (including intercept if present).
    pub num_params: usize,
    /// Residual degrees of freedom $n - k$.
    pub residual_dof: usize,
    /// Number of distinct clusters $G$ (`None` if no cluster IDs were supplied).
    pub num_clusters: Option<usize>,
    /// Point estimates $\hat{\boldsymbol{\beta}} \in \mathbb{R}^k$.
    pub coefficients: Vec<f64>,
    /// Classical homoskedastic analytic standard errors ($s \sqrt{((X^T X)^{-1})_{jj}}$).
    pub se_analytic: Vec<f64>,
    /// Huber-White HC1 heteroskedasticity-consistent sandwich standard errors ($\frac{n}{n-k}$ correction).
    pub se_hc1_sandwich: Vec<f64>,
    /// Newey-West Bartlett-kernel HAC standard errors with lag truncation `hac_max_lag`.
    pub se_newey_west_hac: Vec<f64>,
    /// Cluster-robust CR1 sandwich standard errors ($\frac{G}{G-1}\frac{n-1}{n-k}$ small-sample correction).
    pub se_cluster_cr1: Option<Vec<f64>>,
    /// Parameter $t$-statistics computed using HC1 sandwich (or CR1 cluster if clustered) standard errors.
    pub t_stats: Vec<f64>,
    /// Exact two-sided Student-$t$ $p$-values (using $G - 1$ DOF if clustered, else $n - k$).
    pub p_values: Vec<f64>,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// DOF-adjusted $\bar{R}^2 = 1 - \frac{n - 1}{n - k}(1 - R^2)$.
    pub adj_r_squared: f64,
    /// Overall regression $F$-statistic ($H_0$: all non-intercept slopes $= 0$).
    pub f_stat: f64,
    /// Exact $F$-distribution upper-tail $p$-value.
    pub f_p_value: f64,
    /// Robust Wald $\chi^2$ test statistic on non-intercept slopes using sandwich covariance.
    pub wald_chi2_stat: f64,
    /// Exact $\chi^2$ upper-tail $p$-value.
    pub wald_chi2_p_value: f64,
}

/// Estimates linear model $y = X \beta + \varepsilon$ via Householder QR and computes
/// classical analytic, HC1 Huber-White sandwich, Newey-West HAC, and optional CR1
/// cluster-robust standard errors, $t$-statistics, and exact $t / F / \chi^2$ $p$-values.
pub fn estimate_ols_inference(
    x_design: &DenseMatrix,
    y: &[f64],
    cluster_ids: Option<&[usize]>,
    hac_max_lag: usize,
) -> Result<OlsInferenceReport> {
    let n = x_design.nrows();
    let k = x_design.ncols();
    if y.len() != n {
        return Err(DcopfError::DimensionMismatch {
            context: "estimate_ols_inference (y vs X rows)",
            expected: n,
            actual: y.len(),
        });
    }
    if k == 0 || n <= k {
        return Err(DcopfError::InsufficientSampleSize {
            statistic: "estimate_ols_inference (require n > k >= 1)",
            required: k + 1,
            actual: n,
        });
    }
    if let Some(cids) = cluster_ids {
        if cids.len() != n {
            return Err(DcopfError::DimensionMismatch {
                context: "estimate_ols_inference (cluster_ids)",
                expected: n,
                actual: cids.len(),
            });
        }
    }
    for &yv in y {
        if !yv.is_finite() {
            return Err(DcopfError::NonFiniteValue {
                context: "estimate_ols_inference (y)",
                value: yv,
            });
        }
    }

    let dof = n - k;
    // Compute beta and (X^T X)^{-1} = R^{-1} R^{-T} directly from Householder QR without
    // squaring condition number kappa(X) into kappa(X^T X) = kappa(X)^2.
    let (beta, xtx_inv) = x_design.qr_solve_and_xtx_inv(y)?;
    let y_hat = x_design.matvec(&beta)?;

    let mut y_stats = WelfordStats::new();
    let mut rss_acc = NeumaierSum::new();
    let mut resid = Vec::with_capacity(n);
    for i in 0..n {
        y_stats.push(y[i])?;
        let e = y[i] - y_hat[i];
        rss_acc.add(e * e);
        resid.push(e);
    }
    let rss = rss_acc.total().max(0.0);
    let tss = if n >= 2 {
        y_stats.sample_variance()? * ((n - 1) as f64)
    } else {
        0.0
    };
    let sigma2 = rss / (dof as f64);

    let mut se_analytic = Vec::with_capacity(k);
    for j in 0..k {
        let v_jj = (sigma2 * xtx_inv.get(j, j)?).max(0.0);
        se_analytic.push(v_jj.sqrt());
    }

    // Precompute contiguous score matrix Xe = diag(resid) * X once for HC1, HAC, and CR1 meats.
    let x_raw = x_design.as_slice();
    let hc1_scale = (n as f64) / (dof as f64);
    let mut xe = vec![0.0f64; n * k];
    for (i, &ri) in resid.iter().enumerate() {
        let x_row = &x_raw[i * k..(i + 1) * k];
        let xe_row = &mut xe[i * k..(i + 1) * k];
        for j in 0..k {
            xe_row[j] = x_row[j] * ri;
        }
    }

    // Meat 1: HC1 Huber-White sum_i (x_i e_i)(x_i e_i)^T * (n / (n - k)).
    let mut meat_hc = vec![0.0; k * k];
    if k == 2 {
        let mut s00 = 0.0f64;
        let mut s01 = 0.0f64;
        let mut s11 = 0.0f64;
        let mut chunks = xe.chunks_exact(8);
        for c in &mut chunks {
            s00 += c[0] * c[0] + c[2] * c[2] + c[4] * c[4] + c[6] * c[6];
            s01 += c[0] * c[1] + c[2] * c[3] + c[4] * c[5] + c[6] * c[7];
            s11 += c[1] * c[1] + c[3] * c[3] + c[5] * c[5] + c[7] * c[7];
        }
        for pair in chunks.remainder().chunks_exact(2) {
            s00 += pair[0] * pair[0];
            s01 += pair[0] * pair[1];
            s11 += pair[1] * pair[1];
        }
        meat_hc[0] = hc1_scale * s00;
        meat_hc[1] = hc1_scale * s01;
        meat_hc[2] = hc1_scale * s01;
        meat_hc[3] = hc1_scale * s11;
    } else {
        for i in 0..n {
            let row = &xe[i * k..(i + 1) * k];
            for a in 0..k {
                let s_a = hc1_scale * row[a];
                for b in a..k {
                    meat_hc[a * k + b] += s_a * row[b];
                }
            }
        }
        for a in 0..k {
            for b in (a + 1)..k {
                meat_hc[b * k + a] = meat_hc[a * k + b];
            }
        }
    }
    let meat_hc_mat = DenseMatrix::from_row_major(k, k, meat_hc)?;
    let v_hc1 = xtx_inv.matmul(&meat_hc_mat)?.matmul(&xtx_inv)?;
    let mut se_hc1_sandwich = Vec::with_capacity(k);
    for j in 0..k {
        se_hc1_sandwich.push(v_hc1.get(j, j)?.max(0.0).sqrt());
    }

    // Meat 2: Newey-West Bartlett-kernel HAC (lags l = 1..=L) with n / (n - k) finite-sample factor.
    let max_lag = hac_max_lag.min(n - 1);
    let mut meat_hac = meat_hc_mat.as_slice().to_vec(); // starts at lag 0 (already scaled by n/(n-k))
    if k == 2 {
        let mut h00 = meat_hac[0];
        let mut h01 = meat_hac[1];
        let mut h11 = meat_hac[3];
        for lag in 1..=max_lag {
            let bartlett = 1.0 - (lag as f64) / ((max_lag + 1) as f64);
            let w = hc1_scale * bartlett;
            let mut g00 = 0.0f64;
            let mut g01_sym = 0.0f64;
            let mut g11 = 0.0f64;
            let mut t = lag;
            while t + 4 <= n {
                let cur = &xe[t * 2..t * 2 + 8];
                let prev = &xe[(t - lag) * 2..(t - lag) * 2 + 8];
                g00 += cur[0] * prev[0] + cur[2] * prev[2] + cur[4] * prev[4] + cur[6] * prev[6];
                g01_sym += (cur[0] * prev[1] + prev[0] * cur[1])
                    + (cur[2] * prev[3] + prev[2] * cur[3])
                    + (cur[4] * prev[5] + prev[4] * cur[5])
                    + (cur[6] * prev[7] + prev[6] * cur[7]);
                g11 += cur[1] * prev[1] + cur[3] * prev[3] + cur[5] * prev[5] + cur[7] * prev[7];
                t += 4;
            }
            while t < n {
                let c0 = xe[t * 2];
                let c1 = xe[t * 2 + 1];
                let p0 = xe[(t - lag) * 2];
                let p1 = xe[(t - lag) * 2 + 1];
                g00 += c0 * p0;
                g01_sym += c0 * p1 + p0 * c1;
                g11 += c1 * p1;
                t += 1;
            }
            h00 += w * (2.0 * g00);
            h01 += w * g01_sym;
            h11 += w * (2.0 * g11);
        }
        meat_hac[0] = h00;
        meat_hac[1] = h01;
        meat_hac[2] = h01;
        meat_hac[3] = h11;
    } else {
        for lag in 1..=max_lag {
            let bartlett = 1.0 - (lag as f64) / ((max_lag + 1) as f64);
            let weight_factor = hc1_scale * bartlett;
            for t in lag..n {
                let xt_cur = &xe[t * k..(t + 1) * k];
                let xt_lag = &xe[(t - lag) * k..(t - lag + 1) * k];
                for a in 0..k {
                    let ca = xt_cur[a];
                    let la = xt_lag[a];
                    for b in a..k {
                        meat_hac[a * k + b] += weight_factor * (ca * xt_lag[b] + la * xt_cur[b]);
                    }
                }
            }
        }
        for a in 0..k {
            for b in (a + 1)..k {
                meat_hac[b * k + a] = meat_hac[a * k + b];
            }
        }
    }
    let meat_hac_mat = DenseMatrix::from_row_major(k, k, meat_hac)?;
    let v_hac = xtx_inv.matmul(&meat_hac_mat)?.matmul(&xtx_inv)?;
    let mut se_newey_west_hac = Vec::with_capacity(k);
    for j in 0..k {
        se_newey_west_hac.push(v_hac.get(j, j)?.max(0.0).sqrt());
    }

    // Meat 3: Optional CR1 cluster-robust sandwich covariance (flat contiguous score arena).
    let mut num_clusters_opt = None;
    let mut v_cluster_opt: Option<DenseMatrix> = None;
    let se_cluster_cr1 = if let Some(cids) = cluster_ids {
        let mut cluster_idx_map: HashMap<usize, usize> = HashMap::new();
        let mut cluster_scores: Vec<f64> = Vec::new();
        for (i, &cid) in cids.iter().enumerate() {
            let g_id = match cluster_idx_map.get(&cid) {
                Some(&idx) => idx,
                None => {
                    let idx = cluster_idx_map.len();
                    cluster_idx_map.insert(cid, idx);
                    cluster_scores.resize((idx + 1) * k, 0.0);
                    idx
                }
            };
            let row = &xe[i * k..(i + 1) * k];
            let dst = &mut cluster_scores[g_id * k..(g_id + 1) * k];
            for j in 0..k {
                dst[j] += row[j];
            }
        }
        let g_clust = cluster_idx_map.len();
        if g_clust < 2 {
            return Err(DcopfError::InsufficientSampleSize {
                statistic: "cluster_cr1_se (clusters)",
                required: 2,
                actual: g_clust,
            });
        }
        num_clusters_opt = Some(g_clust);
        let cr1_scale =
            ((g_clust as f64) / ((g_clust - 1) as f64)) * (((n - 1) as f64) / (dof as f64));
        let mut meat_cl = vec![0.0; k * k];
        for g_id in 0..g_clust {
            let score = &cluster_scores[g_id * k..(g_id + 1) * k];
            for a in 0..k {
                let w_sa = cr1_scale * score[a];
                for b in a..k {
                    meat_cl[a * k + b] += w_sa * score[b];
                }
            }
        }
        for a in 0..k {
            for b in (a + 1)..k {
                meat_cl[b * k + a] = meat_cl[a * k + b];
            }
        }
        let meat_cl_mat = DenseMatrix::from_row_major(k, k, meat_cl)?;
        let v_cl = xtx_inv.matmul(&meat_cl_mat)?.matmul(&xtx_inv)?;
        let mut se_cl = Vec::with_capacity(k);
        for j in 0..k {
            se_cl.push(v_cl.get(j, j)?.max(0.0).sqrt());
        }
        v_cluster_opt = Some(v_cl);
        Some(se_cl)
    } else {
        None
    };

    // Primary inference SEs and t-test DOF: CR1 (G - 1 DOF) when clustered, else HC1 (n - k DOF).
    let (active_se, t_dof, active_cov) = match (&se_cluster_cr1, num_clusters_opt, &v_cluster_opt) {
        (Some(se_cl), Some(g_cl), Some(v_cl)) => (se_cl.as_slice(), (g_cl - 1) as f64, v_cl),
        _ => (se_hc1_sandwich.as_slice(), dof as f64, &v_hc1),
    };

    let mut t_stats = Vec::with_capacity(k);
    let mut p_values = Vec::with_capacity(k);
    for j in 0..k {
        let se = active_se[j];
        if se > 0.0 {
            let t = beta[j] / se;
            t_stats.push(t);
            p_values.push(student_t_two_sided_pvalue(t, t_dof)?);
        } else {
            t_stats.push(0.0);
            p_values.push(1.0);
        }
    }

    let r_squared = if tss > 0.0 {
        (1.0 - rss / tss).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let adj_r_squared = if tss > 0.0 {
        1.0 - (((n - 1) as f64) / (dof as f64)) * (1.0 - r_squared)
    } else {
        1.0
    };

    // Joint F-test and robust Wald chi^2 test on slope parameters (indices 1..k if k > 1, else 0..1).
    let slope_start = usize::from(k > 1);
    let q_slopes = k - slope_start;
    let f_stat = if tss > rss && sigma2 > 0.0 && q_slopes > 0 {
        ((tss - rss) / (q_slopes as f64)) / sigma2
    } else {
        0.0
    };
    let f_p_value = f_sf(f_stat, q_slopes as f64, dof as f64)?;

    let mut sub_cov_data = vec![0.0; q_slopes * q_slopes];
    let mut sub_beta = Vec::with_capacity(q_slopes);
    for a in 0..q_slopes {
        sub_beta.push(beta[slope_start + a]);
        for b in 0..q_slopes {
            sub_cov_data[a * q_slopes + b] = active_cov.get(slope_start + a, slope_start + b)?;
        }
    }
    let sub_cov = DenseMatrix::from_row_major(q_slopes, q_slopes, sub_cov_data)?;
    let wald_chi2_stat = match sub_cov.solve_lu(&sub_beta) {
        Ok(v_inv_b) => {
            let mut dot = NeumaierSum::new();
            for (&bi, &vi) in sub_beta.iter().zip(v_inv_b.iter()) {
                dot.add(bi * vi);
            }
            dot.total().max(0.0)
        }
        Err(_) => 0.0,
    };
    let wald_chi2_p_value = chi2_sf(wald_chi2_stat, q_slopes as f64)?;

    Ok(OlsInferenceReport {
        num_obs: n,
        num_params: k,
        residual_dof: dof,
        num_clusters: num_clusters_opt,
        coefficients: beta,
        se_analytic,
        se_hc1_sandwich,
        se_newey_west_hac,
        se_cluster_cr1,
        t_stats,
        p_values,
        r_squared,
        adj_r_squared,
        f_stat,
        f_p_value,
        wald_chi2_stat,
        wald_chi2_p_value,
    })
}

/// Convenience econometric diagnostic regressing hourly system LMP on `[1, Load_t]`
/// across an [`AnnualDispatchResult`] and [`HourlyProfile`], clustered by 24-hour calendar day.
pub fn analyze_annual_price_load_econometrics(
    result: &AnnualDispatchResult,
    profile: &HourlyProfile,
) -> Result<OlsInferenceReport> {
    let h = result.num_hours;
    if h < 3 {
        return Err(DcopfError::InsufficientSampleSize {
            statistic: "analyze_annual_price_load_econometrics",
            required: 3,
            actual: h,
        });
    }
    let mut x_data = Vec::with_capacity(h * 2);
    let mut day_clusters = Vec::with_capacity(h);
    for t in 0..h {
        let load_t = sum_unrolled4(&profile.nodal_demand_mw[t]);
        x_data.push(1.0);
        x_data.push(load_t);
        day_clusters.push(t / 24);
    }
    let x_mat = DenseMatrix::from_row_major(h, 2, x_data)?;
    let use_clusters = (h / 24) >= 2;
    estimate_ols_inference(
        &x_mat,
        &result.hourly_system_lmp,
        if use_clusters {
            Some(&day_clusters)
        } else {
            None
        },
        24,
    )
}

/// Result of a deterministic two-sample randomization / permutation test on difference in means.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PermutationTestResult {
    /// Observed difference in sample means $\bar{x}_A - \bar{x}_B$.
    pub observed_diff: f64,
    /// Empirical standard error of the permutation null distribution ($B - 1$ DOF).
    pub permutation_se: f64,
    /// Standardized $z$-score relative to permutation null SD.
    pub z_stat: f64,
    /// Exact finite-sample Phipson-Smyth two-sided permutation $p$-value $\frac{1 + \#\{|\Delta_b| \ge |\Delta_{\text{obs}}|\}}{1 + B}$.
    pub p_value: f64,
    /// Number of Monte Carlo permutations executed $B$.
    pub num_permutations: usize,
}

/// Executes a deterministic two-sample permutation test for $H_0$: identical price/cost distributions
/// between `sample_a` and `sample_b` using [`Xoshiro256PlusPlus`].
pub fn permutation_test_two_sample(
    sample_a: &[f64],
    sample_b: &[f64],
    num_permutations: usize,
    seed: u64,
) -> Result<PermutationTestResult> {
    let na = sample_a.len();
    let nb = sample_b.len();
    if na == 0 || nb == 0 {
        return Err(DcopfError::InsufficientSampleSize {
            statistic: "permutation_test_two_sample",
            required: 1,
            actual: na.min(nb),
        });
    }
    if num_permutations < 2 {
        return Err(DcopfError::InvalidParameter {
            name: "num_permutations",
            detail: format!("require num_permutations >= 2, got {num_permutations}"),
        });
    }

    let mut pooled = Vec::with_capacity(na + nb);
    let mut sum_a = NeumaierSum::new();
    let mut total_sum = NeumaierSum::new();
    for &v in sample_a {
        if !v.is_finite() {
            return Err(DcopfError::NonFiniteValue {
                context: "permutation_test_two_sample (sample_a)",
                value: v,
            });
        }
        sum_a.add(v);
        total_sum.add(v);
        pooled.push(v);
    }
    for &v in sample_b {
        if !v.is_finite() {
            return Err(DcopfError::NonFiniteValue {
                context: "permutation_test_two_sample (sample_b)",
                value: v,
            });
        }
        total_sum.add(v);
        pooled.push(v);
    }

    let tot = total_sum.total();
    let mean_a = sum_a.total() / (na as f64);
    let mean_b = (tot - sum_a.total()) / (nb as f64);
    let obs_diff = mean_a - mean_b;
    let abs_obs = obs_diff.abs();

    const BATCH: usize = 64;
    let num_batches = num_permutations.div_ceil(BATCH);
    let avail = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let workers = if num_permutations >= 256 && avail > 1 {
        avail.min(num_batches)
    } else {
        1
    };

    let inv_na = 1.0 / (na as f64);
    let inv_nb = 1.0 / (nb as f64);

    let run_perm_batch = |batch_id: usize, work: &mut [f64], diffs_out: &mut Vec<f64>| -> usize {
        let start = batch_id * BATCH;
        let end = (start + BATCH).min(num_permutations);
        let bseed = seed.wrapping_add((batch_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(bseed);
        work.copy_from_slice(&pooled);
        let mut local_extreme = 0usize;
        for _ in start..end {
            rng.shuffle(work);
            let sa = sum_unrolled4(&work[..na]);
            let diff = sa * inv_na - (tot - sa) * inv_nb;
            if diff.abs() + 1e-15 >= abs_obs {
                local_extreme += 1;
            }
            diffs_out.push(diff);
        }
        local_extreme
    };

    let mut extreme_count = 0usize;
    let mut all_diffs = Vec::with_capacity(num_permutations);

    if workers <= 1 {
        let mut work = pooled.clone();
        for batch_id in 0..num_batches {
            extreme_count += run_perm_batch(batch_id, &mut work, &mut all_diffs);
        }
    } else {
        let batches_per_worker = num_batches.div_ceil(workers);
        let pooled_ref = &pooled;
        let mut chunk_res: Vec<Result<(usize, Vec<f64>)>> = Vec::with_capacity(workers);
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for tid in 0..workers {
                let b_start = tid * batches_per_worker;
                if b_start >= num_batches {
                    break;
                }
                let b_end = (b_start + batches_per_worker).min(num_batches);
                handles.push(scope.spawn(move || -> Result<(usize, Vec<f64>)> {
                    let mut work = pooled_ref.to_vec();
                    let mut local_diffs = Vec::with_capacity((b_end - b_start) * BATCH);
                    let mut local_ext = 0usize;
                    for batch_id in b_start..b_end {
                        local_ext += run_perm_batch(batch_id, &mut work, &mut local_diffs);
                    }
                    Ok((local_ext, local_diffs))
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => chunk_res.push(res),
                    Err(_) => chunk_res.push(Err(DcopfError::NumericalFailure {
                        context: "permutation_test_two_sample worker panicked",
                        residual: f64::NAN,
                    })),
                }
            }
        });
        for chunk in chunk_res {
            let (ext, diffs) = chunk?;
            extreme_count += ext;
            all_diffs.extend(diffs);
        }
    }

    let mut null_stats = WelfordStats::new();
    for &diff in &all_diffs {
        null_stats.push(diff)?;
    }

    let perm_se = null_stats.sample_std_dev()?;
    let z_stat = if perm_se > 0.0 {
        obs_diff / perm_se
    } else {
        0.0
    };
    let p_value = ((extreme_count + 1) as f64) / ((num_permutations + 1) as f64);

    Ok(PermutationTestResult {
        observed_diff: obs_diff,
        permutation_se: perm_se,
        z_stat,
        p_value,
        num_permutations,
    })
}
