//! Zero-dependency production CLI for `dcopf-rs`.
//!
//! Supports:
//! - `estimate --input <csv> --output <json> [--threads N]`
//! - `parity --input <csv> --output <json>`
//! - `bench --input <csv> --runs <R> --threads <N> --output <json>`
//! - `demo [--threads N]`
//! - Plus domain shortcuts: `ptdf`, `solve`, `annual`, `version`, `help`.

#![forbid(unsafe_code)]

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use dcopf_core::{
    analyze_annual_price_load_econometrics, apply_eia_calibration, calibrate_eia_fleet,
    estimate_ols_inference, ieee14, ieee30, load_eia860_csv, load_eia923_csv, load_standard_grid,
    run_annual_dispatch, solve_dcopf, synthetic_grid_300, verify_merchandising_surplus,
    AnnualDispatchConfig, BootstrapConfig, ContingencySpec, CsvTable, DcOpfFormulation,
    DcOpfSolution, DenseMatrix, EiaCalibratedUnit, EiaFleetSummary, FuelPriceAssumption,
    HourlyProfile, JsonValue, LodfConfig, LodfMatrix, LpMethod, OlsInferenceReport, PowerGrid,
    PtdfConfig, PtdfMatrix, ScDcOpfConfig, StandardGrid, SusceptanceConfig, SusceptanceModel,
    SyntheticGridConfig,
};

#[derive(Debug, Clone)]
enum Command {
    Help,
    Version,
    Estimate {
        input: Option<PathBuf>,
        eia923: Option<PathBuf>,
        output: Option<PathBuf>,
        grid: Option<StandardGrid>,
        hours: Option<usize>,
        threads: Option<usize>,
        n1: bool,
        seed: u64,
    },
    Parity {
        input: Option<PathBuf>,
        eia923: Option<PathBuf>,
        output: Option<PathBuf>,
        grid: Option<StandardGrid>,
    },
    Bench {
        input: Option<PathBuf>,
        eia923: Option<PathBuf>,
        output: Option<PathBuf>,
        grid: Option<StandardGrid>,
        hours: Option<usize>,
        runs: usize,
        threads: Option<usize>,
        n1: bool,
        seed: u64,
    },
    ScaleBench {
        input: Option<PathBuf>,
        eia923: Option<PathBuf>,
        output: Option<PathBuf>,
        grid: Option<StandardGrid>,
        hours: Option<usize>,
        runs: usize,
        thread_list: Vec<usize>,
        n1: bool,
        seed: u64,
    },
    Demo {
        threads: Option<usize>,
    },
    Ptdf {
        grid: StandardGrid,
        compute_lodf: bool,
        matrices: bool,
        json: bool,
    },
    Solve {
        grid: StandardGrid,
        n1: bool,
        method: LpMethod,
        formulation: DcOpfFormulation,
        json: bool,
    },
    Annual {
        grid: StandardGrid,
        hours: usize,
        threads: Option<usize>,
        n1: bool,
        seed: u64,
        json: bool,
    },
}

fn print_usage() {
    println!(
        "dcopf {} — Pure-Rust Sparse PTDF/LODF, SC-DCOPF & LMP Decomposition\n\n\
         USAGE:\n\
           dcopf <COMMAND> [OPTIONS]\n\n\
         COMMANDS:\n\
           estimate     Run main DC-OPF / EIA / annual dispatch / econometric estimator on CSV data\n\
           parity       Run exact IEEE 14/30 + optional CSV parity verification suite\n\
           bench        Run cold + warm end-to-end timing benchmark and report median ms\n\
           scale-bench  Run multi-threaded scaling benchmark (default 1,2,4,8 threads) and record speedups\n\
           demo         Run self-contained synthetic IEEE 14/30/300 + 8,760h demonstration\n\
           ptdf         Compute exact sparse PTDF (and optional N-1 LODF) matrices\n\
           solve        Solve single-period DC-OPF or N-1 Security-Constrained DC-OPF\n\
           annual       Run parallel multi-hour (default 8,760h) annual grid dispatch\n\
           version      Print version information\n\
           help         Show this help message\n\n\
         OPTIONS:\n\
           --input <PATH>                                Input CSV dataset path\n\
           --eia923 <PATH>                               Optional paired EIA Form 923 CSV\n\
           --output <PATH>                               Write machine-readable JSON to file\n\
           --grid <ieee14|ieee30|ieee118|synthetic300>   Standard network\n\
           --n1                                          Enforce N-1 contingency security\n\
           --lodf                                        Also compute N-1 LODF (ptdf)\n\
           --matrices                                    Include full PTDF/LODF matrices in JSON (ptdf)\n\
           --method <auto|simplex|ipm>                   LP solver method (default: auto)\n\
           --formulation <ptdf|angle>                    DC-OPF formulation (default: ptdf)\n\
           --hours <N>                                   Horizon hours (annual/estimate/bench/scale-bench)\n\
           --runs <R>                                    Warm benchmark runs (default: 3)\n\
           --threads <P>                                 Worker thread count (default: auto)\n\
           --thread-list <T1,T2,...>                     Thread counts for scale-bench (default: 1,2,4,8)\n\
           --seed <U64>                                  Deterministic PRNG seed (default: 2026)\n\
           --json                                        Emit compact JSON output",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_method(value: &str) -> Result<LpMethod, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(LpMethod::Auto),
        "simplex" | "revised-simplex" => Ok(LpMethod::RevisedSimplex),
        "ipm" | "interior-point" => Ok(LpMethod::InteriorPoint),
        other => Err(format!(
            "unknown --method '{other}'; expected auto, simplex, or ipm"
        )),
    }
}

fn parse_formulation(value: &str) -> Result<DcOpfFormulation, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "ptdf" | "compact" => Ok(DcOpfFormulation::PtdfBased),
        "angle" | "bus-angle" => Ok(DcOpfFormulation::AngleBased),
        other => Err(format!(
            "unknown --formulation '{other}'; expected ptdf or angle"
        )),
    }
}

fn parse_args(args: &[String]) -> Result<Command, String> {
    if args.len() <= 1 {
        return Ok(Command::Help);
    }
    let sub = args[1].as_str();
    match sub {
        "help" | "-h" | "--help" => return Ok(Command::Help),
        "version" | "-V" | "--version" => return Ok(Command::Version),
        "estimate" | "parity" | "bench" | "scale-bench" | "demo" | "ptdf" | "solve" | "annual" => {}
        other => return Err(format!("unknown command '{other}' (run `dcopf help`)")),
    }

    let mut input: Option<PathBuf> = None;
    let mut eia923: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut grid: Option<StandardGrid> = None;
    let mut n1 = false;
    let mut compute_lodf = false;
    let mut matrices = false;
    let mut method = LpMethod::Auto;
    let mut formulation = DcOpfFormulation::PtdfBased;
    let mut hours: Option<usize> = None;
    let mut runs: usize = 3;
    let mut threads: Option<usize> = None;
    let mut thread_list: Vec<usize> = vec![1, 2, 4, 8];
    let mut seed: u64 = 2026;
    let mut json = false;

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--input requires a file path"))?;
                input = Some(PathBuf::from(val));
                i += 2;
            }
            "--eia923" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--eia923 requires a file path"))?;
                eia923 = Some(PathBuf::from(val));
                i += 2;
            }
            "--output" | "-o" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--output requires a file path"))?;
                output = Some(PathBuf::from(val));
                i += 2;
            }
            "--grid" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--grid requires a value"))?;
                grid = Some(StandardGrid::parse(val).map_err(|e| e.to_string())?);
                i += 2;
            }
            "--method" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--method requires a value"))?;
                method = parse_method(val)?;
                i += 2;
            }
            "--formulation" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--formulation requires a value"))?;
                formulation = parse_formulation(val)?;
                i += 2;
            }
            "--hours" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--hours requires a value"))?;
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --hours integer '{val}'"))?;
                if parsed == 0 {
                    return Err(String::from("--hours must be >= 1"));
                }
                hours = Some(parsed);
                i += 2;
            }
            "--runs" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--runs requires a value"))?;
                runs = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --runs integer '{val}'"))?;
                if runs == 0 {
                    return Err(String::from("--runs must be >= 1"));
                }
                i += 2;
            }
            "--threads" | "-t" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--threads requires a value"))?;
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads integer '{val}'"))?;
                if parsed == 0 {
                    return Err(String::from("--threads must be >= 1"));
                }
                threads = Some(parsed);
                i += 2;
            }
            "--thread-list" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--thread-list requires a comma-separated list"))?;
                let mut parsed = Vec::new();
                for part in val.split(',') {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let t = trimmed.parse::<usize>().map_err(|_| {
                        format!("invalid thread count '{trimmed}' in --thread-list")
                    })?;
                    if t == 0 {
                        return Err(String::from("--thread-list entries must be >= 1"));
                    }
                    parsed.push(t);
                }
                if parsed.is_empty() {
                    return Err(String::from(
                        "--thread-list must contain at least one thread count",
                    ));
                }
                thread_list = parsed;
                i += 2;
            }
            "--seed" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| String::from("--seed requires a value"))?;
                seed = val
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed integer '{val}'"))?;
                i += 2;
            }
            "--n1" => {
                n1 = true;
                i += 1;
            }
            "--lodf" => {
                compute_lodf = true;
                i += 1;
            }
            "--matrices" => {
                matrices = true;
                i += 1;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            flag => return Err(format!("unrecognized option '{flag}'")),
        }
    }

    Ok(match sub {
        "estimate" => Command::Estimate {
            input,
            eia923,
            output,
            grid,
            hours,
            threads,
            n1,
            seed,
        },
        "parity" => Command::Parity {
            input,
            eia923,
            output,
            grid,
        },
        "bench" => Command::Bench {
            input,
            eia923,
            output,
            grid,
            hours,
            runs,
            threads,
            n1,
            seed,
        },
        "scale-bench" => Command::ScaleBench {
            input,
            eia923,
            output,
            grid,
            hours,
            runs,
            thread_list,
            n1,
            seed,
        },
        "demo" => Command::Demo { threads },
        "ptdf" => Command::Ptdf {
            grid: grid.unwrap_or(StandardGrid::Ieee14),
            compute_lodf,
            matrices,
            json,
        },
        "solve" => Command::Solve {
            grid: grid.unwrap_or(StandardGrid::Ieee14),
            n1,
            method,
            formulation,
            json,
        },
        "annual" => Command::Annual {
            grid: grid.unwrap_or(StandardGrid::Ieee14),
            hours: hours.unwrap_or(8_760),
            threads,
            n1,
            seed,
            json,
        },
        _ => Command::Help,
    })
}

fn write_json_output(value: &JsonValue, output: Option<&Path>) -> Result<(), String> {
    let pretty = value.to_json_pretty();
    if let Some(path) = output {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
            }
        }
        fs::write(path, format!("{pretty}\n"))
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    }
    println!("{pretty}");
    Ok(())
}

fn json_num_array(vals: &[f64]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|&v| JsonValue::Number(v)).collect())
}

fn ols_to_json(ols: &OlsInferenceReport) -> JsonValue {
    let mut fields = vec![
        (
            String::from("num_obs"),
            JsonValue::Number(ols.num_obs as f64),
        ),
        (
            String::from("num_params"),
            JsonValue::Number(ols.num_params as f64),
        ),
        (
            String::from("residual_dof"),
            JsonValue::Number(ols.residual_dof as f64),
        ),
        (
            String::from("coefficients"),
            json_num_array(&ols.coefficients),
        ),
        (
            String::from("se_analytic"),
            json_num_array(&ols.se_analytic),
        ),
        (
            String::from("se_hc1_sandwich"),
            json_num_array(&ols.se_hc1_sandwich),
        ),
        (
            String::from("se_newey_west_hac"),
            json_num_array(&ols.se_newey_west_hac),
        ),
        (String::from("t_stats"), json_num_array(&ols.t_stats)),
        (String::from("p_values"), json_num_array(&ols.p_values)),
        (String::from("r_squared"), JsonValue::Number(ols.r_squared)),
        (
            String::from("adj_r_squared"),
            JsonValue::Number(ols.adj_r_squared),
        ),
        (String::from("f_stat"), JsonValue::Number(ols.f_stat)),
        (String::from("f_p_value"), JsonValue::Number(ols.f_p_value)),
        (
            String::from("wald_chi2_stat"),
            JsonValue::Number(ols.wald_chi2_stat),
        ),
        (
            String::from("wald_chi2_p_value"),
            JsonValue::Number(ols.wald_chi2_p_value),
        ),
    ];
    if let Some(ref cr1) = ols.se_cluster_cr1 {
        fields.push((String::from("se_cluster_cr1"), json_num_array(cr1)));
    }
    if let Some(g) = ols.num_clusters {
        fields.push((String::from("num_clusters"), JsonValue::Number(g as f64)));
    }
    JsonValue::Object(fields)
}

fn dcopf_to_json(sol: &DcOpfSolution, include_vectors: bool) -> JsonValue {
    let mut fields = vec![
        (
            String::from("total_cost"),
            JsonValue::Number(sol.total_cost),
        ),
        (
            String::from("system_energy_price"),
            JsonValue::Number(sol.lmp.system_energy_price),
        ),
        (
            String::from("load_weighted_lmp"),
            JsonValue::Number(sol.lmp.load_weighted_lmp),
        ),
        (String::from("min_lmp"), JsonValue::Number(sol.lmp.min_lmp)),
        (String::from("max_lmp"), JsonValue::Number(sol.lmp.max_lmp)),
        (
            String::from("total_load_payment"),
            JsonValue::Number(sol.lmp.settlement.total_load_payment),
        ),
        (
            String::from("total_generator_revenue"),
            JsonValue::Number(sol.lmp.settlement.total_generator_revenue),
        ),
        (
            String::from("producer_surplus"),
            JsonValue::Number(sol.lmp.settlement.producer_surplus),
        ),
        (
            String::from("congestion_rent"),
            JsonValue::Number(sol.lmp.settlement.merchandising_surplus_settlement),
        ),
        (
            String::from("merchandising_surplus_shadow"),
            JsonValue::Number(sol.lmp.settlement.merchandising_surplus_shadow),
        ),
        (
            String::from("merchandising_surplus_error"),
            JsonValue::Number(sol.audit.merchandising_surplus_error),
        ),
        (
            String::from("power_balance_error_mw"),
            JsonValue::Number(sol.audit.power_balance_error_mw),
        ),
        (
            String::from("max_base_flow_violation_mw"),
            JsonValue::Number(sol.audit.max_base_flow_violation_mw),
        ),
        (
            String::from("max_n1_flow_violation_mw"),
            JsonValue::Number(sol.audit.max_n1_flow_violation_mw),
        ),
        (
            String::from("binding_constraints_count"),
            JsonValue::Number(sol.binding_constraints.len() as f64),
        ),
        (
            String::from("cut_rounds"),
            JsonValue::Number(sol.cut_rounds as f64),
        ),
        (
            String::from("lp_iterations"),
            JsonValue::Number(sol.total_lp_iterations as f64),
        ),
    ];
    if include_vectors {
        let lmps: Vec<f64> = sol.lmp.bus_lmps.iter().map(|b| b.total).collect();
        let cong: Vec<f64> = sol.lmp.bus_lmps.iter().map(|b| b.congestion).collect();
        fields.push((
            String::from("dispatch_mw"),
            json_num_array(&sol.dispatch_mw),
        ));
        fields.push((
            String::from("branch_flows_mw"),
            json_num_array(&sol.branch_flows_mw),
        ));
        fields.push((String::from("nodal_lmps"), json_num_array(&lmps)));
        fields.push((String::from("nodal_congestion"), json_num_array(&cong)));
    }
    JsonValue::Object(fields)
}

/// Detected CSV schema for automatic dispatch in `estimate`, `parity`, and `bench`.
enum LoadedDataset {
    EiaCalibratedFleet {
        source: String,
        summary: EiaFleetSummary,
        grid: PowerGrid,
    },
    HourlyLoadProfile {
        source: String,
        grid: PowerGrid,
        profile: HourlyProfile,
    },
    NodalDemandOverride {
        source: String,
        grid: PowerGrid,
    },
    TabularOls {
        source: String,
        target_name: String,
        feature_names: Vec<String>,
        x: DenseMatrix,
        y: Vec<f64>,
    },
}

fn peek_first_two_lines(path: &Path) -> Result<(String, String), String> {
    let f = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut reader = BufReader::new(f);
    let mut l1 = String::new();
    let mut l2 = String::new();
    let _ = reader
        .read_line(&mut l1)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let _ = reader
        .read_line(&mut l2)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    Ok((l1, l2))
}

fn find_header_ci(headers: &[String], candidates: &[&str]) -> Option<usize> {
    for cand in candidates {
        let target = cand.to_ascii_lowercase();
        if let Some(pos) = headers
            .iter()
            .position(|h| h.trim().to_ascii_lowercase() == target)
        {
            return Some(pos);
        }
    }
    None
}

fn parse_cell_f64(row: &[String], idx: usize) -> Option<f64> {
    let raw = row.get(idx)?.trim();
    if raw.is_empty() {
        return None;
    }
    let v = if raw.contains(',') {
        raw.replace(',', "").parse::<f64>().ok()?
    } else {
        raw.parse::<f64>().ok()?
    };
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

/// Exact powers of 10 representable without rounding error in IEEE-754 `f64` (Clinger, 1990).
const POW10_EXACT: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Fast, exact (correctly rounded to 0.5 ulp) ASCII decimal parser for unquoted CSV floats.
/// Falls back to `std::str::parse::<f64>` whenever input has exponents or >15 significant digits.
#[inline]
fn parse_ascii_f64_exact(raw: &[u8]) -> Option<f64> {
    let mut s = 0usize;
    let mut e = raw.len();
    while s < e && raw[s].is_ascii_whitespace() {
        s += 1;
    }
    while e > s && raw[e - 1].is_ascii_whitespace() {
        e -= 1;
    }
    if s >= e {
        return None;
    }
    let tok = &raw[s..e];
    let mut neg = false;
    let mut idx = 0usize;
    if tok[0] == b'-' {
        neg = true;
        idx = 1;
    } else if tok[0] == b'+' {
        idx = 1;
    }
    if idx >= tok.len() {
        return None;
    }

    let mut mant: u64 = 0;
    let mut digits = 0usize;
    let mut frac_digits = 0usize;
    let mut seen_dot = false;
    let mut fallback = false;
    while idx < tok.len() {
        let b = tok[idx];
        if b.is_ascii_digit() {
            if digits >= 15 {
                fallback = true;
                break;
            }
            mant = mant * 10 + u64::from(b - b'0');
            if mant > 0 {
                digits += 1;
            }
            if seen_dot {
                frac_digits += 1;
            }
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            fallback = true;
            break;
        }
        idx += 1;
    }

    if !fallback && frac_digits <= 22 {
        let mag = if frac_digits == 0 {
            mant as f64
        } else {
            (mant as f64) / POW10_EXACT[frac_digits]
        };
        let val = if neg { -mag } else { mag };
        return val.is_finite().then_some(val);
    }

    std::str::from_utf8(tok)
        .ok()?
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

/// Zero-allocation parallel byte-slice fast path for unquoted numeric hourly load profile CSVs
/// (`scale.csv`, `parity.csv`), eliminating full-file UTF-8 pre-scans and line-pointer arrays.
fn try_load_hourly_csv_fast(
    path: &Path,
    grid_override: Option<StandardGrid>,
    threads: usize,
) -> Result<Option<LoadedDataset>, String> {
    let raw = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let bytes = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&raw);
    let Some(nl_pos) = bytes.iter().position(|&b| b == b'\n') else {
        return Ok(None);
    };
    let header_bytes = &bytes[..nl_pos];
    if header_bytes.contains(&b'"') {
        return Ok(None);
    }
    let Ok(header_line) = std::str::from_utf8(header_bytes) else {
        return Ok(None);
    };
    if header_line.trim().is_empty() || header_line.contains("Plant Code") {
        return Ok(None);
    }
    let headers: Vec<String> = header_line
        .trim_end_matches('\r')
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();

    // Bail out to full parser if this looks like an EIA generator fleet CSV.
    let has_eia_cols = find_header_ci(
        &headers,
        &[
            "marginal_cost_per_mwh",
            "marginal_cost",
            "mc_per_mwh",
            "mc",
            "srmc",
            "cost_per_mwh",
            "c1",
            "heat_rate_mmbtu_per_mwh",
            "heat_rate",
            "empirical_heat_rate",
        ],
    )
    .is_some()
        && find_header_ci(
            &headers,
            &[
                "capacity_mw",
                "summer_mw",
                "nameplate_mw",
                "p_max_mw",
                "pmax_mw",
                "pmax",
            ],
        )
        .is_some();
    if has_eia_cols {
        return Ok(None);
    }

    let hour_col = find_header_ci(&headers, &["hour", "period", "t", "timestamp"]);
    let load_scale_col = find_header_ci(
        &headers,
        &["load_scale", "demand_scale", "load_mult", "multiplier"],
    );
    let total_load_col = find_header_ci(
        &headers,
        &["total_load_mw", "system_load_mw", "load_mw", "demand_mw"],
    );
    let bus_cols: Vec<usize> = headers
        .iter()
        .enumerate()
        .filter_map(|(idx, h)| {
            let lo = h.to_ascii_lowercase();
            if lo.starts_with("bus_") || lo.starts_with("pd_") {
                Some(idx)
            } else {
                None
            }
        })
        .collect();

    if bus_cols.is_empty()
        && !(hour_col.is_some() && (load_scale_col.is_some() || total_load_col.is_some()))
    {
        return Ok(None);
    }

    let body = &bytes[nl_pos + 1..];
    if body.is_empty() {
        return Err(format!(
            "CSV file {} contains zero data rows",
            path.display()
        ));
    }

    let inferred_grid = grid_override.unwrap_or(match bus_cols.len() {
        30 => StandardGrid::Ieee30,
        118 => StandardGrid::Ieee118,
        300 => StandardGrid::Synthetic300,
        _ => StandardGrid::Ieee14,
    });
    let grid = load_standard_grid(inferred_grid).map_err(|e| e.to_string())?;
    let n = grid.buses.len();
    let active_gens: Vec<_> = grid.generators.iter().filter(|g| g.in_service).collect();
    let g_count = active_gens.len();
    let base_pd: Vec<f64> = grid.buses.iter().map(|b| b.pd_mw).collect();
    let base_tot: f64 = base_pd.iter().sum();

    let solar_col = find_header_ci(&headers, &["solar_cf", "pv_cf", "solar_avail"]);
    let wind_col = find_header_ci(&headers, &["wind_cf", "wind_avail"]);
    let gen_kind: Vec<u8> = active_gens
        .iter()
        .map(|gen| {
            let ft = gen.fuel_type.to_ascii_uppercase();
            if ft.contains("SUN") || ft.contains("SOLAR") || ft.contains("PV") {
                1u8
            } else if ft.contains("WND") || ft.contains("WIND") {
                2u8
            } else {
                0u8
            }
        })
        .collect();

    let use_bus_cols = bus_cols.len() == n;
    let contiguous_bus_start = if use_bus_cols
        && bus_cols
            .iter()
            .enumerate()
            .all(|(i, &c)| c == bus_cols[0] + i)
    {
        Some(bus_cols[0])
    } else {
        None
    };
    let ncols = headers.len();
    let mut bus_col_map: Vec<Option<usize>> = vec![None; ncols];
    if use_bus_cols {
        for (bus_i, &col_i) in bus_cols.iter().enumerate() {
            if col_i < ncols {
                bus_col_map[col_i] = Some(bus_i);
            }
        }
    }

    type ParsedProfileChunk = (Vec<Vec<f64>>, Vec<Vec<f64>>);
    let parse_byte_chunk = |chunk: &[u8]| -> Option<ParsedProfileChunk> {
        if chunk.contains(&b'"') {
            return None;
        }
        let est = chunk.len() / 160 + 4;
        let mut dems = Vec::with_capacity(est);
        let mut avs = Vec::with_capacity(est);
        let mut pos = 0usize;
        let len = chunk.len();
        while pos < len {
            let line_end = chunk[pos..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(len, |off| pos + off);
            let mut line = &chunk[pos..line_end];
            pos = (line_end + 1).min(len);
            if line.last() == Some(&b'\r') {
                line = &line[..line.len() - 1];
            }
            if line.iter().all(|b| b.is_ascii_whitespace()) {
                continue;
            }

            let mut s_cf = 1.0f64;
            let mut w_cf = 1.0f64;
            let mut load_scale = 1.0f64;
            let mut total_load = base_tot;
            let mut pd_hour = if use_bus_cols {
                vec![0.0; n]
            } else {
                Vec::new()
            };

            let mut col_idx = 0usize;
            let mut f_start = 0usize;
            let l_len = line.len();
            loop {
                let rel_comma = line[f_start..].iter().position(|&b| b == b',');
                let f_end = rel_comma.map_or(l_len, |off| f_start + off);
                let field = &line[f_start..f_end];

                if let Some(bs) = contiguous_bus_start {
                    if col_idx >= bs && col_idx < bs + n {
                        pd_hour[col_idx - bs] = parse_ascii_f64_exact(field).unwrap_or(0.0);
                    } else if solar_col == Some(col_idx) {
                        s_cf = parse_ascii_f64_exact(field).unwrap_or(1.0).clamp(0.0, 1.0);
                    } else if wind_col == Some(col_idx) {
                        w_cf = parse_ascii_f64_exact(field).unwrap_or(1.0).clamp(0.0, 1.0);
                    }
                } else {
                    let is_bus = use_bus_cols && col_idx < ncols && bus_col_map[col_idx].is_some();
                    let is_solar = solar_col == Some(col_idx);
                    let is_wind = wind_col == Some(col_idx);
                    let is_ls = !use_bus_cols && load_scale_col == Some(col_idx);
                    let is_tl = !use_bus_cols
                        && load_scale_col.is_none()
                        && total_load_col == Some(col_idx);
                    if is_bus || is_solar || is_wind || is_ls || is_tl {
                        let val = parse_ascii_f64_exact(field);
                        if is_bus {
                            if let Some(bus_i) = bus_col_map[col_idx] {
                                pd_hour[bus_i] = val.unwrap_or(0.0);
                            }
                        }
                        if is_solar {
                            s_cf = val.unwrap_or(1.0).clamp(0.0, 1.0);
                        }
                        if is_wind {
                            w_cf = val.unwrap_or(1.0).clamp(0.0, 1.0);
                        }
                        if is_ls {
                            load_scale = val.unwrap_or(1.0);
                        }
                        if is_tl {
                            total_load = val.unwrap_or(base_tot);
                        }
                    }
                }

                if rel_comma.is_none() {
                    break;
                }
                f_start = f_end + 1;
                col_idx += 1;
            }

            if !use_bus_cols {
                if load_scale_col.is_some() {
                    pd_hour = base_pd.iter().map(|&p| p * load_scale).collect();
                } else if total_load_col.is_some() {
                    let mult = if base_tot > 0.0 {
                        total_load / base_tot
                    } else {
                        1.0
                    };
                    pd_hour = base_pd.iter().map(|&p| p * mult).collect();
                } else {
                    pd_hour = base_pd.clone();
                }
            }

            let mut avail = Vec::with_capacity(g_count);
            for &kind in &gen_kind {
                let cf = match kind {
                    1 => s_cf,
                    2 => w_cf,
                    _ => 1.0,
                };
                avail.push(cf);
            }
            dems.push(pd_hour);
            avs.push(avail);
        }
        Some((dems, avs))
    };

    // Partition raw body along newline boundaries so worker threads parse in parallel immediately.
    let workers = if body.len() >= 64 * 1024 && threads > 1 {
        threads.min(body.len() / (32 * 1024)).max(1)
    } else {
        1
    };

    let (nodal_demand_mw, gen_availability) = if workers <= 1 {
        let Some(res) = parse_byte_chunk(body) else {
            return Ok(None);
        };
        res
    } else {
        let mut splits = Vec::with_capacity(workers + 1);
        splits.push(0usize);
        let approx = body.len() / workers;
        for w in 1..workers {
            let mut idx = w * approx;
            if idx <= *splits.last().unwrap_or(&0) {
                continue;
            }
            while idx < body.len() && body[idx] != b'\n' {
                idx += 1;
            }
            if idx < body.len() {
                splits.push(idx + 1);
            }
        }
        splits.push(body.len());

        let mut parts: Vec<Option<ParsedProfileChunk>> = Vec::with_capacity(splits.len() - 1);
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(splits.len() - 1);
            for win in splits.windows(2) {
                let slice = &body[win[0]..win[1]];
                handles.push(scope.spawn(move || parse_byte_chunk(slice)));
            }
            for h in handles {
                parts.push(h.join().ok().flatten());
            }
        });
        let total_est = body.len() / 160 + 8;
        let mut all_d = Vec::with_capacity(total_est);
        let mut all_a = Vec::with_capacity(total_est);
        for part in parts {
            let Some((d, a)) = part else {
                return Ok(None);
            };
            all_d.extend(d);
            all_a.extend(a);
        }
        (all_d, all_a)
    };

    if nodal_demand_mw.is_empty() {
        return Err(format!(
            "CSV file {} contains zero data rows",
            path.display()
        ));
    }

    let profile = HourlyProfile {
        num_hours: nodal_demand_mw.len(),
        nodal_demand_mw,
        gen_availability,
    };
    Ok(Some(LoadedDataset::HourlyLoadProfile {
        source: path.display().to_string(),
        grid,
        profile,
    }))
}

fn default_empirical_heat_rate(fuel: &str) -> f64 {
    match fuel.trim().to_ascii_uppercase().as_str() {
        "SUN" | "WND" | "WAT" | "MWH" | "GEO" | "NUC" => 0.0,
        "NG" | "OG" | "BFG" => 10.46,
        "BIT" | "RC" | "WC" | "ANT" => 10.41,
        "SUB" | "LIG" | "SGC" => 10.99,
        "DFO" | "RFO" | "KER" | "JF" | "PC" | "WO" | "PET" => 11.08,
        "LFG" | "OBG" | "WDS" | "AB" | "BLQ" | "MSW" => 11.36,
        _ => 10.50,
    }
}

fn compute_mc_from_fuel(fuel: &str, pm: &str, hr: f64, prices: &FuelPriceAssumption) -> f64 {
    let f = fuel.trim().to_ascii_uppercase();
    let p = pm.trim().to_ascii_uppercase();
    match f.as_str() {
        "SUN" | "WND" | "WAT" | "MWH" | "GEO" => prices.vom_renewable_per_mwh,
        "NUC" => prices.nuclear_per_mwh,
        "NG" | "OG" | "BFG" => {
            let vom = if matches!(p.as_str(), "CA" | "CC" | "CS" | "CT") {
                prices.vom_ccgt_per_mwh
            } else {
                prices.vom_ct_per_mwh
            };
            hr * prices.natural_gas_per_mmbtu + vom
        }
        "BIT" | "RC" | "WC" | "ANT" => {
            hr * prices.bituminous_coal_per_mmbtu + prices.vom_coal_per_mwh
        }
        "SUB" | "LIG" | "SGC" => hr * prices.subbituminous_coal_per_mmbtu + prices.vom_coal_per_mwh,
        "DFO" | "RFO" | "KER" | "JF" | "PC" | "WO" | "PET" => {
            hr * prices.petroleum_per_mmbtu + prices.vom_ct_per_mwh
        }
        "LFG" | "OBG" | "WDS" | "AB" | "BLQ" | "MSW" => {
            hr * prices.biomass_per_mmbtu + prices.vom_coal_per_mwh
        }
        _ => hr * prices.natural_gas_per_mmbtu + prices.vom_ct_per_mwh,
    }
}

fn load_input_dataset(
    path: &Path,
    eia923_override: Option<&Path>,
    grid_override: Option<StandardGrid>,
    threads: usize,
) -> Result<LoadedDataset, String> {
    if eia923_override.is_none() {
        if let Some(fast_ds) = try_load_hourly_csv_fast(path, grid_override, threads)? {
            return Ok(fast_ds);
        }
    }
    let (line1, line2) = peek_first_two_lines(path)?;
    let source = path.display().to_string();

    // 1. Raw EIA Form 860 Schedule 3 CSV (with or without title banner).
    if line1.contains("Plant Code") || line2.contains("Plant Code") {
        let g860 = load_eia860_csv(path).map_err(|e| e.to_string())?;
        let prices = FuelPriceAssumption::default();
        let sibling_923 = path
            .parent()
            .map(|p| p.join("eia_form923_gen_fuel_real.csv"))
            .filter(|p| p.exists());
        let p923 = eia923_override.or(sibling_923.as_deref());

        let summary = if let Some(path923) = p923 {
            let g923 = load_eia923_csv(path923).map_err(|e| e.to_string())?;
            calibrate_eia_fleet(&g860, &g923, &prices).map_err(|e| e.to_string())?
        } else {
            // Standalone EIA-860 CSV without paired 923: calibrate using documented EIA fuel-class medians.
            let mut units = Vec::with_capacity(g860.len());
            let mut tot_cap = 0.0f64;
            let mut w_mc = 0.0f64;
            for g in &g860 {
                let cap = if g.summer_mw > 0.0 {
                    g.summer_mw
                } else {
                    g.nameplate_mw
                };
                if cap <= 0.0 {
                    continue;
                }
                let hr = default_empirical_heat_rate(&g.fuel_code);
                let mc = compute_mc_from_fuel(&g.fuel_code, &g.prime_mover, hr, &prices);
                tot_cap += cap;
                w_mc += cap * mc;
                units.push(EiaCalibratedUnit {
                    plant_code: g.plant_code,
                    generator_id: g.generator_id.clone(),
                    fuel_code: g.fuel_code.trim().to_ascii_uppercase(),
                    prime_mover: g.prime_mover.trim().to_ascii_uppercase(),
                    technology: g.technology.clone(),
                    capacity_mw: cap,
                    min_load_mw: g.min_load_mw.clamp(0.0, cap),
                    heat_rate_mmbtu_per_mwh: hr,
                    marginal_cost_per_mwh: mc,
                });
            }
            units.sort_by(|a, b| a.marginal_cost_per_mwh.total_cmp(&b.marginal_cost_per_mwh));
            EiaFleetSummary {
                raw_eia860_count: g860.len(),
                raw_eia923_count: 0,
                units,
                total_capacity_mw: tot_cap,
                weighted_mean_mc: if tot_cap > 0.0 { w_mc / tot_cap } else { 0.0 },
            }
        };

        let base_grid = load_standard_grid(grid_override.unwrap_or(StandardGrid::Ieee118))
            .map_err(|e| e.to_string())?;
        let cal_grid = apply_eia_calibration(&base_grid, &summary).map_err(|e| e.to_string())?;
        return Ok(LoadedDataset::EiaCalibratedFleet {
            source,
            summary,
            grid: cal_grid,
        });
    }

    // Parse generic RFC-4180 CSV table for all other schemas.
    let table = CsvTable::from_path(path, 0).map_err(|e| e.to_string())?;
    if table.rows.is_empty() {
        return Err(format!("CSV file {source} contains zero data rows"));
    }

    // 2. Combined / pre-calibrated EIA generator fleet CSV (e.g., eia_860_923_fleet.csv).
    let mc_col = find_header_ci(
        &table.headers,
        &[
            "marginal_cost_per_mwh",
            "marginal_cost",
            "mc_per_mwh",
            "mc",
            "srmc",
            "cost_per_mwh",
            "c1",
        ],
    );
    let hr_col = find_header_ci(
        &table.headers,
        &[
            "heat_rate_mmbtu_per_mwh",
            "heat_rate",
            "empirical_heat_rate",
        ],
    );
    let cap_col = find_header_ci(
        &table.headers,
        &[
            "capacity_mw",
            "summer_mw",
            "nameplate_mw",
            "p_max_mw",
            "pmax_mw",
            "pmax",
        ],
    );
    if (mc_col.is_some() || hr_col.is_some()) && cap_col.is_some() {
        let cap_idx = cap_col.ok_or_else(|| String::from("missing capacity column"))?;
        let fuel_col = find_header_ci(
            &table.headers,
            &["fuel_code", "fuel_type", "fuel", "energy_source_1"],
        );
        let pm_col = find_header_ci(&table.headers, &["prime_mover", "pm"]);
        let tech_col = find_header_ci(&table.headers, &["technology", "tech"]);
        let plant_col = find_header_ci(&table.headers, &["plant_code", "plant_id", "id"]);
        let gen_col = find_header_ci(&table.headers, &["generator_id", "gen_id", "unit_id"]);
        let min_col = find_header_ci(&table.headers, &["min_load_mw", "p_min_mw", "pmin_mw"]);

        let prices = FuelPriceAssumption::default();
        let mut units = Vec::with_capacity(table.rows.len());
        let mut tot_cap = 0.0f64;
        let mut w_mc = 0.0f64;

        for (r_idx, row) in table.rows.iter().enumerate() {
            let Some(cap) = parse_cell_f64(row, cap_idx) else {
                continue;
            };
            if cap <= 0.0 {
                continue;
            }
            let fuel = fuel_col
                .and_then(|c| row.get(c))
                .map(|s| s.trim().to_ascii_uppercase())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| String::from("NG"));
            let pm = pm_col
                .and_then(|c| row.get(c))
                .map(|s| s.trim().to_ascii_uppercase())
                .unwrap_or_default();
            let tech = tech_col
                .and_then(|c| row.get(c))
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| fuel.clone());
            let plant_code = plant_col
                .and_then(|c| parse_cell_f64(row, c))
                .map(|v| v.max(0.0).round() as u32)
                .unwrap_or((r_idx + 1) as u32);
            let gen_id = gen_col
                .and_then(|c| row.get(c))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("G{}", r_idx + 1));
            let min_load = min_col
                .and_then(|c| parse_cell_f64(row, c))
                .unwrap_or(0.0)
                .clamp(0.0, cap);

            let hr = hr_col
                .and_then(|c| parse_cell_f64(row, c))
                .unwrap_or_else(|| default_empirical_heat_rate(&fuel));
            let mc = mc_col
                .and_then(|c| parse_cell_f64(row, c))
                .unwrap_or_else(|| compute_mc_from_fuel(&fuel, &pm, hr, &prices));

            tot_cap += cap;
            w_mc += cap * mc;
            units.push(EiaCalibratedUnit {
                plant_code,
                generator_id: gen_id,
                fuel_code: fuel,
                prime_mover: pm,
                technology: tech,
                capacity_mw: cap,
                min_load_mw: min_load,
                heat_rate_mmbtu_per_mwh: hr,
                marginal_cost_per_mwh: mc,
            });
        }
        if units.is_empty() {
            return Err(format!("no valid generator records parsed from {source}"));
        }
        units.sort_by(|a, b| a.marginal_cost_per_mwh.total_cmp(&b.marginal_cost_per_mwh));
        let summary = EiaFleetSummary {
            raw_eia860_count: table.rows.len(),
            raw_eia923_count: table.rows.len(),
            units,
            total_capacity_mw: tot_cap,
            weighted_mean_mc: if tot_cap > 0.0 { w_mc / tot_cap } else { 0.0 },
        };
        let default_grid = if summary.units.len() >= 54 {
            StandardGrid::Ieee118
        } else if summary.units.len() >= 6 {
            StandardGrid::Ieee30
        } else {
            StandardGrid::Ieee14
        };
        let std_grid = grid_override.unwrap_or(default_grid);
        let base_grid = load_standard_grid(std_grid).map_err(|e| e.to_string())?;
        let cal_grid = apply_eia_calibration(&base_grid, &summary).map_err(|e| e.to_string())?;
        return Ok(LoadedDataset::EiaCalibratedFleet {
            source,
            summary,
            grid: cal_grid,
        });
    }

    // 3. Hourly load / renewable profile CSV (`hour`/`period` + `load_scale`/`total_load_mw`/`bus_*`).
    let hour_col = find_header_ci(&table.headers, &["hour", "period", "t", "timestamp"]);
    let load_scale_col = find_header_ci(
        &table.headers,
        &["load_scale", "demand_scale", "load_mult", "multiplier"],
    );
    let total_load_col = find_header_ci(
        &table.headers,
        &["total_load_mw", "system_load_mw", "load_mw", "demand_mw"],
    );
    let bus_cols: Vec<usize> = table
        .headers
        .iter()
        .enumerate()
        .filter_map(|(idx, h)| {
            let lo = h.trim().to_ascii_lowercase();
            if lo.starts_with("bus_") || lo.starts_with("pd_") {
                Some(idx)
            } else {
                None
            }
        })
        .collect();

    if !bus_cols.is_empty()
        || (hour_col.is_some() && (load_scale_col.is_some() || total_load_col.is_some()))
    {
        let inferred_grid = grid_override.unwrap_or(match bus_cols.len() {
            30 => StandardGrid::Ieee30,
            118 => StandardGrid::Ieee118,
            300 => StandardGrid::Synthetic300,
            _ => StandardGrid::Ieee14,
        });
        let grid = load_standard_grid(inferred_grid).map_err(|e| e.to_string())?;
        let n = grid.buses.len();
        let active_gens: Vec<_> = grid.generators.iter().filter(|g| g.in_service).collect();
        let g_count = active_gens.len();
        let base_pd: Vec<f64> = grid.buses.iter().map(|b| b.pd_mw).collect();
        let base_tot: f64 = base_pd.iter().sum();

        let solar_col = find_header_ci(&table.headers, &["solar_cf", "pv_cf", "solar_avail"]);
        let wind_col = find_header_ci(&table.headers, &["wind_cf", "wind_avail"]);

        let mut nodal_demand_mw = Vec::with_capacity(table.rows.len());
        let mut gen_availability = Vec::with_capacity(table.rows.len());

        for row in &table.rows {
            let pd_hour: Vec<f64> = if bus_cols.len() == n {
                let mut v = Vec::with_capacity(n);
                for &c in &bus_cols {
                    v.push(parse_cell_f64(row, c).unwrap_or(0.0));
                }
                v
            } else if let Some(sc_idx) = load_scale_col {
                let mult = parse_cell_f64(row, sc_idx).unwrap_or(1.0);
                base_pd.iter().map(|&p| p * mult).collect()
            } else if let Some(tl_idx) = total_load_col {
                let tot = parse_cell_f64(row, tl_idx).unwrap_or(base_tot);
                let mult = if base_tot > 0.0 { tot / base_tot } else { 1.0 };
                base_pd.iter().map(|&p| p * mult).collect()
            } else {
                base_pd.clone()
            };

            let s_cf = solar_col
                .and_then(|c| parse_cell_f64(row, c))
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            let w_cf = wind_col
                .and_then(|c| parse_cell_f64(row, c))
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
            let mut avail = Vec::with_capacity(g_count);
            for gen in &active_gens {
                let ft = gen.fuel_type.to_ascii_uppercase();
                let cf = if ft.contains("SUN") || ft.contains("SOLAR") || ft.contains("PV") {
                    s_cf
                } else if ft.contains("WND") || ft.contains("WIND") {
                    w_cf
                } else {
                    1.0
                };
                avail.push(cf);
            }
            nodal_demand_mw.push(pd_hour);
            gen_availability.push(avail);
        }

        let profile = HourlyProfile {
            num_hours: nodal_demand_mw.len(),
            nodal_demand_mw,
            gen_availability,
        };
        return Ok(LoadedDataset::HourlyLoadProfile {
            source,
            grid,
            profile,
        });
    }

    // 4. Nodal bus demand CSV (`bus_id` + `pd_mw`).
    let bus_id_col = find_header_ci(&table.headers, &["bus_id", "bus"]);
    let pd_col = find_header_ci(&table.headers, &["pd_mw", "pd", "demand_mw", "load_mw"]);
    if let (Some(b_col), Some(p_col)) = (bus_id_col, pd_col) {
        let inferred_grid = grid_override.unwrap_or(match table.rows.len() {
            30 => StandardGrid::Ieee30,
            118 => StandardGrid::Ieee118,
            300 => StandardGrid::Synthetic300,
            _ => StandardGrid::Ieee14,
        });
        let mut grid = load_standard_grid(inferred_grid).map_err(|e| e.to_string())?;
        let bus_map = grid.bus_index_map().map_err(|e| e.to_string())?;
        for row in &table.rows {
            if let (Some(bid_f), Some(pd)) =
                (parse_cell_f64(row, b_col), parse_cell_f64(row, p_col))
            {
                let bid = bid_f.round() as usize;
                if let Some(&idx) = bus_map.get(&bid) {
                    grid.buses[idx].pd_mw = pd;
                }
            }
        }
        return Ok(LoadedDataset::NodalDemandOverride { source, grid });
    }

    // 5. General numeric tabular CSV -> OLS econometric inference.
    let mut numeric_cols: Vec<usize> = Vec::new();
    for c in 0..table.headers.len() {
        let valid = table
            .rows
            .iter()
            .filter(|r| parse_cell_f64(r, c).is_some())
            .count();
        if valid == table.rows.len() {
            numeric_cols.push(c);
        }
    }
    if numeric_cols.len() < 2 {
        return Err(format!(
            "unable to infer power-grid or econometric schema from {source} (headers: {:?})",
            table.headers
        ));
    }

    let y_col = find_header_ci(&table.headers, &["y", "lmp", "price", "cost", "target"])
        .filter(|c| numeric_cols.contains(c))
        .unwrap_or(numeric_cols[0]);
    let x_cols: Vec<usize> = numeric_cols.into_iter().filter(|&c| c != y_col).collect();

    let n = table.rows.len();
    let k = x_cols.len() + 1;
    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * k);
    for row in &table.rows {
        let yv = parse_cell_f64(row, y_col).ok_or_else(|| String::from("non-numeric y"))?;
        y.push(yv);
        x_data.push(1.0);
        for &xc in &x_cols {
            let xv = parse_cell_f64(row, xc).ok_or_else(|| String::from("non-numeric x"))?;
            x_data.push(xv);
        }
    }
    let x = DenseMatrix::from_row_major(n, k, x_data).map_err(|e| e.to_string())?;
    let mut feature_names = Vec::with_capacity(k);
    feature_names.push(String::from("intercept"));
    for &xc in &x_cols {
        feature_names.push(table.headers[xc].clone());
    }

    Ok(LoadedDataset::TabularOls {
        source,
        target_name: table.headers[y_col].clone(),
        feature_names,
        x,
        y,
    })
}

fn run_estimate_core(
    input: Option<&Path>,
    eia923: Option<&Path>,
    grid_opt: Option<StandardGrid>,
    hours_opt: Option<usize>,
    threads_opt: Option<usize>,
    n1: bool,
    seed: u64,
) -> Result<JsonValue, String> {
    let t0 = Instant::now();
    let avail = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let threads_req = threads_opt.unwrap_or(avail).max(1);

    let sc_cfg = ScDcOpfConfig {
        contingencies: if n1 {
            ContingencySpec::AllNonIslanding
        } else {
            ContingencySpec::None
        },
        ..ScDcOpfConfig::default()
    };

    if let Some(in_path) = input {
        let ds = load_input_dataset(in_path, eia923, grid_opt, threads_req)?;
        match ds {
            LoadedDataset::EiaCalibratedFleet {
                source,
                summary,
                grid,
            } => {
                let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default())
                    .map_err(|e| e.to_string())?;
                let base_sol =
                    solve_dcopf(&grid, &ScDcOpfConfig::default()).map_err(|e| e.to_string())?;
                let n1_sol = solve_dcopf(
                    &grid,
                    &ScDcOpfConfig {
                        contingencies: ContingencySpec::AllNonIslanding,
                        ..ScDcOpfConfig::default()
                    },
                )
                .map_err(|e| e.to_string())?;

                let sim_hours =
                    hours_opt.unwrap_or(if grid.buses.len() <= 30 { 8_760 } else { 168 });
                let profile = HourlyProfile::generate_synthetic_year(&grid, sim_hours, seed)
                    .map_err(|e| e.to_string())?;
                let ann_cfg = AnnualDispatchConfig {
                    num_threads: Some(threads_req),
                    sc_dcopf: sc_cfg,
                    ..AnnualDispatchConfig::default()
                };
                let annual =
                    run_annual_dispatch(&grid, &profile, &ann_cfg).map_err(|e| e.to_string())?;
                let econ = analyze_annual_price_load_econometrics(&annual, &profile)
                    .map_err(|e| e.to_string())?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

                Ok(JsonValue::Object(vec![
                    (
                        String::from("mode"),
                        JsonValue::String(String::from("eia_calibrated_sc_dcopf")),
                    ),
                    (String::from("input"), JsonValue::String(source)),
                    (String::from("grid"), JsonValue::String(grid.name)),
                    (
                        String::from("num_buses"),
                        JsonValue::Number(grid.buses.len() as f64),
                    ),
                    (
                        String::from("num_branches"),
                        JsonValue::Number(ptdf.matrix.nrows() as f64),
                    ),
                    (
                        String::from("eia_calibrated_units"),
                        JsonValue::Number(summary.units.len() as f64),
                    ),
                    (
                        String::from("eia_total_capacity_mw"),
                        JsonValue::Number(summary.total_capacity_mw),
                    ),
                    (
                        String::from("eia_weighted_mean_mc"),
                        JsonValue::Number(summary.weighted_mean_mc),
                    ),
                    (
                        String::from("ptdf_max_residual"),
                        JsonValue::Number(ptdf.max_solve_residual),
                    ),
                    (
                        String::from("base_dcopf"),
                        dcopf_to_json(&base_sol, grid.buses.len() <= 30),
                    ),
                    (
                        String::from("n1_sc_dcopf"),
                        dcopf_to_json(&n1_sol, grid.buses.len() <= 30),
                    ),
                    (
                        String::from("annual_dispatch"),
                        JsonValue::Object(vec![
                            (
                                String::from("hours"),
                                JsonValue::Number(annual.num_hours as f64),
                            ),
                            (
                                String::from("threads"),
                                JsonValue::Number(annual.threads_used as f64),
                            ),
                            (
                                String::from("total_production_cost"),
                                JsonValue::Number(annual.total_production_cost),
                            ),
                            (
                                String::from("total_congestion_rent"),
                                JsonValue::Number(annual.total_congestion_rent),
                            ),
                            (
                                String::from("congested_hours"),
                                JsonValue::Number(annual.congested_hours as f64),
                            ),
                            (
                                String::from("load_weighted_lmp_mean"),
                                JsonValue::Number(annual.system_lmp_moments.load_weighted_mean),
                            ),
                            (
                                String::from("load_weighted_lmp_std"),
                                JsonValue::Number(annual.system_lmp_moments.load_weighted_std_dev),
                            ),
                            (
                                String::from("time_weighted_lmp_mean"),
                                JsonValue::Number(annual.system_lmp_moments.time_weighted_mean),
                            ),
                            (
                                String::from("lmp_p50"),
                                JsonValue::Number(annual.system_lmp_moments.p50),
                            ),
                            (
                                String::from("lmp_p95"),
                                JsonValue::Number(annual.system_lmp_moments.p95),
                            ),
                        ]),
                    ),
                    (String::from("price_load_ols"), ols_to_json(&econ)),
                    (
                        String::from("threads"),
                        JsonValue::Number(annual.threads_used as f64),
                    ),
                    (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
                ]))
            }
            LoadedDataset::HourlyLoadProfile {
                source,
                grid,
                profile,
            } => {
                let ann_cfg = AnnualDispatchConfig {
                    num_threads: Some(threads_req),
                    sc_dcopf: sc_cfg,
                    ..AnnualDispatchConfig::default()
                };
                let annual =
                    run_annual_dispatch(&grid, &profile, &ann_cfg).map_err(|e| e.to_string())?;
                let econ_opt = if annual.num_hours >= 3 {
                    Some(
                        analyze_annual_price_load_econometrics(&annual, &profile)
                            .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let mut fields = vec![
                    (
                        String::from("mode"),
                        JsonValue::String(String::from("hourly_profile_dispatch")),
                    ),
                    (String::from("input"), JsonValue::String(source)),
                    (String::from("grid"), JsonValue::String(grid.name)),
                    (
                        String::from("hours"),
                        JsonValue::Number(annual.num_hours as f64),
                    ),
                    (
                        String::from("threads"),
                        JsonValue::Number(annual.threads_used as f64),
                    ),
                    (
                        String::from("total_production_cost"),
                        JsonValue::Number(annual.total_production_cost),
                    ),
                    (
                        String::from("total_load_payment"),
                        JsonValue::Number(annual.total_load_payment),
                    ),
                    (
                        String::from("total_congestion_rent"),
                        JsonValue::Number(annual.total_congestion_rent),
                    ),
                    (
                        String::from("total_energy_served_mwh"),
                        JsonValue::Number(annual.total_energy_served_mwh),
                    ),
                    (
                        String::from("congested_hours"),
                        JsonValue::Number(annual.congested_hours as f64),
                    ),
                    (
                        String::from("load_weighted_lmp_mean"),
                        JsonValue::Number(annual.system_lmp_moments.load_weighted_mean),
                    ),
                    (
                        String::from("load_weighted_lmp_std"),
                        JsonValue::Number(annual.system_lmp_moments.load_weighted_std_dev),
                    ),
                    (
                        String::from("lmp_min"),
                        JsonValue::Number(annual.system_lmp_moments.min),
                    ),
                    (
                        String::from("lmp_p50"),
                        JsonValue::Number(annual.system_lmp_moments.p50),
                    ),
                    (
                        String::from("lmp_max"),
                        JsonValue::Number(annual.system_lmp_moments.max),
                    ),
                ];
                if let Some(econ) = econ_opt {
                    fields.push((String::from("price_load_ols"), ols_to_json(&econ)));
                }
                fields.push((String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)));
                Ok(JsonValue::Object(fields))
            }
            LoadedDataset::NodalDemandOverride { source, grid } => {
                let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default())
                    .map_err(|e| e.to_string())?;
                let sol = solve_dcopf(&grid, &sc_cfg).map_err(|e| e.to_string())?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                Ok(JsonValue::Object(vec![
                    (
                        String::from("mode"),
                        JsonValue::String(String::from("nodal_demand_dcopf")),
                    ),
                    (String::from("input"), JsonValue::String(source)),
                    (String::from("grid"), JsonValue::String(grid.name)),
                    (
                        String::from("ptdf_max_residual"),
                        JsonValue::Number(ptdf.max_solve_residual),
                    ),
                    (String::from("solution"), dcopf_to_json(&sol, true)),
                    (
                        String::from("threads"),
                        JsonValue::Number(threads_req as f64),
                    ),
                    (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
                ]))
            }
            LoadedDataset::TabularOls {
                source,
                target_name,
                feature_names,
                x,
                y,
            } => {
                let hac_lag = ((y.len() as f64).powf(0.25).floor() as usize).max(1);
                let ols =
                    estimate_ols_inference(&x, &y, None, hac_lag).map_err(|e| e.to_string())?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                Ok(JsonValue::Object(vec![
                    (
                        String::from("mode"),
                        JsonValue::String(String::from("tabular_ols_inference")),
                    ),
                    (String::from("input"), JsonValue::String(source)),
                    (String::from("target"), JsonValue::String(target_name)),
                    (
                        String::from("features"),
                        JsonValue::Array(
                            feature_names.into_iter().map(JsonValue::String).collect(),
                        ),
                    ),
                    (String::from("ols"), ols_to_json(&ols)),
                    (
                        String::from("threads"),
                        JsonValue::Number(threads_req as f64),
                    ),
                    (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
                ]))
            }
        }
    } else {
        // Default self-contained estimation on standard IEEE grid + annual dispatch.
        let std_grid = grid_opt.unwrap_or(StandardGrid::Ieee14);
        let grid = load_standard_grid(std_grid).map_err(|e| e.to_string())?;
        let sim_hours = hours_opt.unwrap_or(8_760);
        let profile = HourlyProfile::generate_synthetic_year(&grid, sim_hours, seed)
            .map_err(|e| e.to_string())?;
        let ann_cfg = AnnualDispatchConfig {
            num_threads: Some(threads_req),
            sc_dcopf: sc_cfg,
            ..AnnualDispatchConfig::default()
        };
        let annual = run_annual_dispatch(&grid, &profile, &ann_cfg).map_err(|e| e.to_string())?;
        let econ =
            analyze_annual_price_load_econometrics(&annual, &profile).map_err(|e| e.to_string())?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(JsonValue::Object(vec![
            (
                String::from("mode"),
                JsonValue::String(String::from("standard_grid_annual_dispatch")),
            ),
            (
                String::from("grid"),
                JsonValue::String(std_grid.as_str().into()),
            ),
            (
                String::from("hours"),
                JsonValue::Number(annual.num_hours as f64),
            ),
            (
                String::from("threads"),
                JsonValue::Number(annual.threads_used as f64),
            ),
            (
                String::from("total_production_cost"),
                JsonValue::Number(annual.total_production_cost),
            ),
            (
                String::from("total_congestion_rent"),
                JsonValue::Number(annual.total_congestion_rent),
            ),
            (
                String::from("load_weighted_lmp_mean"),
                JsonValue::Number(annual.system_lmp_moments.load_weighted_mean),
            ),
            (
                String::from("load_weighted_lmp_std"),
                JsonValue::Number(annual.system_lmp_moments.load_weighted_std_dev),
            ),
            (String::from("price_load_ols"), ols_to_json(&econ)),
            (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
        ]))
    }
}

/// Runs exact PTDF, N-1 LODF, 4-way DC-OPF, and N-1 SC-DCOPF parity checks on a [`PowerGrid`].
fn compute_grid_parity(grid: &PowerGrid, include_vectors: bool) -> Result<JsonValue, String> {
    let ptdf = PtdfMatrix::compute(grid, &PtdfConfig::default()).map_err(|e| e.to_string())?;
    let lodf = LodfMatrix::compute(&ptdf, &LodfConfig::default()).map_err(|e| e.to_string())?;
    let model =
        SusceptanceModel::build(grid, &SusceptanceConfig::default()).map_err(|e| e.to_string())?;

    // Exact PTDF flow parity against direct B_bus solve.
    let mut p_inj: Vec<f64> = grid.buses.iter().map(|b| -b.pd_mw).collect();
    p_inj[ptdf.slack_index] += grid.total_demand_mw();
    let (_ang, f_dir) = model.solve_power_flow(&p_inj).map_err(|e| e.to_string())?;
    let f_ptdf = ptdf.base_case_flows(&p_inj).map_err(|e| e.to_string())?;
    let max_ptdf_flow_err = f_ptdf
        .iter()
        .zip(f_dir.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    // Exact N-1 LODF parity against direct single-branch removal solves (all non-islanding lines for N<=30, sample 12 for larger).
    let l = ptdf.matrix.nrows();
    let mut max_lodf_flow_err = 0.0f64;
    let non_isl: Vec<usize> = (0..l).filter(|&k| !lodf.is_islanding[k]).collect();
    let step = if non_isl.len() > 41 {
        (non_isl.len() / 12).max(1)
    } else {
        1
    };
    for &k in non_isl.iter().step_by(step) {
        let f_lodf = lodf
            .post_contingency_flows(&f_ptdf, k)
            .map_err(|e| e.to_string())?;
        let mut g_out = grid.clone();
        let mut active_seen = 0usize;
        for br in &mut g_out.branches {
            if br.in_service {
                if active_seen == k {
                    br.in_service = false;
                    break;
                }
                active_seen += 1;
            }
        }
        let m_out = SusceptanceModel::build(&g_out, &SusceptanceConfig::default())
            .map_err(|e| e.to_string())?;
        let (_a_out, f_out_compact) = m_out.solve_power_flow(&p_inj).map_err(|e| e.to_string())?;
        let mut compact_i = 0usize;
        for (ell, &f_ell) in f_lodf.iter().enumerate() {
            if ell == k {
                max_lodf_flow_err = max_lodf_flow_err.max(f_ell.abs());
            } else {
                max_lodf_flow_err = max_lodf_flow_err.max((f_ell - f_out_compact[compact_i]).abs());
                compact_i += 1;
            }
        }
    }

    // 4-way DC-OPF parity: PTDF/Angle x RevisedSimplex/InteriorPoint.
    let mut cfg_ps = ScDcOpfConfig {
        formulation: DcOpfFormulation::PtdfBased,
        contingencies: ContingencySpec::None,
        ..ScDcOpfConfig::default()
    };
    cfg_ps.lp.method = LpMethod::RevisedSimplex;
    let mut cfg_pi = cfg_ps.clone();
    cfg_pi.lp.method = LpMethod::InteriorPoint;
    let mut cfg_as = cfg_ps.clone();
    cfg_as.formulation = DcOpfFormulation::AngleBased;
    let mut cfg_ai = cfg_as.clone();
    cfg_ai.lp.method = LpMethod::InteriorPoint;

    let ref_sol = solve_dcopf(grid, &cfg_ps).map_err(|e| e.to_string())?;
    verify_merchandising_surplus(&ref_sol.lmp, 1e-8).map_err(|e| e.to_string())?;

    let mut max_cost_diff = 0.0f64;
    let mut max_dispatch_diff = 0.0f64;
    let mut max_flow_diff = 0.0f64;
    let mut max_lmp_diff = 0.0f64;

    let gen_bus_ids: std::collections::HashSet<usize> = grid
        .generators
        .iter()
        .filter(|g| g.in_service)
        .map(|g| g.bus_id)
        .collect();

    for cfg in [&cfg_pi, &cfg_as, &cfg_ai] {
        let sol = solve_dcopf(grid, cfg).map_err(|e| e.to_string())?;
        verify_merchandising_surplus(&sol.lmp, 1e-8).map_err(|e| e.to_string())?;
        max_cost_diff = max_cost_diff.max((sol.total_cost - ref_sol.total_cost).abs());
        for (&a, &b) in sol.dispatch_mw.iter().zip(ref_sol.dispatch_mw.iter()) {
            max_dispatch_diff = max_dispatch_diff.max((a - b).abs());
        }
        for (&a, &b) in sol
            .branch_flows_mw
            .iter()
            .zip(ref_sol.branch_flows_mw.iter())
        {
            max_flow_diff = max_flow_diff.max((a - b).abs());
        }
        for (i, b) in grid.buses.iter().enumerate() {
            if b.pd_mw.abs() > 0.0 || gen_bus_ids.contains(&b.id) {
                max_lmp_diff = max_lmp_diff
                    .max((sol.lmp.bus_lmps[i].total - ref_sol.lmp.bus_lmps[i].total).abs());
            }
        }
    }

    // N-1 SC-DCOPF Simplex vs IPM parity.
    let mut cfg_n1_s = ScDcOpfConfig {
        formulation: DcOpfFormulation::PtdfBased,
        contingencies: ContingencySpec::AllNonIslanding,
        ..ScDcOpfConfig::default()
    };
    cfg_n1_s.lp.method = LpMethod::RevisedSimplex;
    let mut cfg_n1_i = cfg_n1_s.clone();
    cfg_n1_i.lp.method = LpMethod::InteriorPoint;

    let n1_s = solve_dcopf(grid, &cfg_n1_s).map_err(|e| e.to_string())?;
    let n1_i = solve_dcopf(grid, &cfg_n1_i).map_err(|e| e.to_string())?;
    let n1_cost_diff = (n1_s.total_cost - n1_i.total_cost).abs();
    let n1_rel_cost_diff = n1_cost_diff / (1.0 + n1_s.total_cost.abs());

    let tol_pass = max_ptdf_flow_err <= 1e-8
        && max_lodf_flow_err <= 1e-8
        && (max_cost_diff / (1.0 + ref_sol.total_cost.abs())) <= 1e-8
        && n1_rel_cost_diff <= 1e-8;

    Ok(JsonValue::Object(vec![
        (String::from("grid"), JsonValue::String(grid.name.clone())),
        (
            String::from("num_buses"),
            JsonValue::Number(grid.buses.len() as f64),
        ),
        (String::from("num_branches"), JsonValue::Number(l as f64)),
        (
            String::from("islanding_branches"),
            JsonValue::Number(lodf.is_islanding.iter().filter(|&&b| b).count() as f64),
        ),
        (
            String::from("ptdf_max_solve_residual"),
            JsonValue::Number(ptdf.max_solve_residual),
        ),
        (
            String::from("ptdf_vs_direct_flow_max_err"),
            JsonValue::Number(max_ptdf_flow_err),
        ),
        (
            String::from("lodf_vs_direct_outage_max_err"),
            JsonValue::Number(max_lodf_flow_err),
        ),
        (
            String::from("four_way_max_cost_diff"),
            JsonValue::Number(max_cost_diff),
        ),
        (
            String::from("four_way_max_dispatch_diff_mw"),
            JsonValue::Number(max_dispatch_diff),
        ),
        (
            String::from("four_way_max_flow_diff_mw"),
            JsonValue::Number(max_flow_diff),
        ),
        (
            String::from("four_way_max_lmp_diff"),
            JsonValue::Number(max_lmp_diff),
        ),
        (
            String::from("n1_simplex_vs_ipm_cost_diff"),
            JsonValue::Number(n1_cost_diff),
        ),
        (String::from("parity_pass_1e8"), JsonValue::Bool(tol_pass)),
        (
            String::from("base_dcopf"),
            dcopf_to_json(&ref_sol, include_vectors),
        ),
        (
            String::from("n1_sc_dcopf"),
            dcopf_to_json(&n1_s, include_vectors),
        ),
    ]))
}

fn run_parity(
    input: Option<&Path>,
    eia923: Option<&Path>,
    output: Option<&Path>,
    grid_opt: Option<StandardGrid>,
) -> Result<(), String> {
    let t0 = Instant::now();
    let g14 = ieee14().map_err(|e| e.to_string())?;
    let g30 = ieee30().map_err(|e| e.to_string())?;

    let p14 = compute_grid_parity(&g14, true)?;
    let p30 = compute_grid_parity(&g30, true)?;

    let mut fields = vec![(String::from("ieee14"), p14), (String::from("ieee30"), p30)];

    if let Some(in_path) = input {
        let avail = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let ds = load_input_dataset(in_path, eia923, grid_opt, avail)?;
        match ds {
            LoadedDataset::EiaCalibratedFleet {
                source,
                summary,
                grid,
            } => {
                let grid_par = compute_grid_parity(&grid, grid.buses.len() <= 30)?;
                fields.push((
                    String::from("input_parity"),
                    JsonValue::Object(vec![
                        (
                            String::from("schema"),
                            JsonValue::String(String::from("eia_calibrated_fleet")),
                        ),
                        (String::from("source"), JsonValue::String(source)),
                        (
                            String::from("calibrated_units"),
                            JsonValue::Number(summary.units.len() as f64),
                        ),
                        (
                            String::from("weighted_mean_mc"),
                            JsonValue::Number(summary.weighted_mean_mc),
                        ),
                        (String::from("grid_parity"), grid_par),
                    ]),
                ));
            }
            LoadedDataset::HourlyLoadProfile {
                source,
                grid,
                profile,
            } => {
                let r1 = run_annual_dispatch(
                    &grid,
                    &profile,
                    &AnnualDispatchConfig {
                        num_threads: Some(1),
                        ..AnnualDispatchConfig::default()
                    },
                )
                .map_err(|e| e.to_string())?;
                let r_par = run_annual_dispatch(&grid, &profile, &AnnualDispatchConfig::default())
                    .map_err(|e| e.to_string())?;
                let thread_cost_diff =
                    (r1.total_production_cost - r_par.total_production_cost).abs();
                let mut obj = vec![
                    (
                        String::from("schema"),
                        JsonValue::String(String::from("hourly_load_profile")),
                    ),
                    (String::from("source"), JsonValue::String(source)),
                    (
                        String::from("hours"),
                        JsonValue::Number(r_par.num_hours as f64),
                    ),
                    (
                        String::from("total_production_cost"),
                        JsonValue::Number(r_par.total_production_cost),
                    ),
                    (
                        String::from("total_congestion_rent"),
                        JsonValue::Number(r_par.total_congestion_rent),
                    ),
                    (
                        String::from("load_weighted_lmp_mean"),
                        JsonValue::Number(r_par.system_lmp_moments.load_weighted_mean),
                    ),
                    (
                        String::from("thread_invariance_cost_diff"),
                        JsonValue::Number(thread_cost_diff),
                    ),
                ];
                if r_par.num_hours >= 3 {
                    let econ = analyze_annual_price_load_econometrics(&r_par, &profile)
                        .map_err(|e| e.to_string())?;
                    obj.push((String::from("price_load_ols"), ols_to_json(&econ)));
                }
                fields.push((String::from("input_parity"), JsonValue::Object(obj)));
            }
            LoadedDataset::NodalDemandOverride { source, grid } => {
                let grid_par = compute_grid_parity(&grid, true)?;
                fields.push((
                    String::from("input_parity"),
                    JsonValue::Object(vec![
                        (
                            String::from("schema"),
                            JsonValue::String(String::from("nodal_demand_override")),
                        ),
                        (String::from("source"), JsonValue::String(source)),
                        (String::from("grid_parity"), grid_par),
                    ]),
                ));
            }
            LoadedDataset::TabularOls {
                source,
                target_name,
                feature_names,
                x,
                y,
            } => {
                let hac_lag = ((y.len() as f64).powf(0.25).floor() as usize).max(1);
                let ols =
                    estimate_ols_inference(&x, &y, None, hac_lag).map_err(|e| e.to_string())?;
                fields.push((
                    String::from("input_parity"),
                    JsonValue::Object(vec![
                        (
                            String::from("schema"),
                            JsonValue::String(String::from("tabular_ols")),
                        ),
                        (String::from("source"), JsonValue::String(source)),
                        (String::from("target"), JsonValue::String(target_name)),
                        (
                            String::from("features"),
                            JsonValue::Array(
                                feature_names.into_iter().map(JsonValue::String).collect(),
                            ),
                        ),
                        (String::from("ols"), ols_to_json(&ols)),
                    ]),
                ));
            }
        }
    }

    fields.push((
        String::from("elapsed_ms"),
        JsonValue::Number(t0.elapsed().as_secs_f64() * 1000.0),
    ));
    write_json_output(&JsonValue::Object(fields), output)
}

#[allow(clippy::too_many_arguments)]
fn run_bench(
    input: Option<&Path>,
    eia923: Option<&Path>,
    output: Option<&Path>,
    grid_opt: Option<StandardGrid>,
    hours_opt: Option<usize>,
    runs: usize,
    threads_opt: Option<usize>,
    n1: bool,
    seed: u64,
) -> Result<(), String> {
    let avail = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let threads_used = threads_opt.unwrap_or(avail).max(1);

    // Cold end-to-end run (includes CSV parsing + factorization + solve).
    let cold_start = Instant::now();
    let cold_est = run_estimate_core(
        input,
        eia923,
        grid_opt,
        hours_opt,
        Some(threads_used),
        n1,
        seed,
    )?;
    let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;

    // Warm end-to-end runs.
    let mut warm_ms = Vec::with_capacity(runs);
    let mut last_est = cold_est;
    for _ in 0..runs {
        let t = Instant::now();
        last_est = run_estimate_core(
            input,
            eia923,
            grid_opt,
            hours_opt,
            Some(threads_used),
            n1,
            seed,
        )?;
        warm_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let (median_ms, min_ms, max_ms) = median_of_slice(&warm_ms);

    // Companion 1-vs-N thread scaling check (reusing the same input and run count).
    let (threads_1_ms, threads_n, threads_n_ms) = if threads_used > 1 {
        let _ = run_estimate_core(input, eia923, grid_opt, hours_opt, Some(1), n1, seed)?;
        let mut w1 = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t = Instant::now();
            let _ = run_estimate_core(input, eia923, grid_opt, hours_opt, Some(1), n1, seed)?;
            w1.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let (med_1, _, _) = median_of_slice(&w1);
        (med_1, threads_used, median_ms)
    } else if avail > 1 {
        let _ = run_estimate_core(input, eia923, grid_opt, hours_opt, Some(avail), n1, seed)?;
        let mut wn = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t = Instant::now();
            let _ = run_estimate_core(input, eia923, grid_opt, hours_opt, Some(avail), n1, seed)?;
            wn.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let (med_n, _, _) = median_of_slice(&wn);
        (median_ms, avail, med_n)
    } else {
        (median_ms, 1, median_ms)
    };
    let speedup_vs_1t = if threads_n_ms > 0.0 {
        threads_1_ms / threads_n_ms
    } else {
        1.0
    };

    let report = JsonValue::Object(vec![
        (
            String::from("input"),
            match input {
                Some(p) => JsonValue::String(p.display().to_string()),
                None => JsonValue::Null,
            },
        ),
        (
            String::from("threads"),
            JsonValue::Number(threads_used as f64),
        ),
        (String::from("runs"), JsonValue::Number(runs as f64)),
        (String::from("cold_ms"), JsonValue::Number(cold_ms)),
        (String::from("warm_runs_ms"), json_num_array(&warm_ms)),
        (String::from("median_ms"), JsonValue::Number(median_ms)),
        (
            String::from("scale_ms_median"),
            JsonValue::Number(median_ms),
        ),
        (String::from("min_ms"), JsonValue::Number(min_ms)),
        (String::from("max_ms"), JsonValue::Number(max_ms)),
        (
            String::from("threads_scaling"),
            JsonValue::Object(vec![
                (String::from("threads_1"), JsonValue::Number(1.0)),
                (
                    String::from("threads_1_ms"),
                    JsonValue::Number(threads_1_ms),
                ),
                (
                    String::from("threads_n"),
                    JsonValue::Number(threads_n as f64),
                ),
                (
                    String::from("threads_n_ms"),
                    JsonValue::Number(threads_n_ms),
                ),
                (
                    String::from("speedup_vs_1t"),
                    JsonValue::Number(speedup_vs_1t),
                ),
            ]),
        ),
        (String::from("estimates"), last_est),
    ]);
    write_json_output(&report, output)
}

fn median_of_slice(vals: &[f64]) -> (f64, f64, f64) {
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    };
    (median, sorted[0], sorted[sorted.len() - 1])
}

fn extract_json_number(val: &JsonValue, key: &str) -> Option<f64> {
    if let JsonValue::Object(fields) = val {
        for (k, v) in fields {
            if k == key {
                if let JsonValue::Number(n) = v {
                    return Some(*n);
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn run_scale_bench(
    input: Option<&Path>,
    eia923: Option<&Path>,
    output: Option<&Path>,
    grid_opt: Option<StandardGrid>,
    hours_opt: Option<usize>,
    runs: usize,
    thread_list: &[usize],
    n1: bool,
    seed: u64,
) -> Result<(), String> {
    let avail = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);

    // Preload grid + profile once for compute-only parallel scaling measurement alongside end-to-end.
    let preloaded_compute: Option<(PowerGrid, HourlyProfile)> = if let Some(in_path) = input {
        match load_input_dataset(in_path, eia923, grid_opt, avail)? {
            LoadedDataset::HourlyLoadProfile { grid, profile, .. } => Some((grid, profile)),
            _ => None,
        }
    } else {
        let std_grid = grid_opt.unwrap_or(StandardGrid::Ieee30);
        let grid = load_standard_grid(std_grid).map_err(|e| e.to_string())?;
        let sim_hours = hours_opt.unwrap_or(8_760);
        let profile = HourlyProfile::generate_synthetic_year(&grid, sim_hours, seed)
            .map_err(|e| e.to_string())?;
        Some((grid, profile))
    };

    let sc_cfg = ScDcOpfConfig {
        contingencies: if n1 {
            ContingencySpec::AllNonIslanding
        } else {
            ContingencySpec::None
        },
        ..ScDcOpfConfig::default()
    };

    type E2eRow = (
        usize,
        f64,
        Vec<f64>,
        f64,
        f64,
        f64,
        Option<f64>,
        Option<f64>,
    );
    type ComputeRow = (usize, f64, Vec<f64>, f64, f64, f64, f64, f64);

    let mut e2e_entries: Vec<E2eRow> = Vec::with_capacity(thread_list.len());
    let mut compute_entries: Vec<ComputeRow> = Vec::with_capacity(thread_list.len());

    for &t in thread_list {
        // 1. End-to-end benchmark (CSV load + PTDF/LODF + dispatch + settlement + OLS).
        let cold_t0 = Instant::now();
        let cold_est = run_estimate_core(input, eia923, grid_opt, hours_opt, Some(t), n1, seed)?;
        let cold_ms = cold_t0.elapsed().as_secs_f64() * 1000.0;

        let mut warm_ms = Vec::with_capacity(runs);
        let mut last_est = cold_est;
        for _ in 0..runs {
            let wt = Instant::now();
            last_est = run_estimate_core(input, eia923, grid_opt, hours_opt, Some(t), n1, seed)?;
            warm_ms.push(wt.elapsed().as_secs_f64() * 1000.0);
        }
        let (med_ms, min_ms, max_ms) = median_of_slice(&warm_ms);
        let cost_val = extract_json_number(&last_est, "total_production_cost");
        let lmp_val = extract_json_number(&last_est, "load_weighted_lmp_mean");
        e2e_entries.push((
            t, cold_ms, warm_ms, med_ms, min_ms, max_ms, cost_val, lmp_val,
        ));

        // 2. Compute-only dispatch benchmark on preloaded grid + hourly profile.
        if let Some((ref grid, ref profile)) = preloaded_compute {
            let ann_cfg = AnnualDispatchConfig {
                num_threads: Some(t),
                sc_dcopf: sc_cfg.clone(),
                ..AnnualDispatchConfig::default()
            };
            let c_cold0 = Instant::now();
            let c_cold = run_annual_dispatch(grid, profile, &ann_cfg).map_err(|e| e.to_string())?;
            let c_cold_ms = c_cold0.elapsed().as_secs_f64() * 1000.0;
            let mut c_warm = Vec::with_capacity(runs);
            let mut last_ann = c_cold;
            for _ in 0..runs {
                let wt = Instant::now();
                last_ann =
                    run_annual_dispatch(grid, profile, &ann_cfg).map_err(|e| e.to_string())?;
                c_warm.push(wt.elapsed().as_secs_f64() * 1000.0);
            }
            let (c_med, c_min, c_max) = median_of_slice(&c_warm);
            compute_entries.push((
                t,
                c_cold_ms,
                c_warm,
                c_med,
                c_min,
                c_max,
                last_ann.total_production_cost,
                last_ann.system_lmp_moments.load_weighted_mean,
            ));
        }
    }

    let base_e2e_ms = e2e_entries
        .iter()
        .find(|e| e.0 == 1)
        .unwrap_or(&e2e_entries[0])
        .3;
    let base_cost = e2e_entries[0].6;
    let base_lmp = e2e_entries[0].7;

    let mut max_cost_diff = 0.0f64;
    let mut max_lmp_diff = 0.0f64;
    let mut best_e2e_ms = f64::INFINITY;
    let mut best_e2e_threads = e2e_entries[0].0;

    let mut e2e_json_rows = Vec::with_capacity(e2e_entries.len());
    for (t, cold_ms, warm_ms, med_ms, min_ms, max_ms, cost_opt, lmp_opt) in &e2e_entries {
        if *med_ms < best_e2e_ms {
            best_e2e_ms = *med_ms;
            best_e2e_threads = *t;
        }
        if let (Some(c0), Some(ct)) = (base_cost, *cost_opt) {
            max_cost_diff = max_cost_diff.max((c0 - ct).abs());
        }
        if let (Some(l0), Some(lt)) = (base_lmp, *lmp_opt) {
            max_lmp_diff = max_lmp_diff.max((l0 - lt).abs());
        }
        let speedup = if *med_ms > 0.0 {
            base_e2e_ms / *med_ms
        } else {
            1.0
        };
        let eff_pct = 100.0 * speedup / (*t as f64);
        e2e_json_rows.push(JsonValue::Object(vec![
            (String::from("threads"), JsonValue::Number(*t as f64)),
            (String::from("cold_ms"), JsonValue::Number(*cold_ms)),
            (String::from("warm_runs_ms"), json_num_array(warm_ms)),
            (String::from("median_ms"), JsonValue::Number(*med_ms)),
            (String::from("min_ms"), JsonValue::Number(*min_ms)),
            (String::from("max_ms"), JsonValue::Number(*max_ms)),
            (String::from("speedup_vs_1t"), JsonValue::Number(speedup)),
            (
                String::from("parallel_efficiency_pct"),
                JsonValue::Number(eff_pct),
            ),
        ]));
    }

    let mut report_fields = vec![
        (
            String::from("mode"),
            JsonValue::String(String::from("multi_threaded_scaling_benchmark")),
        ),
        (
            String::from("input"),
            match input {
                Some(p) => JsonValue::String(p.display().to_string()),
                None => JsonValue::Null,
            },
        ),
        (
            String::from("available_cpus"),
            JsonValue::Number(avail as f64),
        ),
        (String::from("runs"), JsonValue::Number(runs as f64)),
        (
            String::from("thread_list"),
            JsonValue::Array(
                thread_list
                    .iter()
                    .map(|&t| JsonValue::Number(t as f64))
                    .collect(),
            ),
        ),
        (
            String::from("single_thread_median_ms"),
            JsonValue::Number(base_e2e_ms),
        ),
        (
            String::from("best_multi_thread_median_ms"),
            JsonValue::Number(best_e2e_ms),
        ),
        (
            String::from("best_threads"),
            JsonValue::Number(best_e2e_threads as f64),
        ),
        (
            String::from("max_speedup_vs_1t"),
            JsonValue::Number(if best_e2e_ms > 0.0 {
                base_e2e_ms / best_e2e_ms
            } else {
                1.0
            }),
        ),
        (
            String::from("thread_determinism_cost_max_abs_diff"),
            JsonValue::Number(max_cost_diff),
        ),
        (
            String::from("thread_determinism_lmp_max_abs_diff"),
            JsonValue::Number(max_lmp_diff),
        ),
        (
            String::from("end_to_end_scaling"),
            JsonValue::Array(e2e_json_rows),
        ),
    ];

    if !compute_entries.is_empty() {
        let base_c_ms = compute_entries
            .iter()
            .find(|e| e.0 == 1)
            .unwrap_or(&compute_entries[0])
            .3;
        let c_base_cost = compute_entries[0].6;
        let mut best_c_ms = f64::INFINITY;
        let mut best_c_threads = compute_entries[0].0;
        let mut c_cost_diff = 0.0f64;
        let mut c_rows = Vec::with_capacity(compute_entries.len());
        for (t, cold_ms, warm_ms, med_ms, min_ms, max_ms, cost_val, _lmp_val) in &compute_entries {
            if *med_ms < best_c_ms {
                best_c_ms = *med_ms;
                best_c_threads = *t;
            }
            c_cost_diff = c_cost_diff.max((c_base_cost - *cost_val).abs());
            let speedup = if *med_ms > 0.0 {
                base_c_ms / *med_ms
            } else {
                1.0
            };
            let eff_pct = 100.0 * speedup / (*t as f64);
            c_rows.push(JsonValue::Object(vec![
                (String::from("threads"), JsonValue::Number(*t as f64)),
                (String::from("cold_ms"), JsonValue::Number(*cold_ms)),
                (String::from("warm_runs_ms"), json_num_array(warm_ms)),
                (String::from("median_ms"), JsonValue::Number(*med_ms)),
                (String::from("min_ms"), JsonValue::Number(*min_ms)),
                (String::from("max_ms"), JsonValue::Number(*max_ms)),
                (String::from("speedup_vs_1t"), JsonValue::Number(speedup)),
                (
                    String::from("parallel_efficiency_pct"),
                    JsonValue::Number(eff_pct),
                ),
            ]));
        }
        report_fields.push((
            String::from("compute_single_thread_median_ms"),
            JsonValue::Number(base_c_ms),
        ));
        report_fields.push((
            String::from("compute_best_multi_thread_median_ms"),
            JsonValue::Number(best_c_ms),
        ));
        report_fields.push((
            String::from("compute_best_threads"),
            JsonValue::Number(best_c_threads as f64),
        ));
        report_fields.push((
            String::from("compute_max_speedup_vs_1t"),
            JsonValue::Number(if best_c_ms > 0.0 {
                base_c_ms / best_c_ms
            } else {
                1.0
            }),
        ));
        report_fields.push((
            String::from("compute_determinism_cost_max_abs_diff"),
            JsonValue::Number(c_cost_diff),
        ));
        report_fields.push((
            String::from("compute_only_scaling"),
            JsonValue::Array(c_rows),
        ));
    }

    write_json_output(&JsonValue::Object(report_fields), output)
}

fn run_demo(threads_opt: Option<usize>) -> Result<(), String> {
    let total_start = Instant::now();
    let avail = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let threads_used = threads_opt.unwrap_or(avail).max(1);

    println!(
        "dcopf-rs {} — Pure Base Rust Power Grid Nodal Pricing & SC-DCOPF Demo",
        env!("CARGO_PKG_VERSION")
    );
    println!("Threads available: {avail} | Using: {threads_used}\n");

    // 1. IEEE 14-bus, IEEE 30-bus, Synthetic 300-bus base + N-1 SC-DCOPF.
    println!(
        "{:<16} {:>5} {:>6} {:>12} {:>12} {:>11} {:>11} {:>10}",
        "Grid", "Buses", "Lines", "Base Cost$", "N-1 Cost$", "LW LMP$", "Cong Rent$", "MS Err$"
    );
    println!("{}", "-".repeat(92));

    let g14 = ieee14().map_err(|e| e.to_string())?;
    let g30 = ieee30().map_err(|e| e.to_string())?;
    let g300 = synthetic_grid_300(&SyntheticGridConfig::default()).map_err(|e| e.to_string())?;

    for grid in [&g14, &g30, &g300] {
        let base_sol = solve_dcopf(grid, &ScDcOpfConfig::default()).map_err(|e| e.to_string())?;
        let n1_sol = solve_dcopf(
            grid,
            &ScDcOpfConfig {
                contingencies: ContingencySpec::AllNonIslanding,
                ..ScDcOpfConfig::default()
            },
        )
        .map_err(|e| e.to_string())?;
        println!(
            "{:<16} {:>5} {:>6} {:>12.2} {:>12.2} {:>11.4} {:>11.2} {:>10.2e}",
            grid.name,
            grid.buses.len(),
            grid.branches.iter().filter(|b| b.in_service).count(),
            base_sol.total_cost,
            n1_sol.total_cost,
            n1_sol.lmp.load_weighted_lmp,
            n1_sol.lmp.settlement.merchandising_surplus_settlement,
            n1_sol.audit.merchandising_surplus_error
        );
    }

    // 2. Parallel 8,760-hour annual dispatch on IEEE 14-bus with N-1 security & block bootstrap CI.
    println!("\n8,760-Hour Parallel Annual N-1 SC-DCOPF Dispatch (IEEE 14-bus):");
    let profile =
        HourlyProfile::generate_synthetic_year(&g14, 8_760, 2026).map_err(|e| e.to_string())?;
    let ann_cfg = AnnualDispatchConfig {
        num_threads: Some(threads_used),
        sc_dcopf: ScDcOpfConfig {
            contingencies: ContingencySpec::AllNonIslanding,
            ..ScDcOpfConfig::default()
        },
        bootstrap: Some(BootstrapConfig {
            num_replicates: 500,
            block_length_hours: 24,
            confidence_level: 0.95,
            seed: 2026_8760,
        }),
        ..AnnualDispatchConfig::default()
    };
    let ann = run_annual_dispatch(&g14, &profile, &ann_cfg).map_err(|e| e.to_string())?;
    let econ = analyze_annual_price_load_econometrics(&ann, &profile).map_err(|e| e.to_string())?;

    println!(
        "  Annual Production Cost : ${:.2} ({:.1} MWh served, {} congested hours)",
        ann.total_production_cost, ann.total_energy_served_mwh, ann.congested_hours
    );
    println!(
        "  Annual Congestion Rent : ${:.2}",
        ann.total_congestion_rent
    );
    println!(
        "  System Load-Wtd LMP    : ${:.4}/MWh (SD=${:.4}, P50=${:.4}, P95=${:.4}, Max=${:.4})",
        ann.system_lmp_moments.load_weighted_mean,
        ann.system_lmp_moments.load_weighted_std_dev,
        ann.system_lmp_moments.p50,
        ann.system_lmp_moments.p95,
        ann.system_lmp_moments.max
    );
    if let Some(ci) = ann.system_lmp_ci {
        println!(
            "  95% Circular Block CI  : [${:.4}, ${:.4}] (SE=${:.4}, 500 reps, 24h blocks)",
            ci.lower, ci.upper, ci.std_error
        );
    }
    println!(
        "  Price-Load OLS Slope   : {:.6} $/MWh per MW (CR1 t={:.2}, p={:.3e}, R^2={:.4})",
        econ.coefficients[1], econ.t_stats[1], econ.p_values[1], econ.r_squared
    );
    println!(
        "  8,760h Dispatch Time   : {:.2} ms ({} threads) | Total Demo Time: {:.2} ms",
        ann.elapsed_secs * 1000.0,
        ann.threads_used,
        total_start.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn execute(cmd: Command) -> Result<(), String> {
    match cmd {
        Command::Help => {
            print_usage();
            Ok(())
        }
        Command::Version => {
            println!("dcopf {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Estimate {
            input,
            eia923,
            output,
            grid,
            hours,
            threads,
            n1,
            seed,
        } => {
            let val = run_estimate_core(
                input.as_deref(),
                eia923.as_deref(),
                grid,
                hours,
                threads,
                n1,
                seed,
            )?;
            write_json_output(&val, output.as_deref())
        }
        Command::Parity {
            input,
            eia923,
            output,
            grid,
        } => run_parity(input.as_deref(), eia923.as_deref(), output.as_deref(), grid),
        Command::Bench {
            input,
            eia923,
            output,
            grid,
            hours,
            runs,
            threads,
            n1,
            seed,
        } => run_bench(
            input.as_deref(),
            eia923.as_deref(),
            output.as_deref(),
            grid,
            hours,
            runs,
            threads,
            n1,
            seed,
        ),
        Command::ScaleBench {
            input,
            eia923,
            output,
            grid,
            hours,
            runs,
            thread_list,
            n1,
            seed,
        } => run_scale_bench(
            input.as_deref(),
            eia923.as_deref(),
            output.as_deref(),
            grid,
            hours,
            runs,
            &thread_list,
            n1,
            seed,
        ),
        Command::Demo { threads } => run_demo(threads),
        Command::Ptdf {
            grid,
            compute_lodf,
            matrices,
            json,
        } => {
            let network = load_standard_grid(grid).map_err(|e| e.to_string())?;
            let ptdf =
                PtdfMatrix::compute(&network, &PtdfConfig::default()).map_err(|e| e.to_string())?;
            let lodf_opt = if compute_lodf {
                Some(
                    LodfMatrix::compute(&ptdf, &LodfConfig::default())
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            if json {
                let nrows = ptdf.matrix.nrows();
                let ncols = ptdf.matrix.ncols();
                let mut fields = vec![
                    (
                        String::from("grid"),
                        JsonValue::String(grid.as_str().into()),
                    ),
                    (String::from("branches"), JsonValue::Number(nrows as f64)),
                    (String::from("buses"), JsonValue::Number(ncols as f64)),
                    (
                        String::from("slack_index"),
                        JsonValue::Number(ptdf.slack_index as f64),
                    ),
                    (
                        String::from("max_solve_residual"),
                        JsonValue::Number(ptdf.max_solve_residual),
                    ),
                ];
                if matrices {
                    let raw_h = ptdf.matrix.as_slice();
                    let h_rows: Vec<JsonValue> = (0..nrows)
                        .map(|r| json_num_array(&raw_h[r * ncols..(r + 1) * ncols]))
                        .collect();
                    fields.push((String::from("ptdf_matrix"), JsonValue::Array(h_rows)));
                }
                if let Some(ref lodf) = lodf_opt {
                    fields.push((
                        String::from("islanding_branches"),
                        JsonValue::Number(lodf.is_islanding.iter().filter(|&&b| b).count() as f64),
                    ));
                    if matrices {
                        let flags: Vec<JsonValue> = lodf
                            .is_islanding
                            .iter()
                            .map(|&b| JsonValue::Bool(b))
                            .collect();
                        fields.push((String::from("is_islanding"), JsonValue::Array(flags)));
                        let raw_l = lodf.matrix.as_slice();
                        let l_rows: Vec<JsonValue> = (0..nrows)
                            .map(|r| json_num_array(&raw_l[r * nrows..(r + 1) * nrows]))
                            .collect();
                        fields.push((String::from("lodf_matrix"), JsonValue::Array(l_rows)));
                    }
                }
                println!("{}", JsonValue::Object(fields).to_json_string());
            } else {
                println!(
                    "Grid: {} | PTDF: {}x{} | max residual: {:.3e}",
                    grid.as_str(),
                    ptdf.matrix.nrows(),
                    ptdf.matrix.ncols(),
                    ptdf.max_solve_residual
                );
            }
            Ok(())
        }
        Command::Solve {
            grid,
            n1,
            method,
            formulation,
            json,
        } => {
            let network = load_standard_grid(grid).map_err(|e| e.to_string())?;
            let mut cfg = ScDcOpfConfig {
                formulation,
                contingencies: if n1 {
                    ContingencySpec::AllNonIslanding
                } else {
                    ContingencySpec::None
                },
                ..ScDcOpfConfig::default()
            };
            cfg.lp.method = method;
            let sol = solve_dcopf(&network, &cfg).map_err(|e| e.to_string())?;
            if json {
                let obj = JsonValue::Object(vec![
                    (
                        String::from("grid"),
                        JsonValue::String(grid.as_str().into()),
                    ),
                    (
                        String::from("total_cost"),
                        JsonValue::Number(sol.total_cost),
                    ),
                    (
                        String::from("system_energy_lmp"),
                        JsonValue::Number(sol.lmp.system_energy_price),
                    ),
                    (
                        String::from("load_weighted_lmp"),
                        JsonValue::Number(sol.lmp.load_weighted_lmp),
                    ),
                    (
                        String::from("congestion_rent"),
                        JsonValue::Number(sol.lmp.settlement.merchandising_surplus_settlement),
                    ),
                    (
                        String::from("ms_error"),
                        JsonValue::Number(sol.audit.merchandising_surplus_error),
                    ),
                    (
                        String::from("pb_error"),
                        JsonValue::Number(sol.audit.power_balance_error_mw),
                    ),
                    (
                        String::from("lp_iters"),
                        JsonValue::Number(sol.total_lp_iterations as f64),
                    ),
                ]);
                println!("{}", obj.to_json_string());
            } else {
                println!(
                    "Grid: {} | Cost: ${:.4}/h | Load-Weighted LMP: ${:.4}/MWh | Congestion Rent: ${:.4}/h",
                    grid.as_str(),
                    sol.total_cost,
                    sol.lmp.load_weighted_lmp,
                    sol.lmp.settlement.merchandising_surplus_settlement
                );
            }
            Ok(())
        }
        Command::Annual {
            grid,
            hours,
            threads,
            n1,
            seed,
            json,
        } => {
            let network = load_standard_grid(grid).map_err(|e| e.to_string())?;
            let profile = HourlyProfile::generate_synthetic_year(&network, hours, seed)
                .map_err(|e| e.to_string())?;
            let mut cfg = AnnualDispatchConfig {
                num_threads: threads,
                ..AnnualDispatchConfig::default()
            };
            cfg.sc_dcopf.contingencies = if n1 {
                ContingencySpec::AllNonIslanding
            } else {
                ContingencySpec::None
            };
            let res = run_annual_dispatch(&network, &profile, &cfg).map_err(|e| e.to_string())?;
            if json {
                let obj = JsonValue::Object(vec![
                    (
                        String::from("grid"),
                        JsonValue::String(grid.as_str().into()),
                    ),
                    (
                        String::from("hours"),
                        JsonValue::Number(res.num_hours as f64),
                    ),
                    (
                        String::from("threads"),
                        JsonValue::Number(res.threads_used as f64),
                    ),
                    (
                        String::from("total_production_cost"),
                        JsonValue::Number(res.total_production_cost),
                    ),
                    (
                        String::from("load_weighted_lmp"),
                        JsonValue::Number(res.system_lmp_moments.load_weighted_mean),
                    ),
                    (
                        String::from("elapsed_secs"),
                        JsonValue::Number(res.elapsed_secs),
                    ),
                ]);
                println!("{}", obj.to_json_string());
            } else {
                println!(
                    "Grid: {} | Hours: {} | Threads: {} | Total Cost: ${:.2} | Mean LMP: ${:.2}/MWh | Elapsed: {:.3}s",
                    grid.as_str(),
                    res.num_hours,
                    res.threads_used,
                    res.total_production_cost,
                    res.system_lmp_moments.load_weighted_mean,
                    res.elapsed_secs
                );
            }
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    match parse_args(&args).and_then(execute) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
