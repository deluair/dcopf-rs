//! CLI end-to-end integration tests for `dcopf-cli`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_dcopf")
}

fn temp_file(name: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    env::temp_dir().join(format!("dcopf_cli_test_{pid}_{id}_{name}"))
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("failed to execute dcopf binary")
}

#[test]
fn cli_help_and_version_succeed() {
    for args in [&[][..], &["help"], &["--help"], &["-h"]] {
        let out = run_cli(args);
        assert!(out.status.success(), "help failed for {args:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("USAGE:"));
        assert!(stdout.contains("estimate"));
        assert!(stdout.contains("parity"));
        assert!(stdout.contains("bench"));
        assert!(stdout.contains("demo"));
    }

    for args in [&["version"][..], &["--version"], &["-V"]] {
        let out = run_cli(args);
        assert!(out.status.success(), "version failed for {args:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("dcopf "));
    }
}

#[test]
fn cli_demo_succeeds_and_prints_grid_results() {
    let out = run_cli(&["demo", "--threads", "2"]);
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("IEEE 14-bus"));
    assert!(stdout.contains("IEEE 30-bus"));
    assert!(stdout.contains("Synthetic 300-bus"));
    assert!(stdout.contains("8,760-Hour Parallel Annual N-1 SC-DCOPF Dispatch"));
    assert!(stdout.contains("Annual Production Cost"));
}

#[test]
fn cli_estimate_default_and_json_file_output() {
    let out_file = temp_file("estimate_default.json");
    let out_str = out_file.to_string_lossy().to_string();
    let out = run_cli(&[
        "estimate",
        "--grid",
        "ieee14",
        "--hours",
        "24",
        "--threads",
        "2",
        "--n1",
        "--output",
        &out_str,
    ]);
    assert!(
        out.status.success(),
        "estimate failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let file_json = fs::read_to_string(&out_file).expect("missing estimate output file");
    let _ = fs::remove_file(&out_file);
    assert!(file_json.contains("\"mode\": \"standard_grid_annual_dispatch\""));
    assert!(file_json.contains("\"hours\": 24"));
    assert!(file_json.contains("\"total_production_cost\""));
    assert!(file_json.contains("\"price_load_ols\""));
}

#[test]
fn cli_estimate_with_hourly_and_tabular_csv_inputs() {
    // 1. Hourly profile CSV input.
    let hourly_csv = temp_file("hourly.csv");
    let hourly_out = temp_file("hourly_out.json");
    fs::write(
        &hourly_csv,
        "hour,load_scale,solar_cf,wind_cf\n0,0.85,0.0,0.5\n1,0.95,0.4,0.6\n2,1.10,0.8,0.4\n3,1.00,0.2,0.7\n",
    )
    .unwrap();

    let out1 = run_cli(&[
        "estimate",
        "--input",
        &hourly_csv.to_string_lossy(),
        "--grid",
        "ieee14",
        "--threads",
        "2",
        "--output",
        &hourly_out.to_string_lossy(),
    ]);
    assert!(
        out1.status.success(),
        "hourly estimate failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let json1 = fs::read_to_string(&hourly_out).unwrap();
    assert!(json1.contains("\"mode\": \"hourly_profile_dispatch\""));
    assert!(json1.contains("\"hours\": 4"));
    let _ = fs::remove_file(&hourly_csv);
    let _ = fs::remove_file(&hourly_out);

    // 2. Generic tabular OLS CSV input.
    let tab_csv = temp_file("tabular.csv");
    fs::write(
        &tab_csv,
        "y,x1,x2\n5.1,1.0,0.5\n7.2,2.0,1.0\n8.9,3.0,0.5\n11.1,4.0,1.5\n13.0,5.0,1.0\n15.2,6.0,2.0\n",
    )
    .unwrap();
    let out2 = run_cli(&["estimate", "--input", &tab_csv.to_string_lossy()]);
    assert!(
        out2.status.success(),
        "tabular estimate failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    assert!(stdout2.contains("\"mode\": \"tabular_ols_inference\""));
    assert!(stdout2.contains("\"r_squared\""));
    let _ = fs::remove_file(&tab_csv);
}

#[test]
fn cli_parity_passes_1e8_check() {
    let out_file = temp_file("parity.json");
    let out = run_cli(&["parity", "--output", &out_file.to_string_lossy()]);
    assert!(
        out.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = fs::read_to_string(&out_file).unwrap();
    let _ = fs::remove_file(&out_file);

    assert!(json.contains("\"ieee14\""));
    assert!(json.contains("\"ieee30\""));
    assert!(json.contains("\"parity_pass_1e8\": true"));
    assert!(!json.contains("\"parity_pass_1e8\": false"));
}

#[test]
fn cli_bench_reports_cold_and_warm_median_timings() {
    let out_file = temp_file("bench.json");
    let out = run_cli(&[
        "bench",
        "--grid",
        "ieee14",
        "--hours",
        "24",
        "--runs",
        "2",
        "--threads",
        "2",
        "--output",
        &out_file.to_string_lossy(),
    ]);
    assert!(
        out.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = fs::read_to_string(&out_file).unwrap();
    let _ = fs::remove_file(&out_file);

    assert!(json.contains("\"cold_ms\""));
    assert!(json.contains("\"median_ms\""));
    assert!(json.contains("\"scale_ms_median\""));
    assert!(json.contains("\"threads_scaling\""));
    assert!(json.contains("\"threads_1_ms\""));
    assert!(json.contains("\"threads_n_ms\""));
    assert!(json.contains("\"warm_runs_ms\""));
    assert!(json.contains("\"runs\": 2"));
}

#[test]
fn cli_ptdf_solve_and_annual_subcommands_succeed() {
    let p_out = run_cli(&["ptdf", "--grid", "ieee14", "--lodf", "--matrices", "--json"]);
    assert!(p_out.status.success());
    let p_str = String::from_utf8_lossy(&p_out.stdout);
    assert!(p_str.contains("\"ptdf_matrix\""));
    assert!(p_str.contains("\"lodf_matrix\""));

    let s_out = run_cli(&[
        "solve",
        "--grid",
        "ieee14",
        "--n1",
        "--method",
        "simplex",
        "--formulation",
        "ptdf",
        "--json",
    ]);
    assert!(s_out.status.success());
    let s_str = String::from_utf8_lossy(&s_out.stdout);
    assert!(s_str.contains("\"total_cost\""));
    assert!(s_str.contains("\"congestion_rent\""));

    let a_out = run_cli(&[
        "annual",
        "--grid",
        "ieee14",
        "--hours",
        "24",
        "--threads",
        "2",
        "--json",
    ]);
    assert!(a_out.status.success());
    let a_str = String::from_utf8_lossy(&a_out.stdout);
    assert!(a_str.contains("\"hours\":24"));
    assert!(a_str.contains("\"total_production_cost\""));
}

#[test]
fn cli_scale_bench_reports_1_2_4_8_threads_and_determinism() {
    let out_file = temp_file("scale_bench.json");
    let out = run_cli(&[
        "scale-bench",
        "--grid",
        "ieee14",
        "--hours",
        "48",
        "--runs",
        "1",
        "--thread-list",
        "1,2,4,8",
        "--output",
        &out_file.to_string_lossy(),
    ]);
    assert!(
        out.status.success(),
        "scale-bench failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = fs::read_to_string(&out_file).expect("missing scale-bench output file");
    let _ = fs::remove_file(&out_file);

    assert!(json.contains("\"mode\": \"multi_threaded_scaling_benchmark\""));
    assert!(json.contains("\"single_thread_median_ms\""));
    assert!(json.contains("\"max_speedup_vs_1t\""));
    assert!(json.contains("\"end_to_end_scaling\""));
    assert!(json.contains("\"compute_only_scaling\""));
    assert!(json.contains("\"threads\": 1"));
    assert!(json.contains("\"threads\": 2"));
    assert!(json.contains("\"threads\": 4"));
    assert!(json.contains("\"threads\": 8"));
    assert!(json.contains("\"thread_determinism_cost_max_abs_diff\": 0"));
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_codes() {
    let invalid_invocations: &[&[&str]] = &[
        &["unknown_subcommand"],
        &["estimate", "--unknown-flag"],
        &["estimate", "--grid", "ieee999"],
        &["estimate", "--hours", "0"],
        &["estimate", "--hours", "abc"],
        &["estimate", "--threads", "0"],
        &["bench", "--runs", "0"],
        &["estimate", "--input"],
        &["estimate", "--input", "/nonexistent_dcopf_input_999.csv"],
        &["solve", "--method", "invalid_solver"],
        &["solve", "--formulation", "invalid_form"],
        &["parity", "--input", "/nonexistent_dcopf_parity_999.csv"],
    ];

    for args in invalid_invocations {
        let out = run_cli(args);
        assert!(
            !out.status.success(),
            "expected non-zero exit code for {args:?}, got success"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected error diagnostic on stderr for {args:?}, got: {stderr}"
        );
    }
}
