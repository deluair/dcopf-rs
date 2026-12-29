#!/usr/bin/env python3
"""Compare Rust (--release) dcopf CLI vs independent Python SciPy/HiGHS oracle.

Checks exact numerical parity (target <= 1e-8) across:
  1. IEEE 14-bus full PTDF (20x14), N-1 LODF (20x20), base DC-OPF, N-1 SC-DCOPF
  2. IEEE 30-bus full PTDF (41x30), N-1 LODF (41x41), base DC-OPF, N-1 SC-DCOPF
  3. parity.csv (168h IEEE 30-bus dispatch + settlement + OLS econometrics)
  4. scale.csv (8,760h IEEE 30-bus dispatch + settlement + OLS econometrics + speedup)
  5. Real U.S. EIA Form 860/923 empirical calibration on IEEE 30 & IEEE 118 (if $REAL_DATA_DIR set)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOL = 1e-8


def find_rust_bin() -> Path:
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "dcopf")
    candidates.append(Path("target/release/dcopf"))
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(f"dcopf release binary not found in {candidates}")


def run_json_cmd(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\nstderr:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def max_abs_diff(a: Any, b: Any) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    return float(np.max(np.abs(arr_a - arr_b))) if arr_a.size else 0.0


def max_rel_diff(a: Any, b: Any) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    denom = np.maximum(1.0, np.abs(arr_b))
    return float(np.max(np.abs(arr_a - arr_b) / denom)) if arr_a.size else 0.0


def check_scalar(
    checks: dict[str, Any],
    key: str,
    rust_val: float,
    py_val: float,
    tol: float = TOL,
    use_rel_for_large: bool = False,
) -> None:
    abs_d = abs(float(rust_val) - float(py_val))
    rel_d = abs_d / max(1.0, abs(float(py_val)))
    metric = rel_d if use_rel_for_large else abs_d
    checks[key] = {
        "rust": float(rust_val),
        "python": float(py_val),
        "abs_diff": abs_d,
        "rel_diff": rel_d,
        "pass": bool(metric <= tol),
    }


def compare_dcopf_block(rust_blk: dict[str, Any], py_blk: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in (
        "total_cost",
        "system_energy_price",
        "load_weighted_lmp",
        "min_lmp",
        "max_lmp",
        "total_load_payment",
        "total_generator_revenue",
        "producer_surplus",
        "congestion_rent",
        "merchandising_surplus_shadow",
    ):
        check_scalar(out, field, rust_blk[field], py_blk[field])

    for vec_field in ("dispatch_mw", "branch_flows_mw", "nodal_lmps", "nodal_congestion"):
        if vec_field in rust_blk and vec_field in py_blk:
            ad = max_abs_diff(rust_blk[vec_field], py_blk[vec_field])
            rd = max_rel_diff(rust_blk[vec_field], py_blk[vec_field])
            out[vec_field] = {
                "max_abs_diff": ad,
                "max_rel_diff": rd,
                "pass": bool(ad <= TOL),
            }
    return out


def compare_ols_block(rust_ols: dict[str, Any], py_ols: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in ("r_squared", "adj_r_squared", "f_stat", "f_p_value", "wald_chi2_stat", "wald_chi2_p_value"):
        # Large test stats (e.g. F > 1000) scale with magnitude; check rel_diff <= 1e-8
        use_rel = field in {"f_stat", "wald_chi2_stat"}
        check_scalar(out, field, rust_ols[field], py_ols[field], use_rel_for_large=use_rel)
    for vec_field in ("coefficients", "se_analytic", "se_hc1_sandwich", "se_newey_west_hac", "t_stats", "p_values"):
        ad = max_abs_diff(rust_ols[vec_field], py_ols[vec_field])
        rd = max_rel_diff(rust_ols[vec_field], py_ols[vec_field])
        use_rel = vec_field == "t_stats"
        out[vec_field] = {
            "max_abs_diff": ad,
            "max_rel_diff": rd,
            "pass": bool((rd if use_rel else ad) <= TOL),
        }
    if "se_cluster_cr1" in rust_ols and "se_cluster_cr1" in py_ols:
        ad = max_abs_diff(rust_ols["se_cluster_cr1"], py_ols["se_cluster_cr1"])
        rd = max_rel_diff(rust_ols["se_cluster_cr1"], py_ols["se_cluster_cr1"])
        out["se_cluster_cr1"] = {
            "max_abs_diff": ad,
            "max_rel_diff": rd,
            "pass": bool(ad <= TOL),
        }
    return out


def compare_hourly_block(rust_blk: dict[str, Any], py_blk: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # For multi-hour sums over 8,760h (~$5e7 total), exact IEEE-754 relative error <= 1e-8
    # (and per-hour mean prices / moments checked strictly on abs_diff <= 1e-8).
    for field in ("total_production_cost", "total_load_payment", "total_congestion_rent", "total_energy_served_mwh"):
        check_scalar(out, field, rust_blk[field], py_blk[field], use_rel_for_large=True)
    for field in ("load_weighted_lmp_mean", "load_weighted_lmp_std", "lmp_min", "lmp_p50", "lmp_max"):
        check_scalar(out, field, rust_blk[field], py_blk[field], use_rel_for_large=False)
    out["congested_hours"] = {
        "rust": int(rust_blk["congested_hours"]),
        "python": int(py_blk["congested_hours"]),
        "abs_diff": abs(int(rust_blk["congested_hours"]) - int(py_blk["congested_hours"])),
        "pass": int(rust_blk["congested_hours"]) == int(py_blk["congested_hours"]),
    }
    if "price_load_ols" in rust_blk and "price_load_ols" in py_blk:
        out["price_load_ols"] = compare_ols_block(rust_blk["price_load_ols"], py_blk["price_load_ols"])
    return out


def all_passed(node: Any) -> tuple[bool, list[str]]:
    failures: list[str] = []

    def walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            if "pass" in obj and isinstance(obj["pass"], bool):
                if not obj["pass"]:
                    failures.append(path)
            else:
                for k, v in obj.items():
                    walk(v, f"{path}.{k}" if path else k)

    walk(node, "")
    return (len(failures) == 0), failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Rust dcopf CLI vs Python SciPy/HiGHS oracle")
    parser.add_argument("--parity-csv", type=Path, default=Path("benchmarks/data/parity.csv"))
    parser.add_argument("--scale-csv", type=Path, default=Path("benchmarks/data/scale.csv"))
    parser.add_argument("--python-results", type=Path, default=Path("benchmarks/python_results.json"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--reuse-python", action="store_true", help="Reuse existing python_results.json instead of rerunning bench_python.py")
    args = parser.parse_args()

    rust_bin = find_rust_bin()
    bench_py_script = Path(__file__).resolve().parent / "bench_python.py"

    if not args.reuse_python:
        proc = subprocess.run(
            [
                sys.executable,
                str(bench_py_script),
                "--parity-csv", str(args.parity_csv),
                "--scale-csv", str(args.scale_csv),
                "--runs", str(args.runs),
                "--output", str(args.python_results),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"bench_python.py failed:\n{proc.stderr}")

    py_res = json.loads(args.python_results.read_text(encoding="utf-8"))

    # Run Rust CLI commands (both multi-thread and apples-to-apples 1-thread benchmarks)
    rust_ptdf14 = run_json_cmd([str(rust_bin), "ptdf", "--grid", "ieee14", "--lodf", "--matrices", "--json"])
    rust_ptdf30 = run_json_cmd([str(rust_bin), "ptdf", "--grid", "ieee30", "--lodf", "--matrices", "--json"])
    rust_parity = run_json_cmd([str(rust_bin), "parity", "--input", str(args.parity_csv)])
    rust_bench_parity = run_json_cmd([str(rust_bin), "bench", "--input", str(args.parity_csv), "--runs", str(args.runs)])
    rust_bench_parity_1t = run_json_cmd([str(rust_bin), "bench", "--input", str(args.parity_csv), "--runs", str(args.runs), "--threads", "1"])
    rust_bench_scale = run_json_cmd([str(rust_bin), "bench", "--input", str(args.scale_csv), "--runs", str(args.runs)])
    rust_bench_scale_1t = run_json_cmd([str(rust_bin), "bench", "--input", str(args.scale_csv), "--runs", str(args.runs), "--threads", "1"])

    # 1. Matrix-level PTDF & LODF + single-period base/N-1 SC-DCOPF parity
    checks: dict[str, Any] = {}
    for gname, r_ptdf, r_par_blk in (
        ("ieee14", rust_ptdf14, rust_parity["ieee14"]),
        ("ieee30", rust_ptdf30, rust_parity["ieee30"]),
    ):
        p_blk = py_res[gname]
        ptdf_ad = max_abs_diff(r_ptdf["ptdf_matrix"], p_blk["ptdf_matrix"])
        lodf_ad = max_abs_diff(r_ptdf["lodf_matrix"], p_blk["lodf_matrix"])
        isl_match = list(r_ptdf["is_islanding"]) == list(p_blk["is_islanding"])
        checks[gname] = {
            "ptdf_matrix": {"max_abs_diff": ptdf_ad, "shape": [r_ptdf["branches"], r_ptdf["buses"]], "pass": bool(ptdf_ad <= TOL)},
            "lodf_matrix": {"max_abs_diff": lodf_ad, "shape": [r_ptdf["branches"], r_ptdf["branches"]], "pass": bool(lodf_ad <= TOL)},
            "is_islanding": {"rust_count": sum(r_ptdf["is_islanding"]), "python_count": sum(p_blk["is_islanding"]), "pass": isl_match},
            "base_dcopf": compare_dcopf_block(r_par_blk["base_dcopf"], p_blk["base_dcopf"]),
            "n1_sc_dcopf": compare_dcopf_block(r_par_blk["n1_sc_dcopf"], p_blk["n1_sc_dcopf"]),
        }

    # 2. Hourly parity.csv and scale.csv dispatch + settlement + OLS parity
    checks["parity_csv"] = compare_hourly_block(rust_bench_parity["estimates"], py_res["parity"])
    checks["scale_csv"] = compare_hourly_block(rust_bench_scale["estimates"], py_res["scale"])
    checks["scale_csv_1t_vs_mt_determinism"] = {
        "cost_abs_diff": abs(
            float(rust_bench_scale_1t["estimates"]["total_production_cost"])
            - float(rust_bench_scale["estimates"]["total_production_cost"])
        ),
        "lmp_mean_abs_diff": abs(
            float(rust_bench_scale_1t["estimates"]["load_weighted_lmp_mean"])
            - float(rust_bench_scale["estimates"]["load_weighted_lmp_mean"])
        ),
        "pass": bool(
            abs(
                float(rust_bench_scale_1t["estimates"]["total_production_cost"])
                - float(rust_bench_scale["estimates"]["total_production_cost"])
            )
            <= TOL
            and abs(
                float(rust_bench_scale_1t["estimates"]["load_weighted_lmp_mean"])
                - float(rust_bench_scale["estimates"]["load_weighted_lmp_mean"])
            )
            <= TOL
        ),
    }

    # 3. Real EIA Form 860/923 empirical calibration parity (if present)
    if "eia_real" in py_res:
        p860 = py_res["eia_real"]["source_860"]
        p923 = py_res["eia_real"]["source_923"]
        eia_checks: dict[str, Any] = {}
        for gname in ("ieee30", "ieee118"):
            r_eia = run_json_cmd([
                str(rust_bin), "parity",
                "--input", p860,
                "--eia923", p923,
                "--grid", gname,
            ])["input_parity"]
            p_eia = py_res["eia_real"][gname]
            eia_checks[gname] = {
                "calibrated_units": {
                    "rust": int(r_eia["calibrated_units"]),
                    "python": int(p_eia["calibrated_units"]),
                    "pass": int(r_eia["calibrated_units"]) == int(p_eia["calibrated_units"]),
                },
                "weighted_mean_mc": {
                    "rust": float(r_eia["weighted_mean_mc"]),
                    "python": float(p_eia["weighted_mean_mc"]),
                    "abs_diff": abs(float(r_eia["weighted_mean_mc"]) - float(p_eia["weighted_mean_mc"])),
                    "pass": abs(float(r_eia["weighted_mean_mc"]) - float(p_eia["weighted_mean_mc"])) <= TOL,
                },
                "base_dcopf": compare_dcopf_block(r_eia["grid_parity"]["base_dcopf"], p_eia["base_dcopf"]),
                "n1_sc_dcopf": compare_dcopf_block(r_eia["grid_parity"]["n1_sc_dcopf"], p_eia["n1_sc_dcopf"]),
            }
        checks["eia_real"] = eia_checks

    passed, failures = all_passed(checks)

    rust_par_ms = float(rust_bench_parity["median_ms"])
    rust_par_1t_ms = float(rust_bench_parity_1t["median_ms"])
    py_par_ms = float(py_res["parity"]["elapsed_ms"])
    rust_scale_ms = float(rust_bench_scale["median_ms"])
    rust_scale_1t_ms = float(rust_bench_scale_1t["median_ms"])
    py_scale_ms = float(py_res["scale"]["median_ms"])

    summary = {
        "tolerance": TOL,
        "overall_pass": passed,
        "failed_checks": failures,
        "rust_binary": str(rust_bin),
        "timings": {
            "parity_csv": {
                "hours": int(py_res["parity"]["hours"]),
                "rust_1t_median_ms": round(rust_par_1t_ms, 3),
                "rust_median_ms": round(rust_par_ms, 3),
                "rust_cold_ms": round(float(rust_bench_parity["cold_ms"]), 3),
                "python_ms": round(py_par_ms, 3),
                "speedup_1t_python_over_rust": round(py_par_ms / rust_par_1t_ms, 2) if rust_par_1t_ms > 0 else None,
                "speedup_python_over_rust": round(py_par_ms / rust_par_ms, 2) if rust_par_ms > 0 else None,
            },
            "scale_csv": {
                "hours": int(py_res["scale"]["hours"]),
                "rust_threads": int(rust_bench_scale["threads"]),
                "rust_1t_median_ms": round(rust_scale_1t_ms, 3),
                "rust_1t_runs_ms": [round(float(x), 3) for x in rust_bench_scale_1t["warm_runs_ms"]],
                "rust_median_ms": round(rust_scale_ms, 3),
                "rust_cold_ms": round(float(rust_bench_scale["cold_ms"]), 3),
                "rust_runs_ms": [round(float(x), 3) for x in rust_bench_scale["warm_runs_ms"]],
                "python_median_ms": round(py_scale_ms, 3),
                "python_runs_ms": [round(float(x), 3) for x in py_res["scale"]["runs_ms"]],
                "python_peak_rss_mb": round(float(py_res["peak_rss_mb"]), 2),
                "speedup_1t_python_over_rust": round(py_scale_ms / rust_scale_1t_ms, 2) if rust_scale_1t_ms > 0 else None,
                "speedup_python_over_rust": round(py_scale_ms / rust_scale_ms, 2) if rust_scale_ms > 0 else None,
            },
        },
        "max_errors_headline": {
            "ieee14_ptdf_max_abs_diff": checks["ieee14"]["ptdf_matrix"]["max_abs_diff"],
            "ieee14_lodf_max_abs_diff": checks["ieee14"]["lodf_matrix"]["max_abs_diff"],
            "ieee14_base_cost_abs_diff": checks["ieee14"]["base_dcopf"]["total_cost"]["abs_diff"],
            "ieee14_base_dispatch_max_abs_diff": checks["ieee14"]["base_dcopf"]["dispatch_mw"]["max_abs_diff"],
            "ieee14_base_lmp_max_abs_diff": checks["ieee14"]["base_dcopf"]["nodal_lmps"]["max_abs_diff"],
            "ieee14_n1_cost_abs_diff": checks["ieee14"]["n1_sc_dcopf"]["total_cost"]["abs_diff"],
            "ieee14_n1_lmp_max_abs_diff": checks["ieee14"]["n1_sc_dcopf"]["nodal_lmps"]["max_abs_diff"],
            "ieee30_ptdf_max_abs_diff": checks["ieee30"]["ptdf_matrix"]["max_abs_diff"],
            "ieee30_lodf_max_abs_diff": checks["ieee30"]["lodf_matrix"]["max_abs_diff"],
            "ieee30_base_cost_abs_diff": checks["ieee30"]["base_dcopf"]["total_cost"]["abs_diff"],
            "ieee30_base_dispatch_max_abs_diff": checks["ieee30"]["base_dcopf"]["dispatch_mw"]["max_abs_diff"],
            "ieee30_base_lmp_max_abs_diff": checks["ieee30"]["base_dcopf"]["nodal_lmps"]["max_abs_diff"],
            "ieee30_n1_cost_abs_diff": checks["ieee30"]["n1_sc_dcopf"]["total_cost"]["abs_diff"],
            "ieee30_n1_lmp_max_abs_diff": checks["ieee30"]["n1_sc_dcopf"]["nodal_lmps"]["max_abs_diff"],
            "parity_csv_cost_rel_diff": checks["parity_csv"]["total_production_cost"]["rel_diff"],
            "parity_csv_lmp_mean_abs_diff": checks["parity_csv"]["load_weighted_lmp_mean"]["abs_diff"],
            "scale_csv_cost_rel_diff": checks["scale_csv"]["total_production_cost"]["rel_diff"],
            "scale_csv_lmp_mean_abs_diff": checks["scale_csv"]["load_weighted_lmp_mean"]["abs_diff"],
        },
        "checks": checks,
    }
    print(json.dumps(summary, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
