//! Stage 6 comprehensive integration, property, invariance, finite-difference,
//! Monte Carlo, and edge-case test suite for `dcopf-core` (32 tests).

use std::collections::HashMap;
use std::env;
use std::f64::consts::PI;
use std::path::PathBuf;

use dcopf_core::{
    apply_eia_calibration, calibrate_eia_fleet, chi2_cdf, chi2_sf, decompose_lmp,
    estimate_ols_inference, f_cdf, f_sf, ieee14, ieee30, load_eia860_csv, load_eia923_csv,
    log_sum_exp, normal_cdf, permutation_test_two_sample, run_annual_dispatch, solve_dcopf,
    solve_lp, solve_multi_period, student_t_cdf, student_t_inv_cdf, verify_merchandising_surplus,
    AnnualDispatchConfig, BootstrapConfig, Branch, BridgeLinePolicy, Bus, BusType, ContingencySpec,
    CooTriplet, CostCurve, CscMatrix, CsvTable, DcOpfFormulation, DcopfError, DenseMatrix,
    DispatchMode, FuelPriceAssumption, Generator, HourlyProfile, LinearConstraint, LmpInput,
    LodfConfig, LodfMatrix, LossModel, LpConfig, LpMethod, LpProblem, LpStatus, MultiPeriodConfig,
    MultiPeriodProblem, OrderingMethod, PiecewiseSegment, PowerGrid, PtdfConfig, PtdfMatrix,
    ReferenceHub, ScDcOpfConfig, Sense, SparseCholesky, SparseLu, StorageUnit, SusceptanceConfig,
    SusceptanceModel, VarBound, WeightedStats, WelfordStats, Xoshiro256PlusPlus,
};

fn assert_close(actual: f64, expected: f64, abs_tol: f64, rel_tol: f64, label: &str) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{label}: non-finite comparison actual={actual}, expected={expected}"
    );
    let diff = (actual - expected).abs();
    let bound = abs_tol + rel_tol * expected.abs();
    assert!(
        diff <= bound,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > bound={bound:.3e}"
    );
}

fn three_bus_triangle_grid(rate_13: f64) -> PowerGrid {
    PowerGrid {
        name: String::from("Three-Bus Symmetric Triangle"),
        base_mva: 100.0,
        buses: vec![
            Bus {
                id: 1,
                name: String::from("Bus1"),
                bus_type: BusType::Pv,
                pd_mw: 0.0,
                base_kv: 230.0,
                area: 1,
            },
            Bus {
                id: 2,
                name: String::from("Bus2"),
                bus_type: BusType::Pv,
                pd_mw: 0.0,
                base_kv: 230.0,
                area: 1,
            },
            Bus {
                id: 3,
                name: String::from("Bus3Slack"),
                bus_type: BusType::Slack,
                pd_mw: 90.0,
                base_kv: 230.0,
                area: 1,
            },
        ],
        branches: vec![
            Branch {
                id: 1,
                from_bus: 1,
                to_bus: 2,
                r_pu: 0.01,
                x_pu: 0.1,
                tap_ratio: 1.0,
                shift_deg: 0.0,
                rate_a_mw: 200.0,
                rate_b_mw: 200.0,
                rate_c_mw: 200.0,
                in_service: true,
            },
            Branch {
                id: 2,
                from_bus: 1,
                to_bus: 3,
                r_pu: 0.01,
                x_pu: 0.1,
                tap_ratio: 1.0,
                shift_deg: 0.0,
                rate_a_mw: rate_13,
                rate_b_mw: rate_13,
                rate_c_mw: rate_13,
                in_service: true,
            },
            Branch {
                id: 3,
                from_bus: 2,
                to_bus: 3,
                r_pu: 0.01,
                x_pu: 0.1,
                tap_ratio: 1.0,
                shift_deg: 0.0,
                rate_a_mw: 200.0,
                rate_b_mw: 200.0,
                rate_c_mw: 200.0,
                in_service: true,
            },
        ],
        generators: vec![
            Generator {
                id: 1,
                bus_id: 1,
                fuel_type: String::from("COAL"),
                p_min_mw: 0.0,
                p_max_mw: 100.0,
                ramp_up_mw_per_h: f64::INFINITY,
                ramp_down_mw_per_h: f64::INFINITY,
                cost: CostCurve::Linear { c1: 10.0, c0: 0.0 },
                in_service: true,
            },
            Generator {
                id: 2,
                bus_id: 2,
                fuel_type: String::from("GAS"),
                p_min_mw: 0.0,
                p_max_mw: 100.0,
                ramp_up_mw_per_h: f64::INFINITY,
                ramp_down_mw_per_h: f64::INFINITY,
                cost: CostCurve::Linear { c1: 20.0, c0: 0.0 },
                in_service: true,
            },
            Generator {
                id: 3,
                bus_id: 3,
                fuel_type: String::from("OIL"),
                p_min_mw: 0.0,
                p_max_mw: 100.0,
                ramp_up_mw_per_h: f64::INFINITY,
                ramp_down_mw_per_h: f64::INFINITY,
                cost: CostCurve::Linear { c1: 40.0, c0: 0.0 },
                in_service: true,
            },
        ],
        storage: Vec::new(),
    }
}

// ============================================================================
// A. EXACT CLOSED-FORM ANALYTICAL SOLUTIONS (CHECKED TO <= 1e-10)
// ============================================================================

#[test]
fn analytical_three_bus_cycle_ptdf_lodf_and_dcopf() {
    let grid = three_bus_triangle_grid(50.0);
    let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default()).unwrap();
    let lodf = LodfMatrix::compute(&ptdf, &LodfConfig::default()).unwrap();

    // Closed-form PTDF with Bus 3 as slack:
    // H[:, 0] = [1/3, 2/3, 1/3], H[:, 1] = [-1/3, 1/3, 2/3], H[:, 2] = [0, 0, 0]
    let expected_h = [
        [1.0 / 3.0, -1.0 / 3.0, 0.0],
        [2.0 / 3.0, 1.0 / 3.0, 0.0],
        [1.0 / 3.0, 2.0 / 3.0, 0.0],
    ];
    for (r, row_exp) in expected_h.iter().enumerate() {
        for (c, &val_exp) in row_exp.iter().enumerate() {
            assert_close(
                ptdf.matrix.get(r, c).unwrap(),
                val_exp,
                1e-12,
                1e-12,
                "3-bus PTDF",
            );
        }
    }

    // Closed-form LODF: outaging branch 0 (1-2) shifts +1.0 to branch 1 (1-3) and -1.0 to branch 2 (2-3).
    assert_close(
        lodf.matrix.get(0, 0).unwrap(),
        -1.0,
        1e-12,
        0.0,
        "LODF(0,0)",
    );
    assert_close(lodf.matrix.get(1, 0).unwrap(), 1.0, 1e-12, 0.0, "LODF(1,0)");
    assert_close(
        lodf.matrix.get(2, 0).unwrap(),
        -1.0,
        1e-12,
        0.0,
        "LODF(2,0)",
    );

    // Closed-form constrained DC-OPF:
    // (2/3)p1 + (1/3)p2 = 50, p1 + p2 = 90 => p1* = 60, p2* = 30, p3* = 0.
    // Cost = 60*10 + 30*20 = $1200/h, LMP = [10, 20, 30], mu_13 = $30/MWh, Rent = $1500/h.
    for formulation in [DcOpfFormulation::PtdfBased, DcOpfFormulation::AngleBased] {
        for method in [LpMethod::RevisedSimplex, LpMethod::InteriorPoint] {
            let mut cfg = ScDcOpfConfig {
                formulation,
                ..ScDcOpfConfig::default()
            };
            cfg.lp.method = method;
            let sol = solve_dcopf(&grid, &cfg).unwrap();
            assert_close(sol.dispatch_mw[0], 60.0, 1e-10, 1e-10, "3-bus p1");
            assert_close(sol.dispatch_mw[1], 30.0, 1e-10, 1e-10, "3-bus p2");
            assert_close(sol.dispatch_mw[2], 0.0, 1e-10, 1e-10, "3-bus p3");
            assert_close(sol.total_cost, 1200.0, 1e-10, 1e-10, "3-bus cost");
            assert_close(sol.branch_flows_mw[1], 50.0, 1e-10, 1e-10, "3-bus f13");
            assert_close(sol.lmp.bus_lmps[0].total, 10.0, 1e-10, 1e-10, "3-bus LMP1");
            assert_close(sol.lmp.bus_lmps[1].total, 20.0, 1e-10, 1e-10, "3-bus LMP2");
            assert_close(sol.lmp.bus_lmps[2].total, 30.0, 1e-10, 1e-10, "3-bus LMP3");
            assert_close(
                sol.lmp.settlement.merchandising_surplus_settlement,
                1500.0,
                1e-10,
                1e-10,
                "3-bus rent",
            );
        }
    }
}

#[test]
fn analytical_parallel_circuit_current_divider_and_lodf() {
    let grid = PowerGrid {
        name: String::from("Parallel-2Bus"),
        base_mva: 100.0,
        buses: vec![
            Bus {
                id: 1,
                name: String::from("B1"),
                bus_type: BusType::Pv,
                pd_mw: 0.0,
                base_kv: 230.0,
                area: 1,
            },
            Bus {
                id: 2,
                name: String::from("B2"),
                bus_type: BusType::Slack,
                pd_mw: 60.0,
                base_kv: 230.0,
                area: 1,
            },
        ],
        branches: vec![
            Branch {
                id: 1,
                from_bus: 1,
                to_bus: 2,
                r_pu: 0.0,
                x_pu: 0.1,
                tap_ratio: 1.0,
                shift_deg: 0.0,
                rate_a_mw: 100.0,
                rate_b_mw: 100.0,
                rate_c_mw: 100.0,
                in_service: true,
            },
            Branch {
                id: 2,
                from_bus: 1,
                to_bus: 2,
                r_pu: 0.0,
                x_pu: 0.2,
                tap_ratio: 1.0,
                shift_deg: 0.0,
                rate_a_mw: 100.0,
                rate_b_mw: 100.0,
                rate_c_mw: 100.0,
                in_service: true,
            },
        ],
        generators: vec![Generator {
            id: 1,
            bus_id: 1,
            fuel_type: String::from("NG"),
            p_min_mw: 0.0,
            p_max_mw: 200.0,
            ramp_up_mw_per_h: f64::INFINITY,
            ramp_down_mw_per_h: f64::INFINITY,
            cost: CostCurve::Linear { c1: 25.0, c0: 0.0 },
            in_service: true,
        }],
        storage: Vec::new(),
    };
    let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default()).unwrap();
    let lodf = LodfMatrix::compute(&ptdf, &LodfConfig::default()).unwrap();

    // b1 = 10, b2 = 5 => current divider splits 2/3 and 1/3.
    assert_close(ptdf.matrix.get(0, 0).unwrap(), 2.0 / 3.0, 1e-12, 0.0, "H00");
    assert_close(ptdf.matrix.get(1, 0).unwrap(), 1.0 / 3.0, 1e-12, 0.0, "H10");
    assert!(!lodf.is_islanding[0] && !lodf.is_islanding[1]);
    assert_close(lodf.matrix.get(1, 0).unwrap(), 1.0, 1e-12, 0.0, "LODF(1,0)");
    assert_close(lodf.matrix.get(0, 1).unwrap(), 1.0, 1e-12, 0.0, "LODF(0,1)");
}

#[test]
fn analytical_phase_shifter_loop_flow_identity() {
    // 3-bus uniform triangle with zero load/gen and phase shift phi = 6 deg on branch 1->2.
    // b_mw = base_mva / x = 100 / 0.1 = 1000 MW/rad.
    // Loop flow circulating 1->2->3->1 is f_loop = -(1/3) * b_mw * phi_rad on 1->2?
    // Wait: at 0 injections, f_12 = b(theta1 - theta2 - phi), f_13 = b(theta1), f_23 = b(theta2).
    // KCL at bus 1: f_12 + f_13 = 0 => 2 theta1 - theta2 = phi.
    // KCL at bus 2: -f_12 + f_23 = 0 => -theta1 + 2 theta2 = -phi.
    // Adding: theta1 + theta2 = 0 => theta1 = phi/3, theta2 = -phi/3.
    // Thus f_12 = b(2phi/3 - phi) = -b*phi/3, f_13 = b*phi/3, f_23 = -b*phi/3.
    let mut grid = three_bus_triangle_grid(500.0);
    for b in &mut grid.buses {
        b.pd_mw = 0.0;
    }
    grid.branches[0].shift_deg = 6.0;
    let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default()).unwrap();
    let flows = ptdf.base_case_flows(&[0.0, 0.0, 0.0]).unwrap();

    let phi_rad = 6.0 * PI / 180.0;
    let expected = 1000.0 * phi_rad / 3.0;
    assert_close(flows[0], -expected, 1e-11, 1e-11, "phase shifter f12");
    assert_close(flows[1], expected, 1e-11, 1e-11, "phase shifter f13");
    assert_close(flows[2], -expected, 1e-11, 1e-11, "phase shifter f23");
}

#[test]
fn analytical_kkt_duality_and_merchandising_surplus_identity() {
    for grid in [ieee14().unwrap(), ieee30().unwrap()] {
        let sol = solve_dcopf(&grid, &ScDcOpfConfig::default()).unwrap();
        let ms_err = verify_merchandising_surplus(&sol.lmp, 1e-10).unwrap();
        assert!(ms_err <= 1e-10, "MS identity error too large: {ms_err}");
        assert!(sol.audit.power_balance_error_mw <= 1e-10);
        // Strong market settlement identity: Load Payment = Gen Cost + Gen Surplus + Congestion Rent.
        let s = &sol.lmp.settlement;
        assert_close(
            s.total_load_payment,
            s.total_production_cost + s.producer_surplus + s.merchandising_surplus_settlement,
            1e-10,
            1e-10,
            "settlement conservation",
        );
    }
}

#[test]
fn analytical_ols_orthogonal_projection_and_exact_t_f_stats() {
    // Orthogonal design matrix: X in R^{8x2}, col0 = 1, col1 = [-1,-1,-1,-1, 1, 1, 1, 1].
    // y_hat = 3 + 2 * x1, orthogonal residual r = [1, -1, 1, -1, 1, -1, 1, -1].
    // ||r||^2 = 8, dof = 6 => s^2 = 8/6 = 4/3.
    // (X^T X)^{-1} = diag(1/8, 1/8) => SE(beta) = sqrt((4/3)/8) = sqrt(1/6).
    // TSS = sum (y_i - 3)^2 = sum (2 x1_i + r_i)^2 = 4*8 + 8 = 40, ESS = 32, R^2 = 32/40 = 0.8.
    // F = (32/1) / (8/6) = 24.0.
    let x_col1 = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0];
    let r_orth = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    let mut x_data = Vec::with_capacity(16);
    let mut y = Vec::with_capacity(8);
    for i in 0..8 {
        x_data.push(1.0);
        x_data.push(x_col1[i]);
        y.push(3.0 + 2.0 * x_col1[i] + r_orth[i]);
    }
    let x = DenseMatrix::from_row_major(8, 2, x_data).unwrap();
    let rep = estimate_ols_inference(&x, &y, None, 1).unwrap();

    assert_close(rep.coefficients[0], 3.0, 1e-12, 1e-12, "beta0");
    assert_close(rep.coefficients[1], 2.0, 1e-12, 1e-12, "beta1");
    let expected_se = (1.0f64 / 6.0).sqrt();
    assert_close(rep.se_analytic[0], expected_se, 1e-12, 1e-12, "se0");
    assert_close(rep.se_analytic[1], expected_se, 1e-12, 1e-12, "se1");
    assert_close(rep.r_squared, 0.8, 1e-12, 1e-12, "R^2");
    assert_close(
        rep.adj_r_squared,
        1.0 - (7.0 / 6.0) * 0.2,
        1e-12,
        1e-12,
        "adj R^2",
    );
    assert_close(rep.f_stat, 24.0, 1e-11, 1e-11, "F stat");
    assert_close(
        rep.f_p_value,
        f_sf(24.0, 1.0, 6.0).unwrap(),
        1e-12,
        1e-12,
        "F p-value",
    );
}

#[test]
fn analytical_special_functions_exact_closed_forms() {
    // 1. Chi-square(df=2) = Exp(1/2): CDF(x) = 1 - exp(-x/2).
    for &x in &[0.2, 1.0, 3.5, 10.0] {
        assert_close(
            chi2_cdf(x, 2.0).unwrap(),
            1.0 - (-0.5 * x).exp(),
            1e-12,
            1e-12,
            "chi2(2)",
        );
        assert_close(
            chi2_sf(x, 2.0).unwrap(),
            (-0.5 * x).exp(),
            1e-12,
            1e-12,
            "chi2_sf(2)",
        );
    }
    // 2. Student-t(df=1) = Cauchy: CDF(t) = 0.5 + atan(t)/pi.
    for &t in &[-3.0, -1.0, 0.0, 1.0, 2.5] {
        assert_close(
            student_t_cdf(t, 1.0).unwrap(),
            0.5 + t.atan() / PI,
            1e-12,
            1e-12,
            "t(1) Cauchy",
        );
    }
    // 3. F(2, 2): CDF(x) = x / (1 + x).
    for &x in &[0.25, 1.0, 4.0, 9.0] {
        assert_close(
            f_cdf(x, 2.0, 2.0).unwrap(),
            x / (1.0 + x),
            1e-12,
            1e-12,
            "F(2,2)",
        );
    }
    // 4. Normal CDF symmetry & Phi(0) = 0.5.
    assert_close(normal_cdf(0.0), 0.5, 1e-15, 0.0, "Phi(0)");
    assert_close(
        normal_cdf(1.5) + normal_cdf(-1.5),
        1.0,
        1e-14,
        0.0,
        "Phi symmetry",
    );
}

#[test]
fn analytical_sparse_tridiagonal_poisson_exact_solution() {
    // 1D Dirichlet Poisson matrix: A u = f with u_k = (k+1)(n-k), f_k = 2 for all k=0..n-1.
    let n = 50usize;
    let mut triplets = Vec::new();
    for i in 0..n {
        triplets.push(CooTriplet {
            row: i,
            col: i,
            value: 2.0,
        });
        if i + 1 < n {
            triplets.push(CooTriplet {
                row: i,
                col: i + 1,
                value: -1.0,
            });
            triplets.push(CooTriplet {
                row: i + 1,
                col: i,
                value: -1.0,
            });
        }
    }
    let a = CscMatrix::from_triplets(n, n, &triplets).unwrap();
    let rhs = vec![2.0; n];
    let chol = SparseCholesky::factorize(&a, OrderingMethod::MinimumDegree, true, 1e-14).unwrap();
    let (u_chol, _) = chol.solve_refined(&a, &rhs, 2).unwrap();
    let lu = SparseLu::factorize(&a, 0.1).unwrap();
    let u_lu = lu.solve(&rhs).unwrap();

    for i in 0..n {
        let u_exact = ((i + 1) * (n - i)) as f64;
        assert_close(u_chol[i], u_exact, 1e-10, 1e-11, "Poisson Chol");
        assert_close(u_lu[i], u_exact, 1e-10, 1e-11, "Poisson LU");
    }
}

#[test]
fn analytical_multi_period_storage_arbitrage_exact() {
    // 2-bus, 2-period grid:
    // Bus 1 has cheap gen ($10/MWh, cap 40 MW in t=0, unavailable 0 MW in t=1) + storage (cap 40 MW, E_init=10, eta=1.0).
    // Bus 2 has demand 20 MW in both t=0 and t=1, plus expensive backup gen ($50/MWh).
    // Optimal arbitrage charges 20 MW in t=0 (gen1=40 MW) and discharges 20 MW in t=1 (gen2=0 MW).
    // Exact optimal cost = 40 * $10 = $400 (vs $1200 without storage).
    let mut grid = PowerGrid {
        name: String::from("StorageArbitrage2Bus"),
        base_mva: 100.0,
        buses: vec![
            Bus {
                id: 1,
                name: String::from("GenBus"),
                bus_type: BusType::Slack,
                pd_mw: 0.0,
                base_kv: 230.0,
                area: 1,
            },
            Bus {
                id: 2,
                name: String::from("LoadBus"),
                bus_type: BusType::Pq,
                pd_mw: 20.0,
                base_kv: 230.0,
                area: 1,
            },
        ],
        branches: vec![Branch {
            id: 1,
            from_bus: 1,
            to_bus: 2,
            r_pu: 0.0,
            x_pu: 0.1,
            tap_ratio: 1.0,
            shift_deg: 0.0,
            rate_a_mw: 100.0,
            rate_b_mw: 100.0,
            rate_c_mw: 100.0,
            in_service: true,
        }],
        generators: vec![
            Generator {
                id: 1,
                bus_id: 1,
                fuel_type: String::from("SOLAR"),
                p_min_mw: 0.0,
                p_max_mw: 40.0,
                ramp_up_mw_per_h: f64::INFINITY,
                ramp_down_mw_per_h: f64::INFINITY,
                cost: CostCurve::Linear { c1: 10.0, c0: 0.0 },
                in_service: true,
            },
            Generator {
                id: 2,
                bus_id: 2,
                fuel_type: String::from("GAS"),
                p_min_mw: 0.0,
                p_max_mw: 100.0,
                ramp_up_mw_per_h: f64::INFINITY,
                ramp_down_mw_per_h: f64::INFINITY,
                cost: CostCurve::Linear { c1: 50.0, c0: 0.0 },
                in_service: true,
            },
        ],
        storage: vec![StorageUnit {
            id: 1,
            bus_id: 1,
            p_charge_max_mw: 40.0,
            p_discharge_max_mw: 40.0,
            e_min_mwh: 0.0,
            e_max_mwh: 60.0,
            e_init_mwh: 10.0,
            eta_charge: 1.0,
            eta_discharge: 1.0,
            self_discharge_per_h: 0.0,
            variable_cost_per_mwh: 0.0,
        }],
    };
    let prob = MultiPeriodProblem {
        grid: grid.clone(),
        demand_mw: vec![vec![0.0, 20.0], vec![0.0, 20.0]],
        gen_availability: Some(vec![vec![1.0, 1.0], vec![0.0, 1.0]]),
        initial_dispatch_mw: None,
        spinning_reserve_req_mw: None,
        terminal_soc_min_mwh: Some(vec![10.0]),
    };
    let mut cfg = MultiPeriodConfig::default();
    cfg.base.lp.method = LpMethod::RevisedSimplex;
    let sol = solve_multi_period(&prob, &cfg).unwrap();
    assert_close(
        sol.total_cost,
        400.0,
        1e-10,
        1e-10,
        "storage arbitrage cost",
    );
    assert_close(sol.storage_charge_mw[0][0], 20.0, 1e-10, 1e-10, "charge t0");
    assert_close(
        sol.storage_discharge_mw[1][0],
        20.0,
        1e-10,
        1e-10,
        "discharge t1",
    );
    assert_close(sol.storage_soc_mwh[0][0], 30.0, 1e-10, 1e-10, "soc t0");
    assert_close(sol.storage_soc_mwh[1][0], 10.0, 1e-10, 1e-10, "soc t1");

    // Without storage, cost must equal $1200.
    grid.storage.clear();
    let prob_no_st = MultiPeriodProblem {
        grid,
        demand_mw: vec![vec![0.0, 20.0], vec![0.0, 20.0]],
        gen_availability: Some(vec![vec![1.0, 1.0], vec![0.0, 1.0]]),
        initial_dispatch_mw: None,
        spinning_reserve_req_mw: None,
        terminal_soc_min_mwh: None,
    };
    let sol_no_st = solve_multi_period(&prob_no_st, &cfg).unwrap();
    assert_close(
        sol_no_st.total_cost,
        1200.0,
        1e-10,
        1e-10,
        "no-storage cost",
    );
}

// ============================================================================
// B. FINITE-DIFFERENCE VERIFICATION OF ANALYTICAL GRADIENTS / JACOBIANS
// ============================================================================

#[test]
fn finite_diff_ptdf_equals_power_flow_jacobian() {
    for grid in [ieee14().unwrap(), ieee30().unwrap()] {
        let model = SusceptanceModel::build(&grid, &SusceptanceConfig::default()).unwrap();
        let ptdf = PtdfMatrix::from_susceptance(&model, 2).unwrap();
        let n = grid.buses.len();
        let l = ptdf.matrix.nrows();
        let eps = 1.0;

        let mut base_p = vec![0.0; n];
        for (i, b) in grid.buses.iter().enumerate() {
            base_p[i] = -b.pd_mw;
        }
        base_p[ptdf.slack_index] += grid.total_demand_mw();

        for j in 0..n {
            if j == ptdf.slack_index {
                for ell in 0..l {
                    assert_close(
                        ptdf.matrix.get(ell, j).unwrap(),
                        0.0,
                        1e-14,
                        0.0,
                        "slack col",
                    );
                }
                continue;
            }
            let mut p_plus = base_p.clone();
            let mut p_minus = base_p.clone();
            p_plus[j] += eps;
            p_plus[ptdf.slack_index] -= eps;
            p_minus[j] -= eps;
            p_minus[ptdf.slack_index] += eps;

            let (_, f_plus) = model.solve_power_flow(&p_plus).unwrap();
            let (_, f_minus) = model.solve_power_flow(&p_minus).unwrap();
            for ell in 0..l {
                let fd = (f_plus[ell] - f_minus[ell]) / (2.0 * eps);
                assert_close(
                    ptdf.matrix.get(ell, j).unwrap(),
                    fd,
                    1e-9,
                    1e-9,
                    "FD PTDF Jacobian",
                );
            }
        }
    }
}

#[test]
fn finite_diff_lodf_equals_outage_flow_sensitivity() {
    let grid = ieee14().unwrap();
    let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default()).unwrap();
    let lodf = LodfMatrix::compute(&ptdf, &LodfConfig::default()).unwrap();
    let l = ptdf.matrix.nrows();
    let eps = 1.0;

    // Base balanced injection vector.
    let mut base_p: Vec<f64> = grid.buses.iter().map(|b| -b.pd_mw).collect();
    base_p[ptdf.slack_index] += grid.total_demand_mw();

    for k in 0..l {
        if lodf.is_islanding[k] {
            continue;
        }
        let (u_k, v_k) = ptdf.branch_endpoints[k];
        let mut g_out = grid.clone();
        g_out.branches[k].in_service = false;
        let m_out = SusceptanceModel::build(&g_out, &SusceptanceConfig::default()).unwrap();
        let m_base = SusceptanceModel::build(&grid, &SusceptanceConfig::default()).unwrap();

        // Inject +eps at u_k, withdraw -eps at v_k: changes pre-outage flow f_k and post-outage f^{(k)}.
        let mut p_p = base_p.clone();
        let mut p_m = base_p.clone();
        p_p[u_k] += eps;
        p_p[v_k] -= eps;
        p_m[u_k] -= eps;
        p_m[v_k] += eps;

        let (_, fb_p) = m_base.solve_power_flow(&p_p).unwrap();
        let (_, fb_m) = m_base.solve_power_flow(&p_m).unwrap();
        let df_k = fb_p[k] - fb_m[k];
        assert!(df_k.abs() > 1e-8);

        let (_, fo_p) = m_out.solve_power_flow(&p_p).unwrap();
        let (_, fo_m) = m_out.solve_power_flow(&p_m).unwrap();

        let mut compact = 0usize;
        for ell in 0..l {
            if ell == k {
                continue;
            }
            let fd_lodf = ((fo_p[compact] - fo_m[compact]) - (fb_p[ell] - fb_m[ell])) / df_k;
            assert_close(
                lodf.matrix.get(ell, k).unwrap(),
                fd_lodf,
                1e-9,
                1e-9,
                "FD LODF",
            );
            compact += 1;
        }
    }
}

#[test]
fn finite_diff_nodal_lmp_equals_optimal_cost_demand_gradient() {
    // Envelope theorem: LMP_i = d C*(P_d) / d P_{d,i}.
    for grid in [
        three_bus_triangle_grid(50.0),
        ieee14().unwrap(),
        ieee30().unwrap(),
    ] {
        let mut cfg = ScDcOpfConfig::default();
        cfg.lp.method = LpMethod::RevisedSimplex;
        let sol = solve_dcopf(&grid, &cfg).unwrap();
        let eps = 1e-4;

        for i in 0..grid.buses.len() {
            let mut g_plus = grid.clone();
            let mut g_minus = grid.clone();
            g_plus.buses[i].pd_mw += eps;
            g_minus.buses[i].pd_mw -= eps;

            let c_plus = solve_dcopf(&g_plus, &cfg).unwrap().total_cost;
            let c_minus = solve_dcopf(&g_minus, &cfg).unwrap().total_cost;
            let fd_lmp = (c_plus - c_minus) / (2.0 * eps);

            assert_close(
                sol.lmp.bus_lmps[i].total,
                fd_lmp,
                1e-6,
                1e-7,
                &format!("FD LMP envelope bus {i} ({})", grid.name),
            );
        }
    }
}

#[test]
fn finite_diff_congestion_shadow_prices_equal_limit_gradient() {
    // Envelope theorem for binding line limits:
    // mu_pos + mu_neg = - d C*(F_max) / d F_max.
    for grid in [
        three_bus_triangle_grid(50.0),
        ieee14().unwrap(),
        ieee30().unwrap(),
    ] {
        let mut cfg = ScDcOpfConfig::default();
        cfg.lp.method = LpMethod::RevisedSimplex;
        let sol = solve_dcopf(&grid, &cfg).unwrap();
        let eps = 1e-4;

        for bc in &sol.binding_constraints {
            assert!(bc.contingency_branch.is_none());
            let ell = bc.monitored_branch;
            let mut g_plus = grid.clone();
            let mut g_minus = grid.clone();
            g_plus.branches[ell].rate_a_mw += eps;
            g_minus.branches[ell].rate_a_mw -= eps;

            let c_plus = solve_dcopf(&g_plus, &cfg).unwrap().total_cost;
            let c_minus = solve_dcopf(&g_minus, &cfg).unwrap().total_cost;
            let fd_mu = (c_minus - c_plus) / (2.0 * eps);
            let analytic_mu = bc.mu_pos + bc.mu_neg;
            assert_close(
                analytic_mu,
                fd_mu,
                1e-6,
                1e-7,
                &format!("FD shadow price branch {ell}"),
            );
        }
    }
}

#[test]
fn finite_diff_quadratic_cost_and_ols_gradient_hessian() {
    // 1. Quadratic cost curve derivative dC/dp = 2*c2*p + c1.
    let curve = CostCurve::Quadratic {
        c2: 0.035,
        c1: 18.5,
        c0: 120.0,
    };
    let p = 64.0;
    let eps = 1e-5;
    let fd_mc = (curve.evaluate(p + eps, 0.0) - curve.evaluate(p - eps, 0.0)) / (2.0 * eps);
    assert_close(fd_mc, 2.0 * 0.035 * p + 18.5, 1e-9, 1e-9, "FD quad MC");

    // 2. OLS objective J(beta) = 0.5 * ||y - X beta||^2:
    //    gradient at beta_hat is 0, Hessian is X^T X.
    let x = DenseMatrix::from_row_major(
        6,
        3,
        vec![
            1.0, 0.5, 2.0, //
            1.0, 1.5, 1.0, //
            1.0, 2.0, -0.5, //
            1.0, 3.5, 0.5, //
            1.0, 4.0, -1.0, //
            1.0, 5.0, 1.5,
        ],
    )
    .unwrap();
    let y = vec![3.1, 4.8, 5.2, 7.9, 8.1, 10.4];
    let ols = estimate_ols_inference(&x, &y, None, 1).unwrap();
    let eval_j = |b: &[f64]| -> f64 {
        let xb = x.matvec(b).unwrap();
        0.5 * xb
            .iter()
            .zip(y.iter())
            .map(|(a, c)| (a - c) * (a - c))
            .sum::<f64>()
    };
    let h = 1e-5;
    for j in 0..3 {
        let mut bp = ols.coefficients.clone();
        let mut bm = ols.coefficients.clone();
        bp[j] += h;
        bm[j] -= h;
        let grad_j = (eval_j(&bp) - eval_j(&bm)) / (2.0 * h);
        assert_close(grad_j, 0.0, 1e-9, 0.0, "OLS FD gradient == 0");
    }
    let xtx = x.transpose().matmul(&x).unwrap();
    let j0 = eval_j(&ols.coefficients);
    // Use O(eps_mach^{1/4}) = 1e-4 step for 2nd-order central difference so
    // roundoff amplification (eps_mach / h^2 ~ 2e-8) stays well below 1e-6.
    let hh = 1e-4;
    for i in 0..3 {
        for j in 0..3 {
            let hess_ij = if i == j {
                let mut bp = ols.coefficients.clone();
                let mut bm = ols.coefficients.clone();
                bp[i] += hh;
                bm[i] -= hh;
                (eval_j(&bp) - 2.0 * j0 + eval_j(&bm)) / (hh * hh)
            } else {
                let mut bpp = ols.coefficients.clone();
                let mut bpm = ols.coefficients.clone();
                let mut bmp = ols.coefficients.clone();
                let mut bmm = ols.coefficients.clone();
                bpp[i] += hh;
                bpp[j] += hh;
                bpm[i] += hh;
                bpm[j] -= hh;
                bmp[i] -= hh;
                bmp[j] += hh;
                bmm[i] -= hh;
                bmm[j] -= hh;
                (eval_j(&bpp) - eval_j(&bpm) - eval_j(&bmp) + eval_j(&bmm)) / (4.0 * hh * hh)
            };
            assert_close(
                hess_ij,
                xtx.get(i, j).unwrap(),
                1e-6,
                1e-7,
                "OLS FD Hessian",
            );
        }
    }
}

// ============================================================================
// C. MONTE CARLO UNBIASEDNESS & CONFIDENCE-INTERVAL COVERAGE
// ============================================================================

#[test]
fn monte_carlo_ols_unbiasedness_and_95pct_ci_coverage() {
    // DGP: y_i = 2.0 + 1.5 x1_i - 0.8 x2_i + eps_i with heteroskedastic errors.
    let beta_true = [2.0, 1.5, -0.8];
    let n_obs = 80;
    let n_rep = 400;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1229);

    let mut sum_beta = [0.0; 3];
    let mut cov_count = [0usize; 3];
    let t_crit = student_t_inv_cdf(0.975, (n_obs - 3) as f64).unwrap();

    for _ in 0..n_rep {
        let mut x_data = Vec::with_capacity(n_obs * 3);
        let mut y = Vec::with_capacity(n_obs);
        for _ in 0..n_obs {
            let x1 = rng.next_standard_normal();
            let x2 = rng.next_standard_normal();
            let sigma = 0.5 + 0.35 * x1 * x1;
            let eps = sigma * rng.next_standard_normal();
            x_data.push(1.0);
            x_data.push(x1);
            x_data.push(x2);
            y.push(beta_true[0] + beta_true[1] * x1 + beta_true[2] * x2 + eps);
        }
        let x = DenseMatrix::from_row_major(n_obs, 3, x_data).unwrap();
        let rep = estimate_ols_inference(&x, &y, None, 2).unwrap();
        for j in 0..3 {
            let b_hat = rep.coefficients[j];
            let se = rep.se_hc1_sandwich[j];
            sum_beta[j] += b_hat;
            if (b_hat - t_crit * se <= beta_true[j]) && (beta_true[j] <= b_hat + t_crit * se) {
                cov_count[j] += 1;
            }
        }
    }

    for j in 0..3 {
        let mean_hat = sum_beta[j] / (n_rep as f64);
        assert!(
            (mean_hat - beta_true[j]).abs() < 0.04,
            "MC bias for beta[{j}]: mean_hat={mean_hat:.4}, true={:.4}",
            beta_true[j]
        );
        let coverage = (cov_count[j] as f64) / (n_rep as f64);
        assert!(
            (0.90..=0.985).contains(&coverage),
            "MC 95% HC1 CI coverage out of range for beta[{j}]: {coverage:.3}"
        );
    }
}

#[test]
fn monte_carlo_permutation_type1_error_and_bootstrap_ci_width() {
    // 1. Permutation test empirical Type-I error under identical distributions (~5%).
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9911);
    let trials = 160usize;
    let mut false_rejects = 0usize;
    for t in 0..trials {
        let a: Vec<f64> = (0..25).map(|_| rng.next_standard_normal()).collect();
        let b: Vec<f64> = (0..25).map(|_| rng.next_standard_normal()).collect();
        let perm = permutation_test_two_sample(&a, &b, 199, 500 + t as u64).unwrap();
        if perm.p_value < 0.05 {
            false_rejects += 1;
        }
    }
    let type1 = (false_rejects as f64) / (trials as f64);
    assert!(
        type1 <= 0.12,
        "permutation Type-I error unexpectedly high: {type1:.3}"
    );

    // 2. Circular block bootstrap CI shrinks monotonically as horizon lengthens (sqrt(H) scaling).
    let grid = ieee14().unwrap();
    let prof_short = HourlyProfile::generate_synthetic_year(&grid, 72, 17).unwrap();
    let prof_long = HourlyProfile::generate_synthetic_year(&grid, 288, 17).unwrap();

    let cfg = AnnualDispatchConfig {
        num_threads: Some(2),
        bootstrap: Some(BootstrapConfig {
            num_replicates: 150,
            block_length_hours: 12,
            confidence_level: 0.95,
            seed: 123,
        }),
        ..AnnualDispatchConfig::default()
    };
    let r_short = run_annual_dispatch(&grid, &prof_short, &cfg).unwrap();
    let r_long = run_annual_dispatch(&grid, &prof_long, &cfg).unwrap();
    let ci_short = r_short.system_lmp_ci.unwrap();
    let ci_long = r_long.system_lmp_ci.unwrap();
    assert!(ci_short.lower <= ci_short.estimate && ci_short.estimate <= ci_short.upper);
    assert!(ci_long.lower <= ci_long.estimate && ci_long.estimate <= ci_long.upper);
    assert!(ci_long.std_error < ci_short.std_error);
}

#[test]
fn monte_carlo_prng_chi2_uniformity_and_moment_convergence() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(424242);
    let n = 20_000usize;
    let mut bins = [0usize; 10];
    let mut wf_norm = WelfordStats::new();
    let mut wf_exp = WelfordStats::new();

    for _ in 0..n {
        let u = rng.next_f64();
        let b = ((u * 10.0).floor() as usize).min(9);
        bins[b] += 1;
        wf_norm.push(rng.next_standard_normal()).unwrap();
        wf_exp.push(rng.next_gamma(1.0, 0.5).unwrap()).unwrap();
    }

    // Pearson chi^2 uniformity on 10 bins (df=9).
    let expected = (n as f64) / 10.0;
    let chi2: f64 = bins
        .iter()
        .map(|&c| {
            let d = (c as f64) - expected;
            d * d / expected
        })
        .sum();
    let p_val = chi2_sf(chi2, 9.0).unwrap();
    assert!(
        p_val > 0.005,
        "uniformity chi2 failed: chi2={chi2}, p={p_val}"
    );

    assert!((wf_norm.mean().unwrap()).abs() < 0.03);
    assert!((wf_norm.sample_variance().unwrap() - 1.0).abs() < 0.04);
    assert!((wf_exp.mean().unwrap() - 0.5).abs() < 0.02);
    assert!((wf_exp.sample_variance().unwrap() - 0.25).abs() < 0.025);
}

// ============================================================================
// D. NUMERICAL INVARIANCE TESTS
// ============================================================================

#[test]
fn invariance_cost_scaling_homogeneity_of_degree_one() {
    let alpha = 3.75;
    let g_base = ieee30().unwrap();
    let mut g_scaled = g_base.clone();
    for gen in &mut g_scaled.generators {
        gen.cost = match &gen.cost {
            CostCurve::Linear { c1, c0 } => CostCurve::Linear {
                c1: c1 * alpha,
                c0: c0 * alpha,
            },
            CostCurve::Quadratic { c2, c1, c0 } => CostCurve::Quadratic {
                c2: c2 * alpha,
                c1: c1 * alpha,
                c0: c0 * alpha,
            },
            CostCurve::PiecewiseLinear {
                cost_at_pmin,
                segments,
            } => CostCurve::PiecewiseLinear {
                cost_at_pmin: cost_at_pmin * alpha,
                segments: segments
                    .iter()
                    .map(|s| PiecewiseSegment {
                        width_mw: s.width_mw,
                        marginal_cost: s.marginal_cost * alpha,
                    })
                    .collect(),
            },
        };
    }

    let s1 = solve_dcopf(&g_base, &ScDcOpfConfig::default()).unwrap();
    let s2 = solve_dcopf(&g_scaled, &ScDcOpfConfig::default()).unwrap();

    assert_close(
        s2.total_cost,
        alpha * s1.total_cost,
        1e-8,
        1e-9,
        "scaled cost",
    );
    assert_close(
        s2.lmp.system_energy_price,
        alpha * s1.lmp.system_energy_price,
        1e-8,
        1e-9,
        "scaled system energy price",
    );
    assert_close(
        s2.lmp.settlement.merchandising_surplus_settlement,
        alpha * s1.lmp.settlement.merchandising_surplus_settlement,
        1e-7,
        1e-9,
        "scaled congestion rent",
    );
    for i in 0..g_base.buses.len() {
        assert_close(
            s2.lmp.bus_lmps[i].total,
            alpha * s1.lmp.bus_lmps[i].total,
            1e-8,
            1e-9,
            "scaled LMP",
        );
    }
    for g in 0..s1.dispatch_mw.len() {
        assert_close(
            s2.dispatch_mw[g],
            s1.dispatch_mw[g],
            1e-8,
            1e-9,
            "dispatch inv",
        );
    }
    for l in 0..s1.branch_flows_mw.len() {
        assert_close(
            s2.branch_flows_mw[l],
            s1.branch_flows_mw[l],
            1e-8,
            1e-9,
            "flow inv",
        );
    }
}

#[test]
fn invariance_demand_capacity_rating_uniform_scaling() {
    let alpha = 2.5;
    let g_base = ieee14().unwrap();
    let mut g_scaled = g_base.clone();
    for b in &mut g_scaled.buses {
        b.pd_mw *= alpha;
    }
    for gen in &mut g_scaled.generators {
        gen.p_min_mw *= alpha;
        gen.p_max_mw *= alpha;
    }
    for br in &mut g_scaled.branches {
        br.rate_a_mw *= alpha;
        br.rate_b_mw *= alpha;
        br.rate_c_mw *= alpha;
    }

    let s1 = solve_dcopf(&g_base, &ScDcOpfConfig::default()).unwrap();
    let s2 = solve_dcopf(&g_scaled, &ScDcOpfConfig::default()).unwrap();

    assert_close(
        s2.total_cost,
        alpha * s1.total_cost,
        1e-7,
        1e-9,
        "scaled qty cost",
    );
    for g in 0..s1.dispatch_mw.len() {
        assert_close(
            s2.dispatch_mw[g],
            alpha * s1.dispatch_mw[g],
            1e-7,
            1e-9,
            "scaled dispatch",
        );
    }
    for i in 0..g_base.buses.len() {
        assert_close(
            s2.lmp.bus_lmps[i].total,
            s1.lmp.bus_lmps[i].total,
            1e-8,
            1e-9,
            "LMP invariant to quantity scale",
        );
    }
}

#[test]
fn invariance_bus_branch_generator_permutation() {
    for base in [ieee14().unwrap(), ieee30().unwrap()] {
        let mut perm = base.clone();
        // Reverse buses, rotate branches by 7, reverse generators.
        perm.buses.reverse();
        let l_len = perm.branches.len();
        perm.branches.rotate_left(7 % l_len);
        perm.generators.reverse();

        let s_base = solve_dcopf(&base, &ScDcOpfConfig::default()).unwrap();
        let s_perm = solve_dcopf(&perm, &ScDcOpfConfig::default()).unwrap();

        assert_close(
            s_perm.total_cost,
            s_base.total_cost,
            1e-8,
            1e-9,
            "permuted total_cost",
        );

        let base_lmp_by_id: HashMap<usize, f64> = s_base
            .lmp
            .bus_lmps
            .iter()
            .map(|b| (b.bus_id, b.total))
            .collect();
        for bl in &s_perm.lmp.bus_lmps {
            assert_close(
                bl.total,
                base_lmp_by_id[&bl.bus_id],
                1e-8,
                1e-9,
                "permuted bus LMP",
            );
        }

        let base_gen_map: HashMap<usize, f64> = base
            .generators
            .iter()
            .zip(s_base.dispatch_mw.iter())
            .map(|(g, &p)| (g.id, p))
            .collect();
        for (g, &p) in perm.generators.iter().zip(s_perm.dispatch_mw.iter()) {
            assert_close(p, base_gen_map[&g.id], 1e-8, 1e-9, "permuted gen dispatch");
        }

        let base_br_map: HashMap<usize, f64> = base
            .branches
            .iter()
            .zip(s_base.branch_flows_mw.iter())
            .map(|(b, &f)| (b.id, f))
            .collect();
        for (b, &f) in perm.branches.iter().zip(s_perm.branch_flows_mw.iter()) {
            assert_close(f, base_br_map[&b.id], 1e-8, 1e-9, "permuted branch flow");
        }
    }
}

#[test]
fn invariance_ptdf_slack_bus_re_referencing() {
    let grid = ieee14().unwrap();
    let ptdf_ref = PtdfMatrix::compute(&grid, &PtdfConfig::default()).unwrap();
    let sol_ref = solve_dcopf(&grid, &ScDcOpfConfig::default()).unwrap();

    let n = grid.buses.len();
    let l = ptdf_ref.matrix.nrows();

    for r in 0..n {
        let cfg_ptdf = PtdfConfig {
            slack_override: Some(r),
            ..PtdfConfig::default()
        };
        let ptdf_r = PtdfMatrix::compute(&grid, &cfg_ptdf).unwrap();
        assert_eq!(ptdf_r.slack_index, r);

        for ell in 0..l {
            assert_close(
                ptdf_r.matrix.get(ell, r).unwrap(),
                0.0,
                1e-13,
                0.0,
                "H[:, r]==0",
            );
            for i in 0..n {
                let d_ref =
                    ptdf_ref.matrix.get(ell, i).unwrap() - ptdf_ref.matrix.get(ell, 0).unwrap();
                let d_r = ptdf_r.matrix.get(ell, i).unwrap() - ptdf_r.matrix.get(ell, 0).unwrap();
                assert_close(d_r, d_ref, 1e-11, 1e-11, "PTDF diff invariant to slack");
            }
        }

        let mut opf_cfg = ScDcOpfConfig::default();
        opf_cfg.ptdf.slack_override = Some(r);
        let sol_r = solve_dcopf(&grid, &opf_cfg).unwrap();
        assert_close(
            sol_r.total_cost,
            sol_ref.total_cost,
            1e-8,
            1e-9,
            "slack cost",
        );
        for i in 0..n {
            assert_close(
                sol_r.lmp.bus_lmps[i].total,
                sol_ref.lmp.bus_lmps[i].total,
                1e-8,
                1e-9,
                "slack total LMP invariance",
            );
        }
    }
}

#[test]
fn invariance_reference_hub_custom_weights() {
    let grid = ieee14().unwrap();
    let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default()).unwrap();
    let sol = solve_dcopf(&grid, &ScDcOpfConfig::default()).unwrap();
    let n = grid.buses.len();
    let custom_w: Vec<f64> = (0..n)
        .map(|i| (i + 1) as f64 / ((n * (n + 1)) as f64 * 0.5))
        .collect();

    let lmp_slack = decompose_lmp(&LmpInput {
        grid: &grid,
        ptdf: &ptdf,
        lodf: None,
        lambda_sys: sol.lmp.system_energy_price,
        binding: &sol.binding_constraints,
        dispatch_mw: &sol.dispatch_mw,
        total_cost: sol.total_cost,
        hub: ReferenceHub::SlackBus,
        loss_model: LossModel::Lossless,
    })
    .unwrap();
    let lmp_custom = decompose_lmp(&LmpInput {
        grid: &grid,
        ptdf: &ptdf,
        lodf: None,
        lambda_sys: sol.lmp.system_energy_price,
        binding: &sol.binding_constraints,
        dispatch_mw: &sol.dispatch_mw,
        total_cost: sol.total_cost,
        hub: ReferenceHub::CustomWeights(custom_w.clone()),
        loss_model: LossModel::Lossless,
    })
    .unwrap();

    for i in 0..n {
        assert_close(
            lmp_custom.bus_lmps[i].total,
            lmp_slack.bus_lmps[i].total,
            1e-11,
            1e-11,
            "CustomWeights total LMP invariance",
        );
    }
    let w_cong: f64 = custom_w
        .iter()
        .zip(lmp_custom.bus_lmps.iter())
        .map(|(&w, b)| w * b.congestion)
        .sum();
    assert_close(
        w_cong,
        0.0,
        1e-11,
        0.0,
        "CustomWeights mean congestion == 0",
    );
}

#[test]
fn invariance_multi_thread_vs_single_thread_determinism() {
    let grid = ieee14().unwrap();
    let profile = HourlyProfile::generate_synthetic_year(&grid, 96, 2026).unwrap();

    for mode in [
        DispatchMode::IndependentHours,
        DispatchMode::RollingHorizonBlocks {
            block_hours: 24,
            overlap_hours: 6,
        },
    ] {
        let mut results = Vec::new();
        for threads in [1usize, 2, 4, 8] {
            let cfg = AnnualDispatchConfig {
                num_threads: Some(threads),
                mode,
                sc_dcopf: ScDcOpfConfig {
                    contingencies: ContingencySpec::AllNonIslanding,
                    ..ScDcOpfConfig::default()
                },
                bootstrap: Some(BootstrapConfig {
                    num_replicates: 80,
                    block_length_hours: 12,
                    confidence_level: 0.95,
                    seed: 777,
                }),
            };
            results.push(run_annual_dispatch(&grid, &profile, &cfg).unwrap());
        }

        let (abs_tol, rel_tol) = match mode {
            DispatchMode::IndependentHours => (1e-12, 1e-13),
            DispatchMode::RollingHorizonBlocks { .. } => (1e-7, 1e-11),
        };
        let r0 = &results[0];
        for r in &results[1..] {
            if matches!(mode, DispatchMode::IndependentHours) {
                assert_eq!(
                    r.total_production_cost.to_bits(),
                    r0.total_production_cost.to_bits(),
                    "IndependentHours cost must be bitwise deterministic across threads"
                );
            }
            assert_close(
                r.total_production_cost,
                r0.total_production_cost,
                abs_tol,
                rel_tol,
                "thread cost determinism",
            );
            assert_close(
                r.total_congestion_rent,
                r0.total_congestion_rent,
                abs_tol,
                rel_tol,
                "thread rent determinism",
            );
            assert_eq!(r.congested_hours, r0.congested_hours);
            for (a, b) in r.hourly_system_lmp.iter().zip(r0.hourly_system_lmp.iter()) {
                assert_close(*a, *b, abs_tol, rel_tol, "hourly LMP thread determinism");
            }
            assert_close(
                r.system_lmp_ci.unwrap().lower,
                r0.system_lmp_ci.unwrap().lower,
                abs_tol,
                rel_tol,
                "bootstrap CI lower determinism",
            );
        }
    }
}

#[test]
fn invariance_ols_regressor_rescaling_and_row_permutation() {
    let n = 12usize;
    let mut x_orig = Vec::with_capacity(n * 3);
    let mut y_orig = Vec::with_capacity(n);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(88);
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        x_orig.push(1.0);
        x_orig.push(x1);
        x_orig.push(x2);
        y_orig.push(1.5 + 2.0 * x1 - 0.5 * x2 + 0.2 * rng.next_standard_normal());
    }
    let m_orig = DenseMatrix::from_row_major(n, 3, x_orig.clone()).unwrap();
    let rep_orig = estimate_ols_inference(&m_orig, &y_orig, None, 0).unwrap();

    // Scale column 1 by alpha = 100.0.
    let alpha = 100.0;
    let mut x_scaled = x_orig.clone();
    for i in 0..n {
        x_scaled[i * 3 + 1] *= alpha;
    }
    let m_scaled = DenseMatrix::from_row_major(n, 3, x_scaled).unwrap();
    let rep_scaled = estimate_ols_inference(&m_scaled, &y_orig, None, 0).unwrap();

    assert_close(
        rep_scaled.coefficients[1] * alpha,
        rep_orig.coefficients[1],
        1e-11,
        1e-11,
        "scaled beta1",
    );
    assert_close(
        rep_scaled.se_hc1_sandwich[1] * alpha,
        rep_orig.se_hc1_sandwich[1],
        1e-11,
        1e-11,
        "scaled HC1 SE1",
    );
    assert_close(
        rep_scaled.t_stats[1],
        rep_orig.t_stats[1],
        1e-10,
        1e-10,
        "t-stat inv",
    );
    assert_close(
        rep_scaled.r_squared,
        rep_orig.r_squared,
        1e-12,
        1e-12,
        "R^2 inv",
    );

    // Reverse row order (permutation of observations).
    let mut x_rev = Vec::with_capacity(n * 3);
    let mut y_rev = Vec::with_capacity(n);
    for i in (0..n).rev() {
        x_rev.extend_from_slice(&x_orig[i * 3..(i + 1) * 3]);
        y_rev.push(y_orig[i]);
    }
    let m_rev = DenseMatrix::from_row_major(n, 3, x_rev).unwrap();
    let rep_rev = estimate_ols_inference(&m_rev, &y_rev, None, 0).unwrap();
    for j in 0..3 {
        assert_close(
            rep_rev.coefficients[j],
            rep_orig.coefficients[j],
            1e-11,
            1e-11,
            "perm beta",
        );
        assert_close(
            rep_rev.se_hc1_sandwich[j],
            rep_orig.se_hc1_sandwich[j],
            1e-11,
            1e-11,
            "perm HC1 SE",
        );
    }
}

// ============================================================================
// E. EDGE-CASE & ROBUSTNESS TESTS (ZERO PANICS, CLEAN Err(...))
// ============================================================================

#[test]
fn edge_non_finite_nan_inf_rejection_across_all_apis() {
    // 1. Grid NaN / Inf checks.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut g1 = ieee14().unwrap();
        g1.buses[0].pd_mw = bad;
        assert!(g1.validate().is_err());

        let mut g2 = ieee14().unwrap();
        g2.branches[0].x_pu = bad;
        assert!(g2.validate().is_err());

        let mut g3 = ieee14().unwrap();
        g3.generators[0].p_max_mw = bad;
        assert!(g3.validate().is_err());

        let mut g4 = ieee14().unwrap();
        g4.generators[0].cost = CostCurve::Linear { c1: bad, c0: 0.0 };
        assert!(g4.validate().is_err());

        assert!(DenseMatrix::from_row_major(2, 2, vec![1.0, bad, 0.0, 1.0]).is_err());
        assert!(log_sum_exp(&[1.0, bad]).is_err());

        let mut wf = WelfordStats::new();
        assert!(wf.push(bad).is_err());
        let mut wt = WeightedStats::new();
        assert!(wt.push(1.0, bad).is_err());
    }

    // 2. Non-finite LP objective / RHS.
    let lp = LpProblem {
        objective: vec![f64::NAN],
        objective_offset: 0.0,
        bounds: vec![VarBound::non_negative()],
        constraints: Vec::new(),
    };
    assert!(solve_lp(&lp, &LpConfig::default()).is_err());

    // 3. Non-finite OLS input.
    let x =
        DenseMatrix::from_row_major(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0]).unwrap();
    assert!(estimate_ols_inference(&x, &[1.0, f64::NAN, 3.0, 4.0], None, 0).is_err());
}

#[test]
fn edge_disconnected_grid_invalid_slacks_and_topology_errors() {
    // 1. Disconnected 4-bus 2-island network.
    let mut disc = three_bus_triangle_grid(100.0);
    disc.buses.push(Bus {
        id: 4,
        name: String::from("Island"),
        bus_type: BusType::Pq,
        pd_mw: 10.0,
        base_kv: 230.0,
        area: 1,
    });
    assert!(matches!(
        disc.validate(),
        Err(DcopfError::DisconnectedGrid {
            components: 2,
            reachable_buses: 3,
            total_buses: 4
        })
    ));

    // 2. Zero slack buses & two slack buses.
    let mut no_slack = three_bus_triangle_grid(100.0);
    no_slack.buses[2].bus_type = BusType::Pq;
    assert!(matches!(
        no_slack.validate(),
        Err(DcopfError::InvalidSlackBus { slack_count: 0 })
    ));

    let mut two_slack = three_bus_triangle_grid(100.0);
    two_slack.buses[0].bus_type = BusType::Slack;
    assert!(matches!(
        two_slack.validate(),
        Err(DcopfError::InvalidSlackBus { slack_count: 2 })
    ));

    // 3. Self-loop, zero reactance, duplicate bus ID, negative quadratic c2.
    let mut self_loop = three_bus_triangle_grid(100.0);
    self_loop.branches[0].to_bus = self_loop.branches[0].from_bus;
    assert!(self_loop.validate().is_err());

    let mut zero_x = three_bus_triangle_grid(100.0);
    zero_x.branches[0].x_pu = 0.0;
    assert!(zero_x.validate().is_err());

    let mut dup_bus = three_bus_triangle_grid(100.0);
    dup_bus.buses[1].id = 1;
    assert!(matches!(
        dup_bus.validate(),
        Err(DcopfError::DuplicateId {
            entity: "bus",
            id: 1
        })
    ));

    let mut non_convex = three_bus_triangle_grid(100.0);
    non_convex.generators[0].cost = CostCurve::Quadratic {
        c2: -0.01,
        c1: 10.0,
        c0: 0.0,
    };
    assert!(non_convex.validate().is_err());
}

#[test]
fn edge_bridge_line_policy_and_infeasible_vs_voll_recovery() {
    // 1. IEEE 14 has radial bridge branch 7->8 (index 13).
    let g14 = ieee14().unwrap();
    let ptdf = PtdfMatrix::compute(&g14, &PtdfConfig::default()).unwrap();
    let err_cfg = LodfConfig {
        bridge_policy: BridgeLinePolicy::ErrorOnBridge,
        ..LodfConfig::default()
    };
    assert!(matches!(
        LodfMatrix::compute(&ptdf, &err_cfg),
        Err(DcopfError::IslandingContingency { .. })
    ));

    let skip_lodf = LodfMatrix::compute(&ptdf, &LodfConfig::default()).unwrap();
    assert!(skip_lodf.is_islanding.iter().any(|&b| b));

    // 2. Strictly infeasible thermal limit without VoLL -> clean Err(Infeasible); with VoLL -> feasible.
    let mut g_tight = three_bus_triangle_grid(100.0);
    // Bus 3 load is 90 MW, Gen 3 has 0 capacity, lines 1-3 & 2-3 limited to 10 MW each => max 20 MW delivery!
    g_tight.generators[2].p_max_mw = 0.0;
    g_tight.branches[1].rate_a_mw = 10.0;
    g_tight.branches[2].rate_a_mw = 10.0;

    for method in [LpMethod::RevisedSimplex, LpMethod::InteriorPoint] {
        let mut cfg = ScDcOpfConfig::default();
        cfg.lp.method = method;
        let res = solve_dcopf(&g_tight, &cfg);
        assert!(res.is_err(), "expected clean Infeasible error, got Ok");
    }

    let cfg_voll = ScDcOpfConfig {
        load_shed_voll: Some(5000.0),
        ..ScDcOpfConfig::default()
    };
    let sol_voll = solve_dcopf(&g_tight, &cfg_voll).unwrap();
    assert_close(sol_voll.load_shed_mw[2], 70.0, 1e-7, 1e-7, "VoLL load shed");
}

#[test]
fn edge_collinear_ols_and_singular_matrices() {
    // 1. Perfectly collinear design matrix (col 2 = 2 * col 1).
    let x_collinear = DenseMatrix::from_row_major(
        6,
        3,
        vec![
            1.0, 1.0, 2.0, //
            1.0, 2.0, 4.0, //
            1.0, 3.0, 6.0, //
            1.0, 4.0, 8.0, //
            1.0, 5.0, 10.0, //
            1.0, 6.0, 12.0,
        ],
    )
    .unwrap();
    let y = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert!(estimate_ols_inference(&x_collinear, &y, None, 0).is_err());

    // 2. Singular dense matrix & non-SPD Cholesky.
    let sing = DenseMatrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    assert!(matches!(
        sing.solve_lu(&[3.0, 6.0]),
        Err(DcopfError::SingularMatrix { .. })
    ));
    let non_spd = DenseMatrix::from_row_major(2, 2, vec![1.0, 3.0, 3.0, 1.0]).unwrap();
    assert!(matches!(
        non_spd.cholesky(),
        Err(DcopfError::NotPositiveDefinite { .. })
    ));

    // 3. Singular sparse CSC matrix.
    let sp_sing = CscMatrix::from_triplets(
        2,
        2,
        &[
            CooTriplet {
                row: 0,
                col: 0,
                value: 1.0,
            },
            CooTriplet {
                row: 0,
                col: 1,
                value: 1.0,
            },
            CooTriplet {
                row: 1,
                col: 0,
                value: 1.0,
            },
            CooTriplet {
                row: 1,
                col: 1,
                value: 1.0,
            },
        ],
    )
    .unwrap();
    assert!(SparseLu::factorize(&sp_sing, 0.1).is_err());
    assert!(SparseCholesky::factorize(&sp_sing, OrderingMethod::Natural, false, 1e-12).is_err());
}

#[test]
fn edge_tiny_n_single_bus_and_insufficient_samples() {
    // 1. Single-bus 0-branch economic dispatch (N=1, L=0, G=1).
    let single_bus = PowerGrid {
        name: String::from("SingleBus"),
        base_mva: 100.0,
        buses: vec![Bus {
            id: 1,
            name: String::from("CopperPlate"),
            bus_type: BusType::Slack,
            pd_mw: 42.5,
            base_kv: 138.0,
            area: 1,
        }],
        branches: Vec::new(),
        generators: vec![Generator {
            id: 1,
            bus_id: 1,
            fuel_type: String::from("NG"),
            p_min_mw: 0.0,
            p_max_mw: 100.0,
            ramp_up_mw_per_h: f64::INFINITY,
            ramp_down_mw_per_h: f64::INFINITY,
            cost: CostCurve::Linear { c1: 31.25, c0: 5.0 },
            in_service: true,
        }],
        storage: Vec::new(),
    };
    let sol = solve_dcopf(&single_bus, &ScDcOpfConfig::default()).unwrap();
    assert_close(sol.dispatch_mw[0], 42.5, 1e-12, 1e-12, "1-bus dispatch");
    assert_close(
        sol.total_cost,
        42.5 * 31.25 + 5.0,
        1e-11,
        1e-11,
        "1-bus cost",
    );
    assert_close(sol.lmp.bus_lmps[0].total, 31.25, 1e-12, 1e-12, "1-bus LMP");
    assert_close(
        sol.lmp.bus_lmps[0].congestion,
        0.0,
        1e-12,
        0.0,
        "1-bus cong",
    );

    // 2. WelfordStats DOF guards for n=0, 1, 2, 3.
    let mut wf = WelfordStats::new();
    assert!(matches!(
        wf.mean(),
        Err(DcopfError::InsufficientSampleSize { .. })
    ));
    wf.push(1.0).unwrap();
    assert_close(wf.mean().unwrap(), 1.0, 1e-15, 0.0, "n=1 mean");
    assert!(wf.sample_variance().is_err());
    wf.push(2.0).unwrap();
    assert_close(wf.sample_variance().unwrap(), 0.5, 1e-15, 0.0, "n=2 var");
    assert!(wf.sample_skewness().is_err());
    wf.push(4.0).unwrap();
    assert!(wf.sample_skewness().is_ok());
    assert!(wf.sample_excess_kurtosis().is_err());
    wf.push(5.0).unwrap();
    assert!(wf.sample_excess_kurtosis().is_ok());

    // 3. OLS with n <= k returns clean Err.
    let x_small = DenseMatrix::from_row_major(2, 2, vec![1.0, 0.0, 1.0, 1.0]).unwrap();
    assert!(estimate_ols_inference(&x_small, &[1.0, 2.0], None, 0).is_err());
}

#[test]
fn edge_extreme_parameters_zero_load_and_fixed_generators() {
    // 1. Zero-load grid across all buses.
    let mut g_zero = ieee14().unwrap();
    for b in &mut g_zero.buses {
        b.pd_mw = 0.0;
    }
    let sol_zero = solve_dcopf(&g_zero, &ScDcOpfConfig::default()).unwrap();
    assert_close(
        sol_zero.audit.power_balance_error_mw,
        0.0,
        1e-10,
        0.0,
        "zero load PB",
    );

    // 2. Fixed generator (p_min == p_max) + extreme small reactance (1e-5 pu) & large load (1e5 MW).
    let mut g_ext = three_bus_triangle_grid(1e6);
    for br in &mut g_ext.branches {
        br.rate_a_mw = 1e6;
        br.rate_b_mw = 1e6;
        br.rate_c_mw = 1e6;
    }
    g_ext.buses[2].pd_mw = 100_000.0;
    g_ext.generators[0].p_min_mw = 25_000.0;
    g_ext.generators[0].p_max_mw = 25_000.0;
    g_ext.generators[1].p_max_mw = 200_000.0;
    g_ext.generators[2].p_max_mw = 200_000.0;
    g_ext.branches[0].x_pu = 1e-5;
    let sol_ext = solve_dcopf(&g_ext, &ScDcOpfConfig::default()).unwrap();
    assert_close(sol_ext.dispatch_mw[0], 25_000.0, 1e-5, 1e-8, "fixed gen");
    assert_close(sol_ext.dispatch_mw[1], 75_000.0, 1e-5, 1e-8, "marginal gen");
    assert_close(
        sol_ext.lmp.bus_lmps[2].total,
        20.0,
        1e-8,
        1e-8,
        "extreme LMP",
    );
}

#[test]
fn edge_csv_malformed_and_missing_file_errors() {
    assert!(CsvTable::parse_str("a,b\n1,\"unclosed", "bad.csv", 0).is_err());
    assert!(CsvTable::from_path(
        PathBuf::from("/nonexistent_dcopf_file_12345.csv").as_path(),
        0
    )
    .is_err());
    let tbl = CsvTable::parse_str("a,b\n1,not_a_number\n", "badnum.csv", 0).unwrap();
    assert!(tbl.column_f64("b").is_err());
    assert!(tbl.column_f64("missing_col").is_err());
}

#[test]
fn edge_lp_fixed_variables_redundant_constraints_and_empty_rows() {
    // min 3 x0 - 2 x1 + 5
    // s.t. x0 = 4 (fixed), x0 + x1 <= 10, 2 x0 + 2 x1 <= 20 (redundant), x1 in [1, 8].
    // Optimal: x0 = 4, x1 = 6, obj = 12 - 12 + 5 = 5.
    let lp = LpProblem {
        objective: vec![3.0, -2.0],
        objective_offset: 5.0,
        bounds: vec![VarBound::fixed(4.0), VarBound::boxed(1.0, 8.0)],
        constraints: vec![
            LinearConstraint {
                terms: vec![(0, 1.0), (1, 1.0)],
                sense: Sense::Le,
                rhs: 10.0,
            },
            LinearConstraint {
                terms: vec![(0, 2.0), (1, 2.0)],
                sense: Sense::Le,
                rhs: 20.0,
            },
        ],
    };

    for method in [LpMethod::RevisedSimplex, LpMethod::InteriorPoint] {
        let cfg = LpConfig {
            method,
            ..LpConfig::default()
        };
        let sol = solve_lp(&lp, &cfg).unwrap();
        assert_eq!(sol.status, LpStatus::Optimal);
        assert_close(sol.x[0], 4.0, 1e-9, 1e-9, "LP fixed x0");
        assert_close(sol.x[1], 6.0, 1e-9, 1e-9, "LP opt x1");
        assert_close(sol.objective_value, 5.0, 1e-9, 1e-9, "LP opt obj");
    }
}

#[test]
fn real_eia_860_923_empirical_fleet_end_to_end_verification() {
    let Ok(dir) = env::var("REAL_DATA_DIR") else {
        return;
    };
    let p860 = PathBuf::from(&dir).join("eia_form860_generators_real.csv");
    let p923 = PathBuf::from(&dir).join("eia_form923_gen_fuel_real.csv");
    if !p860.exists() || !p923.exists() {
        return;
    }

    let g860 = load_eia860_csv(&p860).unwrap();
    let g923 = load_eia923_csv(&p923).unwrap();
    let summary = calibrate_eia_fleet(&g860, &g923, &FuelPriceAssumption::default()).unwrap();

    // Verify sorted merit order and positive economic calibration.
    for w in summary.units.windows(2) {
        assert!(w[0].marginal_cost_per_mwh <= w[1].marginal_cost_per_mwh + 1e-12);
    }
    assert!(summary.total_capacity_mw > 50_000.0);

    let g30_eia = apply_eia_calibration(&ieee30().unwrap(), &summary).unwrap();
    let mut cfg_s = ScDcOpfConfig {
        contingencies: ContingencySpec::AllNonIslanding,
        ..ScDcOpfConfig::default()
    };
    cfg_s.lp.method = LpMethod::RevisedSimplex;
    let mut cfg_i = cfg_s.clone();
    cfg_i.lp.method = LpMethod::InteriorPoint;

    let sol_s = solve_dcopf(&g30_eia, &cfg_s).unwrap();
    let sol_i = solve_dcopf(&g30_eia, &cfg_i).unwrap();
    assert_close(
        sol_s.total_cost,
        sol_i.total_cost,
        1e-7,
        1e-8,
        "EIA IEEE30 N-1 Simplex vs IPM",
    );
    verify_merchandising_surplus(&sol_s.lmp, 1e-8).unwrap();
    verify_merchandising_surplus(&sol_i.lmp, 1e-8).unwrap();
}

#[test]
fn audit_extreme_tail_t_f_overflow_and_phase_shifter_annual_rent_identity() {
    // 1. Extreme finite inputs to student_t and F distributions must never emit NaN via inf/inf.
    assert_close(
        student_t_cdf(1e200, 10.0).unwrap(),
        1.0,
        1e-15,
        0.0,
        "t_cdf extreme +",
    );
    assert_close(
        student_t_cdf(-1e200, 10.0).unwrap(),
        0.0,
        1e-15,
        0.0,
        "t_cdf extreme -",
    );
    assert_close(
        f_cdf(1e300, 100.0, 10.0).unwrap(),
        1.0,
        1e-15,
        0.0,
        "f_cdf extreme",
    );
    assert_close(
        f_sf(1e300, 100.0, 10.0).unwrap(),
        0.0,
        1e-15,
        0.0,
        "f_sf extreme",
    );

    // 2. Annual dispatch per-constraint congestion rent must sum to exact settlement congestion rent
    //    even when phase-shifting transformers are present (shift_deg != 0).
    let mut grid = three_bus_triangle_grid(50.0);
    grid.branches[0].shift_deg = 4.5;
    let profile = HourlyProfile {
        num_hours: 4,
        nodal_demand_mw: vec![
            vec![0.0, 0.0, 90.0],
            vec![0.0, 0.0, 95.0],
            vec![0.0, 0.0, 88.0],
            vec![0.0, 0.0, 92.0],
        ],
        gen_availability: vec![vec![1.0, 1.0, 1.0]; 4],
    };
    let ann = run_annual_dispatch(&grid, &profile, &AnnualDispatchConfig::default()).unwrap();
    let sum_freq_rent: f64 = ann
        .congestion_frequencies
        .iter()
        .map(|cf| cf.total_congestion_rent)
        .sum();
    assert_close(
        sum_freq_rent,
        ann.total_congestion_rent,
        1e-9,
        1e-9,
        "phase-shifter annual congestion rent attribution",
    );
}
