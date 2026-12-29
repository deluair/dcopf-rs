//! Comprehensive verification suite for `dcopf-core`:
//! - 1e-12 numerical linear algebra & special statistical functions
//! - Deterministic PRNG & distribution samplers
//! - Exact PTDF, N-1 LODF, OTDF, N-k GLODF, phase-shifters, parallel circuits, and negative reactance
//! - Revised Simplex vs Mehrotra Primal-Dual IPM parity (including Beale degeneracy, infeasibility, unboundedness)
//! - 4-way DC-OPF parity (PTDF/Angle x Simplex/IPM) on IEEE 14, 30, 118, and Synthetic 300 (< 1e-8)
//! - N-1 SC-DCOPF, reference-bus invariance, Hogan merchandising surplus identity, multi-period ramping/storage/reserves
//! - Parallel 8,760-hour / rolling-horizon dispatch, OLS/HC1/HAC/CR1/bootstrap/permutation econometrics
//! - RFC-4180 CSV / JSON I/O and real EIA Form 860/923 empirical fleet calibration

use std::env;
use std::f64::consts::PI;
use std::path::PathBuf;

use dcopf_core::{
    analyze_annual_price_load_econometrics, apply_eia_calibration, calibrate_eia_fleet, chi2_cdf,
    chi2_inv_cdf, chi2_sf, compute_glodf, decompose_lmp, erfc_approx, estimate_ols_inference,
    f_cdf, f_inv_cdf, f_sf, ieee118, ieee14, ieee30, ln_beta, ln_gamma, load_eia860_csv,
    load_eia923_csv, log_sum_exp, normal_cdf, normal_inv_cdf, permutation_test_two_sample,
    regularized_gamma_p, regularized_gamma_q, regularized_incomplete_beta, run_annual_dispatch,
    solve_dcopf, solve_lp, solve_multi_period, student_t_cdf, student_t_inv_cdf,
    student_t_two_sided_pvalue, synthetic_grid_300, verify_merchandising_surplus,
    AnnualDispatchConfig, BootstrapConfig, Branch, BridgeLinePolicy, Bus, BusType, ContingencySpec,
    CooTriplet, CostCurve, CscMatrix, CsvStreamReader, CsvTable, DcOpfFormulation, DcopfError,
    DenseMatrix, DispatchMode, FuelPriceAssumption, Generator, HourlyProfile, JsonValue,
    LinearConstraint, LmpInput, LodfConfig, LodfMatrix, LossModel, LpConfig, LpMethod, LpProblem,
    LpStatus, MultiPeriodConfig, MultiPeriodProblem, NeumaierSum, OrderingMethod, PiecewiseSegment,
    PowerGrid, PtdfConfig, PtdfMatrix, ReferenceHub, ScDcOpfConfig, Sense, SparseCholesky,
    SparseLu, SplitMix64, StorageUnit, SusceptanceConfig, SusceptanceModel, SyntheticGridConfig,
    VarBound, WeightedStats, WelfordStats, Xoshiro256PlusPlus, Xoshiro256StarStar,
};

fn assert_close(actual: f64, expected: f64, abs_tol: f64, rel_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol + rel_tol * expected.abs();
    assert!(
        diff <= bound,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > bound={bound:.3e}"
    );
}

// ============================================================================
// 1. LINEAR ALGEBRA & SPECIAL STATISTICAL FUNCTIONS (1e-12 PRECISION)
// ============================================================================

#[test]
fn linalg_dense_lu_cholesky_qr_and_jacobi_eigen() {
    // Symmetric positive definite 4x4 Hilbert-shifted test matrix.
    let n = 4;
    let mut data = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            data[i * n + j] = 1.0 / ((i + j + 1) as f64) + if i == j { 2.0 } else { 0.0 };
        }
    }
    let a = DenseMatrix::from_row_major(n, n, data).unwrap();
    let x_true = vec![1.5, -2.25, 3.75, -0.5];
    let b = a.matvec(&x_true).unwrap();

    // LU solve
    let x_lu = a.solve_lu(&b).unwrap();
    for i in 0..n {
        assert_close(x_lu[i], x_true[i], 1e-13, 1e-13, "dense LU");
    }

    // Cholesky solve and L * L^T == A
    let l = a.cholesky().unwrap();
    let llt = l.matmul(&l.transpose()).unwrap();
    for i in 0..n {
        for j in 0..n {
            assert_close(
                llt.get(i, j).unwrap(),
                a.get(i, j).unwrap(),
                1e-13,
                1e-13,
                "Cholesky L*L^T",
            );
        }
    }
    let x_chol = a.solve_cholesky(&b).unwrap();
    for i in 0..n {
        assert_close(x_chol[i], x_true[i], 1e-13, 1e-13, "dense Cholesky solve");
    }

    // Householder QR overdetermined least-squares: A_tall * beta_true + orthogonal residual.
    let m = 6;
    let k = 3;
    let x_tall = DenseMatrix::from_row_major(
        m,
        k,
        vec![
            1.0, 0.0, 1.0, //
            1.0, 1.0, 2.0, //
            1.0, 2.0, 0.0, //
            1.0, 3.0, 3.0, //
            1.0, 4.0, 1.0, //
            1.0, 5.0, 4.0,
        ],
    )
    .unwrap();
    let beta_true = vec![2.5, -1.25, 0.75];
    let y_exact = x_tall.matvec(&beta_true).unwrap();
    let beta_qr = x_tall.solve_qr(&y_exact).unwrap();
    for j in 0..k {
        assert_close(beta_qr[j], beta_true[j], 1e-12, 1e-12, "QR exact");
    }

    // Jacobi eigendecomposition: A * V == V * diag(evals) and V^T * V == I.
    let (evals, evecs) = a.jacobi_eigen(1e-14, 100).unwrap();
    for i in 1..n {
        assert!(
            evals[i - 1] <= evals[i],
            "eigenvalues must be sorted ascending"
        );
    }
    let av = a.matmul(&evecs).unwrap();
    let vtv = evecs.transpose().matmul(&evecs).unwrap();
    for i in 0..n {
        for (j, &eval_j) in evals.iter().enumerate() {
            let expected_vtv = if i == j { 1.0 } else { 0.0 };
            assert_close(
                vtv.get(i, j).unwrap(),
                expected_vtv,
                1e-12,
                1e-12,
                "V^T V == I",
            );
            assert_close(
                av.get(i, j).unwrap(),
                evecs.get(i, j).unwrap() * eval_j,
                1e-12,
                1e-12,
                "A V == V Lambda",
            );
        }
    }
}

#[test]
fn linalg_sparse_cholesky_indefinite_and_sparse_lu() {
    // 1. Symmetric positive definite tridiagonal 20x20 matrix with duplicate triplets.
    let n = 20;
    let mut triplets = Vec::new();
    for i in 0..n {
        triplets.push(CooTriplet {
            row: i,
            col: i,
            value: 2.5,
        });
        triplets.push(CooTriplet {
            row: i,
            col: i,
            value: 1.5, // duplicate summed to 4.0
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
    let csc = CscMatrix::from_triplets(n, n, &triplets).unwrap();
    let csr = csc.to_csr().unwrap();
    let csc_rt = csr.to_csc().unwrap();
    assert_eq!(csc.nnz(), csc_rt.nnz());

    let x_true: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.25 - 2.0).collect();
    let rhs = csc.matvec(&x_true).unwrap();

    for ordering in [OrderingMethod::Natural, OrderingMethod::MinimumDegree] {
        let mut chol = SparseCholesky::factorize(&csc, ordering, true, 1e-14).unwrap();
        let (x_sol, rel_res) = chol.solve_refined(&csc, &rhs, 2).unwrap();
        assert!(rel_res < 1e-14, "relative residual too large: {rel_res:e}");
        for i in 0..n {
            assert_close(x_sol[i], x_true[i], 1e-12, 1e-12, "SparseCholesky SPD");
        }
        // Test numeric refactorization with upper-triangular only matrix + solve_refined_symmetric_upper.
        let mut upper_triplets = Vec::new();
        for i in 0..n {
            upper_triplets.push(CooTriplet {
                row: i,
                col: i,
                value: 5.0,
            });
            if i + 1 < n {
                upper_triplets.push(CooTriplet {
                    row: i,
                    col: i + 1,
                    value: -1.0,
                });
            }
        }
        let upper = CscMatrix::from_triplets(n, n, &upper_triplets).unwrap();
        let rhs2 = upper.matvec_symmetric_upper(&x_true).unwrap();
        chol.refactorize_numeric(&upper, true, 1e-14).unwrap();
        let (x_sol2, rel_res2) = chol
            .solve_refined_symmetric_upper(&upper, &rhs2, 2)
            .unwrap();
        assert!(rel_res2 < 1e-14);
        for i in 0..n {
            assert_close(
                x_sol2[i],
                x_true[i],
                1e-12,
                1e-12,
                "SparseCholesky upper refac",
            );
        }
    }

    // 2. General non-symmetric matrix via SparseLu (including transpose solve).
    let ns_triplets = vec![
        CooTriplet {
            row: 0,
            col: 0,
            value: 0.0,
        },
        CooTriplet {
            row: 0,
            col: 1,
            value: 3.0,
        },
        CooTriplet {
            row: 0,
            col: 2,
            value: -1.0,
        },
        CooTriplet {
            row: 1,
            col: 0,
            value: 2.0,
        },
        CooTriplet {
            row: 1,
            col: 1,
            value: -1.0,
        },
        CooTriplet {
            row: 1,
            col: 3,
            value: 4.0,
        },
        CooTriplet {
            row: 2,
            col: 0,
            value: -5.0,
        },
        CooTriplet {
            row: 2,
            col: 2,
            value: 2.0,
        },
        CooTriplet {
            row: 3,
            col: 1,
            value: 1.0,
        },
        CooTriplet {
            row: 3,
            col: 2,
            value: 3.0,
        },
        CooTriplet {
            row: 3,
            col: 3,
            value: -2.0,
        },
    ];
    let a_ns = CscMatrix::from_triplets(4, 4, &ns_triplets).unwrap();
    let lu = SparseLu::factorize(&a_ns, 0.1).unwrap();
    let v = vec![1.0, -2.0, 3.0, 0.5];
    let b_ns = a_ns.matvec(&v).unwrap();
    let x_ns = lu.solve(&b_ns).unwrap();
    let bt_ns = a_ns.matvec_transpose(&v).unwrap();
    let xt_ns = lu.solve_transpose(&bt_ns).unwrap();
    for i in 0..4 {
        assert_close(x_ns[i], v[i], 1e-13, 1e-13, "SparseLu solve");
        assert_close(xt_ns[i], v[i], 1e-13, 1e-13, "SparseLu solve_transpose");
    }
}

#[test]
fn linalg_special_functions_and_moments_to_1e12() {
    // 1. Neumaier compensated summation against catastrophic cancellation.
    let mut sum = NeumaierSum::new();
    sum.add(1.0);
    sum.add(1e16);
    sum.add(1.0);
    sum.add(-1e16);
    assert_close(sum.total(), 2.0, 1e-15, 0.0, "NeumaierSum");

    // 2. Welford / Pebay unbiased moments on known dataset [2, 4, 4, 4, 5, 5, 7, 9].
    let sample = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
    let mut wf = WelfordStats::new();
    for &v in &sample {
        wf.push(v).unwrap();
    }
    assert_close(wf.mean().unwrap(), 5.0, 1e-14, 0.0, "Welford mean");
    // Sum (x - 5)^2 = 9+1+1+1+0+0+4+16 = 32; unbiased var = 32 / 7.
    assert_close(
        wf.sample_variance().unwrap(),
        32.0 / 7.0,
        1e-14,
        1e-14,
        "Welford var",
    );
    assert!(wf.sample_skewness().unwrap().is_finite());
    assert!(wf.sample_excess_kurtosis().unwrap().is_finite());

    // 3. WeightedStats with uniform weights equals Welford unbiased variance.
    let mut wt = WeightedStats::new();
    for &v in &sample {
        wt.push(v, 3.0).unwrap();
    }
    assert_close(wt.mean().unwrap(), 5.0, 1e-14, 0.0, "Weighted mean");
    assert_close(
        wt.unbiased_variance().unwrap(),
        32.0 / 7.0,
        1e-14,
        1e-14,
        "Weighted var",
    );
    assert_close(wt.effective_sample_size(), 8.0, 1e-14, 0.0, "N_eff");

    // 4. log_sum_exp stability.
    assert_close(
        log_sum_exp(&[1000.0, 1000.0, 1000.0]).unwrap(),
        1000.0 + 3.0f64.ln(),
        1e-12,
        1e-12,
        "log_sum_exp large",
    );
    assert_close(
        log_sum_exp(&[-1000.0, -1000.0]).unwrap(),
        -1000.0 + 2.0f64.ln(),
        1e-12,
        1e-12,
        "log_sum_exp small",
    );

    // 5. erfc & Normal CDF / inverse CDF to 1e-13.
    assert_close(erfc_approx(0.0), 1.0, 1e-15, 0.0, "erfc(0)");
    assert_close(
        erfc_approx(1.0),
        0.157_299_207_050_285_13,
        1e-14,
        1e-13,
        "erfc(1)",
    );
    assert_close(
        erfc_approx(2.0),
        0.004_677_734_981_047_266,
        1e-14,
        1e-13,
        "erfc(2)",
    );
    assert_close(
        erfc_approx(5.0),
        1.537_459_794_428_034_8e-12,
        1e-24,
        1e-12,
        "erfc(5)",
    );
    assert_close(
        erfc_approx(-1.0),
        2.0 - erfc_approx(1.0),
        1e-14,
        1e-14,
        "erfc symmetry",
    );

    for &p in &[1e-6, 1e-3, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999, 1.0 - 1e-6] {
        let z = normal_inv_cdf(p).unwrap();
        assert_close(
            normal_cdf(z),
            p,
            1e-13,
            1e-12,
            "normal_cdf(normal_inv_cdf(p))",
        );
    }

    // 6. ln_gamma & ln_beta exact values.
    assert_close(
        ln_gamma(0.5).unwrap(),
        0.5 * PI.ln(),
        1e-13,
        1e-13,
        "ln_gamma(0.5)",
    );
    assert_close(
        ln_gamma(6.0).unwrap(),
        120.0f64.ln(),
        1e-13,
        1e-13,
        "ln_gamma(6)",
    );
    assert_close(
        ln_beta(2.0, 3.0).unwrap(),
        (1.0 / 12.0f64).ln(),
        1e-13,
        1e-13,
        "ln_beta(2,3)",
    );

    // 7. Regularized incomplete Gamma exact identities & chi2 roundtrips.
    for &x in &[0.1, 1.0, 3.5, 12.0] {
        let p1 = regularized_gamma_p(1.0, x).unwrap();
        let q1 = regularized_gamma_q(1.0, x).unwrap();
        assert_close(p1, 1.0 - (-x).exp(), 1e-13, 1e-13, "P(1,x)");
        assert_close(q1, (-x).exp(), 1e-13, 1e-13, "Q(1,x)");
        assert_close(p1 + q1, 1.0, 1e-14, 0.0, "P+Q=1");
        assert_close(
            regularized_gamma_p(2.0, x).unwrap(),
            1.0 - (1.0 + x) * (-x).exp(),
            1e-13,
            1e-13,
            "P(2,x)",
        );
    }
    for &df in &[1.0, 2.0, 5.0, 30.0] {
        for &p in &[0.01, 0.05, 0.5, 0.95, 0.99] {
            let x = chi2_inv_cdf(p, df).unwrap();
            assert_close(chi2_cdf(x, df).unwrap(), p, 1e-12, 1e-12, "chi2 roundtrip");
            assert_close(chi2_sf(x, df).unwrap(), 1.0 - p, 1e-12, 1e-12, "chi2_sf");
        }
    }

    // 8. Incomplete Beta, Student-t (exact df=1 Cauchy & df=2), and F vs t^2 identity.
    assert_close(
        regularized_incomplete_beta(0.3, 1.0, 4.0).unwrap(),
        1.0 - 0.7f64.powi(4),
        1e-13,
        1e-13,
        "I_x(1,4)",
    );
    assert_close(
        regularized_incomplete_beta(0.4, 3.0, 5.0).unwrap()
            + regularized_incomplete_beta(0.6, 5.0, 3.0).unwrap(),
        1.0,
        1e-13,
        0.0,
        "Beta symmetry",
    );
    // Exact df=1 (Cauchy) and df=2 Student-t CDFs.
    assert_close(
        student_t_cdf(1.0, 1.0).unwrap(),
        0.75,
        1e-13,
        1e-13,
        "t(1) at 1.0",
    );
    let t2 = 2.0;
    assert_close(
        student_t_cdf(t2, 2.0).unwrap(),
        0.5 + t2 / (2.0 * (2.0 + t2 * t2).sqrt()),
        1e-13,
        1e-13,
        "t(2) exact",
    );
    for &df in &[1.0, 2.0, 10.0, 100.0] {
        for &p in &[0.005, 0.025, 0.25, 0.75, 0.975, 0.995] {
            let t = student_t_inv_cdf(p, df).unwrap();
            assert_close(
                student_t_cdf(t, df).unwrap(),
                p,
                1e-12,
                1e-12,
                "t roundtrip",
            );
        }
        // F_{1, df}(t^2) == 1 - two_sided_pvalue(t, df)
        let t_val = 2.34;
        assert_close(
            f_sf(t_val * t_val, 1.0, df).unwrap(),
            student_t_two_sided_pvalue(t_val, df).unwrap(),
            1e-12,
            1e-12,
            "F_{1,df} vs t_df^2",
        );
    }
    for &(d1, d2) in &[(1.0, 10.0), (3.0, 25.0), (10.0, 100.0)] {
        for &p in &[0.05, 0.5, 0.95, 0.99] {
            let f_val = f_inv_cdf(p, d1, d2).unwrap();
            assert_close(
                f_cdf(f_val, d1, d2).unwrap(),
                p,
                1e-12,
                1e-12,
                "F roundtrip",
            );
            assert_close(f_sf(f_val, d1, d2).unwrap(), 1.0 - p, 1e-12, 1e-12, "F sf");
        }
    }
}

// ============================================================================
// 2. DETERMINISTIC PRNG & DISTRIBUTION SAMPLERS
// ============================================================================

#[test]
fn rng_determinism_jump_and_distribution_moments() {
    let mut sm1 = SplitMix64::new(42);
    let mut sm2 = SplitMix64::new(42);
    assert_eq!(sm1.next_u64(), sm2.next_u64());

    let mut r1 = Xoshiro256StarStar::seed_from_u64(12345);
    let mut r2 = Xoshiro256StarStar::seed_from_u64(12345);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
    let mut jumped = r1.clone();
    jumped.jump();
    assert_ne!(r1.next_u64(), jumped.next_u64());

    // Verify Gamma (alpha < 1 and alpha > 1), Beta, Dirichlet, Box-Muller, Student-t moments.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);
    let n = 40_000;
    let mut norm_wf = WelfordStats::new();
    let mut gamma_lo_wf = WelfordStats::new();
    let mut gamma_hi_wf = WelfordStats::new();
    let mut beta_wf = WelfordStats::new();
    let mut t_wf = WelfordStats::new();

    for _ in 0..n {
        let (z1, z2) = rng.next_box_muller_pair();
        norm_wf.push(z1).unwrap();
        norm_wf.push(z2).unwrap();
        gamma_lo_wf.push(rng.next_gamma(0.5, 2.0).unwrap()).unwrap(); // mean=1, var=2
        gamma_hi_wf.push(rng.next_gamma(3.5, 1.5).unwrap()).unwrap(); // mean=5.25, var=7.875
        beta_wf.push(rng.next_beta(2.0, 5.0).unwrap()).unwrap(); // mean=2/7
        t_wf.push(rng.next_student_t(10.0).unwrap()).unwrap(); // mean=0, var=10/8=1.25
    }
    assert!(norm_wf.mean().unwrap().abs() < 0.02);
    assert!((norm_wf.sample_variance().unwrap() - 1.0).abs() < 0.03);
    assert!((gamma_lo_wf.mean().unwrap() - 1.0).abs() < 0.03);
    assert!((gamma_hi_wf.mean().unwrap() - 5.25).abs() < 0.06);
    assert!((beta_wf.mean().unwrap() - 2.0 / 7.0).abs() < 0.01);
    assert!(t_wf.mean().unwrap().abs() < 0.03);
    assert!((t_wf.sample_variance().unwrap() - 1.25).abs() < 0.06);

    let dir = rng.next_dirichlet(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let sum_dir: f64 = dir.iter().sum();
    assert_close(sum_dir, 1.0, 1e-14, 0.0, "Dirichlet simplex sum");
    assert!(dir.iter().all(|&v| v > 0.0));
}

// ============================================================================
// 3. EXACT PTDF, N-1 LODF, OTDF, GLODF, PHASE-SHIFTERS, SERIES COMP, PARALLEL
// ============================================================================

#[test]
fn ptdf_lodf_exact_direct_outage_parity_on_ieee14_and_ieee30() {
    for grid in [ieee14().unwrap(), ieee30().unwrap()] {
        let topo = grid.validate().unwrap();
        assert!(topo.is_connected);

        let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default()).unwrap();
        assert!(ptdf.max_solve_residual < 1e-13);

        let n = grid.buses.len();
        let l = ptdf.matrix.nrows();
        // Slack column must be identically 0.
        for ell in 0..l {
            assert_eq!(ptdf.matrix.get(ell, ptdf.slack_index).unwrap(), 0.0);
            let (u, v) = ptdf.branch_endpoints[ell];
            let self_h = ptdf.matrix.get(ell, u).unwrap() - ptdf.matrix.get(ell, v).unwrap();
            assert!(
                self_h > 0.0 && self_h <= 1.0 + 1e-12,
                "self-PTDF out of (0,1]: {self_h}"
            );
        }

        // Reference-bus shift invariance: shifting slack to bus index 3 matches direct recomputation.
        let shifted = ptdf.shift_reference_bus(3).unwrap();
        let mut grid_re = grid.clone();
        for (i, b) in grid_re.buses.iter_mut().enumerate() {
            if b.bus_type == BusType::Slack {
                b.bus_type = BusType::Pv;
            }
            if i == 3 {
                b.bus_type = BusType::Slack;
            }
        }
        let ptdf_re = PtdfMatrix::compute(&grid_re, &PtdfConfig::default()).unwrap();
        for ell in 0..l {
            for i in 0..n {
                assert_close(
                    shifted.matrix.get(ell, i).unwrap(),
                    ptdf_re.matrix.get(ell, i).unwrap(),
                    1e-11,
                    1e-11,
                    "PTDF slack shift invariance",
                );
            }
        }

        // Balanced injection vector for flow parity test.
        let mut p_inj: Vec<f64> = grid.buses.iter().map(|b| -b.pd_mw).collect();
        let total_pd: f64 = grid.buses.iter().map(|b| b.pd_mw).sum();
        p_inj[ptdf.slack_index] += total_pd;

        let model = SusceptanceModel::build(&grid, &SusceptanceConfig::default()).unwrap();
        let (_angles, f_direct) = model.solve_power_flow(&p_inj).unwrap();
        let f_ptdf = ptdf.base_case_flows(&p_inj).unwrap();
        for ell in 0..l {
            assert_close(
                f_ptdf[ell],
                f_direct[ell],
                1e-10,
                1e-10,
                "PTDF vs B_bus flow",
            );
        }

        // Exact N-1 LODF parity against removing EVERY non-islanding branch directly!
        let lodf = LodfMatrix::compute(&ptdf, &LodfConfig::default()).unwrap();
        for k in 0..l {
            if lodf.is_islanding[k] {
                assert!(topo.bridge_branches.contains(&k));
                continue;
            }
            let f_lodf = lodf.post_contingency_flows(&f_ptdf, k).unwrap();
            let mut g_out = grid.clone();
            g_out.branches[k].in_service = false;
            let m_out = SusceptanceModel::build(&g_out, &SusceptanceConfig::default()).unwrap();
            let (_a_out, f_out_compact) = m_out.solve_power_flow(&p_inj).unwrap();

            let mut out_idx = 0usize;
            for (ell, &f_ell) in f_lodf.iter().enumerate() {
                if ell == k {
                    assert_close(f_ell, 0.0, 1e-12, 0.0, "outaged branch flow == 0");
                } else {
                    assert_close(
                        f_ell,
                        f_out_compact[out_idx],
                        1e-9,
                        1e-9,
                        "LODF post-contingency vs direct re-solve",
                    );
                    out_idx += 1;
                }
            }
        }
    }
}

#[test]
fn phase_shifter_glodf_parallel_and_series_compensation_exact() {
    // 1. Phase-shifting transformer outage on IEEE 14 (branch 0 has shift_deg = 7.5 deg).
    let mut grid = ieee14().unwrap();
    grid.branches[0].shift_deg = 7.5;
    let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default()).unwrap();
    let lodf = LodfMatrix::compute(&ptdf, &LodfConfig::default()).unwrap();
    let model = SusceptanceModel::build(&grid, &SusceptanceConfig::default()).unwrap();

    let mut p_inj: Vec<f64> = grid.buses.iter().map(|b| -b.pd_mw).collect();
    p_inj[0] += grid.total_demand_mw();

    let (_ang, f_dir) = model.solve_power_flow(&p_inj).unwrap();
    let f_ptdf = ptdf.base_case_flows(&p_inj).unwrap();
    for ell in 0..f_dir.len() {
        assert_close(
            f_ptdf[ell],
            f_dir[ell],
            1e-10,
            1e-10,
            "phase-shifter base flow",
        );
    }

    // Trip the phase-shifting transformer itself (branch 0): LODF must still be identically exact!
    let f_post_lodf = lodf.post_contingency_flows(&f_ptdf, 0).unwrap();
    let mut g_trip = grid.clone();
    g_trip.branches[0].in_service = false;
    let m_trip = SusceptanceModel::build(&g_trip, &SusceptanceConfig::default()).unwrap();
    let (_, f_post_dir) = m_trip.solve_power_flow(&p_inj).unwrap();
    for ell in 1..f_ptdf.len() {
        assert_close(
            f_post_lodf[ell],
            f_post_dir[ell - 1],
            1e-9,
            1e-9,
            "phase-shifter outage LODF parity",
        );
    }

    // 2. Simultaneous N-2 outage via GLODF on IEEE 14 (branches 1 and 4).
    let out_set = [1usize, 4usize];
    let glodf = compute_glodf(&ptdf, &out_set, 1e-9).unwrap();
    let mut g_n2 = grid.clone();
    g_n2.branches[1].in_service = false;
    g_n2.branches[4].in_service = false;
    let m_n2 = SusceptanceModel::build(&g_n2, &SusceptanceConfig::default()).unwrap();
    let (_, f_n2_dir) = m_n2.solve_power_flow(&p_inj).unwrap();
    let mut compact_i = 0usize;
    for ell in 0..f_ptdf.len() {
        let f_gl = f_ptdf[ell]
            + glodf.matrix.get(ell, 0).unwrap() * f_ptdf[out_set[0]]
            + glodf.matrix.get(ell, 1).unwrap() * f_ptdf[out_set[1]];
        if out_set.contains(&ell) {
            assert_close(f_gl, 0.0, 1e-10, 0.0, "GLODF outaged line zero");
        } else {
            assert_close(f_gl, f_n2_dir[compact_i], 1e-9, 1e-9, "GLODF N-2 parity");
            compact_i += 1;
        }
    }

    // 3. Parallel corridor: duplicate a radial bridge branch -> neither is a bridge anymore!
    let mut g_par = ieee14().unwrap();
    let bridge_idx = g_par.validate().unwrap().bridge_branches[0];
    let mut twin = g_par.branches[bridge_idx].clone();
    twin.id = 999;
    g_par.branches.push(twin);
    let topo_par = g_par.validate().unwrap();
    assert!(topo_par.bridge_branches.is_empty());
    assert!(topo_par.parallel_corridors >= 1);

    // 4. Series-compensated negative reactance branch (indefinite B'): auto fallback works cleanly.
    let mut g_neg = ieee14().unwrap();
    g_neg.branches[2].x_pu = -0.05; // triggers non-SPD B'
    let m_neg = SusceptanceModel::build(&g_neg, &SusceptanceConfig::default()).unwrap();
    let ptdf_neg = PtdfMatrix::from_susceptance(&m_neg, 2).unwrap();
    let (_, f_neg_dir) = m_neg.solve_power_flow(&p_inj).unwrap();
    let f_neg_ptdf = ptdf_neg.base_case_flows(&p_inj).unwrap();
    for ell in 0..f_neg_dir.len() {
        assert_close(
            f_neg_ptdf[ell],
            f_neg_dir[ell],
            1e-9,
            1e-9,
            "negative reactance PTDF",
        );
    }

    // 5. BridgeLinePolicy::ErrorOnBridge triggers IslandingContingency on IEEE 14.
    let ptdf_14 = PtdfMatrix::compute(&ieee14().unwrap(), &PtdfConfig::default()).unwrap();
    let err = LodfMatrix::compute(
        &ptdf_14,
        &LodfConfig {
            island_tol: 1e-9,
            bridge_policy: BridgeLinePolicy::ErrorOnBridge,
        },
    )
    .unwrap_err();
    assert!(matches!(err, DcopfError::IslandingContingency { .. }));
}

// ============================================================================
// 4. LINEAR PROGRAMMING: REVISED SIMPLEX VS MEHROTRA IPM PARITY & EDGE CASES
// ============================================================================

#[test]
fn lp_simplex_vs_ipm_parity_beale_infeasible_and_unbounded() {
    // 1. Mixed equality/Le/Ge with free + boxed + non-negative + fixed variables.
    let lp = LpProblem {
        objective: vec![2.0, -3.0, 1.5, 4.0, 0.5],
        objective_offset: 10.0,
        bounds: vec![
            VarBound::boxed(1.0, 10.0),
            VarBound::free(),
            VarBound::non_negative(),
            VarBound::fixed(2.0),
            VarBound::boxed(-5.0, 5.0),
        ],
        constraints: vec![
            LinearConstraint {
                terms: vec![(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)],
                sense: Sense::Eq,
                rhs: 12.0,
            },
            LinearConstraint {
                terms: vec![(0, -1.0), (1, 2.0), (4, 1.0)],
                sense: Sense::Le,
                rhs: 8.0,
            },
            LinearConstraint {
                terms: vec![(1, 1.0), (2, -1.0), (4, -2.0)],
                sense: Sense::Ge,
                rhs: -4.0,
            },
        ],
    };

    let cfg_s = LpConfig {
        method: LpMethod::RevisedSimplex,
        ..LpConfig::default()
    };
    let cfg_i = LpConfig {
        method: LpMethod::InteriorPoint,
        ..LpConfig::default()
    };
    let sol_s = solve_lp(&lp, &cfg_s).unwrap();
    let sol_i = solve_lp(&lp, &cfg_i).unwrap();
    assert_eq!(sol_s.status, LpStatus::Optimal);
    assert_eq!(sol_i.status, LpStatus::Optimal);
    assert_close(
        sol_s.objective_value,
        sol_i.objective_value,
        1e-8,
        1e-9,
        "LP obj parity",
    );
    assert!(sol_s.residuals.primal_residual < 1e-9);
    assert!(sol_i.residuals.primal_residual < 1e-8);
    assert!(sol_s.residuals.relative_gap < 1e-9);
    assert!(sol_i.residuals.relative_gap < 1e-8);

    // 2. Beale's classic cycling LP (must terminate cleanly via Bland's rule).
    let beale = LpProblem {
        objective: vec![-0.75, 20.0, -0.5, 6.0],
        objective_offset: 0.0,
        bounds: vec![VarBound::non_negative(); 4],
        constraints: vec![
            LinearConstraint {
                terms: vec![(0, 0.25), (1, -8.0), (2, -1.0), (3, 9.0)],
                sense: Sense::Le,
                rhs: 0.0,
            },
            LinearConstraint {
                terms: vec![(0, 0.5), (1, -12.0), (2, -0.5), (3, 3.0)],
                sense: Sense::Le,
                rhs: 0.0,
            },
            LinearConstraint {
                terms: vec![(2, 1.0)],
                sense: Sense::Le,
                rhs: 1.0,
            },
        ],
    };
    let b_s = solve_lp(&beale, &cfg_s).unwrap();
    let b_i = solve_lp(&beale, &cfg_i).unwrap();
    assert_eq!(b_s.status, LpStatus::Optimal);
    assert_eq!(b_i.status, LpStatus::Optimal);
    assert_close(b_s.objective_value, -1.25, 1e-9, 1e-9, "Beale simplex");
    assert_close(b_i.objective_value, -1.25, 1e-8, 1e-8, "Beale IPM");

    // 3. Infeasible LP.
    let infeas = LpProblem {
        objective: vec![1.0, 1.0],
        objective_offset: 0.0,
        bounds: vec![VarBound::non_negative(); 2],
        constraints: vec![
            LinearConstraint {
                terms: vec![(0, 1.0), (1, 1.0)],
                sense: Sense::Le,
                rhs: 1.0,
            },
            LinearConstraint {
                terms: vec![(0, 1.0), (1, 1.0)],
                sense: Sense::Ge,
                rhs: 5.0,
            },
        ],
    };
    assert_eq!(
        solve_lp(&infeas, &cfg_s).unwrap().status,
        LpStatus::Infeasible
    );
    assert_eq!(
        solve_lp(&infeas, &cfg_i).unwrap().status,
        LpStatus::Infeasible
    );

    // 4. Unbounded LP.
    let unbnd = LpProblem {
        objective: vec![-1.0, -2.0],
        objective_offset: 0.0,
        bounds: vec![VarBound::non_negative(); 2],
        constraints: vec![LinearConstraint {
            terms: vec![(0, 1.0), (1, -1.0)],
            sense: Sense::Le,
            rhs: 10.0,
        }],
    };
    assert_eq!(
        solve_lp(&unbnd, &cfg_s).unwrap().status,
        LpStatus::Unbounded
    );
    assert_eq!(
        solve_lp(&unbnd, &cfg_i).unwrap().status,
        LpStatus::Unbounded
    );
}

// ============================================================================
// 5. DC-OPF, N-1 SC-DCOPF, 4-WAY PARITY, LMP INVARIANCE & MULTI-PERIOD
// ============================================================================

#[test]
fn two_bus_textbook_closed_form_lmp_and_merchandising_surplus() {
    // 2-bus network: Bus 1 (cheap gen $10/MWh, cap 100 MW), Bus 2 (slack, expensive gen $50/MWh,
    // cap 100 MW, load 80 MW), line 1->2 limited to 50 MW.
    // Exact optimum: p1 = 50 MW, p2 = 30 MW, f12 = 50 MW, cost = 50*10 + 30*50 = $2000/h,
    // LMP_1 = $10/MWh, LMP_2 = $50/MWh, mu+ = $40/MWh, Congestion Rent = 40 * 50 = $2000/h.
    let grid = PowerGrid {
        name: String::from("Two-Bus Textbook"),
        base_mva: 100.0,
        buses: vec![
            Bus {
                id: 1,
                name: String::from("CheapGen"),
                bus_type: BusType::Pv,
                pd_mw: 0.0,
                base_kv: 230.0,
                area: 1,
            },
            Bus {
                id: 2,
                name: String::from("LoadSlack"),
                bus_type: BusType::Slack,
                pd_mw: 80.0,
                base_kv: 230.0,
                area: 1,
            },
        ],
        branches: vec![Branch {
            id: 1,
            from_bus: 1,
            to_bus: 2,
            r_pu: 0.01,
            x_pu: 0.1,
            tap_ratio: 1.0,
            shift_deg: 0.0,
            rate_a_mw: 50.0,
            rate_b_mw: 50.0,
            rate_c_mw: 50.0,
            in_service: true,
        }],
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
                cost: CostCurve::Linear { c1: 50.0, c0: 0.0 },
                in_service: true,
            },
        ],
        storage: Vec::new(),
    };

    for formulation in [DcOpfFormulation::PtdfBased, DcOpfFormulation::AngleBased] {
        for method in [LpMethod::RevisedSimplex, LpMethod::InteriorPoint] {
            let mut cfg = ScDcOpfConfig {
                formulation,
                ..ScDcOpfConfig::default()
            };
            cfg.lp.method = method;
            let sol = solve_dcopf(&grid, &cfg).unwrap();
            assert_close(sol.dispatch_mw[0], 50.0, 1e-8, 1e-8, "2-bus p1");
            assert_close(sol.dispatch_mw[1], 30.0, 1e-8, 1e-8, "2-bus p2");
            assert_close(sol.total_cost, 2000.0, 1e-8, 1e-8, "2-bus cost");
            assert_close(sol.lmp.bus_lmps[0].total, 10.0, 1e-8, 1e-8, "2-bus LMP1");
            assert_close(sol.lmp.bus_lmps[1].total, 50.0, 1e-8, 1e-8, "2-bus LMP2");
            assert_close(
                sol.lmp.settlement.merchandising_surplus_settlement,
                2000.0,
                1e-8,
                1e-8,
                "2-bus congestion rent",
            );
            verify_merchandising_surplus(&sol.lmp, 1e-8).unwrap();
        }
    }
}

#[test]
fn four_way_dcopf_and_n1_sc_dcopf_parity_all_standard_grids() {
    let grids = [
        ieee14().unwrap(),
        ieee30().unwrap(),
        ieee118().unwrap(),
        synthetic_grid_300(&SyntheticGridConfig::default()).unwrap(),
    ];

    for grid in &grids {
        let mut cfg_ptdf_s = ScDcOpfConfig {
            formulation: DcOpfFormulation::PtdfBased,
            contingencies: ContingencySpec::None,
            ..ScDcOpfConfig::default()
        };
        cfg_ptdf_s.lp.method = LpMethod::RevisedSimplex;

        let mut cfg_ptdf_i = cfg_ptdf_s.clone();
        cfg_ptdf_i.lp.method = LpMethod::InteriorPoint;

        let mut cfg_ang_s = cfg_ptdf_s.clone();
        cfg_ang_s.formulation = DcOpfFormulation::AngleBased;

        let mut cfg_ang_i = cfg_ang_s.clone();
        cfg_ang_i.lp.method = LpMethod::InteriorPoint;

        let ref_sol = solve_dcopf(grid, &cfg_ptdf_s).unwrap();
        verify_merchandising_surplus(&ref_sol.lmp, 1e-8).unwrap();
        assert!(ref_sol.audit.max_base_flow_violation_mw <= 1e-7);

        for (tag, cfg) in [
            ("ptdf-ipm", &cfg_ptdf_i),
            ("angle-simplex", &cfg_ang_s),
            ("angle-ipm", &cfg_ang_i),
        ] {
            let sol = solve_dcopf(grid, cfg).unwrap();
            assert_close(
                sol.total_cost,
                ref_sol.total_cost,
                1e-7,
                1e-8,
                &format!("{} {tag} cost", grid.name),
            );
            assert_close(
                sol.lmp.load_weighted_lmp,
                ref_sol.lmp.load_weighted_lmp,
                1e-7,
                1e-8,
                &format!("{} {tag} load-weighted LMP", grid.name),
            );
            assert_close(
                sol.lmp.settlement.merchandising_surplus_settlement,
                ref_sol.lmp.settlement.merchandising_surplus_settlement,
                1e-6,
                1e-8,
                &format!("{} {tag} congestion rent", grid.name),
            );
            verify_merchandising_surplus(&sol.lmp, 1e-8).unwrap();
            for (g_idx, (&p_a, &p_r)) in sol
                .dispatch_mw
                .iter()
                .zip(ref_sol.dispatch_mw.iter())
                .enumerate()
            {
                assert_close(
                    p_a,
                    p_r,
                    1e-6,
                    1e-7,
                    &format!("{} {tag} gen {g_idx} dispatch", grid.name),
                );
            }
            for (ell, (&f_a, &f_r)) in sol
                .branch_flows_mw
                .iter()
                .zip(ref_sol.branch_flows_mw.iter())
                .enumerate()
            {
                assert_close(
                    f_a,
                    f_r,
                    1e-6,
                    1e-7,
                    &format!("{} {tag} branch {ell} flow", grid.name),
                );
            }
            // Active load/generator buses must have unique LMPs agreeing across all 4 solver pairs;
            // zero-load/zero-gen series-radial buses (e.g. IEEE 118 Bus 9 between two 500 MW limits)
            // exhibit exact dual degeneracy where Simplex selects a vertex and IPM selects the analytic center.
            let gen_bus_ids: std::collections::HashSet<usize> = grid
                .generators
                .iter()
                .filter(|g| g.in_service)
                .map(|g| g.bus_id)
                .collect();
            for i in 0..grid.buses.len() {
                let b = &grid.buses[i];
                if b.pd_mw.abs() > 0.0 || gen_bus_ids.contains(&b.id) {
                    assert_close(
                        sol.lmp.bus_lmps[i].total,
                        ref_sol.lmp.bus_lmps[i].total,
                        1e-6,
                        1e-7,
                        &format!("{} {tag} bus {i} LMP", grid.name),
                    );
                }
            }
        }

        // N-1 Security-Constrained DC-OPF: Simplex vs IPM parity + zero N-1 violations + cost >= base.
        let mut cfg_n1_s = ScDcOpfConfig {
            formulation: DcOpfFormulation::PtdfBased,
            contingencies: ContingencySpec::AllNonIslanding,
            ..ScDcOpfConfig::default()
        };
        cfg_n1_s.lp.method = LpMethod::RevisedSimplex;
        let mut cfg_n1_i = cfg_n1_s.clone();
        cfg_n1_i.lp.method = LpMethod::InteriorPoint;

        let n1_s = solve_dcopf(grid, &cfg_n1_s).unwrap();
        let n1_i = solve_dcopf(grid, &cfg_n1_i).unwrap();
        assert!(n1_s.total_cost + 1e-7 >= ref_sol.total_cost);
        assert!(n1_s.audit.max_n1_flow_violation_mw <= 1e-6);
        assert!(n1_i.audit.max_n1_flow_violation_mw <= 1e-6);
        assert_close(
            n1_s.total_cost,
            n1_i.total_cost,
            1e-6,
            1e-8,
            &format!("{} N-1 cost parity", grid.name),
        );
        verify_merchandising_surplus(&n1_s.lmp, 1e-8).unwrap();
        verify_merchandising_surplus(&n1_i.lmp, 1e-8).unwrap();
    }
}

#[test]
fn lmp_reference_hub_invariance_quadratic_piecewise_and_loss_model() {
    let grid = ieee14().unwrap();
    let sol_slack = solve_dcopf(
        &grid,
        &ScDcOpfConfig {
            reference_hub: ReferenceHub::SlackBus,
            ..ScDcOpfConfig::default()
        },
    )
    .unwrap();
    let sol_lw = solve_dcopf(
        &grid,
        &ScDcOpfConfig {
            reference_hub: ReferenceHub::LoadWeightedHub,
            ..ScDcOpfConfig::default()
        },
    )
    .unwrap();

    // Total nodal LMP must be strictly invariant across reference hub choices.
    for i in 0..grid.buses.len() {
        assert_close(
            sol_slack.lmp.bus_lmps[i].total,
            sol_lw.lmp.bus_lmps[i].total,
            1e-10,
            1e-10,
            "reference hub LMP invariance",
        );
    }
    // Load-weighted average of congestion component under LoadWeightedHub must be 0.
    let mut w_cong = 0.0;
    let tot_pd = grid.total_demand_mw();
    for (i, b) in grid.buses.iter().enumerate() {
        w_cong += (b.pd_mw / tot_pd) * sol_lw.lmp.bus_lmps[i].congestion;
    }
    assert_close(
        w_cong,
        0.0,
        1e-10,
        0.0,
        "load-weighted mean congestion == 0",
    );

    // Optional LinearizedMarginalLoss mode runs cleanly and populates non-zero loss component.
    let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default()).unwrap();
    let loss_lmp = decompose_lmp(&LmpInput {
        grid: &grid,
        ptdf: &ptdf,
        lodf: None,
        lambda_sys: sol_slack.lmp.system_energy_price,
        binding: &sol_slack.binding_constraints,
        dispatch_mw: &sol_slack.dispatch_mw,
        total_cost: sol_slack.total_cost,
        hub: ReferenceHub::SlackBus,
        loss_model: LossModel::LinearizedMarginalLoss,
    })
    .unwrap();
    assert!(loss_lmp.bus_lmps.iter().any(|b| b.loss.abs() > 1e-6));

    // Quadratic & Piecewise-Linear cost curves.
    let mut g_pwl = ieee14().unwrap();
    g_pwl.generators[0].cost = CostCurve::Quadratic {
        c2: 0.04,
        c1: 15.0,
        c0: 50.0,
    };
    g_pwl.generators[1].cost = CostCurve::PiecewiseLinear {
        cost_at_pmin: 0.0,
        segments: vec![
            PiecewiseSegment {
                width_mw: 60.0,
                marginal_cost: 18.0,
            },
            PiecewiseSegment {
                width_mw: 80.0,
                marginal_cost: 32.0,
            },
        ],
    };
    let sol_pwl = solve_dcopf(&g_pwl, &ScDcOpfConfig::default()).unwrap();
    assert!(sol_pwl.total_cost > 0.0);
    assert!(sol_pwl.audit.max_base_flow_violation_mw <= 1e-7);

    // VoLL load shedding when demand exceeds available capacity.
    let mut g_short = ieee14().unwrap();
    for b in &mut g_short.buses {
        b.pd_mw *= 10.0;
    }
    let cfg_voll = ScDcOpfConfig {
        load_shed_voll: Some(5000.0),
        ..ScDcOpfConfig::default()
    };
    let sol_voll = solve_dcopf(&g_short, &cfg_voll).unwrap();
    let tot_shed: f64 = sol_voll.load_shed_mw.iter().sum();
    assert!(tot_shed > 100.0, "expected positive load shedding");
}

#[test]
fn multi_period_sc_dcopf_ramping_storage_and_spinning_reserves() {
    let mut grid = ieee14().unwrap();
    // Attach a 40 MW / 160 MWh battery at bus 5 to arbitrage diurnal price spreads.
    grid.storage.push(StorageUnit {
        id: 1,
        bus_id: 5,
        p_charge_max_mw: 40.0,
        p_discharge_max_mw: 40.0,
        e_min_mwh: 16.0,
        e_max_mwh: 160.0,
        e_init_mwh: 80.0,
        eta_charge: 0.92,
        eta_discharge: 0.92,
        self_discharge_per_h: 0.001,
        variable_cost_per_mwh: 0.5,
    });
    // Tighten ramp rate on Gen 1 so inter-temporal ramp constraints bind cleanly.
    grid.generators[0].ramp_up_mw_per_h = 30.0;
    grid.generators[0].ramp_down_mw_per_h = 30.0;

    let multipliers = [0.65, 0.72, 0.95, 1.15, 1.22, 0.88];
    let demand_mw: Vec<Vec<f64>> = multipliers
        .iter()
        .map(|&m| grid.buses.iter().map(|b| b.pd_mw * m).collect())
        .collect();
    let t_len = demand_mw.len();

    let prob = MultiPeriodProblem {
        grid: grid.clone(),
        demand_mw,
        gen_availability: None,
        initial_dispatch_mw: None,
        spinning_reserve_req_mw: Some(vec![25.0; t_len]),
        terminal_soc_min_mwh: Some(vec![80.0]),
    };
    let mut mp_cfg = MultiPeriodConfig {
        base: ScDcOpfConfig {
            contingencies: ContingencySpec::AllNonIslanding,
            ..ScDcOpfConfig::default()
        },
        dt_hours: 1.0,
        enforce_ramps: true,
        enforce_storage: true,
        enforce_reserves: true,
    };
    mp_cfg.base.lp.method = LpMethod::InteriorPoint;

    let sol_ipm = solve_multi_period(&prob, &mp_cfg).unwrap();
    mp_cfg.base.lp.method = LpMethod::RevisedSimplex;
    let sol_smp = solve_multi_period(&prob, &mp_cfg).unwrap();

    assert_close(
        sol_ipm.total_cost,
        sol_smp.total_cost,
        1e-5,
        1e-7,
        "multi-period IPM vs Simplex cost",
    );

    // Verify ramp bounds and exact storage SoC conservation ODE at every hour.
    let st = &grid.storage[0];
    let mut prev_e = st.e_init_mwh;
    for t in 0..t_len {
        if t > 0 {
            let dp = (sol_smp.dispatch_mw[t][0] - sol_smp.dispatch_mw[t - 1][0]).abs();
            assert!(dp <= 30.0 + 1e-7, "ramp violation at t={t}: {dp}");
        }
        let ch = sol_smp.storage_charge_mw[t][0];
        let dis = sol_smp.storage_discharge_mw[t][0];
        let e = sol_smp.storage_soc_mwh[t][0];
        let expected_e =
            (1.0 - st.self_discharge_per_h) * prev_e + st.eta_charge * ch - dis / st.eta_discharge;
        assert_close(e, expected_e, 1e-8, 1e-8, "storage SoC ODE");
        assert!(e >= st.e_min_mwh - 1e-8 && e <= st.e_max_mwh + 1e-8);
        prev_e = e;
    }
    assert!(sol_smp.storage_soc_mwh[t_len - 1][0] >= 80.0 - 1e-7);
}

// ============================================================================
// 6. PARALLEL ANNUAL DISPATCH & ECONOMETRIC INFERENCE
// ============================================================================

#[test]
fn parallel_annual_dispatch_thread_invariance_bootstrap_and_econometrics() {
    let grid = ieee14().unwrap();
    let profile = HourlyProfile::generate_synthetic_year(&grid, 168, 2026).unwrap();

    let cfg_1t = AnnualDispatchConfig {
        num_threads: Some(1),
        mode: DispatchMode::IndependentHours,
        sc_dcopf: ScDcOpfConfig {
            contingencies: ContingencySpec::AllNonIslanding,
            ..ScDcOpfConfig::default()
        },
        bootstrap: Some(BootstrapConfig {
            num_replicates: 100,
            block_length_hours: 24,
            confidence_level: 0.95,
            seed: 77,
        }),
    };
    let mut cfg_4t = cfg_1t.clone();
    cfg_4t.num_threads = Some(4);

    let r1 = run_annual_dispatch(&grid, &profile, &cfg_1t).unwrap();
    let r4 = run_annual_dispatch(&grid, &profile, &cfg_4t).unwrap();

    assert_close(
        r1.total_production_cost,
        r4.total_production_cost,
        1e-9,
        1e-12,
        "1-thread vs 4-thread cost",
    );
    assert_close(
        r1.total_congestion_rent,
        r4.total_congestion_rent,
        1e-9,
        1e-12,
        "1-thread vs 4-thread rent",
    );
    let ci = r4.system_lmp_ci.unwrap();
    assert!(ci.lower <= ci.estimate && ci.estimate <= ci.upper);
    assert!(ci.std_error >= 0.0);

    // Rolling-horizon inter-temporal dispatch mode.
    let cfg_rh = AnnualDispatchConfig {
        num_threads: Some(2),
        mode: DispatchMode::RollingHorizonBlocks {
            block_hours: 24,
            overlap_hours: 6,
        },
        sc_dcopf: ScDcOpfConfig::default(),
        bootstrap: None,
    };
    let r_rh = run_annual_dispatch(&grid, &profile, &cfg_rh).unwrap();
    assert_eq!(r_rh.num_hours, 168);
    assert!(r_rh.total_production_cost > 0.0);

    // Econometric price-load regression + OLS inference verification.
    let econ = analyze_annual_price_load_econometrics(&r4, &profile).unwrap();
    assert_eq!(econ.num_obs, 168);
    assert_eq!(econ.num_params, 2);
    assert_eq!(econ.num_clusters, Some(7));
    assert!(econ.se_cluster_cr1.is_some());
    assert!(econ.f_p_value >= 0.0 && econ.f_p_value <= 1.0);
    assert!(econ.wald_chi2_p_value >= 0.0 && econ.wald_chi2_p_value <= 1.0);

    // Exact OLS recovery on synthetic DGP y = 3.0 + 2.5 x1 - 1.2 x2 + noise.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(31415);
    let n_obs = 200;
    let mut x_data = Vec::with_capacity(n_obs * 3);
    let mut y_data = Vec::with_capacity(n_obs);
    let mut clusters = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        let eps = 0.25 * rng.next_standard_normal();
        x_data.push(1.0);
        x_data.push(x1);
        x_data.push(x2);
        y_data.push(3.0 + 2.5 * x1 - 1.2 * x2 + eps);
        clusters.push(i / 10);
    }
    let x_mat = DenseMatrix::from_row_major(n_obs, 3, x_data).unwrap();
    let ols = estimate_ols_inference(&x_mat, &y_data, Some(&clusters), 4).unwrap();
    assert!((ols.coefficients[0] - 3.0).abs() < 0.08);
    assert!((ols.coefficients[1] - 2.5).abs() < 0.08);
    assert!((ols.coefficients[2] + 1.2).abs() < 0.08);
    assert!(ols.r_squared > 0.98);
    assert!(ols.p_values.iter().all(|&p| p < 1e-6));

    // Permutation test clearly separates shifted samples.
    let sample_a: Vec<f64> = (0..40).map(|i| 25.0 + (i as f64) * 0.1).collect();
    let sample_b: Vec<f64> = (0..40).map(|i| 40.0 + (i as f64) * 0.1).collect();
    let perm = permutation_test_two_sample(&sample_a, &sample_b, 400, 42).unwrap();
    assert_close(perm.observed_diff, -15.0, 1e-12, 0.0, "permutation diff");
    assert!(perm.p_value < 0.01);
}

// ============================================================================
// 7. RFC-4180 CSV / JSON I/O & REAL EIA FORM 860/923 EMPIRICAL VALIDATION
// ============================================================================

#[test]
fn io_csv_rfc4180_json_and_real_eia_fleet_calibration() {
    let raw_csv = "Title Banner Row\n\"Plant\nCode\",\"Fuel, Type\",Capacity\n101,\"NG, \"\"CC\"\"\",\"1,250.5\"\n102,SUN,45.0\n";
    let tbl = CsvTable::parse_str(raw_csv, "mem", 1).unwrap();
    assert_eq!(tbl.headers, vec!["Plant Code", "Fuel, Type", "Capacity"]);
    assert_eq!(tbl.column_i64("Plant Code").unwrap(), vec![101, 102]);
    assert_eq!(
        tbl.column_strings("Fuel, Type").unwrap(),
        vec!["NG, \"CC\"", "SUN"]
    );
    assert_eq!(tbl.column_f64("Capacity").unwrap(), vec![1250.5, 45.0]);

    let mut stream = CsvStreamReader::new(raw_csv.as_bytes(), String::from("mem"), 1).unwrap();
    assert_eq!(stream.headers(), &["Plant Code", "Fuel, Type", "Capacity"]);
    let r1 = stream.next_row().unwrap().unwrap();
    assert_eq!(r1[0], "101");
    assert_eq!(r1[1], "NG, \"CC\"");
    assert_eq!(r1[2], "1,250.5");

    let jv = JsonValue::Object(vec![
        (String::from("ok"), JsonValue::Bool(true)),
        (
            String::from("vals"),
            JsonValue::Array(vec![JsonValue::Number(1.5), JsonValue::Null]),
        ),
    ]);
    assert_eq!(jv.to_json_string(), "{\"ok\":true,\"vals\":[1.5,null]}");
    assert!(jv.to_json_pretty().contains('\n'));

    // Real empirical EIA Form 860 & Form 923 calibration when $REAL_DATA_DIR is present.
    if let Ok(dir) = env::var("REAL_DATA_DIR") {
        let p860 = PathBuf::from(&dir).join("eia_form860_generators_real.csv");
        let p923 = PathBuf::from(&dir).join("eia_form923_gen_fuel_real.csv");
        if p860.exists() && p923.exists() {
            let g860 = load_eia860_csv(&p860).unwrap();
            let g923 = load_eia923_csv(&p923).unwrap();
            assert!(
                g860.len() >= 10_000,
                "expected >= 10k EIA-860 rows, got {}",
                g860.len()
            );
            assert!(
                g923.len() >= 5_000,
                "expected >= 5k EIA-923 rows, got {}",
                g923.len()
            );

            let summary =
                calibrate_eia_fleet(&g860, &g923, &FuelPriceAssumption::default()).unwrap();
            assert!(summary.units.len() >= 5_000);
            assert!(summary.total_capacity_mw > 50_000.0);
            assert!(summary.weighted_mean_mc > 5.0 && summary.weighted_mean_mc < 150.0);

            // Apply real EIA marginal cost calibration to IEEE 118 and solve N-1 SC-DCOPF.
            let g118_eia = apply_eia_calibration(&ieee118().unwrap(), &summary).unwrap();
            let sol = solve_dcopf(
                &g118_eia,
                &ScDcOpfConfig {
                    contingencies: ContingencySpec::AllNonIslanding,
                    ..ScDcOpfConfig::default()
                },
            )
            .unwrap();
            assert!(sol.total_cost > 0.0);
            assert!(sol.audit.max_n1_flow_violation_mw <= 1e-6);
            verify_merchandising_surplus(&sol.lmp, 1e-8).unwrap();
        }
    }
}

#[test]
fn linalg_blocked_dense_kernels_above_64x64_ieee754_parity() {
    // Exercise every >64x64 blocked/tiled kernel: matmul, cholesky, solve_cholesky,
    // solve_lu, and Compact-WY blocked Householder QR + tiled R^{-1} R^{-T}.
    let n = 80usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_6480);

    // Build well-conditioned SPD matrix A = B^T B + 20 * I_n (80x80) and general B (80x80).
    let mut b_data = vec![0.0; n * n];
    for v in &mut b_data {
        *v = rng.next_standard_normal() * 0.25;
    }
    let b_mat = DenseMatrix::from_row_major(n, n, b_data).unwrap();
    let bt = b_mat.transpose();
    let mut a_spd = bt.matmul(&b_mat).unwrap();
    for i in 0..n {
        let diag = a_spd.get(i, i).unwrap() + 20.0;
        a_spd.set(i, i, diag).unwrap();
    }

    // 1. Verify blocked matmul against naive scalar O(n^3) reference.
    let c_blocked = a_spd.matmul(&b_mat).unwrap();
    let mut max_mm_err = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let mut ref_sum = NeumaierSum::new();
            for k in 0..n {
                ref_sum.add(a_spd.get(i, k).unwrap() * b_mat.get(k, j).unwrap());
            }
            max_mm_err = max_mm_err.max((c_blocked.get(i, j).unwrap() - ref_sum.total()).abs());
        }
    }
    assert!(
        max_mm_err <= 1e-11,
        "80x80 blocked matmul max error = {max_mm_err:.3e}"
    );

    // 2. Verify blocked Cholesky L * L^T == A and solve_cholesky.
    let l = a_spd.cholesky().unwrap();
    let llt = l.matmul(&l.transpose()).unwrap();
    let mut max_chol_err = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            max_chol_err =
                max_chol_err.max((llt.get(i, j).unwrap() - a_spd.get(i, j).unwrap()).abs());
        }
    }
    assert!(
        max_chol_err <= 1e-11,
        "80x80 blocked Cholesky L*L^T max error = {max_chol_err:.3e}"
    );

    let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
    let rhs = a_spd.matvec(&x_true).unwrap();
    let x_chol = a_spd.solve_cholesky(&rhs).unwrap();
    let x_lu = a_spd.solve_lu(&rhs).unwrap();
    for i in 0..n {
        assert_close(
            x_chol[i],
            x_true[i],
            1e-11,
            1e-11,
            "80x80 blocked Cholesky solve",
        );
        assert_close(x_lu[i], x_true[i], 1e-11, 1e-11, "80x80 blocked LU solve");
    }

    // 3. Verify Compact-WY blocked Householder QR + tiled (X^T X)^{-1} on 160x72 tall matrix.
    let m_qr = 160usize;
    let n_qr = 72usize;
    let mut x_data = vec![0.0; m_qr * n_qr];
    for i in 0..m_qr {
        for j in 0..n_qr {
            x_data[i * n_qr + j] =
                rng.next_standard_normal() * 0.3 + if i == j { 4.0 } else { 0.0 };
        }
    }
    let x_tall = DenseMatrix::from_row_major(m_qr, n_qr, x_data).unwrap();
    let beta_true: Vec<f64> = (0..n_qr).map(|j| ((j as f64) * 0.21).cos()).collect();
    let y_exact = x_tall.matvec(&beta_true).unwrap();
    let (beta_hat, xtx_inv) = x_tall.qr_solve_and_xtx_inv(&y_exact).unwrap();
    for j in 0..n_qr {
        assert_close(
            beta_hat[j],
            beta_true[j],
            1e-11,
            1e-11,
            "160x72 blocked QR beta",
        );
    }
    let xtx = x_tall.transpose().matmul(&x_tall).unwrap();
    let eye_check = xtx.matmul(&xtx_inv).unwrap();
    let mut max_eye_err = 0.0f64;
    for i in 0..n_qr {
        for j in 0..n_qr {
            let target = if i == j { 1.0 } else { 0.0 };
            max_eye_err = max_eye_err.max((eye_check.get(i, j).unwrap() - target).abs());
        }
    }
    assert!(
        max_eye_err <= 1e-11,
        "160x72 blocked QR (X^T X) * (X^T X)^-1 max error = {max_eye_err:.3e}"
    );
}
