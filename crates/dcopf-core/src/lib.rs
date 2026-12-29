//! # `dcopf-core`
//!
//! Pure base Rust engine (zero external dependencies) for power grid nodal pricing:
//! - Standard IEEE 14-, 30-, and 118-bus transmission test networks plus deterministic
//!   synthetic 300-bus transmission grids and real EIA Form 860/923 fleet calibration.
//! - Sparse $L D L^T$ / Cholesky and Gilbert-Peierls $L U$ bus-susceptance factorizations
//!   for exact Power Transfer Distribution Factors (PTDF), N-1 Line Outage Distribution
//!   Factors (LODF), Outage Transfer Distribution Factors (OTDF), and N-k GLODF.
//! - Pure-Rust two-phase bounded-variable Revised Simplex and Mehrotra predictor-corrector
//!   primal-dual Interior-Point linear programming solvers.
//! - Single-period and inter-temporal multi-period Security-Constrained DC Optimal Power
//!   Flow (SC-DCOPF) with iterative lazy N-1 contingency cut generation.
//! - Exact Locational Marginal Price ($\text{LMP} = \text{Energy} + \text{Congestion}$)
//!   decomposition, reference-bus invariance verification, merchandising surplus audit,
//!   and parallel 8,760-hour annual grid dispatch via `std::thread::scope`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod datasets;
pub mod dcopf;
pub mod dispatch;
pub mod error;
pub mod io;
pub mod linalg;
pub mod lmp;
pub mod lp;
pub mod network;
pub mod ptdf;
pub mod rng;

pub use datasets::{
    apply_eia_calibration, ieee118, ieee14, ieee30, load_standard_grid, synthetic_grid_300,
    StandardGrid, SyntheticGridConfig,
};
pub use dcopf::{
    solve_dcopf, solve_multi_period, solve_sc_dcopf, ContingencySpec, DcOpfFormulation,
    DcOpfSolution, KktAudit, MultiPeriodConfig, MultiPeriodProblem, MultiPeriodSolution,
    ScDcOpfConfig,
};
pub use dispatch::{
    analyze_annual_price_load_econometrics, estimate_ols_inference, permutation_test_two_sample,
    run_annual_dispatch, AnnualDispatchConfig, AnnualDispatchResult, BootstrapConfig,
    ConfidenceInterval, CongestionFrequency, DispatchMode, GeneratorAnnualSummary, HourlyProfile,
    LmpMomentSummary, OlsInferenceReport, PermutationTestResult,
};
pub use error::{DcopfError, Result};
pub use io::{
    calibrate_eia_fleet, load_eia860_csv, load_eia923_csv, CsvStreamReader, CsvTable,
    Eia860Generator, Eia923PlantFuel, EiaCalibratedUnit, EiaFleetSummary, FuelPriceAssumption,
    JsonValue,
};
pub use linalg::{
    axpy_unrolled4, chi2_cdf, chi2_inv_cdf, chi2_sf, dot_unrolled4, erfc_approx, f_cdf, f_inv_cdf,
    f_sf, ln_beta, ln_gamma, log_sum_exp, normal_cdf, normal_inv_cdf, regularized_gamma_p,
    regularized_gamma_q, regularized_incomplete_beta, student_t_cdf, student_t_inv_cdf,
    student_t_two_sided_pvalue, sum_unrolled4, CooTriplet, CscMatrix, CsrMatrix, DenseMatrix,
    LinearSolverStats, NeumaierSum, OrderingMethod, Permutation, SparseCholesky, SparseLu,
    WeightedStats, WelfordStats,
};
pub use lmp::{
    decompose_lmp, verify_merchandising_surplus, BindingConstraint, BusLmp, LmpDecomposition,
    LmpInput, LossModel, MarketSettlement, ReferenceHub,
};
pub use lp::{
    solve_lp, BasisStatus, InteriorPointSolver, LinearConstraint, LpConfig, LpMethod, LpProblem,
    LpResiduals, LpSolution, LpStatus, RevisedSimplexSolver, Sense, VarBound,
};
pub use network::{
    Branch, Bus, BusType, CostCurve, Generator, GridSummary, PiecewiseSegment, PowerGrid,
    StorageUnit, TopologyReport,
};
pub use ptdf::{
    compute_glodf, BridgeLinePolicy, ContingencyViolation, GlodfResult, LodfConfig, LodfMatrix,
    PtdfConfig, PtdfMatrix, SusceptanceConfig, SusceptanceModel,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
