//! Pure-Rust Linear Programming (LP) engine: Two-Phase Bounded-Variable Revised Simplex
//! and Mehrotra Predictor-Corrector Primal-Dual Interior-Point Method.
//!
//! Solves $\min c^T x$ subject to linear equality/inequality constraints and finite/infinite
//! variable bounds $l \le x \le u$, returning primal-dual KKT-verified solutions.

use crate::error::{DcopfError, Result};
use crate::linalg::{
    axpy_unrolled4, CooTriplet, CscMatrix, CsrMatrix, NeumaierSum, OrderingMethod, SparseCholesky,
    SparseCholeskyWorkspace, SparseLu, SparseLuWorkspace,
};

/// Linear constraint relation sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sense {
    /// Less-than-or-equal ($a_i^T x \le b_i$).
    Le,
    /// Equality ($a_i^T x = b_i$).
    Eq,
    /// Greater-than-or-equal ($a_i^T x \ge b_i$).
    Ge,
}

/// Variable lower and upper bounds ($-\infty$ / $+\infty$ allowed for unbounded/free variables).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VarBound {
    /// Lower bound $l_j$ (may be `f64::NEG_INFINITY`).
    pub lower: f64,
    /// Upper bound $u_j$ (may be `f64::INFINITY`).
    pub upper: f64,
}

impl VarBound {
    /// Non-negative variable $x_j \ge 0$.
    #[must_use]
    pub const fn non_negative() -> Self {
        Self {
            lower: 0.0,
            upper: f64::INFINITY,
        }
    }

    /// Free (unbounded) variable $x_j \in (-\infty, +\infty)$.
    #[must_use]
    pub const fn free() -> Self {
        Self {
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
        }
    }

    /// Box-bounded variable $l \le x_j \le u$.
    #[must_use]
    pub const fn boxed(lower: f64, upper: f64) -> Self {
        Self { lower, upper }
    }

    /// Fixed variable $x_j = v$.
    #[must_use]
    pub const fn fixed(value: f64) -> Self {
        Self {
            lower: value,
            upper: value,
        }
    }
}

/// Sparse linear constraint row $\sum_{(j, a)} a x_j \; \{\le, =, \ge\} \; b$.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearConstraint {
    /// Sparse `(column_index, coefficient)` entries.
    pub terms: Vec<(usize, f64)>,
    /// Constraint sense (`Le`, `Eq`, or `Ge`).
    pub sense: Sense,
    /// Right-hand side $b_i$.
    pub rhs: f64,
}

/// Complete sparse linear program $\min c^T x$ subject to constraints and variable bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct LpProblem {
    /// Linear objective coefficients $c \in \mathbb{R}^n$.
    pub objective: Vec<f64>,
    /// Constant objective offset $c_0$ added to reported objective value.
    pub objective_offset: f64,
    /// Variable bounds of length $n$.
    pub bounds: Vec<VarBound>,
    /// Sparse linear constraints of length $m$.
    pub constraints: Vec<LinearConstraint>,
}

impl LpProblem {
    /// Creates an empty LP with `num_vars` variables, zero objective, and non-negative bounds.
    #[must_use]
    pub fn new(num_vars: usize) -> Self {
        Self {
            objective: vec![0.0; num_vars],
            objective_offset: 0.0,
            bounds: vec![VarBound::non_negative(); num_vars],
            constraints: Vec::new(),
        }
    }

    /// Number of structural decision variables $n$.
    #[inline]
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.objective.len()
    }

    /// Number of linear constraints $m$.
    #[inline]
    #[must_use]
    pub fn num_constraints(&self) -> usize {
        self.constraints.len()
    }

    /// Validates LP dimensions, finite coefficients, and consistent bounds ($l_j \le u_j$).
    pub fn validate(&self) -> Result<()> {
        let n = self.objective.len();
        if self.bounds.len() != n {
            return Err(DcopfError::DimensionMismatch {
                context: "LpProblem::validate (bounds)",
                expected: n,
                actual: self.bounds.len(),
            });
        }
        if !self.objective_offset.is_finite() {
            return Err(DcopfError::NonFiniteValue {
                context: "LpProblem::objective_offset",
                value: self.objective_offset,
            });
        }
        for (j, (&c, b)) in self.objective.iter().zip(self.bounds.iter()).enumerate() {
            if !c.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "LpProblem::objective",
                    value: c,
                });
            }
            if b.lower.is_nan() || b.upper.is_nan() || b.lower > b.upper {
                return Err(DcopfError::InvalidParameter {
                    name: "VarBound",
                    detail: format!("variable {j} has invalid bounds [{}, {}]", b.lower, b.upper),
                });
            }
        }
        for row in &self.constraints {
            if !row.rhs.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "LpProblem::constraint.rhs",
                    value: row.rhs,
                });
            }
            for &(col, val) in &row.terms {
                if col >= n {
                    return Err(DcopfError::IndexOutOfBounds {
                        entity: "lp_col",
                        index: col,
                        len: n,
                    });
                }
                if !val.is_finite() {
                    return Err(DcopfError::NonFiniteValue {
                        context: "LpProblem::constraint.coeff",
                        value: val,
                    });
                }
            }
        }
        Ok(())
    }
}

/// LP solution algorithm selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpMethod {
    /// Two-phase bounded-variable Revised Simplex (exact vertex solution, warm-start friendly).
    RevisedSimplex,
    /// Mehrotra predictor-corrector primal-dual Interior-Point Method (scalable for large/multi-period LPs).
    InteriorPoint,
    /// Automatic selection (Revised Simplex for compact single-hour PTDF LPs; Interior-Point for large/multi-period LPs).
    Auto,
}

/// Tuning parameters and numerical tolerances for LP solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LpConfig {
    /// Algorithm choice.
    pub method: LpMethod,
    /// Primal feasibility tolerance $\epsilon_p$ (default `1e-9`).
    pub primal_tol: f64,
    /// Dual feasibility tolerance $\epsilon_d$ (default `1e-9`).
    pub dual_tol: f64,
    /// Relative complementarity / duality gap tolerance $\epsilon_{\text{gap}}$ (default `1e-10`).
    pub gap_tol: f64,
    /// Maximum simplex pivots or interior-point iterations.
    pub max_iterations: usize,
    /// Minimum pivot magnitude for LU / ratio test stability (default `1e-11`).
    pub pivot_tol: f64,
    /// Harris two-pass ratio test bound relaxation $\delta_H$ (default `1e-7`).
    pub harris_tol: f64,
    /// Consecutive degenerate pivots before engaging Bland's anti-cycling rule (default `25`).
    pub bland_threshold: usize,
    /// Simplex refactorization interval (eta-stack depth, default `50`).
    pub refactor_interval: usize,
    /// Interior-point fraction-to-the-boundary step safety factor $\eta$ (default `0.995`).
    pub ipm_step_safety: f64,
    /// Interior-point primal/dual normal-equation regularization $\delta$ (default `1e-11`).
    pub ipm_regularization: f64,
    /// Maximum Gondzio multiple centrality corrections per IPM iteration (default `2`).
    pub ipm_max_centrality_corrections: usize,
}

impl Default for LpConfig {
    fn default() -> Self {
        Self {
            method: LpMethod::Auto,
            primal_tol: 1e-9,
            dual_tol: 1e-9,
            gap_tol: 1e-10,
            max_iterations: 10_000,
            pivot_tol: 1e-11,
            harris_tol: 1e-7,
            bland_threshold: 25,
            refactor_interval: 50,
            ipm_step_safety: 0.995,
            ipm_regularization: 1e-11,
            ipm_max_centrality_corrections: 2,
        }
    }
}

/// Termination status of an LP solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpStatus {
    /// Certified primal-dual KKT optimal solution found.
    Optimal,
    /// Certified primal infeasible.
    Infeasible,
    /// Certified primal unbounded below.
    Unbounded,
    /// Iteration cap reached prior to convergence.
    IterationLimit,
    /// Numerical failure prevented certifying optimality.
    NumericalFailure,
}

/// Variable basis classification at an LP optimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BasisStatus {
    /// Variable is in the optimal basis.
    Basic,
    /// Variable is nonbasic at its lower bound $l_j$.
    AtLower,
    /// Variable is nonbasic at its upper bound $u_j$.
    AtUpper,
    /// Variable is fixed ($l_j = u_j$).
    Fixed,
    /// Interior/superbasic variable (from Interior-Point solver without crossover).
    SuperBasic,
}

/// Verified KKT primal-dual residual diagnostics for an [`LpSolution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LpResiduals {
    /// Maximum primal constraint violation $\|A x - b\|_\infty$ (respecting constraint sense).
    pub primal_residual: f64,
    /// Maximum variable bound violation $\max_j \max(l_j - x_j, x_j - u_j, 0)$.
    pub bound_residual: f64,
    /// Maximum dual feasibility residual.
    pub dual_residual: f64,
    /// Relative duality / complementarity gap.
    pub relative_gap: f64,
}

/// Complete primal-dual LP solution returned by Revised Simplex or Interior-Point solver.
#[derive(Debug, Clone, PartialEq)]
pub struct LpSolution {
    /// Solver termination status.
    pub status: LpStatus,
    /// Actual solver algorithm executed (`RevisedSimplex` or `InteriorPoint`).
    pub method_used: LpMethod,
    /// Optimal primal decision vector $x^* \in \mathbb{R}^n$.
    pub x: Vec<f64>,
    /// Optimal objective value $c^T x^* + c_0$.
    pub objective_value: f64,
    /// Constraint dual shadow prices $y^* \in \mathbb{R}^m$ ($\frac{\partial z^*}{\partial b_i}$).
    /// For `Le` rows $a_i^T x \le b_i$, $y_i^* \le 0$ so non-negative shadow price is $\mu_i^+ = -y_i^*$.
    /// For `Ge` rows $a_i^T x \ge b_i$, $y_i^* \ge 0$.
    pub duals: Vec<f64>,
    /// Variable reduced costs $s^* = c - A^T y^* \in \mathbb{R}^n$.
    pub reduced_costs: Vec<f64>,
    /// Variable basis statuses of length $n$.
    pub basis_status: Vec<BasisStatus>,
    /// Verified KKT residuals.
    pub residuals: LpResiduals,
    /// Iterations (simplex pivots or IPM barrier iterations) performed.
    pub iterations: usize,
}

/// Computes exact primal objective, reduced costs (into caller buffer `rc_out`), and KKT residuals
/// reusing `aty_buf` (zero heap allocations).
fn evaluate_kkt_into(
    problem: &LpProblem,
    x: &[f64],
    duals: &[f64],
    aty: &mut Vec<NeumaierSum>,
    rc_out: &mut Vec<f64>,
) -> (f64, LpResiduals) {
    let n = problem.num_vars();
    let m = problem.num_constraints();

    let mut primal_obj = NeumaierSum::new();
    primal_obj.add(problem.objective_offset);
    for (&cj, &xj) in problem.objective.iter().zip(x.iter()) {
        primal_obj.add(cj * xj);
    }
    let z_p = primal_obj.total();

    let mut primal_res = 0.0f64;
    let mut dual_res = 0.0f64;
    aty.clear();
    aty.resize(n, NeumaierSum::new());
    let mut dual_obj = NeumaierSum::new();
    dual_obj.add(problem.objective_offset);

    for (i, row) in problem.constraints.iter().enumerate() {
        let mut lhs = NeumaierSum::new();
        for &(col, val) in &row.terms {
            lhs.add(val * x[col]);
            aty[col].add(val * duals[i]);
        }
        let ax = lhs.total();
        let yi = duals[i];
        dual_obj.add(row.rhs * yi);

        match row.sense {
            Sense::Eq => {
                primal_res = primal_res.max((ax - row.rhs).abs());
            }
            Sense::Le => {
                primal_res = primal_res.max((ax - row.rhs).max(0.0));
                dual_res = dual_res.max(yi.max(0.0));
            }
            Sense::Ge => {
                primal_res = primal_res.max((row.rhs - ax).max(0.0));
                dual_res = dual_res.max((-yi).max(0.0));
            }
        }
    }

    let mut bound_res = 0.0f64;
    rc_out.clear();
    rc_out.reserve(n.saturating_sub(rc_out.capacity()));
    for j in 0..n {
        let b = problem.bounds[j];
        let xj = x[j];
        if b.lower.is_finite() {
            bound_res = bound_res.max((b.lower - xj).max(0.0));
        }
        if b.upper.is_finite() {
            bound_res = bound_res.max((xj - b.upper).max(0.0));
        }

        let sj = problem.objective[j] - aty[j].total();
        rc_out.push(sj);

        let fixed = b.lower.is_finite() && b.upper.is_finite() && (b.upper - b.lower).abs() == 0.0;
        if fixed {
            dual_obj.add(b.lower * sj);
        } else {
            match (b.lower.is_finite(), b.upper.is_finite()) {
                (true, true) => {
                    let sl = sj.max(0.0);
                    let su = (-sj).max(0.0);
                    dual_obj.add(b.lower * sl - b.upper * su);
                }
                (true, false) => {
                    dual_res = dual_res.max((-sj).max(0.0));
                    dual_obj.add(b.lower * sj.max(0.0));
                }
                (false, true) => {
                    dual_res = dual_res.max(sj.max(0.0));
                    dual_obj.add(-b.upper * (-sj).max(0.0));
                }
                (false, false) => {
                    dual_res = dual_res.max(sj.abs());
                }
            }
        }
    }

    let z_d = dual_obj.total();
    let rel_gap = if m == 0 && dual_res == 0.0 && bound_res == 0.0 {
        0.0
    } else {
        (z_p - z_d).abs() / (1.0 + z_p.abs() + z_d.abs())
    };

    (
        z_p,
        LpResiduals {
            primal_residual: primal_res,
            bound_residual: bound_res,
            dual_residual: dual_res,
            relative_gap: rel_gap,
        },
    )
}

/// Computes exact primal objective, reduced costs, and KKT residuals reusing `aty_buf`.
fn evaluate_kkt_with_buf(
    problem: &LpProblem,
    x: &[f64],
    duals: &[f64],
    aty: &mut Vec<NeumaierSum>,
) -> (f64, Vec<f64>, LpResiduals) {
    let mut rc = Vec::with_capacity(problem.num_vars());
    let (z_p, res) = evaluate_kkt_into(problem, x, duals, aty, &mut rc);
    (z_p, rc, res)
}

/// Computes exact primal objective, reduced costs, and KKT residuals for any `(x, duals)`.
fn evaluate_kkt(problem: &LpProblem, x: &[f64], duals: &[f64]) -> (f64, Vec<f64>, LpResiduals) {
    let mut aty = Vec::new();
    evaluate_kkt_with_buf(problem, x, duals, &mut aty)
}

/// Solves a 0-constraint box-bounded LP analytically.
fn solve_unconstrained(problem: &LpProblem, method_used: LpMethod) -> LpSolution {
    let n = problem.num_vars();
    let mut x = vec![0.0; n];
    let mut status_vec = vec![BasisStatus::AtLower; n];

    for j in 0..n {
        let c = problem.objective[j];
        let b = problem.bounds[j];
        let fixed = b.lower.is_finite() && b.upper.is_finite() && b.lower == b.upper;
        if fixed {
            x[j] = b.lower;
            status_vec[j] = BasisStatus::Fixed;
        } else if c > 0.0 {
            if !b.lower.is_finite() {
                return LpSolution {
                    status: LpStatus::Unbounded,
                    method_used,
                    x,
                    objective_value: f64::NEG_INFINITY,
                    duals: Vec::new(),
                    reduced_costs: problem.objective.clone(),
                    basis_status: status_vec,
                    residuals: LpResiduals {
                        primal_residual: 0.0,
                        bound_residual: 0.0,
                        dual_residual: c.abs(),
                        relative_gap: f64::INFINITY,
                    },
                    iterations: 0,
                };
            }
            x[j] = b.lower;
            status_vec[j] = BasisStatus::AtLower;
        } else if c < 0.0 {
            if !b.upper.is_finite() {
                return LpSolution {
                    status: LpStatus::Unbounded,
                    method_used,
                    x,
                    objective_value: f64::NEG_INFINITY,
                    duals: Vec::new(),
                    reduced_costs: problem.objective.clone(),
                    basis_status: status_vec,
                    residuals: LpResiduals {
                        primal_residual: 0.0,
                        bound_residual: 0.0,
                        dual_residual: c.abs(),
                        relative_gap: f64::INFINITY,
                    },
                    iterations: 0,
                };
            }
            x[j] = b.upper;
            status_vec[j] = BasisStatus::AtUpper;
        } else if b.lower.is_finite() {
            x[j] = b.lower;
            status_vec[j] = BasisStatus::AtLower;
        } else if b.upper.is_finite() {
            x[j] = b.upper;
            status_vec[j] = BasisStatus::AtUpper;
        } else {
            x[j] = 0.0;
            status_vec[j] = BasisStatus::SuperBasic;
        }
    }

    let (obj, rc, res) = evaluate_kkt(problem, &x, &[]);
    LpSolution {
        status: LpStatus::Optimal,
        method_used,
        x,
        objective_value: obj,
        duals: Vec::new(),
        reduced_costs: rc,
        basis_status: status_vec,
        residuals: res,
        iterations: 0,
    }
}

// ============================================================================
// SOLVER 1: TWO-PHASE BOUNDED-VARIABLE REVISED SIMPLEX
// ============================================================================

/// Elementary eta transformation $E_t$ representing replacement of basis column `piv_row`
/// by vector $d$ (stored as pivot value `piv_val` and sparse off-diagonal entries).
/// 4x-unrolled sparse column dot product $\sum_p v_p x_{r_p}$.
#[inline]
fn sparse_col_dot(rows: &[usize], vals: &[f64], vec: &[f64]) -> f64 {
    let mut a0 = 0.0f64;
    let mut a1 = 0.0f64;
    let mut a2 = 0.0f64;
    let mut a3 = 0.0f64;
    let mut rc = rows.chunks_exact(4);
    let mut vc = vals.chunks_exact(4);
    for (r, v) in (&mut rc).zip(&mut vc) {
        a0 += v[0] * vec[r[0]];
        a1 += v[1] * vec[r[1]];
        a2 += v[2] * vec[r[2]];
        a3 += v[3] * vec[r[3]];
    }
    let mut tail = 0.0f64;
    for (&r, &v) in rc.remainder().iter().zip(vc.remainder().iter()) {
        tail += v * vec[r];
    }
    ((a0 + a1) + (a2 + a3)) + tail
}

/// Contiguous flat CSC column storage for Revised Simplex (zero `Vec<Vec<...>>`).
struct FlatSimplexCols {
    csc: CscMatrix,
}

impl FlatSimplexCols {
    fn with_capacity(ncols: usize, nnz: usize) -> Self {
        Self {
            csc: CscMatrix::with_capacities(ncols, nnz),
        }
    }

    fn assemble_from_triplets(
        &mut self,
        nrows: usize,
        ncols: usize,
        triplets: &[CooTriplet],
        lu_ws: &mut SparseLuWorkspace,
    ) -> Result<()> {
        self.csc
            .assemble_from_triplets_into(nrows, ncols, triplets, lu_ws)
    }

    #[inline]
    fn num_cols(&self) -> usize {
        self.csc.col_ptr.len().saturating_sub(1)
    }

    #[inline]
    fn col_slices(&self, j: usize) -> (&[usize], &[f64]) {
        let s = self.csc.col_ptr[j];
        let e = self.csc.col_ptr[j + 1];
        (&self.csc.row_idx[s..e], &self.csc.values[s..e])
    }

    fn push_unit_col(&mut self, row: usize, val: f64) -> usize {
        let idx = self.num_cols();
        self.csc.row_idx.push(row);
        self.csc.values.push(val);
        self.csc.col_ptr.push(self.csc.row_idx.len());
        self.csc.ncols = idx + 1;
        idx
    }
}

/// Reusable scratch buffers for zero-allocation Revised Simplex inner pivot loops.
struct SimplexWork {
    c_b: Vec<f64>,
    pi: Vec<f64>,
    d: Vec<f64>,
    col_buf: Vec<f64>,
    ep_buf: Vec<f64>,
    row_p: Vec<f64>,
    r_buf: Vec<f64>,
    xb_buf: Vec<f64>,
    lu_work: Vec<f64>,
    btran_tmp: Vec<f64>,
    triplets: Vec<CooTriplet>,
    b_csc: CscMatrix,
    lu_ws: SparseLuWorkspace,
}

impl SimplexWork {
    fn new(m: usize) -> Self {
        Self {
            c_b: vec![0.0; m],
            pi: vec![0.0; m],
            d: vec![0.0; m],
            col_buf: vec![0.0; m],
            ep_buf: vec![0.0; m],
            row_p: vec![0.0; m],
            r_buf: vec![0.0; m],
            xb_buf: vec![0.0; m],
            lu_work: vec![0.0; m],
            btran_tmp: vec![0.0; m],
            triplets: Vec::with_capacity(m * 4),
            b_csc: CscMatrix::with_capacities(m, m * 4),
            lu_ws: SparseLuWorkspace::with_capacity(m),
        }
    }

    fn prepare(&mut self, m: usize) {
        self.c_b.resize(m, 0.0);
        self.pi.resize(m, 0.0);
        self.d.resize(m, 0.0);
        self.col_buf.resize(m, 0.0);
        self.ep_buf.resize(m, 0.0);
        self.row_p.resize(m, 0.0);
        self.r_buf.resize(m, 0.0);
        self.xb_buf.resize(m, 0.0);
        self.lu_work.resize(m, 0.0);
        self.btran_tmp.resize(m, 0.0);
    }
}

/// Basis size threshold below which Revised Simplex uses a direct dense partial-pivot LU
/// buffer (bypassing COO triplet assembly, CSC counting sort, and DFS reachability).
const DENSE_BASIS_MAX: usize = 16;

/// Product-form basis factorization $B = B_0 E_1 E_2 \dots E_k$ with either a fast dense
/// partial-pivot LU base (`m <= 16`) or sparse LU base (`m > 16`) plus a flat contiguous
/// eta arena (zero per-pivot and zero per-refactor heap allocations).
struct SimplexBasis {
    use_dense: bool,
    dense_m: usize,
    dense_lu: Vec<f64>,
    dense_piv: Vec<usize>,
    lu: SparseLu,
    eta_piv_row: Vec<usize>,
    eta_piv_val: Vec<f64>,
    eta_ptr: Vec<usize>,
    eta_row: Vec<usize>,
    eta_val: Vec<f64>,
}

impl SimplexBasis {
    fn with_capacity(m: usize) -> Self {
        let mut eta_ptr = Vec::with_capacity(64);
        eta_ptr.push(0);
        let d_cap = m.min(DENSE_BASIS_MAX);
        Self {
            use_dense: false,
            dense_m: 0,
            dense_lu: Vec::with_capacity(d_cap * d_cap),
            dense_piv: Vec::with_capacity(d_cap),
            lu: SparseLu::with_capacity(m),
            eta_piv_row: Vec::with_capacity(64),
            eta_piv_val: Vec::with_capacity(64),
            eta_ptr,
            eta_row: Vec::with_capacity(m * 4),
            eta_val: Vec::with_capacity(m * 4),
        }
    }

    fn refactorize_in_place(
        &mut self,
        m: usize,
        cols: &FlatSimplexCols,
        basic: &[usize],
        ws: &mut SimplexWork,
    ) -> Result<()> {
        if m <= DENSE_BASIS_MAX {
            self.use_dense = true;
            self.dense_m = m;
            self.dense_lu.clear();
            self.dense_lu.resize(m * m, 0.0);
            self.dense_piv.clear();
            self.dense_piv.extend(0..m);

            for (b_pos, &col_idx) in basic.iter().enumerate() {
                let (rows, vals) = cols.col_slices(col_idx);
                for (&row, &val) in rows.iter().zip(vals.iter()) {
                    if !val.is_finite() {
                        return Err(DcopfError::NonFiniteValue {
                            context: "SimplexBasis::dense_lu",
                            value: val,
                        });
                    }
                    self.dense_lu[row * m + b_pos] += val;
                }
            }

            let mut norm_inf = 0.0f64;
            for i in 0..m {
                let mut rs = 0.0f64;
                for j in 0..m {
                    rs += self.dense_lu[i * m + j].abs();
                }
                if rs > norm_inf {
                    norm_inf = rs;
                }
            }
            let sing_tol = 1e-14 * if norm_inf > 0.0 { norm_inf } else { 1.0 };

            let lu = &mut self.dense_lu;
            let piv = &mut self.dense_piv;
            for k in 0..m {
                let mut best_row = k;
                let mut best_abs = lu[k * m + k].abs();
                for i in (k + 1)..m {
                    let v = lu[i * m + k].abs();
                    if v > best_abs {
                        best_abs = v;
                        best_row = i;
                    }
                }
                if best_abs <= sing_tol || !best_abs.is_finite() {
                    return Err(DcopfError::SingularMatrix {
                        context: "SimplexBasis::dense_lu",
                        pivot_index: k,
                        pivot_value: best_abs,
                    });
                }
                if best_row != k {
                    piv.swap(k, best_row);
                    for j in 0..m {
                        lu.swap(k * m + j, best_row * m + j);
                    }
                }
                let diag = lu[k * m + k];
                for i in (k + 1)..m {
                    let factor = lu[i * m + k] / diag;
                    lu[i * m + k] = factor;
                    for j in (k + 1)..m {
                        lu[i * m + j] -= factor * lu[k * m + j];
                    }
                }
            }
        } else {
            self.use_dense = false;
            ws.triplets.clear();
            for (b_pos, &col_idx) in basic.iter().enumerate() {
                let (rows, vals) = cols.col_slices(col_idx);
                for (&row, &val) in rows.iter().zip(vals.iter()) {
                    ws.triplets.push(CooTriplet {
                        row,
                        col: b_pos,
                        value: val,
                    });
                }
            }
            ws.b_csc
                .assemble_from_triplets_into(m, m, &ws.triplets, &mut ws.lu_ws)?;
            if self
                .lu
                .factorize_into(&ws.b_csc, 0.1, &mut ws.lu_ws)
                .is_err()
            {
                self.lu.factorize_into(&ws.b_csc, 1.0, &mut ws.lu_ws)?;
            }
        }
        self.eta_piv_row.clear();
        self.eta_piv_val.clear();
        self.eta_ptr.clear();
        self.eta_ptr.push(0);
        self.eta_row.clear();
        self.eta_val.clear();
        Ok(())
    }

    #[inline]
    fn num_etas(&self) -> usize {
        self.eta_piv_row.len()
    }

    /// Zero-allocation Forward transformation (FTRAN): solves $B d = a$ into `out`.
    fn ftran_into(&self, rhs: &[f64], lu_work: &mut [f64], out: &mut [f64]) -> Result<()> {
        if self.use_dense {
            let m = self.dense_m;
            let lu = &self.dense_lu;
            let piv = &self.dense_piv;
            for i in 0..m {
                let mut s = rhs[piv[i]];
                let row = i * m;
                for (k, &yk) in lu_work.iter().enumerate().take(i) {
                    s -= lu[row + k] * yk;
                }
                lu_work[i] = s;
            }
            for i in (0..m).rev() {
                let mut s = lu_work[i];
                let row = i * m;
                for (k, &xk) in out.iter().enumerate().take(m).skip(i + 1) {
                    s -= lu[row + k] * xk;
                }
                out[i] = s / lu[row + i];
            }
        } else {
            self.lu.solve_into(rhs, lu_work, out)?;
        }
        for t in 0..self.eta_piv_row.len() {
            let piv_row = self.eta_piv_row[t];
            let vp = out[piv_row];
            if vp != 0.0 {
                let scaled = vp / self.eta_piv_val[t];
                out[piv_row] = scaled;
                let s = self.eta_ptr[t];
                let e = self.eta_ptr[t + 1];
                for p in s..e {
                    out[self.eta_row[p]] -= self.eta_val[p] * scaled;
                }
            }
        }
        Ok(())
    }

    /// Zero-allocation Backward transformation (BTRAN): solves $B^T \pi = c_B$ into `out`.
    fn btran_into(
        &self,
        rhs: &[f64],
        tmp: &mut [f64],
        lu_work: &mut [f64],
        out: &mut [f64],
    ) -> Result<()> {
        tmp.copy_from_slice(rhs);
        for t in (0..self.eta_piv_row.len()).rev() {
            let piv_row = self.eta_piv_row[t];
            let s = self.eta_ptr[t];
            let e = self.eta_ptr[t + 1];
            let sub = sparse_col_dot(&self.eta_row[s..e], &self.eta_val[s..e], tmp);
            tmp[piv_row] = (tmp[piv_row] - sub) / self.eta_piv_val[t];
        }
        if self.use_dense {
            let m = self.dense_m;
            let lu = &self.dense_lu;
            let piv = &self.dense_piv;
            // B^T = U^T L^T P => solve U^T w = tmp, L^T z = w, out = P^T z.
            for i in 0..m {
                let mut s = tmp[i];
                for (k, &wk) in lu_work.iter().enumerate().take(i) {
                    s -= lu[k * m + i] * wk;
                }
                lu_work[i] = s / lu[i * m + i];
            }
            for i in (0..m).rev() {
                let mut s = lu_work[i];
                for (k, &zk) in lu_work.iter().enumerate().take(m).skip(i + 1) {
                    s -= lu[k * m + i] * zk;
                }
                lu_work[i] = s;
            }
            for i in 0..m {
                out[piv[i]] = lu_work[i];
            }
            Ok(())
        } else {
            self.lu.solve_transpose_into(tmp, lu_work, out)
        }
    }

    fn push_eta(&mut self, piv_row: usize, d: &[f64]) {
        self.eta_piv_row.push(piv_row);
        self.eta_piv_val.push(d[piv_row]);
        for (r, &val) in d.iter().enumerate() {
            if r != piv_row && val.abs() > 1e-16 {
                self.eta_row.push(r);
                self.eta_val.push(val);
            }
        }
        self.eta_ptr.push(self.eta_row.len());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VarState {
    Basic(usize),
    AtLower,
    AtUpper,
    FreeNonBasic,
    Fixed,
}

/// Persistent per-thread scratch arena for repeated Revised Simplex solves
/// (eliminates heap allocations across 8,760-hour SC-DCOPF loops and lazy cut rounds).
pub(crate) struct SimplexScratch {
    triplets: Vec<CooTriplet>,
    rhs: Vec<f64>,
    slack_for_row: Vec<Option<(usize, f64)>>,
    cols: FlatSimplexCols,
    bounds: Vec<VarBound>,
    c_phase2: Vec<f64>,
    c_phase1: Vec<f64>,
    state: Vec<VarState>,
    x: Vec<f64>,
    res: Vec<f64>,
    basic: Vec<usize>,
    is_artificial: Vec<bool>,
    devex_weights: Vec<f64>,
    aty: Vec<NeumaierSum>,
    rc_buf: Vec<f64>,
    ws: SimplexWork,
    basis: SimplexBasis,
}

impl SimplexScratch {
    pub(crate) fn new(est_m: usize, est_n: usize) -> Self {
        let m = est_m.max(4);
        let n = est_n.max(8);
        Self {
            triplets: Vec::with_capacity(m * 4),
            rhs: Vec::with_capacity(m),
            slack_for_row: Vec::with_capacity(m),
            cols: FlatSimplexCols::with_capacity(n + m * 2, m * 6),
            bounds: Vec::with_capacity(n + m * 2),
            c_phase2: Vec::with_capacity(n + m * 2),
            c_phase1: Vec::with_capacity(n + m * 2),
            state: Vec::with_capacity(n + m * 2),
            x: Vec::with_capacity(n + m * 2),
            res: Vec::with_capacity(m),
            basic: Vec::with_capacity(m),
            is_artificial: Vec::with_capacity(n + m * 2),
            devex_weights: Vec::with_capacity(n + m * 2),
            aty: Vec::with_capacity(n),
            rc_buf: Vec::with_capacity(n),
            ws: SimplexWork::new(m),
            basis: SimplexBasis::with_capacity(m),
        }
    }
}

/// Compact primal-dual outcome written into caller-owned buffers (zero heap allocation).
pub(crate) struct CompactLpOutcome {
    pub status: LpStatus,
    pub objective_value: f64,
    pub residuals: LpResiduals,
    pub iterations: usize,
}

/// Internal return bundle from [`RevisedSimplexSolver::solve_core`].
type SimplexCoreResult = (CompactLpOutcome, Option<Vec<f64>>, Option<Vec<BasisStatus>>);

/// Two-phase bounded-variable Revised Simplex LP solver.
#[derive(Debug, Clone, Default)]
pub struct RevisedSimplexSolver {
    /// Solver configuration.
    pub config: LpConfig,
}

impl RevisedSimplexSolver {
    /// Creates a new Revised Simplex solver with `config`.
    #[must_use]
    pub fn new(mut config: LpConfig) -> Self {
        config.method = LpMethod::RevisedSimplex;
        Self { config }
    }

    /// Solves `problem` via two-phase bounded-variable Revised Simplex.
    pub fn solve(&self, problem: &LpProblem) -> Result<LpSolution> {
        let mut scratch = SimplexScratch::new(problem.num_constraints(), problem.num_vars());
        self.solve_with_scratch(problem, &mut scratch)
    }

    /// Zero-allocation two-phase Revised Simplex solve writing primal `x` and constraint `duals`
    /// straight into caller-owned buffers (no `Vec` allocations for `x`, `duals`, `reduced_costs`,
    /// or `basis_status`).
    pub(crate) fn solve_compact_into(
        &self,
        problem: &LpProblem,
        sc: &mut SimplexScratch,
        out_x: &mut Vec<f64>,
        out_duals: &mut Vec<f64>,
    ) -> Result<CompactLpOutcome> {
        let (outcome, _, _) = self.solve_core(problem, sc, out_x, out_duals, false)?;
        Ok(outcome)
    }

    /// Zero-churn two-phase Revised Simplex solve reusing caller-provided [`SimplexScratch`].
    pub(crate) fn solve_with_scratch(
        &self,
        problem: &LpProblem,
        sc: &mut SimplexScratch,
    ) -> Result<LpSolution> {
        let mut x_struct = Vec::with_capacity(problem.num_vars());
        let mut duals = Vec::with_capacity(problem.num_constraints());
        let (outcome, rc_opt, basis_opt) =
            self.solve_core(problem, sc, &mut x_struct, &mut duals, true)?;
        let n = problem.num_vars();
        Ok(LpSolution {
            status: outcome.status,
            method_used: LpMethod::RevisedSimplex,
            x: x_struct,
            objective_value: outcome.objective_value,
            duals,
            reduced_costs: rc_opt.unwrap_or_else(|| vec![0.0; n]),
            basis_status: basis_opt.unwrap_or_else(|| vec![BasisStatus::AtLower; n]),
            residuals: outcome.residuals,
            iterations: outcome.iterations,
        })
    }

    fn solve_core(
        &self,
        problem: &LpProblem,
        sc: &mut SimplexScratch,
        out_x: &mut Vec<f64>,
        out_duals: &mut Vec<f64>,
        want_full: bool,
    ) -> Result<SimplexCoreResult> {
        problem.validate()?;
        let n = problem.num_vars();
        let m = problem.num_constraints();
        if m == 0 {
            let sol = solve_unconstrained(problem, LpMethod::RevisedSimplex);
            out_x.clear();
            out_x.extend_from_slice(&sol.x);
            out_duals.clear();
            let outcome = CompactLpOutcome {
                status: sol.status,
                objective_value: sol.objective_value,
                residuals: sol.residuals,
                iterations: sol.iterations,
            };
            if want_full {
                return Ok((outcome, Some(sol.reduced_costs), Some(sol.basis_status)));
            }
            return Ok((outcome, None, None));
        }

        // Build sparse column-wise equality system A_ext * x_ext = b (summing duplicate terms per row).
        sc.triplets.clear();
        sc.rhs.clear();
        sc.slack_for_row.clear();
        sc.slack_for_row.resize(m, None);
        let mut n_ext = n;

        for (i, row) in problem.constraints.iter().enumerate() {
            sc.rhs.push(row.rhs);
            for &(col, val) in &row.terms {
                sc.triplets.push(CooTriplet {
                    row: i,
                    col,
                    value: val,
                });
            }
            match row.sense {
                Sense::Eq => {}
                Sense::Le => {
                    let s_col = n_ext;
                    n_ext += 1;
                    sc.slack_for_row[i] = Some((s_col, 1.0));
                    sc.triplets.push(CooTriplet {
                        row: i,
                        col: s_col,
                        value: 1.0,
                    });
                }
                Sense::Ge => {
                    let s_col = n_ext;
                    n_ext += 1;
                    sc.slack_for_row[i] = Some((s_col, -1.0));
                    sc.triplets.push(CooTriplet {
                        row: i,
                        col: s_col,
                        value: -1.0,
                    });
                }
            }
        }

        sc.ws.prepare(m);
        sc.cols
            .assemble_from_triplets(m, n_ext, &sc.triplets, &mut sc.ws.lu_ws)?;

        sc.bounds.clear();
        sc.bounds.extend_from_slice(&problem.bounds);
        sc.bounds.resize(n_ext, VarBound::non_negative());

        sc.c_phase2.clear();
        sc.c_phase2.extend_from_slice(&problem.objective);
        sc.c_phase2.resize(n_ext, 0.0);

        // Initialize all structural & slack variables at safe nonbasic values.
        sc.state.clear();
        sc.x.clear();
        for b in &sc.bounds {
            if b.lower.is_finite() && b.upper.is_finite() && b.lower == b.upper {
                sc.state.push(VarState::Fixed);
                sc.x.push(b.lower);
            } else if b.lower.is_finite() {
                sc.state.push(VarState::AtLower);
                sc.x.push(b.lower);
            } else if b.upper.is_finite() {
                sc.state.push(VarState::AtUpper);
                sc.x.push(b.upper);
            } else {
                sc.state.push(VarState::FreeNonBasic);
                sc.x.push(0.0);
            }
        }

        // Compute initial residual r = b - A_struct * x_init.
        sc.res.clear();
        sc.res.extend_from_slice(&sc.rhs);
        for (j, &xj) in sc.x.iter().enumerate().take(n) {
            if xj != 0.0 {
                let (rows_j, vals_j) = sc.cols.col_slices(j);
                for (&r, &v) in rows_j.iter().zip(vals_j.iter()) {
                    sc.res[r] -= v * xj;
                }
            }
        }

        // Construct initial signed-identity basis using feasible slacks or artificial variables.
        sc.basic.clear();
        sc.basic.resize(m, 0);
        sc.is_artificial.clear();
        sc.is_artificial.resize(n_ext, false);
        let mut num_artificials = 0usize;

        for i in 0..m {
            let mut assigned = false;
            if let Some((s_col, sign)) = sc.slack_for_row[i] {
                let s_val = sc.res[i] * sign;
                if s_val >= -self.config.primal_tol {
                    sc.basic[i] = s_col;
                    sc.state[s_col] = VarState::Basic(i);
                    sc.x[s_col] = s_val.max(0.0);
                    assigned = true;
                }
            }
            if !assigned {
                let sign = if sc.res[i] >= 0.0 { 1.0 } else { -1.0 };
                let a_col = sc.cols.push_unit_col(i, sign);
                sc.bounds.push(VarBound::non_negative());
                sc.c_phase2.push(0.0);
                sc.state.push(VarState::Basic(i));
                sc.x.push(sc.res[i].abs());
                sc.is_artificial.push(true);
                sc.basic[i] = a_col;
                num_artificials += 1;
            }
        }

        let n_total = sc.cols.num_cols();
        let mut total_iters = 0usize;
        let b_norm = sc.rhs.iter().map(|v| v.abs()).fold(0.0f64, f64::max);

        // Phase I: minimize sum of artificial variables if any were added.
        if num_artificials > 0 {
            sc.c_phase1.clear();
            sc.c_phase1
                .extend(sc.is_artificial.iter().map(|&a| if a { 1.0 } else { 0.0 }));
            let phase1_status = self.run_simplex_loop(
                m,
                &sc.cols,
                &sc.rhs,
                &sc.c_phase1,
                &sc.bounds,
                &mut sc.basic,
                &mut sc.state,
                &mut sc.x,
                &mut total_iters,
                false,
                &sc.is_artificial,
                &mut sc.devex_weights,
                &mut sc.basis,
                &mut sc.ws,
            )?;

            if phase1_status != LpStatus::Optimal {
                out_x.clear();
                out_x.resize(n, 0.0);
                out_duals.clear();
                out_duals.resize(m, 0.0);
                return Ok((
                    CompactLpOutcome {
                        status: phase1_status,
                        objective_value: if phase1_status == LpStatus::Unbounded {
                            f64::NEG_INFINITY
                        } else {
                            f64::NAN
                        },
                        residuals: LpResiduals {
                            primal_residual: f64::INFINITY,
                            bound_residual: f64::INFINITY,
                            dual_residual: f64::INFINITY,
                            relative_gap: f64::INFINITY,
                        },
                        iterations: total_iters,
                    },
                    if want_full { Some(vec![0.0; n]) } else { None },
                    if want_full {
                        Some(vec![BasisStatus::AtLower; n])
                    } else {
                        None
                    },
                ));
            }

            let mut art_sum = NeumaierSum::new();
            for j in 0..n_total {
                if sc.is_artificial[j] {
                    art_sum.add(sc.x[j].max(0.0));
                }
            }
            let infeas = art_sum.total();
            if infeas > self.config.primal_tol.max(1e-8) * (1.0 + b_norm) {
                out_x.clear();
                out_x.extend_from_slice(&sc.x[..n]);
                out_duals.clear();
                out_duals.resize(m, 0.0);
                return Ok((
                    CompactLpOutcome {
                        status: LpStatus::Infeasible,
                        objective_value: f64::NAN,
                        residuals: LpResiduals {
                            primal_residual: infeas,
                            bound_residual: 0.0,
                            dual_residual: 0.0,
                            relative_gap: f64::INFINITY,
                        },
                        iterations: total_iters,
                    },
                    if want_full { Some(vec![0.0; n]) } else { None },
                    if want_full {
                        Some(Self::extract_basis_status(&sc.state[..n]))
                    } else {
                        None
                    },
                ));
            }

            // Lock nonbasic artificials at 0, and drive zero-valued basic artificials out of basis.
            for j in 0..n_total {
                if sc.is_artificial[j] && !matches!(sc.state[j], VarState::Basic(_)) {
                    sc.state[j] = VarState::Fixed;
                    sc.x[j] = 0.0;
                    sc.bounds[j] = VarBound::fixed(0.0);
                }
            }

            sc.basis
                .refactorize_in_place(m, &sc.cols, &sc.basic, &mut sc.ws)?;
            for p in 0..m {
                let b_col = sc.basic[p];
                if !sc.is_artificial[b_col] {
                    continue;
                }
                sc.ws.ep_buf.fill(0.0);
                sc.ws.ep_buf[p] = 1.0;
                sc.basis.btran_into(
                    &sc.ws.ep_buf,
                    &mut sc.ws.btran_tmp,
                    &mut sc.ws.lu_work,
                    &mut sc.ws.row_p,
                )?;

                let mut best_q = None;
                let mut best_piv = 1e-8;
                for (q, st_q) in sc.state.iter().enumerate().take(n_ext) {
                    if matches!(st_q, VarState::Basic(_) | VarState::Fixed) {
                        continue;
                    }
                    let (rows_q, vals_q) = sc.cols.col_slices(q);
                    let dot = sparse_col_dot(rows_q, vals_q, &sc.ws.row_p);
                    if dot.abs() > best_piv {
                        best_piv = dot.abs();
                        best_q = Some(q);
                    }
                }

                if let Some(q) = best_q {
                    let old_art = sc.basic[p];
                    sc.basic[p] = q;
                    sc.state[q] = VarState::Basic(p);
                    sc.state[old_art] = VarState::Fixed;
                    sc.x[old_art] = 0.0;
                    sc.bounds[old_art] = VarBound::fixed(0.0);
                    sc.basis
                        .refactorize_in_place(m, &sc.cols, &sc.basic, &mut sc.ws)?;
                } else {
                    sc.bounds[b_col] = VarBound::fixed(0.0);
                    sc.x[b_col] = 0.0;
                }
            }
        }

        // Phase II: optimize original objective with artificials excluded from entering.
        let phase2_status = self.run_simplex_loop(
            m,
            &sc.cols,
            &sc.rhs,
            &sc.c_phase2,
            &sc.bounds,
            &mut sc.basic,
            &mut sc.state,
            &mut sc.x,
            &mut total_iters,
            true,
            &sc.is_artificial,
            &mut sc.devex_weights,
            &mut sc.basis,
            &mut sc.ws,
        )?;

        if phase2_status != LpStatus::Optimal {
            out_x.clear();
            out_x.resize(n, 0.0);
            out_duals.clear();
            out_duals.resize(m, 0.0);
            return Ok((
                CompactLpOutcome {
                    status: phase2_status,
                    objective_value: if phase2_status == LpStatus::Unbounded {
                        f64::NEG_INFINITY
                    } else {
                        f64::NAN
                    },
                    residuals: LpResiduals {
                        primal_residual: f64::INFINITY,
                        bound_residual: f64::INFINITY,
                        dual_residual: f64::INFINITY,
                        relative_gap: f64::INFINITY,
                    },
                    iterations: total_iters,
                },
                if want_full { Some(vec![0.0; n]) } else { None },
                if want_full {
                    Some(vec![BasisStatus::AtLower; n])
                } else {
                    None
                },
            ));
        }

        // Fresh exact refactorization for final primal and dual recovery.
        sc.basis
            .refactorize_in_place(m, &sc.cols, &sc.basic, &mut sc.ws)?;
        Self::recompute_basic_primal(
            m, &sc.cols, &sc.rhs, &sc.basic, &sc.state, &mut sc.x, &sc.basis, &mut sc.ws,
        )?;

        for i in 0..m {
            sc.ws.c_b[i] = sc.c_phase2[sc.basic[i]];
        }
        sc.basis.btran_into(
            &sc.ws.c_b,
            &mut sc.ws.btran_tmp,
            &mut sc.ws.lu_work,
            &mut sc.ws.pi,
        )?;
        out_duals.clear();
        out_duals.extend_from_slice(&sc.ws.pi[..m]);
        out_x.clear();
        out_x.extend_from_slice(&sc.x[..n]);
        let (obj, residuals) =
            evaluate_kkt_into(problem, out_x, out_duals, &mut sc.aty, &mut sc.rc_buf);
        let c_norm = problem
            .objective
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        let all_finite = obj.is_finite()
            && out_x.iter().all(|v| v.is_finite())
            && out_duals.iter().all(|v| v.is_finite());
        let x_norm = out_x.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let p_limit = self.config.primal_tol * 100.0 * (1.0 + b_norm);
        let b_limit = self.config.primal_tol * 100.0 * (1.0 + x_norm);
        let d_limit = self.config.dual_tol * 100.0 * (1.0 + c_norm);
        let final_status = if all_finite
            && residuals.primal_residual <= p_limit
            && residuals.bound_residual <= b_limit
            && residuals.dual_residual <= d_limit
        {
            LpStatus::Optimal
        } else {
            LpStatus::NumericalFailure
        };

        Ok((
            CompactLpOutcome {
                status: final_status,
                objective_value: obj,
                residuals,
                iterations: total_iters,
            },
            if want_full {
                Some(sc.rc_buf.clone())
            } else {
                None
            },
            if want_full {
                Some(Self::extract_basis_status(&sc.state[..n]))
            } else {
                None
            },
        ))
    }

    fn extract_basis_status(states: &[VarState]) -> Vec<BasisStatus> {
        states
            .iter()
            .map(|s| match s {
                VarState::Basic(_) => BasisStatus::Basic,
                VarState::AtLower => BasisStatus::AtLower,
                VarState::AtUpper => BasisStatus::AtUpper,
                VarState::Fixed => BasisStatus::Fixed,
                VarState::FreeNonBasic => BasisStatus::SuperBasic,
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn recompute_basic_primal(
        m: usize,
        cols: &FlatSimplexCols,
        rhs: &[f64],
        basic: &[usize],
        state: &[VarState],
        x: &mut [f64],
        basis: &SimplexBasis,
        ws: &mut SimplexWork,
    ) -> Result<()> {
        ws.r_buf.copy_from_slice(rhs);
        for (j, st) in state.iter().enumerate() {
            if !matches!(st, VarState::Basic(_)) {
                let xj = x[j];
                if xj != 0.0 {
                    let (rows_j, vals_j) = cols.col_slices(j);
                    for (&row, &val) in rows_j.iter().zip(vals_j.iter()) {
                        ws.r_buf[row] -= val * xj;
                    }
                }
            }
        }
        basis.ftran_into(&ws.r_buf, &mut ws.lu_work, &mut ws.xb_buf)?;
        for i in 0..m {
            x[basic[i]] = ws.xb_buf[i];
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_simplex_loop(
        &self,
        m: usize,
        cols: &FlatSimplexCols,
        rhs: &[f64],
        cost: &[f64],
        bounds: &[VarBound],
        basic: &mut [usize],
        state: &mut [VarState],
        x: &mut [f64],
        total_iters: &mut usize,
        skip_artificials: bool,
        is_artificial: &[bool],
        devex_weights: &mut Vec<f64>,
        basis: &mut SimplexBasis,
        ws: &mut SimplexWork,
    ) -> Result<LpStatus> {
        let n_tot = cols.num_cols();
        basis.refactorize_in_place(m, cols, basic, ws)?;
        Self::recompute_basic_primal(m, cols, rhs, basic, state, x, basis, ws)?;

        devex_weights.clear();
        devex_weights.resize(n_tot, 1.0f64);
        let mut consecutive_degenerate = 0usize;

        loop {
            if *total_iters >= self.config.max_iterations {
                return Ok(LpStatus::IterationLimit);
            }

            // 1. BTRAN: pi = B^{-T} c_B (zero allocation)
            for i in 0..m {
                ws.c_b[i] = cost[basic[i]];
            }
            basis.btran_into(&ws.c_b, &mut ws.btran_tmp, &mut ws.lu_work, &mut ws.pi)?;

            // 2. Pricing (Devex approximate steepest-edge; Bland fallback on degeneracy).
            let use_bland = consecutive_degenerate >= self.config.bland_threshold;
            let dual_tol = self.config.dual_tol;
            let mut entering: Option<(usize, f64, f64)> = None;

            for j in 0..n_tot {
                if skip_artificials && is_artificial[j] {
                    continue;
                }
                let st = state[j];
                if matches!(st, VarState::Basic(_) | VarState::Fixed) {
                    continue;
                }
                let (rows_j, vals_j) = cols.col_slices(j);
                let rc = cost[j] - sparse_col_dot(rows_j, vals_j, &ws.pi);
                let dir = match st {
                    VarState::AtLower if rc < -dual_tol => 1.0,
                    VarState::AtUpper if rc > dual_tol => -1.0,
                    VarState::FreeNonBasic if rc.abs() > dual_tol => {
                        if rc < 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => continue,
                };

                if use_bland {
                    entering = Some((j, dir, rc.abs()));
                    break;
                }
                let w = devex_weights[j].max(1e-6);
                let mut score = (rc * rc) / w;
                if st == VarState::FreeNonBasic {
                    score *= 10.0;
                }
                match entering {
                    None => entering = Some((j, dir, score)),
                    Some((_, _, best_score)) if score > best_score => {
                        entering = Some((j, dir, score));
                    }
                    _ => {}
                }
            }

            let Some((q, dir, _)) = entering else {
                if basis.num_etas() > 0 {
                    basis.refactorize_in_place(m, cols, basic, ws)?;
                    Self::recompute_basic_primal(m, cols, rhs, basic, state, x, basis, ws)?;
                    continue;
                }
                return Ok(LpStatus::Optimal);
            };

            // 3. FTRAN: d = B^{-1} a_q (zero allocation)
            ws.col_buf.fill(0.0);
            let (rows_q, vals_q) = cols.col_slices(q);
            for (&r, &v) in rows_q.iter().zip(vals_q.iter()) {
                ws.col_buf[r] = v;
            }
            basis.ftran_into(&ws.col_buf, &mut ws.lu_work, &mut ws.d)?;

            // 4. Harris two-pass ratio test (or exact Bland ratio test).
            // Clamp Harris relaxation to <= 0.5 * primal_tol (Harris, 1973) so intermediate
            // pivots never push basic variables outside primal feasibility tolerance.
            let harris_tol = if use_bland {
                0.0
            } else {
                self.config.harris_tol.min(0.5 * self.config.primal_tol)
            };
            let piv_tol = self.config.pivot_tol;

            let q_bound = bounds[q];
            let flip_step = if dir > 0.0 {
                if q_bound.upper.is_finite() {
                    q_bound.upper - x[q]
                } else {
                    f64::INFINITY
                }
            } else if q_bound.lower.is_finite() {
                x[q] - q_bound.lower
            } else {
                f64::INFINITY
            };

            // Pass 1: find relaxed upper bound alpha_max.
            let mut alpha_max = flip_step;
            for (&bi, &di) in basic.iter().zip(ws.d.iter()).take(m) {
                let sd = dir * di;
                let bb = bounds[bi];
                if sd > piv_tol && bb.lower.is_finite() {
                    let step = (x[bi] - bb.lower + harris_tol).max(0.0) / sd;
                    if step < alpha_max {
                        alpha_max = step;
                    }
                } else if sd < -piv_tol && bb.upper.is_finite() {
                    let step = (bb.upper - x[bi] + harris_tol).max(0.0) / (-sd);
                    if step < alpha_max {
                        alpha_max = step;
                    }
                }
            }

            if !alpha_max.is_finite() {
                if basis.num_etas() > 0 {
                    basis.refactorize_in_place(m, cols, basic, ws)?;
                    Self::recompute_basic_primal(m, cols, rhs, basic, state, x, basis, ws)?;
                    continue;
                }
                return Ok(LpStatus::Unbounded);
            }

            // Pass 2: select blocking row maximizing pivot magnitude (or smallest basic var for Bland).
            let mut leave_row: Option<(usize, VarState, f64, f64)> = None;
            for (i, (&bi, &di)) in basic.iter().zip(ws.d.iter()).enumerate().take(m) {
                let sd = dir * di;
                let bb = bounds[bi];
                let (cand_step, leave_st) = if sd > piv_tol && bb.lower.is_finite() {
                    let step = (x[bi] - bb.lower) / sd;
                    let ls = if bb.upper.is_finite() && bb.lower == bb.upper {
                        VarState::Fixed
                    } else {
                        VarState::AtLower
                    };
                    (step, ls)
                } else if sd < -piv_tol && bb.upper.is_finite() {
                    let step = (bb.upper - x[bi]) / (-sd);
                    let ls = if bb.lower.is_finite() && bb.lower == bb.upper {
                        VarState::Fixed
                    } else {
                        VarState::AtUpper
                    };
                    (step, ls)
                } else {
                    continue;
                };

                if cand_step <= alpha_max + 1e-13 {
                    let piv_mag = ws.d[i].abs();
                    let take = match leave_row {
                        None => true,
                        Some((best_i, _, best_step, best_piv)) => {
                            if use_bland {
                                cand_step < best_step - 1e-12
                                    || ((cand_step - best_step).abs() <= 1e-12
                                        && basic[i] < basic[best_i])
                            } else {
                                piv_mag > best_piv
                            }
                        }
                    };
                    if take {
                        leave_row = Some((i, leave_st, cand_step, piv_mag));
                    }
                }
            }

            let is_bound_flip = match leave_row {
                None => true,
                Some((_, _, step, _)) => {
                    flip_step.is_finite()
                        && flip_step <= step + 1e-13
                        && flip_step < alpha_max + 1e-12
                }
            };

            if is_bound_flip && flip_step.is_finite() {
                let alpha = flip_step.max(0.0);
                if dir > 0.0 {
                    x[q] = q_bound.upper;
                    state[q] = VarState::AtUpper;
                } else {
                    x[q] = q_bound.lower;
                    state[q] = VarState::AtLower;
                }
                let da = dir * alpha;
                for i in 0..m {
                    x[basic[i]] -= da * ws.d[i];
                }
                *total_iters += 1;
                consecutive_degenerate = 0;
                continue;
            }

            let Some((p, leave_state, raw_step, piv_mag)) = leave_row else {
                return Ok(LpStatus::NumericalFailure);
            };

            let d_max = ws.d.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            if piv_mag < 1e-7 * d_max && basis.num_etas() > 0 {
                // Refactorize and restart pricing/ratio-test cleanly rather than using stale step/pivot.
                basis.refactorize_in_place(m, cols, basic, ws)?;
                Self::recompute_basic_primal(m, cols, rhs, basic, state, x, basis, ws)?;
                continue;
            }

            let alpha = raw_step.max(0.0).min(flip_step);
            let leaving_col = basic[p];

            // Update Devex weights before mutating basis (zero allocation).
            if !use_bland {
                ws.ep_buf.fill(0.0);
                ws.ep_buf[p] = 1.0;
                if basis
                    .btran_into(
                        &ws.ep_buf,
                        &mut ws.btran_tmp,
                        &mut ws.lu_work,
                        &mut ws.row_p,
                    )
                    .is_ok()
                {
                    let dp = ws.d[p];
                    let wq = devex_weights[q].max(1.0);
                    let inv_dp2 = 1.0 / (dp * dp).max(1e-24);
                    let mut reset = false;
                    for j in 0..n_tot {
                        if matches!(state[j], VarState::Basic(_) | VarState::Fixed) {
                            continue;
                        }
                        let (rows_j, vals_j) = cols.col_slices(j);
                        let alpha_j = sparse_col_dot(rows_j, vals_j, &ws.row_p);
                        if alpha_j != 0.0 {
                            let cand = (alpha_j * alpha_j) * inv_dp2 * wq;
                            if cand > devex_weights[j] {
                                devex_weights[j] = cand;
                                if cand > 1e8 {
                                    reset = true;
                                }
                            }
                        }
                    }
                    devex_weights[leaving_col] = (wq * inv_dp2).max(1.0);
                    if reset {
                        devex_weights.fill(1.0);
                    }
                }
            }

            // Update primal solution and basis membership.
            let da = dir * alpha;
            x[q] += da;
            for i in 0..m {
                if i != p {
                    x[basic[i]] -= da * ws.d[i];
                }
            }
            match leave_state {
                VarState::AtLower | VarState::Fixed => x[leaving_col] = bounds[leaving_col].lower,
                VarState::AtUpper => x[leaving_col] = bounds[leaving_col].upper,
                _ => {}
            }

            basic[p] = q;
            state[q] = VarState::Basic(p);
            state[leaving_col] = leave_state;

            if alpha <= 1e-13 {
                consecutive_degenerate += 1;
            } else {
                consecutive_degenerate = 0;
            }
            *total_iters += 1;

            if basis.num_etas() + 1 >= self.config.refactor_interval {
                basis.refactorize_in_place(m, cols, basic, ws)?;
                Self::recompute_basic_primal(m, cols, rhs, basic, state, x, basis, ws)?;
            } else {
                basis.push_eta(p, &ws.d);
            }
        }
    }
}

// ============================================================================
// SOLVER 2: MEHROTRA PREDICTOR-CORRECTOR PRIMAL-DUAL INTERIOR-POINT METHOD
// ============================================================================

/// Assembles the upper triangle of $M = A \Theta A^T + \delta_d I_m$ into a caller-reused
/// CSC buffer (zero inner-loop allocations).
#[allow(clippy::too_many_arguments)]
fn assemble_normal_equations_into(
    a_csr: &CsrMatrix,
    a_csc: &CscMatrix,
    theta: &[f64],
    delta_d: f64,
    acc: &mut [f64],
    mark: &mut [usize],
    touched: &mut Vec<usize>,
    out: &mut CscMatrix,
) {
    let m = a_csr.nrows;
    mark.fill(0);
    out.nrows = m;
    out.ncols = m;
    out.col_ptr.clear();
    out.row_idx.clear();
    out.values.clear();
    out.col_ptr.push(0);

    for j in 0..m {
        touched.clear();
        let stamp = j + 1;

        for p in a_csr.row_ptr[j]..a_csr.row_ptr[j + 1] {
            let k = a_csr.col_idx[p];
            let scale = theta[k] * a_csr.values[p];
            if scale == 0.0 {
                continue;
            }
            for q in a_csc.col_ptr[k]..a_csc.col_ptr[k + 1] {
                let i = a_csc.row_idx[q];
                if i > j {
                    break;
                }
                if mark[i] != stamp {
                    mark[i] = stamp;
                    touched.push(i);
                }
                acc[i] += scale * a_csc.values[q];
            }
        }

        if mark[j] != stamp {
            mark[j] = stamp;
            touched.push(j);
        }
        acc[j] += delta_d;

        touched.sort_unstable();
        for &i in touched.iter() {
            let v = acc[i];
            acc[i] = 0.0;
            if v != 0.0 || i == j {
                out.row_idx.push(i);
                out.values.push(v);
            }
        }
        out.col_ptr.push(out.row_idx.len());
    }
}

/// Reusable search direction vectors for Mehrotra IPM (eliminates per-iteration heap churn).
struct IpmDirection {
    dx: Vec<f64>,
    dy: Vec<f64>,
    dw_l: Vec<f64>,
    dw_u: Vec<f64>,
    dz_l: Vec<f64>,
    dz_u: Vec<f64>,
}

impl IpmDirection {
    fn new(n: usize, m: usize) -> Self {
        Self {
            dx: vec![0.0; n],
            dy: vec![0.0; m],
            dw_l: vec![0.0; n],
            dw_u: vec![0.0; n],
            dz_l: vec![0.0; n],
            dz_u: vec![0.0; n],
        }
    }
}

/// Reusable scratch buffers for IPM direction solves.
struct IpmSolveScratch {
    rd_hat: Vec<f64>,
    theta_rd: Vec<f64>,
    a_theta_rd: Vec<f64>,
    rhs_y: Vec<f64>,
    at_dy: Vec<f64>,
    rhs_aug: Vec<f64>,
    sol_aug: Vec<f64>,
    ax_aug: Vec<f64>,
    res_aug: Vec<f64>,
    d_sol_aug: Vec<f64>,
    cand_aug: Vec<f64>,
    lu_work: Vec<f64>,
}

impl IpmSolveScratch {
    fn new(n: usize, m: usize, n_free: usize) -> Self {
        let dim_aug = m + n_free;
        Self {
            rd_hat: vec![0.0; n],
            theta_rd: vec![0.0; n],
            a_theta_rd: vec![0.0; m],
            rhs_y: vec![0.0; m],
            at_dy: vec![0.0; n],
            rhs_aug: vec![0.0; dim_aug],
            sol_aug: vec![0.0; dim_aug],
            ax_aug: vec![0.0; dim_aug],
            res_aug: vec![0.0; dim_aug],
            d_sol_aug: vec![0.0; dim_aug],
            cand_aug: vec![0.0; dim_aug],
            lu_work: vec![0.0; dim_aug],
        }
    }
}

/// Mehrotra predictor-corrector primal-dual Interior-Point LP solver.
#[derive(Debug, Clone, Default)]
pub struct InteriorPointSolver {
    /// Solver configuration.
    pub config: LpConfig,
}

impl InteriorPointSolver {
    /// Creates a new Interior-Point solver with `config`.
    #[must_use]
    pub fn new(mut config: LpConfig) -> Self {
        config.method = LpMethod::InteriorPoint;
        Self { config }
    }

    /// Solves `problem` via Mehrotra predictor-corrector primal-dual IPM with sparse $L D L^T$ normal equations.
    pub fn solve(&self, problem: &LpProblem) -> Result<LpSolution> {
        problem.validate()?;
        let n_orig = problem.num_vars();
        let m_orig = problem.num_constraints();
        if m_orig == 0 {
            return Ok(solve_unconstrained(problem, LpMethod::InteriorPoint));
        }

        // 1. Preprocess fixed structural variables and add slacks/surpluses for Le/Ge rows.
        let mut orig_to_active: Vec<Option<usize>> = vec![None; n_orig];
        let mut active_bounds: Vec<VarBound> = Vec::new();
        let mut c: Vec<f64> = Vec::new();
        let mut fixed_obj_shift = 0.0;

        for (j, slot) in orig_to_active.iter_mut().enumerate() {
            let b = problem.bounds[j];
            if b.lower.is_finite() && b.upper.is_finite() && b.lower == b.upper {
                fixed_obj_shift += problem.objective[j] * b.lower;
            } else {
                *slot = Some(active_bounds.len());
                active_bounds.push(b);
                c.push(problem.objective[j]);
            }
        }

        let mut triplets: Vec<CooTriplet> = Vec::new();
        let mut b_vec: Vec<f64> = Vec::new();
        let mut active_row_to_orig: Vec<usize> = Vec::new();

        for (i, row) in problem.constraints.iter().enumerate() {
            let mut rhs = row.rhs;
            let mut row_terms: Vec<(usize, f64)> = Vec::new();
            for &(col, val) in &row.terms {
                if let Some(ac) = orig_to_active[col] {
                    row_terms.push((ac, val));
                } else {
                    rhs -= val * problem.bounds[col].lower;
                }
            }

            // Add slack/surplus if inequality row.
            match row.sense {
                Sense::Eq => {}
                Sense::Le => {
                    let sc = active_bounds.len();
                    active_bounds.push(VarBound::non_negative());
                    c.push(0.0);
                    row_terms.push((sc, 1.0));
                }
                Sense::Ge => {
                    let sc = active_bounds.len();
                    active_bounds.push(VarBound::non_negative());
                    c.push(0.0);
                    row_terms.push((sc, -1.0));
                }
            }

            if row_terms.is_empty() {
                if rhs.abs() > self.config.primal_tol {
                    return Ok(self.non_optimal_sol(problem, LpStatus::Infeasible, 0));
                }
                continue;
            }
            let r_idx = active_row_to_orig.len();
            active_row_to_orig.push(i);
            b_vec.push(rhs);
            for (ac, val) in row_terms {
                triplets.push(CooTriplet {
                    row: r_idx,
                    col: ac,
                    value: val,
                });
            }
        }

        let m = active_row_to_orig.len();
        let n = active_bounds.len();

        if m == 0 {
            // All constraints were satisfied by fixed variables; solve remaining box problem.
            let mut x_orig = vec![0.0; n_orig];
            let mut status_vec = vec![BasisStatus::Fixed; n_orig];
            for j in 0..n_orig {
                if let Some(ac) = orig_to_active[j] {
                    let b = active_bounds[ac];
                    let cj = c[ac];
                    if cj > 0.0 {
                        if !b.lower.is_finite() {
                            return Ok(self.non_optimal_sol(problem, LpStatus::Unbounded, 0));
                        }
                        x_orig[j] = b.lower;
                        status_vec[j] = BasisStatus::AtLower;
                    } else if cj < 0.0 {
                        if !b.upper.is_finite() {
                            return Ok(self.non_optimal_sol(problem, LpStatus::Unbounded, 0));
                        }
                        x_orig[j] = b.upper;
                        status_vec[j] = BasisStatus::AtUpper;
                    } else {
                        x_orig[j] = if b.lower.is_finite() {
                            b.lower
                        } else if b.upper.is_finite() {
                            b.upper
                        } else {
                            0.0
                        };
                        status_vec[j] = BasisStatus::SuperBasic;
                    }
                } else {
                    x_orig[j] = problem.bounds[j].lower;
                }
            }
            let duals = vec![0.0; m_orig];
            let (obj, rc, res) = evaluate_kkt(problem, &x_orig, &duals);
            return Ok(LpSolution {
                status: LpStatus::Optimal,
                method_used: LpMethod::InteriorPoint,
                x: x_orig,
                objective_value: obj,
                duals,
                reduced_costs: rc,
                basis_status: status_vec,
                residuals: res,
                iterations: 0,
            });
        }

        let a_csr = CsrMatrix::from_triplets(m, n, &triplets)?;
        let a_csc = a_csr.to_csc()?;

        let has_l: Vec<bool> = active_bounds.iter().map(|b| b.lower.is_finite()).collect();
        let has_u: Vec<bool> = active_bounds.iter().map(|b| b.upper.is_finite()).collect();
        let lower: Vec<f64> = active_bounds.iter().map(|b| b.lower).collect();
        let upper: Vec<f64> = active_bounds.iter().map(|b| b.upper).collect();

        // Identify free variables (no lower and no upper bound, e.g., voltage angles theta_i).
        // Keeping free variables un-eliminated in a symmetric quasidefinite saddle-point block
        // avoids 1/reg_p ~ 1e13 normal-equation ill-conditioning!
        let mut free_cols: Vec<usize> = Vec::new();
        let mut col_to_free_idx: Vec<Option<usize>> = vec![None; n];
        for j in 0..n {
            if !has_l[j] && !has_u[j] {
                col_to_free_idx[j] = Some(free_cols.len());
                free_cols.push(j);
            }
        }
        let n_free = free_cols.len();

        let n_bounds: usize =
            has_l.iter().filter(|&&v| v).count() + has_u.iter().filter(|&&v| v).count();

        let b_norm = b_vec.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let c_norm = c.iter().map(|v| v.abs()).fold(0.0f64, f64::max);

        // 2. Interior starting point (Mehrotra least-squares projection + strict interior shift).
        let mut acc = vec![0.0; m];
        let mut mark = vec![0usize; m];
        let mut touched = Vec::with_capacity(m);
        let ones = vec![1.0; n];
        let mut m_mat = CscMatrix {
            nrows: m,
            ncols: m,
            col_ptr: Vec::with_capacity(m + 1),
            row_idx: Vec::with_capacity(m * 8),
            values: Vec::with_capacity(m * 8),
        };
        assemble_normal_equations_into(
            &a_csr,
            &a_csc,
            &ones,
            1.0,
            &mut acc,
            &mut mark,
            &mut touched,
            &mut m_mat,
        );
        let mut chol =
            SparseCholesky::factorize(&m_mat, OrderingMethod::MinimumDegree, true, 1e-14)?;
        let mut chol_ws = SparseCholeskyWorkspace::new(m);

        let ac = a_csr.matvec(&c)?;
        let mut y = chol.solve(&ac)?;
        let y_b = chol.solve(&b_vec)?;
        let x_ls = a_csr.matvec_transpose(&y_b)?;

        let delta_x0 = (1.0f64).max(b_norm / (m as f64).sqrt());
        let delta_z0 = (1.0f64).max(c_norm);

        let mut x = vec![0.0; n];
        let mut w_l = vec![0.0; n];
        let mut w_u = vec![0.0; n];
        let mut z_l = vec![0.0; n];
        let mut z_u = vec![0.0; n];

        let aty_init = a_csr.matvec_transpose(&y)?;
        for j in 0..n {
            match (has_l[j], has_u[j]) {
                (true, true) => {
                    let span = upper[j] - lower[j];
                    let margin = (0.25 * span).min(1.0).max(1e-4 * span);
                    x[j] = x_ls[j].clamp(lower[j] + margin, upper[j] - margin);
                    w_l[j] = (x[j] - lower[j]).max(1e-6);
                    w_u[j] = (upper[j] - x[j]).max(1e-6);
                }
                (true, false) => {
                    x[j] = x_ls[j].max(lower[j] + delta_x0);
                    w_l[j] = (x[j] - lower[j]).max(1.0);
                }
                (false, true) => {
                    x[j] = x_ls[j].min(upper[j] - delta_x0);
                    w_u[j] = (upper[j] - x[j]).max(1.0);
                }
                (false, false) => {
                    x[j] = x_ls[j];
                }
            }
            let s0 = c[j] - aty_init[j];
            if has_l[j] {
                z_l[j] = s0.max(0.0) + delta_z0;
            }
            if has_u[j] {
                z_u[j] = (-s0).max(0.0) + delta_z0;
            }
        }

        // Pure equality LP with all free variables (zero finite bounds): delegate to exact
        // two-phase Revised Simplex so primal feasibility, unboundedness, and duals are certified.
        if n_bounds == 0 {
            let mut sol = RevisedSimplexSolver::new(self.config).solve(problem)?;
            sol.method_used = LpMethod::InteriorPoint;
            return Ok(sol);
        }

        let max_ipm_iters = self.config.max_iterations.min(200);
        let eta = self.config.ipm_step_safety.clamp(0.9, 0.9995);
        let base_reg = self.config.ipm_regularization.max(1e-13);

        // Hoist all IPM loop buffers once (zero inner-loop allocations for bounded LPs).
        let mut theta = vec![0.0; n];
        let mut r_l = vec![0.0; n];
        let mut r_u = vec![0.0; n];
        let mut r_d = vec![0.0; n];
        let mut ax = vec![0.0; m];
        let mut r_p = vec![0.0; m];
        let mut aty = vec![0.0; n];
        let mut rcl_aff = vec![0.0; n];
        let mut rcu_aff = vec![0.0; n];
        let mut rcl = vec![0.0; n];
        let mut rcu = vec![0.0; n];
        let mut rcl_mcc = vec![0.0; n];
        let mut rcu_mcc = vec![0.0; n];
        let mut dir_aff = IpmDirection::new(n, m);
        let mut dir_cur = IpmDirection::new(n, m);
        let mut dir_cand = IpmDirection::new(n, m);
        let mut scratch = IpmSolveScratch::new(n, m, n_free);
        let mut aug_trips: Vec<CooTriplet> = if n_free > 0 {
            Vec::with_capacity(m_mat.nnz() * 2 + n_free * 8)
        } else {
            Vec::new()
        };
        let mut aug_csc = CscMatrix::with_capacities(m + n_free, m_mat.nnz() * 2 + n_free * 8);
        let mut aug_lu_obj = SparseLu::with_capacity(m + n_free);
        let mut aug_lu_ws = SparseLuWorkspace::with_capacity(m + n_free);

        let target_p = (self.config.primal_tol * 0.1).max(1e-12);
        let target_d = (self.config.dual_tol * 0.1).max(1e-12);
        let target_mu = (self.config.gap_tol * 10.0).max(1e-12);

        let mut best_status = LpStatus::IterationLimit;
        let mut iters_done = 0usize;

        for iter in 0..max_ipm_iters {
            iters_done = iter;

            // Compute exact residuals into preallocated buffers.
            a_csr.matvec_into(&x, &mut ax)?;
            let mut rp_inf = 0.0f64;
            for i in 0..m {
                r_p[i] = b_vec[i] - ax[i];
                rp_inf = rp_inf.max(r_p[i].abs());
            }

            a_csr.matvec_transpose_into(&y, &mut aty)?;
            let mut rd_inf = 0.0f64;
            let mut comp_sum = NeumaierSum::new();
            let mut cx_sum = NeumaierSum::new();
            let mut dual_sum = NeumaierSum::new();

            for i in 0..m {
                dual_sum.add(b_vec[i] * y[i]);
            }

            for j in 0..n {
                cx_sum.add(c[j] * x[j]);
                let zlj = if has_l[j] { z_l[j] } else { 0.0 };
                let zuj = if has_u[j] { z_u[j] } else { 0.0 };
                r_d[j] = c[j] - aty[j] - zlj + zuj;
                rd_inf = rd_inf.max(r_d[j].abs());
                if has_l[j] {
                    r_l[j] = lower[j] + w_l[j] - x[j];
                    rp_inf = rp_inf.max(r_l[j].abs());
                    comp_sum.add(w_l[j] * z_l[j]);
                    dual_sum.add(lower[j] * z_l[j]);
                } else {
                    r_l[j] = 0.0;
                }
                if has_u[j] {
                    r_u[j] = upper[j] - w_u[j] - x[j];
                    rp_inf = rp_inf.max(r_u[j].abs());
                    comp_sum.add(w_u[j] * z_u[j]);
                    dual_sum.add(-upper[j] * z_u[j]);
                } else {
                    r_u[j] = 0.0;
                }
            }

            let mu = comp_sum.total() / (n_bounds as f64);
            let p_obj = cx_sum.total() + fixed_obj_shift + problem.objective_offset;
            let d_obj = dual_sum.total() + fixed_obj_shift + problem.objective_offset;

            let rel_p = rp_inf / (1.0 + b_norm);
            let rel_d = rd_inf / (1.0 + c_norm);
            let rel_gap = (p_obj - d_obj).abs() / (1.0 + p_obj.abs() + d_obj.abs());

            if rel_p <= target_p
                && rel_d <= target_d
                && rel_gap <= self.config.gap_tol
                && mu <= target_mu
            {
                best_status = LpStatus::Optimal;
                break;
            }
            if iter + 1 == max_ipm_iters
                && rel_p <= self.config.primal_tol
                && rel_d <= self.config.dual_tol
                && rel_gap <= self.config.gap_tol
            {
                best_status = LpStatus::Optimal;
                break;
            }

            // Detect primal unboundedness or infeasibility via diverging iterates.
            let x_inf = x.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            let y_inf = y.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            if iter >= 12 {
                if y_inf > 1e11 * (1.0 + c_norm)
                    && d_obj > 1e9 * (1.0 + p_obj.abs())
                    && rel_p > 1e-4
                {
                    return Ok(self.non_optimal_sol(problem, LpStatus::Infeasible, iter));
                }
                if x_inf > 1e11 * (1.0 + b_norm)
                    && p_obj < -1e9 * (1.0 + d_obj.abs())
                    && rel_d > 1e-4
                {
                    return Ok(self.non_optimal_sol(problem, LpStatus::Unbounded, iter));
                }
            }

            // Adaptive regularization tightens near optimum for full 1e-11 precision.
            let reg_p = if mu < 1e-7 {
                base_reg.min(1e-13)
            } else {
                base_reg
            };
            let mut reg_d = reg_p;

            for j in 0..n {
                if !has_l[j] && !has_u[j] {
                    theta[j] = 0.0;
                    continue;
                }
                let mut inv_theta = reg_p;
                if has_l[j] {
                    inv_theta += z_l[j] / w_l[j];
                }
                if has_u[j] {
                    inv_theta += z_u[j] / w_u[j];
                }
                theta[j] = (1.0 / inv_theta).min(1e12);
            }

            assemble_normal_equations_into(
                &a_csr,
                &a_csc,
                &theta,
                reg_d,
                &mut acc,
                &mut mark,
                &mut touched,
                &mut m_mat,
            );
            let mut use_aug_lu = false;
            let mut factored = false;

            if n_free == 0 {
                for _attempt in 0..8 {
                    if chol
                        .refactorize_numeric_with_ws(&m_mat, true, 0.0, &mut chol_ws)
                        .is_ok()
                    {
                        factored = true;
                        break;
                    }
                    reg_d = (reg_d * 100.0).max(1e-10);
                    assemble_normal_equations_into(
                        &a_csr,
                        &a_csc,
                        &theta,
                        reg_d,
                        &mut acc,
                        &mut mark,
                        &mut touched,
                        &mut m_mat,
                    );
                }
            } else {
                let dim_aug = m + n_free;
                for _attempt in 0..8 {
                    aug_trips.clear();
                    for col in 0..m {
                        for p in m_mat.col_ptr[col]..m_mat.col_ptr[col + 1] {
                            let row = m_mat.row_idx[p];
                            let val = m_mat.values[p];
                            aug_trips.push(CooTriplet {
                                row,
                                col,
                                value: val,
                            });
                            if row != col {
                                aug_trips.push(CooTriplet {
                                    row: col,
                                    col: row,
                                    value: val,
                                });
                            }
                        }
                    }
                    for (f_idx, &orig_j) in free_cols.iter().enumerate() {
                        let aug_c = m + f_idx;
                        for p in a_csc.col_ptr[orig_j]..a_csc.col_ptr[orig_j + 1] {
                            let row = a_csc.row_idx[p];
                            let val = a_csc.values[p];
                            aug_trips.push(CooTriplet {
                                row,
                                col: aug_c,
                                value: val,
                            });
                            aug_trips.push(CooTriplet {
                                row: aug_c,
                                col: row,
                                value: val,
                            });
                        }
                        aug_trips.push(CooTriplet {
                            row: aug_c,
                            col: aug_c,
                            value: -reg_p,
                        });
                    }
                    if aug_csc
                        .assemble_from_triplets_into(dim_aug, dim_aug, &aug_trips, &mut aug_lu_ws)
                        .is_ok()
                        && (aug_lu_obj
                            .factorize_into(&aug_csc, 0.1, &mut aug_lu_ws)
                            .is_ok()
                            || aug_lu_obj
                                .factorize_into(&aug_csc, 1.0, &mut aug_lu_ws)
                                .is_ok())
                    {
                        use_aug_lu = true;
                        factored = true;
                        break;
                    }
                    reg_d = (reg_d * 100.0).max(1e-10);
                    assemble_normal_equations_into(
                        &a_csr,
                        &a_csc,
                        &theta,
                        reg_d,
                        &mut acc,
                        &mut mark,
                        &mut touched,
                        &mut m_mat,
                    );
                }
            }
            if !factored {
                if rel_p <= self.config.primal_tol * 10.0
                    && rel_d <= self.config.dual_tol * 10.0
                    && rel_gap <= self.config.gap_tol * 10.0
                {
                    best_status = LpStatus::Optimal;
                } else {
                    best_status = LpStatus::NumericalFailure;
                }
                break;
            }

            // Zero-allocation KKT direction solver writing into `dir_out`.
            let mut solve_direction_into = |rcl_in: &[f64],
                                            rcu_in: &[f64],
                                            dir_out: &mut IpmDirection,
                                            sc: &mut IpmSolveScratch|
             -> Result<()> {
                for j in 0..n {
                    let mut val = r_d[j];
                    if has_l[j] {
                        val -= (rcl_in[j] + z_l[j] * r_l[j]) / w_l[j];
                    }
                    if has_u[j] {
                        val += (rcu_in[j] - z_u[j] * r_u[j]) / w_u[j];
                    }
                    sc.rd_hat[j] = val;
                    sc.theta_rd[j] = theta[j] * val;
                }
                a_csr.matvec_into(&sc.theta_rd, &mut sc.a_theta_rd)?;

                if use_aug_lu {
                    let dim_aug = m + n_free;
                    for (dst, (&rp_i, &at_i)) in sc.rhs_aug[..m]
                        .iter_mut()
                        .zip(r_p[..m].iter().zip(sc.a_theta_rd[..m].iter()))
                    {
                        *dst = rp_i + at_i;
                    }
                    for (f_idx, &orig_j) in free_cols.iter().enumerate() {
                        sc.rhs_aug[m + f_idx] = r_d[orig_j];
                    }
                    aug_lu_obj.solve_into(&sc.rhs_aug, &mut sc.lu_work, &mut sc.sol_aug)?;
                    aug_csc.matvec_into(&sc.sol_aug, &mut sc.ax_aug)?;
                    let mut res_inf = 0.0f64;
                    for k in 0..dim_aug {
                        sc.res_aug[k] = sc.rhs_aug[k] - sc.ax_aug[k];
                        res_inf = res_inf.max(sc.res_aug[k].abs());
                    }
                    if res_inf > 0.0
                        && aug_lu_obj
                            .solve_into(&sc.res_aug, &mut sc.lu_work, &mut sc.d_sol_aug)
                            .is_ok()
                    {
                        for k in 0..dim_aug {
                            sc.cand_aug[k] = sc.sol_aug[k] + sc.d_sol_aug[k];
                        }
                        if aug_csc.matvec_into(&sc.cand_aug, &mut sc.ax_aug).is_ok() {
                            let mut new_inf = 0.0f64;
                            for k in 0..dim_aug {
                                new_inf = new_inf.max((sc.rhs_aug[k] - sc.ax_aug[k]).abs());
                            }
                            if new_inf < res_inf {
                                sc.sol_aug.copy_from_slice(&sc.cand_aug);
                            }
                        }
                    }
                    dir_out.dy.copy_from_slice(&sc.sol_aug[..m]);
                } else {
                    for (dst, (&rp_i, &at_i)) in sc.rhs_y[..m]
                        .iter_mut()
                        .zip(r_p[..m].iter().zip(sc.a_theta_rd[..m].iter()))
                    {
                        *dst = rp_i + at_i;
                    }
                    let _ = chol.solve_refined_symmetric_upper_into(
                        &m_mat,
                        &sc.rhs_y,
                        1,
                        &mut chol_ws,
                        &mut dir_out.dy,
                    )?;
                }

                a_csr.matvec_transpose_into(&dir_out.dy, &mut sc.at_dy)?;

                for j in 0..n {
                    if let Some(f_idx) = col_to_free_idx[j] {
                        dir_out.dx[j] = sc.sol_aug[m + f_idx];
                    } else {
                        dir_out.dx[j] = theta[j] * (sc.at_dy[j] - sc.rd_hat[j]);
                    }
                    if has_l[j] {
                        let dw = dir_out.dx[j] - r_l[j];
                        dir_out.dw_l[j] = dw;
                        dir_out.dz_l[j] = (rcl_in[j] - z_l[j] * dw) / w_l[j];
                    }
                    if has_u[j] {
                        let dw = r_u[j] - dir_out.dx[j];
                        dir_out.dw_u[j] = dw;
                        dir_out.dz_u[j] = (rcu_in[j] - z_u[j] * dw) / w_u[j];
                    }
                }
                Ok(())
            };

            let max_step = |dir: &IpmDirection| -> (f64, f64) {
                let mut ap = 1.0f64;
                let mut ad = 1.0f64;
                for j in 0..n {
                    if has_l[j] {
                        if dir.dw_l[j] < 0.0 {
                            ap = ap.min(-w_l[j] / dir.dw_l[j]);
                        }
                        if dir.dz_l[j] < 0.0 {
                            ad = ad.min(-z_l[j] / dir.dz_l[j]);
                        }
                    }
                    if has_u[j] {
                        if dir.dw_u[j] < 0.0 {
                            ap = ap.min(-w_u[j] / dir.dw_u[j]);
                        }
                        if dir.dz_u[j] < 0.0 {
                            ad = ad.min(-z_u[j] / dir.dz_u[j]);
                        }
                    }
                }
                (ap.max(0.0), ad.max(0.0))
            };

            // 3. Affine-scaling predictor direction (sigma = 0).
            for j in 0..n {
                rcl_aff[j] = if has_l[j] { -w_l[j] * z_l[j] } else { 0.0 };
                rcu_aff[j] = if has_u[j] { -w_u[j] * z_u[j] } else { 0.0 };
            }
            solve_direction_into(&rcl_aff, &rcu_aff, &mut dir_aff, &mut scratch)?;
            let (ap_aff, ad_aff) = max_step(&dir_aff);

            let mut mu_aff_sum = NeumaierSum::new();
            for j in 0..n {
                if has_l[j] {
                    mu_aff_sum.add(
                        (w_l[j] + ap_aff * dir_aff.dw_l[j]) * (z_l[j] + ad_aff * dir_aff.dz_l[j]),
                    );
                }
                if has_u[j] {
                    mu_aff_sum.add(
                        (w_u[j] + ap_aff * dir_aff.dw_u[j]) * (z_u[j] + ad_aff * dir_aff.dz_u[j]),
                    );
                }
            }
            let mu_aff = (mu_aff_sum.total() / (n_bounds as f64)).max(0.0);
            let sigma = if mu > 0.0 {
                (mu_aff / mu).powi(3).clamp(1e-6, 0.99)
            } else {
                0.0
            };

            // 4. Centering + Mehrotra second-order corrector direction.
            let target_mu_iter = sigma * mu;
            for j in 0..n {
                rcl[j] = if has_l[j] {
                    target_mu_iter - w_l[j] * z_l[j] - dir_aff.dw_l[j] * dir_aff.dz_l[j]
                } else {
                    0.0
                };
                rcu[j] = if has_u[j] {
                    target_mu_iter - w_u[j] * z_u[j] - dir_aff.dw_u[j] * dir_aff.dz_u[j]
                } else {
                    0.0
                };
            }
            solve_direction_into(&rcl, &rcu, &mut dir_cur, &mut scratch)?;
            let (mut ap_max, mut ad_max) = max_step(&dir_cur);

            // 5. Optional Gondzio Multiple Centrality Corrections (Gondzio, 1996).
            if self.config.ipm_max_centrality_corrections > 0 && target_mu_iter > 0.0 {
                let low_b = 0.1 * target_mu_iter;
                let high_b = 10.0 * target_mu_iter;
                for _mcc in 0..self.config.ipm_max_centrality_corrections {
                    if ap_max >= 0.99 && ad_max >= 0.99 {
                        break;
                    }
                    let ap_trial = (ap_max + 0.1).min(1.0);
                    let ad_trial = (ad_max + 0.1).min(1.0);
                    rcl_mcc.copy_from_slice(&rcl);
                    rcu_mcc.copy_from_slice(&rcu);
                    let mut any_corr = false;

                    for j in 0..n {
                        if has_l[j] {
                            let prod = (w_l[j] + ap_trial * dir_cur.dw_l[j])
                                * (z_l[j] + ad_trial * dir_cur.dz_l[j]);
                            let clamped = prod.clamp(low_b, high_b);
                            let diff = clamped - prod;
                            if diff.abs() > 0.0 {
                                rcl_mcc[j] += diff.clamp(-high_b, high_b);
                                any_corr = true;
                            }
                        }
                        if has_u[j] {
                            let prod = (w_u[j] + ap_trial * dir_cur.dw_u[j])
                                * (z_u[j] + ad_trial * dir_cur.dz_u[j]);
                            let clamped = prod.clamp(low_b, high_b);
                            let diff = clamped - prod;
                            if diff.abs() > 0.0 {
                                rcu_mcc[j] += diff.clamp(-high_b, high_b);
                                any_corr = true;
                            }
                        }
                    }
                    if !any_corr {
                        break;
                    }
                    if solve_direction_into(&rcl_mcc, &rcu_mcc, &mut dir_cand, &mut scratch).is_ok()
                    {
                        let (ap_c, ad_c) = max_step(&dir_cand);
                        if ap_c >= ap_max + 0.05 && ad_c >= ad_max + 0.05 {
                            std::mem::swap(&mut dir_cur, &mut dir_cand);
                            ap_max = ap_c;
                            ad_max = ad_c;
                            std::mem::swap(&mut rcl, &mut rcl_mcc);
                            std::mem::swap(&mut rcu, &mut rcu_mcc);
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }

            // 6. Fraction-to-the-boundary update (4x-unrolled AXPY on x and y).
            let alpha_p = (eta * ap_max).min(1.0);
            let alpha_d = (eta * ad_max).min(1.0);

            axpy_unrolled4(&mut x, alpha_p, &dir_cur.dx);
            axpy_unrolled4(&mut y, alpha_d, &dir_cur.dy);
            for j in 0..n {
                if has_l[j] {
                    w_l[j] = (w_l[j] + alpha_p * dir_cur.dw_l[j]).max(1e-16);
                    z_l[j] = (z_l[j] + alpha_d * dir_cur.dz_l[j]).max(1e-16);
                }
                if has_u[j] {
                    w_u[j] = (w_u[j] + alpha_p * dir_cur.dw_u[j]).max(1e-16);
                    z_u[j] = (z_u[j] + alpha_d * dir_cur.dz_u[j]).max(1e-16);
                }
            }

            if alpha_p < 1e-12 && alpha_d < 1e-12 {
                if rel_p <= self.config.primal_tol * 100.0
                    && rel_d <= self.config.dual_tol * 100.0
                    && rel_gap <= self.config.gap_tol * 100.0
                {
                    best_status = LpStatus::Optimal;
                } else if rel_p > 1e-4 && d_obj > p_obj + 1e2 * (1.0 + p_obj.abs()) {
                    best_status = LpStatus::Infeasible;
                } else if rel_d > 1e-4 && p_obj < d_obj - 1e2 * (1.0 + d_obj.abs()) {
                    best_status = LpStatus::Unbounded;
                } else if rel_p > 1e-4 {
                    best_status = LpStatus::Infeasible;
                } else {
                    best_status = LpStatus::NumericalFailure;
                }
                iters_done = iter + 1;
                break;
            }
            iters_done = iter + 1;
        }

        let sol = self.reconstruct_solution(
            problem,
            &orig_to_active,
            &active_row_to_orig,
            &x,
            &y,
            &has_l,
            &has_u,
            iters_done,
            best_status,
        );
        Ok(sol)
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_solution(
        &self,
        problem: &LpProblem,
        orig_to_active: &[Option<usize>],
        active_row_to_orig: &[usize],
        x_act: &[f64],
        y_act: &[f64],
        has_l: &[bool],
        has_u: &[bool],
        iterations: usize,
        status: LpStatus,
    ) -> LpSolution {
        let n_orig = problem.num_vars();
        let m_orig = problem.num_constraints();
        let mut x_orig = vec![0.0; n_orig];
        let mut basis_status = vec![BasisStatus::SuperBasic; n_orig];

        for j in 0..n_orig {
            if let Some(ac) = orig_to_active[j] {
                let mut val = x_act[ac];
                let b = problem.bounds[j];
                // Classify active bounds cleanly while only snapping sub-1e-14 noise onto bounds
                // so snapping many upper-bounded variables cannot perturb equality balances.
                if has_l[ac] && (val - b.lower).abs() <= 1e-10 * (1.0 + b.lower.abs()) {
                    if (val - b.lower).abs() <= 1e-14 * (1.0 + b.lower.abs()) {
                        val = b.lower;
                    }
                    basis_status[j] = BasisStatus::AtLower;
                } else if has_u[ac] && (b.upper - val).abs() <= 1e-10 * (1.0 + b.upper.abs()) {
                    if (b.upper - val).abs() <= 1e-14 * (1.0 + b.upper.abs()) {
                        val = b.upper;
                    }
                    basis_status[j] = BasisStatus::AtUpper;
                } else {
                    basis_status[j] = BasisStatus::SuperBasic;
                }
                x_orig[j] = val;
            } else {
                x_orig[j] = problem.bounds[j].lower;
                basis_status[j] = BasisStatus::Fixed;
            }
        }

        let mut duals = vec![0.0; m_orig];
        for (ar, &orig_r) in active_row_to_orig.iter().enumerate() {
            duals[orig_r] = y_act[ar];
        }

        let (obj, rc, res) = evaluate_kkt(problem, &x_orig, &duals);
        LpSolution {
            status,
            method_used: LpMethod::InteriorPoint,
            x: x_orig,
            objective_value: obj,
            duals,
            reduced_costs: rc,
            basis_status,
            residuals: res,
            iterations,
        }
    }

    fn non_optimal_sol(&self, problem: &LpProblem, status: LpStatus, iters: usize) -> LpSolution {
        let n = problem.num_vars();
        let m = problem.num_constraints();
        LpSolution {
            status,
            method_used: LpMethod::InteriorPoint,
            x: vec![0.0; n],
            objective_value: if status == LpStatus::Unbounded {
                f64::NEG_INFINITY
            } else {
                f64::NAN
            },
            duals: vec![0.0; m],
            reduced_costs: vec![0.0; n],
            basis_status: vec![BasisStatus::SuperBasic; n],
            residuals: LpResiduals {
                primal_residual: f64::INFINITY,
                bound_residual: f64::INFINITY,
                dual_residual: f64::INFINITY,
                relative_gap: f64::INFINITY,
            },
            iterations: iters,
        }
    }
}

/// Zero-allocation compact LP dispatch reusing `scratch`, `out_x`, and `out_duals` on
/// the Revised Simplex fast path.
pub(crate) fn solve_lp_compact_into(
    problem: &LpProblem,
    config: &LpConfig,
    scratch: &mut SimplexScratch,
    out_x: &mut Vec<f64>,
    out_duals: &mut Vec<f64>,
) -> Result<CompactLpOutcome> {
    match config.method {
        LpMethod::RevisedSimplex => RevisedSimplexSolver::new(*config)
            .solve_compact_into(problem, scratch, out_x, out_duals),
        LpMethod::InteriorPoint => {
            let sol = InteriorPointSolver::new(*config).solve(problem)?;
            out_x.clear();
            out_x.extend_from_slice(&sol.x);
            out_duals.clear();
            out_duals.extend_from_slice(&sol.duals);
            Ok(CompactLpOutcome {
                status: sol.status,
                objective_value: sol.objective_value,
                residuals: sol.residuals,
                iterations: sol.iterations,
            })
        }
        LpMethod::Auto => {
            if problem.num_vars() <= 250 && problem.num_constraints() <= 500 {
                let outcome = RevisedSimplexSolver::new(*config)
                    .solve_compact_into(problem, scratch, out_x, out_duals)?;
                if outcome.status == LpStatus::Optimal
                    || outcome.status == LpStatus::Infeasible
                    || outcome.status == LpStatus::Unbounded
                {
                    return Ok(outcome);
                }
            }
            let sol = InteriorPointSolver::new(*config).solve(problem)?;
            out_x.clear();
            out_x.extend_from_slice(&sol.x);
            out_duals.clear();
            out_duals.extend_from_slice(&sol.duals);
            Ok(CompactLpOutcome {
                status: sol.status,
                objective_value: sol.objective_value,
                residuals: sol.residuals,
                iterations: sol.iterations,
            })
        }
    }
}

/// Dispatches `problem` to Revised Simplex or Interior-Point reusing `scratch` when Simplex runs.
pub(crate) fn solve_lp_with_scratch(
    problem: &LpProblem,
    config: &LpConfig,
    scratch: &mut SimplexScratch,
) -> Result<LpSolution> {
    problem.validate()?;
    match config.method {
        LpMethod::RevisedSimplex => {
            RevisedSimplexSolver::new(*config).solve_with_scratch(problem, scratch)
        }
        LpMethod::InteriorPoint => InteriorPointSolver::new(*config).solve(problem),
        LpMethod::Auto => {
            if problem.num_vars() <= 250 && problem.num_constraints() <= 500 {
                let sol =
                    RevisedSimplexSolver::new(*config).solve_with_scratch(problem, scratch)?;
                if sol.status == LpStatus::Optimal
                    || sol.status == LpStatus::Infeasible
                    || sol.status == LpStatus::Unbounded
                {
                    return Ok(sol);
                }
                InteriorPointSolver::new(*config).solve(problem)
            } else {
                InteriorPointSolver::new(*config).solve(problem)
            }
        }
    }
}

/// Dispatches `problem` to Revised Simplex or Interior-Point according to `config.method`.
pub fn solve_lp(problem: &LpProblem, config: &LpConfig) -> Result<LpSolution> {
    let mut scratch = SimplexScratch::new(problem.num_constraints(), problem.num_vars());
    solve_lp_with_scratch(problem, config, &mut scratch)
}
