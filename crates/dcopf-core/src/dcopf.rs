//! Single-period and multi-period Security-Constrained DC Optimal Power Flow (SC-DCOPF).
//!
//! Supports both:
//! - [`DcOpfFormulation::AngleBased`]: sparse nodal power-balance $B_{\text{bus}}\theta - C_g p_g = -p_d - p_{\text{shift}}$
//! - [`DcOpfFormulation::PtdfBased`]: compact PTDF/OTDF formulation with iterative lazy N-1 contingency cut generation.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::error::{DcopfError, Result};
use crate::linalg::{dot_unrolled4, NeumaierSum};
use crate::lmp::{
    decompose_lmp_full, decompose_lmp_precomputed, BindingConstraint, LmpDecomposition, LmpInput,
    LossModel, ReferenceHub,
};
use crate::lp::{
    solve_lp_compact_into, solve_lp_with_scratch, LinearConstraint, LpConfig, LpMethod, LpProblem,
    LpResiduals, LpStatus, Sense, SimplexScratch, VarBound,
};
use crate::network::{CostCurve, Generator, PowerGrid};
use crate::ptdf::{
    ContingencyViolation, LodfConfig, LodfMatrix, PtdfConfig, PtdfMatrix, SusceptanceModel,
};

/// Mathematical LP formulation used to encode DC-OPF network constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DcOpfFormulation {
    /// Explicit voltage angles $\boldsymbol{\theta}$ and sparse $B_{\text{bus}}\boldsymbol{\theta}$ balance equations.
    AngleBased,
    /// Eliminated voltage angles using exact PTDF rows and iterative lazy N-1 OTDF cuts.
    PtdfBased,
}

/// N-1 line outage security contingency specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContingencySpec {
    /// Base-case DC-OPF only (no N-1 contingency constraints).
    None,
    /// Enforce N-1 thermal security across all non-islanding (non-bridge) transmission branches.
    AllNonIslanding,
    /// Enforce N-1 thermal security for an explicit list of 0-based in-service branch indices.
    ExplicitBranches(Vec<usize>),
}

/// Configuration for single-period DC-OPF and Security-Constrained DC-OPF.
#[derive(Debug, Clone, PartialEq)]
pub struct ScDcOpfConfig {
    /// Angle-based or PTDF/OTDF formulation.
    pub formulation: DcOpfFormulation,
    /// N-1 security contingency specification.
    pub contingencies: ContingencySpec,
    /// Underlying LP solver configuration (Revised Simplex, Interior-Point, or Auto).
    pub lp: LpConfig,
    /// PTDF computation options.
    pub ptdf: PtdfConfig,
    /// LODF computation options.
    pub lodf: LodfConfig,
    /// Reference hub for LMP Energy/Congestion decomposition.
    pub reference_hub: ReferenceHub,
    /// Loss component model (default `LossModel::Lossless`).
    pub loss_model: LossModel,
    /// Number of convex piecewise-linear secant segments used to approximate quadratic costs (default `20`).
    pub quadratic_segments: usize,
    /// Thermal violation tolerance in MW for terminating iterative lazy N-1 cut generation (default `1e-7`).
    pub violation_tol_mw: f64,
    /// Maximum lazy contingency cutting-plane iterations (default `50`).
    pub max_cut_rounds: usize,
    /// Optional Value of Lost Load (VoLL, \$/MWh) slack penalty enabling emergency load shedding (`None` enforces strict demand satisfaction).
    pub load_shed_voll: Option<f64>,
}

impl Default for ScDcOpfConfig {
    fn default() -> Self {
        Self {
            formulation: DcOpfFormulation::PtdfBased,
            contingencies: ContingencySpec::None,
            lp: LpConfig::default(),
            ptdf: PtdfConfig::default(),
            lodf: LodfConfig::default(),
            reference_hub: ReferenceHub::SlackBus,
            loss_model: LossModel::Lossless,
            quadratic_segments: 20,
            violation_tol_mw: 1e-7,
            max_cut_rounds: 50,
            load_shed_voll: None,
        }
    }
}

/// Algebraic KKT and power-physics verification audit attached to every [`DcOpfSolution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KktAudit {
    /// Global power balance error $|\sum_g p_g^* - \sum_i p_{d,i}|$ in MW.
    pub power_balance_error_mw: f64,
    /// Maximum base-case thermal limit violation across all branches (MW).
    pub max_base_flow_violation_mw: f64,
    /// Maximum N-1 post-contingency thermal violation across screened contingencies (MW).
    pub max_n1_flow_violation_mw: f64,
    /// Underlying LP primal/dual/gap residuals.
    pub lp_residuals: LpResiduals,
    /// Merchandising surplus identity error $|\text{MS}_{\text{settlement}} - \text{MS}_{\text{shadow}}|$ (\$/h).
    pub merchandising_surplus_error: f64,
}

/// Complete optimal dispatch, flows, nodal LMP decomposition, and verification audit
/// for a single-period DC-OPF or Security-Constrained DC-OPF solve.
#[derive(Debug, Clone, PartialEq)]
pub struct DcOpfSolution {
    /// Optimal active power dispatch $p_g^*$ (MW) for each in-service generator (length $G$).
    pub dispatch_mw: Vec<f64>,
    /// Optional nodal load shedding (MW, length $N$; all zeros when `load_shed_voll` is `None`).
    pub load_shed_mw: Vec<f64>,
    /// Optimal bus voltage angles $\theta_i^*$ in radians (length $N$, with $\theta_r = 0$).
    pub bus_angles_rad: Vec<f64>,
    /// Optimal base-case branch active power flows $f_\ell^*$ in MW (length $L$).
    pub branch_flows_mw: Vec<f64>,
    /// Optimal total production cost $\sum_g C_g(p_g^*)$ (\$/h).
    pub total_cost: f64,
    /// Exact per-bus LMP decomposition ($\text{LMP} = \text{Energy} + \text{Congestion} + \text{Loss}$).
    pub lmp: LmpDecomposition,
    /// Active base-case and N-1 contingency constraints.
    pub binding_constraints: Vec<BindingConstraint>,
    /// Number of lazy N-1 cutting-plane rounds executed (`1` for base-case-only solves).
    pub cut_rounds: usize,
    /// Total LP solver iterations across all rounds.
    pub total_lp_iterations: usize,
    /// LP solver method executed.
    pub lp_method_used: LpMethod,
    /// Independent KKT and market-settlement audit.
    pub audit: KktAudit,
}

/// Configuration for coupled multi-period SC-DCOPF ($t = 0, \dots, T-1$).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiPeriodConfig {
    /// Base single-period SC-DCOPF configuration.
    pub base: ScDcOpfConfig,
    /// Time step duration $\Delta t$ in hours (default `1.0`).
    pub dt_hours: f64,
    /// Enforce inter-temporal generator ramp-up / ramp-down limits.
    pub enforce_ramps: bool,
    /// Enforce storage state-of-charge coupling and terminal SoC condition.
    pub enforce_storage: bool,
    /// Enforce system spinning reserve requirements if provided.
    pub enforce_reserves: bool,
}

impl Default for MultiPeriodConfig {
    fn default() -> Self {
        Self {
            base: ScDcOpfConfig::default(),
            dt_hours: 1.0,
            enforce_ramps: true,
            enforce_storage: true,
            enforce_reserves: false,
        }
    }
}

/// Multi-period inter-temporal SC-DCOPF problem input ($T$ coupled time periods).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiPeriodProblem {
    /// Base transmission network topology and generator fleet.
    pub grid: PowerGrid,
    /// Nodal active power demand $P_{d,i,t}$ in MW, shape `[T][N]`.
    pub demand_mw: Vec<Vec<f64>>,
    /// Optional generator hourly availability / capacity-factor multipliers $\alpha_{g,t} \in [0, 1]$, shape `[T][G]`.
    pub gen_availability: Option<Vec<Vec<f64>>>,
    /// Optional initial generator outputs $p_{g, -1}$ (MW, length $G$) for period-0 ramp coupling.
    pub initial_dispatch_mw: Option<Vec<f64>>,
    /// Optional system spinning reserve requirements $R_t^{\text{req}}$ (MW, length $T$).
    pub spinning_reserve_req_mw: Option<Vec<f64>>,
    /// Optional terminal storage state-of-charge lower bounds (MWh, length `grid.storage.len()`).
    pub terminal_soc_min_mwh: Option<Vec<f64>>,
}

/// Multi-period coupled SC-DCOPF optimal trajectory and hourly LMP decompositions.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiPeriodSolution {
    /// Optimal hourly generator dispatch $p_{g,t}^*$ (MW), shape `[T][G]`.
    pub dispatch_mw: Vec<Vec<f64>>,
    /// Optimal hourly storage charge power (MW), shape `[T][S]`.
    pub storage_charge_mw: Vec<Vec<f64>>,
    /// Optimal hourly storage discharge power (MW), shape `[T][S]`.
    pub storage_discharge_mw: Vec<Vec<f64>>,
    /// Optimal hourly storage state of charge $E_{s,t}^*$ (MWh), shape `[T][S]`.
    pub storage_soc_mwh: Vec<Vec<f64>>,
    /// Optimal hourly base-case branch flows (MW), shape `[T][L]`.
    pub branch_flows_mw: Vec<Vec<f64>>,
    /// Hourly LMP decompositions (length $T$).
    pub hourly_lmps: Vec<LmpDecomposition>,
    /// Total horizon production cost $\sum_{t=0}^{T-1} \sum_g C_g(p_{g,t}^*) \Delta t$ (\$).
    pub total_cost: f64,
    /// Total lazy N-1 cut rounds executed.
    pub cut_rounds: usize,
    /// Total LP iterations.
    pub total_lp_iterations: usize,
}

// ============================================================================
// INTERNAL HELPERS
// ============================================================================

/// LP variable expansion for a single generator's convex cost curve.
struct GenLpBlocks {
    bus_idx: usize,
    base_mw: f64,
    p_max_eff: f64,
    /// `(lp_col_idx, upper_bound_mw, marginal_cost_per_mwh)`
    vars: Vec<(usize, VarBound, f64)>,
    cost_offset: f64,
}

fn expand_generator_blocks(
    gen: &Generator,
    bus_idx: usize,
    pmax_scale: f64,
    quadratic_segments: usize,
    next_col: &mut usize,
) -> Result<GenLpBlocks> {
    if !pmax_scale.is_finite() || pmax_scale < 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "gen_pmax_scale",
            detail: format!("generator scale must be finite and >= 0, got {pmax_scale}"),
        });
    }
    let p_max_eff = gen.p_max_mw * pmax_scale;
    let p_min_eff = gen.p_min_mw.min(p_max_eff);
    let span = (p_max_eff - p_min_eff).max(0.0);

    match &gen.cost {
        CostCurve::Linear { c1, c0 } => {
            let col = *next_col;
            *next_col += 1;
            Ok(GenLpBlocks {
                bus_idx,
                base_mw: 0.0,
                p_max_eff,
                vars: vec![(col, VarBound::boxed(p_min_eff, p_max_eff), *c1)],
                cost_offset: *c0,
            })
        }
        CostCurve::Quadratic { c2, c1, c0 } => {
            if *c2 <= 0.0 || span <= 1e-12 {
                let col = *next_col;
                *next_col += 1;
                let slope = 2.0 * c2 * p_min_eff + c1;
                let offset = c0 + c2 * p_min_eff * p_min_eff + c1 * p_min_eff - slope * p_min_eff;
                return Ok(GenLpBlocks {
                    bus_idx,
                    base_mw: 0.0,
                    p_max_eff,
                    vars: vec![(col, VarBound::boxed(p_min_eff, p_max_eff), slope)],
                    cost_offset: offset,
                });
            }
            let k = quadratic_segments.max(1);
            let width = span / (k as f64);
            let mut vars = Vec::with_capacity(k);
            for s in 0..k {
                let q0 = p_min_eff + (s as f64) * width;
                let q1 = p_min_eff + ((s + 1) as f64) * width;
                let slope = c2 * (q0 + q1) + c1;
                let col = *next_col;
                *next_col += 1;
                vars.push((col, VarBound::boxed(0.0, width), slope));
            }
            let cost_at_base = (c2 * p_min_eff + c1) * p_min_eff + c0;
            Ok(GenLpBlocks {
                bus_idx,
                base_mw: p_min_eff,
                p_max_eff,
                vars,
                cost_offset: cost_at_base,
            })
        }
        CostCurve::PiecewiseLinear {
            cost_at_pmin,
            segments,
        } => {
            let mut vars = Vec::new();
            let mut rem = span;
            for seg in segments {
                if rem <= 1e-12 {
                    break;
                }
                let take = rem.min(seg.width_mw);
                if take > 0.0 {
                    let col = *next_col;
                    *next_col += 1;
                    vars.push((col, VarBound::boxed(0.0, take), seg.marginal_cost));
                    rem -= take;
                }
            }
            Ok(GenLpBlocks {
                bus_idx,
                base_mw: p_min_eff,
                p_max_eff: p_min_eff + (span - rem).max(0.0),
                vars,
                cost_offset: *cost_at_pmin,
            })
        }
    }
}

/// Precomputed immutable topology & limit metadata shared read-only across all worker threads
/// during 8,760-hour parallel annual dispatch (eliminates per-hour HashMap and adjacency rebuilds).
pub(crate) struct ScDcOpfContext {
    pub bus_map: HashMap<usize, usize>,
    pub active_gen_indices: Vec<usize>,
    pub gen_bus_idx: Vec<usize>,
    pub normal_limits: Vec<Option<f64>>,
    pub emergency_limits: Vec<Option<f64>>,
    pub emerg_flat: Vec<f64>,
    pub contingencies: Vec<usize>,
    has_p_shift: bool,
    // Flat CSR spanning-tree adjacency for O(N + L) BFS angle recovery (zero Vec<Vec<...>>).
    adj_ptr: Vec<usize>,
    adj_to: Vec<usize>,
    adj_branch: Vec<usize>,
    adj_sign: Vec<f64>,
    inv_b_mw: Vec<f64>,
}

impl ScDcOpfContext {
    pub(crate) fn build(
        grid: &PowerGrid,
        ptdf: &PtdfMatrix,
        lodf: Option<&LodfMatrix>,
        config: &ScDcOpfConfig,
    ) -> Result<Self> {
        let n = grid.buses.len();
        let l = ptdf.matrix.nrows();
        if ptdf.matrix.ncols() != n {
            return Err(DcopfError::DimensionMismatch {
                context: "dcopf::ScDcOpfContext (ptdf cols vs buses)",
                expected: n,
                actual: ptdf.matrix.ncols(),
            });
        }
        let bus_map = grid.bus_index_map()?;
        let active_gen_indices: Vec<usize> = grid
            .generators
            .iter()
            .enumerate()
            .filter_map(|(idx, g)| if g.in_service { Some(idx) } else { None })
            .collect();
        let gen_bus_idx: Vec<usize> = active_gen_indices
            .iter()
            .map(|&idx| bus_map[&grid.generators[idx].bus_id])
            .collect();

        let active_branches: Vec<_> = grid.branches.iter().filter(|b| b.in_service).collect();
        if active_branches.len() != l {
            return Err(DcopfError::DimensionMismatch {
                context: "dcopf::ScDcOpfContext (ptdf rows vs active branches)",
                expected: active_branches.len(),
                actual: l,
            });
        }
        let normal_limits: Vec<Option<f64>> = active_branches
            .iter()
            .map(|b| b.normal_limit_mw())
            .collect();
        let emergency_limits: Vec<Option<f64>> = active_branches
            .iter()
            .map(|b| b.emergency_limit_mw())
            .collect();
        let emerg_flat: Vec<f64> = emergency_limits
            .iter()
            .map(|opt| opt.unwrap_or(f64::INFINITY))
            .collect();
        let contingencies = resolve_contingencies(&config.contingencies, l, lodf)?;

        // Build flat CSR adjacency for O(N + L) BFS angle recovery.
        let ignore_taps = config.ptdf.susceptance.ignore_tap_ratios;
        let mut inv_b_mw = Vec::with_capacity(l);
        let mut deg = vec![0usize; n];
        for (&(u, v), br) in ptdf.branch_endpoints.iter().zip(active_branches.iter()) {
            let b_mw = grid.base_mva * br.dc_susceptance_pu(ignore_taps);
            inv_b_mw.push(1.0 / b_mw);
            deg[u] += 1;
            deg[v] += 1;
        }
        let mut adj_ptr = vec![0usize; n + 1];
        for i in 0..n {
            adj_ptr[i + 1] = adj_ptr[i] + deg[i];
        }
        let total_adj = adj_ptr[n];
        let mut adj_to = vec![0usize; total_adj];
        let mut adj_branch = vec![0usize; total_adj];
        let mut adj_sign = vec![0.0f64; total_adj];
        let mut cur = adj_ptr[..n].to_vec();
        for (ell, &(u, v)) in ptdf.branch_endpoints.iter().enumerate() {
            let pu = cur[u];
            adj_to[pu] = v;
            adj_branch[pu] = ell;
            adj_sign[pu] = -1.0; // theta_v = theta_u - dtheta
            cur[u] += 1;

            let pv = cur[v];
            adj_to[pv] = u;
            adj_branch[pv] = ell;
            adj_sign[pv] = 1.0; // theta_u = theta_v + dtheta
            cur[v] += 1;
        }

        let has_p_shift = ptdf.p_shift_mw.iter().any(|&v| v != 0.0);

        Ok(Self {
            bus_map,
            active_gen_indices,
            gen_bus_idx,
            normal_limits,
            emergency_limits,
            emerg_flat,
            contingencies,
            has_p_shift,
            adj_ptr,
            adj_to,
            adj_branch,
            adj_sign,
            inv_b_mw,
        })
    }

    /// Recovers exact bus voltage angles $\theta_i$ (with $\theta_r = 0$) in $O(N + L)$ time
    /// using precomputed flat CSR adjacency and reusable BFS buffers.
    fn recover_angles_into(
        &self,
        ptdf: &PtdfMatrix,
        branch_flows_mw: &[f64],
        ws: &mut ScDcOpfWorkspace,
    ) -> Vec<f64> {
        let n = self.adj_ptr.len().saturating_sub(1);
        let mut angles = vec![0.0; n];
        ws.visited.fill(false);
        ws.bfs_queue.clear();
        ws.visited[ptdf.slack_index] = true;
        ws.bfs_queue.push_back(ptdf.slack_index);

        while let Some(u) = ws.bfs_queue.pop_front() {
            let th_u = angles[u];
            for p in self.adj_ptr[u]..self.adj_ptr[u + 1] {
                let v = self.adj_to[p];
                if !ws.visited[v] {
                    ws.visited[v] = true;
                    let ell = self.adj_branch[p];
                    let dtheta = (branch_flows_mw[ell] - ptdf.f_shift_mw[ell]) * self.inv_b_mw[ell];
                    angles[v] = th_u + self.adj_sign[p] * dtheta;
                    ws.bfs_queue.push_back(v);
                }
            }
        }
        angles
    }
}

/// Reusable per-thread flat scratch buffers for SC-DCOPF cutting-plane rounds
/// (eliminates inner-loop heap allocations during 8,760-hour parallel dispatch).
pub(crate) struct ScDcOpfWorkspace {
    p_inj: Vec<f64>,
    net_buf: Vec<f64>,
    p_const: Vec<f64>,
    otdf_buf: Vec<f64>,
    n1_viols: Vec<ContingencyViolation>,
    base_viols: Vec<(f64, CutKey)>,
    visited: Vec<bool>,
    bfs_queue: VecDeque<usize>,
    simplex_scratch: SimplexScratch,
    merit_order: Vec<usize>,
    cached_merit_obj: Vec<f64>,
    merit_x: Vec<f64>,
    active_cuts: Vec<CutKey>,
    cut_set: HashSet<CutKey>,
    flows_buf: Vec<f64>,
    load_shed_buf: Vec<f64>,
    cong_slack_buf: Vec<f64>,
    binding_buf: Vec<BindingConstraint>,
    annual_obj: Vec<f64>,
    annual_bounds: Vec<VarBound>,
    annual_gen_base: Vec<f64>,
    annual_gen_var_range: Vec<(usize, usize)>,
    annual_shed_cols: Vec<Option<usize>>,
    lp_ws: LpProblem,
    lp_terms_pool: Vec<Vec<(usize, f64)>>,
    lp_sol_x: Vec<f64>,
    lp_sol_duals: Vec<f64>,
}

impl ScDcOpfWorkspace {
    pub(crate) fn new(num_buses: usize, num_branches: usize) -> Self {
        Self {
            p_inj: vec![0.0; num_buses],
            net_buf: vec![0.0; num_buses],
            p_const: vec![0.0; num_buses],
            otdf_buf: vec![0.0; num_buses],
            n1_viols: Vec::with_capacity(64.min(num_branches)),
            base_viols: Vec::with_capacity(32.min(num_branches)),
            visited: vec![false; num_buses],
            bfs_queue: VecDeque::with_capacity(num_buses),
            simplex_scratch: SimplexScratch::new(16.min(num_branches + 1), num_buses * 2),
            merit_order: Vec::with_capacity(num_buses * 2),
            cached_merit_obj: Vec::with_capacity(num_buses * 2),
            merit_x: Vec::with_capacity(num_buses * 2),
            active_cuts: Vec::with_capacity(16),
            cut_set: HashSet::with_capacity(32),
            flows_buf: vec![0.0; num_branches],
            load_shed_buf: vec![0.0; num_buses],
            cong_slack_buf: vec![0.0; num_buses],
            binding_buf: Vec::with_capacity(16),
            annual_obj: Vec::with_capacity(num_buses * 2),
            annual_bounds: Vec::with_capacity(num_buses * 2),
            annual_gen_base: Vec::with_capacity(num_buses),
            annual_gen_var_range: Vec::with_capacity(num_buses),
            annual_shed_cols: Vec::with_capacity(num_buses),
            lp_ws: LpProblem {
                objective: Vec::with_capacity(num_buses * 2),
                objective_offset: 0.0,
                bounds: Vec::with_capacity(num_buses * 2),
                constraints: Vec::with_capacity(16),
            },
            lp_terms_pool: Vec::with_capacity(16),
            lp_sol_x: Vec::with_capacity(num_buses * 2),
            lp_sol_duals: Vec::with_capacity(16),
        }
    }
}

/// Exact analytical Round-0 merit-order solver for the unconstrained single-balance
/// continuous knapsack LP:
/// `min c^T x  s.t.  sum_j x_j = rhs,  l_j <= x_j <= u_j`.
///
/// Returns `Some((lambda_sys, c_dot_x))` if and only if the optimal solution is strictly
/// feasible, has a strictly interior marginal block (`l_m < x_m < u_m`), and has no
/// cost-tied non-degenerate block at `lambda_sys` (guaranteeing mathematical uniqueness
/// and exact IEEE-754 parity with Revised Simplex).
fn try_analytic_merit_order(
    objective: &[f64],
    bounds: &[VarBound],
    rhs: f64,
    merit_order: &mut Vec<usize>,
    cached_merit_obj: &mut Vec<f64>,
    merit_x: &mut Vec<f64>,
) -> Option<(f64, f64)> {
    let nv = objective.len();
    if nv == 0 {
        return None;
    }
    let mut sum_lo = NeumaierSum::new();
    let mut sum_hi = NeumaierSum::new();
    for b in bounds {
        if !b.lower.is_finite() || !b.upper.is_finite() || b.lower > b.upper {
            return None;
        }
        sum_lo.add(b.lower);
        sum_hi.add(b.upper);
    }
    let lo_tot = sum_lo.total();
    let hi_tot = sum_hi.total();
    let mut rem = rhs - lo_tot;
    if rem <= 1e-9 || rhs >= hi_tot - 1e-9 {
        return None;
    }

    let obj_unchanged = merit_order.len() == nv
        && cached_merit_obj.len() == nv
        && cached_merit_obj
            .iter()
            .zip(objective.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    if !obj_unchanged {
        merit_order.clear();
        merit_order.extend(0..nv);
        merit_order
            .sort_unstable_by(|&a, &b| objective[a].total_cmp(&objective[b]).then(a.cmp(&b)));
        cached_merit_obj.clear();
        cached_merit_obj.extend_from_slice(objective);
    }

    merit_x.resize(nv, 0.0);
    let mut marginal_idx: Option<usize> = None;
    let mut lambda_sys = 0.0f64;

    for &j in merit_order.iter() {
        let b = bounds[j];
        let span = b.upper - b.lower;
        if span <= 0.0 {
            merit_x[j] = b.lower;
            continue;
        }
        if marginal_idx.is_none() {
            if rem > span {
                merit_x[j] = b.upper;
                rem -= span;
            } else {
                // Strictly interior check to guarantee unique shadow price.
                if rem <= 1e-9 || (span - rem) <= 1e-9 {
                    return None;
                }
                merit_x[j] = b.lower + rem;
                rem = 0.0;
                marginal_idx = Some(j);
                lambda_sys = objective[j];
            }
        } else {
            merit_x[j] = b.lower;
        }
    }

    let m_idx = marginal_idx?;
    // Ensure no other active block with nonzero span shares the marginal cost (prevents flow ambiguity).
    for j in 0..nv {
        if j != m_idx
            && (bounds[j].upper - bounds[j].lower) > 1e-12
            && (objective[j] - lambda_sys).abs() <= 1e-11 * (1.0 + lambda_sys.abs())
        {
            return None;
        }
    }

    let mut cx = NeumaierSum::new();
    for j in 0..nv {
        cx.add(objective[j] * merit_x[j]);
    }
    Some((lambda_sys, cx.total()))
}

/// Compact scalar summary returned per hour in parallel annual dispatch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AnnualHourSummary {
    pub production_cost: f64,
    pub load_payment: f64,
    pub congestion_rent: f64,
    pub energy_served_mw: f64,
    pub system_lmp: f64,
    pub energy_price: f64,
}

fn resolve_contingencies(
    spec: &ContingencySpec,
    num_branches: usize,
    lodf: Option<&LodfMatrix>,
) -> Result<Vec<usize>> {
    match spec {
        ContingencySpec::None => Ok(Vec::new()),
        ContingencySpec::AllNonIslanding => {
            let Some(lmat) = lodf else {
                return Err(DcopfError::InvalidParameter {
                    name: "lodf",
                    detail: String::from("LodfMatrix required for N-1 contingency screening"),
                });
            };
            Ok((0..num_branches)
                .filter(|&k| !lmat.is_islanding[k])
                .collect())
        }
        ContingencySpec::ExplicitBranches(list) => {
            let Some(lmat) = lodf else {
                return Err(DcopfError::InvalidParameter {
                    name: "lodf",
                    detail: String::from("LodfMatrix required for explicit N-1 contingencies"),
                });
            };
            let mut out = Vec::with_capacity(list.len());
            for &k in list {
                if k >= num_branches {
                    return Err(DcopfError::IndexOutOfBounds {
                        entity: "contingency_branch",
                        index: k,
                        len: num_branches,
                    });
                }
                if !lmat.is_islanding[k] {
                    out.push(k);
                }
            }
            Ok(out)
        }
    }
}

/// Active transmission cut descriptor in the compact PTDF/OTDF master LP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CutKey {
    monitored: usize,
    contingency: Option<usize>,
    /// `true` for upper limit $f \le +F$, `false` for lower limit $-f \le +F$.
    is_upper: bool,
}

/// Solves a single-period DC-OPF or Security-Constrained DC-OPF from scratch.
pub fn solve_dcopf(grid: &PowerGrid, config: &ScDcOpfConfig) -> Result<DcOpfSolution> {
    let ptdf = PtdfMatrix::compute(grid, &config.ptdf)?;
    let lodf = if config.contingencies != ContingencySpec::None {
        Some(LodfMatrix::compute(&ptdf, &config.lodf)?)
    } else {
        None
    };
    solve_sc_dcopf(grid, &ptdf, lodf.as_ref(), None, None, config)
}

/// Solves a single-period SC-DCOPF reusing precomputed immutable [`PtdfMatrix`] and
/// optional [`LodfMatrix`] (hot path for 8,760-hour parallel dispatch).
pub fn solve_sc_dcopf(
    grid: &PowerGrid,
    ptdf: &PtdfMatrix,
    lodf: Option<&LodfMatrix>,
    demand_override_mw: Option<&[f64]>,
    gen_pmax_scale: Option<&[f64]>,
    config: &ScDcOpfConfig,
) -> Result<DcOpfSolution> {
    let ctx = ScDcOpfContext::build(grid, ptdf, lodf, config)?;
    let mut ws = ScDcOpfWorkspace::new(grid.buses.len(), ptdf.matrix.nrows());
    solve_sc_dcopf_with_ctx(
        grid,
        ptdf,
        lodf,
        &ctx,
        demand_override_mw,
        gen_pmax_scale,
        config,
        &mut ws,
    )
}

/// Hot-path single-period SC-DCOPF for parallel annual dispatch:
/// writes nodal LMPs into `out_bus_lmps`, generator dispatch into `out_dispatch`,
/// and appends active binding constraints into `out_binding` while skipping unused
/// voltage-angle BFS recovery and per-hour `Vec` allocations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_sc_dcopf_annual_hour(
    grid: &PowerGrid,
    ptdf: &PtdfMatrix,
    lodf: Option<&LodfMatrix>,
    ctx: &ScDcOpfContext,
    demand: &[f64],
    gen_pmax_scale: &[f64],
    config: &ScDcOpfConfig,
    ws: &mut ScDcOpfWorkspace,
    out_bus_lmps: &mut [f64],
    out_dispatch: &mut [f64],
    out_binding: &mut Vec<BindingConstraint>,
) -> Result<AnnualHourSummary> {
    if config.formulation != DcOpfFormulation::PtdfBased || config.loss_model != LossModel::Lossless
    {
        let sol = solve_sc_dcopf_with_ctx(
            grid,
            ptdf,
            lodf,
            ctx,
            Some(demand),
            Some(gen_pmax_scale),
            config,
            ws,
        )?;
        for (dst, b) in out_bus_lmps.iter_mut().zip(sol.lmp.bus_lmps.iter()) {
            *dst = b.total;
        }
        out_dispatch.copy_from_slice(&sol.dispatch_mw);
        out_binding.extend_from_slice(&sol.binding_constraints);
        let served: f64 = demand
            .iter()
            .zip(sol.load_shed_mw.iter())
            .map(|(&pd, &sh)| pd - sh)
            .sum();
        return Ok(AnnualHourSummary {
            production_cost: sol.total_cost,
            load_payment: sol.lmp.settlement.total_load_payment,
            congestion_rent: sol.lmp.settlement.merchandising_surplus_settlement,
            energy_served_mw: served,
            system_lmp: sol.lmp.load_weighted_lmp,
            energy_price: sol.lmp.system_energy_price,
        });
    }

    let n = grid.buses.len();
    let l = ptdf.matrix.nrows();
    let g_count = ctx.active_gen_indices.len();

    ws.annual_obj.clear();
    ws.annual_bounds.clear();
    ws.annual_gen_base.clear();
    ws.annual_gen_var_range.clear();
    ws.annual_shed_cols.clear();

    let mut obj_offset = NeumaierSum::new();
    ws.p_const.fill(0.0);
    let mut fixed_gen_total = NeumaierSum::new();

    for (g_idx, &orig_g_idx) in ctx.active_gen_indices.iter().enumerate() {
        let gen = &grid.generators[orig_g_idx];
        let scale = gen_pmax_scale[g_idx];
        if !scale.is_finite() || scale < 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "gen_pmax_scale",
                detail: format!("generator scale must be finite and >= 0, got {scale}"),
            });
        }
        let b_idx = ctx.gen_bus_idx[g_idx];
        let p_max_eff = gen.p_max_mw * scale;
        let p_min_eff = gen.p_min_mw.min(p_max_eff);
        let span = (p_max_eff - p_min_eff).max(0.0);
        let v_start = ws.annual_obj.len();
        let (base_mw, cost_offset) = match &gen.cost {
            CostCurve::Linear { c1, c0 } => {
                ws.annual_bounds.push(VarBound::boxed(p_min_eff, p_max_eff));
                ws.annual_obj.push(*c1);
                (0.0, *c0)
            }
            CostCurve::Quadratic { c2, c1, c0 } => {
                if *c2 <= 0.0 || span <= 1e-12 {
                    let slope = 2.0 * c2 * p_min_eff + c1;
                    let offset =
                        c0 + c2 * p_min_eff * p_min_eff + c1 * p_min_eff - slope * p_min_eff;
                    ws.annual_bounds.push(VarBound::boxed(p_min_eff, p_max_eff));
                    ws.annual_obj.push(slope);
                    (0.0, offset)
                } else {
                    let k = config.quadratic_segments.max(1);
                    let width = span / (k as f64);
                    for s in 0..k {
                        let q0 = p_min_eff + (s as f64) * width;
                        let q1 = p_min_eff + ((s + 1) as f64) * width;
                        ws.annual_bounds.push(VarBound::boxed(0.0, width));
                        ws.annual_obj.push(c2 * (q0 + q1) + c1);
                    }
                    (p_min_eff, (c2 * p_min_eff + c1) * p_min_eff + c0)
                }
            }
            CostCurve::PiecewiseLinear {
                cost_at_pmin,
                segments,
            } => {
                let mut rem = span;
                for seg in segments {
                    if rem <= 1e-12 {
                        break;
                    }
                    let take = rem.min(seg.width_mw);
                    if take > 0.0 {
                        ws.annual_bounds.push(VarBound::boxed(0.0, take));
                        ws.annual_obj.push(seg.marginal_cost);
                        rem -= take;
                    }
                }
                (p_min_eff, *cost_at_pmin)
            }
        };
        let v_end = ws.annual_obj.len();
        ws.annual_gen_base.push(base_mw);
        ws.annual_gen_var_range.push((v_start, v_end));
        obj_offset.add(cost_offset);
        ws.p_const[b_idx] += base_mw;
        fixed_gen_total.add(base_mw);
    }

    if let Some(voll) = config.load_shed_voll {
        if !voll.is_finite() || voll < 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "load_shed_voll",
                detail: format!("VoLL must be finite and >= 0, got {voll}"),
            });
        }
        for &pd in demand {
            if pd > 0.0 {
                let col = ws.annual_obj.len();
                ws.annual_bounds.push(VarBound::boxed(0.0, pd));
                ws.annual_obj.push(voll);
                ws.annual_shed_cols.push(Some(col));
            } else {
                ws.annual_shed_cols.push(None);
            }
        }
    }

    let next_col = ws.annual_obj.len();
    let mut total_demand = NeumaierSum::new();
    for (i, &pd) in demand.iter().enumerate() {
        total_demand.add(pd);
        ws.p_const[i] -= pd + ptdf.p_shift_mw[i];
    }
    let bal_rhs = total_demand.total() - fixed_gen_total.total();

    ws.active_cuts.clear();
    ws.cut_set.clear();
    ws.load_shed_buf.fill(0.0);

    let mut seed_cuts_from_merit = false;
    if config.lp.method == LpMethod::Auto {
        if let Some((lambda_sys, raw_cx)) = try_analytic_merit_order(
            &ws.annual_obj,
            &ws.annual_bounds,
            bal_rhs,
            &mut ws.merit_order,
            &mut ws.cached_merit_obj,
            &mut ws.merit_x,
        ) {
            ws.p_inj.fill(0.0);
            for (g_idx, dst) in out_dispatch.iter_mut().enumerate().take(g_count) {
                let (vs, ve) = ws.annual_gen_var_range[g_idx];
                let mut pg = NeumaierSum::new();
                pg.add(ws.annual_gen_base[g_idx]);
                for &xv in &ws.merit_x[vs..ve] {
                    pg.add(xv);
                }
                let p_val = pg.total();
                *dst = p_val;
                ws.p_inj[ctx.gen_bus_idx[g_idx]] += p_val;
            }
            if !ws.annual_shed_cols.is_empty() {
                for (i, &pd) in demand.iter().enumerate().take(n) {
                    let sh = ws.annual_shed_cols[i].map_or(0.0, |c| ws.merit_x[c]);
                    ws.load_shed_buf[i] = sh;
                    ws.p_inj[i] += sh - pd;
                }
            } else {
                for (pinj, &pd) in ws.p_inj.iter_mut().zip(demand.iter()).take(n) {
                    *pinj -= pd;
                }
            }

            if ctx.has_p_shift {
                ptdf.base_case_flows_into(&ws.p_inj, &mut ws.net_buf, &mut ws.flows_buf)?;
            } else {
                ptdf.matrix.matvec_into(&ws.p_inj, &mut ws.flows_buf)?;
                for (f, &fs) in ws.flows_buf.iter_mut().zip(ptdf.f_shift_mw.iter()) {
                    *f += fs;
                }
            }

            ws.base_viols.clear();
            for (ell, &f) in ws.flows_buf.iter().enumerate() {
                if let Some(lim) = ctx.normal_limits[ell] {
                    let excess = f.abs() - lim;
                    if excess > config.violation_tol_mw {
                        ws.base_viols.push((
                            excess,
                            CutKey {
                                monitored: ell,
                                contingency: None,
                                is_upper: f >= 0.0,
                            },
                        ));
                    }
                }
            }
            ws.n1_viols.clear();
            if !ctx.contingencies.is_empty() {
                if let Some(lmat) = lodf {
                    lmat.screen_contingencies_flat_into(
                        &ws.flows_buf,
                        &ctx.emerg_flat,
                        &ctx.contingencies,
                        config.violation_tol_mw,
                        &mut ws.n1_viols,
                    )?;
                }
            }

            if ws.base_viols.is_empty() && ws.n1_viols.is_empty() {
                // Exact uncongested optimum: all bus LMPs equal lambda_sys, zero heap allocations!
                out_bus_lmps.fill(lambda_sys);
                let mut total_load_payment = NeumaierSum::new();
                let mut total_served = NeumaierSum::new();
                for (&pd, &sh) in demand.iter().zip(ws.load_shed_buf.iter()).take(n) {
                    let served_pd = pd - sh;
                    total_load_payment.add(lambda_sys * served_pd);
                    total_served.add(served_pd);
                }
                let mut total_gen_rev = NeumaierSum::new();
                for &pg in out_dispatch.iter() {
                    total_gen_rev.add(lambda_sys * pg);
                }
                let load_pay = total_load_payment.total();
                let gen_rev = total_gen_rev.total();
                return Ok(AnnualHourSummary {
                    production_cost: obj_offset.total() + raw_cx,
                    load_payment: load_pay,
                    congestion_rent: load_pay - gen_rev,
                    energy_served_mw: total_served.total(),
                    system_lmp: lambda_sys,
                    energy_price: lambda_sys,
                });
            }
            seed_cuts_from_merit = true;
        }
    }

    // Recycle constraint `terms` vectors inside `ws.lp_ws` (zero heap allocations across hours).
    for c in ws.lp_ws.constraints.drain(..) {
        ws.lp_terms_pool.push(c.terms);
    }
    ws.lp_ws.objective.clear();
    ws.lp_ws.objective.extend_from_slice(&ws.annual_obj);
    ws.lp_ws.objective_offset = obj_offset.total();
    ws.lp_ws.bounds.clear();
    ws.lp_ws.bounds.extend_from_slice(&ws.annual_bounds);
    let mut bal_terms = ws
        .lp_terms_pool
        .pop()
        .unwrap_or_else(|| Vec::with_capacity(next_col));
    bal_terms.clear();
    for col in 0..next_col {
        bal_terms.push((col, 1.0));
    }
    ws.lp_ws.constraints.push(LinearConstraint {
        terms: bal_terms,
        sense: Sense::Eq,
        rhs: bal_rhs,
    });

    let append_cut = |key: CutKey,
                      lp: &mut LpProblem,
                      terms_pool: &mut Vec<Vec<(usize, f64)>>,
                      active_cuts: &mut Vec<CutKey>,
                      cut_set: &mut HashSet<CutKey>,
                      otdf_buf: &mut [f64],
                      p_const: &[f64],
                      gen_var_range: &[(usize, usize)],
                      shed_cols: &[Option<usize>]|
     -> Result<bool> {
        if !cut_set.insert(key) {
            return Ok(false);
        }
        let sign = if key.is_upper { 1.0 } else { -1.0 };
        let (sens_row, f_shift_eff, limit_mw): (&[f64], f64, f64) = match key.contingency {
            None => {
                let limit =
                    ctx.normal_limits[key.monitored].ok_or(DcopfError::InvalidParameter {
                        name: "rate_a_mw",
                        detail: format!("branch {} has no finite normal limit", key.monitored),
                    })?;
                (
                    ptdf.matrix.row_slice(key.monitored)?,
                    ptdf.f_shift_mw[key.monitored],
                    limit,
                )
            }
            Some(k) => {
                let lmat = lodf.ok_or(DcopfError::InvalidParameter {
                    name: "lodf",
                    detail: String::from("missing LodfMatrix for N-1 cut"),
                })?;
                let limit =
                    ctx.emergency_limits[key.monitored].ok_or(DcopfError::InvalidParameter {
                        name: "rate_c_mw",
                        detail: format!("branch {} has no finite emergency limit", key.monitored),
                    })?;
                let lodf_lk = lmat.otdf_row_into(ptdf, key.monitored, k, otdf_buf)?;
                let f_sh = ptdf.f_shift_mw[key.monitored] + lodf_lk * ptdf.f_shift_mw[k];
                (&otdf_buf[..n], f_sh, limit)
            }
        };

        let const_flow = f_shift_eff + dot_unrolled4(sens_row, p_const);
        let mut terms = terms_pool
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(g_count));
        terms.clear();
        for (g_idx, &(vs, ve)) in gen_var_range.iter().enumerate() {
            let coeff = sign * sens_row[ctx.gen_bus_idx[g_idx]];
            if coeff.abs() > 1e-15 {
                for col in vs..ve {
                    terms.push((col, coeff));
                }
            }
        }
        if !shed_cols.is_empty() {
            for (i, col_opt) in shed_cols.iter().enumerate() {
                if let Some(col) = *col_opt {
                    let coeff = sign * sens_row[i];
                    if coeff.abs() > 1e-15 {
                        terms.push((col, coeff));
                    }
                }
            }
        }
        lp.constraints.push(LinearConstraint {
            terms,
            sense: Sense::Le,
            rhs: limit_mw - sign * const_flow,
        });
        active_cuts.push(key);
        Ok(true)
    };

    if seed_cuts_from_merit {
        ws.base_viols.sort_by(|a, b| b.0.total_cmp(&a.0));
        for idx in 0..ws.base_viols.len() {
            let key = ws.base_viols[idx].1;
            let _ = append_cut(
                key,
                &mut ws.lp_ws,
                &mut ws.lp_terms_pool,
                &mut ws.active_cuts,
                &mut ws.cut_set,
                &mut ws.otdf_buf,
                &ws.p_const,
                &ws.annual_gen_var_range,
                &ws.annual_shed_cols,
            )?;
        }
        let take_n = ws.n1_viols.len().min(32);
        for idx in 0..take_n {
            let v = ws.n1_viols[idx];
            let key = CutKey {
                monitored: v.monitored_branch,
                contingency: Some(v.outaged_branch),
                is_upper: v.post_flow_mw >= 0.0,
            };
            let _ = append_cut(
                key,
                &mut ws.lp_ws,
                &mut ws.lp_terms_pool,
                &mut ws.active_cuts,
                &mut ws.cut_set,
                &mut ws.otdf_buf,
                &ws.p_const,
                &ws.annual_gen_var_range,
                &ws.annual_shed_cols,
            )?;
        }
    }

    let mut final_obj = f64::NAN;
    let mut solved_once = false;
    let max_rounds = config.max_cut_rounds.max(1);
    for round in 0..max_rounds {
        let outcome = solve_lp_compact_into(
            &ws.lp_ws,
            &config.lp,
            &mut ws.simplex_scratch,
            &mut ws.lp_sol_x,
            &mut ws.lp_sol_duals,
        )?;
        match outcome.status {
            LpStatus::Optimal => {}
            LpStatus::Infeasible => {
                return Err(DcopfError::Infeasible {
                    context: "dcopf::solve_ptdf_based",
                    residual: outcome.residuals.primal_residual,
                });
            }
            LpStatus::Unbounded => {
                return Err(DcopfError::Unbounded {
                    context: "dcopf::solve_ptdf_based",
                });
            }
            LpStatus::IterationLimit | LpStatus::NumericalFailure => {
                return Err(DcopfError::ConvergenceFailure {
                    algorithm: "dcopf_lp",
                    iterations: outcome.iterations,
                    residual: outcome
                        .residuals
                        .primal_residual
                        .max(outcome.residuals.relative_gap),
                });
            }
        }

        ws.p_inj.fill(0.0);
        for (g_idx, dst) in out_dispatch.iter_mut().enumerate().take(g_count) {
            let (vs, ve) = ws.annual_gen_var_range[g_idx];
            let mut pg = NeumaierSum::new();
            pg.add(ws.annual_gen_base[g_idx]);
            for &xv in &ws.lp_sol_x[vs..ve] {
                pg.add(xv);
            }
            let p_val = pg.total();
            *dst = p_val;
            ws.p_inj[ctx.gen_bus_idx[g_idx]] += p_val;
        }
        if !ws.annual_shed_cols.is_empty() {
            for (i, &pd) in demand.iter().enumerate().take(n) {
                let sh = ws.annual_shed_cols[i].map_or(0.0, |c| ws.lp_sol_x[c]);
                ws.load_shed_buf[i] = sh;
                ws.p_inj[i] += sh - pd;
            }
        } else {
            for (pinj, &pd) in ws.p_inj.iter_mut().zip(demand.iter()).take(n) {
                *pinj -= pd;
            }
        }

        if ctx.has_p_shift {
            ptdf.base_case_flows_into(&ws.p_inj, &mut ws.net_buf, &mut ws.flows_buf)?;
        } else {
            ptdf.matrix.matvec_into(&ws.p_inj, &mut ws.flows_buf)?;
            for (f, &fs) in ws.flows_buf.iter_mut().zip(ptdf.f_shift_mw.iter()) {
                *f += fs;
            }
        }

        let mut new_cuts_added = 0usize;
        let mut max_viol = 0.0f64;
        ws.base_viols.clear();
        for (ell, &f) in ws.flows_buf.iter().enumerate() {
            if let Some(lim) = ctx.normal_limits[ell] {
                let excess = f.abs() - lim;
                if excess > max_viol {
                    max_viol = excess;
                }
                if excess > config.violation_tol_mw {
                    ws.base_viols.push((
                        excess,
                        CutKey {
                            monitored: ell,
                            contingency: None,
                            is_upper: f >= 0.0,
                        },
                    ));
                }
            }
        }
        ws.base_viols.sort_by(|a, b| b.0.total_cmp(&a.0));
        for idx in 0..ws.base_viols.len() {
            let key = ws.base_viols[idx].1;
            if append_cut(
                key,
                &mut ws.lp_ws,
                &mut ws.lp_terms_pool,
                &mut ws.active_cuts,
                &mut ws.cut_set,
                &mut ws.otdf_buf,
                &ws.p_const,
                &ws.annual_gen_var_range,
                &ws.annual_shed_cols,
            )? {
                new_cuts_added += 1;
            }
        }

        if !ctx.contingencies.is_empty() {
            if let Some(lmat) = lodf {
                lmat.screen_contingencies_flat_into(
                    &ws.flows_buf,
                    &ctx.emerg_flat,
                    &ctx.contingencies,
                    config.violation_tol_mw,
                    &mut ws.n1_viols,
                )?;
                if let Some(worst) = ws.n1_viols.first() {
                    if worst.violation_mw > max_viol {
                        max_viol = worst.violation_mw;
                    }
                }
                let take_n = ws.n1_viols.len().min(32);
                for idx in 0..take_n {
                    let v = ws.n1_viols[idx];
                    let key = CutKey {
                        monitored: v.monitored_branch,
                        contingency: Some(v.outaged_branch),
                        is_upper: v.post_flow_mw >= 0.0,
                    };
                    if append_cut(
                        key,
                        &mut ws.lp_ws,
                        &mut ws.lp_terms_pool,
                        &mut ws.active_cuts,
                        &mut ws.cut_set,
                        &mut ws.otdf_buf,
                        &ws.p_const,
                        &ws.annual_gen_var_range,
                        &ws.annual_shed_cols,
                    )? {
                        new_cuts_added += 1;
                    }
                }
            }
        }

        final_obj = outcome.objective_value;
        solved_once = true;
        if new_cuts_added == 0 {
            break;
        }
        if round + 1 == max_rounds {
            return Err(DcopfError::ConvergenceFailure {
                algorithm: "lazy_sc_dcopf",
                iterations: round + 1,
                residual: max_viol,
            });
        }
    }

    if !solved_once {
        return Err(DcopfError::ConvergenceFailure {
            algorithm: "lazy_sc_dcopf",
            iterations: max_rounds,
            residual: f64::INFINITY,
        });
    }

    // Extract binding constraints into reusable `ws.binding_buf`.
    let lambda_sys = ws.lp_sol_duals[0];
    ws.binding_buf.clear();
    for (cut_idx, key) in ws.active_cuts.iter().enumerate() {
        let dual_val = ws.lp_sol_duals[cut_idx + 1];
        let mu = (-dual_val).max(0.0);
        let (flow, limit) = match key.contingency {
            None => (
                ws.flows_buf[key.monitored],
                ctx.normal_limits[key.monitored].unwrap_or(f64::INFINITY),
            ),
            Some(k) => {
                let lmat = lodf.ok_or(DcopfError::InvalidParameter {
                    name: "lodf",
                    detail: String::from("missing LodfMatrix"),
                })?;
                let post = ws.flows_buf[key.monitored]
                    + lmat.matrix.get(key.monitored, k)? * ws.flows_buf[k];
                (
                    post,
                    ctx.emergency_limits[key.monitored].unwrap_or(f64::INFINITY),
                )
            }
        };
        if mu > 1e-11 || (flow.abs() >= limit - 1e-6) {
            if let Some(existing) = ws.binding_buf.iter_mut().find(|bc| {
                bc.monitored_branch == key.monitored && bc.contingency_branch == key.contingency
            }) {
                if key.is_upper {
                    existing.mu_pos += mu;
                } else {
                    existing.mu_neg += mu;
                }
            } else {
                ws.binding_buf.push(BindingConstraint {
                    monitored_branch: key.monitored,
                    contingency_branch: key.contingency,
                    flow_mw: flow,
                    limit_mw: limit,
                    mu_pos: if key.is_upper { mu } else { 0.0 },
                    mu_neg: if key.is_upper { 0.0 } else { mu },
                });
            }
        }
    }

    // Compute exact lossless nodal LMPs directly into `out_bus_lmps` (zero heap allocations).
    ws.cong_slack_buf.fill(0.0);
    for bc in &ws.binding_buf {
        if bc.monitored_branch >= l {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "binding.monitored_branch",
                index: bc.monitored_branch,
                len: l,
            });
        }
        let net_mu = bc.mu_pos - bc.mu_neg;
        if net_mu == 0.0 {
            continue;
        }
        match bc.contingency_branch {
            None => {
                let h_row = ptdf.matrix.row_slice(bc.monitored_branch)?;
                crate::linalg::axpy_unrolled4(&mut ws.cong_slack_buf, -net_mu, h_row);
            }
            Some(k) => {
                let lmat = lodf.ok_or(DcopfError::InvalidParameter {
                    name: "lodf",
                    detail: String::from("missing LodfMatrix for N-1 LMP"),
                })?;
                let _ = lmat.otdf_row_into(ptdf, bc.monitored_branch, k, &mut ws.otdf_buf[..n])?;
                crate::linalg::axpy_unrolled4(&mut ws.cong_slack_buf, -net_mu, &ws.otdf_buf[..n]);
            }
        }
    }
    for (dst, &cs) in out_bus_lmps
        .iter_mut()
        .zip(ws.cong_slack_buf.iter())
        .take(n)
    {
        *dst = lambda_sys + cs;
    }

    let system_energy_price = match &config.reference_hub {
        ReferenceHub::SlackBus => out_bus_lmps[ptdf.slack_index],
        ReferenceHub::LoadWeightedHub => {
            let mut total_pd = NeumaierSum::new();
            let mut weighted = NeumaierSum::new();
            for (&pd, &lmp_i) in demand.iter().zip(out_bus_lmps.iter()) {
                let w = pd.max(0.0);
                total_pd.add(w);
                weighted.add(w * lmp_i);
            }
            let tot = total_pd.total();
            if tot > 0.0 {
                weighted.total() / tot
            } else {
                crate::linalg::sum_unrolled4(out_bus_lmps) / (n as f64)
            }
        }
        ReferenceHub::CustomWeights(w) => dot_unrolled4(w, out_bus_lmps),
    };

    let mut lw_num = NeumaierSum::new();
    let mut lw_den = NeumaierSum::new();
    let mut total_load_payment = NeumaierSum::new();
    let mut total_served = NeumaierSum::new();
    for i in 0..n {
        let lmp_i = out_bus_lmps[i];
        let served_pd = demand[i] - ws.load_shed_buf[i];
        if served_pd > 0.0 {
            lw_num.add(lmp_i * served_pd);
            lw_den.add(served_pd);
        }
        total_load_payment.add(lmp_i * served_pd);
        total_served.add(served_pd);
    }
    let load_weighted_lmp = if lw_den.total() > 0.0 {
        lw_num.total() / lw_den.total()
    } else {
        crate::linalg::sum_unrolled4(out_bus_lmps) / (n as f64)
    };
    let mut total_gen_rev = NeumaierSum::new();
    for (&b_idx, &pg) in ctx.gen_bus_idx.iter().zip(out_dispatch.iter()) {
        total_gen_rev.add(out_bus_lmps[b_idx] * pg);
    }
    let load_pay = total_load_payment.total();
    let gen_rev = total_gen_rev.total();

    out_binding.extend_from_slice(&ws.binding_buf);

    Ok(AnnualHourSummary {
        production_cost: final_obj,
        load_payment: load_pay,
        congestion_rent: load_pay - gen_rev,
        energy_served_mw: total_served.total(),
        system_lmp: load_weighted_lmp,
        energy_price: system_energy_price,
    })
}

/// Hot-path single-period SC-DCOPF reusing precomputed [`ScDcOpfContext`] and per-thread
/// [`ScDcOpfWorkspace`] across hours in parallel annual dispatch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_sc_dcopf_with_ctx(
    grid: &PowerGrid,
    ptdf: &PtdfMatrix,
    lodf: Option<&LodfMatrix>,
    ctx: &ScDcOpfContext,
    demand_override_mw: Option<&[f64]>,
    gen_pmax_scale: Option<&[f64]>,
    config: &ScDcOpfConfig,
    ws: &mut ScDcOpfWorkspace,
) -> Result<DcOpfSolution> {
    let n = grid.buses.len();
    let g_count = ctx.active_gen_indices.len();

    let owned_demand: Vec<f64>;
    let demand: &[f64] = match demand_override_mw {
        Some(d) => {
            if d.len() != n {
                return Err(DcopfError::DimensionMismatch {
                    context: "dcopf::solve_sc_dcopf (demand_override_mw)",
                    expected: n,
                    actual: d.len(),
                });
            }
            for &v in d {
                if !v.is_finite() {
                    return Err(DcopfError::NonFiniteValue {
                        context: "dcopf::demand_override_mw",
                        value: v,
                    });
                }
            }
            d
        }
        None => {
            owned_demand = grid.buses.iter().map(|b| b.pd_mw).collect();
            &owned_demand
        }
    };

    if let Some(scales) = gen_pmax_scale {
        if scales.len() != g_count {
            return Err(DcopfError::DimensionMismatch {
                context: "dcopf::solve_sc_dcopf (gen_pmax_scale)",
                expected: g_count,
                actual: scales.len(),
            });
        }
    }

    match config.formulation {
        DcOpfFormulation::AngleBased => {
            let active_gens: Vec<&Generator> = ctx
                .active_gen_indices
                .iter()
                .map(|&idx| &grid.generators[idx])
                .collect();
            solve_angle_based(
                grid,
                ptdf,
                lodf,
                &ctx.bus_map,
                &active_gens,
                demand,
                gen_pmax_scale,
                &ctx.normal_limits,
                &ctx.emergency_limits,
                &ctx.emerg_flat,
                &ctx.contingencies,
                config,
                ws,
            )
        }
        DcOpfFormulation::PtdfBased => {
            solve_ptdf_based(grid, ptdf, lodf, ctx, demand, gen_pmax_scale, config, ws)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_ptdf_based(
    grid: &PowerGrid,
    ptdf: &PtdfMatrix,
    lodf: Option<&LodfMatrix>,
    ctx: &ScDcOpfContext,
    demand: &[f64],
    gen_pmax_scale: Option<&[f64]>,
    config: &ScDcOpfConfig,
    ws: &mut ScDcOpfWorkspace,
) -> Result<DcOpfSolution> {
    let n = grid.buses.len();
    let l = ptdf.matrix.nrows();
    let g_count = ctx.active_gen_indices.len();

    // Expand generator block variables and optional load-shedding variables.
    let mut next_col = 0usize;
    let mut gen_blocks = Vec::with_capacity(g_count);
    let mut objective = Vec::with_capacity(g_count * 2);
    let mut bounds = Vec::with_capacity(g_count * 2);
    let mut obj_offset = NeumaierSum::new();
    ws.p_const.fill(0.0);
    let mut fixed_gen_total = NeumaierSum::new();

    for (g_idx, &orig_g_idx) in ctx.active_gen_indices.iter().enumerate() {
        let gen = &grid.generators[orig_g_idx];
        let scale = gen_pmax_scale.map_or(1.0, |s| s[g_idx]);
        let b_idx = ctx.gen_bus_idx[g_idx];
        let blk =
            expand_generator_blocks(gen, b_idx, scale, config.quadratic_segments, &mut next_col)?;
        obj_offset.add(blk.cost_offset);
        ws.p_const[b_idx] += blk.base_mw;
        fixed_gen_total.add(blk.base_mw);
        for &(_, bnd, mc) in &blk.vars {
            bounds.push(bnd);
            objective.push(mc);
        }
        gen_blocks.push(blk);
    }

    let shed_cols: Vec<Option<usize>> = if let Some(voll) = config.load_shed_voll {
        if !voll.is_finite() || voll < 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "load_shed_voll",
                detail: format!("VoLL must be finite and >= 0, got {voll}"),
            });
        }
        let mut cols = Vec::with_capacity(n);
        for &pd in demand {
            if pd > 0.0 {
                let col = next_col;
                next_col += 1;
                bounds.push(VarBound::boxed(0.0, pd));
                objective.push(voll);
                cols.push(Some(col));
            } else {
                cols.push(None);
            }
        }
        cols
    } else {
        vec![None; n]
    };

    // Row 0: global active power balance sum_g p_g + sum_i s_i = sum_i p_{d,i}.
    let mut total_demand = NeumaierSum::new();
    for (i, &pd) in demand.iter().enumerate() {
        total_demand.add(pd);
        ws.p_const[i] -= pd + ptdf.p_shift_mw[i];
    }
    let mut bal_terms = Vec::with_capacity(next_col);
    for blk in &gen_blocks {
        for &(col, _, _) in &blk.vars {
            bal_terms.push((col, 1.0));
        }
    }
    for col_opt in &shed_cols {
        if let Some(col) = *col_opt {
            bal_terms.push((col, 1.0));
        }
    }

    let mut lp = LpProblem {
        objective,
        objective_offset: obj_offset.total(),
        bounds,
        constraints: vec![LinearConstraint {
            terms: bal_terms,
            sense: Sense::Eq,
            rhs: total_demand.total() - fixed_gen_total.total(),
        }],
    };

    let mut active_cuts: Vec<CutKey> = Vec::new();
    let mut cut_set: HashSet<CutKey> = HashSet::new();
    let mut total_lp_iterations = 0usize;
    let mut cut_rounds = 0usize;

    let append_cut = |key: CutKey,
                      lp: &mut LpProblem,
                      active_cuts: &mut Vec<CutKey>,
                      cut_set: &mut HashSet<CutKey>,
                      otdf_buf: &mut [f64],
                      p_const: &[f64]|
     -> Result<bool> {
        if !cut_set.insert(key) {
            return Ok(false);
        }
        let sign = if key.is_upper { 1.0 } else { -1.0 };
        let (sens_row, f_shift_eff, limit_mw): (&[f64], f64, f64) = match key.contingency {
            None => {
                let limit =
                    ctx.normal_limits[key.monitored].ok_or(DcopfError::InvalidParameter {
                        name: "rate_a_mw",
                        detail: format!("branch {} has no finite normal limit", key.monitored),
                    })?;
                (
                    ptdf.matrix.row_slice(key.monitored)?,
                    ptdf.f_shift_mw[key.monitored],
                    limit,
                )
            }
            Some(k) => {
                let lmat = lodf.ok_or(DcopfError::InvalidParameter {
                    name: "lodf",
                    detail: String::from("missing LodfMatrix for N-1 cut"),
                })?;
                let limit =
                    ctx.emergency_limits[key.monitored].ok_or(DcopfError::InvalidParameter {
                        name: "rate_c_mw",
                        detail: format!("branch {} has no finite emergency limit", key.monitored),
                    })?;
                let lodf_lk = lmat.otdf_row_into(ptdf, key.monitored, k, otdf_buf)?;
                let f_sh = ptdf.f_shift_mw[key.monitored] + lodf_lk * ptdf.f_shift_mw[k];
                (&otdf_buf[..n], f_sh, limit)
            }
        };

        let const_flow = f_shift_eff + dot_unrolled4(sens_row, p_const);

        let mut terms = Vec::with_capacity(g_count);
        for blk in &gen_blocks {
            let coeff = sign * sens_row[blk.bus_idx];
            if coeff.abs() > 1e-15 {
                for &(col, _, _) in &blk.vars {
                    terms.push((col, coeff));
                }
            }
        }
        for (i, col_opt) in shed_cols.iter().enumerate() {
            if let Some(col) = *col_opt {
                let coeff = sign * sens_row[i];
                if coeff.abs() > 1e-15 {
                    terms.push((col, coeff));
                }
            }
        }

        let rhs = limit_mw - sign * const_flow;
        lp.constraints.push(LinearConstraint {
            terms,
            sense: Sense::Le,
            rhs,
        });
        active_cuts.push(key);
        Ok(true)
    };

    let mut final_lp_sol = None;
    let mut final_dispatch = vec![0.0; g_count];
    let mut final_load_shed = vec![0.0; n];
    let mut final_flows = vec![0.0; l];
    let mut max_base_viol = 0.0f64;
    let mut max_n1_viol = 0.0f64;

    // Exact analytic Round-0 merit-order fast path for LpMethod::Auto.
    let mut analytic_solution: Option<(f64, f64)> = None;
    if config.lp.method == LpMethod::Auto {
        let bal_rhs = lp.constraints[0].rhs;
        if let Some((lambda_sys, raw_cx)) = try_analytic_merit_order(
            &lp.objective,
            &lp.bounds,
            bal_rhs,
            &mut ws.merit_order,
            &mut ws.cached_merit_obj,
            &mut ws.merit_x,
        ) {
            ws.p_inj.fill(0.0);
            for (g_idx, blk) in gen_blocks.iter().enumerate() {
                let mut pg = NeumaierSum::new();
                pg.add(blk.base_mw);
                for &(col, _, _) in &blk.vars {
                    pg.add(ws.merit_x[col]);
                }
                let p_val = pg.total();
                final_dispatch[g_idx] = p_val;
                ws.p_inj[blk.bus_idx] += p_val;
            }
            for i in 0..n {
                let sh = shed_cols[i].map_or(0.0, |c| ws.merit_x[c]);
                final_load_shed[i] = sh;
                ws.p_inj[i] += sh - demand[i];
            }

            ptdf.base_case_flows_into(&ws.p_inj, &mut ws.net_buf, &mut final_flows)?;

            max_base_viol = 0.0;
            ws.base_viols.clear();
            for (ell, &f) in final_flows.iter().enumerate() {
                if let Some(lim) = ctx.normal_limits[ell] {
                    let excess = f.abs() - lim;
                    if excess > max_base_viol {
                        max_base_viol = excess;
                    }
                    if excess > config.violation_tol_mw {
                        ws.base_viols.push((
                            excess,
                            CutKey {
                                monitored: ell,
                                contingency: None,
                                is_upper: f >= 0.0,
                            },
                        ));
                    }
                }
            }
            max_n1_viol = 0.0;
            ws.n1_viols.clear();
            if !ctx.contingencies.is_empty() {
                if let Some(lmat) = lodf {
                    lmat.screen_contingencies_flat_into(
                        &final_flows,
                        &ctx.emerg_flat,
                        &ctx.contingencies,
                        config.violation_tol_mw,
                        &mut ws.n1_viols,
                    )?;
                    if let Some(worst) = ws.n1_viols.first() {
                        max_n1_viol = worst.violation_mw;
                    }
                }
            }

            if ws.base_viols.is_empty() && ws.n1_viols.is_empty() {
                cut_rounds = 1;
                analytic_solution = Some((lambda_sys, lp.objective_offset + raw_cx));
            } else {
                // Seed Round-0 discovered cuts directly into LP, skipping the Round-0 LP solve.
                ws.base_viols.sort_by(|a, b| b.0.total_cmp(&a.0));
                for idx in 0..ws.base_viols.len() {
                    let key = ws.base_viols[idx].1;
                    let _ = append_cut(
                        key,
                        &mut lp,
                        &mut active_cuts,
                        &mut cut_set,
                        &mut ws.otdf_buf,
                        &ws.p_const,
                    )?;
                }
                let take_n = ws.n1_viols.len().min(32);
                for idx in 0..take_n {
                    let v = ws.n1_viols[idx];
                    let key = CutKey {
                        monitored: v.monitored_branch,
                        contingency: Some(v.outaged_branch),
                        is_upper: v.post_flow_mw >= 0.0,
                    };
                    let _ = append_cut(
                        key,
                        &mut lp,
                        &mut active_cuts,
                        &mut cut_set,
                        &mut ws.otdf_buf,
                        &ws.p_const,
                    )?;
                }
            }
        }
    }

    if let Some((lambda_sys, total_cost)) = analytic_solution {
        let binding_constraints: Vec<BindingConstraint> = Vec::new();
        let lmp_input = LmpInput {
            grid,
            ptdf,
            lodf,
            lambda_sys,
            binding: &binding_constraints,
            dispatch_mw: &final_dispatch,
            total_cost,
            hub: config.reference_hub.clone(),
            loss_model: config.loss_model,
        };
        let lmp = decompose_lmp_precomputed(
            &lmp_input,
            &ctx.gen_bus_idx,
            demand,
            &final_load_shed,
            None,
            &mut ws.otdf_buf,
        )?;
        let bus_angles_rad = ctx.recover_angles_into(ptdf, &final_flows, ws);
        let mut sum_gen = NeumaierSum::new();
        for &p in &final_dispatch {
            sum_gen.add(p);
        }
        let mut sum_shed = NeumaierSum::new();
        for &s in &final_load_shed {
            sum_shed.add(s);
        }
        let power_balance_error_mw =
            (sum_gen.total() + sum_shed.total() - total_demand.total()).abs();
        let audit = KktAudit {
            power_balance_error_mw,
            max_base_flow_violation_mw: max_base_viol.max(0.0),
            max_n1_flow_violation_mw: max_n1_viol.max(0.0),
            lp_residuals: LpResiduals {
                primal_residual: power_balance_error_mw,
                bound_residual: 0.0,
                dual_residual: 0.0,
                relative_gap: 0.0,
            },
            merchandising_surplus_error: lmp.settlement.settlement_identity_error,
        };
        return Ok(DcOpfSolution {
            dispatch_mw: final_dispatch,
            load_shed_mw: final_load_shed,
            bus_angles_rad,
            branch_flows_mw: final_flows,
            total_cost,
            lmp,
            binding_constraints,
            cut_rounds,
            total_lp_iterations,
            lp_method_used: LpMethod::RevisedSimplex,
            audit,
        });
    }

    for round in 0..config.max_cut_rounds.max(1) {
        cut_rounds = round + 1;
        let sol = solve_lp_with_scratch(&lp, &config.lp, &mut ws.simplex_scratch)?;
        total_lp_iterations += sol.iterations;

        match sol.status {
            LpStatus::Optimal => {}
            LpStatus::Infeasible => {
                return Err(DcopfError::Infeasible {
                    context: "dcopf::solve_ptdf_based",
                    residual: sol.residuals.primal_residual,
                });
            }
            LpStatus::Unbounded => {
                return Err(DcopfError::Unbounded {
                    context: "dcopf::solve_ptdf_based",
                });
            }
            LpStatus::IterationLimit | LpStatus::NumericalFailure => {
                return Err(DcopfError::ConvergenceFailure {
                    algorithm: "dcopf_lp",
                    iterations: sol.iterations,
                    residual: sol
                        .residuals
                        .primal_residual
                        .max(sol.residuals.relative_gap),
                });
            }
        }

        // Extract generator dispatch and net nodal injection (zero inner allocation).
        ws.p_inj.fill(0.0);
        for (g_idx, blk) in gen_blocks.iter().enumerate() {
            let mut pg = NeumaierSum::new();
            pg.add(blk.base_mw);
            for &(col, _, _) in &blk.vars {
                pg.add(sol.x[col]);
            }
            let p_val = pg.total();
            final_dispatch[g_idx] = p_val;
            ws.p_inj[blk.bus_idx] += p_val;
        }
        for i in 0..n {
            let sh = shed_cols[i].map_or(0.0, |c| sol.x[c]);
            final_load_shed[i] = sh;
            ws.p_inj[i] += sh - demand[i];
        }

        ptdf.base_case_flows_into(&ws.p_inj, &mut ws.net_buf, &mut final_flows)?;

        // Screen base-case thermal limits.
        let mut new_cuts_added = 0usize;
        max_base_viol = 0.0;
        ws.base_viols.clear();
        for (ell, &f) in final_flows.iter().enumerate() {
            if let Some(lim) = ctx.normal_limits[ell] {
                let excess = f.abs() - lim;
                if excess > max_base_viol {
                    max_base_viol = excess;
                }
                if excess > config.violation_tol_mw {
                    ws.base_viols.push((
                        excess,
                        CutKey {
                            monitored: ell,
                            contingency: None,
                            is_upper: f >= 0.0,
                        },
                    ));
                }
            }
        }
        ws.base_viols.sort_by(|a, b| b.0.total_cmp(&a.0));
        for idx in 0..ws.base_viols.len() {
            let key = ws.base_viols[idx].1;
            if append_cut(
                key,
                &mut lp,
                &mut active_cuts,
                &mut cut_set,
                &mut ws.otdf_buf,
                &ws.p_const,
            )? {
                new_cuts_added += 1;
            }
        }

        // Screen N-1 contingencies (zero-allocation flat screening).
        max_n1_viol = 0.0;
        if !ctx.contingencies.is_empty() {
            if let Some(lmat) = lodf {
                lmat.screen_contingencies_flat_into(
                    &final_flows,
                    &ctx.emerg_flat,
                    &ctx.contingencies,
                    config.violation_tol_mw,
                    &mut ws.n1_viols,
                )?;
                if let Some(worst) = ws.n1_viols.first() {
                    max_n1_viol = worst.violation_mw;
                }
                let take_n = ws.n1_viols.len().min(32);
                for idx in 0..take_n {
                    let v = ws.n1_viols[idx];
                    let key = CutKey {
                        monitored: v.monitored_branch,
                        contingency: Some(v.outaged_branch),
                        is_upper: v.post_flow_mw >= 0.0,
                    };
                    if append_cut(
                        key,
                        &mut lp,
                        &mut active_cuts,
                        &mut cut_set,
                        &mut ws.otdf_buf,
                        &ws.p_const,
                    )? {
                        new_cuts_added += 1;
                    }
                }
            }
        }

        final_lp_sol = Some(sol);
        if new_cuts_added == 0 {
            break;
        }
        if round + 1 == config.max_cut_rounds.max(1) {
            return Err(DcopfError::ConvergenceFailure {
                algorithm: "lazy_sc_dcopf",
                iterations: cut_rounds,
                residual: max_base_viol.max(max_n1_viol),
            });
        }
    }

    let sol = final_lp_sol.ok_or(DcopfError::ConvergenceFailure {
        algorithm: "lazy_sc_dcopf",
        iterations: cut_rounds,
        residual: f64::INFINITY,
    })?;

    // Extract binding constraints and exact shadow prices (for Le row: mu = -dual >= 0).
    let lambda_sys = sol.duals[0];
    let mut binding_constraints: Vec<BindingConstraint> = Vec::new();
    for (cut_idx, key) in active_cuts.iter().enumerate() {
        let dual_val = sol.duals[cut_idx + 1];
        let mu = (-dual_val).max(0.0);
        let (flow, limit) = match key.contingency {
            None => (
                final_flows[key.monitored],
                ctx.normal_limits[key.monitored].unwrap_or(f64::INFINITY),
            ),
            Some(k) => {
                let lmat = lodf.ok_or(DcopfError::InvalidParameter {
                    name: "lodf",
                    detail: String::from("missing LodfMatrix"),
                })?;
                let post = final_flows[key.monitored]
                    + lmat.matrix.get(key.monitored, k)? * final_flows[k];
                (
                    post,
                    ctx.emergency_limits[key.monitored].unwrap_or(f64::INFINITY),
                )
            }
        };
        if mu > 1e-11 || (flow.abs() >= limit - 1e-6) {
            if let Some(existing) = binding_constraints.iter_mut().find(|bc| {
                bc.monitored_branch == key.monitored && bc.contingency_branch == key.contingency
            }) {
                if key.is_upper {
                    existing.mu_pos += mu;
                } else {
                    existing.mu_neg += mu;
                }
            } else {
                binding_constraints.push(BindingConstraint {
                    monitored_branch: key.monitored,
                    contingency_branch: key.contingency,
                    flow_mw: flow,
                    limit_mw: limit,
                    mu_pos: if key.is_upper { mu } else { 0.0 },
                    mu_neg: if key.is_upper { 0.0 } else { mu },
                });
            }
        }
    }

    let lmp_input = LmpInput {
        grid,
        ptdf,
        lodf,
        lambda_sys,
        binding: &binding_constraints,
        dispatch_mw: &final_dispatch,
        total_cost: sol.objective_value,
        hub: config.reference_hub.clone(),
        loss_model: config.loss_model,
    };
    let lmp = decompose_lmp_precomputed(
        &lmp_input,
        &ctx.gen_bus_idx,
        demand,
        &final_load_shed,
        None,
        &mut ws.otdf_buf,
    )?;

    let bus_angles_rad = ctx.recover_angles_into(ptdf, &final_flows, ws);

    let mut sum_gen = NeumaierSum::new();
    for &p in &final_dispatch {
        sum_gen.add(p);
    }
    let mut sum_shed = NeumaierSum::new();
    for &s in &final_load_shed {
        sum_shed.add(s);
    }
    let power_balance_error_mw = (sum_gen.total() + sum_shed.total() - total_demand.total()).abs();

    let audit = KktAudit {
        power_balance_error_mw,
        max_base_flow_violation_mw: max_base_viol.max(0.0),
        max_n1_flow_violation_mw: max_n1_viol.max(0.0),
        lp_residuals: sol.residuals,
        merchandising_surplus_error: lmp.settlement.settlement_identity_error,
    };

    Ok(DcOpfSolution {
        dispatch_mw: final_dispatch,
        load_shed_mw: final_load_shed,
        bus_angles_rad,
        branch_flows_mw: final_flows,
        total_cost: sol.objective_value,
        lmp,
        binding_constraints,
        cut_rounds,
        total_lp_iterations,
        lp_method_used: sol.method_used,
        audit,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_angle_based(
    grid: &PowerGrid,
    ptdf: &PtdfMatrix,
    lodf: Option<&LodfMatrix>,
    bus_map: &std::collections::HashMap<usize, usize>,
    active_gens: &[&Generator],
    demand: &[f64],
    gen_pmax_scale: Option<&[f64]>,
    normal_limits: &[Option<f64>],
    emergency_limits: &[Option<f64>],
    emerg_flat: &[f64],
    contingencies: &[usize],
    config: &ScDcOpfConfig,
    ws: &mut ScDcOpfWorkspace,
) -> Result<DcOpfSolution> {
    let model = SusceptanceModel::build(grid, &config.ptdf.susceptance)?;
    let n = grid.buses.len();
    let l = model.num_branches;
    let g_count = active_gens.len();

    let mut next_col = 0usize;
    let mut gen_blocks = Vec::with_capacity(g_count);
    let mut objective = Vec::new();
    let mut bounds = Vec::new();
    let mut obj_offset = NeumaierSum::new();
    let mut fixed_gen_inj = vec![0.0; n];

    for (g_idx, gen) in active_gens.iter().enumerate() {
        let scale = gen_pmax_scale.map_or(1.0, |s| s[g_idx]);
        let b_idx = bus_map[&gen.bus_id];
        let blk =
            expand_generator_blocks(gen, b_idx, scale, config.quadratic_segments, &mut next_col)?;
        obj_offset.add(blk.cost_offset);
        fixed_gen_inj[b_idx] += blk.base_mw;
        for &(_, bnd, mc) in &blk.vars {
            bounds.push(bnd);
            objective.push(mc);
        }
        gen_blocks.push(blk);
    }

    // Angle variables theta_0 .. theta_{N-1}, with slack theta_r fixed to 0.0.
    let theta_col_start = next_col;
    for i in 0..n {
        if i == model.slack_index {
            bounds.push(VarBound::fixed(0.0));
        } else {
            bounds.push(VarBound::free());
        }
        objective.push(0.0);
        next_col += 1;
    }

    // Optional load shedding variables.
    let shed_cols: Vec<Option<usize>> = if let Some(voll) = config.load_shed_voll {
        if !voll.is_finite() || voll < 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "load_shed_voll",
                detail: format!("VoLL must be finite and >= 0, got {voll}"),
            });
        }
        let mut cols = Vec::with_capacity(n);
        for &pd in demand {
            if pd > 0.0 {
                let col = next_col;
                next_col += 1;
                bounds.push(VarBound::boxed(0.0, pd));
                objective.push(voll);
                cols.push(Some(col));
            } else {
                cols.push(None);
            }
        }
        cols
    } else {
        vec![None; n]
    };

    // Rows 0..N: nodal power balance:
    //   sum_{g at i} p_g + s_i - sum_j (B_bus)_{i,j} theta_j = p_{d,i} + p_{shift,i} - fixed_gen_inj[i]
    // Dual y_i equals exact LMP_i!
    let b_bus_csr = model.b_bus.to_csr()?;
    let mut gen_vars_at_bus: Vec<Vec<usize>> = vec![Vec::new(); n];
    for blk in &gen_blocks {
        for &(col, _, _) in &blk.vars {
            gen_vars_at_bus[blk.bus_idx].push(col);
        }
    }

    let mut constraints = Vec::with_capacity(n + 2 * l);
    for i in 0..n {
        let mut terms = Vec::new();
        for &col in &gen_vars_at_bus[i] {
            terms.push((col, 1.0));
        }
        if let Some(col) = shed_cols[i] {
            terms.push((col, 1.0));
        }
        for p in b_bus_csr.row_ptr[i]..b_bus_csr.row_ptr[i + 1] {
            let j = b_bus_csr.col_idx[p];
            let val = b_bus_csr.values[p];
            terms.push((theta_col_start + j, -val));
        }
        constraints.push(LinearConstraint {
            terms,
            sense: Sense::Eq,
            rhs: demand[i] + model.p_shift_mw[i] - fixed_gen_inj[i],
        });
    }

    // Base-case thermal flow rows in angle space: B_f * theta <= F_max - f_shift, -B_f * theta <= F_max + f_shift.
    let mut base_row_meta: Vec<(usize, bool, usize)> = Vec::new(); // (branch, is_upper, row_idx)
    for (ell, lim_opt) in normal_limits.iter().enumerate() {
        let Some(lim) = *lim_opt else {
            continue;
        };
        let (u, v) = model.branch_endpoints[ell];
        let b_mw = model.branch_susceptance_mw_per_rad[ell];
        let f_sh = model.f_shift_mw[ell];

        let r_up = constraints.len();
        constraints.push(LinearConstraint {
            terms: vec![(theta_col_start + u, b_mw), (theta_col_start + v, -b_mw)],
            sense: Sense::Le,
            rhs: lim - f_sh,
        });
        base_row_meta.push((ell, true, r_up));

        let r_dn = constraints.len();
        constraints.push(LinearConstraint {
            terms: vec![(theta_col_start + u, -b_mw), (theta_col_start + v, b_mw)],
            sense: Sense::Le,
            rhs: lim + f_sh,
        });
        base_row_meta.push((ell, false, r_dn));
    }

    // Optional lazy N-1 OTDF cuts expressed via generator variables p_g (if N-1 requested in AngleBased mode).
    let mut p_const = vec![0.0; n];
    for i in 0..n {
        p_const[i] = fixed_gen_inj[i] - demand[i] - ptdf.p_shift_mw[i];
    }
    let mut n1_row_meta: Vec<(CutKey, usize)> = Vec::new();
    let mut n1_cut_set: HashSet<CutKey> = HashSet::new();

    let mut total_lp_iterations = 0usize;
    let mut cut_rounds = 0usize;
    let mut final_lp_sol = None;
    let mut final_dispatch = vec![0.0; g_count];
    let mut final_load_shed = vec![0.0; n];
    let mut final_angles = vec![0.0; n];
    let mut final_flows = vec![0.0; l];
    let mut max_base_viol = 0.0f64;
    let mut max_n1_viol = 0.0f64;

    let mut lp = LpProblem {
        objective,
        objective_offset: obj_offset.total(),
        bounds,
        constraints,
    };

    for round in 0..config.max_cut_rounds.max(1) {
        cut_rounds = round + 1;
        let sol = solve_lp_with_scratch(&lp, &config.lp, &mut ws.simplex_scratch)?;
        total_lp_iterations += sol.iterations;

        match sol.status {
            LpStatus::Optimal => {}
            LpStatus::Infeasible => {
                return Err(DcopfError::Infeasible {
                    context: "dcopf::solve_angle_based",
                    residual: sol.residuals.primal_residual,
                });
            }
            LpStatus::Unbounded => {
                return Err(DcopfError::Unbounded {
                    context: "dcopf::solve_angle_based",
                });
            }
            LpStatus::IterationLimit | LpStatus::NumericalFailure => {
                return Err(DcopfError::ConvergenceFailure {
                    algorithm: "dcopf_angle_lp",
                    iterations: sol.iterations,
                    residual: sol
                        .residuals
                        .primal_residual
                        .max(sol.residuals.relative_gap),
                });
            }
        }

        for (g_idx, blk) in gen_blocks.iter().enumerate() {
            let mut pg = NeumaierSum::new();
            pg.add(blk.base_mw);
            for &(col, _, _) in &blk.vars {
                pg.add(sol.x[col]);
            }
            final_dispatch[g_idx] = pg.total();
        }
        for i in 0..n {
            final_angles[i] = sol.x[theta_col_start + i];
            final_load_shed[i] = shed_cols[i].map_or(0.0, |c| sol.x[c]);
        }

        model.b_f.matvec_into(&final_angles, &mut final_flows)?;
        for (f, &fs) in final_flows.iter_mut().zip(model.f_shift_mw.iter()) {
            *f += fs;
        }

        max_base_viol = 0.0;
        for ell in 0..l {
            if let Some(lim) = normal_limits[ell] {
                let excess = final_flows[ell].abs() - lim;
                if excess > max_base_viol {
                    max_base_viol = excess;
                }
            }
        }

        max_n1_viol = 0.0;
        let mut new_cuts = 0usize;
        if !contingencies.is_empty() {
            if let Some(lmat) = lodf {
                lmat.screen_contingencies_flat_into(
                    &final_flows,
                    emerg_flat,
                    contingencies,
                    config.violation_tol_mw,
                    &mut ws.n1_viols,
                )?;
                if let Some(worst) = ws.n1_viols.first() {
                    max_n1_viol = worst.violation_mw;
                }
                let take_n = ws.n1_viols.len().min(32);
                for idx in 0..take_n {
                    let v = ws.n1_viols[idx];
                    let key = CutKey {
                        monitored: v.monitored_branch,
                        contingency: Some(v.outaged_branch),
                        is_upper: v.post_flow_mw >= 0.0,
                    };
                    if n1_cut_set.insert(key) {
                        let sign = if key.is_upper { 1.0 } else { -1.0 };
                        let lodf_lk = lmat.otdf_row_into(
                            ptdf,
                            v.monitored_branch,
                            v.outaged_branch,
                            &mut ws.otdf_buf,
                        )?;
                        let f_sh = ptdf.f_shift_mw[v.monitored_branch]
                            + lodf_lk * ptdf.f_shift_mw[v.outaged_branch];
                        let cflow = f_sh + dot_unrolled4(&ws.otdf_buf, &p_const);
                        let mut terms = Vec::with_capacity(g_count);
                        for blk in &gen_blocks {
                            let coeff = sign * ws.otdf_buf[blk.bus_idx];
                            if coeff.abs() > 1e-15 {
                                for &(col, _, _) in &blk.vars {
                                    terms.push((col, coeff));
                                }
                            }
                        }
                        for (i, col_opt) in shed_cols.iter().enumerate() {
                            if let Some(col) = *col_opt {
                                let coeff = sign * ws.otdf_buf[i];
                                if coeff.abs() > 1e-15 {
                                    terms.push((col, coeff));
                                }
                            }
                        }
                        let r_idx = lp.constraints.len();
                        lp.constraints.push(LinearConstraint {
                            terms,
                            sense: Sense::Le,
                            rhs: v.limit_mw - sign * cflow,
                        });
                        n1_row_meta.push((key, r_idx));
                        new_cuts += 1;
                    }
                }
            }
        }

        final_lp_sol = Some(sol);
        if new_cuts == 0 {
            break;
        }
        if round + 1 == config.max_cut_rounds.max(1) {
            return Err(DcopfError::ConvergenceFailure {
                algorithm: "lazy_sc_dcopf_angle",
                iterations: cut_rounds,
                residual: max_base_viol.max(max_n1_viol),
            });
        }
    }

    let sol = final_lp_sol.ok_or(DcopfError::ConvergenceFailure {
        algorithm: "dcopf_angle_lp",
        iterations: cut_rounds,
        residual: f64::INFINITY,
    })?;

    // Slack bus dual = system energy price at slack bus!
    let lambda_sys = sol.duals[model.slack_index];
    let mut binding_constraints: Vec<BindingConstraint> = Vec::new();

    for &(ell, is_upper, row_idx) in &base_row_meta {
        let mu = (-sol.duals[row_idx]).max(0.0);
        let lim = normal_limits[ell].unwrap_or(f64::INFINITY);
        if mu > 1e-11 || final_flows[ell].abs() >= lim - 1e-6 {
            if let Some(existing) = binding_constraints
                .iter_mut()
                .find(|bc| bc.monitored_branch == ell && bc.contingency_branch.is_none())
            {
                if is_upper {
                    existing.mu_pos += mu;
                } else {
                    existing.mu_neg += mu;
                }
            } else {
                binding_constraints.push(BindingConstraint {
                    monitored_branch: ell,
                    contingency_branch: None,
                    flow_mw: final_flows[ell],
                    limit_mw: lim,
                    mu_pos: if is_upper { mu } else { 0.0 },
                    mu_neg: if is_upper { 0.0 } else { mu },
                });
            }
        }
    }

    for &(key, row_idx) in &n1_row_meta {
        let mu = (-sol.duals[row_idx]).max(0.0);
        let Some(k) = key.contingency else {
            continue;
        };
        let lmat = lodf.ok_or(DcopfError::InvalidParameter {
            name: "lodf",
            detail: String::from("missing LodfMatrix"),
        })?;
        let post = final_flows[key.monitored] + lmat.matrix.get(key.monitored, k)? * final_flows[k];
        let lim = emergency_limits[key.monitored].unwrap_or(f64::INFINITY);
        if mu > 1e-11 || post.abs() >= lim - 1e-6 {
            if let Some(existing) = binding_constraints
                .iter_mut()
                .find(|bc| bc.monitored_branch == key.monitored && bc.contingency_branch == Some(k))
            {
                if key.is_upper {
                    existing.mu_pos += mu;
                } else {
                    existing.mu_neg += mu;
                }
            } else {
                binding_constraints.push(BindingConstraint {
                    monitored_branch: key.monitored,
                    contingency_branch: Some(k),
                    flow_mw: post,
                    limit_mw: lim,
                    mu_pos: if key.is_upper { mu } else { 0.0 },
                    mu_neg: if key.is_upper { 0.0 } else { mu },
                });
            }
        }
    }

    let lmp_input = LmpInput {
        grid,
        ptdf,
        lodf,
        lambda_sys,
        binding: &binding_constraints,
        dispatch_mw: &final_dispatch,
        total_cost: sol.objective_value,
        hub: config.reference_hub.clone(),
        loss_model: config.loss_model,
    };
    let lmp = decompose_lmp_full(&lmp_input, demand, &final_load_shed, None)?;

    let mut total_demand = NeumaierSum::new();
    for &pd in demand {
        total_demand.add(pd);
    }
    let mut sum_gen = NeumaierSum::new();
    for &p in &final_dispatch {
        sum_gen.add(p);
    }
    let mut sum_shed = NeumaierSum::new();
    for &s in &final_load_shed {
        sum_shed.add(s);
    }

    let audit = KktAudit {
        power_balance_error_mw: (sum_gen.total() + sum_shed.total() - total_demand.total()).abs(),
        max_base_flow_violation_mw: max_base_viol.max(0.0),
        max_n1_flow_violation_mw: max_n1_viol.max(0.0),
        lp_residuals: sol.residuals,
        merchandising_surplus_error: lmp.settlement.settlement_identity_error,
    };

    Ok(DcOpfSolution {
        dispatch_mw: final_dispatch,
        load_shed_mw: final_load_shed,
        bus_angles_rad: final_angles,
        branch_flows_mw: final_flows,
        total_cost: sol.objective_value,
        lmp,
        binding_constraints,
        cut_rounds,
        total_lp_iterations,
        lp_method_used: sol.method_used,
        audit,
    })
}

/// Solves a ramp- and storage-coupled multi-period Security-Constrained DC-OPF.
pub fn solve_multi_period(
    problem: &MultiPeriodProblem,
    config: &MultiPeriodConfig,
) -> Result<MultiPeriodSolution> {
    let ptdf = PtdfMatrix::compute(&problem.grid, &config.base.ptdf)?;
    let lodf = if config.base.contingencies != ContingencySpec::None {
        Some(LodfMatrix::compute(&ptdf, &config.base.lodf)?)
    } else {
        None
    };
    solve_multi_period_precomputed(problem, &ptdf, lodf.as_ref(), None, config)
}

/// Solves a ramp- and storage-coupled multi-period SC-DCOPF reusing precomputed PTDF/LODF
/// matrices and supporting an optional initial storage state-of-charge handover vector
/// (used by rolling-horizon annual dispatch blocks).
pub(crate) fn solve_multi_period_precomputed(
    problem: &MultiPeriodProblem,
    ptdf: &PtdfMatrix,
    lodf: Option<&LodfMatrix>,
    initial_soc_override: Option<&[f64]>,
    config: &MultiPeriodConfig,
) -> Result<MultiPeriodSolution> {
    let t_len = problem.demand_mw.len();
    if t_len == 0 {
        return Err(DcopfError::InvalidParameter {
            name: "demand_mw",
            detail: String::from("multi-period problem must have at least 1 time period"),
        });
    }
    if !config.dt_hours.is_finite() || config.dt_hours <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "dt_hours",
            detail: format!("dt_hours must be finite and > 0, got {}", config.dt_hours),
        });
    }
    if let Some(voll) = config.base.load_shed_voll {
        if !voll.is_finite() || voll < 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "load_shed_voll",
                detail: format!("VoLL must be finite and >= 0, got {voll}"),
            });
        }
    }

    let grid = &problem.grid;
    let n = grid.buses.len();
    let l = ptdf.matrix.nrows();
    let bus_map = grid.bus_index_map()?;
    let active_gens: Vec<&Generator> = grid.generators.iter().filter(|g| g.in_service).collect();
    let g_count = active_gens.len();
    let s_count = if config.enforce_storage {
        grid.storage.len()
    } else {
        0
    };
    let active_branches: Vec<_> = grid.branches.iter().filter(|b| b.in_service).collect();
    let normal_limits: Vec<Option<f64>> = active_branches
        .iter()
        .map(|b| b.normal_limit_mw())
        .collect();
    let emergency_limits: Vec<Option<f64>> = active_branches
        .iter()
        .map(|b| b.emergency_limit_mw())
        .collect();
    let contingencies = resolve_contingencies(&config.base.contingencies, l, lodf)?;

    // Validate time-series inputs.
    for row in &problem.demand_mw {
        if row.len() != n {
            return Err(DcopfError::DimensionMismatch {
                context: "MultiPeriodProblem::demand_mw",
                expected: n,
                actual: row.len(),
            });
        }
        for &v in row {
            if !v.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "MultiPeriodProblem::demand_mw",
                    value: v,
                });
            }
        }
    }
    if let Some(ref avail) = problem.gen_availability {
        if avail.len() != t_len {
            return Err(DcopfError::DimensionMismatch {
                context: "MultiPeriodProblem::gen_availability (periods)",
                expected: t_len,
                actual: avail.len(),
            });
        }
        for row in avail {
            if row.len() != g_count {
                return Err(DcopfError::DimensionMismatch {
                    context: "MultiPeriodProblem::gen_availability (generators)",
                    expected: g_count,
                    actual: row.len(),
                });
            }
            for &v in row {
                if !v.is_finite() || v < 0.0 {
                    return Err(DcopfError::InvalidParameter {
                        name: "gen_availability",
                        detail: format!("generator availability must be finite and >= 0, got {v}"),
                    });
                }
            }
        }
    }
    if let Some(ref init_p) = problem.initial_dispatch_mw {
        if init_p.len() != g_count {
            return Err(DcopfError::DimensionMismatch {
                context: "MultiPeriodProblem::initial_dispatch_mw",
                expected: g_count,
                actual: init_p.len(),
            });
        }
        for &v in init_p {
            if !v.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "MultiPeriodProblem::initial_dispatch_mw",
                    value: v,
                });
            }
        }
    }
    if let Some(ref res_req) = problem.spinning_reserve_req_mw {
        if res_req.len() != t_len {
            return Err(DcopfError::DimensionMismatch {
                context: "MultiPeriodProblem::spinning_reserve_req_mw",
                expected: t_len,
                actual: res_req.len(),
            });
        }
        for &v in res_req {
            if !v.is_finite() || v < 0.0 {
                return Err(DcopfError::InvalidParameter {
                    name: "spinning_reserve_req_mw",
                    detail: format!(
                        "spinning reserve requirement must be finite and >= 0, got {v}"
                    ),
                });
            }
        }
    }
    if let Some(ref term_soc) = problem.terminal_soc_min_mwh {
        if term_soc.len() != grid.storage.len() {
            return Err(DcopfError::DimensionMismatch {
                context: "MultiPeriodProblem::terminal_soc_min_mwh",
                expected: grid.storage.len(),
                actual: term_soc.len(),
            });
        }
        for &v in term_soc {
            if !v.is_finite() || v < 0.0 {
                return Err(DcopfError::InvalidParameter {
                    name: "terminal_soc_min_mwh",
                    detail: format!("terminal SoC min must be finite and >= 0, got {v}"),
                });
            }
        }
    }
    if let Some(init_soc) = initial_soc_override {
        if init_soc.len() != grid.storage.len() {
            return Err(DcopfError::DimensionMismatch {
                context: "solve_multi_period_precomputed::initial_soc_override",
                expected: grid.storage.len(),
                actual: init_soc.len(),
            });
        }
        for &v in init_soc {
            if !v.is_finite() || v < 0.0 {
                return Err(DcopfError::InvalidParameter {
                    name: "initial_soc_override",
                    detail: format!("initial SoC override must be finite and >= 0, got {v}"),
                });
            }
        }
    }

    let dt = config.dt_hours;
    for st in grid.storage.iter().take(s_count) {
        if st.self_discharge_per_h * dt >= 1.0 {
            return Err(DcopfError::InvalidParameter {
                name: "self_discharge_per_h",
                detail: format!(
                    "storage {} self_discharge_per_h * dt_hours = {} must be < 1.0",
                    st.id,
                    st.self_discharge_per_h * dt
                ),
            });
        }
    }

    let mut next_col = 0usize;
    let mut objective = Vec::new();
    let mut bounds = Vec::new();
    let mut obj_offset = NeumaierSum::new();

    // Per-period variable registries.
    let mut gen_blocks_t: Vec<Vec<GenLpBlocks>> = Vec::with_capacity(t_len);
    let mut ch_cols_t: Vec<Vec<usize>> = Vec::with_capacity(t_len);
    let mut dis_cols_t: Vec<Vec<usize>> = Vec::with_capacity(t_len);
    let mut soc_cols_t: Vec<Vec<usize>> = Vec::with_capacity(t_len);
    let mut res_cols_t: Vec<Vec<usize>> = Vec::with_capacity(t_len);
    let mut shed_cols_t: Vec<Vec<Option<usize>>> = Vec::with_capacity(t_len);
    let mut p_const_t: Vec<Vec<f64>> = Vec::with_capacity(t_len);

    let storage_bus_idx: Vec<usize> = grid
        .storage
        .iter()
        .take(s_count)
        .map(|s| bus_map[&s.bus_id])
        .collect();

    let use_reserves = config.enforce_reserves && problem.spinning_reserve_req_mw.is_some();

    for t in 0..t_len {
        let mut blks = Vec::with_capacity(g_count);
        let mut fixed_inj = vec![0.0; n];
        for (g_idx, gen) in active_gens.iter().enumerate() {
            let scale = problem
                .gen_availability
                .as_ref()
                .map_or(1.0, |a| a[t][g_idx]);
            let b_idx = bus_map[&gen.bus_id];
            let blk = expand_generator_blocks(
                gen,
                b_idx,
                scale,
                config.base.quadratic_segments,
                &mut next_col,
            )?;
            obj_offset.add(blk.cost_offset * dt);
            fixed_inj[b_idx] += blk.base_mw;
            for &(_, bnd, mc) in &blk.vars {
                bounds.push(bnd);
                objective.push(mc * dt);
            }
            blks.push(blk);
        }

        let mut ch_cols = Vec::with_capacity(s_count);
        let mut dis_cols = Vec::with_capacity(s_count);
        let mut soc_cols = Vec::with_capacity(s_count);
        for st in grid.storage.iter().take(s_count) {
            let c_ch = next_col;
            next_col += 1;
            bounds.push(VarBound::boxed(0.0, st.p_charge_max_mw));
            objective.push(st.variable_cost_per_mwh * dt);
            ch_cols.push(c_ch);

            let c_dis = next_col;
            next_col += 1;
            bounds.push(VarBound::boxed(0.0, st.p_discharge_max_mw));
            objective.push(st.variable_cost_per_mwh * dt);
            dis_cols.push(c_dis);

            let c_soc = next_col;
            next_col += 1;
            let mut e_lo = st.e_min_mwh;
            if t + 1 == t_len {
                if let Some(ref term_min) = problem.terminal_soc_min_mwh {
                    let s_i = soc_cols.len();
                    e_lo = e_lo.max(term_min[s_i]);
                }
            }
            if e_lo > st.e_max_mwh {
                return Err(DcopfError::Infeasible {
                    context: "dcopf::solve_multi_period (terminal_soc_min_mwh > e_max_mwh)",
                    residual: e_lo - st.e_max_mwh,
                });
            }
            bounds.push(VarBound::boxed(e_lo, st.e_max_mwh));
            objective.push(0.0);
            soc_cols.push(c_soc);
        }

        let mut res_cols = Vec::new();
        if use_reserves {
            for (g_idx, gen) in active_gens.iter().enumerate() {
                let c_res = next_col;
                next_col += 1;
                let max_r = blks[g_idx].p_max_eff.min(gen.ramp_up_mw_per_h * dt);
                bounds.push(VarBound::boxed(0.0, max_r.max(0.0)));
                objective.push(0.0);
                res_cols.push(c_res);
            }
        }

        let shed_cols: Vec<Option<usize>> = if let Some(voll) = config.base.load_shed_voll {
            let mut cols = Vec::with_capacity(n);
            for &pd in &problem.demand_mw[t] {
                if pd > 0.0 {
                    let c_sh = next_col;
                    next_col += 1;
                    bounds.push(VarBound::boxed(0.0, pd));
                    objective.push(voll * dt);
                    cols.push(Some(c_sh));
                } else {
                    cols.push(None);
                }
            }
            cols
        } else {
            vec![None; n]
        };

        let mut p_c = vec![0.0; n];
        for i in 0..n {
            p_c[i] = fixed_inj[i] - problem.demand_mw[t][i] - ptdf.p_shift_mw[i];
        }

        gen_blocks_t.push(blks);
        ch_cols_t.push(ch_cols);
        dis_cols_t.push(dis_cols);
        soc_cols_t.push(soc_cols);
        res_cols_t.push(res_cols);
        shed_cols_t.push(shed_cols);
        p_const_t.push(p_c);
    }

    // Build structural constraints: power balance, inter-temporal ramps, storage SoC, spinning reserves.
    let mut constraints = Vec::new();
    let mut bal_row_t = Vec::with_capacity(t_len);

    for t in 0..t_len {
        let mut terms = Vec::new();
        let mut fixed_gen_tot = NeumaierSum::new();
        for blk in &gen_blocks_t[t] {
            fixed_gen_tot.add(blk.base_mw);
            for &(col, _, _) in &blk.vars {
                terms.push((col, 1.0));
            }
        }
        for s in 0..s_count {
            terms.push((dis_cols_t[t][s], 1.0));
            terms.push((ch_cols_t[t][s], -1.0));
        }
        for col_opt in &shed_cols_t[t] {
            if let Some(col) = *col_opt {
                terms.push((col, 1.0));
            }
        }
        let mut tot_pd = NeumaierSum::new();
        for &pd in &problem.demand_mw[t] {
            tot_pd.add(pd);
        }
        bal_row_t.push(constraints.len());
        constraints.push(LinearConstraint {
            terms,
            sense: Sense::Eq,
            rhs: tot_pd.total() - fixed_gen_tot.total(),
        });
    }

    // Inter-temporal ramp constraints.
    if config.enforce_ramps {
        for g_idx in 0..g_count {
            let gen = active_gens[g_idx];
            let r_up = gen.ramp_up_mw_per_h * dt;
            let r_dn = gen.ramp_down_mw_per_h * dt;

            // Optional period-0 ramp from initial_dispatch_mw.
            if let Some(ref init_p) = problem.initial_dispatch_mw {
                let p_prev = init_p[g_idx];
                let blk0 = &gen_blocks_t[0][g_idx];
                if r_up.is_finite() {
                    let terms: Vec<(usize, f64)> =
                        blk0.vars.iter().map(|&(c, _, _)| (c, 1.0)).collect();
                    constraints.push(LinearConstraint {
                        terms,
                        sense: Sense::Le,
                        rhs: p_prev + r_up - blk0.base_mw,
                    });
                }
                if r_dn.is_finite() {
                    let terms: Vec<(usize, f64)> =
                        blk0.vars.iter().map(|&(c, _, _)| (c, -1.0)).collect();
                    constraints.push(LinearConstraint {
                        terms,
                        sense: Sense::Le,
                        rhs: r_dn - p_prev + blk0.base_mw,
                    });
                }
            }

            // Period t vs t-1 ramps.
            for t in 1..t_len {
                let blk_cur = &gen_blocks_t[t][g_idx];
                let blk_prev = &gen_blocks_t[t - 1][g_idx];
                if r_up.is_finite() {
                    let mut terms = Vec::with_capacity(blk_cur.vars.len() + blk_prev.vars.len());
                    for &(c, _, _) in &blk_cur.vars {
                        terms.push((c, 1.0));
                    }
                    for &(c, _, _) in &blk_prev.vars {
                        terms.push((c, -1.0));
                    }
                    constraints.push(LinearConstraint {
                        terms,
                        sense: Sense::Le,
                        rhs: r_up - blk_cur.base_mw + blk_prev.base_mw,
                    });
                }
                if r_dn.is_finite() {
                    let mut terms = Vec::with_capacity(blk_cur.vars.len() + blk_prev.vars.len());
                    for &(c, _, _) in &blk_prev.vars {
                        terms.push((c, 1.0));
                    }
                    for &(c, _, _) in &blk_cur.vars {
                        terms.push((c, -1.0));
                    }
                    constraints.push(LinearConstraint {
                        terms,
                        sense: Sense::Le,
                        rhs: r_dn - blk_prev.base_mw + blk_cur.base_mw,
                    });
                }
            }
        }
    }

    // Energy storage SoC dynamics.
    if s_count > 0 {
        for (s, st) in grid.storage.iter().take(s_count).enumerate() {
            let decay = 1.0 - st.self_discharge_per_h * dt;
            let e_init = initial_soc_override.map_or(st.e_init_mwh, |v| v[s]);
            for t in 0..t_len {
                let mut terms = vec![
                    (soc_cols_t[t][s], 1.0),
                    (ch_cols_t[t][s], -st.eta_charge * dt),
                    (dis_cols_t[t][s], dt / st.eta_discharge),
                ];
                let rhs = if t == 0 {
                    decay * e_init
                } else {
                    terms.push((soc_cols_t[t - 1][s], -decay));
                    0.0
                };
                constraints.push(LinearConstraint {
                    terms,
                    sense: Sense::Eq,
                    rhs,
                });
            }
        }
    }

    // Optional spinning reserve requirements.
    if use_reserves {
        if let Some(ref reqs) = problem.spinning_reserve_req_mw {
            for t in 0..t_len {
                let mut sum_terms = Vec::with_capacity(g_count);
                for g_idx in 0..g_count {
                    let blk = &gen_blocks_t[t][g_idx];
                    let r_col = res_cols_t[t][g_idx];
                    sum_terms.push((r_col, 1.0));
                    let mut cap_terms: Vec<(usize, f64)> =
                        blk.vars.iter().map(|&(c, _, _)| (c, 1.0)).collect();
                    cap_terms.push((r_col, 1.0));
                    constraints.push(LinearConstraint {
                        terms: cap_terms,
                        sense: Sense::Le,
                        rhs: blk.p_max_eff - blk.base_mw,
                    });
                }
                constraints.push(LinearConstraint {
                    terms: sum_terms,
                    sense: Sense::Ge,
                    rhs: reqs[t],
                });
            }
        }
    }

    // Lazy transmission cut loop across all periods t = 0..T.
    let mut active_cuts_meta: Vec<(usize, CutKey, usize)> = Vec::new(); // (t, key, row_idx)
    let mut cut_set: HashSet<(usize, CutKey)> = HashSet::new();
    let mut total_lp_iterations = 0usize;
    let mut cut_rounds = 0usize;

    let mut final_lp_sol = None;
    let mut final_dispatch = vec![vec![0.0; g_count]; t_len];
    let mut final_ch = vec![vec![0.0; s_count]; t_len];
    let mut final_dis = vec![vec![0.0; s_count]; t_len];
    let mut final_soc = vec![vec![0.0; s_count]; t_len];
    let mut final_flows = vec![vec![0.0; l]; t_len];
    let mut final_shed = vec![vec![0.0; n]; t_len];

    let emerg_flat: Vec<f64> = emergency_limits
        .iter()
        .map(|opt| opt.unwrap_or(f64::INFINITY))
        .collect();
    let mut lp = LpProblem {
        objective,
        objective_offset: obj_offset.total(),
        bounds,
        constraints,
    };
    let mut p_inj_buf = vec![0.0; n];
    let mut net_buf = vec![0.0; n];
    let mut otdf_buf = vec![0.0; n];
    let mut n1_viols_buf: Vec<ContingencyViolation> = Vec::with_capacity(64.min(l));
    let mut mp_simplex_scratch = SimplexScratch::new(lp.num_constraints(), lp.num_vars());

    for round in 0..config.base.max_cut_rounds.max(1) {
        cut_rounds = round + 1;
        let sol = solve_lp_with_scratch(&lp, &config.base.lp, &mut mp_simplex_scratch)?;
        total_lp_iterations += sol.iterations;

        match sol.status {
            LpStatus::Optimal => {}
            LpStatus::Infeasible => {
                return Err(DcopfError::Infeasible {
                    context: "dcopf::solve_multi_period",
                    residual: sol.residuals.primal_residual,
                });
            }
            LpStatus::Unbounded => {
                return Err(DcopfError::Unbounded {
                    context: "dcopf::solve_multi_period",
                });
            }
            LpStatus::IterationLimit | LpStatus::NumericalFailure => {
                return Err(DcopfError::ConvergenceFailure {
                    algorithm: "multi_period_lp",
                    iterations: sol.iterations,
                    residual: sol
                        .residuals
                        .primal_residual
                        .max(sol.residuals.relative_gap),
                });
            }
        }

        let mut new_cuts = 0usize;
        let mut max_round_viol = 0.0f64;
        for t in 0..t_len {
            p_inj_buf.fill(0.0);
            for g_idx in 0..g_count {
                let blk = &gen_blocks_t[t][g_idx];
                let mut pg = NeumaierSum::new();
                pg.add(blk.base_mw);
                for &(col, _, _) in &blk.vars {
                    pg.add(sol.x[col]);
                }
                let val = pg.total();
                final_dispatch[t][g_idx] = val;
                p_inj_buf[blk.bus_idx] += val;
            }
            for s in 0..s_count {
                let ch = sol.x[ch_cols_t[t][s]];
                let dis = sol.x[dis_cols_t[t][s]];
                final_ch[t][s] = ch;
                final_dis[t][s] = dis;
                final_soc[t][s] = sol.x[soc_cols_t[t][s]];
                p_inj_buf[storage_bus_idx[s]] += dis - ch;
            }
            for i in 0..n {
                let sh = shed_cols_t[t][i].map_or(0.0, |c| sol.x[c]);
                final_shed[t][i] = sh;
                p_inj_buf[i] += sh - problem.demand_mw[t][i];
            }

            ptdf.base_case_flows_into(&p_inj_buf, &mut net_buf, &mut final_flows[t])?;

            // Collect violated base-case and N-1 cuts for period t.
            let mut period_cuts: Vec<CutKey> = Vec::new();
            for ell in 0..l {
                if let Some(lim) = normal_limits[ell] {
                    let f = final_flows[t][ell];
                    let excess = f.abs() - lim;
                    if excess > max_round_viol {
                        max_round_viol = excess;
                    }
                    if excess > config.base.violation_tol_mw {
                        period_cuts.push(CutKey {
                            monitored: ell,
                            contingency: None,
                            is_upper: f >= 0.0,
                        });
                    }
                }
            }
            if !contingencies.is_empty() {
                if let Some(lmat) = lodf {
                    lmat.screen_contingencies_flat_into(
                        &final_flows[t],
                        &emerg_flat,
                        &contingencies,
                        config.base.violation_tol_mw,
                        &mut n1_viols_buf,
                    )?;
                    if let Some(worst) = n1_viols_buf.first() {
                        if worst.violation_mw > max_round_viol {
                            max_round_viol = worst.violation_mw;
                        }
                    }
                    for v in n1_viols_buf.iter().take(16) {
                        period_cuts.push(CutKey {
                            monitored: v.monitored_branch,
                            contingency: Some(v.outaged_branch),
                            is_upper: v.post_flow_mw >= 0.0,
                        });
                    }
                }
            }

            for key in period_cuts {
                if !cut_set.insert((t, key)) {
                    continue;
                }
                let sign = if key.is_upper { 1.0 } else { -1.0 };
                let (sens_row, f_sh, lim): (&[f64], f64, f64) = match key.contingency {
                    None => (
                        ptdf.matrix.row_slice(key.monitored)?,
                        ptdf.f_shift_mw[key.monitored],
                        normal_limits[key.monitored].unwrap_or(f64::INFINITY),
                    ),
                    Some(k) => {
                        let lmat = lodf.ok_or(DcopfError::InvalidParameter {
                            name: "lodf",
                            detail: String::from("missing LodfMatrix"),
                        })?;
                        let lodf_lk = lmat.otdf_row_into(ptdf, key.monitored, k, &mut otdf_buf)?;
                        (
                            &otdf_buf[..n],
                            ptdf.f_shift_mw[key.monitored] + lodf_lk * ptdf.f_shift_mw[k],
                            emergency_limits[key.monitored].unwrap_or(f64::INFINITY),
                        )
                    }
                };

                let cflow = f_sh + dot_unrolled4(sens_row, &p_const_t[t]);

                let mut terms = Vec::with_capacity(g_count + s_count);
                for blk in &gen_blocks_t[t] {
                    let coeff = sign * sens_row[blk.bus_idx];
                    if coeff.abs() > 1e-15 {
                        for &(col, _, _) in &blk.vars {
                            terms.push((col, coeff));
                        }
                    }
                }
                for s in 0..s_count {
                    let coeff = sign * sens_row[storage_bus_idx[s]];
                    if coeff.abs() > 1e-15 {
                        terms.push((dis_cols_t[t][s], coeff));
                        terms.push((ch_cols_t[t][s], -coeff));
                    }
                }
                for (i, col_opt) in shed_cols_t[t].iter().enumerate() {
                    if let Some(col) = *col_opt {
                        let coeff = sign * sens_row[i];
                        if coeff.abs() > 1e-15 {
                            terms.push((col, coeff));
                        }
                    }
                }
                let row_idx = lp.constraints.len();
                lp.constraints.push(LinearConstraint {
                    terms,
                    sense: Sense::Le,
                    rhs: lim - sign * cflow,
                });
                active_cuts_meta.push((t, key, row_idx));
                new_cuts += 1;
            }
        }

        final_lp_sol = Some(sol);
        if new_cuts == 0 {
            break;
        }
        if round + 1 == config.base.max_cut_rounds.max(1) {
            return Err(DcopfError::ConvergenceFailure {
                algorithm: "lazy_multi_period_sc_dcopf",
                iterations: cut_rounds,
                residual: max_round_viol,
            });
        }
    }

    let sol = final_lp_sol.ok_or(DcopfError::ConvergenceFailure {
        algorithm: "multi_period_lp",
        iterations: cut_rounds,
        residual: f64::INFINITY,
    })?;

    // Recover hourly LMP decompositions (scaling duals by 1/dt into $/MWh).
    let mut hourly_lmps = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let lambda_sys_t = sol.duals[bal_row_t[t]] / dt;
        let mut binding_t: Vec<BindingConstraint> = Vec::new();

        for &(cut_t, key, row_idx) in &active_cuts_meta {
            if cut_t != t {
                continue;
            }
            let mu = (-sol.duals[row_idx]).max(0.0) / dt;
            let (flow, lim) = match key.contingency {
                None => (
                    final_flows[t][key.monitored],
                    normal_limits[key.monitored].unwrap_or(f64::INFINITY),
                ),
                Some(k) => {
                    let lmat = lodf.ok_or(DcopfError::InvalidParameter {
                        name: "lodf",
                        detail: String::from("missing LodfMatrix"),
                    })?;
                    let post = final_flows[t][key.monitored]
                        + lmat.matrix.get(key.monitored, k)? * final_flows[t][k];
                    (
                        post,
                        emergency_limits[key.monitored].unwrap_or(f64::INFINITY),
                    )
                }
            };
            if mu > 1e-11 || flow.abs() >= lim - 1e-6 {
                if let Some(existing) = binding_t.iter_mut().find(|bc| {
                    bc.monitored_branch == key.monitored && bc.contingency_branch == key.contingency
                }) {
                    if key.is_upper {
                        existing.mu_pos += mu;
                    } else {
                        existing.mu_neg += mu;
                    }
                } else {
                    binding_t.push(BindingConstraint {
                        monitored_branch: key.monitored,
                        contingency_branch: key.contingency,
                        flow_mw: flow,
                        limit_mw: lim,
                        mu_pos: if key.is_upper { mu } else { 0.0 },
                        mu_neg: if key.is_upper { 0.0 } else { mu },
                    });
                }
            }
        }

        let mut hour_cost = NeumaierSum::new();
        for blk in &gen_blocks_t[t] {
            hour_cost.add(blk.cost_offset);
            for &(col, _, mc) in &blk.vars {
                hour_cost.add(mc * sol.x[col]);
            }
        }
        for (s, st) in grid.storage.iter().take(s_count).enumerate() {
            hour_cost.add(st.variable_cost_per_mwh * (final_ch[t][s] + final_dis[t][s]));
        }
        if let Some(voll) = config.base.load_shed_voll {
            for &sh in &final_shed[t] {
                hour_cost.add(voll * sh);
            }
        }

        let storage_inj_vec: Option<Vec<f64>> = if s_count > 0 {
            let mut v = vec![0.0; n];
            for s in 0..s_count {
                v[storage_bus_idx[s]] += final_dis[t][s] - final_ch[t][s];
            }
            Some(v)
        } else {
            None
        };

        let lmp_in = LmpInput {
            grid,
            ptdf,
            lodf,
            lambda_sys: lambda_sys_t,
            binding: &binding_t,
            dispatch_mw: &final_dispatch[t],
            total_cost: hour_cost.total(),
            hub: config.base.reference_hub.clone(),
            loss_model: config.base.loss_model,
        };
        let decomp = decompose_lmp_full(
            &lmp_in,
            &problem.demand_mw[t],
            &final_shed[t],
            storage_inj_vec.as_deref(),
        )?;
        hourly_lmps.push(decomp);
    }

    Ok(MultiPeriodSolution {
        dispatch_mw: final_dispatch,
        storage_charge_mw: final_ch,
        storage_discharge_mw: final_dis,
        storage_soc_mwh: final_soc,
        branch_flows_mw: final_flows,
        hourly_lmps,
        total_cost: sol.objective_value,
        cut_rounds,
        total_lp_iterations,
    })
}
