//! Sparse bus-susceptance factorization, exact Power Transfer Distribution Factors (PTDF),
//! N-1 Line Outage Distribution Factors (LODF), Outage Transfer Distribution Factors (OTDF),
//! and N-k Generalized LODF (GLODF).

use std::collections::HashSet;
use std::thread;

use crate::error::{DcopfError, Result};
use crate::linalg::{
    axpy_unrolled4, CooTriplet, CscMatrix, CsrMatrix, DenseMatrix, NeumaierSum, OrderingMethod,
    SparseCholesky, SparseCholeskyWorkspace, SparseLu,
};
use crate::network::{analyze_multigraph_topology, PowerGrid};

/// Options controlling DC bus-susceptance matrix assembly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SusceptanceConfig {
    /// If `false` (default, MATPOWER `makeBdc` convention), uses $b_\ell = 1 / (\tau_\ell x_\ell)$.
    /// If `true`, sets $\tau_\ell \equiv 1$ ($b_\ell = 1 / x_\ell$).
    pub ignore_tap_ratios: bool,
    /// If `true`, ignores transformer phase-shift angles ($\phi_\ell \equiv 0$).
    pub ignore_phase_shifters: bool,
    /// Fill-reducing ordering for sparse $B'$ factorization.
    pub ordering: OrderingMethod,
    /// Pivot magnitude tolerance for sparse factorization.
    pub pivot_tol: f64,
}

impl Default for SusceptanceConfig {
    fn default() -> Self {
        Self {
            ignore_tap_ratios: false,
            ignore_phase_shifters: false,
            ordering: OrderingMethod::MinimumDegree,
            pivot_tol: 1e-12,
        }
    }
}

/// Sparse factorized DC bus-susceptance system for a [`PowerGrid`].
#[derive(Debug, Clone)]
pub struct SusceptanceModel {
    /// Number of buses $N$.
    pub num_buses: usize,
    /// Number of in-service branches $L$.
    pub num_branches: usize,
    /// 0-based index of the slack (reference) bus $r$.
    pub slack_index: usize,
    /// System base MVA.
    pub base_mva: f64,
    /// Contiguous in-service branch endpoints `(from_idx, to_idx)`.
    pub branch_endpoints: Vec<(usize, usize)>,
    /// Effective branch susceptances $S_{\text{base}} b_\ell$ (MW/rad).
    pub branch_susceptance_mw_per_rad: Vec<f64>,
    /// Full $N \times N$ bus susceptance matrix $B_{\text{bus}}$ (MW/rad).
    pub b_bus: CscMatrix,
    /// Reduced $(N-1) \times (N-1)$ nonsingular susceptance matrix $B'$.
    pub b_reduced: CscMatrix,
    /// Cached infinity norm $\|B'\|_\infty$ for zero-overhead iterative refinement.
    b_reduced_norm_inf: f64,
    /// Branch susceptance matrix $B_f \in \mathbb{R}^{L \times N}$ (MW/rad).
    pub b_f: CsrMatrix,
    /// Phase-shifter branch flow offset $\mathbf{f}_{\text{shift}} \in \mathbb{R}^L$ (MW).
    pub f_shift_mw: Vec<f64>,
    /// Phase-shifter nodal injection offset $\mathbf{p}_{\text{shift}} = A^T \mathbf{f}_{\text{shift}} \in \mathbb{R}^N$ (MW).
    pub p_shift_mw: Vec<f64>,
    /// Sparse $L D L^T$ / Cholesky factor of $B'$ (when symmetric factorization succeeds).
    pub cholesky: Option<SparseCholesky>,
    /// Fallback sparse $L U$ factor of $B'$ (for indefinite / series-compensated systems).
    pub lu_fallback: Option<SparseLu>,
}

impl SusceptanceModel {
    /// Assembles $B_{\text{bus}}$, $B'$, $B_f$, phase-shift offsets, and factors $B'$.
    pub fn build(grid: &PowerGrid, config: &SusceptanceConfig) -> Result<Self> {
        let _topo = grid.validate()?;
        let bus_map = grid.bus_index_map()?;
        let slack_index = grid.slack_bus_index()?;
        let num_buses = grid.buses.len();
        let base_mva = grid.base_mva;

        let active_branches: Vec<_> = grid.branches.iter().filter(|b| b.in_service).collect();
        let num_branches = active_branches.len();

        let mut branch_endpoints = Vec::with_capacity(num_branches);
        let mut branch_susceptance_mw_per_rad = Vec::with_capacity(num_branches);
        let mut f_shift_mw = Vec::with_capacity(num_branches);
        let mut p_shift_mw = vec![0.0; num_buses];

        let mut b_bus_triplets = Vec::with_capacity(num_branches * 4);
        let mut b_red_triplets = Vec::with_capacity(num_branches * 4);
        let mut b_f_triplets = Vec::with_capacity(num_branches * 2);

        let red_idx = |bus: usize| -> Option<usize> {
            if bus == slack_index {
                None
            } else if bus < slack_index {
                Some(bus)
            } else {
                Some(bus - 1)
            }
        };

        for (ell, br) in active_branches.iter().enumerate() {
            let i = bus_map[&br.from_bus];
            let j = bus_map[&br.to_bus];
            let b_mw = base_mva * br.dc_susceptance_pu(config.ignore_tap_ratios);
            if !b_mw.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "SusceptanceModel::build (branch susceptance)",
                    value: b_mw,
                });
            }
            let phi_rad = if config.ignore_phase_shifters {
                0.0
            } else {
                br.shift_deg.to_radians()
            };
            let f_sh = -b_mw * phi_rad;

            branch_endpoints.push((i, j));
            branch_susceptance_mw_per_rad.push(b_mw);
            f_shift_mw.push(f_sh);
            p_shift_mw[i] += f_sh;
            p_shift_mw[j] -= f_sh;

            // B_f: row ell has +b_mw at from-bus i and -b_mw at to-bus j.
            b_f_triplets.push(CooTriplet {
                row: ell,
                col: i,
                value: b_mw,
            });
            b_f_triplets.push(CooTriplet {
                row: ell,
                col: j,
                value: -b_mw,
            });

            // B_bus = A^T D_b A.
            b_bus_triplets.push(CooTriplet {
                row: i,
                col: i,
                value: b_mw,
            });
            b_bus_triplets.push(CooTriplet {
                row: j,
                col: j,
                value: b_mw,
            });
            b_bus_triplets.push(CooTriplet {
                row: i,
                col: j,
                value: -b_mw,
            });
            b_bus_triplets.push(CooTriplet {
                row: j,
                col: i,
                value: -b_mw,
            });

            // Reduced B' excluding slack row & column.
            if let Some(ri) = red_idx(i) {
                b_red_triplets.push(CooTriplet {
                    row: ri,
                    col: ri,
                    value: b_mw,
                });
            }
            if let Some(rj) = red_idx(j) {
                b_red_triplets.push(CooTriplet {
                    row: rj,
                    col: rj,
                    value: b_mw,
                });
            }
            if let (Some(ri), Some(rj)) = (red_idx(i), red_idx(j)) {
                b_red_triplets.push(CooTriplet {
                    row: ri,
                    col: rj,
                    value: -b_mw,
                });
                b_red_triplets.push(CooTriplet {
                    row: rj,
                    col: ri,
                    value: -b_mw,
                });
            }
        }

        let b_bus = CscMatrix::from_triplets(num_buses, num_buses, &b_bus_triplets)?;
        let n_red = num_buses.saturating_sub(1);
        let b_reduced = CscMatrix::from_triplets(n_red, n_red, &b_red_triplets)?;
        let b_reduced_norm_inf = b_reduced.infinity_norm();
        let b_f = CsrMatrix::from_triplets(num_branches, num_buses, &b_f_triplets)?;

        // Try SPD sparse LDL^T first; if indefinite (series compensation x < 0), try symmetric
        // indefinite LDL^T and fall back to pivoted SparseLu.
        let (cholesky, lu_fallback) =
            match SparseCholesky::factorize(&b_reduced, config.ordering, true, config.pivot_tol) {
                Ok(c) => (Some(c), None),
                Err(DcopfError::NotPositiveDefinite { .. }) => {
                    match SparseCholesky::factorize(
                        &b_reduced,
                        config.ordering,
                        false,
                        config.pivot_tol,
                    ) {
                        Ok(c) => (Some(c), None),
                        Err(_) => (
                            None,
                            Some(
                                SparseLu::factorize(&b_reduced, 0.1)
                                    .or_else(|_| SparseLu::factorize(&b_reduced, 1.0))?,
                            ),
                        ),
                    }
                }
                Err(err) => return Err(err),
            };

        Ok(Self {
            num_buses,
            num_branches,
            slack_index,
            base_mva,
            branch_endpoints,
            branch_susceptance_mw_per_rad,
            b_bus,
            b_reduced,
            b_reduced_norm_inf,
            b_f,
            f_shift_mw,
            p_shift_mw,
            cholesky,
            lu_fallback,
        })
    }

    /// Zero-allocation reduced linear solve $B' x = b_{\text{red}}$ writing into `out`.
    pub(crate) fn solve_reduced_with_ws(
        &self,
        rhs_red: &[f64],
        refinement_steps: usize,
        ws: &mut SparseCholeskyWorkspace,
        out: &mut [f64],
    ) -> Result<f64> {
        if let Some(ref chol) = self.cholesky {
            chol.solve_refined_into(
                &self.b_reduced,
                rhs_red,
                refinement_steps,
                self.b_reduced_norm_inf,
                ws,
                out,
            )
        } else if let Some(ref lu) = self.lu_fallback {
            let n_red = out.len();
            lu.solve_into(rhs_red, &mut ws.solve_work, out)?;
            let a_norm = self.b_reduced_norm_inf;
            let b_norm = rhs_red.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            self.b_reduced.matvec_into(out, &mut ws.ax[..n_red])?;
            let mut r_inf = 0.0f64;
            let mut x_inf = 0.0f64;
            for i in 0..n_red {
                ws.r[i] = rhs_red[i] - ws.ax[i];
                r_inf = r_inf.max(ws.r[i].abs());
                x_inf = x_inf.max(out[i].abs());
            }
            let mut rel_res = r_inf / (a_norm * x_inf + b_norm).max(1.0);
            for _step in 0..refinement_steps {
                if r_inf == 0.0 || rel_res <= 1e-15 {
                    break;
                }
                lu.solve_into(&ws.r[..n_red], &mut ws.solve_work, &mut ws.dx[..n_red])?;
                for (x_new_i, (&out_i, &dx_i)) in ws.x_new[..n_red]
                    .iter_mut()
                    .zip(out[..n_red].iter().zip(ws.dx[..n_red].iter()))
                {
                    *x_new_i = out_i + dx_i;
                }
                self.b_reduced
                    .matvec_into(&ws.x_new[..n_red], &mut ws.ax[..n_red])?;
                let mut r_new_inf = 0.0f64;
                let mut x_new_inf = 0.0f64;
                for ((sw_i, (&rhs_i, &ax_i)), &xn_i) in ws.solve_work[..n_red]
                    .iter_mut()
                    .zip(rhs_red[..n_red].iter().zip(ws.ax[..n_red].iter()))
                    .zip(ws.x_new[..n_red].iter())
                {
                    let ri = rhs_i - ax_i;
                    *sw_i = ri;
                    r_new_inf = r_new_inf.max(ri.abs());
                    x_new_inf = x_new_inf.max(xn_i.abs());
                }
                if r_new_inf < r_inf {
                    out[..n_red].copy_from_slice(&ws.x_new[..n_red]);
                    ws.r[..n_red].copy_from_slice(&ws.solve_work[..n_red]);
                    r_inf = r_new_inf;
                    rel_res = r_new_inf / (a_norm * x_new_inf + b_norm).max(1.0);
                } else {
                    break;
                }
            }
            Ok(rel_res)
        } else {
            Err(DcopfError::NumericalFailure {
                context: "SusceptanceModel::solve_reduced_with_ws (no factor present)",
                residual: f64::NAN,
            })
        }
    }

    /// Solves the reduced linear system $B' x = b_{\text{red}}$ returning `(x, relative_residual)`.
    pub(crate) fn solve_reduced(
        &self,
        rhs_red: &[f64],
        refinement_steps: usize,
    ) -> Result<(Vec<f64>, f64)> {
        let n_red = rhs_red.len();
        let mut ws = SparseCholeskyWorkspace::new(n_red);
        let mut out = vec![0.0; n_red];
        let res = self.solve_reduced_with_ws(rhs_red, refinement_steps, &mut ws, &mut out)?;
        Ok((out, res))
    }

    /// Solves the DC power flow $B_{\text{bus}} \boldsymbol{\theta} = \mathbf{p}_{\text{inj}} - \mathbf{p}_{\text{shift}}$
    /// with $\theta_r = 0$, returning `(angles_rad, branch_flows_mw)`.
    pub fn solve_power_flow(&self, p_inj_mw: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        if p_inj_mw.len() != self.num_buses {
            return Err(DcopfError::DimensionMismatch {
                context: "SusceptanceModel::solve_power_flow",
                expected: self.num_buses,
                actual: p_inj_mw.len(),
            });
        }
        let n_red = self.num_buses.saturating_sub(1);
        let mut rhs_red = Vec::with_capacity(n_red);
        for (i, (&p, &ps)) in p_inj_mw.iter().zip(self.p_shift_mw.iter()).enumerate() {
            if !p.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "SusceptanceModel::solve_power_flow",
                    value: p,
                });
            }
            if i != self.slack_index {
                rhs_red.push(p - ps);
            }
        }

        let (theta_red, _) = self.solve_reduced(&rhs_red, 1)?;
        let mut angles = vec![0.0; self.num_buses];
        let mut r_idx = 0usize;
        for (i, a) in angles.iter_mut().enumerate() {
            if i != self.slack_index {
                *a = theta_red[r_idx];
                r_idx += 1;
            }
        }

        let mut flows = self.b_f.matvec(&angles)?;
        for (f, &fs) in flows.iter_mut().zip(self.f_shift_mw.iter()) {
            *f += fs;
        }
        Ok((angles, flows))
    }
}

/// Configuration for exact PTDF computation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PtdfConfig {
    /// Underlying bus-susceptance assembly options.
    pub susceptance: SusceptanceConfig,
    /// Maximum iterative refinement steps per triangular solve (default `1`).
    pub refinement_steps: usize,
    /// Optional override of slack bus by 0-based index (`None` uses the grid's designated slack bus).
    pub slack_override: Option<usize>,
}

impl Default for PtdfConfig {
    fn default() -> Self {
        Self {
            susceptance: SusceptanceConfig::default(),
            refinement_steps: 1,
            slack_override: None,
        }
    }
}

/// Exact Power Transfer Distribution Factor matrix $\mathbf{H} \in \mathbb{R}^{L \times N}$.
#[derive(Debug, Clone)]
pub struct PtdfMatrix {
    /// Dense row-major $L \times N$ PTDF matrix ($H_{\ell, r} = 0$).
    pub matrix: DenseMatrix,
    /// 0-based reference (slack) bus index $r$.
    pub slack_index: usize,
    /// Contiguous in-service branch endpoints `(from_idx, to_idx)`.
    pub branch_endpoints: Vec<(usize, usize)>,
    /// Phase-shifter branch flow offset $\mathbf{f}_{\text{shift}} \in \mathbb{R}^L$ (MW).
    pub f_shift_mw: Vec<f64>,
    /// Phase-shifter nodal injection offset $\mathbf{p}_{\text{shift}} = A^T \mathbf{f}_{\text{shift}} \in \mathbb{R}^N$ (MW).
    pub p_shift_mw: Vec<f64>,
    /// Maximum relative linear solve residual observed across all rows/columns.
    pub max_solve_residual: f64,
}

impl PtdfMatrix {
    /// Computes the exact $L \times N$ PTDF matrix from a [`PowerGrid`].
    pub fn compute(grid: &PowerGrid, config: &PtdfConfig) -> Result<Self> {
        let model = SusceptanceModel::build(grid, &config.susceptance)?;
        let ptdf = Self::from_susceptance(&model, config.refinement_steps)?;
        if let Some(new_slack) = config.slack_override {
            if new_slack != ptdf.slack_index {
                return ptdf.shift_reference_bus(new_slack);
            }
        }
        Ok(ptdf)
    }

    /// Computes the exact $L \times N$ PTDF matrix from an existing [`SusceptanceModel`].
    pub fn from_susceptance(model: &SusceptanceModel, refinement_steps: usize) -> Result<Self> {
        let n = model.num_buses;
        let l = model.num_branches;
        let r = model.slack_index;
        let n_red = n.saturating_sub(1);

        let mut data = vec![0.0; l * n];
        let mut max_res = 0.0f64;

        let bus_from_red = |red_i: usize| -> usize {
            if red_i < r {
                red_i
            } else {
                red_i + 1
            }
        };
        let red_from_bus = |bus: usize| -> Option<usize> {
            if bus == r {
                None
            } else if bus < r {
                Some(bus)
            } else {
                Some(bus - 1)
            }
        };

        let avail = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);

        if n_red <= l {
            // Fewer non-slack buses than branches: solve column-by-column B' z_j = e_j.
            let num_threads = if n_red >= 48 {
                avail.min(n_red / 16).max(1)
            } else {
                1
            };
            if num_threads <= 1 {
                let mut ws = SparseCholeskyWorkspace::new(n_red);
                let mut rhs = vec![0.0; n_red];
                let mut z_red = vec![0.0; n_red];
                let mut z_full = vec![0.0; n];
                for red_j in 0..n_red {
                    rhs[red_j] = 1.0;
                    let res =
                        model.solve_reduced_with_ws(&rhs, refinement_steps, &mut ws, &mut z_red)?;
                    rhs[red_j] = 0.0;
                    if res > max_res {
                        max_res = res;
                    }
                    z_full[r] = 0.0;
                    for (k, &zv) in z_red.iter().enumerate() {
                        z_full[bus_from_red(k)] = zv;
                    }
                    let bus_j = bus_from_red(red_j);
                    for ell in 0..l {
                        let (i_ell, j_ell) = model.branch_endpoints[ell];
                        let b_mw = model.branch_susceptance_mw_per_rad[ell];
                        data[ell * n + bus_j] = b_mw * (z_full[i_ell] - z_full[j_ell]);
                    }
                }
            } else {
                type PtdfColBlock = (usize, usize, Vec<f64>, f64);
                let chunk = n_red.div_ceil(num_threads);
                let mut blocks: Vec<Result<PtdfColBlock>> = Vec::with_capacity(num_threads);
                thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(num_threads);
                    for tid in 0..num_threads {
                        let start_j = tid * chunk;
                        if start_j >= n_red {
                            break;
                        }
                        let end_j = (start_j + chunk).min(n_red);
                        handles.push(scope.spawn(move || -> Result<PtdfColBlock> {
                            let width = end_j - start_j;
                            let mut ws = SparseCholeskyWorkspace::new(n_red);
                            let mut rhs = vec![0.0; n_red];
                            let mut z_red = vec![0.0; n_red];
                            let mut z_full = vec![0.0; n];
                            let mut col_block = vec![0.0; width * l];
                            let mut local_max_res = 0.0f64;
                            for (offset, red_j) in (start_j..end_j).enumerate() {
                                rhs[red_j] = 1.0;
                                let res = model.solve_reduced_with_ws(
                                    &rhs,
                                    refinement_steps,
                                    &mut ws,
                                    &mut z_red,
                                )?;
                                rhs[red_j] = 0.0;
                                if res > local_max_res {
                                    local_max_res = res;
                                }
                                z_full[r] = 0.0;
                                for (k, &zv) in z_red.iter().enumerate() {
                                    let b_idx = if k < r { k } else { k + 1 };
                                    z_full[b_idx] = zv;
                                }
                                let dst_col = &mut col_block[offset * l..(offset + 1) * l];
                                for ((dst, &(i_ell, j_ell)), &b_mw) in dst_col
                                    .iter_mut()
                                    .zip(model.branch_endpoints.iter())
                                    .zip(model.branch_susceptance_mw_per_rad.iter())
                                {
                                    *dst = b_mw * (z_full[i_ell] - z_full[j_ell]);
                                }
                            }
                            Ok((start_j, end_j, col_block, local_max_res))
                        }));
                    }
                    for h in handles {
                        match h.join() {
                            Ok(res) => blocks.push(res),
                            Err(_) => blocks.push(Err(DcopfError::NumericalFailure {
                                context: "PtdfMatrix::from_susceptance worker panicked",
                                residual: f64::NAN,
                            })),
                        }
                    }
                });
                for blk in blocks {
                    let (start_j, end_j, col_block, local_res) = blk?;
                    if local_res > max_res {
                        max_res = local_res;
                    }
                    for (offset, red_j) in (start_j..end_j).enumerate() {
                        let bus_j = bus_from_red(red_j);
                        let src_col = &col_block[offset * l..(offset + 1) * l];
                        for (ell, &val) in src_col.iter().enumerate() {
                            data[ell * n + bus_j] = val;
                        }
                    }
                }
            }
        } else {
            // Fewer branches than non-slack buses: solve row-by-row B' h_ell = (B_f)_{ell, R}^T.
            let num_threads = if l >= 48 { avail.min(l / 16).max(1) } else { 1 };
            if num_threads <= 1 {
                let mut ws = SparseCholeskyWorkspace::new(n_red);
                let mut rhs = vec![0.0; n_red];
                let mut h_red = vec![0.0; n_red];
                for ell in 0..l {
                    let (i_ell, j_ell) = model.branch_endpoints[ell];
                    let b_mw = model.branch_susceptance_mw_per_rad[ell];
                    if let Some(ri) = red_from_bus(i_ell) {
                        rhs[ri] = b_mw;
                    }
                    if let Some(rj) = red_from_bus(j_ell) {
                        rhs[rj] = -b_mw;
                    }
                    let res =
                        model.solve_reduced_with_ws(&rhs, refinement_steps, &mut ws, &mut h_red)?;
                    if let Some(ri) = red_from_bus(i_ell) {
                        rhs[ri] = 0.0;
                    }
                    if let Some(rj) = red_from_bus(j_ell) {
                        rhs[rj] = 0.0;
                    }
                    if res > max_res {
                        max_res = res;
                    }
                    let row_offset = ell * n;
                    for (k, &hv) in h_red.iter().enumerate() {
                        data[row_offset + bus_from_red(k)] = hv;
                    }
                    data[row_offset + r] = 0.0;
                }
            } else {
                let rows_per_thread = l.div_ceil(num_threads);
                let mut thread_res: Vec<Result<f64>> = Vec::with_capacity(num_threads);
                thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(num_threads);
                    for (tid, data_chunk) in data.chunks_mut(rows_per_thread * n).enumerate() {
                        let start_ell = tid * rows_per_thread;
                        let count = data_chunk.len() / n;
                        handles.push(scope.spawn(move || -> Result<f64> {
                            let mut ws = SparseCholeskyWorkspace::new(n_red);
                            let mut rhs = vec![0.0; n_red];
                            let mut h_red = vec![0.0; n_red];
                            let mut local_max_res = 0.0f64;
                            for local_i in 0..count {
                                let ell = start_ell + local_i;
                                let (i_ell, j_ell) = model.branch_endpoints[ell];
                                let b_mw = model.branch_susceptance_mw_per_rad[ell];
                                if let Some(ri) = red_from_bus(i_ell) {
                                    rhs[ri] = b_mw;
                                }
                                if let Some(rj) = red_from_bus(j_ell) {
                                    rhs[rj] = -b_mw;
                                }
                                let res = model.solve_reduced_with_ws(
                                    &rhs,
                                    refinement_steps,
                                    &mut ws,
                                    &mut h_red,
                                )?;
                                if let Some(ri) = red_from_bus(i_ell) {
                                    rhs[ri] = 0.0;
                                }
                                if let Some(rj) = red_from_bus(j_ell) {
                                    rhs[rj] = 0.0;
                                }
                                if res > local_max_res {
                                    local_max_res = res;
                                }
                                let dst_row = &mut data_chunk[local_i * n..(local_i + 1) * n];
                                for (k, &hv) in h_red.iter().enumerate() {
                                    dst_row[bus_from_red(k)] = hv;
                                }
                                dst_row[r] = 0.0;
                            }
                            Ok(local_max_res)
                        }));
                    }
                    for h in handles {
                        match h.join() {
                            Ok(res) => thread_res.push(res),
                            Err(_) => thread_res.push(Err(DcopfError::NumericalFailure {
                                context: "PtdfMatrix::from_susceptance row worker panicked",
                                residual: f64::NAN,
                            })),
                        }
                    }
                });
                for r_val in thread_res {
                    let lr = r_val?;
                    if lr > max_res {
                        max_res = lr;
                    }
                }
            }
        }

        let matrix = DenseMatrix::from_row_major(l, n, data)?;
        Ok(Self {
            matrix,
            slack_index: r,
            branch_endpoints: model.branch_endpoints.clone(),
            f_shift_mw: model.f_shift_mw.clone(),
            p_shift_mw: model.p_shift_mw.clone(),
            max_solve_residual: max_res,
        })
    }

    /// Zero-allocation base-case branch flow evaluation into `out_flows` using reusable `net_buf`.
    pub(crate) fn base_case_flows_into(
        &self,
        p_inj_mw: &[f64],
        net_buf: &mut [f64],
        out_flows: &mut [f64],
    ) -> Result<()> {
        let n = self.matrix.ncols();
        let l = self.matrix.nrows();
        if p_inj_mw.len() != n || net_buf.len() != n || out_flows.len() != l {
            return Err(DcopfError::DimensionMismatch {
                context: "PtdfMatrix::base_case_flows_into",
                expected: n,
                actual: p_inj_mw.len(),
            });
        }
        for i in 0..n {
            let p = p_inj_mw[i];
            if !p.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "PtdfMatrix::base_case_flows_into",
                    value: p,
                });
            }
            net_buf[i] = p - self.p_shift_mw[i];
        }
        self.matrix.matvec_into(net_buf, out_flows)?;
        for (f, &fs) in out_flows.iter_mut().zip(self.f_shift_mw.iter()) {
            *f += fs;
        }
        Ok(())
    }

    /// Evaluates exact base-case branch flows $\mathbf{f}^0 = \mathbf{H}(\mathbf{p}_{\text{inj}} - \mathbf{p}_{\text{shift}}) + \mathbf{f}_{\text{shift}}$.
    pub fn base_case_flows(&self, p_inj_mw: &[f64]) -> Result<Vec<f64>> {
        let n = self.matrix.ncols();
        if p_inj_mw.len() != n {
            return Err(DcopfError::DimensionMismatch {
                context: "PtdfMatrix::base_case_flows",
                expected: n,
                actual: p_inj_mw.len(),
            });
        }
        let mut net = vec![0.0; n];
        let mut flows = vec![0.0; self.matrix.nrows()];
        self.base_case_flows_into(p_inj_mw, &mut net, &mut flows)?;
        Ok(flows)
    }

    /// Returns a shifted copy of $\mathbf{H}$ relative to a new reference bus $r'$.
    pub fn shift_reference_bus(&self, new_slack_index: usize) -> Result<Self> {
        let n = self.matrix.ncols();
        let l = self.matrix.nrows();
        if new_slack_index >= n {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "bus",
                index: new_slack_index,
                len: n,
            });
        }
        let mut shifted = Vec::with_capacity(l * n);
        let raw = self.matrix.as_slice();
        for ell in 0..l {
            let row = &raw[ell * n..(ell + 1) * n];
            let pivot = row[new_slack_index];
            for (i, &h_val) in row.iter().enumerate() {
                if i == new_slack_index {
                    shifted.push(0.0);
                } else {
                    shifted.push(h_val - pivot);
                }
            }
        }
        Ok(Self {
            matrix: DenseMatrix::from_row_major(l, n, shifted)?,
            slack_index: new_slack_index,
            branch_endpoints: self.branch_endpoints.clone(),
            f_shift_mw: self.f_shift_mw.clone(),
            p_shift_mw: self.p_shift_mw.clone(),
            max_solve_residual: self.max_solve_residual,
        })
    }

    /// Returns a shifted copy of $\mathbf{H}$ relative to distributed slack weights $\mathbf{w}$ ($\sum_i w_i = 1$).
    pub fn shift_distributed_slack(&self, weights: &[f64]) -> Result<DenseMatrix> {
        let n = self.matrix.ncols();
        let l = self.matrix.nrows();
        if weights.len() != n {
            return Err(DcopfError::DimensionMismatch {
                context: "PtdfMatrix::shift_distributed_slack",
                expected: n,
                actual: weights.len(),
            });
        }
        let mut w_sum = NeumaierSum::new();
        for &w in weights {
            if !w.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "PtdfMatrix::shift_distributed_slack",
                    value: w,
                });
            }
            w_sum.add(w);
        }
        if (w_sum.total() - 1.0).abs() > 1e-8 {
            return Err(DcopfError::InvalidParameter {
                name: "weights",
                detail: format!(
                    "distributed slack weights must sum to 1.0, got {}",
                    w_sum.total()
                ),
            });
        }
        let hw = self.matrix.matvec(weights)?;
        let raw = self.matrix.as_slice();
        let mut out = Vec::with_capacity(l * n);
        for ell in 0..l {
            let row = &raw[ell * n..(ell + 1) * n];
            let shift = hw[ell];
            for &v in row {
                out.push(v - shift);
            }
        }
        DenseMatrix::from_row_major(l, n, out)
    }
}

/// Handling policy for bridge (cut-edge / radial) lines whose N-1 outage islands the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BridgeLinePolicy {
    /// Mark bridge columns in `is_islanding`, set off-diagonal LODFs to `0.0` (diagonal `-1.0`),
    /// and exclude them from N-1 flow screening.
    MarkAndSkip,
    /// Return [`DcopfError::IslandingContingency`] if any bridge branch is encountered.
    ErrorOnBridge,
}

/// Configuration for exact N-1 LODF matrix calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodfConfig {
    /// Singularity threshold $\varepsilon_{\text{island}}$ for $|1 - (H_{k,i_k} - H_{k,j_k})|$ (default `1e-9`).
    pub island_tol: f64,
    /// Policy for bridge / radial branches.
    pub bridge_policy: BridgeLinePolicy,
}

impl Default for LodfConfig {
    fn default() -> Self {
        Self {
            island_tol: 1e-9,
            bridge_policy: BridgeLinePolicy::MarkAndSkip,
        }
    }
}

/// Detected N-1 post-contingency thermal limit violation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContingencyViolation {
    /// 0-based index of the monitored overloaded branch $\ell$.
    pub monitored_branch: usize,
    /// 0-based index of the outaged contingency branch $k$.
    pub outaged_branch: usize,
    /// Post-contingency active power flow $f_\ell^{(k)}$ in MW.
    pub post_flow_mw: f64,
    /// Emergency thermal rating $F_\ell^{\text{emerg}}$ in MW.
    pub limit_mw: f64,
    /// Positive overload amount $|f_\ell^{(k)}| - F_\ell^{\text{emerg}}$ in MW.
    pub violation_mw: f64,
}

/// Exact N-1 Line Outage Distribution Factor matrix $\text{LODF} \in \mathbb{R}^{L \times L}$.
#[derive(Debug, Clone)]
pub struct LodfMatrix {
    /// Dense $L \times L$ matrix where entry $(\ell, k)$ is $\text{LODF}_{\ell, k}$.
    pub matrix: DenseMatrix,
    /// Contiguous column-major copy of $\text{LODF}$ (`col k` at `k*L..(k+1)*L`)
    /// enabling cache-linear SIMD N-1 contingency screening and flow updates.
    col_major: Vec<f64>,
    /// Boolean flag per branch $k$: `true` iff removing branch $k$ disconnects (islands) the grid.
    pub is_islanding: Vec<bool>,
    /// Branch-to-branch self-PTDF $\Delta H_{k, k} = H_{k, i_k} - H_{k, j_k}$ per branch $k$.
    pub self_ptdf: Vec<f64>,
}

impl LodfMatrix {
    /// Computes exact N-1 LODF matrix from a precomputed [`PtdfMatrix`].
    pub fn compute(ptdf: &PtdfMatrix, config: &LodfConfig) -> Result<Self> {
        let l = ptdf.matrix.nrows();
        let n = ptdf.matrix.ncols();
        let raw_h = ptdf.matrix.as_slice();

        let (tarjan_bridge, _, _, _) =
            analyze_multigraph_topology(n, &ptdf.branch_endpoints, ptdf.slack_index);

        let mut is_islanding = vec![false; l];
        let mut self_ptdf = vec![0.0; l];
        let mut inv_denoms = vec![0.0; l];

        for k in 0..l {
            let (i_k, j_k) = ptdf.branch_endpoints[k];
            let dh_kk = raw_h[k * n + i_k] - raw_h[k * n + j_k];
            self_ptdf[k] = dh_kk;
            let denom = 1.0 - dh_kk;

            let islanding = tarjan_bridge[k] || denom.abs() <= config.island_tol;
            if islanding {
                if config.bridge_policy == BridgeLinePolicy::ErrorOnBridge {
                    return Err(DcopfError::IslandingContingency { branches: vec![k] });
                }
                is_islanding[k] = true;
            } else {
                inv_denoms[k] = 1.0 / denom;
            }
        }

        // Fill contiguous column-major buffer (parallelized across columns for large grids).
        let mut col_major = vec![0.0; l * l];
        let avail = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let num_threads = if l >= 96 { avail.min(l / 32).max(1) } else { 1 };

        if num_threads <= 1 {
            for k in 0..l {
                let col_k = &mut col_major[k * l..(k + 1) * l];
                if is_islanding[k] {
                    col_k[k] = -1.0;
                } else {
                    let (i_k, j_k) = ptdf.branch_endpoints[k];
                    let inv_d = inv_denoms[k];
                    for (ell, dst) in col_k.iter_mut().enumerate() {
                        let base = ell * n;
                        *dst = (raw_h[base + i_k] - raw_h[base + j_k]) * inv_d;
                    }
                    col_k[k] = -1.0;
                }
            }
        } else {
            let cols_per_thread = l.div_ceil(num_threads);
            let endpoints = &ptdf.branch_endpoints;
            let isl_ref = &is_islanding;
            let inv_ref = &inv_denoms;
            thread::scope(|scope| {
                for (tid, chunk) in col_major.chunks_mut(cols_per_thread * l).enumerate() {
                    let start_k = tid * cols_per_thread;
                    let count = chunk.len() / l;
                    scope.spawn(move || {
                        for local_k in 0..count {
                            let k = start_k + local_k;
                            let col_k = &mut chunk[local_k * l..(local_k + 1) * l];
                            if isl_ref[k] {
                                col_k[k] = -1.0;
                            } else {
                                let (i_k, j_k) = endpoints[k];
                                let inv_d = inv_ref[k];
                                for (ell, dst) in col_k.iter_mut().enumerate() {
                                    let base = ell * n;
                                    *dst = (raw_h[base + i_k] - raw_h[base + j_k]) * inv_d;
                                }
                                col_k[k] = -1.0;
                            }
                        }
                    });
                }
            });
        }

        // Transpose column-major buffer into public row-major DenseMatrix.
        let mut data = vec![0.0; l * l];
        for k in 0..l {
            let col_k = &col_major[k * l..(k + 1) * l];
            for (ell, &v) in col_k.iter().enumerate() {
                data[ell * l + k] = v;
            }
        }

        Ok(Self {
            matrix: DenseMatrix::from_row_major(l, l, data)?,
            col_major,
            is_islanding,
            self_ptdf,
        })
    }

    /// Zero-allocation OTDF row computation into caller-provided `out` (4x unrolled).
    pub(crate) fn otdf_row_into(
        &self,
        ptdf: &PtdfMatrix,
        monitored_branch: usize,
        outaged_branch: usize,
        out: &mut [f64],
    ) -> Result<f64> {
        let l = self.matrix.nrows();
        if monitored_branch >= l {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "branch",
                index: monitored_branch,
                len: l,
            });
        }
        if outaged_branch >= l {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "branch",
                index: outaged_branch,
                len: l,
            });
        }
        if self.is_islanding[outaged_branch] {
            return Err(DcopfError::IslandingContingency {
                branches: vec![outaged_branch],
            });
        }
        let lodf_lk = self.col_major[outaged_branch * l + monitored_branch];
        let h_l = ptdf.matrix.row_slice(monitored_branch)?;
        let h_k = ptdf.matrix.row_slice(outaged_branch)?;
        out.copy_from_slice(h_l);
        axpy_unrolled4(out, lodf_lk, h_k);
        Ok(lodf_lk)
    }

    /// Computes exact Outage Transfer Distribution Factor row $\text{OTDF}_{\ell, :}^{(k)} = \mathbf{h}_\ell + \text{LODF}_{\ell, k} \mathbf{h}_k$.
    pub fn otdf_row(
        &self,
        ptdf: &PtdfMatrix,
        monitored_branch: usize,
        outaged_branch: usize,
    ) -> Result<Vec<f64>> {
        let mut out = vec![0.0; ptdf.matrix.ncols()];
        let _ = self.otdf_row_into(ptdf, monitored_branch, outaged_branch, &mut out)?;
        Ok(out)
    }

    /// Evaluates post-contingency flows $\mathbf{f}^{(k)} = \mathbf{f}^0 + \text{LODF}_{:, k} f_k^0$
    /// for single-line outage `outaged_branch` using contiguous SIMD AXPY.
    pub fn post_contingency_flows(
        &self,
        base_flows_mw: &[f64],
        outaged_branch: usize,
    ) -> Result<Vec<f64>> {
        let l = self.matrix.nrows();
        if base_flows_mw.len() != l {
            return Err(DcopfError::DimensionMismatch {
                context: "LodfMatrix::post_contingency_flows",
                expected: l,
                actual: base_flows_mw.len(),
            });
        }
        if outaged_branch >= l {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "branch",
                index: outaged_branch,
                len: l,
            });
        }
        if self.is_islanding[outaged_branch] {
            return Err(DcopfError::IslandingContingency {
                branches: vec![outaged_branch],
            });
        }
        let fk0 = base_flows_mw[outaged_branch];
        let lodf_col = &self.col_major[outaged_branch * l..(outaged_branch + 1) * l];
        let mut out = base_flows_mw.to_vec();
        axpy_unrolled4(&mut out, fk0, lodf_col);
        out[outaged_branch] = 0.0;
        Ok(out)
    }

    /// Zero-allocation contingency screening using pre-flattened `emergency_limits_flat`
    /// (`f64::INFINITY` for unlimited branches) and reusable `violations` output buffer.
    pub(crate) fn screen_contingencies_flat_into(
        &self,
        base_flows_mw: &[f64],
        emergency_limits_flat: &[f64],
        contingencies: &[usize],
        violation_tol_mw: f64,
        violations: &mut Vec<ContingencyViolation>,
    ) -> Result<()> {
        let l = self.matrix.nrows();
        if base_flows_mw.len() != l || emergency_limits_flat.len() != l {
            return Err(DcopfError::DimensionMismatch {
                context: "LodfMatrix::screen_contingencies_flat_into",
                expected: l,
                actual: if base_flows_mw.len() != l {
                    base_flows_mw.len()
                } else {
                    emergency_limits_flat.len()
                },
            });
        }
        violations.clear();

        for &k in contingencies {
            if k >= l {
                return Err(DcopfError::IndexOutOfBounds {
                    entity: "contingency_branch",
                    index: k,
                    len: l,
                });
            }
            if self.is_islanding[k] {
                continue;
            }
            let fk0 = base_flows_mw[k];
            if fk0.abs() <= 1e-15 {
                continue;
            }
            let lodf_col = &self.col_major[k * l..(k + 1) * l];

            let mut ell = 0usize;
            while ell + 4 <= l {
                let p0 = base_flows_mw[ell] + lodf_col[ell] * fk0;
                let p1 = base_flows_mw[ell + 1] + lodf_col[ell + 1] * fk0;
                let p2 = base_flows_mw[ell + 2] + lodf_col[ell + 2] * fk0;
                let p3 = base_flows_mw[ell + 3] + lodf_col[ell + 3] * fk0;

                let e0 = p0.abs() - emergency_limits_flat[ell];
                let e1 = p1.abs() - emergency_limits_flat[ell + 1];
                let e2 = p2.abs() - emergency_limits_flat[ell + 2];
                let e3 = p3.abs() - emergency_limits_flat[ell + 3];

                if e0 > violation_tol_mw
                    || e1 > violation_tol_mw
                    || e2 > violation_tol_mw
                    || e3 > violation_tol_mw
                {
                    let cand = [
                        (ell, p0, e0),
                        (ell + 1, p1, e1),
                        (ell + 2, p2, e2),
                        (ell + 3, p3, e3),
                    ];
                    for (idx, post, excess) in cand {
                        if idx != k && excess > violation_tol_mw {
                            violations.push(ContingencyViolation {
                                monitored_branch: idx,
                                outaged_branch: k,
                                post_flow_mw: post,
                                limit_mw: emergency_limits_flat[idx],
                                violation_mw: excess,
                            });
                        }
                    }
                }
                ell += 4;
            }
            while ell < l {
                if ell != k {
                    let post = base_flows_mw[ell] + lodf_col[ell] * fk0;
                    let excess = post.abs() - emergency_limits_flat[ell];
                    if excess > violation_tol_mw {
                        violations.push(ContingencyViolation {
                            monitored_branch: ell,
                            outaged_branch: k,
                            post_flow_mw: post,
                            limit_mw: emergency_limits_flat[ell],
                            violation_mw: excess,
                        });
                    }
                }
                ell += 1;
            }
        }

        violations.sort_by(|a, b| {
            b.violation_mw
                .total_cmp(&a.violation_mw)
                .then_with(|| a.monitored_branch.cmp(&b.monitored_branch))
                .then_with(|| a.outaged_branch.cmp(&b.outaged_branch))
        });
        Ok(())
    }

    /// Screens all non-islanding contingencies in `contingencies` against `emergency_limits_mw`,
    /// returning violations sorted descending by `violation_mw`.
    /// Uses contiguous column-major LODF slices with 4x unrolled screening for cache-linear speed.
    pub fn screen_contingencies(
        &self,
        base_flows_mw: &[f64],
        emergency_limits_mw: &[Option<f64>],
        contingencies: &[usize],
        violation_tol_mw: f64,
    ) -> Result<Vec<ContingencyViolation>> {
        let l = self.matrix.nrows();
        if base_flows_mw.len() != l || emergency_limits_mw.len() != l {
            return Err(DcopfError::DimensionMismatch {
                context: "LodfMatrix::screen_contingencies",
                expected: l,
                actual: if base_flows_mw.len() != l {
                    base_flows_mw.len()
                } else {
                    emergency_limits_mw.len()
                },
            });
        }
        let mut limits_flat = vec![f64::INFINITY; l];
        for (ell, &lim_opt) in emergency_limits_mw.iter().enumerate() {
            if let Some(lim) = lim_opt {
                limits_flat[ell] = lim;
            }
        }
        let mut violations = Vec::new();
        self.screen_contingencies_flat_into(
            base_flows_mw,
            &limits_flat,
            contingencies,
            violation_tol_mw,
            &mut violations,
        )?;
        Ok(violations)
    }
}

/// Generalized N-k Line Outage Distribution Factor (GLODF) result for simultaneous outage set $\mathcal{K}$.
#[derive(Debug, Clone)]
pub struct GlodfResult {
    /// Simultaneous outaged branch indices $\mathcal{K}$.
    pub outaged_branches: Vec<usize>,
    /// $L \times |\mathcal{K}|$ GLODF matrix $\mathbf{L}_{\mathcal{L}, \mathcal{K}}$.
    pub matrix: DenseMatrix,
    /// Condition indicator (minimum pivot magnitude of $I_m - \mathbf{H}_{\mathcal{K}, \mathcal{K}}^\Delta$).
    pub min_pivot_abs: f64,
}

/// Computes Generalized N-k LODF via the Woodbury identity for simultaneous branch outages `outaged_branches`.
pub fn compute_glodf(
    ptdf: &PtdfMatrix,
    outaged_branches: &[usize],
    island_tol: f64,
) -> Result<GlodfResult> {
    let l = ptdf.matrix.nrows();
    let n = ptdf.matrix.ncols();
    let m = outaged_branches.len();
    if m == 0 {
        return Ok(GlodfResult {
            outaged_branches: Vec::new(),
            matrix: DenseMatrix::zeros(l, 0),
            min_pivot_abs: 1.0,
        });
    }

    let mut seen = HashSet::with_capacity(m);
    for &k in outaged_branches {
        if k >= l {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "outaged_branch",
                index: k,
                len: l,
            });
        }
        if !seen.insert(k) {
            return Err(DcopfError::DuplicateId {
                entity: "outaged_branch",
                id: k,
            });
        }
    }

    let raw_h = ptdf.matrix.as_slice();

    // Form M^T where M_{s, t} = delta_{s, t} - (H_{k_s, i_{k_t}} - H_{k_s, j_{k_t}}).
    // Row ell of L_{L, K} satisfies M^T * l_ell = (H_{ell, K}^Delta)^T.
    let mut m_trans_data = vec![0.0; m * m];
    for s in 0..m {
        let ks = outaged_branches[s];
        for t in 0..m {
            let kt = outaged_branches[t];
            let (i_t, j_t) = ptdf.branch_endpoints[kt];
            let dh_st = raw_h[ks * n + i_t] - raw_h[ks * n + j_t];
            let m_st = if s == t { 1.0 - dh_st } else { -dh_st };
            // Store transpose at (t, s).
            m_trans_data[t * m + s] = m_st;
        }
    }
    let m_trans = DenseMatrix::from_row_major(m, m, m_trans_data)?;

    let mut rhs_cols = Vec::with_capacity(l);
    for ell in 0..l {
        let mut rhs = Vec::with_capacity(m);
        for &kt in outaged_branches {
            let (i_t, j_t) = ptdf.branch_endpoints[kt];
            rhs.push(raw_h[ell * n + i_t] - raw_h[ell * n + j_t]);
        }
        rhs_cols.push(rhs);
    }

    let (sol_rows, min_pivot_abs) = match m_trans.solve_lu_multi(&rhs_cols, island_tol) {
        Ok(res) => res,
        Err(DcopfError::SingularMatrix { .. }) => {
            return Err(DcopfError::IslandingContingency {
                branches: outaged_branches.to_vec(),
            });
        }
        Err(err) => return Err(err),
    };

    if min_pivot_abs <= island_tol {
        return Err(DcopfError::IslandingContingency {
            branches: outaged_branches.to_vec(),
        });
    }

    let mut data = vec![0.0; l * m];
    for (ell, row) in sol_rows.iter().enumerate() {
        for (t, &val) in row.iter().enumerate() {
            data[ell * m + t] = val;
        }
    }
    // Enforce exact -I_m on outaged rows.
    for (s, &ks) in outaged_branches.iter().enumerate() {
        for t in 0..m {
            data[ks * m + t] = if s == t { -1.0 } else { 0.0 };
        }
    }

    Ok(GlodfResult {
        outaged_branches: outaged_branches.to_vec(),
        matrix: DenseMatrix::from_row_major(l, m, data)?,
        min_pivot_abs,
    })
}
