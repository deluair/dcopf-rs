//! Exact Locational Marginal Price ($\text{LMP} = \text{Energy} + \text{Congestion} + \text{Loss}$)
//! decomposition, reference-bus invariance transformations, and market settlement /
//! merchandising surplus (congestion rent) accounting (Schweppe et al., 1988; Hogan, 1992;
//! Litvinov et al., 2004).

use crate::error::{DcopfError, Result};
use crate::linalg::{dot_unrolled4, NeumaierSum};
use crate::network::PowerGrid;
use crate::ptdf::{LodfMatrix, PtdfMatrix};

/// Reference hub choice for splitting total nodal LMP into System Energy and Congestion components.
///
/// Total $\text{LMP}_i$ is mathematically invariant to this choice; only the constant offset
/// between $\lambda_{\text{energy}}$ and $\lambda_i^{\text{cong}}$ changes.
#[derive(Debug, Clone, PartialEq)]
pub enum ReferenceHub {
    /// Use the grid's designated slack bus $r$ ($\lambda_r^{\text{cong}} = 0$).
    SlackBus,
    /// Use the distributed load-weighted hub $w_i = P_{d,i} / \sum_j P_{d,j}$ ($\sum_i w_i \lambda_i^{\text{cong}} = 0$).
    LoadWeightedHub,
    /// Use an explicit normalized weight vector $\mathbf{w} \in \mathbb{R}^N$ with $\sum_i w_i = 1$.
    CustomWeights(Vec<f64>),
}

/// Loss component treatment in LMP decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossModel {
    /// Exact lossless DC-OPF ($\lambda_i^{\text{loss}} \equiv 0$, required for exact DC-OPF parity).
    Lossless,
    /// Optional first-order linearized marginal loss factor from branch resistances $r_\ell$.
    LinearizedMarginalLoss,
}

/// Decomposed Locational Marginal Price at a single bus $i \in \mathcal{N}$ (\$/MWh).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BusLmp {
    /// External bus ID.
    pub bus_id: usize,
    /// 0-based bus index.
    pub bus_index: usize,
    /// Total Locational Marginal Price $\text{LMP}_i = \lambda_{\text{energy}} + \lambda_i^{\text{cong}} + \lambda_i^{\text{loss}}$ (\$/MWh).
    pub total: f64,
    /// System marginal energy component $\lambda_{\text{energy}}$ (\$/MWh).
    pub energy: f64,
    /// Transmission congestion component $\lambda_i^{\text{cong}}$ (\$/MWh).
    pub congestion: f64,
    /// Marginal loss component $\lambda_i^{\text{loss}}$ (\$/MWh; `0.0` in lossless DC-OPF).
    pub loss: f64,
}

/// Active (binding) base-case or N-1 contingency transmission constraint and its exact dual shadow price.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BindingConstraint {
    /// 0-based index of the monitored congested branch $\ell$.
    pub monitored_branch: usize,
    /// `None` for a base-case thermal limit; `Some(k)` for N-1 contingency outage of branch $k$.
    pub contingency_branch: Option<usize>,
    /// Active power flow at optimality ($f_\ell^*$ or $f_\ell^{(k)*}$) in MW.
    pub flow_mw: f64,
    /// Active thermal rating ($F_\ell^{\max}$ or $F_\ell^{\text{emerg}}$) in MW.
    pub limit_mw: f64,
    /// Positive-direction shadow price $\mu^+ \ge 0$ (\$/MWh; binds when $f = +F$).
    pub mu_pos: f64,
    /// Negative-direction shadow price $\mu^- \ge 0$ (\$/MWh; binds when $f = -F$).
    pub mu_neg: f64,
}

/// Nodal market financial settlement and congestion rent (merchandising surplus) verification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarketSettlement {
    /// Total load payment $\sum_i \text{LMP}_i P_{d,i}$ (\$/h).
    pub total_load_payment: f64,
    /// Total generator revenue $\sum_g \text{LMP}_{b(g)} p_g^*$ (\$/h).
    pub total_generator_revenue: f64,
    /// Total generation production cost $\sum_g C_g(p_g^*)$ (\$/h).
    pub total_production_cost: f64,
    /// Aggregate generator producer surplus (revenue minus production cost, \$/h).
    pub producer_surplus: f64,
    /// Merchandising surplus (congestion rent) computed from nodal settlement ($\sum_i \text{LMP}_i P_{d,i} - \sum_g \text{LMP}_{b(g)} p_g^*$, \$/h).
    pub merchandising_surplus_settlement: f64,
    /// Merchandising surplus computed independently from binding transmission shadow prices $\sum (\mu^+ + \mu^-) F$ (\$/h).
    pub merchandising_surplus_shadow: f64,
    /// Absolute discrepancy $|\text{MS}_{\text{settlement}} - \text{MS}_{\text{shadow}}|$ (\$/h).
    pub settlement_identity_error: f64,
}

/// Complete bus-by-bus LMP decomposition and market settlement summary.
#[derive(Debug, Clone, PartialEq)]
pub struct LmpDecomposition {
    /// Reference hub used for the energy/congestion split.
    pub reference_hub: ReferenceHub,
    /// Loss model applied.
    pub loss_model: LossModel,
    /// System energy component $\lambda_{\text{energy}}$ (\$/MWh).
    pub system_energy_price: f64,
    /// Per-bus decomposed LMP records (length $N$).
    pub bus_lmps: Vec<BusLmp>,
    /// Binding base-case and N-1 contingency constraints contributing to congestion.
    pub binding_constraints: Vec<BindingConstraint>,
    /// Load-weighted average LMP across all buses (\$/MWh).
    pub load_weighted_lmp: f64,
    /// Minimum nodal LMP across the grid (\$/MWh).
    pub min_lmp: f64,
    /// Maximum nodal LMP across the grid (\$/MWh).
    pub max_lmp: f64,
    /// Market settlement and congestion rent audit.
    pub settlement: MarketSettlement,
}

/// Structured input payload for [`decompose_lmp`].
#[derive(Debug, Clone)]
pub struct LmpInput<'a> {
    /// Power transmission grid.
    pub grid: &'a PowerGrid,
    /// Precomputed exact PTDF matrix.
    pub ptdf: &'a PtdfMatrix,
    /// Optional precomputed N-1 LODF matrix (required when any N-1 contingency constraint binds).
    pub lodf: Option<&'a LodfMatrix>,
    /// System energy shadow price $\lambda_{\text{sys}}$ (\$/MWh).
    pub lambda_sys: f64,
    /// Active base-case and N-1 contingency transmission constraints.
    pub binding: &'a [BindingConstraint],
    /// Optimal generator active power dispatch $p_g^*$ (MW, length $G$).
    pub dispatch_mw: &'a [f64],
    /// Optimal total generation production cost (\$/h).
    pub total_cost: f64,
    /// Reference hub for splitting $\text{LMP}_i$ into Energy and Congestion components.
    pub hub: ReferenceHub,
    /// Loss component model (default `LossModel::Lossless`).
    pub loss_model: LossModel,
}

/// Internal implementation supporting explicit hourly demand, load-shedding, and storage injections
/// without cloning [`PowerGrid`].
pub(crate) fn decompose_lmp_full(
    input: &LmpInput<'_>,
    demand_mw: &[f64],
    load_shed_mw: &[f64],
    storage_net_inj_mw: Option<&[f64]>,
) -> Result<LmpDecomposition> {
    let bus_map = input.grid.bus_index_map()?;
    let gen_bus_idx: Vec<usize> = input
        .grid
        .generators
        .iter()
        .filter(|g| g.in_service)
        .map(|g| bus_map[&g.bus_id])
        .collect();
    let mut otdf_buf = vec![0.0; input.grid.buses.len()];
    decompose_lmp_precomputed(
        input,
        &gen_bus_idx,
        demand_mw,
        load_shed_mw,
        storage_net_inj_mw,
        &mut otdf_buf,
    )
}

/// Hot-path LMP decomposition reusing precomputed `gen_bus_idx` and flat `otdf_buf`
/// (zero HashMap / OTDF allocations per hour in 8,760-hour parallel dispatch).
pub(crate) fn decompose_lmp_precomputed(
    input: &LmpInput<'_>,
    gen_bus_idx: &[usize],
    demand_mw: &[f64],
    load_shed_mw: &[f64],
    storage_net_inj_mw: Option<&[f64]>,
    otdf_buf: &mut [f64],
) -> Result<LmpDecomposition> {
    let n = input.grid.buses.len();
    let l = input.ptdf.matrix.nrows();
    if input.ptdf.matrix.ncols() != n {
        return Err(DcopfError::DimensionMismatch {
            context: "lmp::decompose_lmp (ptdf cols vs buses)",
            expected: n,
            actual: input.ptdf.matrix.ncols(),
        });
    }
    if demand_mw.len() != n {
        return Err(DcopfError::DimensionMismatch {
            context: "lmp::decompose_lmp (demand length)",
            expected: n,
            actual: demand_mw.len(),
        });
    }
    if load_shed_mw.len() != n {
        return Err(DcopfError::DimensionMismatch {
            context: "lmp::decompose_lmp (load_shed length)",
            expected: n,
            actual: load_shed_mw.len(),
        });
    }
    if !input.lambda_sys.is_finite() || !input.total_cost.is_finite() {
        return Err(DcopfError::NonFiniteValue {
            context: "lmp::decompose_lmp",
            value: if !input.lambda_sys.is_finite() {
                input.lambda_sys
            } else {
                input.total_cost
            },
        });
    }

    if input.dispatch_mw.len() != gen_bus_idx.len() {
        return Err(DcopfError::DimensionMismatch {
            context: "lmp::decompose_lmp (dispatch length)",
            expected: gen_bus_idx.len(),
            actual: input.dispatch_mw.len(),
        });
    }

    // 1. Compute slack-referenced congestion price per bus:
    //    lambda_i^{cong, slack} = -sum_{l} (mu_l^+ - mu_l^-) H_{l, i}
    //                             -sum_{l,k} (mu_{l,k}^+ - mu_{l,k}^-) OTDF_{l,i}^{(k)}
    let mut cong_slack = vec![0.0f64; n];
    let mut ms_shadow = NeumaierSum::new();

    for bc in input.binding {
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
                let h_row = input.ptdf.matrix.row_slice(bc.monitored_branch)?;
                crate::linalg::axpy_unrolled4(&mut cong_slack, -net_mu, h_row);
                let h_pshift = dot_unrolled4(h_row, &input.ptdf.p_shift_mw);
                let f_eff = bc.flow_mw - input.ptdf.f_shift_mw[bc.monitored_branch] + h_pshift;
                ms_shadow.add(net_mu * f_eff);
            }
            Some(k) => {
                let Some(lodf) = input.lodf else {
                    return Err(DcopfError::InvalidParameter {
                        name: "lodf",
                        detail: String::from(
                            "LodfMatrix is required to decompose LMP with binding N-1 constraints",
                        ),
                    });
                };
                let lodf_lk =
                    lodf.otdf_row_into(input.ptdf, bc.monitored_branch, k, &mut otdf_buf[..n])?;
                let otdf_row = &otdf_buf[..n];
                crate::linalg::axpy_unrolled4(&mut cong_slack, -net_mu, otdf_row);
                let o_pshift = dot_unrolled4(otdf_row, &input.ptdf.p_shift_mw);
                let f_shift_lk =
                    input.ptdf.f_shift_mw[bc.monitored_branch] + lodf_lk * input.ptdf.f_shift_mw[k];
                let f_eff = bc.flow_mw - f_shift_lk + o_pshift;
                ms_shadow.add(net_mu * f_eff);
            }
        }
    }

    // Exact lossless nodal LMPs (invariant to reference hub).
    let mut lossless_lmp = Vec::with_capacity(n);
    for &c_i in &cong_slack {
        lossless_lmp.push(input.lambda_sys + c_i);
    }

    // 2. Reference hub system energy price.
    let system_energy_price = match &input.hub {
        ReferenceHub::SlackBus => lossless_lmp[input.ptdf.slack_index],
        ReferenceHub::LoadWeightedHub => {
            let mut total_pd = NeumaierSum::new();
            let mut weighted = NeumaierSum::new();
            for (&pd, &lmp_i) in demand_mw.iter().zip(lossless_lmp.iter()) {
                let w = pd.max(0.0);
                total_pd.add(w);
                weighted.add(w * lmp_i);
            }
            let tot = total_pd.total();
            if tot > 0.0 {
                weighted.total() / tot
            } else {
                crate::linalg::sum_unrolled4(&lossless_lmp) / (n as f64)
            }
        }
        ReferenceHub::CustomWeights(w) => {
            if w.len() != n {
                return Err(DcopfError::DimensionMismatch {
                    context: "ReferenceHub::CustomWeights",
                    expected: n,
                    actual: w.len(),
                });
            }
            let mut s = NeumaierSum::new();
            for &wi in w {
                if !wi.is_finite() {
                    return Err(DcopfError::NonFiniteValue {
                        context: "ReferenceHub::CustomWeights",
                        value: wi,
                    });
                }
                s.add(wi);
            }
            if (s.total() - 1.0).abs() > 1e-8 {
                return Err(DcopfError::InvalidParameter {
                    name: "ReferenceHub::CustomWeights",
                    detail: format!("hub weights must sum to 1.0, got {}", s.total()),
                });
            }
            dot_unrolled4(w, &lossless_lmp)
        }
    };

    // 3. Optional linearized marginal loss component (Litvinov et al., 2004).
    let mut loss_component = vec![0.0; n];
    if input.loss_model == LossModel::LinearizedMarginalLoss {
        let mut p_inj = vec![0.0; n];
        for (&b_idx, &pg) in gen_bus_idx.iter().zip(input.dispatch_mw.iter()) {
            p_inj[b_idx] += pg;
        }
        if let Some(st_inj) = storage_net_inj_mw {
            for (i, &v) in st_inj.iter().enumerate() {
                p_inj[i] += v;
            }
        }
        for i in 0..n {
            p_inj[i] += load_shed_mw[i] - demand_mw[i];
        }
        let base_flows = input.ptdf.base_case_flows(&p_inj)?;
        let active_branches: Vec<_> = input
            .grid
            .branches
            .iter()
            .filter(|b| b.in_service)
            .collect();
        let shifted_h = match &input.hub {
            ReferenceHub::SlackBus => None,
            ReferenceHub::LoadWeightedHub => {
                let mut total_pd = NeumaierSum::new();
                for &pd in demand_mw {
                    total_pd.add(pd.max(0.0));
                }
                let tot = total_pd.total();
                let weights: Vec<f64> = if tot > 0.0 {
                    demand_mw.iter().map(|&pd| pd.max(0.0) / tot).collect()
                } else {
                    vec![1.0 / (n as f64); n]
                };
                Some(input.ptdf.shift_distributed_slack(&weights)?)
            }
            ReferenceHub::CustomWeights(w) => Some(input.ptdf.shift_distributed_slack(w)?),
        };
        let h_mat = shifted_h.as_ref().unwrap_or(&input.ptdf.matrix);
        let inv_base = 2.0 / input.grid.base_mva;
        for (i, lc) in loss_component.iter_mut().enumerate() {
            let mut lf = NeumaierSum::new();
            for (ell, br) in active_branches.iter().enumerate() {
                let h_li = h_mat.get(ell, i)?;
                lf.add(br.r_pu * base_flows[ell] * h_li);
            }
            *lc = -system_energy_price * (inv_base * lf.total());
        }
    }

    // 4. Assemble BusLmp records and summary stats.
    let mut bus_lmps = Vec::with_capacity(n);
    let mut min_lmp = f64::INFINITY;
    let mut max_lmp = f64::NEG_INFINITY;
    let mut lw_num = NeumaierSum::new();
    let mut lw_den = NeumaierSum::new();

    for i in 0..n {
        let energy = system_energy_price;
        let congestion = lossless_lmp[i] - system_energy_price;
        let loss = loss_component[i];
        let total = energy + congestion + loss;
        if total < min_lmp {
            min_lmp = total;
        }
        if total > max_lmp {
            max_lmp = total;
        }
        let served_pd = demand_mw[i] - load_shed_mw[i];
        if served_pd > 0.0 {
            lw_num.add(total * served_pd);
            lw_den.add(served_pd);
        }
        bus_lmps.push(BusLmp {
            bus_id: input.grid.buses[i].id,
            bus_index: i,
            total,
            energy,
            congestion,
            loss,
        });
    }

    let load_weighted_lmp = if lw_den.total() > 0.0 {
        lw_num.total() / lw_den.total()
    } else {
        bus_lmps.iter().map(|b| b.total).sum::<f64>() / (n as f64)
    };

    // 5. Market settlement & exact Hogan (1992) merchandising surplus audit.
    let mut total_load_payment = NeumaierSum::new();
    for i in 0..n {
        let served_pd = demand_mw[i] - load_shed_mw[i];
        total_load_payment.add(bus_lmps[i].total * served_pd);
    }
    let mut total_generator_revenue = NeumaierSum::new();
    for (&b_idx, &pg) in gen_bus_idx.iter().zip(input.dispatch_mw.iter()) {
        total_generator_revenue.add(bus_lmps[b_idx].total * pg);
    }
    let mut storage_revenue = NeumaierSum::new();
    if let Some(st_inj) = storage_net_inj_mw {
        for (i, &v) in st_inj.iter().enumerate() {
            storage_revenue.add(bus_lmps[i].total * v);
        }
    }

    let load_pay = total_load_payment.total();
    let gen_rev = total_generator_revenue.total();
    let ms_settlement = load_pay - gen_rev - storage_revenue.total();
    let ms_sh = ms_shadow.total();
    let identity_err = (ms_settlement - ms_sh).abs();

    let settlement = MarketSettlement {
        total_load_payment: load_pay,
        total_generator_revenue: gen_rev,
        total_production_cost: input.total_cost,
        producer_surplus: gen_rev - input.total_cost,
        merchandising_surplus_settlement: ms_settlement,
        merchandising_surplus_shadow: ms_sh,
        settlement_identity_error: identity_err,
    };

    Ok(LmpDecomposition {
        reference_hub: input.hub.clone(),
        loss_model: input.loss_model,
        system_energy_price,
        bus_lmps,
        binding_constraints: input.binding.to_vec(),
        load_weighted_lmp,
        min_lmp,
        max_lmp,
        settlement,
    })
}

/// Computes exact bus-by-bus LMP decomposition from system energy dual $\lambda_{\text{sys}}$,
/// binding transmission shadow prices, [`PtdfMatrix`], and optional [`LodfMatrix`].
pub fn decompose_lmp(input: &LmpInput<'_>) -> Result<LmpDecomposition> {
    let demand: Vec<f64> = input.grid.buses.iter().map(|b| b.pd_mw).collect();
    let zero_shed = vec![0.0; demand.len()];
    decompose_lmp_full(input, &demand, &zero_shed, None)
}

/// Independently verifies the Hogan (1992) merchandising surplus identity
/// $\sum_i \text{LMP}_i P_{d,i} - \sum_g \text{LMP}_{b(g)} p_g^* = \sum_{\text{active}} (\mu^+ + \mu^-) F$.
pub fn verify_merchandising_surplus(decomposition: &LmpDecomposition, tol: f64) -> Result<f64> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "tol",
            detail: format!("tolerance must be finite and >= 0, got {tol}"),
        });
    }
    let err = decomposition.settlement.settlement_identity_error;
    let scale = 1.0
        + decomposition
            .settlement
            .merchandising_surplus_settlement
            .abs()
            .max(decomposition.settlement.merchandising_surplus_shadow.abs());
    if err <= tol * scale {
        Ok(err)
    } else {
        Err(DcopfError::NumericalFailure {
            context: "lmp::verify_merchandising_surplus",
            residual: err,
        })
    }
}
