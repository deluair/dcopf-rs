//! Power transmission network data structures and topological validation.
//!
//! Represents buses, transmission lines and phase-shifting/tap-changing transformers,
//! generators with linear/piecewise-linear/quadratic convex cost models, optional
//! energy storage units, and full network validation invariants including graph
//! connectivity and Tarjan multigraph bridge-edge detection.

use std::collections::{HashMap, VecDeque};

use crate::error::{DcopfError, Result};

/// Electrical bus classification following IEEE/MATPOWER conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusType {
    /// Load bus (PQ, MATPOWER type 1).
    Pq,
    /// Generator voltage-controlled bus (PV, MATPOWER type 2).
    Pv,
    /// Reference / slack bus (VD, MATPOWER type 3; $\theta_r = 0$).
    Slack,
    /// Isolated / out-of-service bus (MATPOWER type 4).
    Isolated,
}

/// Transmission network bus (node).
#[derive(Debug, Clone, PartialEq)]
pub struct Bus {
    /// External bus identifier (e.g., 1-based IEEE bus number).
    pub id: usize,
    /// Human-readable bus name or area label.
    pub name: String,
    /// Bus electrical type.
    pub bus_type: BusType,
    /// Fixed active power demand $P_d$ in MW.
    pub pd_mw: f64,
    /// Base voltage magnitude in kV (informational; DC-OPF uses 1.0 p.u.).
    pub base_kv: f64,
    /// Area or zone identifier.
    pub area: u32,
}

/// Transmission branch (overhead line, cable, or tap/phase-shifting transformer).
#[derive(Debug, Clone, PartialEq)]
pub struct Branch {
    /// External branch identifier.
    pub id: usize,
    /// External from-bus ID ($i_\ell$).
    pub from_bus: usize,
    /// External to-bus ID ($j_\ell$).
    pub to_bus: usize,
    /// Series resistance $r_\ell$ in p.u. on `base_mva` (used only for optional linearized loss mode).
    pub r_pu: f64,
    /// Series reactance $x_\ell$ in p.u. on `base_mva` (must be finite and non-zero).
    pub x_pu: f64,
    /// Off-nominal transformer turns ratio $\tau_\ell$ (`0.0` or `1.0` denotes nominal unity tap).
    pub tap_ratio: f64,
    /// Transformer phase-shift angle $\phi_\ell$ in degrees (converted to radians internally).
    pub shift_deg: f64,
    /// Normal continuous thermal rating $F_\ell^{\max}$ in MW (`0.0` or `f64::INFINITY` means unlimited).
    pub rate_a_mw: f64,
    /// Short-term thermal rating in MW.
    pub rate_b_mw: f64,
    /// Emergency (N-1 contingency) thermal rating $F_\ell^{\text{emerg}}$ in MW.
    pub rate_c_mw: f64,
    /// Branch operational status (`true` = in service).
    pub in_service: bool,
}

impl Branch {
    /// Effective off-nominal tap ratio ($\tau_\ell = 1.0$ when `tap_ratio == 0.0`).
    #[inline]
    #[must_use]
    pub fn effective_tap(&self) -> f64 {
        if self.tap_ratio == 0.0 {
            1.0
        } else {
            self.tap_ratio
        }
    }

    /// Effective DC branch susceptance $b_\ell = 1 / (\tau_\ell x_\ell)$ in p.u.
    #[inline]
    #[must_use]
    pub fn dc_susceptance_pu(&self, ignore_tap_ratios: bool) -> f64 {
        let tap = if ignore_tap_ratios {
            1.0
        } else {
            self.effective_tap()
        };
        1.0 / (tap * self.x_pu)
    }

    /// Effective normal thermal limit in MW (`None` if unlimited).
    #[inline]
    #[must_use]
    pub fn normal_limit_mw(&self) -> Option<f64> {
        if self.rate_a_mw > 0.0 && self.rate_a_mw.is_finite() {
            Some(self.rate_a_mw)
        } else {
            None
        }
    }

    /// Effective N-1 emergency thermal limit in MW (falls back `rate_c -> rate_b -> rate_a`).
    #[inline]
    #[must_use]
    pub fn emergency_limit_mw(&self) -> Option<f64> {
        [self.rate_c_mw, self.rate_b_mw, self.rate_a_mw]
            .into_iter()
            .find(|&r| r > 0.0 && r.is_finite())
    }
}

/// Single marginal cost block of a convex piecewise-linear generation cost curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiecewiseSegment {
    /// Block width $\bar{p}_{g,s} > 0$ in MW.
    pub width_mw: f64,
    /// Constant marginal cost $c_{g,s}$ in \$/MWh over this block.
    pub marginal_cost: f64,
}

/// Convex generation production cost specification $C_g(p_g)$ (\$/h).
#[derive(Debug, Clone, PartialEq)]
pub enum CostCurve {
    /// Linear cost $C_g(p) = c_1 p + c_0$.
    Linear {
        /// Constant marginal cost $c_1$ (\$/MWh).
        c1: f64,
        /// Fixed no-load cost $c_0$ (\$/h).
        c0: f64,
    },
    /// Convex quadratic cost $C_g(p) = c_2 p^2 + c_1 p + c_0$ ($c_2 \ge 0$),
    /// linearized via convex secant blocks inside LP formulations.
    Quadratic {
        /// Quadratic coefficient $c_2 \ge 0$ (\$/$\text{MW}^2\text{h}$).
        c2: f64,
        /// Linear coefficient $c_1$ (\$/MWh).
        c1: f64,
        /// Constant no-load term $c_0$ (\$/h).
        c0: f64,
    },
    /// Explicit convex piecewise-linear cost with non-decreasing segment marginal costs.
    PiecewiseLinear {
        /// Base cost $C_g(p_{\min})$ (\$/h) at minimum output.
        cost_at_pmin: f64,
        /// Ordered non-decreasing marginal cost segments.
        segments: Vec<PiecewiseSegment>,
    },
}

impl CostCurve {
    /// Evaluates exact cost $C_g(p)$ (\$/h) at active output `p_mw` given `p_min_mw`.
    #[must_use]
    pub fn evaluate(&self, p_mw: f64, p_min_mw: f64) -> f64 {
        match self {
            Self::Linear { c1, c0 } => c1 * p_mw + c0,
            Self::Quadratic { c2, c1, c0 } => (c2 * p_mw + c1) * p_mw + c0,
            Self::PiecewiseLinear {
                cost_at_pmin,
                segments,
            } => {
                let mut rem = (p_mw - p_min_mw).max(0.0);
                let mut total = *cost_at_pmin;
                for seg in segments {
                    let take = rem.min(seg.width_mw);
                    total += take * seg.marginal_cost;
                    rem -= take;
                    if rem <= 0.0 {
                        break;
                    }
                }
                total
            }
        }
    }

    /// Validates convexity and finiteness of cost coefficients.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Linear { c1, c0 } => {
                if !c1.is_finite() || !c0.is_finite() {
                    return Err(DcopfError::NonFiniteValue {
                        context: "CostCurve::Linear",
                        value: if !c1.is_finite() { *c1 } else { *c0 },
                    });
                }
                Ok(())
            }
            Self::Quadratic { c2, c1, c0 } => {
                if !c2.is_finite() || !c1.is_finite() || !c0.is_finite() {
                    return Err(DcopfError::NonFiniteValue {
                        context: "CostCurve::Quadratic",
                        value: if !c2.is_finite() {
                            *c2
                        } else if !c1.is_finite() {
                            *c1
                        } else {
                            *c0
                        },
                    });
                }
                if *c2 < 0.0 {
                    return Err(DcopfError::InvalidParameter {
                        name: "cost.c2",
                        detail: format!(
                            "quadratic cost coefficient must be >= 0 for convexity, got {c2}"
                        ),
                    });
                }
                Ok(())
            }
            Self::PiecewiseLinear {
                cost_at_pmin,
                segments,
            } => {
                if !cost_at_pmin.is_finite() {
                    return Err(DcopfError::NonFiniteValue {
                        context: "CostCurve::PiecewiseLinear.cost_at_pmin",
                        value: *cost_at_pmin,
                    });
                }
                let mut prev_mc = f64::NEG_INFINITY;
                for seg in segments {
                    if !seg.width_mw.is_finite() || !seg.marginal_cost.is_finite() {
                        return Err(DcopfError::NonFiniteValue {
                            context: "CostCurve::PiecewiseLinear.segment",
                            value: if !seg.width_mw.is_finite() {
                                seg.width_mw
                            } else {
                                seg.marginal_cost
                            },
                        });
                    }
                    if seg.width_mw < 0.0 {
                        return Err(DcopfError::InvalidParameter {
                            name: "segment.width_mw",
                            detail: format!(
                                "piecewise segment width must be >= 0, got {}",
                                seg.width_mw
                            ),
                        });
                    }
                    if seg.marginal_cost + 1e-12 < prev_mc {
                        return Err(DcopfError::InvalidParameter {
                            name: "segment.marginal_cost",
                            detail: format!(
                                "piecewise cost must be convex (non-decreasing slopes), saw {} after {}",
                                seg.marginal_cost, prev_mc
                            ),
                        });
                    }
                    prev_mc = seg.marginal_cost;
                }
                Ok(())
            }
        }
    }
}

/// Generating unit attached to a transmission bus.
#[derive(Debug, Clone, PartialEq)]
pub struct Generator {
    /// External generator identifier.
    pub id: usize,
    /// External bus ID where this unit injects power.
    pub bus_id: usize,
    /// Optional technology or fuel label (e.g., `"NG_CC"`, `"BIT"`, `"SUN"`, `"WND"`).
    pub fuel_type: String,
    /// Minimum active power output $P_g^{\min}$ in MW.
    pub p_min_mw: f64,
    /// Maximum active power output $P_g^{\max}$ in MW.
    pub p_max_mw: f64,
    /// Maximum upward ramp rate $R_g^{\text{up}}$ in MW/h (`f64::INFINITY` if unconstrained).
    pub ramp_up_mw_per_h: f64,
    /// Maximum downward ramp rate $R_g^{\text{down}}$ in MW/h (`f64::INFINITY` if unconstrained).
    pub ramp_down_mw_per_h: f64,
    /// Convex generation cost function.
    pub cost: CostCurve,
    /// Operational commitment status (`true` = online).
    pub in_service: bool,
}

/// Grid-scale battery / pumped-hydro energy storage unit for multi-period SC-DCOPF.
#[derive(Debug, Clone, PartialEq)]
pub struct StorageUnit {
    /// External storage unit identifier.
    pub id: usize,
    /// External bus ID where this storage unit connects.
    pub bus_id: usize,
    /// Maximum charging power in MW.
    pub p_charge_max_mw: f64,
    /// Maximum discharging power in MW.
    pub p_discharge_max_mw: f64,
    /// Minimum state of charge $E^{\min}$ in MWh.
    pub e_min_mwh: f64,
    /// Maximum state of charge $E^{\max}$ in MWh.
    pub e_max_mwh: f64,
    /// Initial state of charge $E_{-1}$ in MWh.
    pub e_init_mwh: f64,
    /// Charging efficiency $\eta_c \in (0, 1]$.
    pub eta_charge: f64,
    /// Discharging efficiency $\eta_d \in (0, 1]$.
    pub eta_discharge: f64,
    /// Self-discharge rate $\gamma_s \in [0, 1)$ per hour.
    pub self_discharge_per_h: f64,
    /// Marginal throughput cycling cost (\$/MWh).
    pub variable_cost_per_mwh: f64,
}

/// Summary statistics of a [`PowerGrid`].
#[derive(Debug, Clone, PartialEq)]
pub struct GridSummary {
    /// Grid name or identifier.
    pub name: String,
    /// Number of buses $N$.
    pub num_buses: usize,
    /// Number of in-service branches $L$.
    pub num_branches: usize,
    /// Number of in-service generators $G$.
    pub num_generators: usize,
    /// System MVA base.
    pub base_mva: f64,
    /// Total active power demand (MW).
    pub total_demand_mw: f64,
    /// Total online maximum generation capacity (MW).
    pub total_capacity_mw: f64,
    /// External ID of the designated slack bus.
    pub slack_bus_id: usize,
}

/// Graph connectivity and bridge-line topological inspection report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopologyReport {
    /// Number of connected components.
    pub num_components: usize,
    /// True iff the graph is a single connected component.
    pub is_connected: bool,
    /// 0-based indices (among in-service branches) of cut-edges (bridge lines) whose N-1 outage islands the grid.
    pub bridge_branches: Vec<usize>,
    /// Number of parallel multi-circuit branch corridors.
    pub parallel_corridors: usize,
}

/// Iterative Tarjan bridge-edge detector and connected-component analyzer for undirected multigraphs.
///
/// Properly treats parallel edges between the same bus pair as distinct edge IDs so
/// neither circuit of a parallel corridor is misclassified as a bridge.
/// Returns `(is_bridge, num_components, reachable_from_root, parallel_corridors)`.
pub(crate) fn analyze_multigraph_topology(
    num_nodes: usize,
    edges: &[(usize, usize)],
    root: usize,
) -> (Vec<bool>, usize, usize, usize) {
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_nodes];
    let mut corridor_counts: HashMap<(usize, usize), usize> = HashMap::new();
    for (edge_idx, &(u, v)) in edges.iter().enumerate() {
        adj[u].push((v, edge_idx));
        adj[v].push((u, edge_idx));
        let key = if u < v { (u, v) } else { (v, u) };
        *corridor_counts.entry(key).or_insert(0) += 1;
    }
    let parallel_corridors = corridor_counts.values().filter(|&&c| c >= 2).count();

    // BFS reachability from root to count reachable buses.
    let mut reachable_from_root = 0usize;
    if root < num_nodes {
        let mut seen = vec![false; num_nodes];
        let mut queue = VecDeque::new();
        seen[root] = true;
        queue.push_back(root);
        while let Some(u) = queue.pop_front() {
            reachable_from_root += 1;
            for &(v, _) in &adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    queue.push_back(v);
                }
            }
        }
    }

    // Iterative Tarjan bridge-finding DFS across all components.
    let mut disc = vec![0usize; num_nodes];
    let mut low = vec![0usize; num_nodes];
    let mut is_bridge = vec![false; edges.len()];
    let mut timer = 0usize;
    let mut num_components = 0usize;

    // Frame: (node, parent_node, parent_edge_id, next_adj_index)
    let mut stack: Vec<(usize, Option<usize>, Option<usize>, usize)> = Vec::new();

    for start in 0..num_nodes {
        if disc[start] != 0 {
            continue;
        }
        num_components += 1;
        timer += 1;
        disc[start] = timer;
        low[start] = timer;
        stack.push((start, None, None, 0));

        while let Some((u, parent_node, parent_edge, adj_idx)) = stack.pop() {
            if adj_idx < adj[u].len() {
                let (v, edge_id) = adj[u][adj_idx];
                stack.push((u, parent_node, parent_edge, adj_idx + 1));

                if Some(edge_id) == parent_edge {
                    continue;
                }
                if disc[v] == 0 {
                    timer += 1;
                    disc[v] = timer;
                    low[v] = timer;
                    stack.push((v, Some(u), Some(edge_id), 0));
                } else if disc[v] < low[u] {
                    low[u] = disc[v];
                }
            } else if let (Some(p), Some(pe)) = (parent_node, parent_edge) {
                if low[u] < low[p] {
                    low[p] = low[u];
                }
                if low[u] > disc[p] {
                    is_bridge[pe] = true;
                }
            }
        }
    }

    (
        is_bridge,
        num_components,
        reachable_from_root,
        parallel_corridors,
    )
}

/// Complete power transmission grid model.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerGrid {
    /// Descriptive dataset name (e.g., `"IEEE 14-bus"`).
    pub name: String,
    /// Per-unit MVA base (standard: `100.0`).
    pub base_mva: f64,
    /// Network buses.
    pub buses: Vec<Bus>,
    /// Transmission lines and transformers.
    pub branches: Vec<Branch>,
    /// Generating units.
    pub generators: Vec<Generator>,
    /// Optional grid-scale energy storage units.
    pub storage: Vec<StorageUnit>,
}

impl PowerGrid {
    /// Builds a lookup table mapping external bus IDs to contiguous 0-based indices.
    pub fn bus_index_map(&self) -> Result<HashMap<usize, usize>> {
        let mut map = HashMap::with_capacity(self.buses.len());
        for (idx, bus) in self.buses.iter().enumerate() {
            if map.insert(bus.id, idx).is_some() {
                return Err(DcopfError::DuplicateId {
                    entity: "bus",
                    id: bus.id,
                });
            }
        }
        Ok(map)
    }

    /// Returns the 0-based index of the unique slack bus.
    pub fn slack_bus_index(&self) -> Result<usize> {
        let mut slack_idx = None;
        let mut count = 0usize;
        for (idx, bus) in self.buses.iter().enumerate() {
            if bus.bus_type == BusType::Slack {
                slack_idx = Some(idx);
                count += 1;
            }
        }
        match (count, slack_idx) {
            (1, Some(i)) => Ok(i),
            _ => Err(DcopfError::InvalidSlackBus { slack_count: count }),
        }
    }

    /// Computes total nodal active load $\sum_i P_{d,i}$ in MW.
    #[must_use]
    pub fn total_demand_mw(&self) -> f64 {
        self.buses.iter().map(|b| b.pd_mw).sum()
    }

    /// Computes total in-service maximum generation capacity $\sum_g P_g^{\max}$ in MW.
    #[must_use]
    pub fn total_capacity_mw(&self) -> f64 {
        self.generators
            .iter()
            .filter(|g| g.in_service)
            .map(|g| g.p_max_mw)
            .sum()
    }

    /// Validates all numeric parameters, bus/branch/generator/storage references, slack uniqueness,
    /// graph connectivity, and Tarjan bridge-edge topology.
    pub fn validate(&self) -> Result<TopologyReport> {
        if !self.base_mva.is_finite() || self.base_mva <= 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "base_mva",
                detail: format!("base_mva must be finite and > 0, got {}", self.base_mva),
            });
        }
        if self.buses.is_empty() {
            return Err(DcopfError::InvalidParameter {
                name: "buses",
                detail: String::from("power grid must contain at least one bus"),
            });
        }
        let bus_map = self.bus_index_map()?;
        let slack_idx = self.slack_bus_index()?;

        for bus in &self.buses {
            if !bus.pd_mw.is_finite() || !bus.base_kv.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "Bus",
                    value: if !bus.pd_mw.is_finite() {
                        bus.pd_mw
                    } else {
                        bus.base_kv
                    },
                });
            }
        }

        let mut active_edges: Vec<(usize, usize)> = Vec::new();
        for br in &self.branches {
            if !br.in_service {
                continue;
            }
            let Some(&u) = bus_map.get(&br.from_bus) else {
                return Err(DcopfError::InvalidParameter {
                    name: "branch.from_bus",
                    detail: format!("branch {} references unknown bus {}", br.id, br.from_bus),
                });
            };
            let Some(&v) = bus_map.get(&br.to_bus) else {
                return Err(DcopfError::InvalidParameter {
                    name: "branch.to_bus",
                    detail: format!("branch {} references unknown bus {}", br.id, br.to_bus),
                });
            };
            if u == v {
                return Err(DcopfError::InvalidParameter {
                    name: "branch.self_loop",
                    detail: format!("branch {} is a self-loop on bus {}", br.id, br.from_bus),
                });
            }
            if !br.x_pu.is_finite()
                || br.x_pu.abs() < 1e-12
                || (br.effective_tap() * br.x_pu).abs() < 1e-12
            {
                return Err(DcopfError::InvalidParameter {
                    name: "branch.x_pu",
                    detail: format!(
                        "branch {} has zero, underflowing, or non-finite effective reactance (x_pu={}, tap={})",
                        br.id, br.x_pu, br.tap_ratio
                    ),
                });
            }
            if !br.r_pu.is_finite() || !br.tap_ratio.is_finite() || !br.shift_deg.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "Branch",
                    value: if !br.r_pu.is_finite() {
                        br.r_pu
                    } else if !br.tap_ratio.is_finite() {
                        br.tap_ratio
                    } else {
                        br.shift_deg
                    },
                });
            }
            if br.tap_ratio < 0.0 {
                return Err(DcopfError::InvalidParameter {
                    name: "branch.tap_ratio",
                    detail: format!("branch {} has negative tap ratio {}", br.id, br.tap_ratio),
                });
            }
            if br.rate_a_mw.is_nan()
                || br.rate_b_mw.is_nan()
                || br.rate_c_mw.is_nan()
                || br.rate_a_mw < 0.0
                || br.rate_b_mw < 0.0
                || br.rate_c_mw < 0.0
            {
                return Err(DcopfError::InvalidParameter {
                    name: "branch.rate_mw",
                    detail: format!("branch {} has negative or NaN thermal rating", br.id),
                });
            }
            active_edges.push((u, v));
        }

        for gen in &self.generators {
            if !bus_map.contains_key(&gen.bus_id) {
                return Err(DcopfError::InvalidParameter {
                    name: "generator.bus_id",
                    detail: format!("generator {} references unknown bus {}", gen.id, gen.bus_id),
                });
            }
            if !gen.p_min_mw.is_finite() || !gen.p_max_mw.is_finite() || gen.p_min_mw > gen.p_max_mw
            {
                return Err(DcopfError::InvalidParameter {
                    name: "generator.bounds",
                    detail: format!(
                        "generator {} has invalid bounds [{}, {}]",
                        gen.id, gen.p_min_mw, gen.p_max_mw
                    ),
                });
            }
            if gen.ramp_up_mw_per_h.is_nan()
                || gen.ramp_down_mw_per_h.is_nan()
                || gen.ramp_up_mw_per_h < 0.0
                || gen.ramp_down_mw_per_h < 0.0
            {
                return Err(DcopfError::InvalidParameter {
                    name: "generator.ramps",
                    detail: format!("generator {} has negative or NaN ramp rate", gen.id),
                });
            }
            gen.cost.validate()?;
        }

        for st in &self.storage {
            if !bus_map.contains_key(&st.bus_id) {
                return Err(DcopfError::InvalidParameter {
                    name: "storage.bus_id",
                    detail: format!("storage {} references unknown bus {}", st.id, st.bus_id),
                });
            }
            if !st.p_charge_max_mw.is_finite()
                || !st.p_discharge_max_mw.is_finite()
                || !st.e_min_mwh.is_finite()
                || !st.e_max_mwh.is_finite()
                || !st.e_init_mwh.is_finite()
                || !st.eta_charge.is_finite()
                || !st.eta_discharge.is_finite()
                || !st.self_discharge_per_h.is_finite()
                || !st.variable_cost_per_mwh.is_finite()
            {
                return Err(DcopfError::NonFiniteValue {
                    context: "StorageUnit",
                    value: f64::NAN,
                });
            }
            if st.p_charge_max_mw < 0.0
                || st.p_discharge_max_mw < 0.0
                || st.e_min_mwh > st.e_max_mwh
                || st.eta_charge <= 0.0
                || st.eta_charge > 1.0
                || st.eta_discharge <= 0.0
                || st.eta_discharge > 1.0
                || st.self_discharge_per_h < 0.0
                || st.self_discharge_per_h >= 1.0
            {
                return Err(DcopfError::InvalidParameter {
                    name: "storage",
                    detail: format!("storage {} has invalid physical parameters", st.id),
                });
            }
        }

        let (is_bridge, num_components, reachable, parallel_corridors) =
            analyze_multigraph_topology(self.buses.len(), &active_edges, slack_idx);
        if num_components > 1 || reachable != self.buses.len() {
            return Err(DcopfError::DisconnectedGrid {
                components: num_components,
                reachable_buses: reachable,
                total_buses: self.buses.len(),
            });
        }

        let bridge_branches: Vec<usize> = is_bridge
            .into_iter()
            .enumerate()
            .filter_map(|(idx, b)| if b { Some(idx) } else { None })
            .collect();

        Ok(TopologyReport {
            num_components,
            is_connected: true,
            bridge_branches,
            parallel_corridors,
        })
    }

    /// Produces a compact [`GridSummary`] descriptor.
    pub fn summary(&self) -> Result<GridSummary> {
        let slack_idx = self.slack_bus_index()?;
        Ok(GridSummary {
            name: self.name.clone(),
            num_buses: self.buses.len(),
            num_branches: self.branches.iter().filter(|b| b.in_service).count(),
            num_generators: self.generators.iter().filter(|g| g.in_service).count(),
            base_mva: self.base_mva,
            total_demand_mw: self.total_demand_mw(),
            total_capacity_mw: self.total_capacity_mw(),
            slack_bus_id: self.buses[slack_idx].id,
        })
    }
}
