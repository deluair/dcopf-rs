//! Built-in IEEE 14-, 30-, and 118-bus standard transmission test networks,
//! deterministic synthetic 300-bus grid builder, and real EIA Form 860/923 fleet calibration.
//!
//! Network parameters (bus loads, base kV, slack bus, branch reactances/resistances,
//! off-nominal transformer tap ratios, phase-shift angles, and generator bounds) match
//! the canonical University of Washington Power Systems Test Case Archive and MATPOWER
//! (`case14`, `case30`, `case118`) specifications exactly.

use std::collections::HashSet;

use crate::error::{DcopfError, Result};
use crate::io::EiaFleetSummary;
use crate::network::{Branch, Bus, BusType, CostCurve, Generator, PowerGrid};
use crate::rng::Xoshiro256PlusPlus;

/// Built-in standard and synthetic power grid benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StandardGrid {
    /// IEEE 14-bus transmission system (14 buses, 20 branches, 5 generators).
    Ieee14,
    /// IEEE 30-bus transmission system (30 buses, 41 branches, 6 generators).
    Ieee30,
    /// IEEE 118-bus transmission system (118 buses, 186 branches, 54 generators).
    Ieee118,
    /// Deterministic synthetic 300-bus multi-area transmission system.
    Synthetic300,
}

impl StandardGrid {
    /// Canonical lowercase identifier string (e.g., `"ieee14"`, `"ieee30"`, `"ieee118"`, `"synthetic300"`).
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Ieee14 => "ieee14",
            Self::Ieee30 => "ieee30",
            Self::Ieee118 => "ieee118",
            Self::Synthetic300 => "synthetic300",
        }
    }

    /// Parses a grid identifier string (case-insensitive).
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ieee14" | "ieee-14" | "case14" | "14" => Ok(Self::Ieee14),
            "ieee30" | "ieee-30" | "case30" | "30" => Ok(Self::Ieee30),
            "ieee118" | "ieee-118" | "case118" | "118" => Ok(Self::Ieee118),
            "synthetic300" | "synthetic-300" | "300" | "grid300" => Ok(Self::Synthetic300),
            other => Err(DcopfError::InvalidParameter {
                name: "grid",
                detail: format!(
                    "unknown grid '{other}'; expected one of ieee14, ieee30, ieee118, synthetic300"
                ),
            }),
        }
    }
}

/// Configuration for the deterministic synthetic 300-bus transmission grid generator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyntheticGridConfig {
    /// Deterministic PRNG seed for [`crate::rng::Xoshiro256PlusPlus`].
    pub seed: u64,
    /// Number of buses (default `300`).
    pub num_buses: usize,
    /// Number of regional interconnection areas (default `3`).
    pub num_areas: usize,
    /// Number of dispatchable generating units (default `69`).
    pub num_generators: usize,
    /// System base MVA (default `100.0`).
    pub base_mva: f64,
    /// Target reserve margin ratio $\sum P_{\max} / \sum P_d$ (default `1.35`).
    pub reserve_margin: f64,
}

impl Default for SyntheticGridConfig {
    fn default() -> Self {
        Self {
            seed: 2026_0300,
            num_buses: 300,
            num_areas: 3,
            num_generators: 69,
            base_mva: 100.0,
            reserve_margin: 1.35,
        }
    }
}

/// Loads one of the built-in standard or default synthetic transmission networks.
pub fn load_standard_grid(grid: StandardGrid) -> Result<PowerGrid> {
    match grid {
        StandardGrid::Ieee14 => ieee14(),
        StandardGrid::Ieee30 => ieee30(),
        StandardGrid::Ieee118 => ieee118(),
        StandardGrid::Synthetic300 => synthetic_grid_300(&SyntheticGridConfig::default()),
    }
}

type BusRow = (usize, &'static str, BusType, f64, f64, u32);
type BranchRow = (usize, usize, f64, f64, f64, f64, f64, f64, f64);
type GenRow = (usize, &'static str, f64, f64, f64, f64);

fn build_from_tables(
    name: &str,
    base_mva: f64,
    bus_rows: &[BusRow],
    branch_rows: &[BranchRow],
    gen_rows: &[GenRow],
) -> Result<PowerGrid> {
    let buses = bus_rows
        .iter()
        .map(|&(id, bname, btype, pd_mw, base_kv, area)| Bus {
            id,
            name: String::from(bname),
            bus_type: btype,
            pd_mw,
            base_kv,
            area,
        })
        .collect();

    let branches = branch_rows
        .iter()
        .enumerate()
        .map(
            |(
                idx,
                &(from_bus, to_bus, r_pu, x_pu, tap_ratio, shift_deg, rate_a, rate_b, rate_c),
            )| {
                Branch {
                    id: idx + 1,
                    from_bus,
                    to_bus,
                    r_pu,
                    x_pu,
                    tap_ratio,
                    shift_deg,
                    rate_a_mw: rate_a,
                    rate_b_mw: rate_b,
                    rate_c_mw: rate_c,
                    in_service: true,
                }
            },
        )
        .collect();

    let generators = gen_rows
        .iter()
        .enumerate()
        .map(
            |(idx, &(bus_id, fuel, p_min_mw, p_max_mw, ramp_mw_h, mc))| Generator {
                id: idx + 1,
                bus_id,
                fuel_type: String::from(fuel),
                p_min_mw,
                p_max_mw,
                ramp_up_mw_per_h: ramp_mw_h,
                ramp_down_mw_per_h: ramp_mw_h,
                cost: CostCurve::Linear { c1: mc, c0: 0.0 },
                in_service: true,
            },
        )
        .collect();

    let grid = PowerGrid {
        name: String::from(name),
        base_mva,
        buses,
        branches,
        generators,
        storage: Vec::new(),
    };
    let _ = grid.validate()?;
    Ok(grid)
}

const IEEE14_BUSES: &[BusRow] = &[
    (1, "Bus 1 HV", BusType::Slack, 0.0, 138.0, 1),
    (2, "Bus 2 HV", BusType::Pv, 21.7, 138.0, 1),
    (3, "Bus 3 HV", BusType::Pv, 94.2, 138.0, 1),
    (4, "Bus 4 HV", BusType::Pq, 47.8, 138.0, 1),
    (5, "Bus 5 HV", BusType::Pq, 7.6, 138.0, 1),
    (6, "Bus 6 LV", BusType::Pv, 11.2, 69.0, 1),
    (7, "Bus 7 ZV", BusType::Pq, 0.0, 13.8, 1),
    (8, "Bus 8 TV", BusType::Pv, 0.0, 18.0, 1),
    (9, "Bus 9 LV", BusType::Pq, 29.5, 69.0, 1),
    (10, "Bus 10 LV", BusType::Pq, 9.0, 69.0, 1),
    (11, "Bus 11 LV", BusType::Pq, 3.5, 69.0, 1),
    (12, "Bus 12 LV", BusType::Pq, 6.1, 69.0, 1),
    (13, "Bus 13 LV", BusType::Pq, 13.5, 69.0, 1),
    (14, "Bus 14 LV", BusType::Pq, 14.9, 69.0, 1),
];

const IEEE14_BRANCHES: &[BranchRow] = &[
    (1, 2, 0.01938, 0.05917, 0.0, 0.0, 120.0, 138.0, 150.0),
    (1, 5, 0.05403, 0.22304, 0.0, 0.0, 85.0, 98.0, 110.0),
    (2, 3, 0.04699, 0.19797, 0.0, 0.0, 85.0, 98.0, 110.0),
    (2, 4, 0.05811, 0.17632, 0.0, 0.0, 85.0, 98.0, 110.0),
    (2, 5, 0.05695, 0.17388, 0.0, 0.0, 85.0, 98.0, 110.0),
    (3, 4, 0.06701, 0.17103, 0.0, 0.0, 85.0, 98.0, 110.0),
    (4, 5, 0.01335, 0.04211, 0.0, 0.0, 85.0, 98.0, 110.0),
    (4, 7, 0.0, 0.20912, 0.978, 0.0, 65.0, 75.0, 85.0),
    (4, 9, 0.0, 0.55618, 0.969, 0.0, 65.0, 75.0, 85.0),
    (5, 6, 0.0, 0.25202, 0.932, 0.0, 65.0, 75.0, 85.0),
    (6, 11, 0.09498, 0.1989, 0.0, 0.0, 50.0, 58.0, 65.0),
    (6, 12, 0.12291, 0.25581, 0.0, 0.0, 50.0, 58.0, 65.0),
    (6, 13, 0.06615, 0.13027, 0.0, 0.0, 50.0, 58.0, 65.0),
    (7, 8, 0.0, 0.17615, 0.0, 0.0, 65.0, 75.0, 85.0),
    (7, 9, 0.0, 0.11001, 0.0, 0.0, 65.0, 75.0, 85.0),
    (9, 10, 0.03181, 0.0845, 0.0, 0.0, 50.0, 58.0, 65.0),
    (9, 14, 0.12711, 0.27038, 0.0, 0.0, 50.0, 58.0, 65.0),
    (10, 11, 0.08205, 0.19207, 0.0, 0.0, 50.0, 58.0, 65.0),
    (12, 13, 0.22092, 0.19988, 0.0, 0.0, 50.0, 58.0, 65.0),
    (13, 14, 0.17093, 0.34802, 0.0, 0.0, 50.0, 58.0, 65.0),
];

const IEEE14_GENS: &[GenRow] = &[
    (1, "NG_CC", 0.0, 332.4, 150.0, 20.0),
    (2, "COAL", 0.0, 140.0, 75.0, 28.5),
    (3, "NG_CT", 0.0, 100.0, 80.0, 38.0),
    (6, "NG_CT", 0.0, 100.0, 80.0, 41.0),
    (8, "DFO", 0.0, 100.0, 90.0, 44.5),
];

const IEEE30_BUSES: &[BusRow] = &[
    (1, "Bus 1", BusType::Slack, 0.0, 135.0, 1),
    (2, "Bus 2", BusType::Pv, 21.7, 135.0, 1),
    (3, "Bus 3", BusType::Pq, 2.4, 135.0, 1),
    (4, "Bus 4", BusType::Pq, 7.6, 135.0, 1),
    (5, "Bus 5", BusType::Pq, 0.0, 135.0, 1),
    (6, "Bus 6", BusType::Pq, 0.0, 135.0, 1),
    (7, "Bus 7", BusType::Pq, 22.8, 135.0, 1),
    (8, "Bus 8", BusType::Pq, 30.0, 135.0, 1),
    (9, "Bus 9", BusType::Pq, 0.0, 135.0, 1),
    (10, "Bus 10", BusType::Pq, 5.8, 135.0, 3),
    (11, "Bus 11", BusType::Pq, 0.0, 135.0, 1),
    (12, "Bus 12", BusType::Pq, 11.2, 135.0, 2),
    (13, "Bus 13", BusType::Pv, 0.0, 135.0, 2),
    (14, "Bus 14", BusType::Pq, 6.2, 135.0, 2),
    (15, "Bus 15", BusType::Pq, 8.2, 135.0, 2),
    (16, "Bus 16", BusType::Pq, 3.5, 135.0, 2),
    (17, "Bus 17", BusType::Pq, 9.0, 135.0, 2),
    (18, "Bus 18", BusType::Pq, 3.2, 135.0, 2),
    (19, "Bus 19", BusType::Pq, 9.5, 135.0, 2),
    (20, "Bus 20", BusType::Pq, 2.2, 135.0, 2),
    (21, "Bus 21", BusType::Pq, 17.5, 135.0, 3),
    (22, "Bus 22", BusType::Pv, 0.0, 135.0, 3),
    (23, "Bus 23", BusType::Pv, 3.2, 135.0, 2),
    (24, "Bus 24", BusType::Pq, 8.7, 135.0, 3),
    (25, "Bus 25", BusType::Pq, 0.0, 135.0, 3),
    (26, "Bus 26", BusType::Pq, 3.5, 135.0, 3),
    (27, "Bus 27", BusType::Pv, 0.0, 135.0, 3),
    (28, "Bus 28", BusType::Pq, 0.0, 135.0, 1),
    (29, "Bus 29", BusType::Pq, 2.4, 135.0, 3),
    (30, "Bus 30", BusType::Pq, 10.6, 135.0, 3),
];

const IEEE30_BRANCHES: &[BranchRow] = &[
    (1, 2, 0.02, 0.06, 0.0, 0.0, 130.0, 130.0, 130.0),
    (1, 3, 0.05, 0.19, 0.0, 0.0, 130.0, 130.0, 130.0),
    (2, 4, 0.06, 0.17, 0.0, 0.0, 65.0, 65.0, 65.0),
    (3, 4, 0.01, 0.04, 0.0, 0.0, 130.0, 130.0, 130.0),
    (2, 5, 0.05, 0.2, 0.0, 0.0, 130.0, 130.0, 130.0),
    (2, 6, 0.06, 0.18, 0.0, 0.0, 65.0, 65.0, 65.0),
    (4, 6, 0.01, 0.04, 0.0, 0.0, 90.0, 90.0, 90.0),
    (5, 7, 0.05, 0.12, 0.0, 0.0, 70.0, 70.0, 70.0),
    (6, 7, 0.03, 0.08, 0.0, 0.0, 130.0, 130.0, 130.0),
    (6, 8, 0.01, 0.04, 0.0, 0.0, 32.0, 32.0, 32.0),
    (6, 9, 0.0, 0.21, 0.0, 0.0, 65.0, 65.0, 65.0),
    (6, 10, 0.0, 0.56, 0.0, 0.0, 32.0, 32.0, 32.0),
    (9, 11, 0.0, 0.21, 0.0, 0.0, 65.0, 65.0, 65.0),
    (9, 10, 0.0, 0.11, 0.0, 0.0, 65.0, 65.0, 65.0),
    (4, 12, 0.0, 0.26, 0.0, 0.0, 65.0, 65.0, 65.0),
    (12, 13, 0.0, 0.14, 0.0, 0.0, 65.0, 65.0, 65.0),
    (12, 14, 0.12, 0.26, 0.0, 0.0, 32.0, 32.0, 32.0),
    (12, 15, 0.07, 0.13, 0.0, 0.0, 32.0, 32.0, 32.0),
    (12, 16, 0.09, 0.2, 0.0, 0.0, 32.0, 32.0, 32.0),
    (14, 15, 0.22, 0.2, 0.0, 0.0, 16.0, 16.0, 16.0),
    (16, 17, 0.08, 0.19, 0.0, 0.0, 16.0, 16.0, 16.0),
    (15, 18, 0.11, 0.22, 0.0, 0.0, 16.0, 16.0, 16.0),
    (18, 19, 0.06, 0.13, 0.0, 0.0, 16.0, 16.0, 16.0),
    (19, 20, 0.03, 0.07, 0.0, 0.0, 32.0, 32.0, 32.0),
    (10, 20, 0.09, 0.21, 0.0, 0.0, 32.0, 32.0, 32.0),
    (10, 17, 0.03, 0.08, 0.0, 0.0, 32.0, 32.0, 32.0),
    (10, 21, 0.03, 0.07, 0.0, 0.0, 32.0, 32.0, 32.0),
    (10, 22, 0.07, 0.15, 0.0, 0.0, 32.0, 32.0, 32.0),
    (21, 22, 0.01, 0.02, 0.0, 0.0, 32.0, 32.0, 32.0),
    (15, 23, 0.1, 0.2, 0.0, 0.0, 16.0, 16.0, 16.0),
    (22, 24, 0.12, 0.18, 0.0, 0.0, 16.0, 16.0, 16.0),
    (23, 24, 0.13, 0.27, 0.0, 0.0, 16.0, 16.0, 16.0),
    (24, 25, 0.19, 0.33, 0.0, 0.0, 16.0, 16.0, 16.0),
    (25, 26, 0.25, 0.38, 0.0, 0.0, 16.0, 16.0, 16.0),
    (25, 27, 0.11, 0.21, 0.0, 0.0, 16.0, 16.0, 16.0),
    (28, 27, 0.0, 0.4, 0.0, 0.0, 65.0, 65.0, 65.0),
    (27, 29, 0.22, 0.42, 0.0, 0.0, 16.0, 16.0, 16.0),
    (27, 30, 0.32, 0.6, 0.0, 0.0, 16.0, 16.0, 16.0),
    (29, 30, 0.24, 0.45, 0.0, 0.0, 16.0, 16.0, 16.0),
    (8, 28, 0.06, 0.2, 0.0, 0.0, 32.0, 32.0, 32.0),
    (6, 28, 0.02, 0.06, 0.0, 0.0, 32.0, 32.0, 32.0),
];

const IEEE30_GENS: &[GenRow] = &[
    (1, "NG_CC", 0.0, 80.0, 40.0, 36.0),
    (2, "COAL", 0.0, 80.0, 40.0, 31.5),
    (22, "NG_CT", 0.0, 50.0, 25.0, 41.25),
    (27, "NG_CC", 0.0, 55.0, 27.5, 37.087),
    (23, "NG_CT", 0.0, 30.0, 15.0, 37.5),
    (13, "DFO", 0.0, 40.0, 20.0, 40.0),
];

const IEEE118_BUSES: &[BusRow] = &[
    (1, "Riversde V2", BusType::Pv, 51.0, 138.0, 1),
    (2, "Pokagon V2", BusType::Pq, 20.0, 138.0, 1),
    (3, "HickryCk V2", BusType::Pq, 39.0, 138.0, 1),
    (4, "NwCarlsl V2", BusType::Pv, 39.0, 138.0, 1),
    (5, "Olive V2", BusType::Pq, 0.0, 138.0, 1),
    (6, "Kankakee V2", BusType::Pv, 52.0, 138.0, 1),
    (7, "JacksnRd V2", BusType::Pq, 19.0, 138.0, 1),
    (8, "Olive V1", BusType::Pv, 28.0, 345.0, 1),
    (9, "Bequine V1", BusType::Pq, 0.0, 345.0, 1),
    (10, "Breed V1", BusType::Pv, 0.0, 345.0, 1),
    (11, "SouthBnd V2", BusType::Pq, 70.0, 138.0, 1),
    (12, "TwinBrch V2", BusType::Pv, 47.0, 138.0, 1),
    (13, "Concord V2", BusType::Pq, 34.0, 138.0, 1),
    (14, "GoshenJt V2", BusType::Pq, 14.0, 138.0, 1),
    (15, "FtWayne V2", BusType::Pv, 90.0, 138.0, 1),
    (16, "N. E. V2", BusType::Pq, 25.0, 138.0, 1),
    (17, "Sorenson V2", BusType::Pq, 11.0, 138.0, 1),
    (18, "McKinley V2", BusType::Pv, 60.0, 138.0, 1),
    (19, "Lincoln V2", BusType::Pv, 45.0, 138.0, 1),
    (20, "Adams V2", BusType::Pq, 18.0, 138.0, 1),
    (21, "Jay V2", BusType::Pq, 14.0, 138.0, 1),
    (22, "Randolph V2", BusType::Pq, 10.0, 138.0, 1),
    (23, "CollCrnr V2", BusType::Pq, 7.0, 138.0, 1),
    (24, "Trenton V2", BusType::Pv, 13.0, 138.0, 1),
    (25, "TannrsCk V2", BusType::Pv, 0.0, 138.0, 1),
    (26, "TannrsCk V1", BusType::Pv, 0.0, 345.0, 1),
    (27, "Madison V2", BusType::Pv, 71.0, 138.0, 1),
    (28, "Mullin V2", BusType::Pq, 17.0, 138.0, 1),
    (29, "Grant V2", BusType::Pq, 24.0, 138.0, 1),
    (30, "Sorenson V1", BusType::Pq, 0.0, 345.0, 1),
    (31, "DeerCrk V2", BusType::Pv, 43.0, 138.0, 1),
    (32, "Delaware V2", BusType::Pv, 59.0, 138.0, 1),
    (33, "Haviland V2", BusType::Pq, 23.0, 138.0, 2),
    (34, "Rockhill V2", BusType::Pv, 59.0, 138.0, 2),
    (35, "WestLima V2", BusType::Pq, 33.0, 138.0, 2),
    (36, "Sterling V2", BusType::Pv, 31.0, 138.0, 2),
    (37, "EastLima V2", BusType::Pq, 0.0, 138.0, 2),
    (38, "EastLima V1", BusType::Pq, 0.0, 345.0, 2),
    (39, "NwLibrty V2", BusType::Pq, 27.0, 138.0, 2),
    (40, "West End V2", BusType::Pv, 66.0, 138.0, 2),
    (41, "S.Tiffin V2", BusType::Pq, 37.0, 138.0, 2),
    (42, "Howard V2", BusType::Pv, 96.0, 138.0, 2),
    (43, "S.Kenton V2", BusType::Pq, 18.0, 138.0, 2),
    (44, "WMVernon V2", BusType::Pq, 16.0, 138.0, 2),
    (45, "N.Newark V2", BusType::Pq, 53.0, 138.0, 2),
    (46, "W.Lancst V2", BusType::Pv, 28.0, 138.0, 2),
    (47, "Crooksvl V2", BusType::Pq, 34.0, 138.0, 2),
    (48, "Zanesvll V2", BusType::Pq, 20.0, 138.0, 2),
    (49, "Philo V2", BusType::Pv, 87.0, 138.0, 2),
    (50, "WCambrdg V2", BusType::Pq, 17.0, 138.0, 2),
    (51, "Newcmrst V2", BusType::Pq, 17.0, 138.0, 2),
    (52, "SCoshoct V2", BusType::Pq, 18.0, 138.0, 2),
    (53, "Wooster V2", BusType::Pq, 23.0, 138.0, 2),
    (54, "Torrey V2", BusType::Pv, 113.0, 138.0, 2),
    (55, "Wagenhls V2", BusType::Pv, 63.0, 138.0, 2),
    (56, "Sunnysde V2", BusType::Pv, 84.0, 138.0, 2),
    (57, "WNwPhil1 V2", BusType::Pq, 12.0, 138.0, 2),
    (58, "WNwPhil2 V2", BusType::Pq, 12.0, 138.0, 2),
    (59, "Tidd V2", BusType::Pv, 277.0, 138.0, 2),
    (60, "SWKammer V2", BusType::Pq, 78.0, 138.0, 2),
    (61, "W.Kammer V2", BusType::Pv, 0.0, 138.0, 2),
    (62, "Natrium V2", BusType::Pv, 77.0, 138.0, 2),
    (63, "Tidd V1", BusType::Pq, 0.0, 345.0, 2),
    (64, "Kammer V1", BusType::Pq, 0.0, 345.0, 2),
    (65, "Muskngum V1", BusType::Pv, 0.0, 345.0, 2),
    (66, "Muskngum V2", BusType::Pv, 39.0, 138.0, 2),
    (67, "Summerfl V2", BusType::Pq, 28.0, 138.0, 2),
    (68, "Sporn V1", BusType::Pq, 0.0, 345.0, 2),
    (69, "Sporn V2", BusType::Slack, 0.0, 138.0, 2),
    (70, "Portsmth V2", BusType::Pv, 66.0, 138.0, 2),
    (71, "NPortsmt V2", BusType::Pq, 0.0, 138.0, 2),
    (72, "Hillsbro V2", BusType::Pv, 12.0, 138.0, 2),
    (73, "Sargents V2", BusType::Pv, 6.0, 138.0, 2),
    (74, "Bellefnt V2", BusType::Pv, 68.0, 138.0, 3),
    (75, "SthPoint V2", BusType::Pq, 47.0, 138.0, 3),
    (76, "Darrah V2", BusType::Pv, 68.0, 138.0, 3),
    (77, "Turner V2", BusType::Pv, 61.0, 138.0, 3),
    (78, "Chemical V2", BusType::Pq, 71.0, 138.0, 3),
    (79, "CapitlHl V2", BusType::Pq, 39.0, 138.0, 3),
    (80, "CabinCrk V2", BusType::Pv, 130.0, 138.0, 3),
    (81, "Kanawha V1", BusType::Pq, 0.0, 345.0, 3),
    (82, "Logan V2", BusType::Pq, 54.0, 138.0, 3),
    (83, "Sprigg V2", BusType::Pq, 20.0, 138.0, 3),
    (84, "BetsyLne V2", BusType::Pq, 11.0, 138.0, 3),
    (85, "BeaverCk V2", BusType::Pv, 24.0, 138.0, 3),
    (86, "Hazard V2", BusType::Pq, 21.0, 138.0, 3),
    (87, "Pinevlle V3", BusType::Pv, 0.0, 161.0, 3),
    (88, "Fremont V2", BusType::Pq, 48.0, 138.0, 3),
    (89, "ClinchRv V2", BusType::Pv, 0.0, 138.0, 3),
    (90, "Holston V2", BusType::Pv, 163.0, 138.0, 3),
    (91, "HolstonT V2", BusType::Pv, 10.0, 138.0, 3),
    (92, "Saltvlle V2", BusType::Pv, 65.0, 138.0, 3),
    (93, "Tazewell V2", BusType::Pq, 12.0, 138.0, 3),
    (94, "Switchbk V2", BusType::Pq, 30.0, 138.0, 3),
    (95, "Caldwell V2", BusType::Pq, 42.0, 138.0, 3),
    (96, "Baileysv V2", BusType::Pq, 38.0, 138.0, 3),
    (97, "Sundial V2", BusType::Pq, 15.0, 138.0, 3),
    (98, "Bradley V2", BusType::Pq, 34.0, 138.0, 3),
    (99, "Hinton V2", BusType::Pv, 42.0, 138.0, 3),
    (100, "Glen Lyn V2", BusType::Pv, 37.0, 138.0, 3),
    (101, "Wythe V2", BusType::Pq, 22.0, 138.0, 3),
    (102, "Smythe V2", BusType::Pq, 5.0, 138.0, 3),
    (103, "Claytor V2", BusType::Pv, 23.0, 138.0, 3),
    (104, "Hancock V2", BusType::Pv, 38.0, 138.0, 3),
    (105, "Roanoke V2", BusType::Pv, 31.0, 138.0, 3),
    (106, "Cloverdl V2", BusType::Pq, 43.0, 138.0, 3),
    (107, "Reusens V2", BusType::Pv, 50.0, 138.0, 3),
    (108, "Blaine V2", BusType::Pq, 2.0, 138.0, 3),
    (109, "Franklin V2", BusType::Pq, 8.0, 138.0, 3),
    (110, "Fieldale V2", BusType::Pv, 39.0, 138.0, 3),
    (111, "DanRiver V2", BusType::Pv, 0.0, 138.0, 3),
    (112, "Danville V2", BusType::Pv, 68.0, 138.0, 3),
    (113, "Deer Crk V2", BusType::Pv, 6.0, 138.0, 3),
    (114, "WMedford V2", BusType::Pq, 8.0, 138.0, 3),
    (115, "Medford V2", BusType::Pq, 22.0, 138.0, 3),
    (116, "KygerCrk V2", BusType::Pv, 184.0, 138.0, 3),
    (117, "Corey V2", BusType::Pq, 20.0, 138.0, 3),
    (118, "WHuntngd V2", BusType::Pq, 33.0, 138.0, 3),
];

const IEEE118_BRANCHES: &[BranchRow] = &[
    (1, 2, 0.0303, 0.0999, 0.0, 0.0, 200.0, 230.0, 260.0),
    (1, 3, 0.0129, 0.0424, 0.0, 0.0, 200.0, 230.0, 260.0),
    (4, 5, 0.00176, 0.00798, 0.0, 0.0, 200.0, 230.0, 260.0),
    (3, 5, 0.0241, 0.108, 0.0, 0.0, 200.0, 230.0, 260.0),
    (5, 6, 0.0119, 0.054, 0.0, 0.0, 200.0, 230.0, 260.0),
    (6, 7, 0.00459, 0.0208, 0.0, 0.0, 200.0, 230.0, 260.0),
    (8, 9, 0.00244, 0.0305, 0.0, 0.0, 500.0, 550.0, 600.0),
    (8, 5, 0.0, 0.0267, 0.985, 0.0, 360.0, 415.0, 450.0),
    (9, 10, 0.00258, 0.0322, 0.0, 0.0, 500.0, 550.0, 600.0),
    (4, 11, 0.0209, 0.0688, 0.0, 0.0, 200.0, 230.0, 260.0),
    (5, 11, 0.0203, 0.0682, 0.0, 0.0, 200.0, 230.0, 260.0),
    (11, 12, 0.00595, 0.0196, 0.0, 0.0, 200.0, 230.0, 260.0),
    (2, 12, 0.0187, 0.0616, 0.0, 0.0, 200.0, 230.0, 260.0),
    (3, 12, 0.0484, 0.16, 0.0, 0.0, 200.0, 230.0, 260.0),
    (7, 12, 0.00862, 0.034, 0.0, 0.0, 200.0, 230.0, 260.0),
    (11, 13, 0.02225, 0.0731, 0.0, 0.0, 200.0, 230.0, 260.0),
    (12, 14, 0.0215, 0.0707, 0.0, 0.0, 200.0, 230.0, 260.0),
    (13, 15, 0.0744, 0.2444, 0.0, 0.0, 200.0, 230.0, 260.0),
    (14, 15, 0.0595, 0.195, 0.0, 0.0, 200.0, 230.0, 260.0),
    (12, 16, 0.0212, 0.0834, 0.0, 0.0, 200.0, 230.0, 260.0),
    (15, 17, 0.0132, 0.0437, 0.0, 0.0, 200.0, 230.0, 260.0),
    (16, 17, 0.0454, 0.1801, 0.0, 0.0, 200.0, 230.0, 260.0),
    (17, 18, 0.0123, 0.0505, 0.0, 0.0, 200.0, 230.0, 260.0),
    (18, 19, 0.01119, 0.0493, 0.0, 0.0, 200.0, 230.0, 260.0),
    (19, 20, 0.0252, 0.117, 0.0, 0.0, 200.0, 230.0, 260.0),
    (15, 19, 0.012, 0.0394, 0.0, 0.0, 200.0, 230.0, 260.0),
    (20, 21, 0.0183, 0.0849, 0.0, 0.0, 200.0, 230.0, 260.0),
    (21, 22, 0.0209, 0.097, 0.0, 0.0, 200.0, 230.0, 260.0),
    (22, 23, 0.0342, 0.159, 0.0, 0.0, 200.0, 230.0, 260.0),
    (23, 24, 0.0135, 0.0492, 0.0, 0.0, 200.0, 230.0, 260.0),
    (23, 25, 0.0156, 0.08, 0.0, 0.0, 200.0, 230.0, 260.0),
    (26, 25, 0.0, 0.0382, 0.96, 0.0, 360.0, 415.0, 450.0),
    (25, 27, 0.0318, 0.163, 0.0, 0.0, 200.0, 230.0, 260.0),
    (27, 28, 0.01913, 0.0855, 0.0, 0.0, 200.0, 230.0, 260.0),
    (28, 29, 0.0237, 0.0943, 0.0, 0.0, 200.0, 230.0, 260.0),
    (30, 17, 0.0, 0.0388, 0.96, 0.0, 360.0, 415.0, 450.0),
    (8, 30, 0.00431, 0.0504, 0.0, 0.0, 360.0, 415.0, 450.0),
    (26, 30, 0.00799, 0.086, 0.0, 0.0, 360.0, 415.0, 450.0),
    (17, 31, 0.0474, 0.1563, 0.0, 0.0, 200.0, 230.0, 260.0),
    (29, 31, 0.0108, 0.0331, 0.0, 0.0, 200.0, 230.0, 260.0),
    (23, 32, 0.0317, 0.1153, 0.0, 0.0, 200.0, 230.0, 260.0),
    (31, 32, 0.0298, 0.0985, 0.0, 0.0, 200.0, 230.0, 260.0),
    (27, 32, 0.0229, 0.0755, 0.0, 0.0, 200.0, 230.0, 260.0),
    (15, 33, 0.038, 0.1244, 0.0, 0.0, 200.0, 230.0, 260.0),
    (19, 34, 0.0752, 0.247, 0.0, 0.0, 200.0, 230.0, 260.0),
    (35, 36, 0.00224, 0.0102, 0.0, 0.0, 200.0, 230.0, 260.0),
    (35, 37, 0.011, 0.0497, 0.0, 0.0, 200.0, 230.0, 260.0),
    (33, 37, 0.0415, 0.142, 0.0, 0.0, 200.0, 230.0, 260.0),
    (34, 36, 0.00871, 0.0268, 0.0, 0.0, 200.0, 230.0, 260.0),
    (34, 37, 0.00256, 0.0094, 0.0, 0.0, 200.0, 230.0, 260.0),
    (38, 37, 0.0, 0.0375, 0.935, 0.0, 360.0, 415.0, 450.0),
    (37, 39, 0.0321, 0.106, 0.0, 0.0, 200.0, 230.0, 260.0),
    (37, 40, 0.0593, 0.168, 0.0, 0.0, 200.0, 230.0, 260.0),
    (30, 38, 0.00464, 0.054, 0.0, 0.0, 360.0, 415.0, 450.0),
    (39, 40, 0.0184, 0.0605, 0.0, 0.0, 200.0, 230.0, 260.0),
    (40, 41, 0.0145, 0.0487, 0.0, 0.0, 200.0, 230.0, 260.0),
    (40, 42, 0.0555, 0.183, 0.0, 0.0, 200.0, 230.0, 260.0),
    (41, 42, 0.041, 0.135, 0.0, 0.0, 200.0, 230.0, 260.0),
    (43, 44, 0.0608, 0.2454, 0.0, 0.0, 200.0, 230.0, 260.0),
    (34, 43, 0.0413, 0.1681, 0.0, 0.0, 200.0, 230.0, 260.0),
    (44, 45, 0.0224, 0.0901, 0.0, 0.0, 200.0, 230.0, 260.0),
    (45, 46, 0.04, 0.1356, 0.0, 0.0, 200.0, 230.0, 260.0),
    (46, 47, 0.038, 0.127, 0.0, 0.0, 200.0, 230.0, 260.0),
    (46, 48, 0.0601, 0.189, 0.0, 0.0, 200.0, 230.0, 260.0),
    (47, 49, 0.0191, 0.0625, 0.0, 0.0, 200.0, 230.0, 260.0),
    (42, 49, 0.0715, 0.323, 0.0, 0.0, 200.0, 230.0, 260.0),
    (42, 49, 0.0715, 0.323, 0.0, 0.0, 200.0, 230.0, 260.0),
    (45, 49, 0.0684, 0.186, 0.0, 0.0, 200.0, 230.0, 260.0),
    (48, 49, 0.0179, 0.0505, 0.0, 0.0, 200.0, 230.0, 260.0),
    (49, 50, 0.0267, 0.0752, 0.0, 0.0, 200.0, 230.0, 260.0),
    (49, 51, 0.0486, 0.137, 0.0, 0.0, 200.0, 230.0, 260.0),
    (51, 52, 0.0203, 0.0588, 0.0, 0.0, 200.0, 230.0, 260.0),
    (52, 53, 0.0405, 0.1635, 0.0, 0.0, 200.0, 230.0, 260.0),
    (53, 54, 0.0263, 0.122, 0.0, 0.0, 200.0, 230.0, 260.0),
    (49, 54, 0.073, 0.289, 0.0, 0.0, 200.0, 230.0, 260.0),
    (49, 54, 0.0869, 0.291, 0.0, 0.0, 200.0, 230.0, 260.0),
    (54, 55, 0.0169, 0.0707, 0.0, 0.0, 200.0, 230.0, 260.0),
    (54, 56, 0.00275, 0.00955, 0.0, 0.0, 200.0, 230.0, 260.0),
    (55, 56, 0.00488, 0.0151, 0.0, 0.0, 200.0, 230.0, 260.0),
    (56, 57, 0.0343, 0.0966, 0.0, 0.0, 200.0, 230.0, 260.0),
    (50, 57, 0.0474, 0.134, 0.0, 0.0, 200.0, 230.0, 260.0),
    (56, 58, 0.0343, 0.0966, 0.0, 0.0, 200.0, 230.0, 260.0),
    (51, 58, 0.0255, 0.0719, 0.0, 0.0, 200.0, 230.0, 260.0),
    (54, 59, 0.0503, 0.2293, 0.0, 0.0, 200.0, 230.0, 260.0),
    (56, 59, 0.0825, 0.251, 0.0, 0.0, 200.0, 230.0, 260.0),
    (56, 59, 0.0803, 0.239, 0.0, 0.0, 200.0, 230.0, 260.0),
    (55, 59, 0.04739, 0.2158, 0.0, 0.0, 200.0, 230.0, 260.0),
    (59, 60, 0.0317, 0.145, 0.0, 0.0, 200.0, 230.0, 260.0),
    (59, 61, 0.0328, 0.15, 0.0, 0.0, 200.0, 230.0, 260.0),
    (60, 61, 0.00264, 0.0135, 0.0, 0.0, 200.0, 230.0, 260.0),
    (60, 62, 0.0123, 0.0561, 0.0, 0.0, 200.0, 230.0, 260.0),
    (61, 62, 0.00824, 0.0376, 0.0, 0.0, 200.0, 230.0, 260.0),
    (63, 59, 0.0, 0.0386, 0.96, 0.0, 360.0, 415.0, 450.0),
    (63, 64, 0.00172, 0.02, 0.0, 0.0, 360.0, 415.0, 450.0),
    (64, 61, 0.0, 0.0268, 0.985, 0.0, 360.0, 415.0, 450.0),
    (38, 65, 0.00901, 0.0986, 0.0, 0.0, 360.0, 415.0, 450.0),
    (64, 65, 0.00269, 0.0302, 0.0, 0.0, 360.0, 415.0, 450.0),
    (49, 66, 0.018, 0.0919, 0.0, 0.0, 200.0, 230.0, 260.0),
    (49, 66, 0.018, 0.0919, 0.0, 0.0, 200.0, 230.0, 260.0),
    (62, 66, 0.0482, 0.218, 0.0, 0.0, 200.0, 230.0, 260.0),
    (62, 67, 0.0258, 0.117, 0.0, 0.0, 200.0, 230.0, 260.0),
    (65, 66, 0.0, 0.037, 0.935, 0.0, 360.0, 415.0, 450.0),
    (66, 67, 0.0224, 0.1015, 0.0, 0.0, 200.0, 230.0, 260.0),
    (65, 68, 0.00138, 0.016, 0.0, 0.0, 360.0, 415.0, 450.0),
    (47, 69, 0.0844, 0.2778, 0.0, 0.0, 200.0, 230.0, 260.0),
    (49, 69, 0.0985, 0.324, 0.0, 0.0, 200.0, 230.0, 260.0),
    (68, 69, 0.0, 0.037, 0.935, 0.0, 360.0, 415.0, 450.0),
    (69, 70, 0.03, 0.127, 0.0, 0.0, 200.0, 230.0, 260.0),
    (24, 70, 0.00221, 0.4115, 0.0, 0.0, 200.0, 230.0, 260.0),
    (70, 71, 0.00882, 0.0355, 0.0, 0.0, 200.0, 230.0, 260.0),
    (24, 72, 0.0488, 0.196, 0.0, 0.0, 200.0, 230.0, 260.0),
    (71, 72, 0.0446, 0.18, 0.0, 0.0, 200.0, 230.0, 260.0),
    (71, 73, 0.00866, 0.0454, 0.0, 0.0, 200.0, 230.0, 260.0),
    (70, 74, 0.0401, 0.1323, 0.0, 0.0, 200.0, 230.0, 260.0),
    (70, 75, 0.0428, 0.141, 0.0, 0.0, 200.0, 230.0, 260.0),
    (69, 75, 0.0405, 0.122, 0.0, 0.0, 200.0, 230.0, 260.0),
    (74, 75, 0.0123, 0.0406, 0.0, 0.0, 200.0, 230.0, 260.0),
    (76, 77, 0.0444, 0.148, 0.0, 0.0, 200.0, 230.0, 260.0),
    (69, 77, 0.0309, 0.101, 0.0, 0.0, 200.0, 230.0, 260.0),
    (75, 77, 0.0601, 0.1999, 0.0, 0.0, 200.0, 230.0, 260.0),
    (77, 78, 0.00376, 0.0124, 0.0, 0.0, 200.0, 230.0, 260.0),
    (78, 79, 0.00546, 0.0244, 0.0, 0.0, 200.0, 230.0, 260.0),
    (77, 80, 0.017, 0.0485, 0.0, 0.0, 200.0, 230.0, 260.0),
    (77, 80, 0.0294, 0.105, 0.0, 0.0, 200.0, 230.0, 260.0),
    (79, 80, 0.0156, 0.0704, 0.0, 0.0, 200.0, 230.0, 260.0),
    (68, 81, 0.00175, 0.0202, 0.0, 0.0, 360.0, 415.0, 450.0),
    (81, 80, 0.0, 0.037, 0.935, 0.0, 360.0, 415.0, 450.0),
    (77, 82, 0.0298, 0.0853, 0.0, 0.0, 200.0, 230.0, 260.0),
    (82, 83, 0.0112, 0.03665, 0.0, 0.0, 200.0, 230.0, 260.0),
    (83, 84, 0.0625, 0.132, 0.0, 0.0, 200.0, 230.0, 260.0),
    (83, 85, 0.043, 0.148, 0.0, 0.0, 200.0, 230.0, 260.0),
    (84, 85, 0.0302, 0.0641, 0.0, 0.0, 200.0, 230.0, 260.0),
    (85, 86, 0.035, 0.123, 0.0, 0.0, 200.0, 230.0, 260.0),
    (86, 87, 0.02828, 0.2074, 1.0, 0.0, 200.0, 230.0, 260.0),
    (85, 88, 0.02, 0.102, 0.0, 0.0, 200.0, 230.0, 260.0),
    (85, 89, 0.0239, 0.173, 0.0, 0.0, 200.0, 230.0, 260.0),
    (88, 89, 0.0139, 0.0712, 0.0, 0.0, 200.0, 230.0, 260.0),
    (89, 90, 0.0518, 0.188, 0.0, 0.0, 200.0, 230.0, 260.0),
    (89, 90, 0.0238, 0.0997, 0.0, 0.0, 200.0, 230.0, 260.0),
    (90, 91, 0.0254, 0.0836, 0.0, 0.0, 200.0, 230.0, 260.0),
    (89, 92, 0.0099, 0.0505, 0.0, 0.0, 200.0, 230.0, 260.0),
    (89, 92, 0.0393, 0.1581, 0.0, 0.0, 200.0, 230.0, 260.0),
    (91, 92, 0.0387, 0.1272, 0.0, 0.0, 200.0, 230.0, 260.0),
    (92, 93, 0.0258, 0.0848, 0.0, 0.0, 200.0, 230.0, 260.0),
    (92, 94, 0.0481, 0.158, 0.0, 0.0, 200.0, 230.0, 260.0),
    (93, 94, 0.0223, 0.0732, 0.0, 0.0, 200.0, 230.0, 260.0),
    (94, 95, 0.0132, 0.0434, 0.0, 0.0, 200.0, 230.0, 260.0),
    (80, 96, 0.0356, 0.182, 0.0, 0.0, 200.0, 230.0, 260.0),
    (82, 96, 0.0162, 0.053, 0.0, 0.0, 200.0, 230.0, 260.0),
    (94, 96, 0.0269, 0.0869, 0.0, 0.0, 200.0, 230.0, 260.0),
    (80, 97, 0.0183, 0.0934, 0.0, 0.0, 200.0, 230.0, 260.0),
    (80, 98, 0.0238, 0.108, 0.0, 0.0, 200.0, 230.0, 260.0),
    (80, 99, 0.0454, 0.206, 0.0, 0.0, 200.0, 230.0, 260.0),
    (92, 100, 0.0648, 0.295, 0.0, 0.0, 200.0, 230.0, 260.0),
    (94, 100, 0.0178, 0.058, 0.0, 0.0, 200.0, 230.0, 260.0),
    (95, 96, 0.0171, 0.0547, 0.0, 0.0, 200.0, 230.0, 260.0),
    (96, 97, 0.0173, 0.0885, 0.0, 0.0, 200.0, 230.0, 260.0),
    (98, 100, 0.0397, 0.179, 0.0, 0.0, 200.0, 230.0, 260.0),
    (99, 100, 0.018, 0.0813, 0.0, 0.0, 200.0, 230.0, 260.0),
    (100, 101, 0.0277, 0.1262, 0.0, 0.0, 200.0, 230.0, 260.0),
    (92, 102, 0.0123, 0.0559, 0.0, 0.0, 200.0, 230.0, 260.0),
    (101, 102, 0.0246, 0.112, 0.0, 0.0, 200.0, 230.0, 260.0),
    (100, 103, 0.016, 0.0525, 0.0, 0.0, 200.0, 230.0, 260.0),
    (100, 104, 0.0451, 0.204, 0.0, 0.0, 200.0, 230.0, 260.0),
    (103, 104, 0.0466, 0.1584, 0.0, 0.0, 200.0, 230.0, 260.0),
    (103, 105, 0.0535, 0.1625, 0.0, 0.0, 200.0, 230.0, 260.0),
    (100, 106, 0.0605, 0.229, 0.0, 0.0, 200.0, 230.0, 260.0),
    (104, 105, 0.00994, 0.0378, 0.0, 0.0, 200.0, 230.0, 260.0),
    (105, 106, 0.014, 0.0547, 0.0, 0.0, 200.0, 230.0, 260.0),
    (105, 107, 0.053, 0.183, 0.0, 0.0, 200.0, 230.0, 260.0),
    (105, 108, 0.0261, 0.0703, 0.0, 0.0, 200.0, 230.0, 260.0),
    (106, 107, 0.053, 0.183, 0.0, 0.0, 200.0, 230.0, 260.0),
    (108, 109, 0.0105, 0.0288, 0.0, 0.0, 200.0, 230.0, 260.0),
    (103, 110, 0.03906, 0.1813, 0.0, 0.0, 200.0, 230.0, 260.0),
    (109, 110, 0.0278, 0.0762, 0.0, 0.0, 200.0, 230.0, 260.0),
    (110, 111, 0.022, 0.0755, 0.0, 0.0, 200.0, 230.0, 260.0),
    (110, 112, 0.0247, 0.064, 0.0, 0.0, 200.0, 230.0, 260.0),
    (17, 113, 0.00913, 0.0301, 0.0, 0.0, 200.0, 230.0, 260.0),
    (32, 113, 0.0615, 0.203, 0.0, 0.0, 200.0, 230.0, 260.0),
    (32, 114, 0.0135, 0.0612, 0.0, 0.0, 200.0, 230.0, 260.0),
    (27, 115, 0.0164, 0.0741, 0.0, 0.0, 200.0, 230.0, 260.0),
    (114, 115, 0.0023, 0.0104, 0.0, 0.0, 200.0, 230.0, 260.0),
    (68, 116, 0.00034, 0.00405, 1.0, 0.0, 360.0, 415.0, 450.0),
    (12, 117, 0.0329, 0.14, 0.0, 0.0, 200.0, 230.0, 260.0),
    (75, 118, 0.0145, 0.0481, 0.0, 0.0, 200.0, 230.0, 260.0),
    (76, 118, 0.0164, 0.0544, 0.0, 0.0, 200.0, 230.0, 260.0),
];

const IEEE118_GENS: &[GenRow] = &[
    (1, "WND", 0.0, 100.0, 100.0, 40.35),
    (4, "NG_CT", 0.0, 100.0, 80.0, 40.38),
    (6, "NG_CT", 0.0, 100.0, 80.0, 40.41),
    (8, "NG_CT", 0.0, 100.0, 80.0, 40.44),
    (10, "COAL", 0.0, 550.0, 192.5, 24.3978),
    (12, "NG_CT", 0.0, 185.0, 148.0, 27.7676),
    (15, "NG_CT", 0.0, 100.0, 80.0, 40.53),
    (18, "WND", 0.0, 100.0, 100.0, 40.56),
    (19, "NG_CT", 0.0, 100.0, 80.0, 40.59),
    (24, "NG_CT", 0.0, 100.0, 80.0, 40.62),
    (25, "NG_CC", 0.0, 320.0, 160.0, 25.3909),
    (26, "NG_CC", 0.0, 414.0, 207.0, 24.9446),
    (27, "NG_CT", 0.0, 100.0, 80.0, 40.71),
    (31, "NG_CT", 0.0, 107.0, 85.6, 73.89),
    (32, "WND", 0.0, 100.0, 100.0, 40.77),
    (34, "NG_CT", 0.0, 100.0, 80.0, 40.8),
    (36, "NG_CT", 0.0, 100.0, 80.0, 40.83),
    (40, "NG_CT", 0.0, 100.0, 80.0, 40.86),
    (42, "NG_CT", 0.0, 100.0, 80.0, 40.89),
    (46, "NG_CT", 0.0, 119.0, 95.2, 42.4911),
    (49, "NG_CC", 0.0, 304.0, 152.0, 25.8157),
    (54, "WND", 0.0, 148.0, 148.0, 31.4217),
    (55, "SUN", 0.0, 100.0, 100.0, 41.01),
    (56, "NG_CT", 0.0, 100.0, 80.0, 41.04),
    (59, "NG_CC", 0.0, 255.0, 127.5, 26.4781),
    (61, "NG_CC", 0.0, 260.0, 130.0, 26.4375),
    (62, "NG_CT", 0.0, 100.0, 80.0, 41.13),
    (65, "COAL", 0.0, 491.0, 171.85, 25.2051),
    (66, "COAL", 0.0, 492.0, 172.2, 25.2329),
    (69, "COAL", 0.0, 805.2, 281.82, 26.3274),
    (70, "NG_CT", 0.0, 100.0, 80.0, 41.25),
    (72, "NG_CT", 0.0, 100.0, 80.0, 41.28),
    (73, "NG_CT", 0.0, 100.0, 80.0, 41.31),
    (74, "SUN", 0.0, 100.0, 100.0, 41.34),
    (76, "NG_CT", 0.0, 100.0, 80.0, 41.37),
    (77, "WND", 0.0, 100.0, 100.0, 41.4),
    (80, "COAL", 0.0, 577.0, 201.95, 25.3138),
    (85, "NG_CT", 0.0, 100.0, 80.0, 41.46),
    (87, "NG_CT", 0.0, 104.0, 83.2, 112.14),
    (89, "COAL", 0.0, 707.0, 247.45, 25.2466),
    (90, "NG_CT", 0.0, 100.0, 80.0, 41.55),
    (91, "NG_CT", 0.0, 100.0, 80.0, 41.58),
    (92, "WND", 0.0, 100.0, 100.0, 41.61),
    (99, "NG_CT", 0.0, 100.0, 80.0, 41.64),
    (100, "NG_CC", 0.0, 352.0, 176.0, 26.2089),
    (103, "NG_CT", 0.0, 140.0, 112.0, 33.6),
    (104, "NG_CT", 0.0, 100.0, 80.0, 41.73),
    (105, "NG_CT", 0.0, 100.0, 80.0, 41.76),
    (107, "NG_CT", 0.0, 100.0, 80.0, 41.79),
    (110, "WND", 0.0, 100.0, 100.0, 41.82),
    (111, "NG_CT", 0.0, 136.0, 108.8, 34.7222),
    (112, "NG_CT", 0.0, 100.0, 80.0, 41.88),
    (113, "NG_CT", 0.0, 100.0, 80.0, 41.91),
    (116, "NG_CT", 0.0, 100.0, 80.0, 41.94),
];

/// Constructs the exact built-in IEEE 14-bus transmission test network.
pub fn ieee14() -> Result<PowerGrid> {
    build_from_tables(
        "IEEE 14-bus",
        100.0,
        IEEE14_BUSES,
        IEEE14_BRANCHES,
        IEEE14_GENS,
    )
}

/// Constructs the exact built-in IEEE 30-bus transmission test network (Alsac & Stott, 1974).
pub fn ieee30() -> Result<PowerGrid> {
    build_from_tables(
        "IEEE 30-bus",
        100.0,
        IEEE30_BUSES,
        IEEE30_BRANCHES,
        IEEE30_GENS,
    )
}

/// Constructs the exact built-in IEEE 118-bus transmission test network.
pub fn ieee118() -> Result<PowerGrid> {
    build_from_tables(
        "IEEE 118-bus",
        100.0,
        IEEE118_BUSES,
        IEEE118_BRANCHES,
        IEEE118_GENS,
    )
}

/// Constructs a deterministic synthetic 300-bus (or custom $N$-bus) multi-area
/// meshed transmission grid with realistic branch reactances, thermal limits,
/// 2-edge-connected non-bridge meshed corridors, and merit-order generator fleet.
pub fn synthetic_grid_300(config: &SyntheticGridConfig) -> Result<PowerGrid> {
    let n = config.num_buses;
    if n < 6 {
        return Err(DcopfError::InvalidParameter {
            name: "num_buses",
            detail: format!("synthetic_grid_300 requires num_buses >= 6, got {n}"),
        });
    }
    if config.num_areas == 0 {
        return Err(DcopfError::InvalidParameter {
            name: "num_areas",
            detail: String::from("num_areas must be >= 1"),
        });
    }
    if config.num_generators == 0 {
        return Err(DcopfError::InvalidParameter {
            name: "num_generators",
            detail: String::from("num_generators must be >= 1"),
        });
    }
    if !config.base_mva.is_finite() || config.base_mva <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "base_mva",
            detail: format!("base_mva must be finite and > 0, got {}", config.base_mva),
        });
    }
    if !config.reserve_margin.is_finite() || config.reserve_margin <= 1.02 {
        return Err(DcopfError::InvalidParameter {
            name: "reserve_margin",
            detail: format!(
                "reserve_margin must be > 1.02, got {}",
                config.reserve_margin
            ),
        });
    }

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(config.seed);
    let num_areas = config.num_areas.min(n);
    let g_count = config.num_generators.min(n);

    // Choose generator bus indices spread across the network (always including bus 0 as Slack).
    let mut gen_bus_set: HashSet<usize> = HashSet::with_capacity(g_count);
    gen_bus_set.insert(0);
    for g in 1..g_count {
        let base_pos = (g * n) / g_count;
        let jitter = rng.next_usize_below(3)?;
        let mut cand = (base_pos + jitter) % n;
        while gen_bus_set.contains(&cand) {
            cand = (cand + 1) % n;
        }
        gen_bus_set.insert(cand);
    }
    let mut gen_buses: Vec<usize> = gen_bus_set.iter().copied().collect();
    gen_buses.sort_unstable();

    // Build buses with realistic nodal active power demands (~28 MW mean, ~8,400 MW total at N=300).
    let mut buses = Vec::with_capacity(n);
    let mut total_demand = 0.0f64;
    for i in 0..n {
        let area = ((i * num_areas) / n) as u32 + 1;
        let is_backbone = i % 10 == 0;
        let base_kv = if is_backbone { 345.0 } else { 138.0 };
        let btype = if i == 0 {
            BusType::Slack
        } else if gen_bus_set.contains(&i) {
            BusType::Pv
        } else {
            BusType::Pq
        };
        let has_load = rng.next_f64() < 0.82;
        let pd_mw = if has_load {
            let draw = rng.next_gamma(2.5, 13.5)?;
            (draw * 10.0).round() / 10.0
        } else {
            0.0
        };
        total_demand += pd_mw;
        buses.push(Bus {
            id: i + 1,
            name: format!("SynBus-{}-A{}", i + 1, area),
            bus_type: btype,
            pd_mw,
            base_kv,
            area,
        });
    }
    if total_demand <= 0.0 {
        buses[n - 1].pd_mw = 100.0;
        total_demand = 100.0;
    }

    // Build a strictly 2-edge-connected planar-like meshed transmission topology (~1.4 * N branches,
    // >= 411 branches for N = 300):
    //   1. Global ring backbone (N branches) guaranteeing 2-edge-connectivity (zero islanding bridges!).
    //   2. Medium-range intra-area chords (step +3 or +4) every 3rd bus.
    //   3. 345 kV EHV express backbone ring + cross-area tie corridors.
    let mut edge_pairs: Vec<(usize, usize, bool)> = Vec::with_capacity(n * 2); // (u, v, is_ehv)
    let mut seen_corridors: HashSet<(usize, usize)> = HashSet::new();

    fn push_edge(
        edge_pairs: &mut Vec<(usize, usize, bool)>,
        seen_corridors: &mut HashSet<(usize, usize)>,
        u: usize,
        v: usize,
        ehv: bool,
        allow_parallel: bool,
    ) {
        if u == v {
            return;
        }
        let key = if u < v { (u, v) } else { (v, u) };
        if allow_parallel || seen_corridors.insert(key) {
            edge_pairs.push((u, v, ehv));
        }
    }

    // 1. Primary 138 kV ring (N edges).
    for i in 0..n {
        let j = (i + 1) % n;
        push_edge(&mut edge_pairs, &mut seen_corridors, i, j, false, false);
    }

    // 2. Intra-area local mesh chords (~0.28 * N edges).
    for i in 0..n {
        if i % 3 == 0 {
            let step = 3 + (i % 2);
            let j = (i + step) % n;
            push_edge(&mut edge_pairs, &mut seen_corridors, i, j, false, false);
        }
    }

    // 3. EHV 345 kV backbone ring connecting every 10th bus + cross-area chords.
    let ehv_nodes: Vec<usize> = (0..n).step_by(10).collect();
    if ehv_nodes.len() >= 3 {
        for idx in 0..ehv_nodes.len() {
            let u = ehv_nodes[idx];
            let v = ehv_nodes[(idx + 1) % ehv_nodes.len()];
            push_edge(&mut edge_pairs, &mut seen_corridors, u, v, true, false);
            if idx % 2 == 0 && ehv_nodes.len() >= 6 {
                let w = ehv_nodes[(idx + 3) % ehv_nodes.len()];
                push_edge(&mut edge_pairs, &mut seen_corridors, u, w, true, false);
            }
        }
    }

    // 4. Deterministic regional tie chords until target branch count (~1.40 * N, e.g. 420 for N=300) is met.
    let target_branches = ((n * 14) / 10).max(n + 3);
    let mut cursor = 0usize;
    while edge_pairs.len() < target_branches && cursor < n * 4 {
        let u = (cursor * 7 + rng.next_usize_below(5)?) % n;
        let span = 5 + rng.next_usize_below(12)?;
        let v = (u + span) % n;
        let ehv = buses[u].base_kv >= 345.0 && buses[v].base_kv >= 345.0;
        push_edge(&mut edge_pairs, &mut seen_corridors, u, v, ehv, false);
        cursor += 1;
    }

    let mut branches = Vec::with_capacity(edge_pairs.len());
    for (idx, &(u, v, ehv)) in edge_pairs.iter().enumerate() {
        let x_pu = if ehv {
            rng.uniform_range(0.018, 0.055)?
        } else {
            rng.uniform_range(0.045, 0.165)?
        };
        let r_pu = x_pu * rng.uniform_range(0.08, 0.22)?;
        let is_xfmr = (buses[u].base_kv - buses[v].base_kv).abs() > 1.0;
        let tap_ratio = if is_xfmr {
            (rng.uniform_range(0.965, 1.035)? * 1000.0).round() / 1000.0
        } else {
            1.0
        };
        let (rate_a, rate_b, rate_c) = if ehv {
            (420.0, 480.0, 540.0)
        } else if is_xfmr {
            (320.0, 365.0, 410.0)
        } else {
            (220.0, 255.0, 290.0)
        };
        branches.push(Branch {
            id: idx + 1,
            from_bus: buses[u].id,
            to_bus: buses[v].id,
            r_pu: (r_pu * 100_000.0).round() / 100_000.0,
            x_pu: (x_pu * 100_000.0).round() / 100_000.0,
            tap_ratio,
            shift_deg: 0.0,
            rate_a_mw: rate_a,
            rate_b_mw: rate_b,
            rate_c_mw: rate_c,
            in_service: true,
        });
    }

    // Build merit-order generator fleet summing to reserve_margin * total_demand.
    let target_cap = total_demand * config.reserve_margin;
    let mut raw_weights = Vec::with_capacity(g_count);
    let mut weight_sum = 0.0f64;
    for g in 0..g_count {
        let tier = if g % 9 == 0 {
            2.4 // baseload nuclear / large coal / hydro
        } else if g % 3 == 0 {
            1.4 // mid-merit combined cycle
        } else {
            0.8 // wind / solar / peaking combustion turbine
        };
        let w = tier * rng.uniform_range(0.75, 1.25)?;
        weight_sum += w;
        raw_weights.push(w);
    }

    let mut generators = Vec::with_capacity(g_count);
    for (g, &bus_idx) in gen_buses.iter().enumerate() {
        // Interleave merit-order tiers spatially across all areas so every region
        // carries a balanced mix of baseload, mid-merit, peaking, and VRE capacity.
        let merit_rank = (g * 19 + 7) % g_count;
        let p_max = ((target_cap * raw_weights[merit_rank] / weight_sum) * 10.0).round() / 10.0;
        let p_max = p_max.max(15.0);
        let q = (merit_rank as f64) / ((g_count.max(2) - 1) as f64);
        let (fuel, base_mc, ramp_frac) = if q < 0.12 {
            ("WND", 0.50 + 1.5 * q, 1.00)
        } else if q < 0.22 {
            ("SUN", 0.25 + 1.2 * q, 1.00)
        } else if q < 0.32 {
            ("NUC", 8.50 + 3.0 * q, 0.20)
        } else if q < 0.55 {
            ("BIT", 22.0 + 14.0 * q, 0.35)
        } else if q < 0.82 {
            ("NG_CC", 28.0 + 18.0 * q, 0.55)
        } else {
            ("NG_CT", 48.0 + 35.0 * q, 0.90)
        };
        let jitter_mc = rng.uniform_range(0.0, 0.85)?;
        let mc = ((base_mc + jitter_mc + 0.05 * (merit_rank as f64)) * 1000.0).round() / 1000.0;
        let ramp = ((p_max * ramp_frac).max(20.0) * 10.0).round() / 10.0;
        generators.push(Generator {
            id: g + 1,
            bus_id: buses[bus_idx].id,
            fuel_type: String::from(fuel),
            p_min_mw: 0.0,
            p_max_mw: p_max,
            ramp_up_mw_per_h: ramp,
            ramp_down_mw_per_h: ramp,
            cost: CostCurve::Linear { c1: mc, c0: 0.0 },
            in_service: true,
        });
    }

    let grid = PowerGrid {
        name: format!("Synthetic {n}-bus"),
        base_mva: config.base_mva,
        buses,
        branches,
        generators,
        storage: Vec::new(),
    };
    let _ = grid.validate()?;
    Ok(grid)
}

/// Calibrates a [`PowerGrid`]'s generator marginal costs, ramp rates, and fuel labels from real
/// empirical EIA Form 860/923 fleet data via capacity-quantile merit-order mapping.
pub fn apply_eia_calibration(grid: &PowerGrid, eia_fleet: &EiaFleetSummary) -> Result<PowerGrid> {
    let _ = grid.validate()?;
    if eia_fleet.units.is_empty() {
        return Err(DcopfError::InsufficientSampleSize {
            statistic: "apply_eia_calibration (eia_fleet.units)",
            required: 1,
            actual: 0,
        });
    }

    let mut calibrated = grid.clone();
    let active_indices: Vec<usize> = calibrated
        .generators
        .iter()
        .enumerate()
        .filter_map(|(i, g)| if g.in_service { Some(i) } else { None })
        .collect();
    let g_count = active_indices.len();
    if g_count == 0 {
        return Ok(calibrated);
    }

    // Rank grid generators by baseline marginal cost at midpoint (merit-order role preservation).
    let mut ranked = active_indices;
    ranked.sort_by(|&a, &b| {
        let ga = &calibrated.generators[a];
        let gb = &calibrated.generators[b];
        let mid_a = 0.5 * (ga.p_min_mw + ga.p_max_mw);
        let mid_b = 0.5 * (gb.p_min_mw + gb.p_max_mw);
        let ca = (ga.cost.evaluate(mid_a + 0.5, ga.p_min_mw)
            - ga.cost
                .evaluate((mid_a - 0.5).max(ga.p_min_mw), ga.p_min_mw))
        .max(0.0);
        let cb = (gb.cost.evaluate(mid_b + 0.5, gb.p_min_mw)
            - gb.cost
                .evaluate((mid_b - 0.5).max(gb.p_min_mw), gb.p_min_mw))
        .max(0.0);
        ca.total_cmp(&cb).then_with(|| ga.id.cmp(&gb.id))
    });

    // Build cumulative capacity distribution across sorted empirical EIA units.
    let n_eia = eia_fleet.units.len();
    let mut cum_cap = Vec::with_capacity(n_eia);
    let mut running = 0.0f64;
    for u in &eia_fleet.units {
        running += u.capacity_mw.max(0.0);
        cum_cap.push(running);
    }
    let total_eia_cap = running.max(1.0);

    for (rank_pos, &gen_idx) in ranked.iter().enumerate() {
        let quantile = ((rank_pos as f64) + 0.5) / (g_count as f64);
        let target_cum = quantile * total_eia_cap;
        let eia_idx = match cum_cap.binary_search_by(|v| v.total_cmp(&target_cum)) {
            Ok(idx) => idx.min(n_eia - 1),
            Err(idx) => idx.min(n_eia - 1),
        };
        let unit = &eia_fleet.units[eia_idx];
        let gen = &mut calibrated.generators[gen_idx];

        // Preserve dispatchable thermal reserve on small networks (< 15 units) if quantile hit VRE,
        // so single-period and nocturnal solar=0 hours remain strictly feasible without load shedding.
        let is_vre = matches!(unit.fuel_code.as_str(), "SUN" | "WND");
        let allow_vre = g_count >= 12 && rank_pos < g_count / 4;
        let chosen = if is_vre && !allow_vre {
            // Pick nearest dispatchable non-VRE empirical unit at or above this quantile.
            eia_fleet.units[eia_idx..]
                .iter()
                .find(|u| !matches!(u.fuel_code.as_str(), "SUN" | "WND"))
                .or_else(|| {
                    eia_fleet.units[..eia_idx]
                        .iter()
                        .rev()
                        .find(|u| !matches!(u.fuel_code.as_str(), "SUN" | "WND"))
                })
                .unwrap_or(unit)
        } else {
            unit
        };

        gen.fuel_type = chosen.fuel_code.clone();
        // Tiny deterministic 1e-4 $/MWh rank offset breaks exact zero-cost VRE ties cleanly.
        let mc = chosen.marginal_cost_per_mwh + 1e-4 * (rank_pos as f64);
        gen.cost = CostCurve::Linear { c1: mc, c0: 0.0 };

        let ramp_frac = match chosen.prime_mover.as_str() {
            "CT" | "IC" | "GT" | "WT" | "PV" | "HY" | "BA" => 0.90,
            "CA" | "CC" | "CS" => 0.55,
            "ST" if chosen.fuel_code == "NUC" => 0.20,
            _ => 0.40,
        };
        let ramp = (gen.p_max_mw * ramp_frac).max(10.0);
        gen.ramp_up_mw_per_h = ramp;
        gen.ramp_down_mw_per_h = ramp;
    }

    calibrated.name = format!("{} (EIA-860/923 Calibrated)", grid.name);
    let _ = calibrated.validate()?;
    Ok(calibrated)
}
