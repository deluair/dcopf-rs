# Data Provenance

This document records the exact primary sources, schemas, row counts, and extraction procedures for all transmission network test cases and real empirical power-sector datasets used by `dcopf-rs`.

## 1. Standard IEEE Transmission Test Networks (Built-in)

The crate embeds exact, deterministic parameters for standard power-system benchmark networks sourced from the University of Washington Power Systems Test Case Archive (Christie, 1993–1999) and MATPOWER (Zimmerman, Murillo-Sánchez & Thomas, 2011):

| Network | Buses ($N$) | Branches ($L$) | Generators ($G$) | Base MVA | Primary Reference |
|---|---:|---:|---:|---:|---|
| IEEE 14-bus | 14 | 20 | 5 | 100.0 | UW Power Systems Test Case Archive (`ieee14cdf.txt`); MATPOWER `case14` |
| IEEE 30-bus | 30 | 41 | 6 | 100.0 | Alsac & Stott (1974); MATPOWER `case30` / `case_ieee30` |
| IEEE 118-bus | 118 | 186 | 54 | 100.0 | UW Power Systems Test Case Archive (`ieee118cdf.txt`); MATPOWER `case118` |
| Synthetic 300-bus | 300 | 411+ | 69 | 100.0 | Deterministic multi-area transmission topology generator seeded via SplitMix64/Xoshiro256++ |

Notes:
- Branch reactances ($x$ in p.u. on `base_mva`), tap ratios ($\tau$), phase-shift angles ($\phi$), thermal flow limits (`rate_a`, `rate_b`, `rate_c` in MW), nodal real power loads ($P_d$ in MW), and generator active power limits ($P_{\min}, P_{\max}$ in MW) follow the canonical IEEE/MATPOWER conventions.
- Where historical IEEE power-flow cases omit economic dispatch bids or thermal ratings on select branches, documented benchmark cost curves and thermal ratings consistent with MATPOWER `case14`, `case30`, and `case118` (and EIA-calibrated marginal cost profiles for empirical runs) are explicitly tagged by provenance.

## 2. Real Empirical U.S. Generator Fleet Datasets (`$REAL_DATA_DIR`)

Real empirical generator capacity, technology, fuel, and heat-rate calibration uses public U.S. Energy Information Administration (EIA) filings staged in `$REAL_DATA_DIR`:

### 2.1 EIA Form 860 — Schedule 3, Generator Data (Operable Units)
- **File:** `$REAL_DATA_DIR/eia_form860_generators_real.csv`
- **Agency & Primary Source:** U.S. Energy Information Administration (EIA), *2025 Form EIA-860 Data — Schedule 3, "Generator Data" (Operable Units Only)*
- **Dimensions:** 14,999 data rows (15,001 lines including 1 title banner line and 1 column header line), 73 columns, covering 4,874 distinct U.S. power plants.
- **Key Fields Ingested:**
  - `Plant Code`, `State`, `Generator ID`, `Status`
  - `Technology`, `Prime Mover`, `Energy Source 1`
  - `Nameplate Capacity (MW)`, `Summer Capacity (MW)`, `Winter Capacity (MW)`, `Minimum Load (MW)`
  - `RTO/ISO LMP Node Designation`
- **Observed Fleet Composition (Top Technologies):**
  - Conventional Hydroelectric: 3,840 units
  - Petroleum Liquids: 2,823 units
  - Natural Gas Fired Combustion Turbine: 1,976 units
  - Natural Gas Fired Combined Cycle: 1,730 units
  - Landfill Gas: 938 units
  - Natural Gas Internal Combustion Engine: 819 units
  - Onshore Wind Turbine: 671 units
  - Natural Gas Steam Turbine: 500 units
  - Conventional Steam Coal: 437 units
  - Solar Photovoltaic: 267 units

### 2.2 EIA Form 923 — Schedule 2/3/5, Generation and Fuel Data
- **File:** `$REAL_DATA_DIR/eia_form923_gen_fuel_real.csv`
- **Agency & Primary Source:** U.S. Energy Information Administration (EIA), *Form EIA-923 Power Plant Operations Report — Generation and Fuel Data* (`YEAR = 2026` release)
- **Dimensions:** 7,875 plant–prime-mover–fuel data rows, 97 columns (RFC-4180 CSV with embedded line breaks in quoted column headers), covering 3,545 distinct U.S. power plants.
- **Cross-Schedule Overlap:** 1,375 plants join directly to Form EIA-860 via `Plant Id == Plant Code` (further matched on `Reported Prime Mover` and `Reported Fuel Type Code`).
- **Key Fields Ingested:**
  - `Plant Id`, `Plant State`, `NERC Region`, `Balancing Authority Code`
  - `Reported Prime Mover`, `Reported Fuel Type Code`
  - `Elec Fuel Consumption MMBtu`, `Net Generation (Megawatthours)`
  - Monthly net generation columns (`Netgen January` through `Netgen December`)
- **Empirical Heat-Rate Distribution (Observed, $\text{MWh} > 100$ and $3.0 \le \text{HR} \le 25.0\ \text{MMBtu/MWh}$, $n = 5{,}123$ records):**
  - Natural Gas (`NG`, $n = 1{,}390$): median heat rate $10.46\ \text{MMBtu/MWh}$
  - Bituminous Coal (`BIT`, $n = 108$): median heat rate $10.41\ \text{MMBtu/MWh}$
  - Subbituminous Coal (`SUB`, $n = 111$): median heat rate $10.99\ \text{MMBtu/MWh}$
  - Distillate Fuel Oil (`DFO`, $n = 446$): median heat rate $11.08\ \text{MMBtu/MWh}$
  - Landfill Gas (`LFG`, $n = 98$): median heat rate $11.36\ \text{MMBtu/MWh}$
  - Zero-fuel renewables (`SUN` $n = 1{,}399$, `WND` $n = 714$, `WAT` $n = 210$): EIA thermal-equivalent constant $3.412\ \text{MMBtu/MWh}$ (treated as $0\ \text{MMBtu/MWh}$ fuel burn with zero/near-zero variable O&M in economic dispatch).

## 3. Repository Storage Policy
- Raw EIA CSV files in `$REAL_DATA_DIR` exceed 2 MB each and are never committed to Git.
- Any derived benchmark extracts placed under `benchmarks/data/*.csv` are gitignored (`.gitignore`) and regenerated deterministically from `$REAL_DATA_DIR`.
