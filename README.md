# dcopf-rs

**Power Grid Nodal Pricing: Sparse PTDF/LODF, Security-Constrained DC-OPF & Exact LMP Decomposition in Pure Base Rust**

`crates/dcopf-core` has **zero external dependencies** (`[dependencies]` is empty). `crates/dcopf-cli` depends solely on `dcopf-core` (no `clap`, `serde`, or `rand`). Both crates enforce `#![forbid(unsafe_code)]`, contain zero `unwrap()`/`expect()` calls in `src/`, and run 100% local CI via [scripts/verify.sh](scripts/verify.sh).

---

## Overview

Annual electricity-market counterfactuals require solving thousands of Security-Constrained DC Optimal Power Flow (SC-DCOPF) problems across transmission networks, computing exact Power Transfer Distribution Factors (PTDF), N-1 Line Outage Distribution Factors (LODF), nodal Locational Marginal Prices (LMPs), and congestion rents, and running post-dispatch econometric inference (OLS with HC1, Newey-West HAC, and CR1 cluster-robust standard errors).

In interpreted research stacks (Python, R, Stata), repeated hourly LP construction, wrapper marshalling, and FFI crossings dominate runtime; commercial solvers and C/Fortran ABI chains add licensing barriers and cross-platform fragility. **`dcopf-rs`** implements the full numerical stack in pure Rust `std`:

- Sparse fill-reducing symmetric $L D L^T$ / Cholesky and Gilbert-Peierls $L U$ factorizations for bus-susceptance systems.
- Exact PTDF, N-1 LODF (with Tarjan multigraph bridge-edge detection), OTDF, and N-$k$ Woodbury GLODF.
- Two pure-Rust LP engines: two-phase bounded-variable **Revised Simplex** (Devex, Harris two-pass ratio test, Bland anti-cycling) and **Mehrotra Predictor-Corrector Primal-Dual Interior-Point** (AMD ordering, symbolic elimination tree, Gondzio multiple centrality corrections).
- Single-period and inter-temporal multi-period SC-DCOPF (both sparse angle-based and compact PTDF/OTDF with iterative lazy N-1 contingency cuts).
- Exact Schweppe LMP decomposition ($\text{LMP} = \text{Energy} + \text{Congestion}$ with optional linearized marginal losses), reference-bus invariance verification, and Hogan merchandising surplus audits.
- Lock-free 8,760-hour parallel dispatch via `std::thread::scope` with Neumaier compensated totals, Welford/Pébay unbiased moments, circular block bootstrap CIs, and Householder-QR OLS inference.

Every cross-architecture Rust run produces **bit-identical (`0.0` diff)** annual cost, LMP, congestion rent, and regression estimates across all four Apple Silicon hosts in our benchmark snapshot.

---

## Live Measured Benchmarks

All figures in Tables 1 and 2 come verbatim from [benchmarks/results.json](benchmarks/results.json) (measured `2026-12-29T09:56:09Z`). The workload solves the full uncapped **8,760-hour IEEE 30-bus annual dispatch** (`benchmarks/data/scale.csv`), including market settlement and OLS/HC1/HAC/CR1 econometrics, over **3 warm runs** after **1 cold run** (plus a 168-hour slice in `benchmarks/data/parity.csv`).

### Table 1: 8,760-Hour Annual Dispatch Fleet Timings (`scale.csv`)

| Host | Engine & Version | Threads | Cold (ms) | Warm Runs (ms) | Median (ms) | `parity.csv` 168h (ms) | Same-Host Speedup (vs Rust) |
|---|---|---:|---:|---|---:|---:|---:|
| **`m5`** (Apple M5) | **`dcopf` (Rust)** | 10 | `46.773` | `[37.221, 37.826, 36.681]` | **`37.221`** | — | `1.00×` |
| **`m5`** (Apple M5) | R `4.6.2 (2026-10-29)`¹ | 1 | — | `[585.000, 605.000, 566.000]` | `585.000` | `73.000` | **`15.72×`** |
| **`m4`** (Apple M4) | **`dcopf` (Rust)** | 10 | `47.373` | `[42.306, 41.046, 39.647]` | **`41.046`** | — | `1.00×` |
| **`m4`** (Apple M4) | Python `3.12.13` (NumPy `2.6.0`, Pandas `3.1.2`, SciPy/HiGHS) | 1 | — | `[3654.676, 3700.157, 3553.887]` | `3,654.676` | `88.268` | **`89.04×`** |
| **`mm4`** (Mac Mini M4) | **`dcopf` (Rust)** | 10 | `54.002` | `[51.259, 52.565, 50.925]` | **`51.259`** | — | `1.00×` |
| **`mm4`** (Mac Mini M4) | StataNow `19.5 SE` (Mata, solve-only) | 1 | `1,110.0` | `[1936.0, 1705.0, 1883.0]` | `1,883.0` | `9.0` | **`36.74×`** |
| **`mm4`** (Mac Mini M4) | StataNow `19.5 SE` (incl. `66.0 ms` CSV load, E2E) | 1 | — | — | `1,949.0` | `141.0` | **`38.02×`** |
| **`ms5`** | **`dcopf` (Rust)** | 18 | `39.053` | `[33.326, 42.167, 40.844]` | **`40.844`** | — | *(no paired host run)* |
| **`b1`** (`agentbox`, Ryzen 7 6800H) | Python `3.12.3` (NumPy `2.6.0`, Pandas `3.1.2`, SciPy/HiGHS) | 1 | — | `[10393.799, 10319.686, 10271.542]` | `10,319.686` | `223.004` | *(see note 2)* |

Notes:
1. Per [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md), R `4.6.2`'s `585.000 ms` reflects an exact analytic vectorized merit-order fast path for the 6,662 uncongested hours before invoking pure-R Revised Simplex on the 2,098 congested hours.
2. In this `benchmarks/results.json` snapshot, `engines.rust_b1` and `engines.rust_parity` are `null`, so no `b1` speedup ratio is claimed from `results.json`. Python `b1` peak RSS was `242.06 MB`. (For a separate local `compare_parity.py` apples-to-apples 1-thread vs 16-thread measurement on `b1`, see [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md): Rust 1T `120.189 ms`, Rust 16T `55.831 ms`, Python `11,660.581 ms` → `97.02×` 1T / `208.85×` 16T on `scale.csv`.)
3. StataNow `19.5 SE` `parity.csv` end-to-end time (`141.0 ms`) comprises `132.0 ms` CSV import plus `9.0 ms` solve.

### Table 2: Real U.S. EIA Form 860/923 Empirical Calibration (`eia_real` in `benchmarks/results.json`)

Using real U.S. EIA Form 860 (2025 operable generators, 14,999 rows) joined with Form 923 (2026 generation & fuel, 7,875 rows) — see [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) — `dcopf-rs` and reference engines calibrate **`14,927` operable units** totaling **`921,152.16 MW`** with capacity-weighted mean marginal cost **`$32.397/MWh`** (`32.396686`):

| Network (EIA-Calibrated) | Case | Total Cost (\$/h) | Load-Weighted LMP (\$/MWh) | Congestion Rent (\$/h) | MS Identity Error (\$/h) |
|---|---|---:|---:|---:|---:|
| **IEEE 30-bus** | Base DC-OPF | `1,551.559483` | `36.802550` | `310.791382` | `1.14e-13` |
| **IEEE 30-bus** | N-1 SC-DCOPF | `2,039.239788` | `42.558690` | `5,339.485152` | `9.09e-13` |
| **IEEE 118-bus** | Base DC-OPF | `2,245.136748` | `8.082334` | `12,423.821208` | `5.46e-12` |
| **IEEE 118-bus** | N-1 SC-DCOPF | `3,826.300363` | `8.162672` | `11,250.726729` | `0.00e+00` |

*(Values shown from `engines.python_b1.eia_real`; `engines.python_m4.eia_real` agrees within `9.095e-12` cost / `7.105e-15` LW LMP, and `engines.stata_mm4.eia_real` agrees within `2.274e-11` cost / `5.684e-14` LW LMP.)*

---

## Mathematical Formulation & Implemented Estimators

Full derivations, edge-case policies, and complexity bounds are documented in [docs/MATH_SPEC.md](docs/MATH_SPEC.md).

### 1. DC Power Flow Linearization & Bus-Susceptance System

Under flat voltage profile ($|V_i| = 1.0\ \text{p.u.}$), lossless lines ($r_\ell \ll |x_\ell|$), and small angle differences (Stott, Jardim & Alsaç, 2009), each branch $\ell = (i_\ell, j_\ell)$ with series reactance $x_\ell$, tap ratio $\tau_\ell$ (MATPOWER convention: $\tau_\ell = 1$ when `tap == 0`), and phase-shift angle $\phi_\ell$ has effective susceptance $b_\ell = (\tau_\ell x_\ell)^{-1}$:

$$\mathbf{f} = B_f \boldsymbol{\theta} + \mathbf{f}_{\text{shift}}, \qquad B_{\text{bus}} \boldsymbol{\theta} = C_g \mathbf{p}_g - \mathbf{p}_d - \mathbf{p}_{\text{shift}},$$

where $B_f = D_b A$, $(f_{\text{shift}})_\ell = -S_{\text{base}} b_\ell \phi_\ell$, $\mathbf{p}_{\text{shift}} = A^T \mathbf{f}_{\text{shift}}$, and $B_{\text{bus}} = A^T D_b A$. Fixing slack angle $\theta_r = 0$ yields the strictly SPD reduced matrix $B' = E_{\mathcal{R}}^T B_{\text{bus}} E_{\mathcal{R}}$ (automatically falling back to indefinite $L D L^T$ or sparse $L U$ if series-compensated negative reactances occur).

### 2. Exact Sparse PTDF, N-1 LODF, OTDF & N-$k$ GLODF

- **PTDF** ($\mathbf{H} \in \mathbb{R}^{L \times N}$): computed via sparse $L D L^T$ solves of $B'$ with iterative refinement:

$$\mathbf{H} = B_f E_{\mathcal{R}} (B')^{-1} E_{\mathcal{R}}^T, \qquad H_{\ell, r} = 0.$$

- **N-1 LODF** ($\text{LODF} \in \mathbb{R}^{L \times L}$): exact Sherman-Morrison rank-1 outage sensitivity with Tarjan multigraph bridge-edge detection (marking islanding lines `is_islanding[k] = true`, column zero, diagonal `-1.0`, never emitting `NaN`/`Inf`):

$$\text{LODF}_{\ell, k} = \begin{cases} -1, & \ell = k, \\ \dfrac{H_{\ell, i_k} - H_{\ell, j_k}}{1 - (H_{k, i_k} - H_{k, j_k})}, & \ell \neq k, \text{ non-islanding.} \end{cases}$$

- **OTDF & N-$k$ GLODF**: post-contingency flow sensitivity $\text{OTDF}_{\ell, i}^{(k)} = H_{\ell, i} + \text{LODF}_{\ell, k} H_{k, i}$, and simultaneous multi-line outage factors $\mathbf{L}_{\mathcal{L}, \mathcal{K}} = \mathbf{H}_{\mathcal{L}, \mathcal{K}}^{\Delta}(I_m - \mathbf{H}_{\mathcal{K}, \mathcal{K}}^{\Delta})^{-1}$ via the Woodbury identity.

### 3. Security-Constrained DC-OPF & Pure-Rust LP Solvers

Two mathematically equivalent LP formulations are provided (verified to agree on cost, dispatch, and LMPs):

- **Formulation A (`AngleBased`):** explicit nodal balance $B_{\text{bus}} \boldsymbol{\theta} - C_g \mathbf{p}_g = -\mathbf{p}_d - \mathbf{p}_{\text{shift}}$ and thermal flow bounds $\pm B_f \boldsymbol{\theta} \le \mathbf{F}^{\max} \mp \mathbf{f}_{\text{shift}}$.
- **Formulation B (`PtdfBased`, default):** compact dispatch-space LP with iterative **lazy N-1 contingency cut generation** (avoiding materializing all $2L^2$ inequalities):

$$\begin{aligned}
\min_{\mathbf{p}_g} \quad & \sum_{g=0}^{G-1} C_g(p_g) \\
\text{s.t.} \quad & \sum_{g=0}^{G-1} p_g = \sum_{i=0}^{N-1} p_{d,i} && (\lambda_{\text{sys}}) \\
& \pm \mathbf{h}_\ell^T C_g \mathbf{p}_g \le F_\ell^{\max} \pm \left[\mathbf{h}_\ell^T(\mathbf{p}_d + \mathbf{p}_{\text{shift}}) - f_{\text{shift}, \ell}\right] && \forall \ell \in \mathcal{A}_0 \quad (\mu_\ell^\pm \ge 0) \\
& \pm (\mathbf{o}_\ell^{(k)})^T C_g \mathbf{p}_g \le F_\ell^{\text{emerg}} \pm \left[(\mathbf{o}_\ell^{(k)})^T(\mathbf{p}_d + \mathbf{p}_{\text{shift}}) - f_{\text{shift}, \ell}^{(k)}\right] && \forall (\ell, k) \in \mathcal{A}_1 \quad (\mu_{\ell, k}^\pm \ge 0) \\
& p_g^{\min} \le p_g \le p_g^{\max} && \forall g \in \mathcal{U}.
\end{aligned}$$

- **Multi-Period SC-DCOPF:** couples $T$ periods via generator ramp-up/down limits ($R_g^{\text{up}}, R_g^{\text{down}} \Delta t$), discrete-time energy storage state-of-charge ODEs, and optional spinning-reserve requirements.
- **LP Solvers:**
  - `RevisedSimplexSolver`: two-phase bounded-variable simplex with Devex steepest-edge pricing, Harris two-pass ratio test, Bland fallback after 25 consecutive degenerate pivots, and Gilbert-Peierls sparse LU basis factorization with eta updates.
  - `InteriorPointSolver`: Mehrotra predictor-corrector primal-dual interior-point method with minimum-degree (AMD) ordering, cached symbolic elimination tree, regularized sparse $L D L^T$ normal equations ($M = A \Theta A^T + \delta_d I_m$), and Gondzio multiple centrality corrections.

### 4. Exact LMP Decomposition & Settlement Audit

Following Schweppe et al. (1988) and Hogan (1992), nodal prices decompose exactly into system energy and congestion components (plus optional linearized marginal loss $\lambda_i^{\text{loss}} = -\lambda_{\text{energy}} \frac{2}{S_{\text{base}}} \sum_\ell r_\ell f_\ell^* H_{\ell, i}$, disabled by default for lossless DC-OPF parity):

$$\text{LMP}_i = \underbrace{\lambda_{\text{sys}}}_{\lambda_{\text{energy}}} \;\underbrace{- \sum_{\ell \in \mathcal{A}_0} (\mu_\ell^+ - \mu_\ell^-) H_{\ell, i} - \sum_{(\ell, k) \in \mathcal{A}_1} (\mu_{\ell, k}^+ - \mu_{\ell, k}^-) \text{OTDF}_{\ell, i}^{(k)}}_{\lambda_i^{\text{cong}}}.$$

Total $\text{LMP}_i$ is invariant to switching between `SlackBus`, `LoadWeightedHub`, and custom distributed reference weights. Every solve audits Hogan's merchandising surplus (congestion rent) identity:

$$\text{MS} = \sum_{i=0}^{N-1} \text{LMP}_i p_{d,i} - \sum_{g=0}^{G-1} \text{LMP}_{b(g)} p_g^* = \sum_{\ell \in \mathcal{A}_0} (\mu_\ell^+ - \mu_\ell^-) f_{\text{eff}, \ell}^* + \sum_{(\ell, k) \in \mathcal{A}_1} (\mu_{\ell, k}^+ - \mu_{\ell, k}^-) f_{\text{eff}, \ell}^{(k)*}.$$

### 5. Annual Dispatch & Econometric Inference

`run_annual_dispatch` precomputes sparse $B'$, PTDF, and LODF once, then partitions $H$ hours across threads with `std::thread::scope` (lock-free, zero shared mutable solver state). Outputs include Neumaier compensated totals, Welford/Pébay unbiased sample moments ($n-1$ variance, adjusted Fisher-Pearson $G_1$, unbiased excess kurtosis $G_2$), reliability-weighted LMP moments, circular block bootstrap confidence intervals, and Householder-QR OLS inference with analytic, HC1 ($\frac{n}{n-k}$), Newey-West Bartlett HAC, and CR1 cluster-robust ($\frac{G}{G-1}\frac{n-1}{n-k}$, $G-1$ $t$-DOF) standard errors.

### Built-in Transmission Test Networks

| Network | Buses ($N$) | Branches ($L$) | Generators ($G$) | Base MVA | Source |
|---|---:|---:|---:|---:|---|
| `ieee14` | 14 | 20 | 5 | 100.0 | UW Test Case Archive; MATPOWER `case14` |
| `ieee30` | 30 | 41 | 6 | 100.0 | Alsaç & Stott (1974); MATPOWER `case30` |
| `ieee118` | 118 | 186 | 54 | 100.0 | UW Test Case Archive; MATPOWER `case118` |
| `synthetic300` | 300 | 411+ | 69 | 100.0 | Deterministic seeded multi-area topology (`Xoshiro256++`) |

### Key Academic References

- **Schweppe, F. C., Caramanis, M. C., Tabors, R. D., & Bohn, R. E. (1988).** *Spot Pricing of Electricity*. Kluwer Academic Publishers.
- **Stott, B., Jardim, J., & Alsaç, O. (2009).** DC Power Flow Revisited. *IEEE Transactions on Power Systems*, 24(3), 1290–1300.
- **Wood, A. J., Wollenberg, B. F., & Sheblé, G. B. (2013).** *Power Generation, Operation, and Control* (3rd ed.). John Wiley & Sons.
- **Hogan, W. W. (1992).** Contract Networks for Electric Power Transmission. *Journal of Regulatory Economics*, 4(3), 211–242.
- **Litvinov, E., Zheng, T., Rosenwald, G., & Shamsollahi, P. (2004).** Marginal Loss Modeling in LMP Calculation. *IEEE Transactions on Power Systems*, 19(2), 880–888.
- **Zimmerman, R. D., Murillo-Sánchez, C. E., & Thomas, R. J. (2011).** MATPOWER. *IEEE Transactions on Power Systems*, 26(1), 12–19.
- **Mehrotra, S. (1992).** On the Implementation of a Primal-Dual Interior Point Method. *SIAM Journal on Optimization*, 2(4), 575–601.
- **Wright, S. J. (1997).** *Primal-Dual Interior-Point Methods*. SIAM.
- **Davis, T. A. (2006).** *Direct Methods for Sparse Linear Systems*. SIAM.
- **U.S. EIA (2025/2026).** *Form EIA-860 Schedule 3 (Generator Data)* and *Form EIA-923 (Generation and Fuel Data)*.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
# Produces target/release/dcopf with zero external crates
```

### CLI Commands

```bash
# Self-contained IEEE 14/30/300 + 8,760-hour demonstration
./target/release/dcopf demo

# Estimate annual dispatch, LMPs, and OLS/HC1/HAC/CR1 econometrics on hourly CSV data
./target/release/dcopf estimate --input benchmarks/data/scale.csv --output out.json

# Estimate with real U.S. EIA Form 860/923 generator calibration on IEEE 118-bus
./target/release/dcopf estimate --input "$REAL_DATA_DIR/eia_form860_generators_real.csv" \
  --eia923 "$REAL_DATA_DIR/eia_form923_gen_fuel_real.csv" --grid ieee118 --n1 --output eia_118.json

# Exact IEEE 14/30 + optional CSV/EIA parity verification suite
./target/release/dcopf parity --input benchmarks/data/parity.csv --output parity.json

# Cold + warm benchmark timing (reports median, min, max ms)
./target/release/dcopf bench --input benchmarks/data/scale.csv --runs 3 --threads 10 --output bench.json

# Domain subcommands
./target/release/dcopf ptdf --grid ieee30 --lodf --json
./target/release/dcopf solve --grid ieee30 --n1 --method auto --formulation ptdf --json
./target/release/dcopf annual --grid ieee30 --hours 8760 --threads 8 --json
```

### Rust Library API

Add `dcopf-core` as a path dependency (zero transitive crates):

```rust
use dcopf_core::{
    ieee30, run_annual_dispatch, solve_dcopf, AnnualDispatchConfig, ContingencySpec,
    HourlyProfile, LodfConfig, LodfMatrix, PtdfConfig, PtdfMatrix, Result, ScDcOpfConfig,
};

fn main() -> Result<()> {
    let grid = ieee30()?;

    // 1. Exact sparse PTDF (41x30) and N-1 LODF (41x41) with Tarjan bridge detection
    let ptdf = PtdfMatrix::compute(&grid, &PtdfConfig::default())?;
    let lodf = LodfMatrix::compute(&ptdf, &LodfConfig::default())?;
    println!("Islanding branches: {}", lodf.is_islanding.iter().filter(|&&b| b).count());

    // 2. Single-period N-1 Security-Constrained DC-OPF with exact LMP decomposition
    let cfg = ScDcOpfConfig {
        contingencies: ContingencySpec::AllNonIslanding,
        ..ScDcOpfConfig::default()
    };
    let sol = solve_dcopf(&grid, &cfg)?;
    println!(
        "Cost: ${:.4}/h | LW LMP: ${:.4}/MWh | Rent: ${:.4}/h | MS err: {:.2e}",
        sol.total_cost,
        sol.lmp.load_weighted_lmp,
        sol.lmp.settlement.merchandising_surplus_settlement,
        sol.audit.merchandising_surplus_error,
    );

    // 3. Parallel 8,760-hour annual grid dispatch via std::thread::scope
    let profile = HourlyProfile::generate_synthetic_year(&grid, 8760, 2026)?;
    let annual = run_annual_dispatch(&grid, &profile, &AnnualDispatchConfig::default())?;
    println!(
        "Annual cost: ${:.2} | Congested hours: {}/{}",
        annual.total_production_cost, annual.congested_hours, annual.num_hours
    );
    Ok(())
}
```

---

## Python, R & Stata Wrappers

Zero-extra-crate wrappers let researchers call the compiled `dcopf` Rust binary (`cargo build --release`) directly from Python, R, or Stata without PyO3, CFFI, Rcpp, or compiled plugins. Each wrapper auto-discovers `dcopf` via `DCOPF_BIN`, `CARGO_TARGET_DIR`, `target/release/dcopf`, or `PATH`, marshals in-memory tables through temporary RFC-4180 CSV files, and parses the structured JSON output back into native arrays, data frames, or estimation returns.

### Python (`wrappers/python/dcopf_py.py`)

Requires only the Python standard library and NumPy (accepts `pandas.DataFrame`, dicts, row lists, 2D NumPy arrays, or CSV paths; returns `numpy.ndarray` matrices and vectors):

```python
import sys
sys.path.insert(0, "wrappers/python")
import dcopf_py as dcopf

# Sparse PTDF (41x30) and N-1 LODF (41x41) as float64 NumPy arrays
p = dcopf.ptdf("ieee30", lodf=True)
H, L, islanding = p["ptdf_matrix"], p["lodf_matrix"], p["is_islanding"]

# Hourly dispatch + OLS/HC1/HAC/CR1 inference from a CSV or DataFrame
est = dcopf.estimate("benchmarks/data/parity.csv", threads=4)
beta = est["price_load_ols"]["coefficients"]       # np.ndarray
se_hac = est["price_load_ols"]["se_newey_west_hac"] # np.ndarray

# Single-period N-1 SC-DCOPF with full nodal LMP vector
nodal = dcopf.solve_nodal([1, 2, 3], [0.0, 21.7, 94.2], grid="ieee14", n1=True)
lmps = nodal["solution"]["nodal_lmps"]             # np.ndarray (14,)
```

Run the built-in example and doctests:

```bash
python3 wrappers/python/dcopf_py.py
PYTHONPATH=wrappers/python python3 -m doctest -v wrappers/python/dcopf_py.py
```

### R (`wrappers/r/dcopf.R`)

Uses `data.table::fwrite` for fast temporary CSV marshaling (falling back to `utils::write.csv`) and parses JSON natively with zero required CRAN packages (using `jsonlite` when installed, or an embedded pure base-R parser). Returns a tidy `dcopf_result` list with numeric matrices and `data.frame` summaries:

```r
source("wrappers/r/dcopf.R")

p   <- dcopf_ptdf("ieee30", lodf = TRUE)           # p$ptdf_matrix (41x30), p$lodf_matrix (41x41)
sol <- dcopf_solve("ieee14", n1 = TRUE)            # sol$summary data.frame
est <- dcopf("benchmarks/data/parity.csv", threads = 4L)
est$summary                                        # 1-row dispatch summary data.frame
est$ols_table                                      # tidy OLS/HC1/HAC/CR1 inference table
```

### Stata (`wrappers/stata/dcopf.ado`)

Native `eclass` `.ado` command wrapping `dcopf` via `export delimited` + `shell` and an embedded pure-Mata JSON parser (zero external SSC packages). Stores scalars, macros, and matrices (`e(b)`, `e(se_hc1)`, `e(se_hac)`, `e(se_cr1)`, `e(ptdf)`, `e(lodf)`, `e(nodal_lmps)`) in both `e()` and `r()`:

```stata
adopath + "wrappers/stata"

* Dispatch & OLS/HAC/CR1 econometrics from data in memory (or via input("..."))
import delimited "benchmarks/data/parity.csv", clear
dcopf, grid(ieee30) threads(4)
display e(total_production_cost)
display r(load_weighted_lmp_mean)
matrix list e(b)
matrix list e(se_hac)

* Direct built-in grid solve, PTDF/LODF matrices, or 8,760h annual dispatch
dcopf, mode(solve) grid(ieee14) n1
dcopf, mode(ptdf) grid(ieee30) lodf matrices
dcopf, mode(annual) grid(ieee30) hours(8760) threads(8)
```

---

## Numerical Parity & Verification

Target parity tolerance is **$\le 10^{-8}$** across PTDF/LODF matrices, optimal dispatch (MW), total cost (\$/h), nodal LMPs (\$/MWh), and OLS/HAC/CR1 inference. All values below are computed directly from [benchmarks/results.json](benchmarks/results.json).

### 8,760-Hour `scale.csv` Cross-Engine & Cross-Architecture Parity

Headline values (identical across `rust_m5`, `rust_m4`, `rust_mm4`, `rust_ms5`): total cost **`$49,579,185.538032`**, load-weighted LMP mean **`$36.789347/MWh`**, congestion rent **`$27,232.769784`**, congested hours **`2,098 / 8,760`**.

| Comparison (from `benchmarks/results.json`) | Cost Diff (abs / rel) | LW LMP Mean Abs Diff | Congestion Rent Rel Diff | Congested Hrs | OLS $\hat\beta$ Max Abs | HAC / CR1 SE Max Abs |
|---|---:|---:|---:|---:|---:|---:|
| Rust cross-arch (`m5` vs `m4`, `mm4`, `ms5`) | **`0.0` / `0.0`** | **`0.0`** | **`0.0`** | `2098 == 2098` | **`0.0`** | **`0.0` / `0.0`** |
| Rust (`m5`) vs Python (`b1`, SciPy/HiGHS) | `7.45e-9` / **`1.50e-16`** | `7.11e-15` | `3.13e-14` | `2098 == 2098` | `1.93e-12` | `1.16e-13` / `1.28e-13` |
| Rust (`m5`) vs Python (`m4`, SciPy/HiGHS) | `7.45e-9` / **`1.50e-16`** | `7.11e-15` | `1.76e-14` | `2098 == 2098` | `1.81e-12` | `1.06e-13` / `1.19e-13` |
| Rust (`m5`) vs R `4.6.2` (`m5`) | `1.49e-8` / **`3.01e-16`** | `2.06e-13` | `6.17e-14` | `2098 == 2098` | `1.92e-13` | `4.31e-15` / `9.64e-15` |
| Rust (`m5`) vs StataNow `19.5 SE` (`mm4`) | **`0.0` / `0.0`** | `7.11e-15` | `1.99e-14` | `2098 == 2098` | `2.35e-12` | `1.57e-13` / `1.49e-13` |

On `parity.csv` (168h), StataNow's native `regress`, `newey, lag(24)`, and `vce(cluster)` cross-check matches within **`1.13e-14`** (`regress_newey_cluster_max_diff` in `stata_mm4.stata_builtin_checks`).

### IEEE 14-Bus & 30-Bus Reference Matrix/OPF Parity (`benchmarks/results.json`)

| Network | Comparison vs `python_b1` | PTDF Max Abs Diff | LODF Max Abs Diff | Base Cost Abs Diff | Base LMP Max Abs Diff | N-1 Cost Abs Diff | N-1 LMP Max Abs Diff |
|---|---|---:|---:|---:|---:|---:|---:|
| **IEEE 14-bus** | `r_m5` (R `4.6.2`) | `1.22e-15` | `3.00e-15` | `3.64e-12` | `1.07e-14` | `7.28e-12` | `1.42e-14` |
| **IEEE 14-bus** | `stata_mm4` (StataNow `19.5 SE`) | `1.78e-15` | `3.66e-15` | `0.0` | `1.42e-14` | `6.37e-12` | `2.84e-14` |
| **IEEE 30-bus** | `r_m5` (R `4.6.2`) | `9.99e-16` | `2.78e-15` | `9.09e-13` | `0.0` | `9.09e-13` | `1.42e-14` |
| **IEEE 30-bus** | `stata_mm4` (StataNow `19.5 SE`) | `5.16e-15` | `5.22e-15` | `0.0` | `7.11e-15` | `0.0` | `4.26e-14` |

*(Because `engines.rust_parity` is `null` in the `2026-12-29T09:56:09Z` snapshot of [benchmarks/results.json](benchmarks/results.json), direct Rust-vs-Python IEEE 14/30 and EIA 860/923 parity results are recorded separately in [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md): max PTDF/LODF diff `1.71e-14`, max cost diff `1.82e-12`, EIA rel cost diff `<= 2.43e-15`, `overall_pass = true`.)*

### Reproducing Verification Locally

```bash
# 4-step local CI gate (zero .github/workflows, fmt, clippy -D warnings, release tests)
bash scripts/verify.sh

# Full Rust vs Python SciPy/HiGHS numerical parity & timing check (1T and multi-thread)
python3 benchmarks/compare_parity.py --runs 3
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most:** high-frequency sweeps of small-to-medium LPs (8,760-hour annual dispatch, bootstrap/Monte Carlo congestion studies, and multi-scenario policy counterfactuals) where Python/R/Stata LP-wrapper overhead dwarfs simplex/IPM compute.
- **Single-core vs multi-core scaling:** on the fast 8,760-hour IEEE 30-bus benchmark (`~37–51 ms` total end-to-end including CSV loading and thread-pool setup), scaling from 10 threads (`m5`: `37.221 ms`, `m4`: `41.046 ms`) to 18 threads (`ms5`: `40.844 ms`) is already overhead-bound. Larger grids (`ieee118`, `synthetic300`) or full N-1-active annual runs amortize thread-spawn and I/O costs and scale much further.
- **DC linearization scope:** lossless DC power flow (default) assumes flat voltages ($|V_i| = 1.0\ \text{p.u.}$), ignores reactive power and voltage limits, and uses a small-angle approximation. Optional first-order linearized marginal loss factors are available for ISO-style three-component LMPs.
- **Cost curves & integrality:** convex quadratic costs are approximated via piecewise-linear secant envelopes (default `20` segments) rather than native QP. The solver handles continuous LPs only (no binary unit-commitment / MILP start-up decisions).
- **Dual degeneracy:** tied marginal generators can admit multiple optimal dual vertices on the optimal face; `dcopf-rs` uses deterministic tie-breaking and reports KKT/merchandising-surplus residuals on every solve.
- **Snapshot completeness:** `engines.rust_b1` and `engines.rust_parity` are `null` in the archived `2026-12-29T09:56:09Z` [benchmarks/results.json](benchmarks/results.json) snapshot; run `python3 benchmarks/compare_parity.py --runs 3` after `cargo build --release` to regenerate full Rust-vs-Python parity on your machine.

---

## Repository Structure

| Path | Description |
|---|---|
| `crates/dcopf-core/` | Zero-dependency Rust library (`network`, `linalg`, `ptdf`, `lp`, `dcopf`, `lmp`, `dispatch`, `datasets`, `io`, `rng`, `error`) |
| `crates/dcopf-cli/` | Zero-external-dependency CLI binary (`dcopf`) |
| `wrappers/python/dcopf_py.py` | Zero-extra-crate Python/NumPy wrapper with CSV/JSON marshaling and doctests |
| `wrappers/r/dcopf.R` | Zero-extra-crate R wrapper using `data.table::fwrite` with tidy list/`data.frame` outputs |
| `wrappers/stata/dcopf.ado` | Native Stata `.ado` + Mata wrapper storing results in `e()` and `r()` |
| [docs/MATH_SPEC.md](docs/MATH_SPEC.md) | Complete mathematical derivations, KKT conditions, edge-case guards, and citations |
| [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) | IEEE test-case sources and real U.S. EIA Form 860/923 schema & heat-rate audit |
| [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) | Independent numerical, econometric, safety, and benchmark fairness audit |
| [scripts/verify.sh](scripts/verify.sh) | Local 4-step CI script (replaces hosted workflows) |
| [benchmarks/results.json](benchmarks/results.json) | Live multi-host benchmark and parity measurements |
| [LICENSE](LICENSE) | MIT License |
