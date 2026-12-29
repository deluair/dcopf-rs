# dcopf-rs

**Power Grid Nodal Pricing: Sparse PTDF/LODF, Security-Constrained DC-OPF & Exact LMP Decomposition in Pure Base Rust**

`crates/dcopf-core` has **zero external dependencies** (`[dependencies]` is empty). `crates/dcopf-cli` depends solely on `dcopf-core` (no `clap`, `serde`, or `rand`). Both crates enforce `#![forbid(unsafe_code)]`, contain zero `unwrap()`/`expect()` calls in `src/`, and run 100% local CI via [scripts/verify.sh](scripts/verify.sh).

---

## Overview

Structural electricity-market counterfactuals require solving thousands of hourly Security-Constrained DC Optimal Power Flow (SC-DCOPF) problems across meshed transmission networks, computing exact Power Transfer Distribution Factors (PTDF), N-1 Line Outage Distribution Factors (LODF), nodal Locational Marginal Prices (LMPs), and congestion rents, and conducting finite-sample econometric inference (OLS with HC1, Newey-West HAC, and CR1 cluster-robust standard errors, circular block bootstrap CIs, and permutation tests).

In interpreted research workflows (Python, R, Stata), per-hour LP construction, wrapper marshaling, and FFI crossings consume orders of magnitude more time than the underlying linear algebra; commercial solver licenses and native C/Fortran ABI chains further complicate replication across architectures. **`dcopf-rs`** eliminates those bottlenecks by implementing the entire optimization and inference stack in pure Rust `std`:

- **Zero-dependency reproducibility:** compiles from source with `cargo build --release` without external crates, C/Fortran toolchains, or solver licenses.
- **Sparse network linear algebra:** fill-reducing minimum-degree (AMD) ordering, elimination-tree symbolic analysis, sparse symmetric $L D L^T$ / Cholesky, and Gilbert-Peierls sparse $L U$ for bus-susceptance systems.
- **Exact transmission sensitivities:** PTDF, N-1 LODF (with Tarjan multigraph bridge-edge detection), OTDF, and simultaneous N-$k$ Woodbury GLODF.
- **Two pure-Rust LP solvers:** two-phase bounded-variable **Revised Simplex** (Devex steepest-edge pricing, Harris two-pass ratio test, Bland anti-cycling, eta updates) and **Mehrotra Predictor-Corrector Primal-Dual Interior-Point** (cached symbolic elimination tree, regularized normal equations, Gondzio multiple centrality corrections).
- **Single- and multi-period SC-DCOPF:** sparse angle-based and compact PTDF/OTDF formulations with iterative lazy N-1 contingency cuts, generator ramp limits, and storage state-of-charge dynamics.
- **Exact settlement & econometrics:** Schweppe LMP decomposition ($\text{LMP} = \text{Energy} + \text{Congestion}$ with optional linearized losses), reference-bus invariance, Hogan merchandising surplus verification, Neumaier compensated annual totals, Welford/Pébay moments, and lock-free `std::thread::scope` 8,760-hour parallel dispatch.

Across all four Apple Silicon benchmark hosts (`m5`, `m4`, `mm4`, `ms5`), `dcopf-rs` produces **bit-identical (`0.0` diff)** annual production cost, load-weighted LMP, congestion rent, and OLS/HAC/CR1 estimates regardless of thread count or CPU generation.

---

## Live Measured Benchmarks

All timings and outputs in Tables 1 and 2 come verbatim from [benchmarks/results.json](benchmarks/results.json) (measured `2026-12-29T17:14:43Z`). The benchmark solves the full uncapped **8,760-hour IEEE 30-bus annual dispatch** (`benchmarks/data/scale.csv`), including settlement and OLS/HC1/HAC/CR1 econometrics, over **3 warm runs** after **1 cold run** (plus a 168-hour slice in `benchmarks/data/parity.csv`).

### Table 1: 8,760-Hour Annual Dispatch Fleet Timings (`scale.csv`)

| Host | Engine & Version | Threads | Rust 1T (ms) | Cold (ms) | Warm Runs (ms) | Median (ms) | `parity.csv` 168h (ms) | Same-Host Speedup (vs Rust N-T / 1-T) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **`m5`** (Apple M5) | **`dcopf` (Rust)** | 10 | `17.631` | `7.395` | `[5.815, 5.976, 5.762]` | **`5.815`** | — | `1.00×` / `1.00×` |
| **`m5`** (Apple M5) | R `4.6.2 (2026-10-29)`¹ | 1 | — | — | `[663.000, 622.000, 579.000]` | `622.000` | `111.000` | **`106.96×`** / **`35.28×`** |
| **`m4`** (Apple M4) | **`dcopf` (Rust)** | 10 | `13.377` | `8.116` | `[4.490, 4.544, 4.747]` | **`4.544`** | — | `1.00×` / `1.00×` |
| **`m4`** (Apple M4) | Python `3.12.13` (NumPy `2.6.0`, Pandas `3.1.2`, SciPy/HiGHS) | 1 | — | — | `[4588.884, 4282.479, 5375.116]` | `4,588.884` | `96.240` | **`1,009.96×`** / **`343.05×`** |
| **`mm4`** (Mac Mini M4) | **`dcopf` (Rust)** | 10 | `13.347` | `9.715` | `[4.655, 4.480, 4.589]` | **`4.589`** | — | `1.00×` / `1.00×` |
| **`mm4`** (Mac Mini M4) | StataNow `19.5 SE` (Mata, solve-only) | 1 | — | `1,143.0` | `[1555.0, 2868.0, 1231.0]` | `1,555.0` | `9.0` | **`338.84×`** / **`116.51×`** |
| **`mm4`** (Mac Mini M4) | StataNow `19.5 SE` (incl. `58.0 ms` CSV load, E2E) | 1 | — | — | — | `1,613.0` | `138.0` | **`351.48×`** / **`120.86×`** |
| **`ms5`** | **`dcopf` (Rust)** | 18 | `12.077` | `3.916` | `[3.140, 3.093, 3.064]` | **`3.093`** | — | *(no paired host run)* |
| **`b1`** (`agentbox`, Ryzen 7 6800H) | Python `3.12.3` (NumPy `2.6.0`, Pandas `3.1.2`, SciPy/HiGHS) | 1 | — | — | `[10552.052, 11074.784, 10846.267]` | `10,846.267` | `221.583` | *(see note 2)* |

Notes:
1. Per [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md), R `4.6.2` uses an exact vectorized merit-order analytic fast path for the 6,662 uncongested hours before invoking pure-R Revised Simplex on the 2,098 congested hours.
2. In [benchmarks/results.json](benchmarks/results.json), `engines.rust_b1` and `engines.rust_parity` are `null`, so no `b1` Rust-vs-Python speedup is claimed from `results.json`. On `b1`, `python_b1` recorded `238.95 MB` (`238.94921875`) peak RSS. Run `python3 benchmarks/compare_parity.py --runs 3` locally to measure same-host `b1` Rust timings and parity directly.
3. StataNow `19.5 SE` `parity.csv` end-to-end time (`138.0 ms`) comprises `129.0 ms` CSV import plus `9.0 ms` warm solve (`10.0 ms` cold solve).
4. Rust multi-thread scaling over 1 thread (`threads_scaling.speedup_vs_1t` in `results.json`): `m5` `3.03×` (`10T`), `m4` `2.94×` (`10T`), `mm4` `2.91×` (`10T`), `ms5` `3.90×` (`18T`).

### Table 2: Real U.S. EIA Form 860/923 Empirical Calibration (`eia_real` in `benchmarks/results.json`)

Using real U.S. EIA Form 860 (2025 operable generators, 14,999 data rows) joined with Form 923 (2026 generation & fuel, 7,875 rows) — see [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) — `dcopf` calibrates **`14,927` operable units** totaling **`921,152.16 MW`** with capacity-weighted mean marginal cost **`$32.397/MWh`** (`32.396686`):

| Network (EIA-Calibrated) | Case | Total Cost (\$/h) | Load-Weighted LMP (\$/MWh) | Congestion Rent (\$/h) | MS Identity Error (\$/h) |
|---|---|---:|---:|---:|---:|
| **IEEE 30-bus** | Base DC-OPF | `1,551.559483` | `36.802550` | `310.791382` | `1.14e-13` |
| **IEEE 30-bus** | N-1 SC-DCOPF | `2,039.239788` | `42.558690` | `5,339.485152` | `9.09e-13` |
| **IEEE 118-bus** | Base DC-OPF | `2,245.136748` | `8.082334` | `12,423.821208` | `5.46e-12` |
| **IEEE 118-bus** | N-1 SC-DCOPF | `3,826.300363` | `8.162672` | `11,250.726729` | `0.00e+00` |

*(Values shown from `engines.python_b1.eia_real`; `engines.python_m4.eia_real` agrees within `9.095e-12` cost / `7.105e-15` LW LMP, and `engines.stata_mm4.eia_real` agrees within `2.274e-11` cost / `5.684e-14` LW LMP. Both `dcopf estimate` and `dcopf parity` reproduce the same IEEE 30/118 EIA-calibrated quantities.)*

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, KKT conditions, edge-case guards, and algorithmic complexity bounds are given in [docs/MATH_SPEC.md](docs/MATH_SPEC.md).

### 1. DC Power Flow Linearization & Bus-Susceptance System

Under flat voltage magnitudes ($|V_i| = 1.0\ \text{p.u.}$), lossless transmission ($r_\ell \ll |x_\ell|$), and small angle differences (Stott, Jardim & Alsaç, 2009), each branch $\ell = (i_\ell, j_\ell)$ with series reactance $x_\ell$, tap ratio $\tau_\ell$ ($\tau_\ell = 1$ when `tap == 0` per MATPOWER convention), and phase-shift angle $\phi_\ell$ has effective susceptance $b_\ell = (\tau_\ell x_\ell)^{-1}$:

$$\mathbf{f} = B_f \boldsymbol{\theta} + \mathbf{f}_{\text{shift}}, \qquad B_{\text{bus}} \boldsymbol{\theta} = C_g \mathbf{p}_g - \mathbf{p}_d - \mathbf{p}_{\text{shift}},$$

where $B_f = D_b A$, $D_b = \operatorname{diag}(S_{\text{base}} b_\ell)$, $(f_{\text{shift}})_\ell = -S_{\text{base}} b_\ell \phi_\ell$, $\mathbf{p}_{\text{shift}} = A^T \mathbf{f}_{\text{shift}}$, and $B_{\text{bus}} = A^T D_b A$. Fixing the slack-bus angle $\theta_r = 0$ yields the strictly symmetric positive definite reduced system $B' = E_{\mathcal{R}}^T B_{\text{bus}} E_{\mathcal{R}}$ (automatically falling back to symmetric indefinite $L D L^T$ or pivoted sparse $L U$ if series-compensated negative reactances occur).

### 2. Exact Sparse PTDF, N-1 LODF, OTDF & N-$k$ GLODF

- **PTDF** ($\mathbf{H} \in \mathbb{R}^{L \times N}$): computed via sparse $L D L^T$ solves of $B'$ with iterative refinement:

$$\mathbf{H} = B_f E_{\mathcal{R}} (B')^{-1} E_{\mathcal{R}}^T, \qquad H_{\ell, r} = 0.$$

- **N-1 LODF** ($\text{LODF} \in \mathbb{R}^{L \times L}$): exact Sherman-Morrison rank-1 outage redistribution (Wood, Wollenberg & Sheblé, 2013) paired with Tarjan multigraph bridge-edge detection (marking islanding lines `is_islanding[k] = true`, zeroing column $k$ with diagonal `-1.0`, never emitting `NaN`/`Inf`):

$$\text{LODF}_{\ell, k} = \begin{cases} -1, & \ell = k, \\ \dfrac{H_{\ell, i_k} - H_{\ell, j_k}}{1 - (H_{k, i_k} - H_{k, j_k})}, & \ell \neq k, \text{ non-islanding.} \end{cases}$$

- **OTDF & N-$k$ GLODF**: post-contingency injection sensitivity $\text{OTDF}_{\ell, i}^{(k)} = H_{\ell, i} + \text{LODF}_{\ell, k} H_{k, i}$, and simultaneous multi-line outage factors $\mathbf{L}_{\mathcal{L}, \mathcal{K}} = \mathbf{H}_{\mathcal{L}, \mathcal{K}}^{\Delta}(I_m - \mathbf{H}_{\mathcal{K}, \mathcal{K}}^{\Delta})^{-1}$ via the Woodbury matrix identity.

### 3. Security-Constrained DC-OPF & Pure-Rust LP Solvers

Two mathematically equivalent LP formulations are implemented (`AngleBased` and `PtdfBased`, verified to agree to solver tolerance):

- **Formulation A (`AngleBased`):** retains explicit bus voltage angles $\boldsymbol{\theta}$ with sparse nodal balance $B_{\text{bus}} \boldsymbol{\theta} - C_g \mathbf{p}_g = -\mathbf{p}_d - \mathbf{p}_{\text{shift}}$ and thermal flow bounds $\pm B_f \boldsymbol{\theta} \le \mathbf{F}^{\max} \mp \mathbf{f}_{\text{shift}}$.
- **Formulation B (`PtdfBased`, default):** eliminates $\boldsymbol{\theta}$ into compact generator dispatch space with iterative **lazy N-1 contingency cut generation** (avoiding materializing all $2L^2$ inequalities):

$$\begin{aligned}
\min_{\mathbf{p}_g} \quad & \sum_{g=0}^{G-1} C_g(p_g) \\
\text{s.t.} \quad & \sum_{g=0}^{G-1} p_g = \sum_{i=0}^{N-1} p_{d,i} && (\lambda_{\text{sys}}) \\
& \pm \mathbf{h}_\ell^T C_g \mathbf{p}_g \le F_\ell^{\max} \pm \left[\mathbf{h}_\ell^T(\mathbf{p}_d + \mathbf{p}_{\text{shift}}) - f_{\text{shift}, \ell}\right] && \forall \ell \in \mathcal{A}_0 \quad (\mu_\ell^\pm \ge 0) \\
& \pm (\mathbf{o}_\ell^{(k)})^T C_g \mathbf{p}_g \le F_\ell^{\text{emerg}} \pm \left[(\mathbf{o}_\ell^{(k)})^T(\mathbf{p}_d + \mathbf{p}_{\text{shift}}) - f_{\text{shift}, \ell}^{(k)}\right] && \forall (\ell, k) \in \mathcal{A}_1 \quad (\mu_{\ell, k}^\pm \ge 0) \\
& p_g^{\min} \le p_g \le p_g^{\max} && \forall g \in \mathcal{U}.
\end{aligned}$$

- **Multi-Period SC-DCOPF:** couples $T$ periods via generator ramp-up/down limits ($R_g^{\text{up}}, R_g^{\text{down}} \Delta t$), discrete-time energy storage state-of-charge ODEs, and optional spinning-reserve constraints.
- **LP Solvers:**
  - `RevisedSimplexSolver`: two-phase bounded-variable simplex with Devex steepest-edge pricing, Harris two-pass ratio test, Bland fallback after 25 consecutive degenerate pivots, and Gilbert-Peierls sparse $L U$ basis factorization with eta updates.
  - `InteriorPointSolver`: Mehrotra predictor-corrector primal-dual interior-point method with minimum-degree (AMD) ordering, cached symbolic elimination tree, regularized sparse $L D L^T$ normal equations ($M = A \Theta A^T + \delta_d I_m$), and Gondzio multiple centrality corrections.

### 4. Exact LMP Decomposition & Settlement Audit

Following Schweppe et al. (1988) and Hogan (1992), nodal prices decompose exactly into system energy and congestion components (plus optional linearized marginal losses $\lambda_i^{\text{loss}} = -\lambda_{\text{energy}} \frac{2}{S_{\text{base}}} \sum_\ell r_\ell f_\ell^* H_{\ell, i}$, disabled by default for lossless DC-OPF parity):

$$\text{LMP}_i = \underbrace{\lambda_{\text{sys}}}_{\lambda_{\text{energy}}} \;\underbrace{- \sum_{\ell \in \mathcal{A}_0} (\mu_\ell^+ - \mu_\ell^-) H_{\ell, i} - \sum_{(\ell, k) \in \mathcal{A}_1} (\mu_{\ell, k}^+ - \mu_{\ell, k}^-) \text{OTDF}_{\ell, i}^{(k)}}_{\lambda_i^{\text{cong}}}.$$

Total $\text{LMP}_i$ is invariant across `SlackBus`, `LoadWeightedHub`, and custom distributed reference weights (Litvinov et al., 2004). Every solve verifies Hogan's merchandising surplus (congestion rent) identity:

$$\text{MS} = \sum_{i=0}^{N-1} \text{LMP}_i p_{d,i} - \sum_{g=0}^{G-1} \text{LMP}_{b(g)} p_g^* = \sum_{\ell \in \mathcal{A}_0} (\mu_\ell^+ - \mu_\ell^-) f_{\text{eff}, \ell}^* + \sum_{(\ell, k) \in \mathcal{A}_1} (\mu_{\ell, k}^+ - \mu_{\ell, k}^-) f_{\text{eff}, \ell}^{(k)*}.$$

### 5. Annual Dispatch & Econometric Estimators

`run_annual_dispatch` precomputes sparse $B'$, PTDF, and LODF once and partitions $H$ hours across threads with `std::thread::scope`. Post-dispatch analytics provide Neumaier compensated totals, Welford/Pébay unbiased sample moments ($n-1$ variance, adjusted Fisher-Pearson $G_1$, unbiased excess kurtosis $G_2$), reliability-weighted LMP moments, circular block bootstrap confidence intervals, Phipson-Smyth permutation tests, and Householder-QR OLS inference with analytic, HC1 ($\frac{n}{n-k}$), Newey-West Bartlett HAC, and CR1 cluster-robust ($\frac{G}{G-1}\frac{n-1}{n-k}$, $G-1$ $t$-DOF) standard errors.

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
# Produces target/release/dcopf (or $CARGO_TARGET_DIR/release/dcopf) with zero external crates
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

# Cold + warm benchmark timing (reports median, min, max ms + 1-thread vs N-thread scaling)
./target/release/dcopf bench --input benchmarks/data/scale.csv --runs 3 --threads 10 --output bench.json

# Multi-threaded scaling benchmark (default 1,2,4,8 threads)
./target/release/dcopf scale-bench --input benchmarks/data/scale.csv --runs 3 --thread-list 1,2,4,8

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

A complete PhD empirical replication and Monte Carlo study is included in [examples/phd_replication.rs](examples/phd_replication.rs) (`cargo run --release --example phd_replication`) and documented in [docs/PHD_GUIDE.md](docs/PHD_GUIDE.md).

---

## Python, R & Stata Wrappers

Zero-extra-crate wrappers invoke the compiled `dcopf` Rust binary directly from Python ([wrappers/python/dcopf_py.py](wrappers/python/dcopf_py.py)), R ([wrappers/r/dcopf.R](wrappers/r/dcopf.R)), or Stata ([wrappers/stata/dcopf.ado](wrappers/stata/dcopf.ado)) without PyO3, CFFI, Rcpp, or compiled plugins:

```python
import sys
sys.path.insert(0, "wrappers/python")
import dcopf_py as dcopf

p = dcopf.ptdf("ieee30", lodf=True)
est = dcopf.estimate("benchmarks/data/parity.csv", threads=4)
nodal = dcopf.solve_nodal([1, 2, 3], [0.0, 21.7, 94.2], grid="ieee14", n1=True)
```

```r
source("wrappers/r/dcopf.R")
p   <- dcopf_ptdf("ieee30", lodf = TRUE)
sol <- dcopf_solve("ieee14", n1 = TRUE)
est <- dcopf("benchmarks/data/parity.csv", threads = 4L)
```

```stata
adopath + "wrappers/stata"
import delimited "benchmarks/data/parity.csv", clear
dcopf, grid(ieee30) threads(4)
```

---

## Numerical Parity & Verification

Target parity tolerance is **$\le 10^{-8}$** across PTDF/LODF matrices, optimal dispatch (MW), total cost (\$/h), nodal LMPs (\$/MWh), and OLS/HAC/CR1 inference. Every value below is computed directly from [benchmarks/results.json](benchmarks/results.json).

### 8,760-Hour `scale.csv` Cross-Engine & Cross-Architecture Parity

Headline values (identical across `rust_m5`, `rust_m4`, `rust_mm4`, `rust_ms5`): total cost **`$49,579,185.538032`**, load-weighted LMP mean **`$36.789347/MWh`**, congestion rent **`$27,232.769784`**, congested hours **`2,098 / 8,760`**.

| Comparison (from `benchmarks/results.json`) | Cost Diff (abs / rel) | LW LMP Mean Abs Diff | Congestion Rent Rel Diff | Congested Hrs | OLS $\hat\beta$ Max Abs | HAC / CR1 SE Max Abs |
|---|---:|---:|---:|---:|---:|---:|
| Rust cross-arch (`m5` vs `m4`, `mm4`, `ms5`) | **`0.0` / `0.0`** | **`0.0`** | **`0.0`** | `2098 == 2098` | **`0.0`** | **`0.0` / `0.0`** |
| Rust (`m5`) vs Python (`b1`, SciPy/HiGHS) | `7.45e-9` / **`1.50e-16`** | `7.11e-15` | `3.13e-14` | `2098 == 2098` | `1.93e-12` | `1.30e-13` / `1.28e-13` |
| Rust (`m5`) vs Python (`m4`, SciPy/HiGHS) | `7.45e-9` / **`1.50e-16`** | `7.11e-15` | `1.76e-14` | `2098 == 2098` | `1.81e-12` | `1.20e-13` / `1.19e-13` |
| Rust (`m5`) vs R `4.6.2` (`m5`) | `1.49e-8` / **`3.01e-16`** | `2.06e-13` | `6.17e-14` | `2098 == 2098` | `1.92e-13` | `9.82e-15` / `9.92e-15` |
| Rust (`m5`) vs StataNow `19.5 SE` (`mm4`) | **`0.0` / `0.0`** | `7.11e-15` | `1.99e-14` | `2098 == 2098` | `2.35e-12` | `1.43e-13` / `1.48e-13` |

On `parity.csv` (168h), StataNow's native `regress`, `newey, lag(24)`, and `vce(cluster)` cross-check matches within **`1.13e-14`** (`regress_newey_cluster_max_diff` in `stata_mm4.stata_builtin_checks`).

### IEEE 14-Bus & 30-Bus Reference Matrix/OPF Parity (`benchmarks/results.json`)

| Network | Comparison vs `python_b1` | PTDF Max Abs Diff | LODF Max Abs Diff | Base Cost Abs Diff | Base LMP Max Abs Diff | N-1 Cost Abs Diff | N-1 LMP Max Abs Diff |
|---|---|---:|---:|---:|---:|---:|---:|
| **IEEE 14-bus** | `python_m4` (SciPy/HiGHS) | `1.67e-16` | `6.59e-16` | `9.09e-13` | `0.0` | `0.0` | `7.11e-15` |
| **IEEE 14-bus** | `r_m5` (R `4.6.2`) | `1.22e-15` | `3.00e-15` | `3.64e-12` | `1.07e-14` | `7.28e-12` | `1.42e-14` |
| **IEEE 14-bus** | `stata_mm4` (StataNow `19.5 SE`) | `1.78e-15` | `3.66e-15` | `0.0` | `1.42e-14` | `6.37e-12` | `2.84e-14` |
| **IEEE 30-bus** | `python_m4` (SciPy/HiGHS) | `7.77e-16` | `2.78e-15` | `0.0` | `7.11e-15` | `9.09e-13` | `7.11e-15` |
| **IEEE 30-bus** | `r_m5` (R `4.6.2`) | `9.99e-16` | `2.78e-15` | `9.09e-13` | `0.0` | `9.09e-13` | `1.42e-14` |
| **IEEE 30-bus** | `stata_mm4` (StataNow `19.5 SE`) | `5.16e-15` | `5.22e-15` | `0.0` | `7.11e-15` | `0.0` | `4.26e-14` |

*(Because `engines.rust_parity` is `null` in the `2026-12-29T17:14:43Z` snapshot of [benchmarks/results.json](benchmarks/results.json), direct Rust-vs-Python IEEE 14/30 matrix/OPF parity is verified locally via `python3 benchmarks/compare_parity.py --runs 3` and audited in [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md).)*

### Local CI & Parity Verification Commands

```bash
# 4-step local CI gate (zero .github/workflows, cargo fmt, cargo clippy -D warnings, release tests)
bash scripts/verify.sh

# Full Rust vs Python SciPy/HiGHS numerical parity & timing check (1T and multi-thread)
python3 benchmarks/compare_parity.py --runs 3
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most:** high-frequency sweeps of small-to-medium LPs (8,760-hour annual dispatch, bootstrap/Monte Carlo congestion studies, and multi-scenario policy counterfactuals) where Python/R/Stata LP-wrapper overhead dominates actual simplex/IPM arithmetic.
- **Single-core vs multi-core scaling:** after optimization, the 8,760-hour IEEE 30-bus dispatch finishes in `12.077–17.631 ms` on 1 thread and `3.093–5.815 ms` on 10–18 threads (`2.91×–3.90×` scaling). At ~3–6 ms total wall-clock time (including CSV parsing and thread-pool synchronization), thread spawn and memory bandwidth cap sub-linear scaling; larger networks (`ieee118`, `synthetic300`) or full N-1-active annual runs amortize parallel overhead much further.
- **DC linearization scope:** lossless DC power flow (default) assumes flat voltages ($|V_i| = 1.0\ \text{p.u.}$), omits reactive power and voltage constraints, and uses a small-angle approximation. Optional linearized marginal loss factors are provided for ISO-style three-component LMPs.
- **Cost curves & integrality:** convex quadratic costs are approximated via piecewise-linear secant envelopes (default `20` segments) rather than native QP. The solver handles continuous LPs only (no binary unit-commitment / MILP start-up decisions).
- **Dual degeneracy:** tied marginal generators admit multiple dual vertices on the optimal face; `dcopf-rs` uses deterministic tie-breaking and reports KKT and merchandising-surplus residuals on every solve.
- **Archived snapshot gaps:** `engines.rust_b1` and `engines.rust_parity` are `null` in the `2026-12-29T17:14:43Z` [benchmarks/results.json](benchmarks/results.json) snapshot; run `python3 benchmarks/compare_parity.py --runs 3` after `cargo build --release` to capture local Rust-vs-Python parity on `b1` directly.

---

## Repository Structure

| Path | Description |
|---|---|
| `crates/dcopf-core/` | Zero-dependency Rust library (`network`, `linalg`, `ptdf`, `lp`, `dcopf`, `lmp`, `dispatch`, `datasets`, `io`, `rng`, `error`) |
| `crates/dcopf-cli/` | Zero-external-dependency CLI binary (`dcopf`) |
| `wrappers/python/dcopf_py.py` | Zero-extra-crate Python/NumPy wrapper with CSV/JSON marshaling and doctests |
| `wrappers/r/dcopf.R` | Zero-extra-crate R wrapper using `data.table::fwrite` with tidy list/`data.frame` outputs |
| `wrappers/stata/dcopf.ado` | Native Stata `.ado` + Mata wrapper storing results in `e()` and `r()` |
| [examples/phd_replication.rs](examples/phd_replication.rs) | Worked PhD Monte Carlo inference & 8,760h policy counterfactual study |
| [docs/MATH_SPEC.md](docs/MATH_SPEC.md) | Complete mathematical derivations, KKT conditions, edge-case guards, and citations |
| [docs/PHD_GUIDE.md](docs/PHD_GUIDE.md) | PhD empirical guide, identification assumptions, and pitfalls |
| [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) | IEEE test-case sources and real U.S. EIA Form 860/923 schema & heat-rate audit |
| [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) | Independent numerical, econometric, safety, and benchmark fairness audit |
| [scripts/verify.sh](scripts/verify.sh) | Local 4-step CI script (replaces hosted workflows) |
| [benchmarks/results.json](benchmarks/results.json) | Live multi-host benchmark and parity measurements |
| [LICENSE](LICENSE) | MIT License |
