# Adversarial Reviewer 2 Numerical, Econometric & Fairness Audit Report (`dcopf-rs`)

**Audit Date:** 2026-12-29  
**Scope:** Full line-by-line review of [MATH_SPEC.md](MATH_SPEC.md), `crates/dcopf-core/src/*.rs`, `crates/dcopf-cli/src/main.rs`, `crates/dcopf-core/tests/*.rs`, [bench_python.py](../benchmarks/bench_python.py), [bench_r.R](../benchmarks/bench_r.R), [bench_stata.do](../benchmarks/bench_stata.do), and [compare_parity.py](../benchmarks/compare_parity.py).  
**Verdict:** **PASS** — all 54 workspace tests, `cargo fmt`, `cargo clippy -- -D warnings`, zero-dependency/safety invariants, and cross-engine numerical parity checks ($\le 10^{-8}$ target; actual errors $\le 1.82 \times 10^{-12}$ scalar / $1.50 \times 10^{-16}$ relative) pass cleanly after fixes.

---

## 1. Mathematical & Econometric Rigor Audit

Every derivation in [MATH_SPEC.md](MATH_SPEC.md) was cross-checked against the Rust, Python, R, and StataNow implementations:

| Component | Audited Equations & Conventions | Status |
|---|---|---|
| DC Power Flow & Susceptance | $b_\ell = (\tau_\ell x_\ell)^{-1}$ with MATPOWER $\tau_\ell = 1$ when `tap_ratio == 0`; $f_{\text{shift}, \ell} = -S_{\text{base}} b_\ell \phi_\ell$; $p_{\text{shift}} = A^T f_{\text{shift}}$; $B_{\text{bus}} = A^T D_b A$ | Verified exact (`ptdf.rs`, `network.rs`) |
| Exact PTDF, N-1 LODF, OTDF, N-k GLODF | $\mathbf{H} = B_f E_{\mathcal{R}} (B')^{-1} E_{\mathcal{R}}^T$; $\text{LODF}_{\ell, k} = \Delta H_{\ell, k}/(1 - \Delta H_{k,k})$ with Tarjan multigraph bridge detection; Woodbury GLODF $M^T \mathbf{l}_\ell = (\mathbf{h}_{\ell, \mathcal{K}}^\Delta)^T$ | Verified exact (`ptdf.rs`); max diff vs Python/Stata $\le 1.71 \times 10^{-14}$ |
| SC-DCOPF Formulations A & B | Angle-based $B_{\text{bus}}\theta - C_g p_g = -p_d - p_{\text{shift}}$ and compact PTDF/OTDF with lazy N-1 cuts; dual recovery $\mu^+ = -y_{\text{Le}} \ge 0$; multi-period $\Delta t$ dual scaling $y / \Delta t$ | Verified exact (`dcopf.rs`); 4-way Simplex/IPM × PTDF/Angle parity $\le 10^{-12}$ |
| LMP Decomposition & Settlement | $\text{LMP}_i = \lambda_{\text{sys}} - \sum (\mu^+ - \mu^-) H_{\ell,i} - \sum (\mu_{\ell,k}^+ - \mu_{\ell,k}^-) \text{OTDF}_{\ell,i}^{(k)}$; linearized marginal loss sign $\lambda_i^{\text{loss}} = -\lambda_{\text{energy}} \cdot \frac{2}{S_{\text{base}}}\sum_\ell r_\ell f_\ell H_{\ell, i}$; Hogan merchandising surplus identity | **Bug fixed** in `dispatch.rs` annual per-constraint congestion rent with phase-shifters (see §3.4) |
| LP Solvers (Revised Simplex & Mehrotra IPM) | Two-phase bounded-variable simplex (Devex + Harris two-pass clamped to $\le 0.5\epsilon_p$ + Bland after 25 degenerate pivots); Mehrotra predictor-corrector + Gondzio MCC + un-eliminated free-variable quasidefinite saddle-point block | **Hardened** bound residual tolerance scaling in `lp.rs` (see §3.5) |
| Moments & Econometric Inference | Welford/Pébay $n-1$ variance, adjusted Fisher-Pearson $G_1$, unbiased excess kurtosis $G_2$; West reliability-weighted $W_1 - W_2/W_1$ variance; Householder QR $(X^T X)^{-1} = R^{-1} R^{-T}$; HC1 $\frac{n}{n-k}$, Newey-West Bartlett HAC $\frac{n}{n-k}$, CR1 $\frac{G}{G-1}\frac{n-1}{n-k}$ ($G-1$ $t$-DOF); circular block bootstrap ($B-1$ SE); Phipson-Smyth permutation $p$-value | Verified exact (`linalg.rs`, `dispatch.rs`); max diff vs Stata native `regress`/`newey`/`vce(cluster)` $= 1.13 \times 10^{-14}$ |

---

## 2. Zero-Dependency, Safety & Local-CI Audit

| Check | Result | Evidence |
|---|---|---|
| `crates/dcopf-core/Cargo.toml` external dependencies | **PASS (0 crates)** | `[dependencies]` is strictly empty |
| `crates/dcopf-cli/Cargo.toml` external dependencies | **PASS (0 external)** | Depends solely on `dcopf-core = { path = "../dcopf-core" }` |
| `unwrap()` / `expect()` / `panic!()` / `todo!()` in library & CLI `src/` | **PASS (0 occurrences)** | Verified via recursive grep across `crates/dcopf-core/src/` and `crates/dcopf-cli/src/` |
| `#![forbid(unsafe_code)]` | **PASS** | Enforced in both `crates/dcopf-core/src/lib.rs` and `crates/dcopf-cli/src/main.rs` |
| Zero `.github/workflows/` files | **PASS** | Verified by `scripts/verify.sh` Step `[1/4]` |
| `cargo fmt --all -- --check` | **PASS (after fix)** | Fixed line-wrap violation at `crates/dcopf-core/src/dcopf.rs:1622` |
| `cargo clippy --workspace --all-targets -- -D warnings` | **PASS (after fix)** | Fixed 2 `clippy::needless_range_loop` errors in `crates/dcopf-core/src/ptdf.rs` |
| `cargo test --workspace --release` | **PASS (54/54)** | 8 CLI + 13 core verification + 33 integration tests pass (0 failed) |

---

## 3. Defects Found & Fixed Directly in Code

1. **Local CI `cargo fmt` failure ([dcopf.rs](../crates/dcopf-core/src/dcopf.rs)):** Line 1622 exceeded rustfmt width (`spinning_reserve_req_mw` error string). Reformatted cleanly.
2. **Local CI `cargo clippy -D warnings` failure ([ptdf.rs](../crates/dcopf-core/src/ptdf.rs)):** Two `clippy::needless_range_loop` errors in `SusceptanceModel::solve_reduced_with_ws` iterative refinement loops (lines 275 and 282). Replaced with idiomatic zipped iterators matching `linalg.rs`.
3. **Failing integration test from suboptimal 2nd-order FD step ([integration_tests.rs](../crates/dcopf-core/tests/integration_tests.rs)):** `finite_diff_quadratic_cost_and_ols_gradient_hessian` used `h = 1e-5` ($h^2 = 10^{-10}$) for central 2nd-order Hessian differences, amplifying IEEE-754 cancellation error to `2.071e-6 > 1.600e-6` on $H_{00} = 6.0$. Switched Hessian step to the theoretically optimal $O(\varepsilon_{\text{mach}}^{1/4}) = 10^{-4}$ (`~2e-8` roundoff error).
4. **Phase-shifter congestion rent attribution bug ([dispatch.rs](../crates/dcopf-core/src/dispatch.rs)):** `run_annual_dispatch` accumulated per-constraint `total_congestion_rent` as `(mu_pos - mu_neg) * bc.flow_mw`, omitting the phase-shifter offset $-f_{\text{shift}} + \mathbf{h}^T \mathbf{p}_{\text{shift}}$ already applied in `lmp.rs`. Updated to compute exact `f_eff` (both base-case and N-1 OTDF) using a hoisted zero-allocation scratch buffer, and added a dedicated regression test verifying exact settlement identity with `shift_deg != 0`.
5. **Extreme-tail `inf / inf -> NaN` overflow guard ([linalg.rs](../crates/dcopf-core/src/linalg.rs)):** `student_t_cdf` / `student_t_two_sided_pvalue` (`df / (df + t*t)`) and `f_cdf` / `f_sf` (`(df1 * f_stat) / (df1 * f_stat + df2)`) could produce `NaN` on extreme finite inputs (`|t| > 1e154` or `df1 * f_stat > f64::MAX`). Replaced with overflow-safe scaled ratios and verified in new unit tests (`t = ±1e200`, `F = 1e300`).
6. **Large-magnitude LP bound residual guard ([lp.rs](../crates/dcopf-core/src/lp.rs)):** `RevisedSimplexSolver::solve` checked `residuals.bound_residual <= self.config.primal_tol * 100.0` unscaled while `primal_residual` and `dual_residual` were scaled by `(1 + ||b||_inf)` and `(1 + ||c||_inf)`. Scaled `b_limit` by `(1.0 + ||x||_inf)`.
7. **Benchmark linter & threshold mismatches ([bench_python.py](../benchmarks/bench_python.py), [bench_r.R](../benchmarks/bench_r.R), [bench_stata.do](../benchmarks/bench_stata.do), [compare_parity.py](../benchmarks/compare_parity.py)):**
   - Removed unused local variables `l` and `slack_idx` in `bench_python.py` (`ruff` now passes with 0 warnings).
   - Aligned `congested_hours` shadow-price threshold to `mu > 1e-9` across all four engines (previously `bench_r.R` and `bench_python.py` `n1=True` used `mu > 1e-12`).
   - Added explicit end-to-end timing fields (`parity_e2e_ms`, `scale_e2e_ms` including CSV import) to `bench_stata.do` alongside solve-only timings.
   - Extended `compare_parity.py` to benchmark **1-thread Rust (`--threads 1`)** alongside **multi-thread Rust** and verify exact 1-thread vs multi-thread determinism (`0.0` diff).

---

## 4. Benchmark Fairness Assessment

All four engines solve the exact same IEEE 14/30/118 networks and the exact same `benchmarks/data/parity.csv` (168h) and `benchmarks/data/scale.csv` (8,760h) datasets under matched tolerances ($\epsilon_p = \epsilon_d = 10^{-9}$, thermal cut tolerance $10^{-7}\ \text{MW}$, congestion threshold $\mu > 10^{-9}$):

- **Python (`bench_python.py`) algorithmic fairness check:** We explicitly tested whether passing all 82 base-case branch inequalities into `scipy.optimize.linprog(method="highs")` handicapped Python relative to lazy cuts. On `parity.csv` (168h), full 82-row HiGHS ran in **322.91 ms** vs **367.94 ms** for lazy-cut HiGHS (because SciPy per-call wrapper overhead exceeds solving 82 rows once). Thus `bench_python.py` runs SciPy/HiGHS in its fastest idiomatic mode.
- **Single-thread vs multi-thread transparency:** `compare_parity.py` now reports both apples-to-apples **1-thread Rust vs 1-thread Python** and **16-thread Rust vs Python** speedups.
- **R & Stata timing notes:**
  - `bench_r.R` solves the uncongested Round-1 master LP (`m = 1`, 0 active cuts) analytically via vectorized merit-order sorting + BLAS flow screening before invoking its pure-R Revised Simplex solver on congested hours (mathematically exact for linear costs, documented transparently as an algorithmic fast path for interpreted R).
  - `bench_stata.do` separates CSV import (`parity_load_ms = 185 ms`, `scale_load_ms = 84 ms`) from warm Mata solve runs (`scale_ms_median = 1,599 ms`, so end-to-end `scale_e2e_ms = 1,683 ms`); both numbers are now emitted in JSON.

---

## 5. Final Verified Parity & Performance Summary

Re-executed after all fixes via `scripts/verify.sh` and `benchmarks/compare_parity.py --runs 3` (with `$REAL_DATA_DIR` active):

### End-to-End Runtime (`parity.csv` 168h & `scale.csv` 8,760h)

| Dataset | Hours | Rust 1-Thread Median | Rust 16-Thread Median (Cold) | Python SciPy/HiGHS Median | StataNow 19.5 SE (Solve / E2E) | 1T Speedup (Py / Rust) | 16T Speedup (Py / Rust) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `parity.csv` | 168 | `3.154 ms` | `1.625 ms` (`2.492 ms`) | `317.784 ms` | `9.0 ms` / `194.0 ms` | **100.76×** | **195.59×** |
| `scale.csv` | 8,760 | `120.189 ms` | `55.831 ms` (`69.872 ms`) | `11,660.581 ms` | `1,599.0 ms` / `1,683.0 ms` | **97.02×** | **208.85×** |

### Numerical Parity (`tol = 1e-8`, `overall_pass = true`, `failed_checks = []`)

| Benchmark Suite | Metric | Rust vs Python Max Diff | Python vs Stata Max Diff | Status |
|---|---|---:|---:|---|
| IEEE 14-bus | PTDF (`20×14`) / LODF (`20×20`) | `6.38e-16` / `5.55e-15` | `1.78e-15` / `3.66e-15` | **PASS** |
| IEEE 14-bus | Base Cost / Dispatch / LMP | `1.82e-12` / `7.11e-14` / `3.55e-15` | `0.0` / `1.14e-13` / `1.42e-14` | **PASS** |
| IEEE 14-bus | N-1 SC-DCOPF Cost / LMP | `1.82e-12` / `1.42e-14` | `6.37e-12` / `2.84e-14` | **PASS** |
| IEEE 30-bus | PTDF (`41×30`) / LODF (`41×41`) | `1.28e-15` / `1.71e-14` | `5.16e-15` / `5.22e-15` | **PASS** |
| IEEE 30-bus | Base Cost / Dispatch / LMP | `0.0` / `3.20e-14` / `0.0` | `0.0` / `1.07e-13` / `7.11e-15` | **PASS** |
| IEEE 30-bus | N-1 SC-DCOPF Cost / LMP | `9.09e-13` / `7.11e-15` | `0.0` / `4.26e-14` | **PASS** |
| `parity.csv` (168h) | Cost rel / LW LMP mean abs / Congested hrs | `0.0` / `2.84e-14` / `71 == 71` | `0.0` / `0.0` / `71 == 71` | **PASS** |
| `scale.csv` (8,760h) | Cost rel / LW LMP mean abs / Congested hrs | `1.50e-16` / `7.11e-15` / `2098 == 2098` | `1.50e-16` / `0.0` / `2098 == 2098` | **PASS** |
| `scale.csv` (8,760h) | Rust 1-thread vs 16-thread Cost / LMP diff | `0.0` / `0.0` | — | **PASS** |
| Real EIA 860/923 | IEEE 30 & 118 Base/N-1 Cost rel diff | $\le 2.43 \times 10^{-15}$ | — | **PASS** |
