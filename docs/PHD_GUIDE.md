# PhD Econometrics & Energy Finance Guide: `dcopf-rs`

A step-by-step methodological guide for empirical energy economists, industrial-organization scholars, and commodity-finance researchers using `dcopf-rs` for structural electricity-market counterfactuals, Locational Marginal Price (LMP) decomposition, and finite-sample econometric inference.

For full algorithmic derivations and sparse-solver complexity bounds, see [docs/MATH_SPEC.md](MATH_SPEC.md). For built-in IEEE network provenance and real U.S. EIA Form 860/923 schemas, see [docs/DATA_PROVENANCE.md](DATA_PROVENANCE.md).

---

## 1. Why Structural Nodal Pricing + Valid Inference Matter Together

Empirical electricity-market research sits at the intersection of constrained network optimization and time-series econometrics. Evaluating a carbon price, renewable-portfolio standard, N-1 reliability rule, or transmission upgrade requires solving two coupled problems simultaneously:

1. **Structural Equilibrium Problem:** Because electricity obeys Kirchhoff's voltage and current laws, nodal price changes are *non-local* and *discontinuous*. Curtailing 10 MW at a single bus or upgrading one congested corridor alters power flows across the entire meshed network via exact Power Transfer Distribution Factors (PTDF) and N-1 Outage Transfer Distribution Factors (OTDF). Naive merit-order supply stacks ignore loop flows and routinely misstate carbon pass-through, congestion rent, and abatement cost.
2. **Statistical Inference Problem:** Hourly nodal LMPs ($H = 8{,}760$ per year) are strongly heteroskedastic (variance spikes sharply during binding congestion) and serially correlated within diurnal and weekly weather regimes. Applying default i.i.d. or Huber-White HC1 standard errors produces severe over-rejection—in our worked Monte Carlo experiment below, empirical size at nominal $\alpha = 0.05$ reaches **0.450–0.485** even at $H = 8{,}760$ hours.

`dcopf-rs` eliminates the wrapper overhead and licensing barriers of legacy interpreted stacks by implementing the entire numerical pipeline—sparse $B'$ factorizations, PTDF/LODF/GLODF, two-phase Revised Simplex, Mehrotra Interior-Point, iterative lazy N-1 SC-DCOPF, parallel 8,760-hour dispatch, circular block bootstrap, permutation tests, and Householder-QR OLS with Analytic/HC1/HAC/CR1 covariance estimators—in pure zero-dependency Rust.

---

## 2. Exact Mathematical Equations

### 2.1 DC Power Flow & Bus-Susceptance System

Consider a directed multigraph $\mathcal{G} = (\mathcal{N}, \mathcal{L})$ with $N$ buses, $L$ in-service branches $\ell = (i_\ell, j_\ell)$, $G$ online generators, and power base $S_{\text{base}} > 0$ (typically $100\ \text{MVA}$). Under flat voltages ($|V_i| = 1.0\ \text{p.u.}$), lossless lines ($r_\ell \ll |x_\ell|$), and small angle differences (Stott, Jardim & Alsaç, 2009), define branch susceptance $b_\ell = (\tau_\ell x_\ell)^{-1}$ with off-nominal tap $\tau_\ell = 1$ when `tap_ratio == 0`:

$$\mathbf{f} = B_f \boldsymbol{\theta} + \mathbf{f}_{\text{shift}}, \qquad B_{\text{bus}} \boldsymbol{\theta} = C_g \mathbf{p}_g - \mathbf{p}_d - \mathbf{p}_{\text{shift}},$$

where $B_f = D_b A$, $D_b = \operatorname{diag}(S_{\text{base}} b_\ell)$, $(f_{\text{shift}})_\ell = -S_{\text{base}} b_\ell \phi_\ell$, $\mathbf{p}_{\text{shift}} = A^T \mathbf{f}_{\text{shift}}$, and $B_{\text{bus}} = A^T D_b A$. Fixing the slack-bus angle $\theta_r = 0$ yields the strictly SPD reduced matrix $B' = E_{\mathcal{R}}^T B_{\text{bus}} E_{\mathcal{R}} \in \mathbb{R}^{(N-1)\times(N-1)}$ (with automatic fallback to symmetric indefinite $L D L^T$ or sparse $L U$ if negative series-compensated reactances exist).

### 2.2 Exact PTDF, N-1 LODF, OTDF, and N-$k$ GLODF

- **Power Transfer Distribution Factor** ($\mathbf{H} \in \mathbb{R}^{L \times N}$):
  $$\mathbf{H} = B_f E_{\mathcal{R}} (B')^{-1} E_{\mathcal{R}}^T, \qquad H_{\ell, r} = 0.$$
  For any balanced injection vector ($\mathbf{1}^T \mathbf{p}_{\text{inj}} = 0$), $\mathbf{f} = \mathbf{H}(\mathbf{p}_{\text{inj}} - \mathbf{p}_{\text{shift}}) + \mathbf{f}_{\text{shift}}$.

- **N-1 Line Outage Distribution Factor** ($\text{LODF} \in \mathbb{R}^{L \times L}$, Sherman-Morrison rank-1 outage):
  $$\text{LODF}_{\ell, k} = \begin{cases} -1, & \ell = k, \\ \dfrac{H_{\ell, i_k} - H_{\ell, j_k}}{1 - (H_{k, i_k} - H_{k, j_k})}, & \ell \neq k, \;\text{non-islanding.} \end{cases}$$
  When $b_\ell > 0$, $H_{k, i_k} - H_{k, j_k} = 1$ holds if and only if branch $k$ is a graph bridge (cut-edge) whose outage islands the grid. `dcopf-rs` detects bridges via Tarjan's $O(N+L)$ multigraph DFS, sets `is_islanding[k] = true`, zeroes column $k$ (diagonal `-1.0`), and never emits `NaN`/`Inf`.

- **Outage Transfer Distribution Factor (OTDF)** and post-contingency flow:
  $$\text{OTDF}_{\ell, i}^{(k)} = H_{\ell, i} + \text{LODF}_{\ell, k} H_{k, i}, \qquad f_\ell^{(k)} = f_\ell^0 + \text{LODF}_{\ell, k} f_k^0.$$

- **Simultaneous N-$k$ Generalized LODF (Woodbury identity):** for outage set $\mathcal{K}$ ($|\mathcal{K}| = m$),
  $$\mathbf{L}_{\mathcal{L}, \mathcal{K}} = \mathbf{H}_{\mathcal{L}, \mathcal{K}}^{\Delta}\left(I_m - \mathbf{H}_{\mathcal{K}, \mathcal{K}}^{\Delta}\right)^{-1}, \qquad \mathbf{f}^{(\mathcal{K})} = \mathbf{f}^0 + \mathbf{L}_{\mathcal{L}, \mathcal{K}} \mathbf{f}_{\mathcal{K}}^0.$$

### 2.3 Security-Constrained DC-OPF (Single- and Multi-Period)

**Formulation A (`DcOpfFormulation::AngleBased`)** solves explicitly over $(\mathbf{p}_g, \boldsymbol{\theta})$ with sparse nodal balance $B_{\text{bus}} \boldsymbol{\theta} - C_g \mathbf{p}_g = -\mathbf{p}_d - \mathbf{p}_{\text{shift}}$ and thermal limits $\pm B_f \boldsymbol{\theta} \le \mathbf{F}^{\max} \mp \mathbf{f}_{\text{shift}}$.

**Formulation B (`DcOpfFormulation::PtdfBased`, default)** eliminates $\boldsymbol{\theta}$ and adds violated N-1 contingencies lazily via cutting planes:

$$\begin{aligned}
\min_{\mathbf{p}_g} \quad & \sum_{g=0}^{G-1} C_g(p_g) \\
\text{s.t.} \quad & \sum_{g=0}^{G-1} p_g = \sum_{i=0}^{N-1} p_{d,i} && (\lambda_{\text{sys}}) \\
& \pm \mathbf{h}_\ell^T C_g \mathbf{p}_g \le F_\ell^{\max} \pm \left[\mathbf{h}_\ell^T(\mathbf{p}_d + \mathbf{p}_{\text{shift}}) - f_{\text{shift}, \ell}\right] && \forall \ell \in \mathcal{A}_0 \quad (\mu_\ell^\pm \ge 0) \\
& \pm (\mathbf{o}_\ell^{(k)})^T C_g \mathbf{p}_g \le F_\ell^{\text{emerg}} \pm \left[(\mathbf{o}_\ell^{(k)})^T(\mathbf{p}_d + \mathbf{p}_{\text{shift}}) - f_{\text{shift}, \ell}^{(k)}\right] && \forall (\ell, k) \in \mathcal{A}_1 \quad (\mu_{\ell, k}^\pm \ge 0) \\
& p_g^{\min} \le p_g \le p_g^{\max} && \forall g \in \mathcal{U}.
\end{aligned}$$

In **inter-temporal multi-period SC-DCOPF** (`solve_multi_period`), ramping limits $p_{g,t} - p_{g,t-1} \le R_g^{\text{up}} \Delta t$ ($\rho_{g,t}^+ \ge 0$) and $p_{g,t-1} - p_{g,t} \le R_g^{\text{down}} \Delta t$ ($\rho_{g,t}^- \ge 0$) couple periods, yielding exact ramp opportunity-cost pricing in the stationarity condition:

$$c_{1,g} - \text{LMP}_{b(g), t} - \underline{\gamma}_{g,t} + \overline{\gamma}_{g,t} + (\rho_{g,t}^+ - \rho_{g,t}^-) - (\rho_{g,t+1}^+ - \rho_{g,t+1}^-) = 0.$$

Storage state-of-charge follows $E_{s,t} = (1 - \gamma_s \Delta t) E_{s,t-1} + \eta_{c,s} p_{s,t}^{\text{ch}} \Delta t - \eta_{d,s}^{-1} p_{s,t}^{\text{dis}} \Delta t$ with $E_s^{\min} \le E_{s,t} \le E_s^{\max}$.

### 2.4 Schweppe LMP Decomposition, Invariance & Merchandising Surplus

From the SC-DCOPF Lagrangian $\mathcal{L}^*$, nodal marginal price decomposes exactly (Schweppe et al., 1988):

$$\text{LMP}_i = \frac{\partial \mathcal{L}^*}{\partial p_{d,i}} = \underbrace{\lambda_{\text{sys}}}_{\lambda_{\text{energy}}} \;\underbrace{- \sum_{\ell \in \mathcal{A}_0} (\mu_\ell^+ - \mu_\ell^-) H_{\ell, i} - \sum_{(\ell, k) \in \mathcal{A}_1} (\mu_{\ell, k}^+ - \mu_{\ell, k}^-) \text{OTDF}_{\ell, i}^{(k)}}_{\lambda_i^{\text{cong}}} + \underbrace{\lambda_i^{\text{loss}}}_{0 \text{ (lossless)}}.$$

- **Reference-Bus Invariance (Litvinov et al., 2004):** For any normalized hub weight vector $\mathbf{w}$ ($\mathbf{1}^T \mathbf{w} = 1$), shifting $\mathbf{H}^{(\mathbf{w})} = \mathbf{H} - (\mathbf{H}\mathbf{w})\mathbf{1}^T$ shifts $\lambda_{\text{energy}}$ and $\lambda_i^{\text{cong}}$ by equal and opposite constants while leaving total $\text{LMP}_i$ strictly invariant.
- **Hogan Merchandising Surplus / FTR Revenue Adequacy (Hogan, 1992):**
  $$\text{MS} = \sum_{i=0}^{N-1} \text{LMP}_i p_{d,i} - \sum_{g=0}^{G-1} \text{LMP}_{b(g)} p_g^* = \sum_{\ell \in \mathcal{A}_0} (\mu_\ell^+ - \mu_\ell^-) f_{\text{eff}, \ell}^* + \sum_{(\ell, k) \in \mathcal{A}_1} (\mu_{\ell, k}^+ - \mu_{\ell, k}^-) f_{\text{eff}, \ell}^{(k)*}.$$
  Without phase shifters, complementary slackness ensures $\text{MS} \ge 0$, guaranteeing exact revenue adequacy for balanced Financial Transmission Rights (FTRs).

### 2.5 Post-Dispatch Econometric Estimators

Given design matrix $X \in \mathbb{R}^{n \times k}$ and outcome $\mathbf{y} \in \mathbb{R}^n$, `estimate_ols_inference` solves $y = X\beta + \varepsilon$ via **Householder QR** ($\hat{\boldsymbol{\beta}} = R^{-1} Q^T \mathbf{y}$ and $(X^T X)^{-1} = R^{-1} R^{-T}$, avoiding condition-number squaring $\kappa(X)^2$) and reports four covariance estimators:

1. **Analytic (Homoskedastic i.i.d.):** $\hat{V}_{\text{OLS}} = s^2 (X^T X)^{-1}$, $s^2 = \frac{\text{RSS}}{n-k}$, critical value $t_{n-k}$.
2. **Huber-White HC1 Sandwich:**
   $$\hat{V}_{\text{HC1}} = \frac{n}{n-k}\,(X^T X)^{-1}\!\left(\sum_{i=1}^n \hat{e}_i^2 x_i x_i^T\right)(X^T X)^{-1}, \qquad \text{DOF} = n-k.$$
3. **Newey-West Bartlett-Kernel HAC (truncation lag $L$, default $L = 24$):**
   $$\hat{V}_{\text{HAC}} = \frac{n}{n-k}\,(X^T X)^{-1}\!\left[\sum_{t=1}^n \hat{e}_t^2 x_t x_t^T + \sum_{\ell=1}^L \left(1 - \frac{\ell}{L+1}\right)\sum_{t=\ell+1}^n \hat{e}_t \hat{e}_{t-\ell}(x_t x_{t-\ell}^T + x_{t-\ell} x_t^T)\right](X^T X)^{-1}.$$
4. **CR1 Cluster-Robust Sandwich ($G$ clusters, e.g., calendar day $d(t) = \lfloor t/24 \rfloor$):**
   $$\hat{V}_{\text{CR1}} = \frac{G}{G-1}\frac{n-1}{n-k}\,(X^T X)^{-1}\!\left(\sum_{g=1}^G s_g s_g^T\right)(X^T X)^{-1}, \quad s_g = \sum_{i \in g} x_i \hat{e}_i, \quad \text{DOF} = G-1.$$
5. **Circular Block Bootstrap (Politis & Romano, 1994):** Resamples $\lceil H/b \rceil$ contiguous circular blocks of length $b$ (default $b = 24$ h) using centered Neumaier prefix sums and deterministic `Xoshiro256PlusPlus` streams to compute percentile confidence intervals under diurnal/weekly autocorrelation.
6. **Exact Two-Sample Permutation Test (Phipson & Smyth, 2010):** Computes finite-sample valid two-sided $p$-values
   $$p = \frac{1 + \#\{|\Delta_b| \ge |\Delta_{\text{obs}}|\}}{1 + B},$$
   preventing zero $p$-values and requiring zero distributional assumptions on heavy-tailed LMP spikes.

---

## 3. Identification Assumptions & Research Design

### 3.1 Structural Counterfactual Assumptions

| Assumption | Formal Statement | Empirical Implication / Failure Mode |
|---|---|---|
| **Known network topology & susceptances** | $A, x_\ell, \tau_\ell, \phi_\ell, F_\ell^{\max}, F_\ell^{\text{emerg}}$ accurately reflect grid physics | Omitted line upgrades or outdated ratings bias shadow prices and congestion rent |
| **Competitive marginal-cost bidding** | Generators offer $c_{1,g} = \text{HR}_g P_{\text{fuel}} + \text{VOM}_g$ | Understates prices during scarcity or strategic withholding (oligopoly markups) |
| **Short-run inelastic nodal load** | $\partial p_{d,i} / \partial \text{LMP}_i = 0$ within each hour | Valid for most retail-insulated loads; overstates peak spikes with price-responsive demand |
| **Lossless DC approximation** | $|V_i| = 1\ \text{p.u.}$, $r_\ell \approx 0$, small $|\theta_i - \theta_j|$ | Omits reactive power, voltage collapse, and quadratic $I^2 R$ losses (optional linearized loss mode available) |
| **Convex continuous dispatch** | No binary commitment $u_{g,t} \in \{0,1\}$, start-up costs, or min up/down times | Cannot capture uplift / make-whole payments or negative prices caused by rigid baseload must-run units |

### 3.2 Reduced-Form & Quasi-Experimental Identification

1. **Strict Exogeneity vs. Simultaneity:** Regressing $\text{LMP}_t$ on realized aggregate load $L_t$ estimates a *reduced-form equilibrium price-load slope*, not a structural supply curve if demand is price-elastic. In empirical data, instrument $L_t$ with exogenous weather shifters (heating/cooling degree days, temperature splines) or calendar fixed effects.
2. **Network Spillovers (SUTVA Violation):** In meshed power grids, a localized shock (plant outage, wind farm entry, or carbon tax on a single state) violates the Stable Unit Treatment Value Assumption (SUTVA) because Kirchhoff's laws transmit flows to untreated buses via $\mathbf{H}$ and $\text{OTDF}^{(k)}$. Define treatment exposure *structurally* using PTDF/OTDF weights rather than naive administrative borders or distance buffers.
3. **Dependence Structure Across Hours & Regimes:** Hourly residuals share unobserved weather, fuel, and unit-outage shocks within calendar days and across paired counterfactual regimes. Cluster on the **weather day** (`t / 24`) in pooled policy regressions (`n = 2H`, `G = 365` matched days) so cross-regime paired correlation does not artificially deflate SEs.
4. **Non-Linear Nodal Carbon Pass-Through:** Under uniform marginal-cost dispatch without congestion, $\partial \text{LMP}/\partial \tau = e_{\text{marg}}$ (the emission intensity of the marginal generator, yielding $0.40 \times 25 = \$10/\text{MWh}$ for CCGT or $0.95 \times 25 = \$23.75/\text{MWh}$ for coal). Under congestion, **nodal pass-through can exceed 100% or turn negative** at specific buses: taxing a cheap, exporting coal unit forces counterflow redispatch that raises the shadow price of binding interfaces. In our IEEE 30-bus counterfactual below, the average pass-through of a \$25/tCO$_2$ carbon price is **+\$16.81/MWh** ($\delta / 25 = 0.672\ \text{tCO}_2/\text{MWh}$), even though the baseline fleet's average intensity is $960{,}328 / 1{,}429{,}978 = 0.672\ \text{tCO}_2/\text{MWh}$—reflecting both fuel switching and a 90× jump in congestion rent.

---

## 4. Common Empirical Pitfalls (and How `dcopf-rs` Prevents Them)

1. **Using i.i.d. or HC1 SEs on Hourly LMPs:** Ignores within-day autocorrelation and weather clustering. In Table 1 below, HC1 reports mean SE `0.00354` against empirical SD `0.00887` at $H = 8{,}760$ (**2.5× too narrow**, 95% CI coverage **0.550**). *Remedy:* pass `cluster_ids` (`t / 24`) and `hac_max_lag = 24` to `estimate_ols_inference`, or use `BootstrapConfig` circular block bootstrap.
2. **Comparing Slack-Dependent Congestion Components Across Grids:** $\lambda_i^{\text{cong}}$ depends on the arbitrary slack bus $r$, whereas $\text{LMP}_i$ and bilateral spreads $\text{LMP}_i - \text{LMP}_j$ do not. *Remedy:* use `ReferenceHub::LoadWeightedHub` or explicit hub weights for cross-ISO congestion comparisons, and report total LMP differences.
3. **Omitting N-1 Security Contingencies (or Mixing `rate_c == rate_a`):** Base-case N-0 DC-OPF understates peak congestion rent and reliability costs. Conversely, **legacy MATPOWER `case30` sets `rate_c == rate_a`** on every branch (e.g., 16 MW thermal limits with zero short-term emergency headroom), causing spurious cut-set infeasibility under N-1 at $>1.0\times$ peak load. *Remedy:* explicitly inspect `rate_c_mw` before running N-1 SC-DCOPF; calibrate realistic STE/emergency ratings (e.g., `1.15× / 1.30×` matching `IEEE14_BRANCHES`'s `65/50 = 1.30` ratio) and document the calibration transparently rather than enabling silent load shedding.
4. **Dividing by Zero on Radial/Bridge Lines in LODF:** Computing $1 - (H_{k,i_k} - H_{k,j_k})$ naively produces `NaN`/`Inf` when branch $k$ islands the grid (e.g., 1 bridge in IEEE 14, 3 bridges in IEEE 30). *Remedy:* `LodfMatrix::compute` runs Tarjan multigraph bridge detection and flags `is_islanding[k] = true` with zero column and `-1.0` diagonal.
5. **Dropping Transformer Tap Ratios or Phase Shifters:** Setting $\tau_\ell = 1$ or $\phi_\ell = 0$ creates systematic flow mismatches versus MATPOWER `makeBdc` and breaks Hogan's MS identity when phase shifters bind. *Remedy:* default `SusceptanceConfig` honors MATPOWER taps (`tap == 0 -> 1.0`) and includes $\mathbf{f}_{\text{shift}}$ and $\mathbf{p}_{\text{shift}}$ in both PTDF/OTDF and MS auditing.
6. **Ignoring Dual Degeneracy:** When two marginal generators share identical $c_1$, the LP optimal face has non-unique LMPs. *Remedy:* inspect KKT residuals (`lp_residuals`), tie-break deterministically, or compare `LpMethod::RevisedSimplex` vs. `LpMethod::InteriorPoint` (analytic center).
7. **Few-Cluster CR1 & Short-Bandwidth HAC Bias:** At $G = 7$ daily clusters ($H = 168$), even CR1 with $t_{G-1}$ under-covers (**0.868**, size **0.133**) and Newey-West HAC ($L=24$) under-covers (**0.767**, size **0.233**). *Remedy:* collect at least $G \ge 30\text{–}90$ independent clusters (1–3 months of hourly data) before relying on asymptotic CR1/HAC inference, or use exact permutation tests (`permutation_test_two_sample`).
8. **Floating-Point Cancellation in 8,760-Hour Sums:** Accumulating \$50M+ annual cost alongside \$10 hourly congestion rent in naive `f64` erodes precision. *Remedy:* `dcopf-rs` uses Neumaier compensated summation and online Welford/Pébay moment formulas internally.
9. **Confusing Time-Weighted vs. Load-Weighted LMP Means (and Confounding Congestion Dummies):** Because $\operatorname{Cov}(L_t, \text{LMP}_t) > 0$, load-weighted mean LMP exceeds time-weighted mean LMP (in our baseline run: **\$36.726/MWh** LW vs. TW 95% CI **`[36.60, 36.67]`**). Likewise, in a pooled regression controlling for aggregate load, a binary congestion indicator ($\hat{\beta}_2 = -0.0767$ in Spec 2 below) reflects nodal load-composition and binding-interface effects rather than a pure scarcity surcharge. *Remedy:* report *both* moments clearly, label which moment a bootstrap CI targets, and check residual congestion rent rather than just binary congestion dummies.

---

## 5. Diagnostic Interpretation Table

| Diagnostic Field / Output | Target / Healthy Range | What a Failure Means | Remediation |
|---|---|---|---|
| `audit.power_balance_error_mw` | $\le 10^{-9}\ \text{MW}$ | LP termination drift or infeasible load balance | Tighten `LpConfig` tolerance; check $\sum_g P_g^{\max} > \sum_i P_{d,i}$ |
| `audit.max_base_flow_violation_mw` | $\le 10^{-7}\ \text{MW}$ | Premature lazy-cut termination or active VoLL | Increase `max_cut_rounds`; verify `violation_tol_mw` |
| `audit.max_n1_flow_violation_mw` | $\le 10^{-7}\ \text{MW}$ | Unresolved N-1 contingency cut | Increase `max_cut_rounds` or check `rate_c_mw` emergency limits |
| `audit.lp_residuals` (primal/dual/gap) | $\le 10^{-8}$ relative | Ill-conditioned cost/susceptance scaling | Rescale extreme cost ratios; test `LpMethod::InteriorPoint` |
| `audit.merchandising_surplus_error` | $\le 10^{-9} (1 + |\text{MS}|)$ | Dual sign bug, wrong `f_shift`, or inaccurate duals | Check `ptdf.p_shift_mw` / `f_shift_mw`; switch solver method |
| `lodf.is_islanding[k]` | `true` for radial bridges | Outage disconnects grid into $\ge 2$ islands | Exclude from N-1 cuts (`AllNonIslanding`) or handle explicitly |
| `se_analytic` vs `se_hc1` vs `se_hac` vs `se_cr1` | Ratios $\approx 1.0$ only if i.i.d. | Ratio $\text{CR1}/\text{Analytic} \gg 1$ signals strong within-cluster correlation | Always report the larger HAC/CR1 SE and state $G$ |
| `num_clusters` ($G$) | $G \ge 30$ (prefer $\ge 90$) | CR1 $t_{G-1}$ severely under-covers when $G < 15$ | Expand horizon, use block bootstrap, or run permutation tests |
| `wald_chi2_p_value` / `f_p_value` | Joint slope test | Discrepancy flags heteroskedasticity or clustering | Trust CR1/HAC robust Wald $\chi^2$ over classical $F$ |
| `PermutationTestResult::p_value` | $\in [\frac{1}{B+1}, 1]$ | Finite-sample exact two-sided randomization $p$-value | Floor at $1/(B+1)$; raise $B$ (e.g., $B = 2000 \implies \ge 4.9975 \times 10^{-4}$) |

---

## 6. Worked Replication Walkthrough (`examples/phd_replication.rs`)

Run the self-contained Monte Carlo + 8,760-hour IEEE 30-bus policy counterfactual directly from the repository root:

```bash
cargo run --release --example phd_replication
```

Executed on a 16-thread host (`cargo run --release`), the entire pipeline—8,000 Monte Carlo OLS/HAC/CR1 replications across 20 cells, peak-hour invariance checks, four 8,760-hour dispatch regimes with $B=500$ circular block bootstraps, four post-dispatch regressions, and six $B=2{,}000$ permutation tests—completes in **2.228 s** (Part A: `1.921 s`; Part B: `0.307 s`).

### 6.1 Summary of Verified Monte Carlo Results ($\beta_2 = 0.00$, $R = 400$ Replications)

DGP: $\text{LMP}_t = 28.0 + 0.080 L_t + \beta_2 W_t + u_t$, with day effect $\gamma_d \sim \mathcal{N}(0, 0.50^2)$, within-day AR(1) $\rho_u = 0.70$, and congestion-driven heteroskedasticity $\sigma(L_t) = 2.0(1 + 0.9 \max(0, (L_t - 189.2)/20.0))$:

| $H$ | $G$ (days) | Bias($\hat{\beta}_2$) | RMSE($\hat{\beta}_2$) | Emp. SD | Analytic Cov / Size | HC1 Cov / Size | HAC-24 Cov / Size | CR1 Cov / Size |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 168 | 7 | `+0.00497` | `0.06705` | `0.06695` | `0.555` / `0.445` | `0.515` / `0.485` | `0.767` / `0.233` | `0.868` / `0.133` |
| 720 | 30 | `-0.00012` | `0.03299` | `0.03304` | `0.525` / `0.475` | `0.532` / `0.468` | `0.863` / `0.138` | `0.927` / `0.072` |
| 2160 | 90 | `-0.00017` | `0.01746` | `0.01748` | `0.600` / `0.400` | `0.600` / `0.400` | `0.922` / `0.077` | `0.940` / `0.060` |
| 8760 | 365 | `+0.00050` | `0.00887` | `0.00887` | `0.547` / `0.453` | `0.550` / `0.450` | `0.930` / `0.070` | **`0.955` / `0.045`** |

At $H = 8{,}760$, $\hat{\beta}_1$ bias/RMSE is `+0.00016` / `0.00481`. Under alternatives $\beta_2 \in \{-0.02, -0.04, -0.06, -0.10\}$ at $H = 8{,}760$, CR1 empirical power rises cleanly from `0.045` (size) $\to$ `0.623` $\to$ `0.995` $\to$ `1.000` $\to$ `1.000`.

### 6.2 Summary of Verified IEEE 30-Bus 8,760-Hour Policy Counterfactual

**Peak-hour structural audit (`t = 4385`, load `231.777 MW`, 30 buses, 41 branches with 3 Tarjan bridges, 6 generators):**
- Base N-0: cost `$8094.1121/h`, LW LMP `$39.2543/MWh`, hub invariance error `0.00e0`, MS error `1.36e-12`, power-balance error `0.00e0 MW`, max violation `0.00e0 MW`.
- SC N-1 (1.15×/1.30× STE/emergency ratings): cost `$8108.7164/h`, LW LMP `$39.3101/MWh`, hub invariance error `0.00e0`, MS error `1.28e-12`, power-balance error `0.00e0 MW`, max violation `0.00e0 MW` (`cuts = 3`).

**Annual policy outcomes (`1,429,977.96 MWh` served, zero load shedding):**

| Regime | Priv. Cost (\$) | Tax Rev. (\$) | Load Pay (\$) | LW LMP (\$/MWh) | TW LMP 95% CI | Cong. Rent (\$) | Cong. Hrs | CO$_2$ (t) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (N-0) | `48,446,583.36` | `0.00` | `52,516,664.74` | `36.7255` | `[36.603, 36.673]` | `34,364.95` | `1,636` | `960,327.8` |
| N-1 Security | `48,451,698.97` | `0.00` | `52,599,179.67` | `36.7832` | `[36.643, 36.723]` | `76,195.79` | `2,026` | `961,271.4` |
| Carbon \$25/t | `52,862,389.56` | `15,852,755.56` | `76,788,091.31` | `53.6988` | `[53.343, 53.556]` | `3,110,351.79` | `8,717` | `634,110.2` |
| Carbon + Tx +25% | `52,484,523.32` | `15,692,004.61` | `75,296,145.74` | `52.6555` | `[52.231, 52.471]` | `2,038,353.54` | `8,626` | `627,680.2` |

Key verified economic takeaways:
- **N-1 reliability premium:** `+$5,115.61/yr` private cost (`+$0.0577/MWh` LW LMP, `+$41,830.84` congestion rent, `+390` congested hours).
- **\$25/tCO$_2$ carbon price:** abates **`326,217.6 tCO₂`** (**`33.97%`**) at an average private abatement cost of **`$13.54/tCO₂`**, while raising congestion rent nearly 90-fold (`$34,364.95` $\to$ `$3,110,351.79`).
- **Targeted +25% transmission upgrade on top-3 congested corridors** (0-based branch indices `34` [bus 25→27, `8,717` bind hrs, `$1,992,928.02` rent], `29` [bus 15→23, `6,448` bind hrs, `$960,611.54` rent], `28` [bus 21→22, `1,606` bind hrs, `$156,812.23` rent]): saves **`$377,866.25`** in private resource cost vs. carbon-only, cuts congestion rent by **`$1,071,998.25`**, abates an extra `6,430.0 tCO₂` (`332,647.6 t` total, **`34.64%`**), and lowers average private abatement cost from `$13.54` to **`$12.14/tCO₂`**.
- **Econometrics & Permutation Tests:** Carbon pass-through $\hat{\delta} = +16.80873\ \$/\text{MWh}$ (Analytic `0.01489`, HAC-24 `0.02907`, CR1 `0.03848`, $t = +436.84$, $R^2 = 0.9867$); transmission upgrade effect $\hat{\tau} = -1.10288\ \$/\text{MWh}$ (CR1 `0.02235`, $t = -49.35$, $p = 2.5070 \times 10^{-163}$). All six exact two-sample permutation tests ($B = 2{,}000$) yield $p = 4.9975 \times 10^{-4}$ ($= 1/2001$).

### 6.3 Compiling the Generated LaTeX Tables

`phd_replication` prints three complete tables delimited by `%%% BEGIN LATEX TABLE k %%%` and `%%% END LATEX TABLE k %%%`. Include these packages in your LaTeX preamble:

```latex
\usepackage{booktabs}
\usepackage{threeparttable}
\usepackage{amsmath}
```

---

## 7. Migrating Existing Stata, R, and Python Replication Code to `dcopf-rs`

Build the single zero-dependency CLI binary once (`cargo build --release`), then point your existing research workflow at `dcopf` using the zero-extra-crate wrappers.

### 7.1 Stata (`wrappers/stata/dcopf.ado`)

**Before (legacy Stata + slow Mata LP loop):**
```stata
* Custom Mata LinearProgram() loop over 8,760 hours + separate regressions
import delimited "benchmarks/data/parity.csv", clear
* ... hundreds of lines of B_bus, PTDF, LODF, simplex loop ...
regress lmp load, vce(robust)
newey lmp load, lag(24)
```

**After (`dcopf-rs` native `eclass` wrapper, zero SSC packages):**
```stata
adopath + "wrappers/stata"

* Single-period N-1 SC-DCOPF and PTDF/LODF matrices
dcopf, mode(ptdf) grid(ieee30) lodf matrices
matrix list e(ptdf)
dcopf, mode(solve) grid(ieee14) n1

* Full hourly dispatch + Analytic/HC1/HAC-24/CR1 econometrics in one call
import delimited "benchmarks/data/parity.csv", clear
dcopf, grid(ieee30) threads(8)
display e(total_production_cost)
display e(load_weighted_lmp_mean)
matrix list e(b)
matrix list e(se_hac)
matrix list e(se_cr1)
```

### 7.2 R (`wrappers/r/dcopf.R`)

**Before (legacy R + `lpSolve` / `Matrix` loop):**
```r
# Repeated hourly LP construction & manual sandwich::NeweyWest / clubSandwich calls
for (h in seq_len(nrow(df))) { ... }
```

**After (`dcopf-rs` zero-CRAN-requirement wrapper):**
```r
source("wrappers/r/dcopf.R")

p   <- dcopf_ptdf("ieee30", lodf = TRUE)       # p$ptdf_matrix (41x30), p$lodf_matrix (41x41)
sol <- dcopf_solve("ieee14", n1 = TRUE)        # sol$summary data.frame
est <- dcopf("benchmarks/data/parity.csv", grid = "ieee30", threads = 8L)
est$summary                                    # 1-row annual dispatch summary
est$ols_table                                  # tidy OLS / HC1 / HAC / CR1 inference table
```

### 7.3 Python (`wrappers/python/dcopf_py.py`)

**Before (legacy Python + SciPy/HiGHS loop + `statsmodels`):**
```python
from scipy.optimize import linprog
import statsmodels.api as sm
# Rebuilds inequality matrices inside Python loop over 8,760 hours (~3.7s on M4)
```

**After (`dcopf-rs` Python/NumPy wrapper, zero PyO3/CFFI):**
```python
import sys
sys.path.insert(0, "wrappers/python")
import dcopf_py as dcopf

p = dcopf.ptdf("ieee30", lodf=True)
H, L, is_islanding = p["ptdf_matrix"], p["lodf_matrix"], p["is_islanding"]

# Single-period nodal N-1 SC-DCOPF
nodal = dcopf.solve_nodal([1, 2, 3], [0.0, 25.0, 95.0], grid="ieee14", n1=True)
lmps = nodal["solution"]["nodal_lmps"]  # np.ndarray shape (14,)

# Parallel hourly dispatch + OLS/HC1/HAC/CR1 inference (~41 ms on M4 for 8,760h)
est = dcopf.estimate("benchmarks/data/scale.csv", grid="ieee30", threads=8)
beta   = est["price_load_ols"]["coefficients"]
se_hac = est["price_load_ols"]["se_newey_west_hac"]
se_cr1 = est["price_load_ols"]["se_cluster_cr1"]

# Standalone tabular OLS on arbitrary NumPy arrays
ols_res = dcopf.ols(y, X, feature_names=["load", "wind"])
```

### 7.4 Native Rust (`dcopf-core`) for Massive Monte Carlo & Policy Sweeps

For replication packages running thousands of annual counterfactuals, bootstrap iterations, or Monte Carlo cells (like `examples/phd_replication.rs`), depend directly on `dcopf-core` (zero external crates) and parallelize via `std::thread::scope` with per-thread `Xoshiro256PlusPlus` seeds—achieving bit-identical cross-architecture reproducibility (`0.0` diff across Apple Silicon hosts in `benchmarks/results.json`).

### 7.5 Journal Replication-Package Checklist

- [ ] Pin the exact `dcopf-rs` commit hash and Rust toolchain version (`rustc --version`).
- [ ] Run `bash scripts/verify.sh` (fmt, clippy `-D warnings`, release tests, zero hosted CI).
- [ ] Fix and document all PRNG seeds (`HourlyProfile`, `BootstrapConfig`, `permutation_test_two_sample`, Monte Carlo cells).
- [ ] Report `audit.merchandising_surplus_error`, `power_balance_error_mw`, and reference-hub invariance alongside Table 1.
- [ ] Document `rate_c_mw` emergency-rating calibration explicitly whenever running N-1 SC-DCOPF on legacy test networks (`case30`).
- [ ] Report both time-weighted and load-weighted LMP moments, cluster count $G$, HAC lag truncation $L$, and bootstrap block length $b$.

---

## 8. Academic References

1. **Schweppe, F. C., Caramanis, M. C., Tabors, R. D., & Bohn, R. E. (1988).** *Spot Pricing of Electricity*. Kluwer Academic Publishers.
2. **Hogan, W. W. (1992).** Contract Networks for Electric Power Transmission. *Journal of Regulatory Economics*, 4(3), 211–242.
3. **Litvinov, E., Zheng, T., Rosenwald, G., & Shamsollahi, P. (2004).** Marginal Loss Modeling in LMP Calculation. *IEEE Transactions on Power Systems*, 19(2), 880–888.
4. **Stott, B., Jardim, J., & Alsaç, O. (2009).** DC Power Flow Revisited. *IEEE Transactions on Power Systems*, 24(3), 1290–1300.
5. **Zimmerman, R. D., Murillo-Sánchez, C. E., & Thomas, R. J. (2011).** MATPOWER: Steady-State Operations, Planning, and Analysis Tools for Power Systems Research and Education. *IEEE Transactions on Power Systems*, 26(1), 12–19.
6. **Wood, A. J., Wollenberg, B. F., & Sheblé, G. B. (2013).** *Power Generation, Operation, and Control* (3rd ed.). John Wiley & Sons.
7. **Newey, W. K., & West, K. D. (1987).** A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. *Econometrica*, 55(3), 703–708.
8. **Cameron, A. C., & Miller, D. L. (2015).** A Practitioner's Guide to Cluster-Robust Inference. *Journal of Human Resources*, 50(2), 317–372.
9. **Politis, D. N., & Romano, J. P. (1994).** The Stationary Bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
10. **Phipson, B., & Smyth, G. K. (2010).** Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn. *Statistical Applications in Genetics and Molecular Biology*, 9(1), Article 39.
11. **MacKinnon, J. G., Nielsen, M. Ø., & Webb, M. D. (2023).** Cluster-Robust Inference: A Guide to Empirical Practice. *Journal of Econometrics*, 232(2), 272–299.
