# Real Empirical Public-Data Replication & Provenance (`dcopf-rs`)

Generated programmatically by `examples/real_data_analysis.py` using compiled pure-Rust `dcopf 0.1.0` (`4` worker threads, UTC `2026-12-29T17:24:23Z`). Every figure in this document is computed directly from primary U.S. Energy Information Administration (EIA) filings staged in `$REAL_DATA_DIR` and verified solver output from the compiled `dcopf` binary — zero synthetic or hand-entered estimates.

---

## 1. Primary Agency Provenance & Raw Sample Audit

| Dataset | Agency & Release Vintage | Filename (`$REAL_DATA_DIR`) | File Size | Data Rows | Columns | Distinct Plants | Coverage Notes |
|---|---|---|---:|---:|---:|---:|---|
| **EIA Form 860** | U.S. Energy Information Administration — *2025 Form EIA-860 Data - Schedule 3, 'Generator Data' (Operable Units Only)* | `eia_form860_generators_real.csv` | 3.62 MB | `14,999` | `73` | `4,874` | 50 U.S. states; operating years 1891–2025; `4,669` units carry RTO/ISO LMP node designations |
| **EIA Form 923** | U.S. Energy Information Administration — *Form EIA-923 Power Plant Operations Report, Schedule 2/3/5 (`YEAR = 2026` YTD)* | `eia_form923_gen_fuel_real.csv` | 2.91 MB | `7,875` | `97` | `3,545` | YTD monthly generation populated for January–May 2026 (`7,503`–`7,630` rows; 7 later months unreported `.`); `1,375` plants join directly to EIA-860 via `Plant Id == Plant Code` |

**Calibrated National U.S. Fleet (`dcopf-core::calibrate_eia_fleet`):** joining Form EIA-860 (2025 operable units) with Form EIA-923 (2026 YTD fuel consumption and net generation) yields **`14,927` calibrated generating units** totaling **`921,152.16` MW (`921.15` GW)** with a capacity-weighted mean short-run marginal cost (SRMC) of **`$32.3967/MWh`** under the documented baseline delivered-fuel price schedule (`$3.50/MMBtu` natural gas, `$2.50/MMBtu` bituminous coal, `$2.10/MMBtu` subbituminous coal, `$16.50/MMBtu` petroleum, `$8.50/MWh` nuclear, `$0.00/MWh` zero-fuel renewables).

### Table 1: Calibrated U.S. Generator Fleet Composition by Primary Fuel Class

| Fuel Category | Calibrated Units | Capacity (MW) | Capacity Share (%) | Median Heat Rate (MMBtu/MWh) | Cap-Weighted SRMC ($/MWh) |
|---|---:|---:|---:|---:|---:|
| Natural Gas (NG/OG) | `5,100` | `459,708.34` | `49.91%` | `10.457` | `$40.88` |
| Coal (BIT/SUB/LIG) | `437` | `167,998.22` | `18.24%` | `10.916` | `$29.06` |
| Hydroelectric (WAT) | `3,990` | `102,715.21` | `11.15%` | `0.000` | `$0.00` |
| Nuclear (NUC) | `96` | `98,423.30` | `10.68%` | `0.000` | `$8.50` |
| Wind (WND) | `671` | `48,003.08` | `5.21%` | `0.000` | `$0.00` |
| Petroleum (DFO/RFO) | `2,817` | `26,550.67` | `2.88%` | `11.081` | `$193.39` |
| Biomass / Geothermal / LFG | `1,394` | `10,089.60` | `1.10%` | `11.359` | `$14.93` |
| Solar PV (SUN) | `278` | `4,272.28` | `0.46%` | `0.000` | `$0.00` |
| Other / Storage | `144` | `3,391.46` | `0.37%` | `3.412` | `$12.71` |

---

## 2. Panel 1: National EIA-860/923 Fleet Mapped onto Standard Transmission Networks

The compiled pure-Rust `dcopf` CLI natively ingests the raw EIA-860 and EIA-923 CSVs (`dcopf estimate --input eia_form860_generators_real.csv --eia923 eia_form923_gen_fuel_real.csv`), maps the empirical 14,927-unit merit order onto each transmission network via capacity-quantile matching (`apply_eia_calibration`), and solves base DC-OPF, N-1 Security-Constrained DC-OPF, multi-hour dispatch, and post-dispatch price-load OLS/HC1/HAC/CR1 econometrics.

### Table 2: Single-Period Base DC-OPF, N-1 SC-DCOPF & Multi-Hour Dispatch on EIA-Calibrated Networks

| Network | Dispatch Horizon | Base Cost ($/h) | Base LW LMP ($/MWh) | Base Rent ($/h) | N-1 Cost ($/h) | N-1 LW LMP ($/MWh) | N-1 Rent ($/h) | Multi-Hr LW LMP Mean ($/MWh) | Price-Load OLS Slope ($/MWh per MW) | CR1 / HAC SE | Max MS Identity Error ($/h) | CLI Wall Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **ieee14** | `8,760h` | `$1,710.77` | `$19.5232` | `$3,345.73` | `$3,563.13` | `$32.4495` | `$3,569.45` | `$19.0784` | `0.04783` | `0.00325` / `0.00325` | `4.55e-13` | `100.9` |
| **ieee30** | `8,760h` | `$1,551.56` | `$36.8026` | `$310.79` | `$2,039.24` | `$42.5587` | `$5,339.49` | `$22.1345` | `0.43430` | `0.00406` / `0.00399` | `5.68e-13` | `108.9` |
| **ieee118** | `168h` | `$2,245.14` | `$8.0823` | `$12,423.82` | `$3,826.30` | `$8.1627` | `$11,250.73` | `$3.9892` | `0.00751` | `0.00045` / `0.00038` | `5.46e-12` | `91.7` |
| **synthetic300** | `168h` | `$172,024.10` | `$41.6031` | `$0.00` | `$172,902.40` | `$41.5712` | `$5,181.72` | `$40.1536` | `0.00204` | `0.00021` / `0.00018` | `1.73e-11` | `96.3` |

### Table 3: Exact Numerical Verification (`dcopf parity` on EIA-860/923 Calibrated Networks)

| Network | Buses / Branches | Islanding Bridges | PTDF Solve Residual | PTDF vs Direct $B_{\text{bus}}$ Err | LODF vs Direct Outage Err | 4-Way Cost Diff (Simplex/IPM × PTDF/Angle) | 4-Way LMP Max Diff | Parity Pass ($\le 10^{-8}$) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **ieee14** | `14 / 20` | `1` | `7.94e-17` | `8.53e-14` | `3.98e-13` | `4.72e-10` | `2.99e-12` | `PASS` |
| **ieee30** | `30 / 41` | `3` | `7.49e-17` | `7.11e-14` | `3.85e-13` | `3.34e-09` | `2.06e-10` | `PASS` |
| **ieee118** | `118 / 186` | `9` | `9.32e-17` | `3.82e-12` | `5.91e-12` | `5.98e-10` | `1.62e-12` | `PASS` |

**Key Diagnostics (Panel 1):**
- Enforcing N-1 transmission security on the EIA-calibrated IEEE 30-bus grid raises dispatch production cost by **`+$487.68/h` (`+31.4%`)** and expands hourly congestion rent from `$310.79/h` to `$5,339.49/h` as post-contingency thermal limits bind on three corridors (`max_n1_flow_violation_mw = 0.0`).
- On the 118-bus, 54-generator network, N-1 security raises dispatch cost by **`+$1,581.16/h` (`+70.4%`)** while keeping Hogan's merchandising surplus identity exact to `5.46e-12` $/h.
- All three IEEE networks pass 4-way solver parity (PTDF/Angle × RevisedSimplex/InteriorPoint) and exact PTDF/LODF direct-solve checks well below $10^{-8}$.

---

## 3. Panel 2: Real Regional U.S. ISO / Balancing Authority Sub-Fleet Comparison

To isolate how real regional generation mixes drive nodal pricing, congestion rent, and price-load elasticity, we join EIA-860 operable generators directly to EIA-923 `Balancing Authority Code` by `Plant Id == Plant Code` (excluding EIA's `State-Fuel Level Increment` aggregate rows) and solve each ISO's observed empirical fleet on IEEE 30-bus (8,760h) and IEEE 118-bus (168h) via `dcopf estimate`.

### Table 4: Regional ISO / Balancing Authority Empirical Fleet Characteristics & IEEE 30-Bus (8,760h) Dispatch

| BA Code | Region / ISO | Matched Units | Matched Cap (GW) | 2026 YTD Gen (TWh) | Zero-Carbon Cap Share | Gas Cap Share | Coal Cap Share | Fleet Wtd Mean SRMC ($/MWh) | Base LW LMP ($/MWh) | N-1 LW LMP ($/MWh) | 8,760h LW LMP Mean ($/MWh) | Congested Hrs (of 8,760) | Price-Load Slope ($/MWh per MW) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PJM** | PJM Interconnection | `689` | `125.26` | `330.04` | `33.3%` | `37.1%` | `27.7%` | `$28.90` | `$31.15` | `$39.95` | `$20.93` | `1,636` | `0.37345` |
| **MISO** | Midcontinent ISO | `793` | `109.95` | `243.49` | `16.5%` | `41.7%` | `39.0%` | `$31.61` | `$30.84` | `$37.20` | `$27.58` | `1,636` | `0.08041` |
| **ERCO** | ERCOT (Texas) | `324` | `62.49` | `180.30` | `14.8%` | `62.8%` | `21.8%` | `$31.04` | `$35.38` | `$39.31` | `$28.23` | `1,636` | `0.15260` |
| **SWPP** | Southwest Power Pool | `247` | `42.47` | `94.21` | `7.5%` | `46.8%` | `44.7%` | `$33.94` | `$37.49` | `$40.37` | `$30.36` | `1,636` | `0.12476` |
| **CISO** | California ISO | `455` | `35.22` | `46.80` | `35.8%` | `63.0%` | `0.2%` | `$27.89` | `$37.04` | `$42.06` | `$21.33` | `1,636` | `0.42440` |
| **NYIS** | New York ISO | `188` | `27.34` | `47.12` | `31.4%` | `62.6%` | `0.0%` | `$38.65` | `$39.34` | `$45.08` | `$24.40` | `1,636` | `0.48690` |
| **ISNE** | ISO New England | `164` | `19.74` | `33.83` | `29.6%` | `48.5%` | `2.2%` | `$54.34` | `$37.38` | `$43.09` | `$22.33` | `1,636` | `0.44186` |
| **BPAT** | Bonneville Power Admin. | `191` | `23.30` | `37.53` | `89.9%` | `6.8%` | `2.9%` | `$4.46` | `$0.00` | `$0.00` | `$0.00` | `1,636` | `0.00000` |

### Table 5: Regional ISO Sub-Fleets Mapped onto IEEE 118-Bus (54 Generators, 168h)

| BA Code | Base Cost ($/h) | Base LW LMP ($/MWh) | N-1 Cost ($/h) | N-1 LW LMP ($/MWh) | 168h LW LMP Mean ($/MWh) | 168h Production Cost ($k) | 168h Congestion Rent ($k) | Max MS Error ($/h) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PJM** | `$19,934.22` | `$8.5009` | `$20,121.33` | `$8.4448` | `$8.5008` | `$2,599.03` | `$714.11` | `6.37e-12` |
| **MISO** | `$27,153.60` | `$18.0626` | `$29,760.37` | `$18.6411` | `$12.2296` | `$3,840.86` | `$1,382.95` | `3.64e-12` |
| **ERCO** | `$28,297.17` | `$22.4145` | `$31,703.27` | `$22.6354` | `$21.3818` | `$5,205.36` | `$1,000.06` | `3.64e-12` |
| **SWPP** | `$64,617.84` | `$26.6859` | `$65,485.65` | `$26.5931` | `$25.8228` | `$9,385.99` | `$436.98` | `7.28e-12` |
| **CISO** | `$1.72` | `$0.0009` | `$1.83` | `$0.0010` | `$0.0007` | `$0.19` | `$0.10` | `0.00e+00` |
| **NYIS** | `$1.98` | `$0.0028` | `$165.16` | `$2.0371` | `$0.7000` | `$15.27` | `$184.11` | `9.09e-13` |
| **ISNE** | `$7,494.37` | `$8.1034` | `$9,362.66` | `$7.8317` | `$6.8200` | `$771.55` | `$1,207.65` | `1.82e-12` |
| **BPAT** | `$1.72` | `$0.0009` | `$1.83` | `$0.0010` | `$0.0007` | `$0.19` | `$0.10` | `0.00e+00` |

**Economic Interpretation (Panel 2):**
- **Hydro-dominated Northwest (`BPAT`)** carries `89.9%` zero-carbon capacity in the EIA-860/923 matched sample (`$4.46/MWh` fleet-weighted SRMC), collapsing annual IEEE 30-bus LW LMP to **`$0.00/MWh`**.
- **Gas-heavy Texas (`ERCO`)** (`62.8%` natural gas capacity share) and **mixed coal/gas/nuclear (`PJM`)** (`27.7%` coal, `37.1%` gas, `33.3%` zero-carbon) exhibit much steeper merit-order slopes, driving annual IEEE 30-bus LW LMPs of **`$28.23/MWh`** and **`$20.93/MWh`**, respectively.

---

## 4. Panel 3: Natural Gas Fuel-Price Regime Counterfactual (14,927-Unit EIA Fleet)

Holding all empirical EIA-860 capacities and EIA-923 heat rates fixed while varying the delivered natural gas price across four market regimes (`$2.00`, `$3.50`, `$6.00`, and `$9.00/MMBtu`) quantifies real merit-order fuel pass-through (implied marginal heat rate $\Delta \text{LMP} / \Delta P_{\text{gas}}$ in MMBtu/MWh) and congestion-rent amplification.

### Table 6: Fuel-Price Sensitivity on Full EIA-860/923 Fleet (IEEE 30-Bus 8,760h & IEEE 118-Bus 168h)

| Natural Gas Regime | Fleet Wtd Mean SRMC ($/MWh) | IEEE-30 Base LW LMP ($/MWh) | IEEE-30 N-1 LW LMP ($/MWh) | IEEE-30 8,760h LW LMP ($/MWh) | IEEE-30 Annual Cost ($M) | IEEE-30 Annual Rent ($M) | Implied Pass-Through vs $3.50 (MMBtu/MWh) | IEEE-118 Base LW LMP ($/MWh) | IEEE-118 168h LW LMP ($/MWh) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Low Gas ($2.00/MMBtu)** | `$24.42` | `$25.38` | `$28.75` | `$17.56` | `$7.802` | `$0.126` | `+3.047` | `$8.08` | `$3.99` |
| **EIA Baseline ($3.50/MMBtu)** | `$32.40` | `$36.80` | `$42.56` | `$22.13` | `$8.523` | `$0.529` | Baseline | `$8.08` | `$3.99` |
| **Winter Stress ($6.00/MMBtu)** | `$45.69` | `$57.10` | `$65.26` | `$27.20` | `$9.098` | `$1.841` | `+2.027` | `$8.08` | `$3.99` |
| **LNG/2022 Shock ($9.00/MMBtu)** | `$61.65` | `$81.21` | `$92.71` | `$32.86` | `$9.697` | `$3.478` | `+1.951` | `$8.08` | `$3.99` |

**Economic Interpretation (Panel 3):**
- On the **gas-marginal IEEE 30-bus grid**, moving Henry Hub from `$2.00` to `$9.00/MMBtu` raises single-period base LW LMP from `$25.38` to `$81.21/MWh` (implied base marginal heat rate **`7.98` MMBtu/MWh**) and amplifies annual 8,760h congestion rent by **`27.6×`** (`$0.126M` to `$3.478M`) as the spread between constrained zero-carbon/coal buses and gas-marginal buses widens.
- By contrast, on the **high-reserve IEEE 118-bus grid** (4,242 MW peak load against 9,966 MW installed capacity across 54 generators), the lowest capacity quantiles of the 14,927-unit national fleet (zero-fuel hydro/wind/solar plus `$8.50/MWh` nuclear) serve load without dispatching natural gas on the margin — yielding invariant `$8.08/MWh` base and `$3.99/MWh` 168h LW LMPs across gas regimes, a classic structural demonstration of zero-carbon inframarginal insulation.

---

## 5. Panel 4: Plant-Level Empirical Heat-Rate Econometrics (Pure-Rust `dcopf.ols`)

Aggregating EIA-860 summer capacities and EIA-923 2026 YTD fuel consumption / net generation at the `(Plant Code, Technology Class)` level — properly combining `CA + CT + CS + CC` combined-cycle blocks so CCGT plant heat rates are thermodynamically complete — yields **`n = 948` matched U.S. thermal plant blocks** (`Net Generation > 100 MWh`, `3.5 <= HR <= 25.0 MMBtu/MWh`, valid `Operating Year` 1920–2025).

### Table 7: Observed U.S. Thermal Heat-Rate Distribution by Technology Class (EIA-860/923 Matched Sample)

| Technology Class | Plant Blocks ($n$) | Total Summer Cap (MW) | Median Heat Rate (MMBtu/MWh) | IQR [P25, P75] | Unweighted Mean | Gen-Weighted Mean ($\sum \text{MMBtu} / \sum \text{MWh}$) | Mean Unit Age (yrs) | Mean YTD CF |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `NG_CCGT` | `340` | `230,886.1` | `7.664` | `[7.117, 10.662]` | `8.572` | `7.959` | `22.2` | `0.440` |
| `NG_GT_IC` | `256` | `57,611.2` | `10.735` | `[6.579, 12.102]` | `10.040` | `9.114` | `24.7` | `0.248` |
| `NG_STEAM` | `109` | `50,559.6` | `10.861` | `[6.810, 11.942]` | `10.069` | `10.803` | `53.1` | `0.270` |
| `COAL` | `168` | `162,824.2` | `10.895` | `[10.275, 11.679]` | `10.790` | `10.691` | `43.3` | `0.402` |
| `OIL` | `75` | `10,439.6` | `11.281` | `[9.973, 13.000]` | `11.155` | `11.082` | `44.0` | `0.150` |

### Table 8: OLS Determinants of Plant-Level Heat Rate (`MMBtu/MWh`) — Estimated via Rust `dcopf.ols`

Reference category is non-CHP Natural Gas Combined-Cycle (`NG_CCGT`). All point estimates, Householder-QR analytic SEs, HC1 heteroskedasticity-robust sandwich SEs, and Newey-West HAC SEs are computed natively by the compiled Rust `dcopf` binary.

| Regressor | Estimate | Analytic SE | HC1 SE | Newey-West HAC SE | $t$-stat (HC1) | $p$-value (HC1) |
|---|---:|---:|---:|---:|---:|---:|
| `intercept` | `+10.7031` | `0.4802` | `0.5977` | `0.6211` | `+17.906` | `<0.0001` |
| `is_ng_gt_ic` | `+1.1801` | `0.2134` | `0.2198` | `0.2400` | `+5.370` | `<0.0001` |
| `is_ng_steam` | `+0.3210` | `0.3149` | `0.3611` | `0.3719` | `+0.889` | `0.3743` |
| `is_coal` | `+1.0853` | `0.2437` | `0.2533` | `0.2792` | `+4.284` | `<0.0001` |
| `is_oil` | `+0.4132` | `0.3609` | `0.4047` | `0.4140` | `+1.021` | `0.3075` |
| `is_chp_plant` | `-3.7358` | `0.2028` | `0.2467` | `0.2705` | `-15.143` | `<0.0001` |
| `log_summer_mw` | `-0.0996` | `0.0626` | `0.0802` | `0.0811` | `-1.242` | `0.2147` |
| `age_years_2025` | `+0.0341` | `0.0065` | `0.0078` | `0.0084` | `+4.347` | `<0.0001` |
| `ytd_capacity_factor` | `-3.3810` | `0.3007` | `0.2953` | `0.3195` | `-11.448` | `<0.0001` |

**Model Fit (`dcopf.ols`):** $N = 948$, $k = 9$, residual DOF $= 939$, $R^2 = 0.5123$, Adjusted $R^2 = 0.5082$, $F = 123.30$ ($p$ <0.0001), Wald $\chi^2 = 1006.25$.

**Thermodynamic & Economic Findings (Panel 4):**
- Relative to non-CHP Combined-Cycle Natural Gas (`NG_CCGT`, median `7.664` MMBtu/MWh, generation-weighted `7.959` MMBtu/MWh), controlling for CHP status, plant scale, vintage, and utilization, simple-cycle gas turbines/IC engines burn **`+1.180` MMBtu/MWh** more fuel per MWh (HC1 SE `0.220`), steam coal units burn **`+1.085` MMBtu/MWh** more (HC1 SE `0.253`), and petroleum units burn **`+0.413` MMBtu/MWh** more (HC1 SE `0.405`).
- Controlling for industrial cogeneration (`is_chp_plant` coef **`-3.736` MMBtu/MWh**, HC1 SE `0.247`) captures EIA-923's electric-vs-steam fuel allocation at CHP facilities, while higher plant utilization (`ytd_capacity_factor` coef **`-3.381`**, HC1 SE `0.295`) reduces part-load thermal losses and plant scale (`log_summer_mw` coef `-0.0996`) and vintage (`age_years_2025` coef `+0.0341` MMBtu/MWh/yr) capture residual plant heterogeneity.

---

## 6. Reproducibility & Storage Policy

```bash
# Build pure-Rust binary (zero external crates)
cargo build --release

# Reproduce all tables, diagnostics, and docs/EMPIRICAL_RESULTS.md from $REAL_DATA_DIR
python3 examples/real_data_analysis.py --data-dir "$REAL_DATA_DIR" --threads 4

# Run 100% local CI verification gate
bash scripts/verify.sh
```

- Raw EIA Form 860/923 CSVs reside in `$REAL_DATA_DIR` outside Git; derived sub-fleet CSVs are materialized inside an ephemeral `tempfile.TemporaryDirectory()` and automatically removed on exit.
- `benchmarks/data/*.csv` remains gitignored (`.gitignore`), ensuring zero large (>1 MB) CSV files are committed to the repository.
