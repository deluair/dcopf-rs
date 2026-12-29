# Mathematical Specification: `dcopf-rs`

**Power Grid Nodal Pricing: Sparse PTDF/LODF, Security-Constrained DC-OPF & Exact LMP Decomposition in Pure Base Rust**

Parity tolerance target: $\le 10^{-8}$ absolute/relative error across PTDF/LODF matrices, optimal generator dispatch (MW), total production cost (\$/h), and nodal Locational Marginal Prices (\$/MWh) relative to MATPOWER / HiGHS / SciPy reference solutions.

---

## 1. Network Topology, Notation, and Per-Unit Conventions

Consider an electric power transmission network modeled as a directed multigraph $\mathcal{G} = (\mathcal{N}, \mathcal{L})$:

- $\mathcal{N} = \{0, 1, \dots, N-1\}$: set of $N$ buses (nodes), indexed contiguously after canonical mapping from external bus IDs. Exactly one bus $r \in \mathcal{N}$ per connected component is designated the **reference (slack) bus** with voltage angle $\theta_r = 0$.
- $\mathcal{L} = \{0, 1, \dots, L-1\}$: set of $L$ in-service transmission branches (lines and phase-shifting/tap-changing transformers). Each branch $\ell \in \mathcal{L}$ connects an ordered pair $(i_\ell, j_\ell) \in \mathcal{N} \times \mathcal{N}$ with $i_\ell \neq j_\ell$. Parallel circuits between the same bus pair are represented as distinct branch indices $\ell_1 \neq \ell_2$ (multigraph).
- $\mathcal{U} = \{0, 1, \dots, G-1\}$: set of $G$ in-service generating units, where unit $g \in \mathcal{U}$ resides at bus $b(g) \in \mathcal{N}$.
- $S_{\text{base}} > 0$: system per-unit power base in MVA (standard IEEE value $S_{\text{base}} = 100.0\ \text{MVA}$).

### 1.1 Structural Incidence Matrices

1. **Branch-to-bus incidence matrix** $A \in \{-1, 0, +1\}^{L \times N}$:
   $$A_{\ell, k} = \begin{cases} +1 & \text{if } k = i_\ell \text{ (from-bus)}, \\ -1 & \text{if } k = j_\ell \text{ (to-bus)}, \\ 0 & \text{otherwise.} \end{cases}$$
   Every row satisfies $A \mathbf{1}_N = \mathbf{0}_L$.

2. **Generator-to-bus incidence matrix** $C_g \in \{0, 1\}^{N \times G}$:
   $$(C_g)_{i, g} = \begin{cases} 1 & \text{if } b(g) = i, \\ 0 & \text{otherwise.} \end{cases}$$

3. **Nodal real-power injection vector** $\mathbf{p}_{\text{inj}} \in \mathbb{R}^N$ (in MW):
   $$\mathbf{p}_{\text{inj}} = C_g \mathbf{p}_g - \mathbf{p}_d,$$
   where $\mathbf{p}_g \in \mathbb{R}^G$ is generator active power output (MW) and $\mathbf{p}_d \in \mathbb{R}^N$ is fixed nodal active demand (MW).

---

## 2. DC Power Flow Linearization and Bus-Susceptance System

### 2.1 Derivation from AC Power Flow Equations

In steady-state AC power flow (Wood, Wollenberg & Sheble, 2013; Stott, Jardim & Alsac, 2009), active power flowing from bus $i_\ell$ to bus $j_\ell$ on branch $\ell$ with series admittance $y_\ell = g_\ell + j b_\ell^{\text{ac}} = (r_\ell + j x_\ell)^{-1}$, off-nominal turns ratio $\tau_\ell > 0$ ($\tau_\ell = 1$ for transmission lines and nominal transformers), and phase-shift angle $\phi_\ell$ (radians, positive shifting voltage phase from $i_\ell$ toward $j_\ell$) is:
$$f_\ell^{\text{ac}} = S_{\text{base}} \left[ \frac{g_\ell}{\tau_\ell^2} |V_{i_\ell}|^2 - \frac{|V_{i_\ell}||V_{j_\ell}|}{\tau_\ell} \left( g_\ell \cos(\theta_{i_\ell} - \theta_{j_\ell} - \phi_\ell) + b_\ell^{\text{ac}} \sin(\theta_{i_\ell} - \theta_{j_\ell} - \phi_\ell) \right) \right].$$

Applying the three classical DC power flow approximations (Stott, Jardim & Alsac, 2009):
1. **Flat voltage profile:** $|V_i| = 1.0\ \text{p.u.}$ for all $i \in \mathcal{N}$.
2. **Lossless transmission:** $r_\ell \ll |x_\ell| \implies g_\ell \approx 0$ and $b_\ell^{\text{ac}} \approx -1 / x_\ell$.
3. **Small angle differences:** $|\theta_{i_\ell} - \theta_{j_\ell} - \phi_\ell| \ll 1 \implies \sin(\theta_{i_\ell} - \theta_{j_\ell} - \phi_\ell) \approx \theta_{i_\ell} - \theta_{j_\ell} - \phi_\ell$.

Define the effective branch DC susceptance (in p.u. on $S_{\text{base}}$):
$$b_\ell = \frac{1}{\tau_\ell x_\ell}, \qquad \text{with } \tau_\ell = \begin{cases} \text{tap}_\ell & \text{if } \text{tap}_\ell > 0, \\ 1.0 & \text{if } \text{tap}_\ell = 0 \text{ (MATPOWER convention).} \end{cases}$$
(Note: Setting `ignore_tap_ratios = true` reproduces the unity-tap B' approximation $\tau_\ell \equiv 1$; default `ignore_tap_ratios = false` matches MATPOWER `makeBdc` exactly.)

### 2.2 Matrix Form of the DC Power Flow Equations

Define the diagonal branch susceptance matrix $D_b = \operatorname{diag}(S_{\text{base}} b_0, \dots, S_{\text{base}} b_{L-1}) \in \mathbb{R}^{L \times L}$ (units: MW/rad). Then:

1. **Branch susceptance matrix** $B_f \in \mathbb{R}^{L \times N}$:
   $$B_f = D_b A, \qquad (B_f)_{\ell, i_\ell} = +S_{\text{base}} b_\ell, \quad (B_f)_{\ell, j_\ell} = -S_{\text{base}} b_\ell.$$

2. **Phase-shifter flow offset** $\mathbf{f}_{\text{shift}} \in \mathbb{R}^L$ (MW) and **nodal shift injection** $\mathbf{p}_{\text{shift}} \in \mathbb{R}^N$ (MW):
   $$(f_{\text{shift}})_\ell = -S_{\text{base}} b_\ell \phi_\ell, \qquad \mathbf{p}_{\text{shift}} = A^T \mathbf{f}_{\text{shift}}.$$
   Observe $\mathbf{1}_N^T \mathbf{p}_{\text{shift}} = \mathbf{1}_N^T A^T \mathbf{f}_{\text{shift}} = (A \mathbf{1}_N)^T \mathbf{f}_{\text{shift}} = 0$.

3. **Branch flow vector** $\mathbf{f} \in \mathbb{R}^L$ (MW):
   $$\mathbf{f} = B_f \boldsymbol{\theta} + \mathbf{f}_{\text{shift}}.$$

4. **Bus susceptance (weighted graph Laplacian) matrix** $B_{\text{bus}} \in \mathbb{R}^{N \times N}$ (MW/rad):
   $$B_{\text{bus}} = A^T D_b A = A^T B_f.$$
   Explicitly,
   $$(B_{\text{bus}})_{ij} = \begin{cases} \displaystyle\sum_{\ell : i_\ell = i \text{ or } j_\ell = i} S_{\text{base}} b_\ell & \text{if } i = j, \\[10pt] -\displaystyle\sum_{\ell : \{i_\ell, j_\ell\} = \{i, j\}} S_{\text{base}} b_\ell & \text{if } i \neq j. \end{cases}$$

5. **Nodal power balance equations** (MW):
   $$B_{\text{bus}} \boldsymbol{\theta} = \mathbf{p}_{\text{inj}} - \mathbf{p}_{\text{shift}} = C_g \mathbf{p}_g - \mathbf{p}_d - \mathbf{p}_{\text{shift}}.$$

### 2.3 Spectral Properties and Slack-Bus Reduction

For a connected network with strictly positive branch reactances ($x_\ell > 0 \implies b_\ell > 0$ for all $\ell \in \mathcal{L}$):
- $B_{\text{bus}}$ is symmetric positive semidefinite ($B_{\text{bus}} \succeq 0$) with $\operatorname{ker}(B_{\text{bus}}) = \operatorname{span}\{\mathbf{1}_N\}$ and $\operatorname{rank}(B_{\text{bus}}) = N - 1$.
- Hence a solution $\boldsymbol{\theta}$ exists if and only if total active power balances globally:
  $$\mathbf{1}_N^T (\mathbf{p}_{\text{inj}} - \mathbf{p}_{\text{shift}}) = \mathbf{1}_N^T (C_g \mathbf{p}_g - \mathbf{p}_d) = \sum_{g=1}^G p_g - \sum_{i=1}^N p_{d,i} = 0.$$
- Let $\mathcal{R} = \mathcal{N} \setminus \{r\}$ be the $(N-1)$ non-slack bus indices and let $E_{\mathcal{R}} \in \mathbb{R}^{N \times (N-1)}$ be the canonical injection matrix inserting a zero at index $r$. The **reduced bus susceptance matrix**
  $$B' = E_{\mathcal{R}}^T B_{\text{bus}} E_{\mathcal{R}} \in \mathbb{R}^{(N-1) \times (N-1)}$$
  is **strictly symmetric positive definite** ($B' \succ 0$) and diagonally dominant with strict diagonal dominance on all neighbors of $r$ (an M-matrix when all $b_\ell > 0$).
- Fixing $\theta_r = 0$, the unique angle vector is:
  $$\boldsymbol{\theta}_{\mathcal{R}} = (B')^{-1} E_{\mathcal{R}}^T (\mathbf{p}_{\text{inj}} - \mathbf{p}_{\text{shift}}), \qquad \boldsymbol{\theta} = E_{\mathcal{R}} \boldsymbol{\theta}_{\mathcal{R}} = \widetilde{B}^{-1} (\mathbf{p}_{\text{inj}} - \mathbf{p}_{\text{shift}}),$$
  where the **generalized slack inverse** $\widetilde{B}^{-1} \in \mathbb{R}^{N \times N}$ is defined by:
  $$\widetilde{B}^{-1} \equiv E_{\mathcal{R}} (B')^{-1} E_{\mathcal{R}}^T.$$

**Series-Compensated (Negative Reactance) Branches:** If any branch has $x_\ell < 0$, $B'$ remains symmetric but may become indefinite. `dcopf-core` checks pivot positivity during Cholesky/LDL$^T$ factorization; if any $d_k \le 0$ (non-SPD), it automatically uses symmetric indefinite $L D L^T$ or pivoted sparse LU without failing silently.

---

## 3. Sparse Matrix Representation and Direct Factorization

Power transmission grids are planar or near-planar graphs with average nodal degree $\bar{d} = 2L/N \in [2.5, 4.0]$. Direct dense factorization costs $O(N^3)$ flops and $O(N^2)$ memory; exploiting sparsity reduces factorization to $O(N^{1.2}\text{–}N^{1.5})$ flops and $O(N \log N)$ nonzeros.

### 3.1 Compressed Sparse Formats (CSC / CSR)
- **CSC (`CscMatrix`):** `col_ptr: Vec<usize>` (length $n+1$), `row_idx: Vec<usize>` (sorted ascending within each column), `values: Vec<f64>`. Ideal for column-oriented left-looking Cholesky and Gilbert-Peierls LU.
- **CSR (`CsrMatrix`):** `row_ptr: Vec<usize>` (length $m+1$), `col_idx: Vec<usize>`, `values: Vec<f64>`. Ideal for LP constraint row traversal and SpMV $A x$.
- Duplicate entries assembled from triplets (e.g., parallel transmission lines) are summed deterministically during COO-to-CSC/CSR conversion.

### 3.2 Fill-Reducing Permutation: Minimum Degree / AMD
Before factoring $M \in \mathbb{R}^{n \times n}$ (either $B'$ or interior-point normal equations $A \Theta A^T$), compute a symmetric permutation $P$ on the sparsity graph $G(M)$ via **Minimum Degree / Approximate Minimum Degree (AMD)** ordering (Davis, 2006):
1. Construct quotient graph of active nodes and cliques.
2. Repeatedly select pivot vertex $v$ minimizing external degree $\text{deg}(v)$ (breaking ties deterministically by index), eliminate $v$, and merge its neighbors into an element clique.
3. Obtain permutation $\mathbf{p}$ and inverse permutation $\mathbf{p}^{-1}$ minimizing fill-in $\text{nnz}(L)$ in $P M P^T = L D L^T$.

### 3.3 Sparse $L D L^T$ and Cholesky Factorization ($P M P^T = L D L^T$)
Given permuted symmetric matrix $\bar{M} = P M P^T \in \mathbb{R}^{n \times n}$:
1. **Elimination tree (`etree`):** For each column $j = 0, \dots, n-1$, compute parent $\operatorname{parent}[j] = \min\{i > j : L_{ij} \neq 0\}$ in $O(\text{nnz}(\bar{M}) \alpha(n))$ time using path compression.
2. **Symbolic reach (`ereach`):** The nonzero pattern of row $k$ of $L$ is the union of tree paths from every $j < k$ with $\bar{M}_{jk} \neq 0$ up to root $k$.
3. **Up-looking / Left-looking numerical factorization:** For $k = 0, \dots, n-1$:
   - Scatter upper-triangle column $\bar{M}_{:, k}$ into dense work array $y$.
   - For each $i \in \operatorname{reach}(k)$ in topological order ($i < k$):
     $$y_i \leftarrow y_i, \qquad \ell_{ki} = \frac{y_i}{d_i}, \qquad d_k \leftarrow d_k - \ell_{ki} y_i, \qquad y_j \leftarrow y_j - L_{ji} y_i \text{ for } j \in \operatorname{struct}(L_{:, i}), j > i.$$
   - For strict Cholesky ($L L^T$), require $d_k > \varepsilon_{\text{piv}} \|\bar{M}\|_\infty$ and store $L_{\text{chol}} = L D^{1/2}$. For $L D L^T$, store unit lower-triangular $L$ and diagonal $D$ separately (avoids square roots and handles regularized indefinite pivots cleanly).
4. **Triangular solve:** To solve $M x = b$, permute $\bar{b} = P b$, solve $L z = \bar{b}$, scale $w = D^{-1} z$, solve $L^T \bar{x} = w$, and unpermute $x = P^T \bar{x}$.
5. **Iterative refinement:** Perform up to $k_{\max} = 2$ steps of fixed-precision iterative refinement:
   $$r^{(m)} = b - M x^{(m)}, \qquad M \delta x^{(m)} = r^{(m)}, \qquad x^{(m+1)} = x^{(m)} + \delta x^{(m)},$$
   accepting the update only if $\|r^{(m+1)}\|_\infty < \|r^{(m)}\|_\infty$.

### 3.4 Sparse Left-Looking LU Factorization ($P_r M P_c = L U$) for General Systems & LP Bases
Used for general nonsingular matrices and Revised Simplex basis matrices $B \in \mathbb{R}^{m \times m}$ (Gilbert & Peierls, 1988; Davis, 2006):
1. For column $k = 0, \dots, m-1$:
   - Perform DFS reachability on directed graph of $L_{:, 0:k-1}$ from nonzero rows of $M_{:, k}$ to obtain exact nonzero pattern of sparse triangular solve $L x = M_{:, k}$ in $O(\text{flops})$ time.
   - Copy $x_i$ for $i < k$ into $U_{:, k}$.
   - Apply **partial threshold pivoting** on unpivoted rows $i \ge k$: choose pivot row $p$ satisfying $|x_p| \ge \tau_{\text{piv}} \max_{i \ge k} |x_i|$ (with $\tau_{\text{piv}} = 0.1$ balancing stability and sparsity; fallback to full partial pivoting $\tau_{\text{piv}} = 1.0$ if growth exceeds $10^6$).
   - If $|x_p| \le \varepsilon_{\text{sing}} \|M\|_\infty$, report `DcopfError::SingularMatrix`.
   - Swap pivot row into position $k$, set $U_{kk} = x_p$, and scale $L_{ik} = x_i / U_{kk}$ for remaining rows.
2. **Product-form / Forrest-Tomlin Basis Updates:** In Revised Simplex, replacing column $p$ of $B$ with entering column $a_q$ ($\bar{a}_q = B^{-1} a_q$) appends an elementary eta column $E_t$ (or Forrest-Tomlin row-spike update to $U$) for $t = 1, \dots, T_{\text{refac}}$ (default $T_{\text{refac}} = 50$ or whenever eta nonzeros exceed $2\,\text{nnz}(L+U)$), then triggers full sparse LU refactorization to suppress roundoff drift.

---

## 4. Exact Power Transfer Distribution Factors (PTDF) and N-1 / N-k LODF

### 4.1 Exact PTDF Matrix ($\mathbf{H} \in \mathbb{R}^{L \times N}$)

The **Power Transfer Distribution Factor** $H_{\ell, i}$ is the exact partial derivative of active power flow on branch $\ell$ with respect to a unit active power injection at bus $i$ withdrawn at the slack bus $r$:
$$H_{\ell, i} = \frac{\partial f_\ell}{\partial p_{\text{inj}, i}} \Bigg|_{\text{slack } = r}.$$

From $\mathbf{f} = B_f \widetilde{B}^{-1} (\mathbf{p}_{\text{inj}} - \mathbf{p}_{\text{shift}}) + \mathbf{f}_{\text{shift}}$, the exact matrix formula is:
$$\mathbf{H} = B_f \widetilde{B}^{-1} = B_f E_{\mathcal{R}} (B')^{-1} E_{\mathcal{R}}^T \in \mathbb{R}^{L \times N}.$$

#### Algebraic Properties and Invariants
1. **Slack column vanishes:** $H_{\ell, r} = 0$ for all $\ell \in \mathcal{L}$.
2. **Boundedness:** For networks with strictly positive branch reactances ($b_\ell > 0$), $-1 \le H_{\ell, i} \le +1$ and $0 \le H_{\ell, i_\ell} - H_{\ell, j_\ell} \le 1$ for every branch $\ell = (i_\ell, j_\ell)$ (since $H_{\ell, i_\ell} - H_{\ell, j_\ell} = b_\ell R_{\text{eff}}(i_\ell, j_\ell) \in (0, 1]$ by Rayleigh's monotonicity law).
3. **Reference-bus invariance of bilateral transactions:** Transferring $+1\ \text{MW}$ from bus $u$ to bus $v$ changes flow on $\ell$ by $H_{\ell, u} - H_{\ell, v}$, which is invariant to the choice of slack bus $r$. Shifting slack from $r$ to $r'$ transforms $\mathbf{H}$ by:
   $$H_{\ell, i}^{(r')} = H_{\ell, i}^{(r)} - H_{\ell, r'}^{(r)}.$$
4. **Exact flow identity:** For any balanced injection vector ($\mathbf{1}_N^T \mathbf{p}_{\text{inj}} = 0$):
   $$\mathbf{f} = \mathbf{H} (\mathbf{p}_{\text{inj}} - \mathbf{p}_{\text{shift}}) + \mathbf{f}_{\text{shift}}.$$

#### Sparse Computation of $\mathbf{H}$
Rather than inverting $B'$ densely:
1. Factor $B'$ once via sparse $L D L^T$: $P B' P^T = L D L^T$.
2. Notice the transpose identity for row $\ell$ of $\mathbf{H}$ (restricted to $\mathcal{R}$):
   $$\mathbf{h}_{\ell, \mathcal{R}}^T = (B_f)_{\ell, \mathcal{R}} (B')^{-1} \iff B' \mathbf{h}_{\ell, \mathcal{R}} = (B_f)_{\ell, \mathcal{R}}^T.$$
   Since $(B_f)_{\ell, \mathcal{R}}^T$ has at most **2 nonzeros** ($+S_{\text{base}} b_\ell$ at $i_\ell$ and $-S_{\text{base}} b_\ell$ at $j_\ell$), each row $\ell$ of $\mathbf{H}$ is computed by one sparse triangular solve ($O(\text{nnz}(L))$ flops).
   Alternatively, if $N - 1 < L$, solve $B' \mathbf{z}_j = \mathbf{e}_j$ for each non-slack bus $j \in \mathcal{R}$ ($N-1$ solves) and compute $H_{\ell, j} = S_{\text{base}} b_\ell (z_{i_\ell, j} - z_{j_\ell, j})$ in $O(L)$ flops per column! Total cost: $O(\min(L, N-1) \cdot \text{nnz}(L) + L N)$.

### 4.2 Exact N-1 Line Outage Distribution Factors ($\text{LODF} \in \mathbb{R}^{L \times L}$)

The **Line Outage Distribution Factor** $\text{LODF}_{\ell, k}$ gives the exact fraction of pre-contingency flow $f_k^0$ on outaged branch $k = (i_k, j_k)$ that redistributes onto monitored branch $\ell$ when branch $k$ trips out of service, with nodal injections held constant (Wood, Wollenberg & Sheble, 2013):
$$f_\ell^{(k)} = f_\ell^0 + \text{LODF}_{\ell, k} \, f_k^0.$$

#### Derivation via Sherman-Morrison Rank-1 Perturbation
Tripping branch $k$ removes its susceptance $S_{\text{base}} b_k$ from $B_{\text{bus}}$:
$$B_{\text{bus}}^{(k)} = B_{\text{bus}} - S_{\text{base}} b_k \mathbf{a}_k \mathbf{a}_k^T, \qquad \mathbf{a}_k = A_{k, :}^T = \mathbf{e}_{i_k} - \mathbf{e}_{j_k}.$$
Define the **branch-to-branch PTDF** (sensitivity of branch $\ell$ to a $+1\ \text{MW}$ injection at $i_k$ and $-1\ \text{MW}$ withdrawal at $j_k$):
$$\Delta H_{\ell, k} \equiv H_{\ell, i_k} - H_{\ell, j_k} = \mathbf{h}_\ell^T \mathbf{a}_k = S_{\text{base}} b_\ell \mathbf{a}_\ell^T \widetilde{B}^{-1} \mathbf{a}_k.$$
Note that $\Delta H_{k, k} = S_{\text{base}} b_k \mathbf{a}_k^T \widetilde{B}^{-1} \mathbf{a}_k$ is the exact Sherman-Morrison scalar factor! Applying Sherman-Morrison to the reduced system $B'^{(k)} = B' - S_{\text{base}} b_k \tilde{\mathbf{a}}_k \tilde{\mathbf{a}}_k^T$:
$$(B'^{(k)})^{-1} = (B')^{-1} + \frac{S_{\text{base}} b_k (B')^{-1} \tilde{\mathbf{a}}_k \tilde{\mathbf{a}}_k^T (B')^{-1}}{1 - \Delta H_{k, k}},$$
provided $1 - \Delta H_{k, k} \neq 0$. Evaluating post-contingency flow on branch $\ell \neq k$:
$$\begin{aligned}
f_\ell^{(k)} &= f_\ell^0 + S_{\text{base}} b_\ell \mathbf{a}_\ell^T \left[ \frac{S_{\text{base}} b_k \widetilde{B}^{-1} \mathbf{a}_k \mathbf{a}_k^T \widetilde{B}^{-1}}{1 - \Delta H_{k, k}} (\mathbf{p}_{\text{inj}} - \mathbf{p}_{\text{shift}}) \right] + \text{(phase-shift correction on } k\text{)} \\
&= f_\ell^0 + \frac{\Delta H_{\ell, k}}{1 - \Delta H_{k, k}} f_k^0.
\end{aligned}$$
(Exact check for phase-shifting transformer outage on branch $k$: removing $k$ also removes $(f_{\text{shift}})_k \mathbf{a}_k$ from $\mathbf{p}_{\text{shift}}$, which combines with $S_{\text{base}} b_k \mathbf{a}_k^T \boldsymbol{\theta}^0$ to form the exact pre-outage flow $f_k^0 = S_{\text{base}} b_k \mathbf{a}_k^T \boldsymbol{\theta}^0 + (f_{\text{shift}})_k$. Thus the formula $f_\ell^{(k)} = f_\ell^0 + \text{LODF}_{\ell, k} f_k^0$ remains **identically exact even when branch $k$ is a phase-shifting transformer**!)

Hence, for every non-islanding branch $k \in \mathcal{L}$:
$$\text{LODF}_{\ell, k} = \begin{cases} -1, & \ell = k, \\[6pt] \dfrac{H_{\ell, i_k} - H_{\ell, j_k}}{1 - (H_{k, i_k} - H_{k, j_k})}, & \ell \neq k. \end{cases}$$

#### Exact Singularity & Islanding (Bridge-Edge) Theorem
**Theorem:** Suppose $b_\ell > 0$ for all $\ell \in \mathcal{L}$. Removing branch $k = (i_k, j_k)$ disconnects $\mathcal{G}$ into two islands (i.e., $k$ is a graph cut-edge / bridge) if and only if $\Delta H_{k, k} = H_{k, i_k} - H_{k, j_k} = 1$.

*Proof:* Treating $\mathcal{G}$ as a resistive network with branch conductances $c_\ell = S_{\text{base}} b_\ell$, a unit current injected at $i_k$ and extracted at $j_k$ causes voltage difference $\Delta V_k = \mathbf{a}_k^T \widetilde{B}^{-1} \mathbf{a}_k = R_{\text{eff}}(i_k, j_k)$ and flow $\Delta H_{k, k} = c_k R_{\text{eff}}(i_k, j_k)$ on branch $k$. By parallel resistance decomposition, $R_{\text{eff}}(i_k, j_k) = (c_k + c_{\text{rest}})^{-1}$, where $c_{\text{rest}} \ge 0$ is the equivalent conductance of all paths between $i_k$ and $j_k$ in $\mathcal{G} \setminus \{k\}$. Thus $\Delta H_{k, k} = \frac{c_k}{c_k + c_{\text{rest}}} = 1 \iff c_{\text{rest}} = 0 \iff$ no alternative path exists in $\mathcal{G} \setminus \{k\}$. $\blacksquare$

**Implementation Policy:**
- Run Tarjan's $O(N + L)$ bridge-finding DFS on $\mathcal{G}$ (treating parallel circuits properly so a pair of parallel lines is NOT a bridge) AND verify $|1 - \Delta H_{k, k}| \le \varepsilon_{\text{island}} = 10^{-9}$.
- Flag `is_islanding[k] = true`, set column $k$ of `LODF` to `0.0` (with diagonal `-1.0` on branch $k$), and never divide by zero or emit `NaN`/`Inf`. Islanding lines are excluded from standard N-1 post-contingency flow cuts (or reported explicitly under `BridgeLinePolicy`).

### 4.3 Outage Transfer Distribution Factors (OTDF) and N-k GLODF

1. **N-1 OTDF** (linear sensitivity of post-contingency flow $f_\ell^{(k)}$ to nodal injection at bus $i$):
   $$\text{OTDF}_{\ell, i}^{(k)} = \frac{\partial f_\ell^{(k)}}{\partial p_{\text{inj}, i}} = H_{\ell, i} + \text{LODF}_{\ell, k} \, H_{k, i}.$$
   Exact post-contingency flow as an affine function of $\mathbf{p}_{\text{inj}}$:
   $$f_\ell^{(k)} = \sum_{i=0}^{N-1} \text{OTDF}_{\ell, i}^{(k)} (p_{\text{inj}, i} - p_{\text{shift}, i}) + (f_{\text{shift}})_\ell + \text{LODF}_{\ell, k} (f_{\text{shift}})_k.$$

2. **Generalized N-k Line Outage Distribution Factors (GLODF):**
   For a simultaneous outage set $\mathcal{K} = \{k_1, \dots, k_m\} \subset \mathcal{L}$ ($|\mathcal{K}| = m$), let $A_{\mathcal{K}} \in \mathbb{R}^{m \times N}$ be the corresponding rows of $A$, and let $\mathbf{H}_{\mathcal{L}, \mathcal{K}}^{\Delta} = \mathbf{H} A_{\mathcal{K}}^T \in \mathbb{R}^{L \times m}$ and $\mathbf{H}_{\mathcal{K}, \mathcal{K}}^{\Delta} = \mathbf{H}_{\mathcal{K}, :} A_{\mathcal{K}}^T \in \mathbb{R}^{m \times m}$. By the Woodbury matrix identity (Güvenç & Guler, 2009), $\mathcal{K}$ is non-islanding iff $M_{\mathcal{K}} \equiv I_m - \mathbf{H}_{\mathcal{K}, \mathcal{K}}^{\Delta}$ is nonsingular, in which case:
   $$\mathbf{L}_{\mathcal{L}, \mathcal{K}} = \mathbf{H}_{\mathcal{L}, \mathcal{K}}^{\Delta} \left(I_m - \mathbf{H}_{\mathcal{K}, \mathcal{K}}^{\Delta}\right)^{-1} \in \mathbb{R}^{L \times m}, \qquad \mathbf{f}^{(\mathcal{K})} = \mathbf{f}^0 + \mathbf{L}_{\mathcal{L}, \mathcal{K}} \mathbf{f}_{\mathcal{K}}^0,$$
   with $(\mathbf{L}_{\mathcal{L}, \mathcal{K}})_{k_s, k_t} = -\delta_{st}$ for $k_s, k_t \in \mathcal{K}$.

---

## 5. Security-Constrained DC Optimal Power Flow (SC-DCOPF)

### 5.1 Convex Generation Cost Models

Each generator $g \in \mathcal{U}$ has active power limits $0 \le p_g^{\min} \le p_g \le p_g^{\max}$ and a convex cost function $C_g(p_g)$ (\$/h):

1. **Linear marginal cost:** $C_g(p_g) = c_{1,g} p_g + c_{0,g}$.
2. **Convex piecewise-linear cost** with $S_g$ segments of non-decreasing marginal prices $c_{g,1} \le c_{g,2} \le \dots \le c_{g, S_g}$ and block capacities $0 \le p_{g,s} \le \bar{p}_{g,s}$ ($\sum_s \bar{p}_{g,s} = p_g^{\max} - p_g^{\min}$):
   $$p_g = p_g^{\min} + \sum_{s=1}^{S_g} p_{g,s}, \qquad C_g(p_g) = C_g(p_g^{\min}) + \sum_{s=1}^{S_g} c_{g,s} p_{g,s}.$$
3. **Convex quadratic cost** $C_g(p_g) = c_{2,g} p_g^2 + c_{1,g} p_g + c_{0,g}$ ($c_{2,g} > 0$): approximated on $[p_g^{\min}, p_g^{\max}]$ via $K$ uniform secant segments yielding exact convex piecewise-linear upper envelope with max approximation error $\frac{c_{2,g} (p_g^{\max} - p_g^{\min})^2}{8 K^2}$ (for $K = 20$ segments, error $< 3 \times 10^{-4} c_{2,g} \Delta P^2$; configurable $K$).

### 5.2 Formulation A: Sparse Angle-Based Base-Case DC-OPF

$$\begin{aligned}
\min_{\mathbf{p}_g, \boldsymbol{\theta}} \quad & \sum_{g=0}^{G-1} C_g(p_g) \\
\text{subject to} \quad & B_{\text{bus}} \boldsymbol{\theta} - C_g \mathbf{p}_g = -\mathbf{p}_d - \mathbf{p}_{\text{shift}} && (\boldsymbol{\lambda} \in \mathbb{R}^N) \\
& \theta_r = 0 && (\nu_r \in \mathbb{R}) \\
& B_f \boldsymbol{\theta} \le \mathbf{F}^{\max} - \mathbf{f}_{\text{shift}} && (\boldsymbol{\mu}^+ \in \mathbb{R}_+^L) \\
& -B_f \boldsymbol{\theta} \le \mathbf{F}^{\max} + \mathbf{f}_{\text{shift}} && (\boldsymbol{\mu}^- \in \mathbb{R}_+^L) \\
& p_g^{\min} \le p_g \le p_g^{\max} && \forall g \in \mathcal{U} \quad (\underline{\gamma}_g, \overline{\gamma}_g \ge 0).
\end{aligned}$$

Dimensions (for linear cost): $n = G + N$ variables, $m = N + 1 + 2L_{\text{lim}}$ rows (where $L_{\text{lim}}$ is the number of thermally constrained branches with $0 < F_\ell^{\max} < \infty$). Nonzeros in constraint matrix: $O(G + L)$.

### 5.3 Formulation B: Compact PTDF/OTDF SC-DCOPF with Lazy N-1 Cuts

Eliminating $\boldsymbol{\theta}$ via $\mathbf{f} = \mathbf{H}(C_g \mathbf{p}_g - \mathbf{p}_d - \mathbf{p}_{\text{shift}}) + \mathbf{f}_{\text{shift}}$ yields the exact equivalent LP in generator dispatch space $\mathbf{p}_g \in \mathbb{R}^G$:

$$\begin{aligned}
\min_{\mathbf{p}_g} \quad & \sum_{g=0}^{G-1} C_g(p_g) \\
\text{subject to} \quad & \sum_{g=0}^{G-1} p_g = \sum_{i=0}^{N-1} p_{d,i} && (\lambda_{\text{sys}} \in \mathbb{R}) \\
& \mathbf{h}_\ell^T C_g \mathbf{p}_g \le F_\ell^{\max} + \mathbf{h}_\ell^T (\mathbf{p}_d + \mathbf{p}_{\text{shift}}) - (f_{\text{shift}})_\ell && \forall \ell \in \mathcal{A}_0 \quad (\mu_\ell^+ \ge 0) \\
& -\mathbf{h}_\ell^T C_g \mathbf{p}_g \le F_\ell^{\max} - \mathbf{h}_\ell^T (\mathbf{p}_d + \mathbf{p}_{\text{shift}}) + (f_{\text{shift}})_\ell && \forall \ell \in \mathcal{A}_0 \quad (\mu_\ell^- \ge 0) \\
& (\mathbf{o}_{\ell}^{(k)})^T C_g \mathbf{p}_g \le F_\ell^{\text{emerg}} + (\mathbf{o}_{\ell}^{(k)})^T (\mathbf{p}_d + \mathbf{p}_{\text{shift}}) - f_{\text{shift},\ell}^{(k)} && \forall (\ell, k) \in \mathcal{A}_1 \quad (\mu_{\ell,k}^+ \ge 0) \\
& -(\mathbf{o}_{\ell}^{(k)})^T C_g \mathbf{p}_g \le F_\ell^{\text{emerg}} - (\mathbf{o}_{\ell}^{(k)})^T (\mathbf{p}_d + \mathbf{p}_{\text{shift}}) + f_{\text{shift},\ell}^{(k)} && \forall (\ell, k) \in \mathcal{A}_1 \quad (\mu_{\ell,k}^- \ge 0) \\
& p_g^{\min} \le p_g \le p_g^{\max} && \forall g \in \mathcal{U},
\end{aligned}$$
where $\mathbf{o}_\ell^{(k)} = \mathbf{h}_\ell + \text{LODF}_{\ell, k} \mathbf{h}_k$ is the OTDF row, $f_{\text{shift},\ell}^{(k)} = (f_{\text{shift}})_\ell + \text{LODF}_{\ell,k} (f_{\text{shift}})_k$, $F_\ell^{\text{emerg}}$ is the emergency rating (`rate_c`, falling back to `rate_b` or `rate_a`), and $\mathcal{A}_0 \subseteq \mathcal{L}$, $\mathcal{A}_1 \subseteq \mathcal{L} \times \mathcal{K}$ are the active constraint sets.

**Theorem (Equivalence of Formulations A and B on Base Case):** When $\mathcal{A}_1 = \emptyset$ and all base-case flow constraints are satisfied, Formulations A and B have identical feasible generator dispatch sets $\{\mathbf{p}_g\}$, identical optimal objective values, and identical nodal LMPs $\lambda_i = \lambda_{\text{sys}} - \sum_\ell (\mu_\ell^+ - \mu_\ell^-) H_{\ell, i}$ (up to dual degeneracy).

#### Iterative Lazy Contingency Constraint Generation (Cutting-Plane SC-DCOPF)
For a grid with $L$ branches, the full N-1 constraint set has $2 L^2$ inequalities (for 300-bus with $L = 411$, $2L^2 \approx 337{,}842$ rows), of which typically $< 20$ bind at optimality!
1. Initialize $\mathcal{A}_0^{(0)} = \emptyset$ (or top-$k$ congested lines), $\mathcal{A}_1^{(0)} = \emptyset$.
2. Solve the compact master LP in $\mathbf{p}_g$ (dimension $G$, typically $5\text{–}70$ variables and $< 50$ rows).
3. Compute exact base-case flows $\mathbf{f}^0 = \mathbf{H}(C_g \mathbf{p}_g^{(m)} - \mathbf{p}_d - \mathbf{p}_{\text{shift}}) + \mathbf{f}_{\text{shift}}$.
4. Screen all base-case limits: collect all $\ell$ with $|f_\ell^0| > F_\ell^{\max} + \epsilon_{\text{viol}}$.
5. Screen all non-islanding N-1 contingencies $k \in \mathcal{K}$: evaluate $f_\ell^{(k)} = f_\ell^0 + \text{LODF}_{\ell, k} f_k^0$ for all $\ell \neq k$; collect all pairs $(\ell, k)$ with $|f_\ell^{(k)}| > F_\ell^{\text{emerg}} + \epsilon_{\text{viol}}$ (optionally capping added cuts per round to the worst $M_{\text{cut}}$ violations to keep LP compact).
6. If no violations exceed $\epsilon_{\text{viol}}$ (default $10^{-7}\ \text{MW}$), terminate with an **exact global optimum** of the full SC-DCOPF! Otherwise append newly violated cuts to $\mathcal{A}_0, \mathcal{A}_1$ and repeat.
7. Because $\mathcal{L} \times \mathcal{K}$ is finite and no previously added cut can be violated again, termination is guaranteed in finitely many rounds (empirically 2–6 rounds).

### 5.4 Multi-Period Inter-Temporal SC-DCOPF ($t = 0, \dots, T-1$)

For a horizon of $T$ periods with time step $\Delta t > 0$ (hours, default $\Delta t = 1.0$), decision variables are $(\mathbf{p}_{g,t}, \mathbf{r}_{g,t}, \mathbf{p}_{s,t}^{\text{ch}}, \mathbf{p}_{s,t}^{\text{dis}}, \mathbf{E}_{s,t})$ subject to:

1. **Hourly power balance & network security (base + N-1)** at each period $t$:
   $$\sum_{g} p_{g,t} + \sum_{s} (p_{s,t}^{\text{dis}} - p_{s,t}^{\text{ch}}) = \sum_{i} p_{d,i,t} \qquad (\lambda_{\text{sys}, t}),$$
   with PTDF/OTDF limits evaluated on net nodal injection $\mathbf{p}_{\text{inj}, t} = C_g \mathbf{p}_{g,t} + C_s (\mathbf{p}_{s,t}^{\text{dis}} - \mathbf{p}_{s,t}^{\text{ch}}) - \mathbf{p}_{d,t}$.
2. **Time-varying generation bounds** (incorporating hourly renewable capacity factors $\alpha_{g,t} \in [0, 1]$ and maintenance availability):
   $$p_{g,t}^{\min} \le p_{g,t} \le \alpha_{g,t} p_g^{\max}.$$
3. **Inter-temporal ramp-rate limits** ($t = 1, \dots, T-1$, and $t = 0$ if initial output $p_{g,-1}$ is specified):
   $$p_{g,t} - p_{g,t-1} \le R_g^{\text{up}} \Delta t \quad (\rho_{g,t}^+ \ge 0), \qquad p_{g,t-1} - p_{g,t} \le R_g^{\text{down}} \Delta t \quad (\rho_{g,t}^- \ge 0).$$
4. **Energy storage dynamics** (exact discrete-time ODE integration of $\frac{dE_s}{dt} = -\gamma_s E_s + \eta_{c,s} p_s^{\text{ch}} - \frac{1}{\eta_{d,s}} p_s^{\text{dis}}$):
   $$E_{s,t} = (1 - \gamma_s \Delta t) E_{s,t-1} + \eta_{c,s} p_{s,t}^{\text{ch}} \Delta t - \frac{1}{\eta_{d,s}} p_{s,t}^{\text{dis}} \Delta t, \qquad E_s^{\min} \le E_{s,t} \le E_s^{\max},$$
   with terminal state-of-charge constraint $E_{s, T-1} \ge E_{s, \text{end}}$ (e.g., cyclic $E_{s, T-1} \ge E_{s, -1}$).
5. **System spinning reserve requirement** (optional):
   $$p_{g,t} + r_{g,t} \le \alpha_{g,t} p_g^{\max}, \quad 0 \le r_{g,t} \le R_g^{\text{spin}}, \quad \sum_{g} r_{g,t} \ge R_t^{\text{req}} \quad (\sigma_t^{\text{res}} \ge 0).$$

**Inter-Temporal KKT Stationarity Condition for Generator $g$ at Period $t$:**
$$c_{1,g} - \text{LMP}_{b(g), t} - \underline{\gamma}_{g,t} + \overline{\gamma}_{g,t} + (\rho_{g,t}^+ - \rho_{g,t}^-) - (\rho_{g,t+1}^+ - \rho_{g,t+1}^-) = 0.$$
Thus a binding upward ramp constraint between $t$ and $t+1$ ($\rho_{g,t+1}^+ > 0$) depresses period-$t$ marginal price below $c_{1,g}$ and elevates period-$(t+1)$ marginal price above $c_{1,g}$, capturing exact opportunity-cost ramp pricing.

---

## 6. Pure-Rust Linear Programming Solvers

Both LP engines solve the canonical bounded-variable linear program:
$$\min_{x \in \mathbb{R}^n} \; c^T x \quad \text{subject to} \quad A x = b, \quad l \le x \le u, \tag{LP}$$
where $A \in \mathbb{R}^{m \times n}$ is sparse (CSR/CSC), $l_j \in [-\infty, \infty)$, $u_j \in (-\infty, +\infty]$, and $l_j \le u_j$. Inequality rows ($a_i^T x \le b_i$ or $a_i^T x \ge b_i$) are automatically converted by introducing bounded slack variables $s_i \ge 0$ (or $s_i \le 0$) while preserving exact dual sign recovery:
- For equality $a_i^T x = b_i$: dual $y_i \in \mathbb{R}$ equals $\frac{\partial z^*}{\partial b_i}$ (under $\mathcal{L}(x, y) = c^T x + y^T(b - A x)$).
- For upper-bounded inequality $a_i^T x \le b_i$ ($a_i^T x + s_i = b_i$, $s_i \ge 0$): non-negative shadow price is $\mu_i^+ = -y_i \ge 0$ (tightening $b_i$ increases cost, so $\frac{\partial z^*}{\partial b_i} = y_i \le 0$).

### 6.1 Exact KKT Optimality Conditions

A primal-dual triple $(x^*, y^*, s^*)$ with $s^* = c - A^T y^*$ is optimal for (LP) if and only if:
1. **Primal feasibility:** $\|A x^* - b\|_\infty \le \epsilon_p (1 + \|b\|_\infty)$ and $l_j - \epsilon_p \le x_j^* \le u_j + \epsilon_p$.
2. **Dual feasibility:**
   - $x_j^*$ finite lower bound only ($l_j > -\infty, u_j = +\infty$): $s_j^* \ge -\epsilon_d$.
   - $x_j^*$ finite upper bound only ($l_j = -\infty, u_j < +\infty$): $s_j^* \le +\epsilon_d$.
   - $x_j^*$ free ($l_j = -\infty, u_j = +\infty$): $|s_j^*| \le \epsilon_d$.
   - $x_j^*$ two-sided bounded ($l_j < u_j$): split $s_j^* = s_{l,j}^* - s_{u,j}^*$ with $s_{l,j}^* = \max(s_j^*, 0) \ge 0$ and $s_{u,j}^* = \max(-s_j^*, 0) \ge 0$.
3. **Complementary slackness:**
   $$s_{l,j}^* (x_j^* - l_j) = 0, \qquad s_{u,j}^* (u_j - x_j^*) = 0 \qquad \forall j = 0, \dots, n-1,$$
   measured numerically by relative duality gap:
   $$\frac{|c^T x^* - (b^T y^* + \sum_{l_j > -\infty} l_j s_{l,j}^* - \sum_{u_j < +\infty} u_j s_{u,j}^*)|}{1 + |c^T x^*|} \le \epsilon_{\text{gap}}.$$

Default tolerances: $\epsilon_p = 10^{-9}$, $\epsilon_d = 10^{-9}$, $\epsilon_{\text{gap}} = 10^{-10}$.

### 6.2 Solver 1: Two-Phase Bounded-Variable Revised Simplex

Partition columns into basic indices $\mathcal{B}$ ($|\mathcal{B}| = m$, nonsingular basis $B = A_{:, \mathcal{B}}$) and nonbasic sets $\mathcal{N}_L$ ($x_j = l_j$), $\mathcal{N}_U$ ($x_j = u_j$), $\mathcal{N}_F$ (free nonbasic at $0$):

1. **BTRAN (Dual Pricing Vector):** Solve $B^T \pi = c_{\mathcal{B}}$ via sparse LU + eta stack.
2. **Reduced Costs & Pricing:** Compute $\bar{c}_j = c_j - a_j^T \pi$ for $j \notin \mathcal{B}$. Entering candidates are:
   - $j \in \mathcal{N}_L$ with $\bar{c}_j < -\epsilon_d$ (increase $x_j$, direction $\sigma_q = +1$),
   - $j \in \mathcal{N}_U$ with $\bar{c}_j > +\epsilon_d$ (decrease $x_j$, direction $\sigma_q = -1$),
   - $j \in \mathcal{N}_F$ with $|\bar{c}_j| > \epsilon_d$ ($\sigma_q = -\operatorname{sign}(\bar{c}_j)$).
   Select entering column $q$ via **Devex approximate steepest-edge pricing** ($\arg\max_j \bar{c}_j^2 / w_j$, updating weights $w_j$ cheaply), switching to **Bland's smallest-index rule** (Bland, 1977) after $K_{\text{deg}} = 25$ consecutive degenerate ($\alpha = 0$) pivots to guarantee finite termination without cycling.
3. **FTRAN (Search Direction):** Solve $B d = a_q$. Moving $x_q \leftarrow x_q + \sigma_q \alpha$ changes basic variables by $x_{\mathcal{B}} \leftarrow x_{\mathcal{B}} - \sigma_q \alpha d$.
4. **Harris Two-Pass Ratio Test (Harris, 1973):**
   - *Pass 1 (Relaxed upper bound $\alpha_{\max}$):* Allow basic variables to violate bounds by small tolerance $\delta_H = 10^{-7}$:
     $$\alpha_{\max} = \min\!\left( u_q - l_q,\; \min_{i : \sigma_q d_i > \epsilon_{\text{piv}}} \frac{x_{\mathcal{B}_i} - l_{\mathcal{B}_i} + \delta_H}{\sigma_q d_i},\; \min_{i : \sigma_q d_i < -\epsilon_{\text{piv}}} \frac{u_{\mathcal{B}_i} - x_{\mathcal{B}_i} + \delta_H}{-\sigma_q d_i} \right).$$
     If $\alpha_{\max} = +\infty$, return `LpStatus::Unbounded`.
   - *Pass 2 (Pivot selection):* Among all eligible blocking rows $i$ whose true step $\alpha_i \le \alpha_{\max}$, select $p = \arg\max_i |d_i|$ to maximize pivot numerical stability! If $\alpha_{\max} = u_q - l_q$ and no basic variable blocks earlier, perform a **bound flip** ($q$ moves from $\mathcal{N}_L \leftrightarrow \mathcal{N}_U$ with no basis change).
5. **Basis Update & Periodic Refactorization:** Update $x_{\mathcal{B}}, x_q$, swap $q$ into position $p$ of $\mathcal{B}$, append eta vector (or Forrest-Tomlin update), and refactor $B = P_r^T L U P_c^T$ whenever stack depth reaches $T_{\text{refac}}$ or primal residual $\|A x - b\|_\infty > 10^{-7}$.
6. **Phase I (Feasibility):** Construct an initial basis from structural slacks + artificial variables with unit cost $+1$ on bound infeasibilities; drive artificial sum to $0$ (using exact Phase I objective). If Phase I minimum $> \epsilon_p$, return `LpStatus::Infeasible`.

### 6.3 Solver 2: Mehrotra Predictor-Corrector Primal-Dual Interior-Point Method

Split any free variable $x_j = x_j^+ - x_j^-$ (or handle directly via primal-dual regularization $\delta_p$) and reformulate finite bounds as $x - l = w_l > 0$ (for $j \in \mathcal{I}_L$) and $u - x = w_u > 0$ (for $j \in \mathcal{I}_U$) with dual multipliers $z_l > 0, z_u > 0$ (Mehrotra, 1992; Wright, 1997):

#### Perturbed KKT System (Barrier Parameter $\mu > 0$)
$$\begin{aligned}
A x - b &= \mathbf{0} && (\text{primal residual } r_p = b - A x), \\
A^T y + z_l - z_u - c &= \mathbf{0} && (\text{dual residual } r_d = c - A^T y - z_l + z_u), \\
W_l Z_l \mathbf{e} &= \mu \mathbf{e} && (\text{lower complementarity}), \\
W_u Z_u \mathbf{e} &= \mu \mathbf{e} && (\text{upper complementarity}),
\end{aligned}$$
where $W_l = \operatorname{diag}(w_l), Z_l = \operatorname{diag}(z_l)$, and complementarity measure is:
$$\mu = \frac{w_l^T z_l + w_u^T z_u}{|\mathcal{I}_L| + |\mathcal{I}_U|}.$$

#### Regularized Normal Equations Reduction
Linearizing the KKT system with primal/dual diagonal regularization $(\delta_p, \delta_d \approx 10^{-11})$ yields the diagonal scaling matrix $\Theta = \operatorname{diag}(\theta_0, \dots, \theta_{n-1})$:
$$\theta_j = \left( \mathbf{1}_{j \in \mathcal{I}_L} \frac{z_{l,j}}{w_{l,j}} + \mathbf{1}_{j \in \mathcal{I}_U} \frac{z_{u,j}}{w_{u,j}} + \delta_p \right)^{-1} > 0,$$
and the $m \times m$ Symmetric Positive Definite **Normal Equations** matrix:
$$M = A \Theta A^T + \delta_d I_m \succ 0.$$
Notice the sparsity pattern of $A \Theta A^T$ is **invariant across all interior-point iterations**, so AMD ordering and symbolic elimination-tree analysis (`etree`) are computed **once**, and each iteration performs only one numeric sparse $L D L^T$ factorization of $M$!

#### Mehrotra Predictor-Corrector Iteration
1. **Affine-scaling predictor ($\sigma = 0$):** Solve $M \Delta y^{\text{aff}} = r_{\text{rhs}}^{\text{aff}}$ to obtain $(\Delta x^{\text{aff}}, \Delta y^{\text{aff}}, \Delta z_l^{\text{aff}}, \Delta z_u^{\text{aff}})$.
2. **Maximum feasible affine steps:**
   $$\alpha_p^{\text{aff}} = \min\!\left(1,\; \min_{\Delta w_{l,j}^{\text{aff}} < 0} \frac{-w_{l,j}}{\Delta w_{l,j}^{\text{aff}}},\; \min_{\Delta w_{u,j}^{\text{aff}} < 0} \frac{-w_{u,j}}{\Delta w_{u,j}^{\text{aff}}}\right), \qquad \alpha_d^{\text{aff}} = \min\!\left(1,\; \min_{\Delta z_{l,j}^{\text{aff}} < 0} \frac{-z_{l,j}}{\Delta z_{l,j}^{\text{aff}}},\; \min_{\Delta z_{u,j}^{\text{aff}} < 0} \frac{-z_{u,j}}{\Delta z_{u,j}^{\text{aff}}}\right).$$
3. **Adaptive centering parameter (Mehrotra's cubic heuristic):**
   $$\mu_{\text{aff}} = \frac{(w_l + \alpha_p^{\text{aff}} \Delta w_l^{\text{aff}})^T (z_l + \alpha_d^{\text{aff}} \Delta z_l^{\text{aff}}) + (w_u + \alpha_p^{\text{aff}} \Delta w_u^{\text{aff}})^T (z_u + \alpha_d^{\text{aff}} \Delta z_u^{\text{aff}})}{|\mathcal{I}_L| + |\mathcal{I}_U|}, \qquad \sigma = \left(\frac{\mu_{\text{aff}}}{\mu}\right)^3.$$
4. **Centering + second-order corrector solve (reusing the same $L D L^T$ factor of $M$!):**
   Solve $M \Delta y = r_{\text{rhs}}^{\text{corr}}$ incorporating both centering $\sigma \mu \mathbf{e}$ and second-order Mehrotra cross-terms $-\Delta W_l^{\text{aff}} \Delta Z_l^{\text{aff}} \mathbf{e}$ and $-\Delta W_u^{\text{aff}} \Delta Z_u^{\text{aff}} \mathbf{e}$.
5. **Optional Gondzio Multiple Centrality Corrections (Gondzio, 1996):** Apply up to $k_{\text{mcc}} = 2$ extra triangular back-solves pushing outlier pairwise products $w_j z_j$ into $[\beta_{\min} \sigma \mu, \beta_{\max} \sigma \mu]$ ($\beta_{\min} = 0.1, \beta_{\max} = 10.0$) whenever step length increases by $\ge 0.05$.
6. **Fraction-to-the-boundary update:** With $\eta = 0.995$:
   $$\alpha_p = \min(1, \eta \alpha_p^{\max}), \qquad \alpha_d = \min(1, \eta \alpha_d^{\max}),$$
   update $(x, w_l, w_u) \leftarrow (x, w_l, w_u) + \alpha_p (\Delta x, \Delta w_l, \Delta w_u)$ and $(y, z_l, z_u) \leftarrow (y, z_l, z_u) + \alpha_d (\Delta y, \Delta z_l, \Delta z_u)$.
7. **Termination & Infeasibility Detection:** Stop when relative primal residual, relative dual residual, and relative complementarity gap all fall below tolerance; detect infeasibility/unboundedness via diverging primal/dual norms relative to objective progress (Wright, 1997, Ch. 9).

---

## 7. Exact Locational Marginal Price (LMP) Decomposition & Market Settlement

### 7.1 Exact Nodal LMP Definition (Schweppe et al., 1988)

The **Locational Marginal Price** at bus $i \in \mathcal{N}$ is the marginal cost of serving an additional 1 MW of demand at bus $i$ (equivalently, the partial derivative of the optimal SC-DCOPF Lagrangian with respect to $p_{d,i}$):
$$\text{LMP}_i \equiv \frac{\partial \mathcal{L}^*}{\partial p_{d,i}}.$$

#### Recovery from Formulation A (Angle-Based LP)
From the Lagrangian $\mathcal{L} = \sum_g C_g(p_g) + \boldsymbol{\lambda}^T (B_{\text{bus}} \boldsymbol{\theta} - C_g \mathbf{p}_g + \mathbf{p}_d + \mathbf{p}_{\text{shift}}) + \nu_r \theta_r + (\boldsymbol{\mu}^+)^T (B_f \boldsymbol{\theta} + \mathbf{f}_{\text{shift}} - \mathbf{F}^{\max}) + (\boldsymbol{\mu}^-)^T (-B_f \boldsymbol{\theta} - \mathbf{f}_{\text{shift}} - \mathbf{F}^{\max}) + \dots$:
- Directly $\text{LMP}_i = \lambda_i$ (the nodal power balance shadow price!).
- Stationarity with respect to $\boldsymbol{\theta}$ gives:
  $$B_{\text{bus}} \boldsymbol{\lambda} + \nu_r \mathbf{e}_r + B_f^T (\boldsymbol{\mu}^+ - \boldsymbol{\mu}^-) = \mathbf{0}.$$
  Multiplying on the left by $\mathbf{1}_N^T$ yields $\nu_r = 0$ (since $\mathbf{1}_N^T B_{\text{bus}} = \mathbf{0}^T$ and $\mathbf{1}_N^T B_f^T = \mathbf{0}^T$).
- Expanding $\boldsymbol{\lambda} = \lambda_r \mathbf{1}_N + E_{\mathcal{R}} (\boldsymbol{\lambda}_{\mathcal{R}} - \lambda_r \mathbf{1}_{N-1})$ and solving with $(B')^{-1}$ yields the **exact decomposition identity**:
  $$\text{LMP}_i = \underbrace{\lambda_r}_{\lambda_{\text{energy}}} \;\; \underbrace{- \sum_{\ell \in \mathcal{L}} (\mu_\ell^+ - \mu_\ell^-) H_{\ell, i}}_{\lambda_i^{\text{cong}}} \qquad \forall i \in \mathcal{N}.$$

#### Recovery from Formulation B (PTDF/OTDF SC-DCOPF with N-1 Contingencies)
Differentiating the Formulation B Lagrangian directly with respect to $p_{d,i}$ gives the exact N-1 Security-Constrained LMP decomposition:
$$\text{LMP}_i = \underbrace{\lambda_{\text{sys}}}_{\lambda_{\text{energy}}} + \underbrace{\left[ - \sum_{\ell \in \mathcal{A}_0} (\mu_\ell^+ - \mu_\ell^-) H_{\ell, i} - \sum_{(\ell, k) \in \mathcal{A}_1} (\mu_{\ell, k}^+ - \mu_{\ell, k}^-) \text{OTDF}_{\ell, i}^{(k)} \right]}_{\lambda_i^{\text{cong}}} + \underbrace{0}_{\lambda_i^{\text{loss}}}.$$
Notice the sign check: if branch $\ell$ is congested in the positive direction ($\mu_\ell^+ > 0$) and injecting $+1\ \text{MW}$ at bus $i$ increases flow on $\ell$ ($H_{\ell, i} > 0$), then adding load at bus $i$ (a $-1\ \text{MW}$ injection) *relieves* the congestion, lowering $\text{LMP}_i$? Check carefully!
- Let's verify the sign rigorously from the Lagrangian!
  In Formulation B:
  - Power balance: $\sum_g p_g = \sum_i p_{d,i}$, written $b - A x = 0$: $\lambda_{\text{sys}} (\sum_i p_{d,i} - \sum_g p_g)$. Increasing $p_{d,i}$ by $+1$ raises cost by $+\lambda_{\text{sys}}$.
  - Upper flow limit: $f_\ell(\mathbf{p}_g, \mathbf{p}_d) \le F_\ell^{\max}$, where $f_\ell = \sum_j H_{\ell, j} ( (C_g \mathbf{p}_g)_j - p_{d,j} - p_{\text{shift}, j}) + f_{\text{shift}, \ell}$.
  - Lagrangian term: $+\mu_\ell^+ \left( \sum_j H_{\ell, j} ( (C_g \mathbf{p}_g)_j - p_{d,j} - p_{\text{shift}, j}) + f_{\text{shift}, \ell} - F_\ell^{\max} \right)$ with $\mu_\ell^+ \ge 0$.
  - Differentiating with respect to $p_{d,i}$:
    $$\frac{\partial \mathcal{L}^*}{\partial p_{d,i}} = \lambda_{\text{sys}} - \mu_\ell^+ H_{\ell, i} + \mu_\ell^- H_{\ell, i} = \lambda_{\text{sys}} - (\mu_\ell^+ - \mu_\ell^-) H_{\ell, i}.$$
  - Physical sanity check: Take a 2-bus line $0 \to 1$ with slack at bus $1$ ($H_{0, 0} = +1, H_{0, 1} = 0$). Cheap generator at bus $0$ ($c_0 = 10$), expensive generator at bus $1$ ($c_1 = 50$), load at bus $1$. Line $0 \to 1$ binds at $+F^{\max}$ ($\mu_0^+ > 0$).
    - Marginal unit at slack bus $1$ is Gen $1$, so $\lambda_{\text{sys}} = \text{LMP}_1 = 50$.
    - Generator $0$ stationarity: $c_0 - \lambda_{\text{sys}} + \mu_0^+ H_{0,0} = 0 \implies \mu_0^+ = 50 - 10 = 40 > 0$.
    - Formula gives $\text{LMP}_0 = \lambda_{\text{sys}} - \mu_0^+ H_{0,0} = 50 - 40(1) = 10$ (cheap local gen!) and $\text{LMP}_1 = 50 - 40(0) = 50$ (expensive load bus!).
  - Exact! Every sign matches 100% physically and algebraically!

### 7.2 Reference-Bus Invariance & Distributed Slack Hub Decomposition (Litvinov et al., 2004)

**Theorem (Reference-Bus Invariance):** Under a change of reference bus $r \to r'$ or distributed reference weights $\mathbf{w} \in \mathbb{R}^N$ ($\mathbf{1}_N^T \mathbf{w} = 1$, e.g., load-weighted hub $w_i = p_{d,i} / \sum_j p_{d,j}$):
1. Total $\text{LMP}_i$ is **strictly invariant** for all $i \in \mathcal{N}$.
2. The shifted PTDF matrix is $\mathbf{H}^{(\mathbf{w})} = \mathbf{H} - (\mathbf{H} \mathbf{w}) \mathbf{1}_N^T$ (and identically for $\text{OTDF}^{(k)}$).
3. The energy and congestion components shift by equal and opposite constants:
   $$\lambda_{\text{energy}}^{(\mathbf{w})} = \sum_{j=0}^{N-1} w_j \text{LMP}_j, \qquad \lambda_i^{\text{cong}, (\mathbf{w})} = \text{LMP}_i - \lambda_{\text{energy}}^{(\mathbf{w})} = -\sum_{\ell \in \mathcal{A}_0} (\mu_\ell^+ - \mu_\ell^-) H_{\ell, i}^{(\mathbf{w})} - \sum_{(\ell, k) \in \mathcal{A}_1} (\mu_{\ell,k}^+ - \mu_{\ell,k}^-) \text{OTDF}_{\ell, i}^{(k, \mathbf{w})}.$$
   Consequently $\sum_{i=0}^{N-1} w_i \lambda_i^{\text{cong}, (\mathbf{w})} = 0$.

### 7.3 Exact Merchandising Surplus (Congestion Rent) Identity (Hogan, 1992)

At any optimal primal-dual solution $(\mathbf{p}_g^*, \lambda_{\text{sys}}, \boldsymbol{\mu})$, total load payments minus total generator revenues equals the **Merchandising Surplus (Congestion Rent)**:
$$\begin{aligned}
\text{MS} &\equiv \sum_{i=0}^{N-1} \text{LMP}_i \, p_{d,i} - \sum_{g=0}^{G-1} \text{LMP}_{b(g)} \, p_g^* = -\boldsymbol{\text{LMP}}^T \mathbf{p}_{\text{inj}}^* \\
&= \sum_{\ell \in \mathcal{A}_0} (\mu_\ell^+ - \mu_\ell^-) (f_\ell^* - f_{\text{shift}, \ell} + \mathbf{h}_\ell^T \mathbf{p}_{\text{shift}}) + \sum_{(\ell,k) \in \mathcal{A}_1} (\mu_{\ell,k}^+ - \mu_{\ell,k}^-) (f_\ell^{(k)*} - f_{\text{shift},\ell}^{(k)} + (\mathbf{o}_\ell^{(k)})^T \mathbf{p}_{\text{shift}}).
\end{aligned}$$
When there are no phase-shifting transformers ($\phi_\ell = 0$), complementary slackness ($\mu_\ell^+ (f_\ell^* - F_\ell^{\max}) = 0$, $\mu_\ell^- (-f_\ell^* - F_\ell^{\max}) = 0$) simplifies this to the exact non-negative congestion rent identity:
$$\text{MS} = \sum_{\ell \in \mathcal{A}_0} (\mu_\ell^+ + \mu_\ell^-) F_\ell^{\max} + \sum_{(\ell,k) \in \mathcal{A}_1} (\mu_{\ell,k}^+ + \mu_{\ell,k}^-) F_\ell^{\text{emerg}} \ge 0.$$
Verification of $|\text{MS}_{\text{settlement}} - \text{MS}_{\text{shadow}}| \le 10^{-8} (1 + |\text{MS}|)$ serves as an algebraic KKT audit on every single DC-OPF solve!

### 7.4 Optional Linearized Marginal Loss Component ($\lambda_i^{\text{loss}}$)

In standard lossless DC-OPF, $\lambda_i^{\text{loss}} \equiv 0$. For optional ISO-style three-component LMP reporting (Litvinov et al., 2004), given base flows $f_\ell^*$ and branch resistances $r_\ell > 0$, quadratic active losses $P_{\text{loss}}(\mathbf{f}) = \sum_{\ell} \frac{r_\ell}{S_{\text{base}}} (f_\ell^*)^2$ yield first-order loss sensitivities:
$$\text{LF}_i \equiv \frac{\partial P_{\text{loss}}}{\partial p_{\text{inj}, i}} = \frac{2}{S_{\text{base}}} \sum_{\ell=0}^{L-1} r_\ell f_\ell^* H_{\ell, i}, \qquad \lambda_i^{\text{loss}} = -\lambda_{\text{energy}} \, \text{LF}_i,$$
strictly disabled by default (`LossModel::Lossless`) for exact DC-OPF parity benchmarks.

---

## 8. Real EIA Fleet Calibration & 8,760-Hour Parallel Annual Dispatch

### 8.1 Empirical Generator Marginal Cost Calibration (EIA Form 860 + Form 923)

Using real U.S. EIA Form 860 (operable unit capacities & technologies) joined with EIA Form 923 (plant-prime-mover-fuel annual electricity fuel consumption in MMBtu and net generation in MWh):

1. **Empirical plant heat rate** (for thermal records satisfying $\text{NetGenMWh}_u > 100$ and $3.0 \le \text{HR}_u \le 25.0\ \text{MMBtu/MWh}$):
   $$\text{HR}_u = \frac{\text{ElecFuelMMBtu}_u}{\text{NetGenMWh}_u} \qquad [\text{MMBtu/MWh}].$$
   Zero-fuel renewable technologies (`SUN`, `WND`, `WAT`, `MWH`) where EIA reports the $3.412\ \text{MMBtu/MWh}$ thermal-equivalence convention are assigned $\text{HR}_u = 0$.
2. **Short-run marginal cost** (\$/MWh):
   $$c_{1, u} = \text{HR}_u \cdot P_{\text{fuel}}(\text{fuel}_u) + \text{VOM}(\text{tech}_u),$$
   using transparent, user-configurable benchmark fuel prices (\$/MMBtu) and variable O&M (\$/MWh) per EIA fuel/prime-mover class.
3. **Deterministic Fleet Mapping:** Matched EIA units are ranked by marginal cost (empirical merit order) and mapped via capacity-quantile stratification onto the generators of any IEEE 14/30/118 or 300-bus network while preserving grid feasibility ($\sum_g p_g^{\max} > \max_t \sum_i p_{d,i,t}$).

### 8.2 Parallel 8,760-Hour Dispatch via `std::thread::scope`

Given an hourly horizon $H$ (standard $H = 8{,}760$) and worker thread count $P$:
1. **Amortized Network Precomputation (Once):** Factor $B'$, build immutable `PtdfMatrix` and `LodfMatrix` once before spawning threads ($O(N^{1.5} + L^2)$).
2. **Mode A — Independent Hourly SC-DCOPF:** Partition $[0, H)$ into $P$ contiguous slices; each worker thread owns a scratch LP workspace and immutable `&PtdfMatrix`, `&LodfMatrix`, solving its assigned hours with zero inter-thread locking and zero heap contention. Wall-clock speedup approaches $P\times$.
3. **Mode B — Rolling-Horizon Inter-Temporal SC-DCOPF:** Partition $[0, H)$ into overlapping blocks $[t_k, \min(t_k + B + O, H))$ (e.g., $B = 24\text{h}$ committed window + $O = 6\text{h}$ lookahead overlap). Sequential chaining passes exact terminal dispatch $p_{g, t_k - 1}^*$ and storage state $E_{s, t_k - 1}^*$; independent seasonal/weekly blocks run concurrently across threads via `std::thread::scope`.

### 8.3 Exact Annual Summary Statistics, Compensated Summation & DOF Corrections

To prevent catastrophic cancellation over $H = 8{,}760$ hourly observations (where cumulative annual cost exceeds $10^9\ \$$ while hourly congestion rent may be $O(10^1)\ \$$):

1. **Neumaier Compensated Summation** (improved Kahan summation):
   $$t = s + x_k, \quad c \leftarrow c + \begin{cases} (s - t) + x_k & \text{if } |s| \ge |x_k|, \\ (x_k - t) + s & \text{otherwise,} \end{cases} \quad s \leftarrow t.$$
2. **Online Unbiased Moments (Welford / Pébay, 2008):**
   Maintaining running count $n$, mean $\bar{x}_n$, and central power sums $M_{2,n}, M_{3,n}, M_{4,n}$:
   - Unbiased sample variance (exact Bessel $n - 1$ DOF correction, $n \ge 2$):
     $$s^2 = \frac{M_{2,n}}{n - 1}.$$
   - Adjusted Fisher-Pearson sample skewness ($n \ge 3$):
     $$G_1 = \frac{\sqrt{n(n-1)}}{n - 2} \frac{M_{3,n} / n}{(M_{2,n} / n)^{3/2}}.$$
   - Unbiased excess kurtosis ($n \ge 4$):
     $$G_2 = \frac{n - 1}{(n - 2)(n - 3)} \left[ (n + 1) \left( \frac{n M_{4,n}}{M_{2,n}^2} - 3 \right) + 6 \right].$$
3. **Load-Weighted LMP Mean & Reliability-Weighted Unbiased Variance:**
   With hourly system loads $w_t = \sum_i p_{d,i,t} > 0$, $W_1 = \sum_{t=1}^H w_t$, $W_2 = \sum_{t=1}^H w_t^2$:
   $$\bar{x}_w = \frac{1}{W_1} \sum_{t=1}^H w_t x_t, \qquad s_w^2 = \frac{1}{W_1 - W_2 / W_1} \sum_{t=1}^H w_t (x_t - \bar{x}_w)^2,$$
   valid whenever $W_1^2 > W_2$ (effective sample size $N_{\text{eff}} = W_1^2 / W_2 > 1$).
4. **Circular Block Bootstrap Confidence Intervals (Politis & Romano, 1994):**
   Because hourly LMPs exhibit strong 24-hour diurnal and 168-hour weekly autocorrelation, optional standard errors and percentile confidence intervals for annual mean LMP and congestion rent resample $\lceil H / b \rceil$ contiguous circular blocks of length $b$ (default $b = 24\text{h}$) using deterministic `Xoshiro256PlusPlus` across $B_{\text{boot}}$ replicates.

---

## 9. Edge Cases, Singularity Guards, and Numerical Stability

| Edge Case / Hazard | Detection Criterion | Guaranteed Programmatic Behavior |
|---|---|---|
| Disconnected network ($C > 1$ components) | BFS/DFS reachability from slack bus $< N$ | Return `DcopfError::DisconnectedGrid` (unless multi-island explicit mode) |
| Missing or multiple slack buses | Count of `BusType::Slack` $\neq 1$ | Return `DcopfError::InvalidSlackBus` |
| Zero branch reactance ($|x_\ell| < 10^{-12}$) | Validation pass before $B_{\text{bus}}$ assembly | Return `DcopfError::InvalidBranchParameter` |
| Negative reactance (series compensation) | Pivot $d_k \le 0$ during sparse Cholesky | Automatically use symmetric indefinite $L D L^T$ or pivoted sparse LU |
| Bridge / radial N-1 outage (islanding) | Tarjan bridge DFS OR $|1 - \Delta H_{k,k}| \le 10^{-9}$ | Mark `is_islanding[k] = true`; zero column (diag $-1$); never emit `NaN`/`Inf` |
| Parallel lines between same bus pair | Multiple branches share $\{i_\ell, j_\ell\}$ | Sum susceptances in $B_{\text{bus}}$; keep distinct rows in $B_f$, `PTDF`, `LODF`; neither parallel circuit is a bridge |
| Primal degeneracy / simplex cycling | $\ge 25$ consecutive zero-step pivots | Automatic fallback from Devex/Harris to Bland's rule |
| Dual degeneracy (tied marginal generators) | Multiple optimal dual vertices on optimal face | Report primal-dual KKT residuals; deterministic basis tie-breaking; optional IPM analytic center |
| Infeasible thermal / ramp constraints | Phase I objective $> 10^{-9}$ or IPM infeasibility certificate | Return `LpStatus::Infeasible` / `DcopfError::Infeasible` (or dispatch VoLL load-shedding slack if enabled) |
| Non-finite input (`NaN`, `±Inf`) | Explicit `.is_finite()` check on every parameter | Return `DcopfError::NonFiniteValue` |
| Ill-conditioned IPM normal equations | Small pivot in $A \Theta A^T$ | Dynamic primal/dual diagonal regularization $(\delta_p, \delta_d)$ + iterative refinement |

---

## 10. Algorithmic Complexity Summary

Let $N$ = buses, $L$ = branches ($L \approx 1.5 N\text{–}2.0 N$ for transmission grids), $G$ = generators, $K$ = non-islanding N-1 contingencies ($K \le L$), $R$ = lazy cut rounds ($R \approx 2\text{–}6$), $H = 8{,}760$ hours, $P$ = CPU cores.

| Stage | Time Complexity | Memory Complexity | IEEE 118 / 300 Scale |
|---|---|---|---|
| Sparse $B'$ AMD + $L D L^T$ factorization | $O(N^{1.2}\text{–}N^{1.5})$ | $O(N \log N)$ | $< 0.2\ \text{ms}$ |
| Exact `PTDF` matrix ($L \times N$) | $O(\min(L, N) \cdot \text{nnz}(L) + L N)$ | $O(L N)$ | $< 1\ \text{ms}$ (118-bus) |
| Exact N-1 `LODF` matrix ($L \times L$) + Tarjan bridges | $O(L^2)$ | $O(L^2)$ | $< 1\ \text{ms}$ (118-bus) |
| Single-hour SC-DCOPF (PTDF + lazy N-1 cuts) | $O(R \cdot (G^2 m_{\text{act}} + L K))$ | $O(G m_{\text{act}} + L^2)$ | $\sim 0.1\text{–}2\ \text{ms}$/hour |
| Multi-period $T$-hour SC-DCOPF (IPM sparse $L D L^T$) | $O(I_{\text{ipm}} \cdot T (G + m_{\text{act}})^{1.5})$ | $O(T (G + m_{\text{act}}))$ | $I_{\text{ipm}} \approx 15\text{–}35$ iters |
| 8,760-hour parallel annual dispatch ($P$ threads) | $O\!\left(\frac{H}{P} \cdot T_{\text{hour}}\right)$ | $O(L^2 + P \cdot \text{scratch} + H N)$ | Seconds on multi-core CPU |

---

## 11. Academic References

1. **Schweppe, F. C., Caramanis, M. C., Tabors, R. D., & Bohn, R. E. (1988).** *Spot Pricing of Electricity*. Kluwer Academic Publishers, Boston, MA.
2. **Stott, B., Jardim, J., & Alsaç, O. (2009).** DC Power Flow Revisited. *IEEE Transactions on Power Systems*, 24(3), 1290–1300.
3. **Wood, A. J., Wollenberg, B. F., & Sheblé, G. B. (2013).** *Power Generation, Operation, and Control* (3rd ed.). John Wiley & Sons, Hoboken, NJ.
4. **Hogan, W. W. (1992).** Contract Networks for Electric Power Transmission. *Journal of Regulatory Economics*, 4(3), 211–242.
5. **Litvinov, E., Zheng, T., Rosenwald, G., & Shamsollahi, P. (2004).** Marginal Loss Modeling in LMP Calculation. *IEEE Transactions on Power Systems*, 19(2), 880–888.
6. **Christie, R. D., Wollenberg, B. F., & Wangensteen, I. (2000).** Transmission Management in the Deregulated Environment. *Proceedings of the IEEE*, 88(2), 170–195.
7. **Alsaç, O., & Stott, B. (1974).** Optimal Load Flow with Steady-State Security. *IEEE Transactions on Power Apparatus and Systems*, PAS-93(3), 745–751.
8. **Zimmerman, R. D., Murillo-Sánchez, C. E., & Thomas, R. J. (2011).** MATPOWER: Steady-State Operations, Planning, and Analysis Tools for Power Systems Research and Education. *IEEE Transactions on Power Systems*, 26(1), 12–19.
9. **Güvenç, B., & Guler, T. (2009) / Guler, T., Gross, G., & Liu, M. (2007).** Generalized Line Outage Distribution Factors. *IEEE Transactions on Power Systems*, 22(2), 879–881.
10. **Mehrotra, S. (1992).** On the Implementation of a Primal-Dual Interior Point Method. *SIAM Journal on Optimization*, 2(4), 575–601.
11. **Wright, S. J. (1997).** *Primal-Dual Interior-Point Methods*. Society for Industrial and Applied Mathematics (SIAM), Philadelphia, PA.
12. **Gondzio, J. (1996).** Multiple Centrality Corrections in a Primal-Dual Method for Linear Programming. *Computational Optimization and Applications*, 6(2), 137–156.
13. **Harris, P. M. J. (1973).** Pivot Selection Methods of the Devex LP Code. *Mathematical Programming*, 5(1), 1–28.
14. **Bland, R. G. (1977).** New Finite Pivoting Rules for the Simplex Method. *Mathematics of Operations Research*, 2(2), 103–107.
15. **Forrest, J. J. H., & Tomlin, J. A. (1972).** Updated Triangular Factors of the Basis to Maintain Sparsity in the Product Form Simplex Method. *Mathematical Programming*, 2(1), 263–278.
16. **Gilbert, J. R., & Peierls, T. (1988).** Sparse Partial Pivoting in Time Proportional to Arithmetic Operations. *SIAM Journal on Scientific and Statistical Computing*, 9(5), 862–874.
17. **Davis, T. A. (2006).** *Direct Methods for Sparse Linear Systems*. Society for Industrial and Applied Mathematics (SIAM), Philadelphia, PA.
18. **Pébay, P. (2008).** Formulas for Robust, One-Pass Parallel Computation of Covariances and Arbitrary-Order Statistical Moments. *Sandia Report SAND2008-6212*, Sandia National Laboratories.
19. **Politis, D. N., & Romano, J. P. (1994).** The Stationary Bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
20. **U.S. Energy Information Administration (2025/2026).** *Form EIA-860 Schedule 3 (Generator Data)* and *Form EIA-923 Schedule 2/3/5 (Generation and Fuel Data)*. U.S. Department of Energy, Washington, DC.
