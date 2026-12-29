//! Pure-Rust dense and sparse linear algebra, direct factorizations, special statistical
//! functions, and numerically stable online statistical accumulators.
//!
//! Includes:
//! - [`DenseMatrix`]: contiguous row-major `f64` matrix with partial-pivoting LU solves and norms.
//! - [`CooTriplet`], [`CsrMatrix`], [`CscMatrix`]: zero-dependency sparse matrix formats.
//! - [`Permutation`] and [`OrderingMethod`]: fill-reducing Minimum Degree symmetric ordering.
//! - [`SparseCholesky`]: sparse up-looking $P A P^T = L D L^T$ factorization (Davis, 2005) for
//!   reduced bus-susceptance $B'$ and interior-point normal equations $A \Theta A^T + \delta I$.
//! - [`SparseLu`]: left-looking Gilbert-Peierls $P_r A P_c = L U$ with partial threshold
//!   pivoting for general nonsingular matrices and Revised Simplex basis matrices.
//! - [`NeumaierSum`], [`WelfordStats`], [`WeightedStats`], [`log_sum_exp`], and exact
//!   normal/Gamma/Beta CDF & inverse CDF utilities.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{DcopfError, Result};

/// Computes inner product $\sum_i a_i b_i$ using 4 independent lane accumulators
/// so LLVM auto-vectorizes across Apple Silicon NEON and x86_64 AVX2 while reducing
/// sequential floating-point rounding drift via pairwise lane combination.
#[inline]
#[must_use]
pub fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let mut acc0 = 0.0f64;
    let mut acc1 = 0.0f64;
    let mut acc2 = 0.0f64;
    let mut acc3 = 0.0f64;
    let mut a_chunks = a.chunks_exact(4);
    let mut b_chunks = b.chunks_exact(4);
    for (ac, bc) in (&mut a_chunks).zip(&mut b_chunks) {
        acc0 += ac[0] * bc[0];
        acc1 += ac[1] * bc[1];
        acc2 += ac[2] * bc[2];
        acc3 += ac[3] * bc[3];
    }
    let mut tail = 0.0f64;
    for (&av, &bv) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
        tail += av * bv;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// Computes vector sum $\sum_i x_i$ using 4 independent lane accumulators for SIMD auto-vectorization.
#[inline]
#[must_use]
pub fn sum_unrolled4(values: &[f64]) -> f64 {
    let mut acc0 = 0.0f64;
    let mut acc1 = 0.0f64;
    let mut acc2 = 0.0f64;
    let mut acc3 = 0.0f64;
    let mut chunks = values.chunks_exact(4);
    for c in &mut chunks {
        acc0 += c[0];
        acc1 += c[1];
        acc2 += c[2];
        acc3 += c[3];
    }
    let mut tail = 0.0f64;
    for &v in chunks.remainder() {
        tail += v;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// Computes in-place SAXPY/DAXPY $y_i \leftarrow y_i + \alpha x_i$ using 4x unrolled loops.
#[inline]
pub fn axpy_unrolled4(y: &mut [f64], alpha: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    let y = &mut y[..n];
    let x = &x[..n];
    let mut y_chunks = y.chunks_exact_mut(4);
    let mut x_chunks = x.chunks_exact(4);
    for (yc, xc) in (&mut y_chunks).zip(&mut x_chunks) {
        yc[0] += alpha * xc[0];
        yc[1] += alpha * xc[1];
        yc[2] += alpha * xc[2];
        yc[3] += alpha * xc[3];
    }
    for (yv, &xv) in y_chunks
        .into_remainder()
        .iter_mut()
        .zip(x_chunks.remainder().iter())
    {
        *yv += alpha * xv;
    }
}

/// Contiguous row-major dense `f64` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl DenseMatrix {
    /// Allocates a zero-initialized `rows x cols` dense matrix.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Constructs a dense matrix from row-major `data`, verifying dimensions and finiteness.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows.checked_mul(cols).ok_or(DcopfError::InvalidParameter {
            name: "dimensions",
            detail: format!("matrix dimensions {rows}x{cols} overflow usize"),
        })?;
        if data.len() != expected {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::from_row_major",
                expected,
                actual: data.len(),
            });
        }
        for &v in &data {
            if !v.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "DenseMatrix::from_row_major",
                    value: v,
                });
            }
        }
        Ok(Self { rows, cols, data })
    }

    /// Number of rows.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.cols
    }

    /// Raw row-major slice view.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable row-major slice view.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Returns entry `(row, col)` with bounds checking.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "row",
                index: row,
                len: self.rows,
            });
        }
        if col >= self.cols {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "col",
                index: col,
                len: self.cols,
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Sets entry `(row, col)` to finite `value`.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.rows {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "row",
                index: row,
                len: self.rows,
            });
        }
        if col >= self.cols {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "col",
                index: col,
                len: self.cols,
            });
        }
        if !value.is_finite() {
            return Err(DcopfError::NonFiniteValue {
                context: "DenseMatrix::set",
                value,
            });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Returns an immutable slice for row `row`.
    pub fn row_slice(&self, row: usize) -> Result<&[f64]> {
        if row >= self.rows {
            return Err(DcopfError::IndexOutOfBounds {
                entity: "row",
                index: row,
                len: self.rows,
            });
        }
        let start = row * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    /// Matrix infinity norm $\max_i \sum_j |A_{ij}|$.
    #[must_use]
    pub fn infinity_norm(&self) -> f64 {
        let mut max_sum = 0.0f64;
        for i in 0..self.rows {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            let mut a0 = 0.0f64;
            let mut a1 = 0.0f64;
            let mut a2 = 0.0f64;
            let mut a3 = 0.0f64;
            let mut chunks = row.chunks_exact(4);
            for c in &mut chunks {
                a0 += c[0].abs();
                a1 += c[1].abs();
                a2 += c[2].abs();
                a3 += c[3].abs();
            }
            let mut tail = 0.0f64;
            for &v in chunks.remainder() {
                tail += v.abs();
            }
            let s = ((a0 + a1) + (a2 + a3)) + tail;
            if s > max_sum {
                max_sum = s;
            }
        }
        max_sum
    }

    /// Matrix-vector product $y = A x$ writing into caller-provided `out` (zero heap allocation).
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.cols {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::matvec_into (x)",
                expected: self.cols,
                actual: x.len(),
            });
        }
        if out.len() != self.rows {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::matvec_into (out)",
                expected: self.rows,
                actual: out.len(),
            });
        }
        for (i, dst) in out.iter_mut().enumerate() {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            *dst = dot_unrolled4(row, x);
        }
        Ok(())
    }

    /// Matrix-vector product $y = A x$ using 4x-unrolled pairwise accumulation.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::matvec",
                expected: self.cols,
                actual: x.len(),
            });
        }
        let mut out = vec![0.0; self.rows];
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }

    /// Factors $P A = L U$ in-place on a cloned copy and solves $A X = B$ for one or more RHS columns.
    /// Returns `(solutions, min_pivot_abs)`.
    pub fn solve_lu_multi(
        &self,
        rhs_cols: &[Vec<f64>],
        pivot_tol: f64,
    ) -> Result<(Vec<Vec<f64>>, f64)> {
        if self.rows != self.cols {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::solve_lu_multi (square matrix required)",
                expected: self.rows,
                actual: self.cols,
            });
        }
        let n = self.rows;
        for col in rhs_cols {
            if col.len() != n {
                return Err(DcopfError::DimensionMismatch {
                    context: "DenseMatrix::solve_lu_multi (rhs length)",
                    expected: n,
                    actual: col.len(),
                });
            }
            for &v in col {
                if !v.is_finite() {
                    return Err(DcopfError::NonFiniteValue {
                        context: "DenseMatrix::solve_lu_multi (rhs)",
                        value: v,
                    });
                }
            }
        }
        if n == 0 {
            return Ok((vec![Vec::new(); rhs_cols.len()], 0.0));
        }

        let norm_inf = self.infinity_norm();
        let scale = if norm_inf > 0.0 { norm_inf } else { 1.0 };
        let tol = pivot_tol.max(0.0) * scale;
        let mut lu = self.data.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        let mut min_pivot_abs = f64::INFINITY;

        for k in 0..n {
            let mut best_row = k;
            let mut best_abs = lu[k * n + k].abs();
            for i in (k + 1)..n {
                let v = lu[i * n + k].abs();
                if v > best_abs {
                    best_abs = v;
                    best_row = i;
                }
            }
            if best_abs <= tol || !best_abs.is_finite() {
                return Err(DcopfError::SingularMatrix {
                    context: "DenseMatrix::solve_lu",
                    pivot_index: k,
                    pivot_value: best_abs,
                });
            }
            if best_abs < min_pivot_abs {
                min_pivot_abs = best_abs;
            }
            if best_row != k {
                piv.swap(k, best_row);
                for j in 0..n {
                    lu.swap(k * n + j, best_row * n + j);
                }
            }
            let diag = lu[k * n + k];
            let (top, bot) = lu.split_at_mut((k + 1) * n);
            let piv_tail = &top[k * n + (k + 1)..(k + 1) * n];
            for i_rel in 0..(n - k - 1) {
                let row_slice = &mut bot[i_rel * n..(i_rel + 1) * n];
                let factor = row_slice[k] / diag;
                row_slice[k] = factor;
                axpy_unrolled4(&mut row_slice[(k + 1)..n], -factor, piv_tail);
            }
        }

        let solve_one_into = |b: &[f64], y: &mut [f64], x: &mut [f64]| {
            for i in 0..n {
                y[i] = b[piv[i]] - dot_unrolled4(&lu[i * n..i * n + i], &y[..i]);
            }
            for i in (0..n).rev() {
                let tail_dot = dot_unrolled4(&lu[i * n + (i + 1)..(i + 1) * n], &x[(i + 1)..n]);
                x[i] = (y[i] - tail_dot) / lu[i * n + i];
            }
        };

        // Reusable flat workspaces across all RHS columns (zero inner allocations).
        let mut y_ws = vec![0.0; n];
        let mut ax_ws = vec![0.0; n];
        let mut r_ws = vec![0.0; n];
        let mut dx_ws = vec![0.0; n];
        let mut x_cand_ws = vec![0.0; n];

        let mut solutions = Vec::with_capacity(rhs_cols.len());
        for b in rhs_cols {
            let mut x = vec![0.0; n];
            solve_one_into(b, &mut y_ws, &mut x);
            // One step of iterative refinement for near machine-epsilon accuracy.
            self.matvec_into(&x, &mut ax_ws)?;
            let mut r_norm = 0.0f64;
            for i in 0..n {
                r_ws[i] = b[i] - ax_ws[i];
                r_norm = r_norm.max(r_ws[i].abs());
            }
            if r_norm > 0.0 {
                solve_one_into(&r_ws, &mut y_ws, &mut dx_ws);
                for i in 0..n {
                    x_cand_ws[i] = x[i] + dx_ws[i];
                }
                self.matvec_into(&x_cand_ws, &mut ax_ws)?;
                let mut r_new = 0.0f64;
                for i in 0..n {
                    r_new = r_new.max((b[i] - ax_ws[i]).abs());
                }
                if r_new < r_norm {
                    x.copy_from_slice(&x_cand_ws);
                }
            }
            solutions.push(x);
        }

        Ok((solutions, min_pivot_abs))
    }

    /// Solves dense square linear system $A x = b$ via Gaussian elimination with partial pivoting.
    pub fn solve_lu(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let (mut sols, _) = self.solve_lu_multi(&[rhs.to_vec()], 1e-14)?;
        Ok(sols.pop().unwrap_or_default())
    }

    /// Returns the transposed matrix $A^T$ (`cols x rows`).
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut out = vec![0.0; self.rows * self.cols];
        for i in 0..self.rows {
            for j in 0..self.cols {
                out[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data: out,
        }
    }

    /// Dense matrix-matrix product $C = A B$ using cache-contiguous transposed $B^T$
    /// and 4x-unrolled SIMD inner products.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        if self.cols != other.rows {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::matmul",
                expected: self.cols,
                actual: other.rows,
            });
        }
        let m = self.rows;
        let k_len = self.cols;
        let n = other.cols;
        let bt = other.transpose();
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            let a_row = &self.data[i * k_len..(i + 1) * k_len];
            let out_row = &mut out[i * n..(i + 1) * n];
            for (j, dst) in out_row.iter_mut().enumerate() {
                let b_col = &bt.data[j * k_len..(j + 1) * k_len];
                *dst = dot_unrolled4(a_row, b_col);
            }
        }
        Ok(Self {
            rows: m,
            cols: n,
            data: out,
        })
    }

    /// Computes dense lower-triangular Cholesky factor $L$ such that $A = L L^T$ for SPD $A$.
    pub fn cholesky(&self) -> Result<Self> {
        if self.rows != self.cols {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::cholesky",
                expected: self.rows,
                actual: self.cols,
            });
        }
        let n = self.rows;
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut acc = NeumaierSum::new();
                let a_ij = 0.5 * (self.data[i * n + j] + self.data[j * n + i]);
                acc.add(a_ij);
                for k in 0..j {
                    acc.add(-l[i * n + k] * l[j * n + k]);
                }
                let s = acc.total();
                if i == j {
                    if !s.is_finite() || s <= 0.0 {
                        return Err(DcopfError::NotPositiveDefinite {
                            pivot_index: i,
                            pivot_value: s,
                        });
                    }
                    l[i * n + i] = s.sqrt();
                } else {
                    l[i * n + j] = s / l[j * n + j];
                }
            }
        }
        Ok(Self {
            rows: n,
            cols: n,
            data: l,
        })
    }

    /// Solves SPD linear system $A x = b$ via dense Cholesky factorization $A = L L^T$.
    pub fn solve_cholesky(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        if rhs.len() != self.rows {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::solve_cholesky",
                expected: self.rows,
                actual: rhs.len(),
            });
        }
        for &v in rhs {
            if !v.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "DenseMatrix::solve_cholesky",
                    value: v,
                });
            }
        }
        let l = self.cholesky()?;
        let n = self.rows;
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut acc = NeumaierSum::new();
            acc.add(rhs[i]);
            for (k, &yk) in y.iter().enumerate().take(i) {
                acc.add(-l.data[i * n + k] * yk);
            }
            y[i] = acc.total() / l.data[i * n + i];
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut acc = NeumaierSum::new();
            acc.add(y[i]);
            for (k, &xk) in x.iter().enumerate().skip(i + 1) {
                acc.add(-l.data[k * n + i] * xk);
            }
            x[i] = acc.total() / l.data[i * n + i];
        }
        Ok(x)
    }

    /// Solves full-column-rank linear least-squares problem $\min_x \|A x - b\|_2$ ($m \ge n$)
    /// via scale-safe Householder QR reflections and also returns $(A^T A)^{-1} = R^{-1} R^{-T}$
    /// without forming the normal equations (preserving $\kappa(A)$ instead of squaring to $\kappa(A)^2$).
    pub fn qr_solve_and_xtx_inv(&self, rhs: &[f64]) -> Result<(Vec<f64>, Self)> {
        let m = self.rows;
        let n = self.cols;
        if m < n {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::solve_qr (require rows >= cols)",
                expected: n,
                actual: m,
            });
        }
        if rhs.len() != m {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::solve_qr (rhs)",
                expected: m,
                actual: rhs.len(),
            });
        }
        for &v in rhs {
            if !v.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "DenseMatrix::solve_qr",
                    value: v,
                });
            }
        }
        if n == 0 {
            return Ok((Vec::new(), Self::zeros(0, 0)));
        }

        let norm_inf = self.infinity_norm();
        let norm_scale = if norm_inf > 0.0 { norm_inf } else { 1.0 };
        // Store R in contiguous column-major layout (n columns of length m) so every
        // Householder reflector norm, dot product, and update auto-vectorizes via SIMD.
        let mut r_cols = vec![0.0; n * m];
        for i in 0..m {
            let src_row = &self.data[i * n..(i + 1) * n];
            for j in 0..n {
                r_cols[j * m + i] = src_row[j];
            }
        }
        let mut qtb = rhs.to_vec();
        let mut v = vec![0.0; m];

        for k in 0..n {
            let col_k = &r_cols[k * m + k..(k + 1) * m];
            let v_tail = &mut v[k..m];
            v_tail.copy_from_slice(col_k);

            // Normalize reflector vector by max column magnitude to prevent overflow/underflow
            // in dot_unrolled4(v_tail, v_tail) across extreme IEEE-754 scales.
            let col_max = v_tail.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
            if col_max <= 1e-14 * norm_scale {
                return Err(DcopfError::SingularMatrix {
                    context: "DenseMatrix::solve_qr",
                    pivot_index: k,
                    pivot_value: col_max,
                });
            }
            let inv_max = 1.0 / col_max;
            for x in v_tail.iter_mut() {
                *x *= inv_max;
            }
            let alpha_norm = dot_unrolled4(v_tail, v_tail).sqrt();
            if alpha_norm * col_max <= 1e-14 * norm_scale {
                return Err(DcopfError::SingularMatrix {
                    context: "DenseMatrix::solve_qr",
                    pivot_index: k,
                    pivot_value: alpha_norm * col_max,
                });
            }
            let sign = if v_tail[0] >= 0.0 { 1.0 } else { -1.0 };
            v_tail[0] += sign * alpha_norm;

            let v_sq = dot_unrolled4(v_tail, v_tail);
            let beta = 2.0 / v_sq;

            // Apply reflector I - beta v v^T to contiguous columns R[k..m, k..n] and qtb[k..m].
            for j in k..n {
                let col_j = &mut r_cols[j * m + k..(j + 1) * m];
                let scale = -beta * dot_unrolled4(v_tail, col_j);
                axpy_unrolled4(col_j, scale, v_tail);
            }
            let scale_b = -beta * dot_unrolled4(v_tail, &qtb[k..m]);
            axpy_unrolled4(&mut qtb[k..m], scale_b, v_tail);
        }

        // Back-substitution R[0..n, 0..n] x = qtb[0..n].
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let diag = r_cols[i * m + i];
            if !diag.is_finite() || diag.abs() <= 1e-14 * norm_scale {
                return Err(DcopfError::SingularMatrix {
                    context: "DenseMatrix::solve_qr (R backsolve)",
                    pivot_index: i,
                    pivot_value: diag.abs(),
                });
            }
            let mut acc = NeumaierSum::new();
            acc.add(qtb[i]);
            for j in (i + 1)..n {
                acc.add(-r_cols[j * m + i] * x[j]);
            }
            x[i] = acc.total() / diag;
        }

        // Invert upper-triangular R (row-major n x n) and form (A^T A)^{-1} = R^{-1} R^{-T}.
        let mut r_inv = vec![0.0; n * n];
        for col in 0..n {
            for row in (0..=col).rev() {
                let diag = r_cols[row * m + row];
                let mut acc = NeumaierSum::new();
                if row == col {
                    acc.add(1.0);
                } else {
                    for k_idx in (row + 1)..=col {
                        acc.add(-r_cols[k_idx * m + row] * r_inv[k_idx * n + col]);
                    }
                }
                let val = acc.total() / diag;
                if !val.is_finite() {
                    return Err(DcopfError::NonFiniteValue {
                        context: "DenseMatrix::qr_solve_and_xtx_inv (R^-1)",
                        value: val,
                    });
                }
                r_inv[row * n + col] = val;
            }
        }
        let mut xtx_inv = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let mut acc = NeumaierSum::new();
                for k_idx in j..n {
                    acc.add(r_inv[i * n + k_idx] * r_inv[j * n + k_idx]);
                }
                let v_ij = acc.total();
                xtx_inv[i * n + j] = v_ij;
                xtx_inv[j * n + i] = v_ij;
            }
        }

        Ok((
            x,
            Self {
                rows: n,
                cols: n,
                data: xtx_inv,
            },
        ))
    }

    /// Solves full-column-rank linear least-squares problem $\min_x \|A x - b\|_2$ ($m \ge n$)
    /// via Householder QR reflections.
    pub fn solve_qr(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        Ok(self.qr_solve_and_xtx_inv(rhs)?.0)
    }

    /// Computes all eigenvalues (sorted ascending) and orthonormal eigenvectors (columns)
    /// of a real symmetric matrix via cyclic Jacobi rotations to `tol` precision.
    pub fn jacobi_eigen(&self, tol: f64, max_sweeps: usize) -> Result<(Vec<f64>, Self)> {
        if self.rows != self.cols {
            return Err(DcopfError::DimensionMismatch {
                context: "DenseMatrix::jacobi_eigen",
                expected: self.rows,
                actual: self.cols,
            });
        }
        let n = self.rows;
        if n == 0 {
            return Ok((Vec::new(), Self::zeros(0, 0)));
        }
        let eps = tol.max(1e-15);
        let sweeps = max_sweeps.max(1);

        // Symmetrize input into working copy A and initialize V = I_n.
        let mut a = vec![0.0; n * n];
        let mut v = vec![0.0; n * n];
        let mut scale = 0.0f64;
        for i in 0..n {
            v[i * n + i] = 1.0;
            for j in i..n {
                let sym = 0.5 * (self.data[i * n + j] + self.data[j * n + i]);
                a[i * n + j] = sym;
                a[j * n + i] = sym;
                scale = scale.max(sym.abs());
            }
        }
        if scale == 0.0 {
            return Ok((
                vec![0.0; n],
                Self {
                    rows: n,
                    cols: n,
                    data: v,
                },
            ));
        }
        let stop_tol = eps * scale;

        let mut converged = n <= 1;

        for _sweep in 0..sweeps {
            let mut max_off = 0.0f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    max_off = max_off.max(a[p * n + q].abs());
                }
            }
            if max_off <= stop_tol {
                converged = true;
                break;
            }

            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = a[p * n + q];
                    if apq.abs() <= 0.1 * stop_tol / (n as f64) {
                        continue;
                    }
                    let app = a[p * n + p];
                    let aqq = a[q * n + q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let denom = tau.abs() + tau.abs().hypot(1.0);
                    let t = if tau >= 0.0 {
                        1.0 / denom
                    } else {
                        -1.0 / denom
                    };
                    let c = 1.0 / t.hypot(1.0);
                    let s = t * c;

                    a[p * n + p] = app - t * apq;
                    a[q * n + q] = aqq + t * apq;
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;

                    for r in 0..n {
                        if r != p && r != q {
                            let arp = a[r * n + p];
                            let arq = a[r * n + q];
                            let new_rp = c * arp - s * arq;
                            let new_rq = s * arp + c * arq;
                            a[r * n + p] = new_rp;
                            a[p * n + r] = new_rp;
                            a[r * n + q] = new_rq;
                            a[q * n + r] = new_rq;
                        }
                    }

                    for r in 0..n {
                        let vrp = v[r * n + p];
                        let vrq = v[r * n + q];
                        v[r * n + p] = c * vrp - s * vrq;
                        v[r * n + q] = s * vrp + c * vrq;
                    }
                }
            }
        }

        if !converged {
            let mut max_off = 0.0f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    max_off = max_off.max(a[p * n + q].abs());
                }
            }
            if max_off > stop_tol * 10.0 {
                return Err(DcopfError::ConvergenceFailure {
                    algorithm: "jacobi_eigen",
                    iterations: sweeps,
                    residual: max_off,
                });
            }
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));

        let mut evals = Vec::with_capacity(n);
        let mut evecs = vec![0.0; n * n];
        for (new_col, &orig_col) in order.iter().enumerate() {
            evals.push(a[orig_col * n + orig_col]);
            for r in 0..n {
                evecs[r * n + new_col] = v[r * n + orig_col];
            }
        }

        Ok((
            evals,
            Self {
                rows: n,
                cols: n,
                data: evecs,
            },
        ))
    }
}

/// Sparse matrix entry triplet `(row, col, value)` for COO assembly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CooTriplet {
    /// 0-based row index.
    pub row: usize,
    /// 0-based column index.
    pub col: usize,
    /// Finite entry value.
    pub value: f64,
}

/// Compressed Sparse Row (CSR) matrix with sorted column indices per row.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Row pointers of length `nrows + 1`.
    pub row_ptr: Vec<usize>,
    /// Column indices of length `nnz`.
    pub col_idx: Vec<usize>,
    /// Nonzero values of length `nnz`.
    pub values: Vec<f64>,
}

impl CsrMatrix {
    /// Assembles a CSR matrix from COO triplets using flat counting-sort buffers
    /// (zero `Vec<Vec<...>>` allocations), summing duplicate `(row, col)` entries.
    pub fn from_triplets(nrows: usize, ncols: usize, triplets: &[CooTriplet]) -> Result<Self> {
        let mut row_counts = vec![0usize; nrows];
        let mut valid_nnz = 0usize;
        for t in triplets {
            if t.row >= nrows {
                return Err(DcopfError::IndexOutOfBounds {
                    entity: "row",
                    index: t.row,
                    len: nrows,
                });
            }
            if t.col >= ncols {
                return Err(DcopfError::IndexOutOfBounds {
                    entity: "col",
                    index: t.col,
                    len: ncols,
                });
            }
            if !t.value.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "CsrMatrix::from_triplets",
                    value: t.value,
                });
            }
            if t.value != 0.0 {
                row_counts[t.row] += 1;
                valid_nnz += 1;
            }
        }

        let mut offsets = vec![0usize; nrows + 1];
        for i in 0..nrows {
            offsets[i + 1] = offsets[i] + row_counts[i];
        }
        let mut cursor = offsets[..nrows].to_vec();
        let mut flat: Vec<(usize, f64)> = vec![(0, 0.0); valid_nnz];
        for t in triplets {
            if t.value != 0.0 {
                let dst = cursor[t.row];
                flat[dst] = (t.col, t.value);
                cursor[t.row] = dst + 1;
            }
        }

        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_idx = Vec::with_capacity(valid_nnz);
        let mut values = Vec::with_capacity(valid_nnz);
        row_ptr.push(0);

        for i in 0..nrows {
            let row_entries = &mut flat[offsets[i]..offsets[i + 1]];
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            let mut idx = 0usize;
            while idx < row_entries.len() {
                let c = row_entries[idx].0;
                let mut acc = NeumaierSum::new();
                while idx < row_entries.len() && row_entries[idx].0 == c {
                    acc.add(row_entries[idx].1);
                    idx += 1;
                }
                let val = acc.total();
                if val != 0.0 {
                    col_idx.push(c);
                    values.push(val);
                }
            }
            row_ptr.push(col_idx.len());
        }

        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Number of stored nonzero entries.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Matrix infinity norm $\max_i \sum_j |A_{ij}|$.
    #[must_use]
    pub fn infinity_norm(&self) -> f64 {
        let mut max_sum = 0.0f64;
        for i in 0..self.nrows {
            let mut s = 0.0;
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                s += self.values[p].abs();
            }
            if s > max_sum {
                max_sum = s;
            }
        }
        max_sum
    }

    /// Converts this CSR matrix into CSC format with sorted row indices per column.
    pub fn to_csc(&self) -> Result<CscMatrix> {
        let mut col_counts = vec![0usize; self.ncols];
        for &c in &self.col_idx {
            if c >= self.ncols {
                return Err(DcopfError::IndexOutOfBounds {
                    entity: "col",
                    index: c,
                    len: self.ncols,
                });
            }
            col_counts[c] += 1;
        }
        let mut col_ptr = vec![0usize; self.ncols + 1];
        for j in 0..self.ncols {
            col_ptr[j + 1] = col_ptr[j] + col_counts[j];
        }
        let mut next = col_ptr[..self.ncols].to_vec();
        let mut row_idx = vec![0usize; self.values.len()];
        let mut values = vec![0.0; self.values.len()];

        for i in 0..self.nrows {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                let c = self.col_idx[p];
                let dst = next[c];
                row_idx[dst] = i;
                values[dst] = self.values[p];
                next[c] += 1;
            }
        }

        Ok(CscMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Computes sparse matrix-vector product $y = A x$ into preallocated `out`.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "CsrMatrix::matvec_into (x)",
                expected: self.ncols,
                actual: x.len(),
            });
        }
        if out.len() != self.nrows {
            return Err(DcopfError::DimensionMismatch {
                context: "CsrMatrix::matvec_into (out)",
                expected: self.nrows,
                actual: out.len(),
            });
        }
        for (i, yi) in out.iter_mut().enumerate() {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let vals = &self.values[start..end];
            let cols = &self.col_idx[start..end];
            let mut a0 = 0.0f64;
            let mut a1 = 0.0f64;
            let mut a2 = 0.0f64;
            let mut a3 = 0.0f64;
            let mut vc = vals.chunks_exact(4);
            let mut cc = cols.chunks_exact(4);
            for (v, c) in (&mut vc).zip(&mut cc) {
                a0 += v[0] * x[c[0]];
                a1 += v[1] * x[c[1]];
                a2 += v[2] * x[c[2]];
                a3 += v[3] * x[c[3]];
            }
            let mut tail = 0.0f64;
            for (&v, &c) in vc.remainder().iter().zip(cc.remainder().iter()) {
                tail += v * x[c];
            }
            *yi = ((a0 + a1) + (a2 + a3)) + tail;
        }
        Ok(())
    }

    /// Computes sparse matrix-vector product $y = A x$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "CsrMatrix::matvec",
                expected: self.ncols,
                actual: x.len(),
            });
        }
        let mut y = vec![0.0; self.nrows];
        self.matvec_into(x, &mut y)?;
        Ok(y)
    }

    /// Computes transposed sparse matrix-vector product $y = A^T x$ into preallocated `out`.
    pub fn matvec_transpose_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.nrows {
            return Err(DcopfError::DimensionMismatch {
                context: "CsrMatrix::matvec_transpose_into (x)",
                expected: self.nrows,
                actual: x.len(),
            });
        }
        if out.len() != self.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "CsrMatrix::matvec_transpose_into (out)",
                expected: self.ncols,
                actual: out.len(),
            });
        }
        out.fill(0.0);
        for (i, &xi) in x.iter().enumerate() {
            if xi == 0.0 {
                continue;
            }
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                out[self.col_idx[p]] += self.values[p] * xi;
            }
        }
        Ok(())
    }

    /// Computes transposed sparse matrix-vector product $y = A^T x$.
    pub fn matvec_transpose(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.nrows {
            return Err(DcopfError::DimensionMismatch {
                context: "CsrMatrix::matvec_transpose",
                expected: self.nrows,
                actual: x.len(),
            });
        }
        let mut y = vec![0.0; self.ncols];
        self.matvec_transpose_into(x, &mut y)?;
        Ok(y)
    }
}

/// Compressed Sparse Column (CSC) matrix with sorted row indices per column.
#[derive(Debug, Clone, PartialEq)]
pub struct CscMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Column pointers of length `ncols + 1`.
    pub col_ptr: Vec<usize>,
    /// Row indices of length `nnz`.
    pub row_idx: Vec<usize>,
    /// Nonzero values of length `nnz`.
    pub values: Vec<f64>,
}

impl CscMatrix {
    /// Assembles a CSC matrix from COO triplets using flat counting-sort buffers
    /// (zero `Vec<Vec<...>>` allocations), summing duplicate `(row, col)` entries.
    pub fn from_triplets(nrows: usize, ncols: usize, triplets: &[CooTriplet]) -> Result<Self> {
        let mut col_counts = vec![0usize; ncols];
        let mut valid_nnz = 0usize;
        for t in triplets {
            if t.row >= nrows {
                return Err(DcopfError::IndexOutOfBounds {
                    entity: "row",
                    index: t.row,
                    len: nrows,
                });
            }
            if t.col >= ncols {
                return Err(DcopfError::IndexOutOfBounds {
                    entity: "col",
                    index: t.col,
                    len: ncols,
                });
            }
            if !t.value.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "CscMatrix::from_triplets",
                    value: t.value,
                });
            }
            if t.value != 0.0 {
                col_counts[t.col] += 1;
                valid_nnz += 1;
            }
        }

        let mut offsets = vec![0usize; ncols + 1];
        for j in 0..ncols {
            offsets[j + 1] = offsets[j] + col_counts[j];
        }
        let mut cursor = offsets[..ncols].to_vec();
        let mut flat: Vec<(usize, f64)> = vec![(0, 0.0); valid_nnz];
        for t in triplets {
            if t.value != 0.0 {
                let dst = cursor[t.col];
                flat[dst] = (t.row, t.value);
                cursor[t.col] = dst + 1;
            }
        }

        let mut col_ptr = Vec::with_capacity(ncols + 1);
        let mut row_idx = Vec::with_capacity(valid_nnz);
        let mut values = Vec::with_capacity(valid_nnz);
        col_ptr.push(0);

        for j in 0..ncols {
            let col_entries = &mut flat[offsets[j]..offsets[j + 1]];
            col_entries.sort_unstable_by_key(|&(r, _)| r);
            let mut idx = 0usize;
            while idx < col_entries.len() {
                let r = col_entries[idx].0;
                let mut acc = NeumaierSum::new();
                while idx < col_entries.len() && col_entries[idx].0 == r {
                    acc.add(col_entries[idx].1);
                    idx += 1;
                }
                let val = acc.total();
                if val != 0.0 {
                    row_idx.push(r);
                    values.push(val);
                }
            }
            col_ptr.push(row_idx.len());
        }

        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Number of stored nonzero entries.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Matrix infinity norm $\max_i \sum_j |A_{ij}|$.
    #[must_use]
    pub fn infinity_norm(&self) -> f64 {
        let mut row_sums = vec![0.0f64; self.nrows];
        for j in 0..self.ncols {
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                row_sums[self.row_idx[p]] += self.values[p].abs();
            }
        }
        row_sums.into_iter().fold(0.0f64, f64::max)
    }

    /// Converts this CSC matrix into CSR format with sorted column indices per row.
    pub fn to_csr(&self) -> Result<CsrMatrix> {
        let mut row_counts = vec![0usize; self.nrows];
        for &r in &self.row_idx {
            if r >= self.nrows {
                return Err(DcopfError::IndexOutOfBounds {
                    entity: "row",
                    index: r,
                    len: self.nrows,
                });
            }
            row_counts[r] += 1;
        }
        let mut row_ptr = vec![0usize; self.nrows + 1];
        for i in 0..self.nrows {
            row_ptr[i + 1] = row_ptr[i] + row_counts[i];
        }
        let mut next = row_ptr[..self.nrows].to_vec();
        let mut col_idx = vec![0usize; self.values.len()];
        let mut values = vec![0.0; self.values.len()];

        for j in 0..self.ncols {
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                let r = self.row_idx[p];
                let dst = next[r];
                col_idx[dst] = j;
                values[dst] = self.values[p];
                next[r] += 1;
            }
        }

        Ok(CsrMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Computes sparse matrix-vector product $y = A x$ into preallocated `out`.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "CscMatrix::matvec_into (x)",
                expected: self.ncols,
                actual: x.len(),
            });
        }
        if out.len() != self.nrows {
            return Err(DcopfError::DimensionMismatch {
                context: "CscMatrix::matvec_into (out)",
                expected: self.nrows,
                actual: out.len(),
            });
        }
        out.fill(0.0);
        for (j, &xj) in x.iter().enumerate() {
            if xj == 0.0 {
                continue;
            }
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                out[self.row_idx[p]] += self.values[p] * xj;
            }
        }
        Ok(())
    }

    /// Computes sparse matrix-vector product $y = A x$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "CscMatrix::matvec",
                expected: self.ncols,
                actual: x.len(),
            });
        }
        let mut y = vec![0.0; self.nrows];
        self.matvec_into(x, &mut y)?;
        Ok(y)
    }

    /// Computes transposed sparse matrix-vector product $y = A^T x$ into preallocated `out`.
    pub fn matvec_transpose_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.nrows {
            return Err(DcopfError::DimensionMismatch {
                context: "CscMatrix::matvec_transpose_into (x)",
                expected: self.nrows,
                actual: x.len(),
            });
        }
        if out.len() != self.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "CscMatrix::matvec_transpose_into (out)",
                expected: self.ncols,
                actual: out.len(),
            });
        }
        for (j, yj) in out.iter_mut().enumerate() {
            let start = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            let vals = &self.values[start..end];
            let rows = &self.row_idx[start..end];
            let mut a0 = 0.0f64;
            let mut a1 = 0.0f64;
            let mut a2 = 0.0f64;
            let mut a3 = 0.0f64;
            let mut vc = vals.chunks_exact(4);
            let mut rc = rows.chunks_exact(4);
            for (v, r) in (&mut vc).zip(&mut rc) {
                a0 += v[0] * x[r[0]];
                a1 += v[1] * x[r[1]];
                a2 += v[2] * x[r[2]];
                a3 += v[3] * x[r[3]];
            }
            let mut tail = 0.0f64;
            for (&v, &r) in vc.remainder().iter().zip(rc.remainder().iter()) {
                tail += v * x[r];
            }
            *yj = ((a0 + a1) + (a2 + a3)) + tail;
        }
        Ok(())
    }

    /// Computes transposed sparse matrix-vector product $y = A^T x$.
    pub fn matvec_transpose(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.nrows {
            return Err(DcopfError::DimensionMismatch {
                context: "CscMatrix::matvec_transpose",
                expected: self.nrows,
                actual: x.len(),
            });
        }
        let mut y = vec![0.0; self.ncols];
        self.matvec_transpose_into(x, &mut y)?;
        Ok(y)
    }

    /// Computes symmetric sparse matrix-vector product $y = M x$ into preallocated `out` when
    /// `self` stores only the upper triangle ($i \le j$) of symmetric square matrix $M$.
    pub fn matvec_symmetric_upper_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if self.nrows != self.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "CscMatrix::matvec_symmetric_upper_into (square)",
                expected: self.nrows,
                actual: self.ncols,
            });
        }
        if x.len() != self.ncols || out.len() != self.nrows {
            return Err(DcopfError::DimensionMismatch {
                context: "CscMatrix::matvec_symmetric_upper_into",
                expected: self.ncols,
                actual: if x.len() != self.ncols {
                    x.len()
                } else {
                    out.len()
                },
            });
        }
        out.fill(0.0);
        for j in 0..self.ncols {
            let xj = x[j];
            let mut diag_acc = 0.0f64;
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[p];
                let v = self.values[p];
                out[i] += v * xj;
                if i != j {
                    diag_acc += v * x[i];
                }
            }
            out[j] += diag_acc;
        }
        Ok(())
    }

    /// Computes symmetric sparse matrix-vector product $y = M x$ when `self` stores
    /// only the upper triangle ($i \le j$) of symmetric square matrix $M$.
    pub fn matvec_symmetric_upper(&self, x: &[f64]) -> Result<Vec<f64>> {
        if self.nrows != self.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "CscMatrix::matvec_symmetric_upper (square)",
                expected: self.nrows,
                actual: self.ncols,
            });
        }
        if x.len() != self.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "CscMatrix::matvec_symmetric_upper",
                expected: self.ncols,
                actual: x.len(),
            });
        }
        let mut out = vec![0.0; self.nrows];
        self.matvec_symmetric_upper_into(x, &mut out)?;
        Ok(out)
    }
}

/// Fill-reducing permutation strategy for sparse direct factorizations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderingMethod {
    /// Natural (identity) ordering.
    Natural,
    /// Minimum Degree / Approximate Minimum Degree (AMD) symmetric ordering.
    MinimumDegree,
}

/// Bijective permutation vector $p$ and its inverse $p^{-1}$.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Permutation {
    /// Forward map: new index `k` corresponds to original index `perm[k]`.
    pub perm: Vec<usize>,
    /// Inverse map: original index `i` maps to new index `inv_perm[i]`.
    pub inv_perm: Vec<usize>,
}

impl Permutation {
    /// Constructs the identity permutation of length `n`.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        let idx: Vec<usize> = (0..n).collect();
        Self {
            perm: idx.clone(),
            inv_perm: idx,
        }
    }

    /// Constructs a validated [`Permutation`] from forward vector `perm`.
    pub fn from_perm(perm: Vec<usize>) -> Result<Self> {
        let n = perm.len();
        let mut inv_perm = vec![usize::MAX; n];
        for (new_i, &orig_i) in perm.iter().enumerate() {
            if orig_i >= n {
                return Err(DcopfError::IndexOutOfBounds {
                    entity: "permutation",
                    index: orig_i,
                    len: n,
                });
            }
            if inv_perm[orig_i] != usize::MAX {
                return Err(DcopfError::DuplicateId {
                    entity: "permutation",
                    id: orig_i,
                });
            }
            inv_perm[orig_i] = new_i;
        }
        Ok(Self { perm, inv_perm })
    }

    /// Computes a fill-reducing ordering for a symmetric sparse matrix.
    pub fn compute_symmetric(matrix: &CscMatrix, method: OrderingMethod) -> Result<Self> {
        if matrix.nrows != matrix.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "Permutation::compute_symmetric",
                expected: matrix.nrows,
                actual: matrix.ncols,
            });
        }
        let n = matrix.nrows;
        if n <= 2 || method == OrderingMethod::Natural {
            return Ok(Self::identity(n));
        }

        // Build symmetrized adjacency list excluding self-loops.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for j in 0..n {
            for p in matrix.col_ptr[j]..matrix.col_ptr[j + 1] {
                let i = matrix.row_idx[p];
                if i != j {
                    adj[i].push(j);
                    adj[j].push(i);
                }
            }
        }
        for neighbors in &mut adj {
            neighbors.sort_unstable();
            neighbors.dedup();
        }

        let mut eliminated = vec![false; n];
        let mut degree: Vec<usize> = adj.iter().map(Vec::len).collect();
        let mut perm = Vec::with_capacity(n);

        // Exact Minimum Degree elimination on sparse graph (deterministic lowest-index tie-break).
        let mut scratch = Vec::new();
        for _step in 0..n {
            let mut best_v = 0usize;
            let mut best_deg = usize::MAX;
            for v in 0..n {
                if !eliminated[v] && degree[v] < best_deg {
                    best_deg = degree[v];
                    best_v = v;
                    if best_deg == 0 {
                        break;
                    }
                }
            }

            eliminated[best_v] = true;
            perm.push(best_v);

            // Gather live neighbors of best_v.
            let live_nbrs: Vec<usize> = adj[best_v]
                .iter()
                .copied()
                .filter(|&u| !eliminated[u])
                .collect();
            adj[best_v].clear();
            degree[best_v] = 0;

            // Connect all pairs of live neighbors into a clique (sorted Vec merge).
            for &u in &live_nbrs {
                scratch.clear();
                let cur = &adj[u];
                let mut i = 0usize;
                let mut j = 0usize;
                while i < cur.len() || j < live_nbrs.len() {
                    let next = match (cur.get(i), live_nbrs.get(j)) {
                        (Some(&a), Some(&b)) => {
                            if a < b {
                                i += 1;
                                a
                            } else if b < a {
                                j += 1;
                                b
                            } else {
                                i += 1;
                                j += 1;
                                a
                            }
                        }
                        (Some(&a), None) => {
                            i += 1;
                            a
                        }
                        (None, Some(&b)) => {
                            j += 1;
                            b
                        }
                        (None, None) => break,
                    };
                    if next != u && !eliminated[next] {
                        scratch.push(next);
                    }
                }
                adj[u].clear();
                adj[u].extend_from_slice(&scratch);
                degree[u] = adj[u].len();
            }
        }

        Self::from_perm(perm)
    }
}

/// Diagnostic telemetry returned by sparse factorization and solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearSolverStats {
    /// Matrix dimension $n$.
    pub dimension: usize,
    /// Nonzeros in the input matrix.
    pub input_nnz: usize,
    /// Nonzeros in triangular factor(s) ($L$ or $L + U$).
    pub factor_nnz: usize,
    /// Smallest absolute pivot encountered during factorization.
    pub min_pivot_abs: f64,
    /// Largest absolute pivot encountered during factorization.
    pub max_pivot_abs: f64,
    /// Relative backward residual $\|A x - b\|_\infty / (\|A\|_\infty \|x\|_\infty + \|b\|_\infty)$
    /// after iterative refinement (0.0 when only factored).
    pub relative_residual: f64,
}

/// Extracts the upper triangle of $\bar{A} = P A P^T$ into a caller-reused CSC buffer
/// using flat two-pass counting sort (zero inner-loop allocations).
pub(crate) fn build_permuted_upper_csc_into(
    matrix: &CscMatrix,
    ordering: &Permutation,
    ws: &mut SparseCholeskyWorkspace,
) -> Result<()> {
    let n = matrix.nrows;
    ws.perm_counts.resize(n, 0);
    ws.perm_counts.fill(0);
    for orig_j in 0..n {
        let pj = ordering.inv_perm[orig_j];
        for p in matrix.col_ptr[orig_j]..matrix.col_ptr[orig_j + 1] {
            let val = matrix.values[p];
            if !val.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "SparseCholesky::build_permuted_upper_csc",
                    value: val,
                });
            }
            let pi = ordering.inv_perm[matrix.row_idx[p]];
            let c = pi.max(pj);
            ws.perm_counts[c] += 1;
        }
    }

    ws.perm_offsets.resize(n + 1, 0);
    ws.perm_offsets[0] = 0;
    for c in 0..n {
        ws.perm_offsets[c + 1] = ws.perm_offsets[c] + ws.perm_counts[c];
    }
    let total_raw = ws.perm_offsets[n];
    ws.perm_cursor.resize(n, 0);
    ws.perm_cursor.copy_from_slice(&ws.perm_offsets[..n]);
    ws.perm_flat.resize(total_raw, (0, 0.0));

    for orig_j in 0..n {
        let pj = ordering.inv_perm[orig_j];
        for p in matrix.col_ptr[orig_j]..matrix.col_ptr[orig_j + 1] {
            let pi = ordering.inv_perm[matrix.row_idx[p]];
            let (r, c) = if pi <= pj { (pi, pj) } else { (pj, pi) };
            let dst = ws.perm_cursor[c];
            ws.perm_flat[dst] = (r, matrix.values[p]);
            ws.perm_cursor[c] = dst + 1;
        }
    }

    ws.a_upper.nrows = n;
    ws.a_upper.ncols = n;
    ws.a_upper.col_ptr.clear();
    ws.a_upper.row_idx.clear();
    ws.a_upper.values.clear();
    ws.a_upper.col_ptr.push(0);

    for c in 0..n {
        let bucket = &mut ws.perm_flat[ws.perm_offsets[c]..ws.perm_offsets[c + 1]];
        bucket.sort_unstable_by_key(|&(r, _)| r);
        let mut idx = 0usize;
        while idx < bucket.len() {
            let r = bucket[idx].0;
            let mut sum = 0.0;
            let mut count = 0usize;
            while idx < bucket.len() && bucket[idx].0 == r {
                sum += bucket[idx].1;
                count += 1;
                idx += 1;
            }
            let val = if r < c && count == 2 { 0.5 * sum } else { sum };
            if val != 0.0 || r == c {
                ws.a_upper.row_idx.push(r);
                ws.a_upper.values.push(val);
            }
        }
        ws.a_upper.col_ptr.push(ws.a_upper.row_idx.len());
    }
    Ok(())
}

/// Extracts the upper triangle of $\bar{A} = P A P^T$ in CSC format with sorted row indices
/// using flat two-pass counting sort (zero `Vec<Vec<...>>` allocations).
pub(crate) fn build_permuted_upper_csc(
    matrix: &CscMatrix,
    ordering: &Permutation,
) -> Result<CscMatrix> {
    let mut ws = SparseCholeskyWorkspace::new(matrix.nrows);
    build_permuted_upper_csc_into(matrix, ordering, &mut ws)?;
    Ok(ws.a_upper)
}

/// Reusable workspace buffers for zero-allocation sparse $L D L^T$ refactorization and solves.
#[derive(Debug, Clone)]
pub(crate) struct SparseCholeskyWorkspace {
    pub y: Vec<f64>,
    pub flag: Vec<usize>,
    pub pattern: Vec<usize>,
    pub l_next: Vec<usize>,
    pub solve_work: Vec<f64>,
    pub ax: Vec<f64>,
    pub r: Vec<f64>,
    pub dx: Vec<f64>,
    pub x_new: Vec<f64>,
    pub row_sums: Vec<f64>,
    pub perm_counts: Vec<usize>,
    pub perm_offsets: Vec<usize>,
    pub perm_cursor: Vec<usize>,
    pub perm_flat: Vec<(usize, f64)>,
    pub a_upper: CscMatrix,
    pub sym_parent: Vec<Option<usize>>,
    pub sym_l_nz: Vec<usize>,
}

impl SparseCholeskyWorkspace {
    pub fn new(n: usize) -> Self {
        Self {
            y: vec![0.0; n],
            flag: vec![usize::MAX; n],
            pattern: vec![0usize; n],
            l_next: vec![0usize; n],
            solve_work: vec![0.0; n],
            ax: vec![0.0; n],
            r: vec![0.0; n],
            dx: vec![0.0; n],
            x_new: vec![0.0; n],
            row_sums: vec![0.0; n],
            perm_counts: vec![0usize; n],
            perm_offsets: vec![0usize; n + 1],
            perm_cursor: vec![0usize; n],
            perm_flat: Vec::new(),
            a_upper: CscMatrix {
                nrows: n,
                ncols: n,
                col_ptr: Vec::with_capacity(n + 1),
                row_idx: Vec::new(),
                values: Vec::new(),
            },
            sym_parent: vec![None; n],
            sym_l_nz: vec![0usize; n],
        }
    }
}

/// Computes elimination tree and column nonzero counts into caller-reused buffers.
fn ldl_symbolic_into(
    a_upper: &CscMatrix,
    parent: &mut [Option<usize>],
    l_nz: &mut [usize],
    flag: &mut [usize],
) {
    let n = a_upper.nrows;
    parent[..n].fill(None);
    l_nz[..n].fill(0);
    flag[..n].fill(usize::MAX);

    for k in 0..n {
        flag[k] = k;
        for p in a_upper.col_ptr[k]..a_upper.col_ptr[k + 1] {
            let mut i = a_upper.row_idx[p];
            if i < k {
                while flag[i] != k {
                    if parent[i].is_none() {
                        parent[i] = Some(k);
                    }
                    l_nz[i] += 1;
                    flag[i] = k;
                    match parent[i] {
                        Some(par) => i = par,
                        None => break,
                    }
                }
            }
        }
    }
}

/// Computes the elimination tree and strictly-lower column nonzero counts of $L$
/// from the upper triangle $\bar{A}$ in CSC format (Davis, 2005, Algorithm 849).
fn ldl_symbolic(a_upper: &CscMatrix) -> (Vec<Option<usize>>, Vec<usize>) {
    let n = a_upper.nrows;
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut l_nz = vec![0usize; n];
    let mut flag = vec![usize::MAX; n];

    for k in 0..n {
        flag[k] = k;
        for p in a_upper.col_ptr[k]..a_upper.col_ptr[k + 1] {
            let mut i = a_upper.row_idx[p];
            if i < k {
                while flag[i] != k {
                    if parent[i].is_none() {
                        parent[i] = Some(k);
                    }
                    l_nz[i] += 1;
                    flag[i] = k;
                    match parent[i] {
                        Some(par) => i = par,
                        None => break,
                    }
                }
            }
        }
    }

    (parent, l_nz)
}

/// Sparse symmetric $P A P^T = L D L^T$ (unit lower triangular $L$, diagonal $D$)
/// factorization supporting SPD bus-susceptance $B'$ and regularized normal equations.
#[derive(Debug, Clone)]
pub struct SparseCholesky {
    /// Matrix dimension $n$.
    pub n: usize,
    /// Symmetric fill-reducing permutation $P$.
    pub ordering: Permutation,
    /// Elimination tree parent array (`None` for root nodes).
    pub etree: Vec<Option<usize>>,
    /// Unit lower triangular factor $L$ (strictly lower part stored in CSC).
    pub l_factor: CscMatrix,
    /// Diagonal entries $D$ of length `n`.
    pub diag: Vec<f64>,
    /// Factorization telemetry.
    pub stats: LinearSolverStats,
}

impl SparseCholesky {
    /// Performs symbolic analysis and numerical $P A P^T = L D L^T$ factorization.
    ///
    /// If `require_spd` is `true`, returns [`DcopfError::NotPositiveDefinite`] on any
    /// non-positive diagonal pivot; otherwise allows symmetric indefinite pivots with
    /// magnitude above `pivot_tol`.
    pub fn factorize(
        matrix: &CscMatrix,
        ordering: OrderingMethod,
        require_spd: bool,
        pivot_tol: f64,
    ) -> Result<Self> {
        if matrix.nrows != matrix.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "SparseCholesky::factorize",
                expected: matrix.nrows,
                actual: matrix.ncols,
            });
        }
        let n = matrix.nrows;
        let perm = Permutation::compute_symmetric(matrix, ordering)?;
        if n == 0 {
            return Ok(Self {
                n: 0,
                ordering: perm,
                etree: Vec::new(),
                l_factor: CscMatrix {
                    nrows: 0,
                    ncols: 0,
                    col_ptr: vec![0],
                    row_idx: Vec::new(),
                    values: Vec::new(),
                },
                diag: Vec::new(),
                stats: LinearSolverStats {
                    dimension: 0,
                    input_nnz: 0,
                    factor_nnz: 0,
                    min_pivot_abs: 0.0,
                    max_pivot_abs: 0.0,
                    relative_residual: 0.0,
                },
            });
        }

        let a_upper = build_permuted_upper_csc(matrix, &perm)?;
        let (etree, l_nz) = ldl_symbolic(&a_upper);

        let mut l_col_ptr = vec![0usize; n + 1];
        for j in 0..n {
            l_col_ptr[j + 1] = l_col_ptr[j] + l_nz[j];
        }
        let total_l_nnz = l_col_ptr[n];

        let mut chol = Self {
            n,
            ordering: perm,
            etree,
            l_factor: CscMatrix {
                nrows: n,
                ncols: n,
                col_ptr: l_col_ptr,
                row_idx: vec![0usize; total_l_nnz],
                values: vec![0.0; total_l_nnz],
            },
            diag: vec![0.0; n],
            stats: LinearSolverStats {
                dimension: n,
                input_nnz: matrix.nnz(),
                factor_nnz: total_l_nnz + n,
                min_pivot_abs: f64::INFINITY,
                max_pivot_abs: 0.0,
                relative_residual: 0.0,
            },
        };

        chol.numeric_factorize_upper(&a_upper, matrix.nnz(), require_spd, pivot_tol)?;
        Ok(chol)
    }

    pub(crate) fn numeric_factorize_upper_with_ws(
        &mut self,
        a_upper: &CscMatrix,
        input_nnz: usize,
        require_spd: bool,
        pivot_tol: f64,
        ws: &mut SparseCholeskyWorkspace,
    ) -> Result<()> {
        let n = self.n;
        ws.y.fill(0.0);
        ws.flag.fill(usize::MAX);
        ws.l_next.copy_from_slice(&self.l_factor.col_ptr[..n]);

        // Compute scale-invariant diagonal magnitude for relative pivot guard.
        let mut max_diag_scale = 0.0f64;
        for k in 0..n {
            for p in a_upper.col_ptr[k]..a_upper.col_ptr[k + 1] {
                if a_upper.row_idx[p] == k {
                    max_diag_scale = max_diag_scale.max(a_upper.values[p].abs());
                }
            }
        }
        let scale = if max_diag_scale > 0.0 {
            max_diag_scale
        } else {
            1.0
        };
        let abs_tol = pivot_tol.max(0.0) * scale;

        let mut min_piv = f64::INFINITY;
        let mut max_piv = 0.0f64;

        for k in 0..n {
            ws.flag[k] = k;
            ws.y[k] = 0.0;
            let mut top = n;

            for p in a_upper.col_ptr[k]..a_upper.col_ptr[k + 1] {
                let i = a_upper.row_idx[p];
                if i <= k {
                    ws.y[i] += a_upper.values[p];
                    let mut len = 0usize;
                    let mut curr = i;
                    while ws.flag[curr] != k {
                        ws.pattern[len] = curr;
                        len += 1;
                        ws.flag[curr] = k;
                        match self.etree[curr] {
                            Some(par) => curr = par,
                            None => break,
                        }
                    }
                    while len > 0 {
                        len -= 1;
                        top -= 1;
                        ws.pattern[top] = ws.pattern[len];
                    }
                }
            }

            let mut d = ws.y[k];
            ws.y[k] = 0.0;

            for idx_p in top..n {
                let i = ws.pattern[idx_p];
                let yi = ws.y[i];
                ws.y[i] = 0.0;
                let col_start = self.l_factor.col_ptr[i];
                let col_end = ws.l_next[i];
                for p in col_start..col_end {
                    ws.y[self.l_factor.row_idx[p]] -= self.l_factor.values[p] * yi;
                }
                let l_ki = yi / self.diag[i];
                d -= l_ki * yi;
                let dst = ws.l_next[i];
                if dst >= self.l_factor.col_ptr[i + 1] {
                    return Err(DcopfError::NumericalFailure {
                        context:
                            "SparseCholesky::numeric_factorize_upper (symbolic pattern mismatch)",
                        residual: d,
                    });
                }
                self.l_factor.row_idx[dst] = k;
                self.l_factor.values[dst] = l_ki;
                ws.l_next[i] = dst + 1;
            }

            if !d.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "SparseCholesky::numeric_factorize_upper (pivot)",
                    value: d,
                });
            }
            if require_spd {
                if d <= 0.0 || d <= abs_tol {
                    return Err(DcopfError::NotPositiveDefinite {
                        pivot_index: k,
                        pivot_value: d,
                    });
                }
            } else if d.abs() <= abs_tol {
                return Err(DcopfError::SingularMatrix {
                    context: "SparseCholesky::numeric_factorize_upper",
                    pivot_index: k,
                    pivot_value: d.abs(),
                });
            }

            self.diag[k] = d;
            let da = d.abs();
            if da < min_piv {
                min_piv = da;
            }
            if da > max_piv {
                max_piv = da;
            }
        }

        self.stats = LinearSolverStats {
            dimension: n,
            input_nnz,
            factor_nnz: self.l_factor.nnz() + n,
            min_pivot_abs: if n == 0 { 0.0 } else { min_piv },
            max_pivot_abs: max_piv,
            relative_residual: 0.0,
        };
        Ok(())
    }

    fn numeric_factorize_upper(
        &mut self,
        a_upper: &CscMatrix,
        input_nnz: usize,
        require_spd: bool,
        pivot_tol: f64,
    ) -> Result<()> {
        let mut ws = SparseCholeskyWorkspace::new(self.n);
        self.numeric_factorize_upper_with_ws(a_upper, input_nnz, require_spd, pivot_tol, &mut ws)
    }

    /// Zero-allocation numeric refactorization using caller-reused [`SparseCholeskyWorkspace`].
    pub(crate) fn refactorize_numeric_with_ws(
        &mut self,
        matrix: &CscMatrix,
        require_spd: bool,
        pivot_tol: f64,
        ws: &mut SparseCholeskyWorkspace,
    ) -> Result<()> {
        if matrix.nrows != self.n || matrix.ncols != self.n {
            return Err(DcopfError::DimensionMismatch {
                context: "SparseCholesky::refactorize_numeric",
                expected: self.n,
                actual: matrix.nrows,
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        build_permuted_upper_csc_into(matrix, &self.ordering, ws)?;
        ldl_symbolic_into(
            &ws.a_upper,
            &mut ws.sym_parent,
            &mut ws.sym_l_nz,
            &mut ws.flag,
        );
        let needs_rebuild = ws.sym_parent != self.etree
            || (0..self.n).any(|j| {
                ws.sym_l_nz[j] != (self.l_factor.col_ptr[j + 1] - self.l_factor.col_ptr[j])
            });
        if needs_rebuild {
            let mut l_col_ptr = vec![0usize; self.n + 1];
            for j in 0..self.n {
                l_col_ptr[j + 1] = l_col_ptr[j] + ws.sym_l_nz[j];
            }
            let total = l_col_ptr[self.n];
            self.etree.copy_from_slice(&ws.sym_parent);
            self.l_factor = CscMatrix {
                nrows: self.n,
                ncols: self.n,
                col_ptr: l_col_ptr,
                row_idx: vec![0usize; total],
                values: vec![0.0; total],
            };
        }
        let a_upper = std::mem::replace(
            &mut ws.a_upper,
            CscMatrix {
                nrows: 0,
                ncols: 0,
                col_ptr: Vec::new(),
                row_idx: Vec::new(),
                values: Vec::new(),
            },
        );
        let res = self.numeric_factorize_upper_with_ws(
            &a_upper,
            matrix.nnz(),
            require_spd,
            pivot_tol,
            ws,
        );
        ws.a_upper = a_upper;
        res
    }

    /// Re-factors numerically using the cached symbolic pattern and ordering (e.g., for
    /// repeated interior-point iterations on $A \Theta A^T + \delta I$).
    pub fn refactorize_numeric(
        &mut self,
        matrix: &CscMatrix,
        require_spd: bool,
        pivot_tol: f64,
    ) -> Result<()> {
        let mut ws = SparseCholeskyWorkspace::new(self.n);
        self.refactorize_numeric_with_ws(matrix, require_spd, pivot_tol, &mut ws)
    }

    /// Solves $A x = b$ into caller-provided `out` using scratch buffer `work` (zero heap allocation).
    pub fn solve_into(&self, rhs: &[f64], work: &mut [f64], out: &mut [f64]) -> Result<()> {
        let n = self.n;
        if rhs.len() != n || work.len() < n || out.len() != n {
            return Err(DcopfError::DimensionMismatch {
                context: "SparseCholesky::solve_into",
                expected: n,
                actual: if rhs.len() != n {
                    rhs.len()
                } else if out.len() != n {
                    out.len()
                } else {
                    work.len()
                },
            });
        }
        if n == 0 {
            return Ok(());
        }
        for &v in rhs {
            if !v.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "SparseCholesky::solve_into (rhs)",
                    value: v,
                });
            }
        }

        let x = &mut work[..n];
        for k in 0..n {
            x[k] = rhs[self.ordering.perm[k]];
        }

        // Forward solve L z = x
        for j in 0..n {
            let xj = x[j];
            if xj != 0.0 {
                for p in self.l_factor.col_ptr[j]..self.l_factor.col_ptr[j + 1] {
                    x[self.l_factor.row_idx[p]] -= self.l_factor.values[p] * xj;
                }
            }
        }

        // Diagonal solve D w = z
        for (xj, &dj) in x.iter_mut().zip(self.diag.iter()) {
            *xj /= dj;
        }

        // Backward solve L^T y = w (4x unrolled reduction)
        for j in (0..n).rev() {
            let start = self.l_factor.col_ptr[j];
            let end = self.l_factor.col_ptr[j + 1];
            let vals = &self.l_factor.values[start..end];
            let rows = &self.l_factor.row_idx[start..end];
            let mut a0 = 0.0f64;
            let mut a1 = 0.0f64;
            let mut a2 = 0.0f64;
            let mut a3 = 0.0f64;
            let mut vc = vals.chunks_exact(4);
            let mut rc = rows.chunks_exact(4);
            for (v, r) in (&mut vc).zip(&mut rc) {
                a0 += v[0] * x[r[0]];
                a1 += v[1] * x[r[1]];
                a2 += v[2] * x[r[2]];
                a3 += v[3] * x[r[3]];
            }
            let mut tail = 0.0f64;
            for (&v, &r) in vc.remainder().iter().zip(rc.remainder().iter()) {
                tail += v * x[r];
            }
            x[j] -= ((a0 + a1) + (a2 + a3)) + tail;
        }

        for k in 0..n {
            out[self.ordering.perm[k]] = x[k];
        }
        Ok(())
    }

    /// Solves $A x = b$ using forward/diagonal/backward substitution.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        if rhs.len() != self.n {
            return Err(DcopfError::DimensionMismatch {
                context: "SparseCholesky::solve",
                expected: self.n,
                actual: rhs.len(),
            });
        }
        if self.n == 0 {
            return Ok(Vec::new());
        }
        let mut work = vec![0.0; self.n];
        let mut out = vec![0.0; self.n];
        self.solve_into(rhs, &mut work, &mut out)?;
        Ok(out)
    }

    /// Solves $A x = b$ into `out` using reusable `SparseCholeskyWorkspace` (zero heap allocation).
    pub(crate) fn solve_refined_into(
        &self,
        original: &CscMatrix,
        rhs: &[f64],
        max_refinements: usize,
        a_norm: f64,
        ws: &mut SparseCholeskyWorkspace,
        out: &mut [f64],
    ) -> Result<f64> {
        self.solve_into(rhs, &mut ws.solve_work, out)?;
        if self.n == 0 {
            return Ok(0.0);
        }
        let n = self.n;
        let b_norm = rhs.iter().map(|v| v.abs()).fold(0.0f64, f64::max);

        original.matvec_into(out, &mut ws.ax[..n])?;
        let mut r_inf = 0.0f64;
        let mut x_inf = 0.0f64;
        for i in 0..n {
            ws.r[i] = rhs[i] - ws.ax[i];
            r_inf = r_inf.max(ws.r[i].abs());
            x_inf = x_inf.max(out[i].abs());
        }
        let mut rel_res = r_inf / (a_norm * x_inf + b_norm).max(1.0);

        for _ in 0..max_refinements {
            if r_inf == 0.0 || rel_res <= 1e-15 {
                break;
            }
            self.solve_into(&ws.r[..n], &mut ws.solve_work, &mut ws.dx[..n])?;
            for (x_new_i, (&out_i, &dx_i)) in ws.x_new[..n]
                .iter_mut()
                .zip(out[..n].iter().zip(ws.dx[..n].iter()))
            {
                *x_new_i = out_i + dx_i;
            }
            original.matvec_into(&ws.x_new[..n], &mut ws.ax[..n])?;
            let mut r_new_inf = 0.0f64;
            let mut x_new_inf = 0.0f64;
            for ((sw_i, (&rhs_i, &ax_i)), &xn_i) in ws.solve_work[..n]
                .iter_mut()
                .zip(rhs[..n].iter().zip(ws.ax[..n].iter()))
                .zip(ws.x_new[..n].iter())
            {
                let ri = rhs_i - ax_i;
                *sw_i = ri; // stash candidate residual temporarily
                r_new_inf = r_new_inf.max(ri.abs());
                x_new_inf = x_new_inf.max(xn_i.abs());
            }
            if r_new_inf < r_inf {
                out.copy_from_slice(&ws.x_new[..n]);
                ws.r[..n].copy_from_slice(&ws.solve_work[..n]);
                r_inf = r_new_inf;
                rel_res = r_new_inf / (a_norm * x_new_inf + b_norm).max(1.0);
            } else {
                break;
            }
        }
        Ok(rel_res)
    }

    /// Solves $M x = b$ into `out` using reusable workspace when `upper_tri` stores only upper triangle.
    pub(crate) fn solve_refined_symmetric_upper_into(
        &self,
        upper_tri: &CscMatrix,
        rhs: &[f64],
        max_refinements: usize,
        ws: &mut SparseCholeskyWorkspace,
        out: &mut [f64],
    ) -> Result<f64> {
        self.solve_into(rhs, &mut ws.solve_work, out)?;
        if self.n == 0 {
            return Ok(0.0);
        }
        let n = self.n;
        ws.row_sums[..n].fill(0.0);
        for j in 0..n {
            for p in upper_tri.col_ptr[j]..upper_tri.col_ptr[j + 1] {
                let i = upper_tri.row_idx[p];
                let av = upper_tri.values[p].abs();
                ws.row_sums[i] += av;
                if i != j {
                    ws.row_sums[j] += av;
                }
            }
        }
        let a_norm = ws.row_sums[..n].iter().copied().fold(0.0f64, f64::max);
        let b_norm = rhs.iter().map(|v| v.abs()).fold(0.0f64, f64::max);

        upper_tri.matvec_symmetric_upper_into(out, &mut ws.ax[..n])?;
        let mut r_inf = 0.0f64;
        let mut x_inf = 0.0f64;
        for i in 0..n {
            ws.r[i] = rhs[i] - ws.ax[i];
            r_inf = r_inf.max(ws.r[i].abs());
            x_inf = x_inf.max(out[i].abs());
        }
        let mut rel_res = r_inf / (a_norm * x_inf + b_norm).max(1.0);

        for _ in 0..max_refinements {
            if r_inf == 0.0 || rel_res <= 1e-15 {
                break;
            }
            self.solve_into(&ws.r[..n], &mut ws.solve_work, &mut ws.dx[..n])?;
            for (x_new_i, (&out_i, &dx_i)) in ws.x_new[..n]
                .iter_mut()
                .zip(out[..n].iter().zip(ws.dx[..n].iter()))
            {
                *x_new_i = out_i + dx_i;
            }
            upper_tri.matvec_symmetric_upper_into(&ws.x_new[..n], &mut ws.ax[..n])?;
            let mut r_new_inf = 0.0f64;
            let mut x_new_inf = 0.0f64;
            for ((sw_i, (&rhs_i, &ax_i)), &xn_i) in ws.solve_work[..n]
                .iter_mut()
                .zip(rhs[..n].iter().zip(ws.ax[..n].iter()))
                .zip(ws.x_new[..n].iter())
            {
                let ri = rhs_i - ax_i;
                *sw_i = ri;
                r_new_inf = r_new_inf.max(ri.abs());
                x_new_inf = x_new_inf.max(xn_i.abs());
            }
            if r_new_inf < r_inf {
                out.copy_from_slice(&ws.x_new[..n]);
                ws.r[..n].copy_from_slice(&ws.solve_work[..n]);
                r_inf = r_new_inf;
                rel_res = r_new_inf / (a_norm * x_new_inf + b_norm).max(1.0);
            } else {
                break;
            }
        }
        Ok(rel_res)
    }

    /// Solves $A x = b$ with up to `max_refinements` steps of iterative refinement.
    pub fn solve_refined(
        &self,
        original: &CscMatrix,
        rhs: &[f64],
        max_refinements: usize,
    ) -> Result<(Vec<f64>, f64)> {
        if self.n == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let mut ws = SparseCholeskyWorkspace::new(self.n);
        let mut out = vec![0.0; self.n];
        let a_norm = original.infinity_norm();
        let rel_res =
            self.solve_refined_into(original, rhs, max_refinements, a_norm, &mut ws, &mut out)?;
        Ok((out, rel_res))
    }

    /// Solves $M x = b$ with up to `max_refinements` steps of iterative refinement
    /// when `upper_tri` stores only the upper triangle ($i \le j$) of symmetric $M$.
    pub fn solve_refined_symmetric_upper(
        &self,
        upper_tri: &CscMatrix,
        rhs: &[f64],
        max_refinements: usize,
    ) -> Result<(Vec<f64>, f64)> {
        if self.n == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let mut ws = SparseCholeskyWorkspace::new(self.n);
        let mut out = vec![0.0; self.n];
        let rel_res = self.solve_refined_symmetric_upper_into(
            upper_tri,
            rhs,
            max_refinements,
            &mut ws,
            &mut out,
        )?;
        Ok((out, rel_res))
    }
}

/// Sparse left-looking Gilbert-Peierls $P_r A P_c = L U$ factorization with partial
/// threshold pivoting for general nonsingular matrices and Revised Simplex bases.
#[derive(Debug, Clone)]
pub struct SparseLu {
    /// Matrix dimension $n$.
    pub n: usize,
    /// Row permutation $P_r$ induced by partial pivoting.
    pub row_perm: Permutation,
    /// Column permutation $P_c$.
    pub col_perm: Permutation,
    /// Unit lower triangular factor $L$ in CSC format (strictly lower entries).
    pub l_factor: CscMatrix,
    /// Upper triangular factor $U$ in CSC format (including diagonal as last entry per column).
    pub u_factor: CscMatrix,
    /// Factorization telemetry.
    pub stats: LinearSolverStats,
}

impl SparseLu {
    /// Factors a square nonsingular CSC matrix with partial threshold pivoting (`pivot_tol` in `(0, 1]`).
    pub fn factorize(matrix: &CscMatrix, pivot_tol: f64) -> Result<Self> {
        if matrix.nrows != matrix.ncols {
            return Err(DcopfError::DimensionMismatch {
                context: "SparseLu::factorize",
                expected: matrix.nrows,
                actual: matrix.ncols,
            });
        }
        let n = matrix.nrows;
        let tau = pivot_tol.clamp(1e-6, 1.0);
        if n == 0 {
            let id = Permutation::identity(0);
            let empty = CscMatrix {
                nrows: 0,
                ncols: 0,
                col_ptr: vec![0],
                row_idx: Vec::new(),
                values: Vec::new(),
            };
            return Ok(Self {
                n: 0,
                row_perm: id.clone(),
                col_perm: id,
                l_factor: empty.clone(),
                u_factor: empty,
                stats: LinearSolverStats {
                    dimension: 0,
                    input_nnz: 0,
                    factor_nnz: 0,
                    min_pivot_abs: 0.0,
                    max_pivot_abs: 0.0,
                    relative_residual: 0.0,
                },
            });
        }

        // Order columns by ascending column nnz (simple fill-reducing heuristic for LP bases).
        let mut col_order: Vec<usize> = (0..n).collect();
        col_order.sort_by_key(|&j| (matrix.col_ptr[j + 1] - matrix.col_ptr[j], j));
        let col_perm = Permutation::from_perm(col_order)?;

        let norm_inf = matrix.infinity_norm();
        let scale = if norm_inf > 0.0 { norm_inf } else { 1.0 };
        let sing_tol = 1e-14 * scale;

        // Flat arena storage for L (original row coordinates during factorization) and U (final CSC).
        let est_nnz = matrix.nnz().max(n) * 2;
        let mut l_arena: Vec<(usize, f64)> = Vec::with_capacity(est_nnz);
        let mut l_ranges: Vec<(usize, usize)> = vec![(0, 0); n];

        let mut u_col_ptr = Vec::with_capacity(n + 1);
        let mut u_row_idx = Vec::with_capacity(est_nnz);
        let mut u_values = Vec::with_capacity(est_nnz);
        u_col_ptr.push(0);
        let mut u_col_scratch: Vec<(usize, f64)> = Vec::with_capacity(n);

        // pinv[orig_row] = Some(piv_step) once pivoted, None while unpivoted.
        let mut pinv: Vec<Option<usize>> = vec![None; n];
        let mut row_order = vec![0usize; n];

        // Reusable sparse solve work arrays.
        let mut x = vec![0.0; n];
        let mut touched_mark = vec![usize::MAX; n];
        let mut dfs_mark = vec![usize::MAX; n];
        let mut touched_rows: Vec<usize> = Vec::with_capacity(n);
        let mut reach_stack: Vec<usize> = Vec::with_capacity(n);
        let mut dfs_stack: Vec<(usize, usize)> = Vec::with_capacity(n);

        let mut min_piv = f64::INFINITY;
        let mut max_piv = 0.0f64;

        for k in 0..n {
            let orig_col = col_perm.perm[k];
            touched_rows.clear();
            reach_stack.clear();

            // 1. Scatter column k of A into dense workspace x and run iterative DFS reachability
            //    over already-factored columns of L.
            for p in matrix.col_ptr[orig_col]..matrix.col_ptr[orig_col + 1] {
                let orig_r = matrix.row_idx[p];
                let val = matrix.values[p];
                if !val.is_finite() {
                    return Err(DcopfError::NonFiniteValue {
                        context: "SparseLu::factorize",
                        value: val,
                    });
                }
                if touched_mark[orig_r] != k {
                    touched_mark[orig_r] = k;
                    touched_rows.push(orig_r);
                }
                x[orig_r] += val;

                if let Some(j) = pinv[orig_r] {
                    if dfs_mark[j] != k {
                        dfs_mark[j] = k;
                        dfs_stack.push((j, 0));
                        while let Some((node, edge_idx)) = dfs_stack.pop() {
                            let (ls, le) = l_ranges[node];
                            let col_len = le - ls;
                            if edge_idx < col_len {
                                dfs_stack.push((node, edge_idx + 1));
                                let child_orig_r = l_arena[ls + edge_idx].0;
                                if let Some(child_col) = pinv[child_orig_r] {
                                    if dfs_mark[child_col] != k {
                                        dfs_mark[child_col] = k;
                                        dfs_stack.push((child_col, 0));
                                    }
                                }
                            } else {
                                reach_stack.push(node);
                            }
                        }
                    }
                }
            }

            // 2. Sparse triangular solve L_{:, 0..k} * x = A_{:, orig_col} in topological order.
            for &j in reach_stack.iter().rev() {
                let piv_orig_r = row_order[j];
                let xj = x[piv_orig_r];
                if xj == 0.0 {
                    continue;
                }
                let (ls, le) = l_ranges[j];
                for &(orig_r, l_val) in &l_arena[ls..le] {
                    if touched_mark[orig_r] != k {
                        touched_mark[orig_r] = k;
                        touched_rows.push(orig_r);
                    }
                    x[orig_r] -= l_val * xj;
                }
            }

            // 3. Partial threshold pivoting across unpivoted touched rows (guarding non-finite growth).
            let mut max_abs = 0.0f64;
            let mut best_row: Option<usize> = None;
            for &orig_r in &touched_rows {
                let xv = x[orig_r];
                if !xv.is_finite() {
                    return Err(DcopfError::NonFiniteValue {
                        context: "SparseLu::factorize (elimination)",
                        value: xv,
                    });
                }
                if pinv[orig_r].is_none() {
                    let a = xv.abs();
                    if a > max_abs {
                        max_abs = a;
                        best_row = Some(orig_r);
                    }
                }
            }

            if max_abs <= sing_tol || best_row.is_none() {
                return Err(DcopfError::SingularMatrix {
                    context: "SparseLu::factorize",
                    pivot_index: k,
                    pivot_value: max_abs,
                });
            }

            // Prefer diagonal row orig_col if unpivoted and satisfies threshold criterion.
            let piv_row = if pinv[orig_col].is_none() && x[orig_col].abs() >= tau * max_abs {
                orig_col
            } else {
                best_row.unwrap_or(orig_col)
            };

            let u_diag = x[piv_row];
            let u_abs = u_diag.abs();
            if u_abs < min_piv {
                min_piv = u_abs;
            }
            if u_abs > max_piv {
                max_piv = u_abs;
            }

            pinv[piv_row] = Some(k);
            row_order[k] = piv_row;

            // 4. Separate upper entries U_{0..k, k} and lower entries L_{k+1..n, k} into flat arenas.
            u_col_scratch.clear();
            let l_start = l_arena.len();
            for &orig_r in &touched_rows {
                let val = x[orig_r];
                x[orig_r] = 0.0;
                if val == 0.0 {
                    continue;
                }
                match pinv[orig_r] {
                    Some(j) if j < k => u_col_scratch.push((j, val)),
                    Some(j) if j == k => {} // diagonal pushed explicitly at end
                    _ => {
                        let l_val = val / u_diag;
                        if l_val != 0.0 {
                            l_arena.push((orig_r, l_val));
                        }
                    }
                }
            }
            l_ranges[k] = (l_start, l_arena.len());
            u_col_scratch.sort_unstable_by_key(|&(j, _)| j);
            for &(r, v) in &u_col_scratch {
                u_row_idx.push(r);
                u_values.push(v);
            }
            u_row_idx.push(k);
            u_values.push(u_diag);
            u_col_ptr.push(u_row_idx.len());
        }

        let row_perm = Permutation::from_perm(row_order)?;

        // Remap L from original row indices to permuted row indices (strictly lower triangular).
        let mut l_col_ptr = Vec::with_capacity(n + 1);
        let mut l_row_idx = Vec::with_capacity(l_arena.len());
        let mut l_values = Vec::with_capacity(l_arena.len());
        l_col_ptr.push(0);
        for &(ls, le) in &l_ranges {
            let slice = &mut l_arena[ls..le];
            for (orig_r, _) in slice.iter_mut() {
                *orig_r = row_perm.inv_perm[*orig_r];
            }
            slice.sort_unstable_by_key(|&(r, _)| r);
            for &(r, v) in slice.iter() {
                l_row_idx.push(r);
                l_values.push(v);
            }
            l_col_ptr.push(l_row_idx.len());
        }

        let factor_nnz = l_values.len() + u_values.len();
        Ok(Self {
            n,
            row_perm,
            col_perm,
            l_factor: CscMatrix {
                nrows: n,
                ncols: n,
                col_ptr: l_col_ptr,
                row_idx: l_row_idx,
                values: l_values,
            },
            u_factor: CscMatrix {
                nrows: n,
                ncols: n,
                col_ptr: u_col_ptr,
                row_idx: u_row_idx,
                values: u_values,
            },
            stats: LinearSolverStats {
                dimension: n,
                input_nnz: matrix.nnz(),
                factor_nnz,
                min_pivot_abs: min_piv,
                max_pivot_abs: max_piv,
                relative_residual: 0.0,
            },
        })
    }

    /// Solves $A x = b$ into preallocated `out` using scratch `work` (zero heap allocation).
    pub fn solve_into(&self, rhs: &[f64], work: &mut [f64], out: &mut [f64]) -> Result<()> {
        let n = self.n;
        if rhs.len() != n || work.len() < n || out.len() != n {
            return Err(DcopfError::DimensionMismatch {
                context: "SparseLu::solve_into",
                expected: n,
                actual: if rhs.len() != n {
                    rhs.len()
                } else if out.len() != n {
                    out.len()
                } else {
                    work.len()
                },
            });
        }
        if n == 0 {
            return Ok(());
        }
        for &v in rhs {
            if !v.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "SparseLu::solve_into (rhs)",
                    value: v,
                });
            }
        }
        let x = &mut work[..n];
        for k in 0..n {
            x[k] = rhs[self.row_perm.perm[k]];
        }

        // Forward solve L z = y (unit diagonal)
        for j in 0..n {
            let xj = x[j];
            if xj != 0.0 {
                for p in self.l_factor.col_ptr[j]..self.l_factor.col_ptr[j + 1] {
                    x[self.l_factor.row_idx[p]] -= self.l_factor.values[p] * xj;
                }
            }
        }

        // Backward solve U w = z (diagonal is last entry of each column of U)
        for j in (0..n).rev() {
            let start = self.u_factor.col_ptr[j];
            let end = self.u_factor.col_ptr[j + 1];
            let diag = self.u_factor.values[end - 1];
            x[j] /= diag;
            let xj = x[j];
            if xj != 0.0 {
                for p in start..(end - 1) {
                    x[self.u_factor.row_idx[p]] -= self.u_factor.values[p] * xj;
                }
            }
        }

        for k in 0..n {
            out[self.col_perm.perm[k]] = x[k];
        }
        Ok(())
    }

    /// Solves $A x = b$ (FTRAN in Revised Simplex).
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        if rhs.len() != self.n {
            return Err(DcopfError::DimensionMismatch {
                context: "SparseLu::solve",
                expected: self.n,
                actual: rhs.len(),
            });
        }
        if self.n == 0 {
            return Ok(Vec::new());
        }
        let mut work = vec![0.0; self.n];
        let mut out = vec![0.0; self.n];
        self.solve_into(rhs, &mut work, &mut out)?;
        Ok(out)
    }

    /// Solves $A^T y = c$ into preallocated `out` using scratch `work` (zero heap allocation).
    pub fn solve_transpose_into(
        &self,
        rhs: &[f64],
        work: &mut [f64],
        out: &mut [f64],
    ) -> Result<()> {
        let n = self.n;
        if rhs.len() != n || work.len() < n || out.len() != n {
            return Err(DcopfError::DimensionMismatch {
                context: "SparseLu::solve_transpose_into",
                expected: n,
                actual: if rhs.len() != n {
                    rhs.len()
                } else if out.len() != n {
                    out.len()
                } else {
                    work.len()
                },
            });
        }
        if n == 0 {
            return Ok(());
        }
        for &v in rhs {
            if !v.is_finite() {
                return Err(DcopfError::NonFiniteValue {
                    context: "SparseLu::solve_transpose_into (rhs)",
                    value: v,
                });
            }
        }
        let x = &mut work[..n];
        for k in 0..n {
            x[k] = rhs[self.col_perm.perm[k]];
        }

        // Forward solve U^T z = w
        for j in 0..n {
            let start = self.u_factor.col_ptr[j];
            let end = self.u_factor.col_ptr[j + 1];
            let mut sum = x[j];
            for p in start..(end - 1) {
                sum -= self.u_factor.values[p] * x[self.u_factor.row_idx[p]];
            }
            x[j] = sum / self.u_factor.values[end - 1];
        }

        // Backward solve L^T v = z
        for j in (0..n).rev() {
            let start = self.l_factor.col_ptr[j];
            let end = self.l_factor.col_ptr[j + 1];
            let mut sum = x[j];
            for p in start..end {
                sum -= self.l_factor.values[p] * x[self.l_factor.row_idx[p]];
            }
            x[j] = sum;
        }

        for k in 0..n {
            out[self.row_perm.perm[k]] = x[k];
        }
        Ok(())
    }

    /// Solves $A^T y = c$ (BTRAN in Revised Simplex).
    pub fn solve_transpose(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        if rhs.len() != self.n {
            return Err(DcopfError::DimensionMismatch {
                context: "SparseLu::solve_transpose",
                expected: self.n,
                actual: rhs.len(),
            });
        }
        if self.n == 0 {
            return Ok(Vec::new());
        }
        let mut work = vec![0.0; self.n];
        let mut out = vec![0.0; self.n];
        self.solve_transpose_into(rhs, &mut work, &mut out)?;
        Ok(out)
    }
}

/// Neumaier improved Kahan compensated summation accumulator.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NeumaierSum {
    sum: f64,
    compensation: f64,
}

impl NeumaierSum {
    /// Initializes a zero sum.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Adds `value` with compensated rounding error tracking.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - t) + value;
        } else {
            self.compensation += (value - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated total sum.
    #[inline]
    #[must_use]
    pub fn total(&self) -> f64 {
        self.sum + self.compensation
    }
}

/// Online Welford / Pébay (2008) exact moments accumulator with exact small-sample
/// degrees-of-freedom corrections ($n-1$ variance, adjusted Fisher-Pearson $G_1$ skewness,
/// unbiased excess kurtosis $G_2$).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WelfordStats {
    count: usize,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    min: f64,
    max: f64,
}

impl WelfordStats {
    /// Creates an empty moments accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Ingests one finite observation `x`.
    pub fn push(&mut self, x: f64) -> Result<()> {
        if !x.is_finite() {
            return Err(DcopfError::NonFiniteValue {
                context: "WelfordStats::push",
                value: x,
            });
        }
        let n1 = self.count as f64;
        self.count += 1;
        let n = self.count as f64;
        let delta = x - self.mean;
        let delta_n = delta / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * n1;
        self.mean += delta_n;
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;
        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
        Ok(())
    }

    /// Number of observations ingested.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Sample mean $\bar{x}$.
    pub fn mean(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(DcopfError::InsufficientSampleSize {
                statistic: "mean",
                required: 1,
                actual: 0,
            });
        }
        Ok(self.mean)
    }

    /// Minimum observed value.
    pub fn min(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(DcopfError::InsufficientSampleSize {
                statistic: "min",
                required: 1,
                actual: 0,
            });
        }
        Ok(self.min)
    }

    /// Maximum observed value.
    pub fn max(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(DcopfError::InsufficientSampleSize {
                statistic: "max",
                required: 1,
                actual: 0,
            });
        }
        Ok(self.max)
    }

    /// Unbiased sample variance $s^2 = M_2 / (n - 1)$ with exact Bessel DOF correction.
    pub fn sample_variance(&self) -> Result<f64> {
        if self.count < 2 {
            return Err(DcopfError::InsufficientSampleSize {
                statistic: "sample_variance",
                required: 2,
                actual: self.count,
            });
        }
        Ok((self.m2 / ((self.count - 1) as f64)).max(0.0))
    }

    /// Unbiased sample standard deviation $s = \sqrt{M_2 / (n - 1)}$.
    pub fn sample_std_dev(&self) -> Result<f64> {
        Ok(self.sample_variance()?.sqrt())
    }

    /// Adjusted Fisher-Pearson standardized sample skewness $G_1$ ($n \ge 3$).
    pub fn sample_skewness(&self) -> Result<f64> {
        if self.count < 3 {
            return Err(DcopfError::InsufficientSampleSize {
                statistic: "sample_skewness",
                required: 3,
                actual: self.count,
            });
        }
        if self.m2 <= 0.0 {
            return Ok(0.0);
        }
        let n = self.count as f64;
        let g1 = (self.m3 / n) / (self.m2 / n).powf(1.5);
        Ok(((n * (n - 1.0)).sqrt() / (n - 2.0)) * g1)
    }

    /// Unbiased excess sample kurtosis $G_2$ ($n \ge 4$).
    pub fn sample_excess_kurtosis(&self) -> Result<f64> {
        if self.count < 4 {
            return Err(DcopfError::InsufficientSampleSize {
                statistic: "sample_excess_kurtosis",
                required: 4,
                actual: self.count,
            });
        }
        if self.m2 <= 0.0 {
            return Ok(0.0);
        }
        let n = self.count as f64;
        let m2_sq = self.m2 * self.m2;
        let g2 = (n * self.m4) / m2_sq - 3.0;
        Ok(((n - 1.0) / ((n - 2.0) * (n - 3.0))) * ((n + 1.0) * g2 + 6.0))
    }
}

/// Online reliability-weighted mean and unbiased weighted variance accumulator
/// (e.g., load-weighted annual nodal LMP statistics).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WeightedStats {
    count: usize,
    w_sum: NeumaierSum,
    w_sq_sum: NeumaierSum,
    mean: f64,
    m2_weighted: f64,
}

impl WeightedStats {
    /// Creates an empty weighted moments accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            w_sum: NeumaierSum::new(),
            w_sq_sum: NeumaierSum::new(),
            mean: 0.0,
            m2_weighted: 0.0,
        }
    }

    /// Pushes observation `x` with strictly positive weight `weight`.
    pub fn push(&mut self, x: f64, weight: f64) -> Result<()> {
        if !x.is_finite() || !weight.is_finite() {
            return Err(DcopfError::NonFiniteValue {
                context: "WeightedStats::push",
                value: if !x.is_finite() { x } else { weight },
            });
        }
        if weight < 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "weight",
                detail: format!("weight must be >= 0, got {weight}"),
            });
        }
        if weight == 0.0 {
            return Ok(());
        }
        self.count += 1;
        self.w_sum.add(weight);
        self.w_sq_sum.add(weight * weight);
        let new_w = self.w_sum.total();
        let delta = x - self.mean;
        self.mean += (weight / new_w) * delta;
        self.m2_weighted += weight * delta * (x - self.mean);
        Ok(())
    }

    /// Effective sample size $N_{\text{eff}} = (\sum w_t)^2 / \sum w_t^2$.
    #[must_use]
    pub fn effective_sample_size(&self) -> f64 {
        let w1 = self.w_sum.total();
        let w2 = self.w_sq_sum.total();
        if w2 <= 0.0 {
            0.0
        } else {
            (w1 * w1) / w2
        }
    }

    /// Weighted mean $\bar{x}_w = \sum w_t x_t / \sum w_t$.
    pub fn mean(&self) -> Result<f64> {
        if self.count == 0 || self.w_sum.total() <= 0.0 {
            return Err(DcopfError::InsufficientSampleSize {
                statistic: "weighted_mean",
                required: 1,
                actual: self.count,
            });
        }
        Ok(self.mean)
    }

    /// Reliability-weighted unbiased variance $s_w^2 = M_{2,w} / (W_1 - W_2 / W_1)$.
    pub fn unbiased_variance(&self) -> Result<f64> {
        let w1 = self.w_sum.total();
        let w2 = self.w_sq_sum.total();
        let denom = w1 - (w2 / w1);
        if self.count < 2 || !denom.is_finite() || denom <= 0.0 {
            return Err(DcopfError::InsufficientSampleSize {
                statistic: "weighted_variance",
                required: 2,
                actual: self.count,
            });
        }
        Ok((self.m2_weighted / denom).max(0.0))
    }
}

/// Numerically stable $\log \sum_i \exp(x_i)$ avoiding overflow and underflow.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(DcopfError::InsufficientSampleSize {
            statistic: "log_sum_exp",
            required: 1,
            actual: 0,
        });
    }
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if !v.is_finite() {
            return Err(DcopfError::NonFiniteValue {
                context: "log_sum_exp",
                value: v,
            });
        }
        if v > max_v {
            max_v = v;
        }
    }
    let mut acc = NeumaierSum::new();
    for &v in values {
        acc.add((v - max_v).exp());
    }
    Ok(max_v + acc.total().ln())
}

/// Complementary error function $\operatorname{erfc}(x)$ accurate to $\approx 10^{-15}$ (Cody, 1969).
#[allow(clippy::excessive_precision)]
#[must_use]
pub fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    if z > 27.0 {
        return if x >= 0.0 { 0.0 } else { 2.0 };
    }
    // Rational Chebyshev approximation (Cody 1969) for high-precision IEEE-754 f64.
    let res = if z <= 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e00,
            1.138_641_541_510_501_6e02,
            3.774_852_376_853_020_2e02,
            3.209_377_589_138_469_5e03,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e01,
            2.440_246_379_344_441_7e02,
            1.282_616_526_077_372_3e03,
            2.844_236_833_439_170_6e03,
        ];
        let ysq = z * z;
        let xnum = (((A[4] * ysq + A[0]) * ysq + A[1]) * ysq + A[2]) * ysq + A[3];
        let xden = (((ysq + B[0]) * ysq + B[1]) * ysq + B[2]) * ysq + B[3];
        1.0 - z * xnum / xden
    } else if z <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_700_9e-1,
            8.883_149_794_388_375_9e00,
            6.611_919_063_714_163_0e01,
            2.986_351_381_974_001_3e02,
            8.819_522_212_417_690_9e02,
            1.712_047_612_634_070_6e03,
            2.051_078_377_826_071_5e03,
            1.230_339_354_797_997_3e03,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e01,
            1.176_939_508_913_125_0e02,
            5.371_811_018_620_098_6e02,
            1.621_389_574_566_690_2e03,
            3.290_799_235_733_459_6e03,
            4.362_619_090_143_247_2e03,
            3.439_367_674_143_721_6e03,
            1.230_339_354_803_749_4e03,
        ];
        let mut xnum = C[8] * z;
        let mut xden = z;
        for i in 0..7 {
            xnum = (xnum + C[i]) * z;
            xden = (xden + D[i]) * z;
        }
        let ratio = (xnum + C[7]) / (xden + D[7]);
        let ysq = (z * 16.0).floor() / 16.0;
        let del = (z - ysq) * (z + ysq);
        (-ysq * ysq).exp() * (-del).exp() * ratio
    } else {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_227_7e-2,
            6.587_491_615_298_378_0e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822_4e00,
            1.872_952_849_923_460_5e00,
            5.279_051_029_514_284_1e-1,
            6.051_834_131_244_131_9e-2,
            2.335_204_976_268_691_9e-3,
        ];
        let ysq = 1.0 / (z * z);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let ratio = ysq * (xnum + P[4]) / (xden + Q[4]);
        let inv_sqrt_pi = 1.0 / PI.sqrt();
        let factor = (inv_sqrt_pi - ratio) / z;
        let ysq_i = (z * 16.0).floor() / 16.0;
        let del = (z - ysq_i) * (z + ysq_i);
        (-ysq_i * ysq_i).exp() * (-del).exp() * factor
    };
    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

/// Standard normal cumulative distribution function $\Phi(x)$ to $\approx 10^{-15}$ precision.
#[inline]
#[must_use]
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc_approx(-x * FRAC_1_SQRT_2)
}

/// Standard normal inverse CDF $\Phi^{-1}(p)$ for $p \in (0, 1)$ to $\approx 10^{-15}$ precision
/// (Acklam rational approximation + Halley refinement).
#[allow(clippy::excessive_precision)]
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DcopfError::InvalidParameter {
            name: "p",
            detail: format!("normal_inv_cdf requires 0 < p < 1, got {p}"),
        });
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_690e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;

    let mut x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step for full IEEE-754 precision.
    let err = normal_cdf(x) - p;
    let pdf = (-0.5 * x * x).exp() / (2.0 * PI).sqrt();
    if pdf > 0.0 {
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

/// Natural logarithm of the Gamma function $\ln \Gamma(z)$ for $z > 0$ (Lanczos approximation).
#[allow(clippy::excessive_precision)]
pub fn ln_gamma(z: f64) -> Result<f64> {
    if !z.is_finite() || z <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "z",
            detail: format!("ln_gamma requires finite z > 0, got {z}"),
        });
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z_adj = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z_adj + i as f64);
    }
    let t = z_adj + 7.5;
    Ok(0.5 * (2.0 * PI).ln() + (z_adj + 0.5) * t.ln() - t + x.ln())
}

/// Natural logarithm of the Beta function $\ln B(a, b) = \ln \Gamma(a) + \ln \Gamma(b) - \ln \Gamma(a + b)$.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "ln_beta",
            detail: format!("ln_beta requires finite a > 0, b > 0, got ({a}, {b})"),
        });
    }
    Ok(ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?)
}

/// Lower and upper regularized incomplete Gamma functions $(P(a, x), Q(a, x))$
/// satisfying $P(a, x) + Q(a, x) = 1$, computed to $\approx 10^{-14}$ precision via
/// Taylor series ($x < a + 1$) and Modified Lentz continued fraction ($x \ge a + 1$).
fn regularized_gamma_pair(a: f64, x: f64) -> Result<(f64, f64)> {
    if !a.is_finite() || a <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "a",
            detail: format!("regularized_gamma requires a > 0, got {a}"),
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "x",
            detail: format!("regularized_gamma requires x >= 0, got {x}"),
        });
    }
    if x == 0.0 {
        return Ok((0.0, 1.0));
    }

    let lg = ln_gamma(a)?;
    let log_pref = a * x.ln() - x - lg;
    let max_iter = 2_000usize.max(((25.0 * a.sqrt()) as usize).min(50_000));

    if x < a + 1.0 {
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..max_iter {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= 1e-15 * sum.abs() {
                break;
            }
        }
        let p = if sum <= 0.0 {
            0.0
        } else {
            let lp = sum.ln() + log_pref;
            if lp < -745.0 {
                0.0
            } else {
                lp.exp().clamp(0.0, 1.0)
            }
        };
        Ok((p, (1.0 - p).clamp(0.0, 1.0)))
    } else {
        const TINY: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b.max(TINY);
        let mut h = d;
        for i in 1..=max_iter {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let q = if h <= 0.0 {
            0.0
        } else {
            let lq = h.ln() + log_pref;
            if lq < -745.0 {
                0.0
            } else {
                lq.exp().clamp(0.0, 1.0)
            }
        };
        Ok(((1.0 - q).clamp(0.0, 1.0), q))
    }
}

/// Lower regularized incomplete Gamma function $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t}\,dt$.
pub fn regularized_gamma_p(a: f64, x: f64) -> Result<f64> {
    Ok(regularized_gamma_pair(a, x)?.0)
}

/// Upper regularized incomplete Gamma function $Q(a, x) = 1 - P(a, x)$.
pub fn regularized_gamma_q(a: f64, x: f64) -> Result<f64> {
    Ok(regularized_gamma_pair(a, x)?.1)
}

fn betacf_lentz(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=2_000 {
        let fm = m as f64;
        let m2 = 2.0 * fm;
        let aa_even = fm * (b - fm) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + fm) * (qab + fm) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    h
}

/// Regularized incomplete Beta function $I_x(a, b)$ for $x \in [0, 1]$ and $a, b > 0$
/// to $\approx 10^{-14}$ precision (DLMF 8.17.22 continued fraction + symmetry relation).
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "beta_params",
            detail: format!("require finite a > 0, b > 0, got ({a}, {b})"),
        });
    }
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(DcopfError::InvalidParameter {
            name: "x",
            detail: format!("regularized_incomplete_beta requires x in [0, 1], got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let log_bt = a * x.ln() + b * (1.0 - x).ln() - ln_beta(a, b)?;
    let bt = if log_bt < -740.0 { 0.0 } else { log_bt.exp() };

    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf_lentz(a, b, x) / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf_lentz(b, a, 1.0 - x) / b).clamp(0.0, 1.0))
    }
}

/// Chi-squared cumulative distribution function $F_{\chi^2}(x; \nu)$ for $\nu > 0$.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "df",
            detail: format!("chi2_cdf requires df > 0, got {df}"),
        });
    }
    if !x.is_finite() {
        return Err(DcopfError::NonFiniteValue {
            context: "chi2_cdf",
            value: x,
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p(0.5 * df, 0.5 * x)
}

/// Chi-squared upper-tail survival function ($p$-value) $1 - F_{\chi^2}(x; \nu) = Q(\nu/2, x/2)$.
pub fn chi2_sf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "df",
            detail: format!("chi2_sf requires df > 0, got {df}"),
        });
    }
    if !x.is_finite() {
        return Err(DcopfError::NonFiniteValue {
            context: "chi2_sf",
            value: x,
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    regularized_gamma_q(0.5 * df, 0.5 * x)
}

/// Chi-squared inverse CDF $F_{\chi^2}^{-1}(p; \nu)$ for $p \in (0, 1)$ to $\le 10^{-12}$ precision
/// (Wilson-Hilferty initializer + safeguarded Halley-bisection refinement).
pub fn chi2_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DcopfError::InvalidParameter {
            name: "p",
            detail: format!("chi2_inv_cdf requires 0 < p < 1, got {p}"),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "df",
            detail: format!("chi2_inv_cdf requires df > 0, got {df}"),
        });
    }

    let z = normal_inv_cdf(p)?;
    let wh_term = 1.0 - 2.0 / (9.0 * df) + z * (2.0 / (9.0 * df)).sqrt();
    let mut x = if wh_term > 0.05 {
        df * wh_term * wh_term * wh_term
    } else {
        let log_init = (p.ln() + df.ln() + ln_gamma(0.5 * df + 1.0)?) * (2.0 / df);
        if log_init < -700.0 {
            1e-300
        } else {
            log_init.exp().max(1e-300)
        }
    };

    // Bracket [lo, hi] for guaranteed monotone convergence.
    let mut lo = 0.0f64;
    let mut hi = (x * 2.0).max(df + 10.0);
    while chi2_cdf(hi, df)? < p {
        hi *= 2.0;
        if hi > 1e16 {
            break;
        }
    }
    x = x.clamp(1e-300, hi);

    let a = 0.5 * df;
    let lg_a = ln_gamma(a)?;
    for _ in 0..100 {
        let cdf = chi2_cdf(x, df)?;
        let err = cdf - p;
        if err.abs() <= 1e-14 * p.min(1.0 - p).max(1e-300) {
            break;
        }
        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        let log_pdf = (a - 1.0) * x.ln() - 0.5 * x - a * 2.0f64.ln() - lg_a;
        let pdf = if log_pdf < -740.0 { 0.0 } else { log_pdf.exp() };
        let next = if pdf > 0.0 {
            let u = err / pdf;
            let fp_over_f = (a - 1.0) / x - 0.5;
            let halley = x - u / (1.0 - 0.5 * u * fp_over_f).max(0.2);
            if halley > lo && halley < hi {
                halley
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - x).abs() <= 1e-14 * x.max(1e-300) {
            x = next;
            break;
        }
        x = next;
    }
    Ok(x)
}

/// Student-$t$ cumulative distribution function $F_t(t; \nu)$ for $\nu > 0$.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "df",
            detail: format!("student_t_cdf requires df > 0, got {df}"),
        });
    }
    if !t.is_finite() {
        return Err(DcopfError::NonFiniteValue {
            context: "student_t_cdf",
            value: t,
        });
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    let x = if t.abs() > 1e150 {
        let r = df.sqrt() / t.abs();
        (r * r) / (1.0 + r * r)
    } else {
        df / (df + t * t)
    };
    let ib = regularized_incomplete_beta(x, 0.5 * df, 0.5)?;
    if t > 0.0 {
        Ok((1.0 - 0.5 * ib).clamp(0.0, 1.0))
    } else {
        Ok((0.5 * ib).clamp(0.0, 1.0))
    }
}

/// Exact two-sided Student-$t$ $p$-value $P(|T_\nu| \ge |t|) = I_{\nu / (\nu + t^2)}(\nu/2, 1/2)$.
pub fn student_t_two_sided_pvalue(t: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "df",
            detail: format!("student_t_two_sided_pvalue requires df > 0, got {df}"),
        });
    }
    if !t.is_finite() {
        return Err(DcopfError::NonFiniteValue {
            context: "student_t_two_sided_pvalue",
            value: t,
        });
    }
    let x = if t.abs() > 1e150 {
        let r = df.sqrt() / t.abs();
        (r * r) / (1.0 + r * r)
    } else {
        df / (df + t * t)
    };
    regularized_incomplete_beta(x, 0.5 * df, 0.5)
}

/// Student-$t$ inverse CDF $F_t^{-1}(p; \nu)$ for $p \in (0, 1)$ to $\le 10^{-13}$ precision.
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DcopfError::InvalidParameter {
            name: "p",
            detail: format!("student_t_inv_cdf requires 0 < p < 1, got {p}"),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "df",
            detail: format!("student_t_inv_cdf requires df > 0, got {df}"),
        });
    }
    if (p - 0.5).abs() <= 1e-16 {
        return Ok(0.0);
    }
    let sign = if p > 0.5 { 1.0 } else { -1.0 };
    let tail = if p > 0.5 { 2.0 * (1.0 - p) } else { 2.0 * p }; // target two-sided tail in (0, 1)

    // Cornish-Fisher initial guess for |t|.
    let z = normal_inv_cdf(1.0 - 0.5 * tail)?.abs();
    let mut t_abs = if df > 2.0 {
        z + (z * z * z + z) / (4.0 * df)
    } else {
        (1.0 / (tail * PI * 0.5)).powf(1.0 / df)
    }
    .max(1e-8);

    let mut lo = 0.0f64;
    let mut hi = (t_abs * 2.0).max(10.0);
    while student_t_two_sided_pvalue(hi, df)? > tail {
        hi *= 2.0;
        if hi > 1e16 {
            break;
        }
    }
    t_abs = t_abs.clamp(lo, hi);

    let log_norm = ln_gamma(0.5 * (df + 1.0))? - ln_gamma(0.5 * df)? - 0.5 * (df * PI).ln();
    for _ in 0..100 {
        let pv = student_t_two_sided_pvalue(t_abs, df)?; // decreasing in t_abs
        let err = pv - tail;
        if err.abs() <= 1e-14 * tail.max(1e-300) {
            break;
        }
        if err > 0.0 {
            lo = lo.max(t_abs);
        } else {
            hi = hi.min(t_abs);
        }
        // d(pv)/d(t_abs) = -2 * pdf(t_abs)
        let log_pdf = log_norm - 0.5 * (df + 1.0) * (1.0 + (t_abs * t_abs) / df).ln();
        let deriv = if log_pdf < -740.0 {
            0.0
        } else {
            -2.0 * log_pdf.exp()
        };
        let next = if deriv < 0.0 {
            let cand = t_abs - err / deriv;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - t_abs).abs() <= 1e-14 * t_abs.max(1e-300) {
            t_abs = next;
            break;
        }
        t_abs = next;
    }
    Ok(sign * t_abs)
}

/// Snedecor-Fisher $F$ cumulative distribution function $F(x; d_1, d_2)$ for $d_1, d_2 > 0$.
pub fn f_cdf(f_stat: f64, df1: f64, df2: f64) -> Result<f64> {
    if !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "f_df",
            detail: format!("f_cdf requires df1 > 0, df2 > 0, got ({df1}, {df2})"),
        });
    }
    if !f_stat.is_finite() {
        return Err(DcopfError::NonFiniteValue {
            context: "f_cdf",
            value: f_stat,
        });
    }
    if f_stat <= 0.0 {
        return Ok(0.0);
    }
    let ratio = (df1 / df2) * f_stat;
    let x = if ratio.is_infinite() {
        1.0
    } else {
        ratio / (1.0 + ratio)
    };
    regularized_incomplete_beta(x, 0.5 * df1, 0.5 * df2)
}

/// Snedecor-Fisher $F$ upper-tail survival function ($p$-value) $1 - F(x; d_1, d_2)$.
pub fn f_sf(f_stat: f64, df1: f64, df2: f64) -> Result<f64> {
    if !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "f_df",
            detail: format!("f_sf requires df1 > 0, df2 > 0, got ({df1}, {df2})"),
        });
    }
    if !f_stat.is_finite() {
        return Err(DcopfError::NonFiniteValue {
            context: "f_sf",
            value: f_stat,
        });
    }
    if f_stat <= 0.0 {
        return Ok(1.0);
    }
    let ratio = (df1 / df2) * f_stat;
    let y = if ratio.is_infinite() {
        0.0
    } else {
        1.0 / (1.0 + ratio)
    };
    regularized_incomplete_beta(y, 0.5 * df2, 0.5 * df1)
}

/// Snedecor-Fisher $F$ inverse CDF $F^{-1}(p; d_1, d_2)$ for $p \in (0, 1)$ to $\le 10^{-12}$ precision.
pub fn f_inv_cdf(p: f64, df1: f64, df2: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(DcopfError::InvalidParameter {
            name: "p",
            detail: format!("f_inv_cdf requires 0 < p < 1, got {p}"),
        });
    }
    if !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(DcopfError::InvalidParameter {
            name: "f_df",
            detail: format!("f_inv_cdf requires df1 > 0, df2 > 0, got ({df1}, {df2})"),
        });
    }

    // Solve for u = d1*f / (d1*f + d2) in (0, 1) where I_u(d1/2, d2/2) = p.
    let a = 0.5 * df1;
    let b = 0.5 * df2;
    let lb = ln_beta(a, b)?;
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    let mut u = (a / (a + b)).clamp(1e-6, 1.0 - 1e-6);

    for _ in 0..120 {
        let cdf = regularized_incomplete_beta(u, a, b)?;
        let err = cdf - p;
        if err.abs() <= 1e-14 * p.min(1.0 - p).max(1e-300) {
            break;
        }
        if err < 0.0 {
            lo = lo.max(u);
        } else {
            hi = hi.min(u);
        }
        let log_pdf = (a - 1.0) * u.ln() + (b - 1.0) * (1.0 - u).ln() - lb;
        let pdf = if log_pdf < -740.0 { 0.0 } else { log_pdf.exp() };
        let next = if pdf > 0.0 {
            let cand = u - err / pdf;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - u).abs() <= 1e-14 * u.min(1.0 - u).max(1e-300) {
            u = next;
            break;
        }
        u = next;
    }

    Ok((df2 * u) / (df1 * (1.0 - u).max(1e-300)))
}
