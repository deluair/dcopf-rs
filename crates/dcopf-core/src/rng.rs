//! Deterministic zero-dependency pseudo-random number generators and distribution samplers.
//!
//! Provides [`SplitMix64`] for seed expansion, [`Xoshiro256PlusPlus`] and
//! [`Xoshiro256StarStar`] for reproducible synthetic 300-bus grid construction,
//! hourly renewable/load stress scenarios, Monte Carlo sampling, and circular
//! block bootstrap inference.

use std::f64::consts::PI;

use crate::error::{DcopfError, Result};

/// SplitMix64 generator used to deterministically expand a 64-bit seed into
/// high-entropy 256-bit state for [`Xoshiro256PlusPlus`] and [`Xoshiro256StarStar`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new [`SplitMix64`] instance initialized with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Xoshiro256++ PRNG (Blackman & Vigna, 2018) with period $2^{256} - 1$.
///
/// Cross-platform, deterministic, zero external dependencies, and suitable for
/// independent per-thread streams via [`Self::jump`].
#[derive(Debug, Clone, PartialEq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Seeds a new generator deterministically from a single `u64` via [`SplitMix64`].
    #[must_use]
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Generates the next uniform 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in $[0, 1)$ with full 53-bit mantissa precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates a uniform `f64` strictly in $(0, 1)$.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }

    /// Generates a uniform `f64` in $[low, high)$.
    pub fn uniform_range(&mut self, low: f64, high: f64) -> Result<f64> {
        if !low.is_finite() || !high.is_finite() || low >= high {
            return Err(DcopfError::InvalidParameter {
                name: "uniform_range",
                detail: format!("require finite low < high, got [{low}, {high})"),
            });
        }
        Ok(low + (high - low) * self.next_f64())
    }

    /// Generates a uniform `usize` in $[0, bound)$ without modulo bias (Lemire rejection).
    pub fn next_usize_below(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(DcopfError::InvalidParameter {
                name: "bound",
                detail: String::from("bound must be > 0"),
            });
        }
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % b) as usize);
            }
        }
    }

    /// Generates a standard normal $\mathcal{N}(0, 1)$ variate via Marsaglia polar method.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(v * factor);
                return u * factor;
            }
        }
    }

    /// Generates a standard normal pair via exact Box-Muller transform.
    pub fn next_box_muller_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_open01();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        (r * theta.cos(), r * theta.sin())
    }

    /// Generates a normal $\mathcal{N}(\mu, \sigma^2)$ variate.
    pub fn next_normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || std_dev < 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "normal",
                detail: format!("require finite mean and std_dev >= 0, got ({mean}, {std_dev})"),
            });
        }
        Ok(mean + std_dev * self.next_standard_normal())
    }

    /// Generates a Gamma($\alpha$, $\theta$) variate (shape `shape > 0`, scale `scale > 0`)
    /// using the Marsaglia-Tsang (2000) rejection method.
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "gamma",
                detail: format!("require finite shape > 0 and scale > 0, got ({shape}, {scale})"),
            });
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let u = self.next_open01();
            return Ok(g * u.powf(1.0 / shape) * scale);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v * scale);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v * scale);
            }
        }
    }

    /// Generates $\ln(\text{Gamma}(\alpha, 1))$ safely even when $\alpha \ll 1$ where
    /// raw $\text{Gamma}(\alpha, 1)$ would underflow to `0.0`.
    fn next_log_gamma_unit(&mut self, shape: f64) -> Result<f64> {
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let u = self.next_open01();
            Ok(g.ln() + u.ln() / shape)
        } else {
            Ok(self.next_gamma(shape, 1.0)?.ln())
        }
    }

    /// Generates a Beta($\alpha$, $\beta$) variate via ratio of independent Gamma draws
    /// (with log-space fallback for tiny $\alpha, \beta \ll 1$ to prevent `0.0 / 0.0` NaN).
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        if !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 || beta <= 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "beta",
                detail: format!("require finite alpha > 0 and beta > 0, got ({alpha}, {beta})"),
            });
        }
        if alpha < 0.25 || beta < 0.25 {
            let lx = self.next_log_gamma_unit(alpha)?;
            let ly = self.next_log_gamma_unit(beta)?;
            let diff = ly - lx;
            return Ok(if diff > 700.0 {
                0.0
            } else if diff < -700.0 {
                1.0
            } else {
                1.0 / (1.0 + diff.exp())
            });
        }
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let denom = x + y;
        if denom <= 0.0 {
            Ok(0.5)
        } else {
            Ok(x / denom)
        }
    }

    /// Generates a Dirichlet($\boldsymbol{\alpha}$) probability simplex vector,
    /// using log-space Gamma draws + log-sum-exp normalization when any $\alpha_i < 0.25$
    /// to prevent underflow to `0.0 / 0.0`.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(DcopfError::InvalidParameter {
                name: "dirichlet",
                detail: String::from("alpha vector must be non-empty"),
            });
        }
        let mut use_log_space = false;
        for &a in alphas {
            if !a.is_finite() || a <= 0.0 {
                return Err(DcopfError::InvalidParameter {
                    name: "dirichlet",
                    detail: format!("require finite alpha > 0, got {a}"),
                });
            }
            if a < 0.25 {
                use_log_space = true;
            }
        }
        if use_log_space {
            let mut log_draws = Vec::with_capacity(alphas.len());
            let mut max_lg = f64::NEG_INFINITY;
            for &a in alphas {
                let lg = self.next_log_gamma_unit(a)?;
                if lg > max_lg {
                    max_lg = lg;
                }
                log_draws.push(lg);
            }
            let mut sum_exp = 0.0;
            for &lg in &log_draws {
                sum_exp += (lg - max_lg).exp();
            }
            let lse = max_lg + sum_exp.ln();
            let draws: Vec<f64> = log_draws.into_iter().map(|lg| (lg - lse).exp()).collect();
            return Ok(draws);
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            sum += g;
            draws.push(g);
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Err(DcopfError::NumericalFailure {
                context: "next_dirichlet normalization",
                residual: sum,
            });
        }
        for v in &mut draws {
            *v /= sum;
        }
        Ok(draws)
    }

    /// Generates a Student-t variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "student_t",
                detail: format!("require finite df > 0, got {df}"),
            });
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?.max(f64::MIN_POSITIVE);
        Ok(z / (chi2 / df).sqrt())
    }

    /// Generates a Chi-squared variate with `df > 0` degrees of freedom.
    pub fn next_chi_squared(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "chi_squared",
                detail: format!("require finite df > 0, got {df}"),
            });
        }
        self.next_gamma(0.5 * df, 2.0)
    }

    /// Advances the generator state by $2^{128}$ calls for independent parallel substreams.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        let mut s0 = 0u64;
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let mut s3 = 0u64;
        for &j in &JUMP {
            for b in 0..64 {
                if (j & (1u64 << b)) != 0 {
                    s0 ^= self.s[0];
                    s1 ^= self.s[1];
                    s2 ^= self.s[2];
                    s3 ^= self.s[3];
                }
                let _ = self.next_u64();
            }
        }
        self.s = [s0, s1, s2, s3];
        self.spare_normal = None;
    }

    /// Performs an in-place Fisher-Yates shuffle of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let b = (i + 1) as u64;
            let threshold = b.wrapping_neg() % b;
            let j = loop {
                let r = self.next_u64();
                if r >= threshold {
                    break (r % b) as usize;
                }
            };
            slice.swap(i, j);
        }
    }
}

/// Xoshiro256** PRNG (Blackman & Vigna, 2018) with period $2^{256} - 1$.
#[derive(Debug, Clone, PartialEq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Seeds a new generator deterministically from `seed` via [`SplitMix64`].
    #[must_use]
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Generates the next uniform 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` in $[0, 1)$ with 53-bit precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates a uniform `f64` strictly in $(0, 1)$.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }

    /// Generates a uniform `f64` in $[low, high)$.
    pub fn uniform_range(&mut self, low: f64, high: f64) -> Result<f64> {
        if !low.is_finite() || !high.is_finite() || low >= high {
            return Err(DcopfError::InvalidParameter {
                name: "uniform_range",
                detail: format!("require finite low < high, got [{low}, {high})"),
            });
        }
        Ok(low + (high - low) * self.next_f64())
    }

    /// Generates a uniform `usize` in $[0, bound)$ without modulo bias (Lemire rejection).
    pub fn next_usize_below(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(DcopfError::InvalidParameter {
                name: "bound",
                detail: String::from("bound must be > 0"),
            });
        }
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % b) as usize);
            }
        }
    }

    /// Generates a standard normal $\mathcal{N}(0, 1)$ variate via Marsaglia polar method.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(v * factor);
                return u * factor;
            }
        }
    }

    /// Generates a standard normal pair via exact Box-Muller transform.
    pub fn next_box_muller_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_open01();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        (r * theta.cos(), r * theta.sin())
    }

    /// Generates a normal $\mathcal{N}(\mu, \sigma^2)$ variate.
    pub fn next_normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || std_dev < 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "normal",
                detail: format!("require finite mean and std_dev >= 0, got ({mean}, {std_dev})"),
            });
        }
        Ok(mean + std_dev * self.next_standard_normal())
    }

    /// Generates a Gamma($\alpha$, $\theta$) variate via Marsaglia-Tsang (2000) rejection.
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "gamma",
                detail: format!("require finite shape > 0 and scale > 0, got ({shape}, {scale})"),
            });
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let u = self.next_open01();
            return Ok(g * u.powf(1.0 / shape) * scale);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v * scale);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v * scale);
            }
        }
    }

    /// Generates $\ln(\text{Gamma}(\alpha, 1))$ safely even when $\alpha \ll 1$ where
    /// raw $\text{Gamma}(\alpha, 1)$ would underflow to `0.0`.
    fn next_log_gamma_unit(&mut self, shape: f64) -> Result<f64> {
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let u = self.next_open01();
            Ok(g.ln() + u.ln() / shape)
        } else {
            Ok(self.next_gamma(shape, 1.0)?.ln())
        }
    }

    /// Generates a Beta($\alpha$, $\beta$) variate via ratio of independent Gamma draws
    /// (with log-space fallback for tiny $\alpha, \beta \ll 1$ to prevent `0.0 / 0.0` NaN).
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        if !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 || beta <= 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "beta",
                detail: format!("require finite alpha > 0 and beta > 0, got ({alpha}, {beta})"),
            });
        }
        if alpha < 0.25 || beta < 0.25 {
            let lx = self.next_log_gamma_unit(alpha)?;
            let ly = self.next_log_gamma_unit(beta)?;
            let diff = ly - lx;
            return Ok(if diff > 700.0 {
                0.0
            } else if diff < -700.0 {
                1.0
            } else {
                1.0 / (1.0 + diff.exp())
            });
        }
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let denom = x + y;
        if denom <= 0.0 {
            Ok(0.5)
        } else {
            Ok(x / denom)
        }
    }

    /// Generates a Dirichlet($\boldsymbol{\alpha}$) probability simplex vector,
    /// using log-space Gamma draws + log-sum-exp normalization when any $\alpha_i < 0.25$
    /// to prevent underflow to `0.0 / 0.0`.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(DcopfError::InvalidParameter {
                name: "dirichlet",
                detail: String::from("alpha vector must be non-empty"),
            });
        }
        let mut use_log_space = false;
        for &a in alphas {
            if !a.is_finite() || a <= 0.0 {
                return Err(DcopfError::InvalidParameter {
                    name: "dirichlet",
                    detail: format!("require finite alpha > 0, got {a}"),
                });
            }
            if a < 0.25 {
                use_log_space = true;
            }
        }
        if use_log_space {
            let mut log_draws = Vec::with_capacity(alphas.len());
            let mut max_lg = f64::NEG_INFINITY;
            for &a in alphas {
                let lg = self.next_log_gamma_unit(a)?;
                if lg > max_lg {
                    max_lg = lg;
                }
                log_draws.push(lg);
            }
            let mut sum_exp = 0.0;
            for &lg in &log_draws {
                sum_exp += (lg - max_lg).exp();
            }
            let lse = max_lg + sum_exp.ln();
            let draws: Vec<f64> = log_draws.into_iter().map(|lg| (lg - lse).exp()).collect();
            return Ok(draws);
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            sum += g;
            draws.push(g);
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Err(DcopfError::NumericalFailure {
                context: "Xoshiro256StarStar::next_dirichlet normalization",
                residual: sum,
            });
        }
        for v in &mut draws {
            *v /= sum;
        }
        Ok(draws)
    }

    /// Generates a Student-t variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "student_t",
                detail: format!("require finite df > 0, got {df}"),
            });
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?.max(f64::MIN_POSITIVE);
        Ok(z / (chi2 / df).sqrt())
    }

    /// Generates a Chi-squared variate with `df > 0` degrees of freedom.
    pub fn next_chi_squared(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(DcopfError::InvalidParameter {
                name: "chi_squared",
                detail: format!("require finite df > 0, got {df}"),
            });
        }
        self.next_gamma(0.5 * df, 2.0)
    }

    /// Advances the generator state by $2^{128}$ calls for independent parallel substreams.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        let mut s0 = 0u64;
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let mut s3 = 0u64;
        for &j in &JUMP {
            for b in 0..64 {
                if (j & (1u64 << b)) != 0 {
                    s0 ^= self.s[0];
                    s1 ^= self.s[1];
                    s2 ^= self.s[2];
                    s3 ^= self.s[3];
                }
                let _ = self.next_u64();
            }
        }
        self.s = [s0, s1, s2, s3];
        self.spare_normal = None;
    }

    /// Performs an in-place Fisher-Yates shuffle of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let b = (i + 1) as u64;
            let threshold = b.wrapping_neg() % b;
            let j = loop {
                let r = self.next_u64();
                if r >= threshold {
                    break (r % b) as usize;
                }
            };
            slice.swap(i, j);
        }
    }
}
