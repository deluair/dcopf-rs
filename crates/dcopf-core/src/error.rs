//! Structured error types for `dcopf-core`.
//!
//! All public fallible operations return [`Result<T>`] with [`DcopfError`];
//! library code forbids panicking unwraps.

use std::fmt;

/// Convenience result alias for `dcopf-core`.
pub type Result<T> = std::result::Result<T, DcopfError>;

/// Exhaustive domain, numerical, optimization, and I/O error enumeration.
#[derive(Debug, Clone, PartialEq)]
pub enum DcopfError {
    /// Dimension mismatch between matrices, vectors, or time horizons.
    DimensionMismatch {
        /// Context where the mismatch occurred.
        context: &'static str,
        /// Expected dimension or length.
        expected: usize,
        /// Actual observed dimension or length.
        actual: usize,
    },
    /// Invalid index (out of bounds for bus, branch, generator, or matrix entry).
    IndexOutOfBounds {
        /// Entity name (e.g., `"bus"`, `"branch"`, `"row"`, `"col"`).
        entity: &'static str,
        /// Invalid index value.
        index: usize,
        /// Upper exclusive bound.
        len: usize,
    },
    /// A floating-point input or intermediate value was `NaN` or `±Inf`.
    NonFiniteValue {
        /// Field or calculation name.
        context: &'static str,
        /// Observed non-finite value.
        value: f64,
    },
    /// Matrix is numerically singular or rank-deficient.
    SingularMatrix {
        /// Factorization or solve stage.
        context: &'static str,
        /// Zero-based pivot column or row index.
        pivot_index: usize,
        /// Pivot magnitude observed.
        pivot_value: f64,
    },
    /// Symmetric matrix failed positive-definiteness during Cholesky factorization.
    NotPositiveDefinite {
        /// Pivot index where non-positive diagonal was encountered.
        pivot_index: usize,
        /// Non-positive pivot value.
        pivot_value: f64,
    },
    /// Transmission network has multiple disconnected electrical islands.
    DisconnectedGrid {
        /// Number of connected components found.
        components: usize,
        /// Number of buses reachable from the slack bus.
        reachable_buses: usize,
        /// Total buses in the network.
        total_buses: usize,
    },
    /// Network does not have exactly one valid slack (reference) bus.
    InvalidSlackBus {
        /// Number of slack buses declared in the grid.
        slack_count: usize,
    },
    /// Duplicate external identifier (bus ID, branch ID, or generator ID).
    DuplicateId {
        /// Entity kind (e.g., `"bus"`).
        entity: &'static str,
        /// Duplicated numeric identifier.
        id: usize,
    },
    /// Physically invalid network parameter (e.g., zero reactance, inverted bounds).
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Human-readable diagnostic detail.
        detail: String,
    },
    /// Outage set disconnects the network (bridge line or N-k cut set).
    IslandingContingency {
        /// Indices of branches whose removal isolates at least one bus.
        branches: Vec<usize>,
    },
    /// Linear program or DC-OPF instance is primal infeasible.
    Infeasible {
        /// Stage or solver reporting infeasibility.
        context: &'static str,
        /// Primal infeasibility norm or diagnostic metric.
        residual: f64,
    },
    /// Linear program objective is unbounded below.
    Unbounded {
        /// Stage or solver reporting unboundedness.
        context: &'static str,
    },
    /// Iterative solver reached maximum iterations without meeting tolerance.
    ConvergenceFailure {
        /// Algorithm identifier (e.g., `"revised_simplex"`, `"interior_point"`, `"lazy_sc_dcopf"`).
        algorithm: &'static str,
        /// Iterations executed.
        iterations: usize,
        /// Final residual metric.
        residual: f64,
    },
    /// Numerical tolerance or algebraic invariant check failed.
    NumericalFailure {
        /// Description of the violated invariant.
        context: &'static str,
        /// Observed residual or discrepancy.
        residual: f64,
    },
    /// Insufficient sample size for requested statistical degrees-of-freedom calculation.
    InsufficientSampleSize {
        /// Statistic name (e.g., `"sample_variance"`, `"skewness"`, `"kurtosis"`).
        statistic: &'static str,
        /// Minimum required sample count.
        required: usize,
        /// Observed sample count.
        actual: usize,
    },
    /// Malformed CSV, JSON, or empirical dataset record.
    ParseError {
        /// Source file or format name.
        source_name: String,
        /// 1-based line or record number, if applicable.
        line: usize,
        /// Parse diagnostic detail.
        detail: String,
    },
    /// Underlying filesystem or stream I/O error.
    IoError {
        /// Operation description or path.
        context: String,
        /// Stringified `std::io::Error` message.
        detail: String,
    },
    /// Placeholder error returned by scaffolded routines prior to Stage 2 implementation.
    NotImplemented {
        /// Routine name.
        routine: &'static str,
    },
}

impl fmt::Display for DcopfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::IndexOutOfBounds { entity, index, len } => {
                write!(f, "{entity} index {index} out of bounds for length {len}")
            }
            Self::NonFiniteValue { context, value } => {
                write!(f, "non-finite f64 value ({value}) in {context}")
            }
            Self::SingularMatrix {
                context,
                pivot_index,
                pivot_value,
            } => write!(
                f,
                "singular matrix in {context} at pivot {pivot_index} (|pivot| = {pivot_value:.3e})"
            ),
            Self::NotPositiveDefinite {
                pivot_index,
                pivot_value,
            } => write!(
                f,
                "matrix is not positive definite at pivot {pivot_index} (value = {pivot_value:.3e})"
            ),
            Self::DisconnectedGrid {
                components,
                reachable_buses,
                total_buses,
            } => write!(
                f,
                "disconnected transmission grid: {components} components ({reachable_buses}/{total_buses} buses reachable from slack)"
            ),
            Self::InvalidSlackBus { slack_count } => write!(
                f,
                "invalid slack bus configuration: expected exactly 1 slack bus, found {slack_count}"
            ),
            Self::DuplicateId { entity, id } => {
                write!(f, "duplicate {entity} identifier: {id}")
            }
            Self::InvalidParameter { name, detail } => {
                write!(f, "invalid parameter '{name}': {detail}")
            }
            Self::IslandingContingency { branches } => {
                write!(
                    f,
                    "contingency on branch set {branches:?} islands the transmission network"
                )
            }
            Self::Infeasible { context, residual } => {
                write!(f, "problem infeasible in {context} (residual = {residual:.3e})")
            }
            Self::Unbounded { context } => {
                write!(f, "problem unbounded below in {context}")
            }
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                residual,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations (residual = {residual:.3e})"
            ),
            Self::NumericalFailure { context, residual } => {
                write!(f, "numerical failure in {context} (residual = {residual:.3e})")
            }
            Self::InsufficientSampleSize {
                statistic,
                required,
                actual,
            } => write!(
                f,
                "insufficient sample size for {statistic}: need at least {required}, got {actual}"
            ),
            Self::ParseError {
                source_name,
                line,
                detail,
            } => write!(f, "parse error in {source_name} at line {line}: {detail}"),
            Self::IoError { context, detail } => write!(f, "I/O error ({context}): {detail}"),
            Self::NotImplemented { routine } => {
                write!(f, "routine '{routine}' is scaffolded for Stage 2 implementation")
            }
        }
    }
}

impl std::error::Error for DcopfError {}

impl From<std::io::Error> for DcopfError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError {
            context: String::from("std::io"),
            detail: err.to_string(),
        }
    }
}
