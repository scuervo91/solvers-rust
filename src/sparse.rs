//! Sparse linear algebra: CSR storage, SpMV, Krylov solvers, preconditioners.

#![allow(clippy::needless_return)]

use crate::conv::Convergence;
use ndarray::Array1;

pub mod bicgstab;
pub mod cg;
pub mod csr;
pub mod precond;
pub mod spmv;

pub use bicgstab::bicgstab;
pub use cg::cg;
pub use csr::CsrMatrix;
pub use precond::{IlU0, Jacobi, Preconditioner};

/// Result of an iterative sparse linear solve (same shape as dense [`crate::linear::LinearResult`]).
#[derive(Debug, Clone, Default)]
pub struct SparseResult {
    pub x: Array1<f64>,
    pub conv: Convergence,
}
