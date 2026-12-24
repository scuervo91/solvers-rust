//! Preconditioners for sparse Krylov solvers.

use crate::SolverError;
use ndarray::Array1;

pub mod ilu0;
pub mod jacobi;

pub use ilu0::IlU0;
pub use jacobi::Jacobi;

/// Left preconditioner: compute `z ≈ M⁻¹ r`.
pub trait Preconditioner {
    fn apply(&self, r: &Array1<f64>) -> Result<Array1<f64>, SolverError>;
}

/// Apply optional preconditioner; identity when `None`.
pub(crate) fn apply_precond(
    precond: Option<&dyn Preconditioner>,
    r: &Array1<f64>,
) -> Result<Array1<f64>, SolverError> {
    match precond {
        Some(p) => return p.apply(r),
        None => return Ok(r.clone()),
    }
}
