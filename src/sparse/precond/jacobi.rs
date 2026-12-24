use crate::SolverError;
use crate::sparse::CsrMatrix;
use crate::sparse::precond::Preconditioner;
use ndarray::Array1;

/// Diagonal (Jacobi) preconditioner `M = diag(A)`.
#[derive(Debug, Clone)]
pub struct Jacobi {
    inv_diag: Array1<f64>,
}

impl Jacobi {
    /// Build from a square CSR matrix. Zero diagonal entries are rejected.
    pub fn new(a: &CsrMatrix) -> Result<Self, SolverError> {
        let d = a.diagonal()?;
        let mut inv_diag = Array1::zeros(d.len());
        for i in 0..d.len() {
            if d[i].abs() < 1e-15 {
                return Err(SolverError::DivisionByZero);
            }
            inv_diag[i] = 1.0 / d[i];
        }
        return Ok(Self { inv_diag });
    }
}

impl Preconditioner for Jacobi {
    fn apply(&self, r: &Array1<f64>) -> Result<Array1<f64>, SolverError> {
        if r.len() != self.inv_diag.len() {
            return Err(SolverError::InvalidShape(
                "Jacobi preconditioner dimension mismatch".to_string(),
            ));
        }
        let mut z = Array1::zeros(r.len());
        for i in 0..r.len() {
            z[i] = self.inv_diag[i] * r[i];
        }
        return Ok(z);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_jacobi_apply() {
        let a = array![[4.0, 1.0], [1.0, 3.0]];
        let csr = CsrMatrix::from_dense(&a).unwrap();
        let jac = Jacobi::new(&csr).unwrap();
        let r = array![2.0, 6.0];
        let z = jac.apply(&r).unwrap();
        assert!((z[0] - 0.5).abs() < 1e-12);
        assert!((z[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_jacobi_zero_diagonal() {
        let a = array![[0.0, 1.0], [1.0, 2.0]];
        let csr = CsrMatrix::from_dense(&a).unwrap();
        assert!(matches!(Jacobi::new(&csr), Err(SolverError::DivisionByZero)));
    }
}
