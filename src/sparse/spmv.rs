use crate::SolverError;
use crate::sparse::CsrMatrix;
use ndarray::Array1;

impl CsrMatrix {
    /// Sparse matrix–vector product `y = A x`.
    pub fn spmv(&self, x: &Array1<f64>) -> Result<Array1<f64>, SolverError> {
        if x.len() != self.ncols {
            return Err(SolverError::InvalidShape(format!(
                "SpMV expects x.len()={}, got {}",
                self.ncols,
                x.len()
            )));
        }
        let mut y = Array1::zeros(self.nrows);
        self.spmv_into(x, &mut y)?;
        return Ok(y);
    }

    /// Sparse matrix–vector product into an existing buffer: `y = A x`.
    pub fn spmv_into(&self, x: &Array1<f64>, y: &mut Array1<f64>) -> Result<(), SolverError> {
        if x.len() != self.ncols {
            return Err(SolverError::InvalidShape(format!(
                "SpMV expects x.len()={}, got {}",
                self.ncols,
                x.len()
            )));
        }
        if y.len() != self.nrows {
            return Err(SolverError::InvalidShape(format!(
                "SpMV expects y.len()={}, got {}",
                self.nrows,
                y.len()
            )));
        }
        for i in 0..self.nrows {
            let mut sum = 0.0;
            for p in self.row_range(i) {
                sum += self.values[p] * x[self.col_idx[p]];
            }
            y[i] = sum;
        }
        return Ok(());
    }

    /// Transpose SpMV: `y = Aᵀ x` (x has length nrows, y has length ncols).
    pub fn spmv_transpose(&self, x: &Array1<f64>) -> Result<Array1<f64>, SolverError> {
        if x.len() != self.nrows {
            return Err(SolverError::InvalidShape(format!(
                "SpMVᵀ expects x.len()={}, got {}",
                self.nrows,
                x.len()
            )));
        }
        let mut y = Array1::zeros(self.ncols);
        for i in 0..self.nrows {
            let xi = x[i];
            for p in self.row_range(i) {
                y[self.col_idx[p]] += self.values[p] * xi;
            }
        }
        return Ok(y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    #[test]
    fn test_spmv_matches_dense() {
        let dense = array![
            [4.0, 1.0, 0.0, 0.0],
            [1.0, 4.0, 1.0, 0.0],
            [0.0, 1.0, 4.0, 1.0],
            [0.0, 0.0, 1.0, 3.0]
        ];
        let csr = CsrMatrix::from_dense(&dense).unwrap();
        let x = array![1.0, 2.0, 3.0, 4.0];
        let y_sparse = csr.spmv(&x).unwrap();
        let y_dense = dense.dot(&x);
        for i in 0..4 {
            assert!((y_sparse[i] - y_dense[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn test_spmv_transpose_matches_dense() {
        let dense = array![[1.0, 2.0, 0.0], [0.0, 3.0, 4.0]];
        let csr = CsrMatrix::from_dense(&dense).unwrap();
        let x = array![1.0, 2.0];
        let y = csr.spmv_transpose(&x).unwrap();
        let y_dense = dense.t().dot(&x);
        assert!((y[0] - y_dense[0]).abs() < 1e-12);
        assert!((y[1] - y_dense[1]).abs() < 1e-12);
        assert!((y[2] - y_dense[2]).abs() < 1e-12);
    }

    #[test]
    fn test_spmv_shape_error() {
        let csr = CsrMatrix::from_dense(&Array2::<f64>::eye(3)).unwrap();
        let x = array![1.0, 2.0];
        assert!(matches!(
            csr.spmv(&x),
            Err(SolverError::InvalidShape(_))
        ));
    }
}
