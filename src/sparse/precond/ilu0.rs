use crate::SolverError;
use crate::sparse::CsrMatrix;
use crate::sparse::precond::Preconditioner;
use ndarray::Array1;

/// Incomplete LU factorization with zero fill-in (ILU(0)).
///
/// Factors are stored in the same CSR sparsity pattern as `A`:
/// - strictly lower part holds `L` (unit diagonal implied)
/// - diagonal and upper part hold `U`
#[derive(Debug, Clone)]
pub struct IlU0 {
    nrows: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    /// Combined L/U values on the CSR pattern of A.
    values: Vec<f64>,
}

impl IlU0 {
    /// Compute ILU(0) factors of a square CSR matrix.
    pub fn new(a: &CsrMatrix) -> Result<Self, SolverError> {
        if a.nrows != a.ncols {
            return Err(SolverError::InvalidShape(
                "ILU(0) requires a square matrix".to_string(),
            ));
        }
        let n = a.nrows;
        let row_ptr = a.row_ptr.clone();
        let col_idx = a.col_idx.clone();
        let mut values = a.values.clone();

        // Map (row, col) → position in CSR for O(1) pattern lookups within a row.
        // For each row we binary-search col_idx; for ILU we also need quick diag lookup.
        for i in 0..n {
            let start_i = row_ptr[i];
            let end_i = row_ptr[i + 1];

            // Process lower entries a_ik, k < i
            let mut p = start_i;
            while p < end_i {
                let k = col_idx[p];
                if k >= i {
                    break;
                }

                // a_ik /= u_kk
                let diag_k = find_diag_pos(&row_ptr, &col_idx, k).ok_or_else(|| {
                    SolverError::InvalidInput(format!("ILU(0): missing diagonal at row {k}"))
                })?;
                let ukk = values[diag_k];
                if ukk.abs() < 1e-15 {
                    return Err(SolverError::DivisionByZero);
                }
                values[p] /= ukk;
                let aik = values[p];

                // a_ij -= a_ik * u_kj for j > k in pattern of row i
                let start_k = row_ptr[k];
                let end_k = row_ptr[k + 1];
                for q in start_k..end_k {
                    let j = col_idx[q];
                    if j <= k {
                        continue;
                    }
                    if let Some(pos_ij) = find_in_row(&col_idx, start_i, end_i, j) {
                        values[pos_ij] -= aik * values[q];
                    }
                }
                p += 1;
            }

            // Ensure diagonal of U is nonzero after updates
            let diag_i = find_in_row(&col_idx, start_i, end_i, i).ok_or_else(|| {
                SolverError::InvalidInput(format!("ILU(0): missing diagonal at row {i}"))
            })?;
            if values[diag_i].abs() < 1e-15 {
                return Err(SolverError::DivisionByZero);
            }
        }

        return Ok(Self {
            nrows: n,
            row_ptr,
            col_idx,
            values,
        });
    }

    /// Forward solve `L y = r` (unit lower triangular).
    fn forward_solve(&self, r: &Array1<f64>) -> Result<Array1<f64>, SolverError> {
        let n = self.nrows;
        let mut y = Array1::zeros(n);
        for i in 0..n {
            let mut sum = r[i];
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[p];
                if j >= i {
                    break;
                }
                sum -= self.values[p] * y[j];
            }
            y[i] = sum;
        }
        return Ok(y);
    }

    /// Backward solve `U z = y` (upper triangular including diagonal).
    fn backward_solve(&self, y: &Array1<f64>) -> Result<Array1<f64>, SolverError> {
        let n = self.nrows;
        let mut z = Array1::zeros(n);
        for i in (0..n).rev() {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut sum = y[i];
            let mut diag = None;
            for p in start..end {
                let j = self.col_idx[p];
                if j == i {
                    diag = Some(self.values[p]);
                } else if j > i {
                    sum -= self.values[p] * z[j];
                }
            }
            let udiag = diag.ok_or_else(|| {
                SolverError::InvalidInput(format!("ILU(0) apply: missing U diagonal at {i}"))
            })?;
            if udiag.abs() < 1e-15 {
                return Err(SolverError::DivisionByZero);
            }
            z[i] = sum / udiag;
        }
        return Ok(z);
    }
}

impl Preconditioner for IlU0 {
    fn apply(&self, r: &Array1<f64>) -> Result<Array1<f64>, SolverError> {
        if r.len() != self.nrows {
            return Err(SolverError::InvalidShape(
                "ILU(0) preconditioner dimension mismatch".to_string(),
            ));
        }
        let y = self.forward_solve(r)?;
        return self.backward_solve(&y);
    }
}

fn find_diag_pos(row_ptr: &[usize], col_idx: &[usize], row: usize) -> Option<usize> {
    return find_in_row(col_idx, row_ptr[row], row_ptr[row + 1], row);
}

fn find_in_row(col_idx: &[usize], start: usize, end: usize, col: usize) -> Option<usize> {
    return col_idx[start..end]
        .binary_search(&col)
        .ok()
        .map(|offset| start + offset);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::precond::jacobi::Jacobi;
    use crate::sparse::{cg, CsrMatrix};
    use ndarray::{array, Array1, Array2};

    #[test]
    fn test_ilu0_exact_on_dense_small() {
        // For a fully dense SPD matrix, ILU(0) is exact LU.
        let a = array![[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]];
        let csr = CsrMatrix::from_dense(&a).unwrap();
        let ilu = IlU0::new(&csr).unwrap();
        let b = array![1.0, 2.0, 3.0];
        let x = ilu.apply(&b).unwrap();
        let ax = a.dot(&x);
        for i in 0..3 {
            assert!((ax[i] - b[i]).abs() < 1e-10, "i={i}: {} vs {}", ax[i], b[i]);
        }
    }

    #[test]
    fn test_ilu0_reduces_cg_iterations() {
        // Symmetric diagonally-dominant SPD with stretched diagonal (stays SPD).
        let n = 60;
        let mut triplets = Vec::new();
        for i in 0..n {
            let scale = 1.0 + 25.0 * (i as f64) / (n as f64);
            triplets.push((i, i, 2.0 * scale));
            if i > 0 {
                triplets.push((i, i - 1, -1.0));
            }
            if i + 1 < n {
                triplets.push((i, i + 1, -1.0));
            }
        }
        let a = CsrMatrix::from_triplets(n, n, &triplets).unwrap();
        let x_true = Array1::from_iter((0..n).map(|i| ((i + 1) as f64).sin()));
        let b = a.spmv(&x_true).unwrap();

        let plain = cg(&a, &b, 1e-10, 500, None).unwrap();
        let jac = Jacobi::new(&a).unwrap();
        let with_jac = cg(&a, &b, 1e-10, 500, Some(&jac)).unwrap();
        let ilu = IlU0::new(&a).unwrap();
        let with_ilu = cg(&a, &b, 1e-10, 500, Some(&ilu)).unwrap();

        assert!(
            with_jac.conv.iterations <= plain.conv.iterations,
            "Jacobi {} vs plain {}",
            with_jac.conv.iterations,
            plain.conv.iterations
        );
        assert!(
            with_ilu.conv.iterations <= with_jac.conv.iterations,
            "ILU(0) {} vs Jacobi {}",
            with_ilu.conv.iterations,
            with_jac.conv.iterations
        );
        assert!(
            with_ilu.conv.iterations < plain.conv.iterations,
            "ILU(0) {} should beat plain {}",
            with_ilu.conv.iterations,
            plain.conv.iterations
        );
    }

    #[test]
    fn test_ilu0_missing_diagonal() {
        let a = Array2::<f64>::from_shape_vec((2, 2), vec![0.0, 1.0, 1.0, 2.0]).unwrap();
        // CSR from dense drops exact zeros → missing (0,0) diagonal
        let csr = CsrMatrix::from_dense(&a).unwrap();
        assert!(IlU0::new(&csr).is_err());
    }
}
