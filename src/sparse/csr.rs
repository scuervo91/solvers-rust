use crate::SolverError;
use ndarray::{Array1, Array2};

/// Compressed Sparse Row (CSR) matrix.
///
/// Layout:
/// - `row_ptr` has length `nrows + 1`; row `i` occupies `row_ptr[i]..row_ptr[i + 1]`
/// - `col_idx` / `values` hold the nonzero column indices and entries (same length = nnz)
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<f64>,
}

impl CsrMatrix {
    /// Build a CSR matrix from validated buffers.
    pub fn from_parts(
        nrows: usize,
        ncols: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self, SolverError> {
        let mat = Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        };
        mat.validate()?;
        return Ok(mat);
    }

    /// Construct from `(row, col, value)` triplets. Duplicate entries are summed.
    /// Zero values are dropped after accumulation.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self, SolverError> {
        if triplets.is_empty() {
            return Ok(Self {
                nrows,
                ncols,
                row_ptr: vec![0; nrows + 1],
                col_idx: Vec::new(),
                values: Vec::new(),
            });
        }

        let mut entries: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
        for &(i, j, v) in triplets {
            if i >= nrows || j >= ncols {
                return Err(SolverError::InvalidInput(format!(
                    "triplet ({i}, {j}) out of bounds for {nrows}×{ncols}"
                )));
            }
            if v != 0.0 {
                entries.push((i, j, v));
            }
        }

        entries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

        let mut row_ptr = vec![0usize; nrows + 1];
        let mut col_idx = Vec::new();
        let mut values = Vec::new();

        let mut k = 0usize;
        while k < entries.len() {
            let (row, col, mut val) = entries[k];
            k += 1;
            while k < entries.len() && entries[k].0 == row && entries[k].1 == col {
                val += entries[k].2;
                k += 1;
            }
            if val != 0.0 {
                col_idx.push(col);
                values.push(val);
            }
            row_ptr[row + 1] = col_idx.len();
        }

        // Fill empty trailing / skipped rows so row_ptr is nondecreasing end-to-end.
        for i in 1..=nrows {
            if row_ptr[i] < row_ptr[i - 1] {
                row_ptr[i] = row_ptr[i - 1];
            }
        }

        return Self::from_parts(nrows, ncols, row_ptr, col_idx, values);
    }

    /// Extract nonzeros from a dense matrix (exact zeros skipped).
    pub fn from_dense(a: &Array2<f64>) -> Result<Self, SolverError> {
        let nrows = a.nrows();
        let ncols = a.ncols();
        let mut triplets = Vec::new();
        for i in 0..nrows {
            for j in 0..ncols {
                let v = a[[i, j]];
                if v != 0.0 {
                    triplets.push((i, j, v));
                }
            }
        }
        return Self::from_triplets(nrows, ncols, &triplets);
    }

    /// Number of stored nonzeros.
    pub fn nnz(&self) -> usize {
        return self.values.len();
    }

    /// Validate CSR invariants.
    pub fn validate(&self) -> Result<(), SolverError> {
        if self.row_ptr.len() != self.nrows + 1 {
            return Err(SolverError::InvalidShape(format!(
                "row_ptr length {} must be nrows+1={}",
                self.row_ptr.len(),
                self.nrows + 1
            )));
        }
        if self.col_idx.len() != self.values.len() {
            return Err(SolverError::InvalidShape(
                "col_idx and values must have the same length".to_string(),
            ));
        }
        if self.row_ptr.first().copied() != Some(0) {
            return Err(SolverError::InvalidInput(
                "row_ptr[0] must be 0".to_string(),
            ));
        }
        if self.row_ptr.last().copied() != Some(self.nnz()) {
            return Err(SolverError::InvalidInput(
                "row_ptr[nrows] must equal nnz".to_string(),
            ));
        }
        for i in 0..self.nrows {
            if self.row_ptr[i] > self.row_ptr[i + 1] {
                return Err(SolverError::InvalidInput(
                    "row_ptr must be nondecreasing".to_string(),
                ));
            }
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            for p in start..end {
                let j = self.col_idx[p];
                if j >= self.ncols {
                    return Err(SolverError::InvalidInput(format!(
                        "column index {j} out of bounds for ncols={}",
                        self.ncols
                    )));
                }
                if p > start && self.col_idx[p] <= self.col_idx[p - 1] {
                    return Err(SolverError::InvalidInput(
                        "column indices within each row must be strictly increasing".to_string(),
                    ));
                }
            }
        }
        return Ok(());
    }

    /// Dense conversion (primarily for tests).
    pub fn to_dense(&self) -> Array2<f64> {
        let mut a = Array2::zeros((self.nrows, self.ncols));
        for i in 0..self.nrows {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                a[[i, self.col_idx[p]]] = self.values[p];
            }
        }
        return a;
    }

    /// Diagonal entries (0.0 where a diagonal nonzero is missing).
    pub fn diagonal(&self) -> Result<Array1<f64>, SolverError> {
        if self.nrows != self.ncols {
            return Err(SolverError::InvalidShape(
                "diagonal requires a square matrix".to_string(),
            ));
        }
        let mut d = Array1::zeros(self.nrows);
        for i in 0..self.nrows {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                if self.col_idx[p] == i {
                    d[i] = self.values[p];
                    break;
                }
            }
        }
        return Ok(d);
    }

    /// Row slice helpers for ILU / triangular solves.
    pub fn row_range(&self, i: usize) -> std::ops::Range<usize> {
        return self.row_ptr[i]..self.row_ptr[i + 1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_from_triplets_and_dense_roundtrip() {
        let triplets = vec![
            (0, 0, 4.0),
            (0, 1, 1.0),
            (1, 0, 1.0),
            (1, 1, 3.0),
            (1, 1, 1.0), // duplicate → summed to 4
            (2, 2, 2.0),
        ];
        let csr = CsrMatrix::from_triplets(3, 3, &triplets).unwrap();
        assert_eq!(csr.nnz(), 5);
        assert_eq!(csr.row_ptr, vec![0, 2, 4, 5]);
        let dense = csr.to_dense();
        assert!((dense[[1, 1]] - 4.0).abs() < 1e-15);

        let from_dense = CsrMatrix::from_dense(&dense).unwrap();
        assert_eq!(from_dense.to_dense(), dense);
    }

    #[test]
    fn test_from_triplets_out_of_bounds() {
        let err = CsrMatrix::from_triplets(2, 2, &[(0, 2, 1.0)]).unwrap_err();
        match err {
            SolverError::InvalidInput(_) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn test_validate_rejects_unsorted_row() {
        let err = CsrMatrix::from_parts(
            2,
            2,
            vec![0, 2, 2],
            vec![1, 0],
            vec![1.0, 2.0],
        )
        .unwrap_err();
        match err {
            SolverError::InvalidInput(_) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn test_diagonal() {
        let a = array![[2.0, 1.0, 0.0], [0.0, 3.0, 0.0], [4.0, 0.0, 5.0]];
        let csr = CsrMatrix::from_dense(&a).unwrap();
        let d = csr.diagonal().unwrap();
        assert_eq!(d, array![2.0, 3.0, 5.0]);
    }

    #[test]
    fn test_empty_matrix() {
        let csr = CsrMatrix::from_triplets(3, 3, &[]).unwrap();
        assert_eq!(csr.nnz(), 0);
        assert_eq!(csr.row_ptr, vec![0, 0, 0, 0]);
    }
}
