use crate::SolverError;
use crate::conv::Convergence;
use crate::linear::LinearResult;
use ndarray::{Array1, Array2, Axis};

pub fn gauss_scaled_pivot(
    a_original: &Array2<f64>,
    b_original: &Array1<f64>,
) -> Result<LinearResult, SolverError> {
    let mut a = a_original.clone();
    let mut b = b_original.clone();

    if a.shape()[0] != a.shape()[1] {
        return Err(SolverError::InvalidShape(
            "Matrix must be square".to_string(),
        ));
    }
    if a.shape()[0] != b.len() {
        return Err(SolverError::InvalidShape(
            "Matrix and vector must have the same number of rows".to_string(),
        ));
    }

    let n: usize = a.shape()[0];

    let mut x = Array1::zeros(n);

    let mut scales = a.fold_axis(Axis(1), 0.0, |&acc: &f64, &x| acc.max(x.abs()));

    if scales.iter().any(|&t| t == 0.0) {
        return Err(SolverError::DivisionByZero);
    }

    for k in 0..n {
        // find the pivot element in the k-th column
        let mut max_row = k;
        for i in k + 1..n {
            let ri = a[[i, k]].abs() / scales[i];
            let rmax = a[[max_row, k]].abs() / scales[max_row];

            if ri > rmax {
                max_row = i;
            }
        }
        if max_row != k {
            for j in 0..n {
                a.swap([k, j], [max_row, j])
            }
        }
        b.swap(k, max_row);
        scales.swap(k, max_row);

        if a[[k, k]].abs() < 1e-10 {
            return Err(SolverError::DivisionByZero);
        }

        // forward elimination loop
        for i in k + 1..n {
            let factor = a[[i, k]] / a[[k, k]];
            for j in k..n {
                a[[i, j]] -= factor * a[[k, j]]
            }
            b[i] -= factor * b[k]
        }
    }

    // backward substitution loop
    for k in (0..n).rev() {
        let mut sum_b = b[k];
        for i in k + 1..n {
            sum_b -= a[[k, i]] * x[i];
        }
        x[k] = sum_b / a[[k, k]];
    }

    let residual_norm = {
        let r = a_original.dot(&x) - b_original;
        r.iter().map(|v| v * v).sum::<f64>().sqrt()
    };

    return Ok(LinearResult {
        x,
        conv: Convergence {
            residual_norm,
            iterations: 1,
            nfev: 0,
            approx_error: 0.0,
        },
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn chapra_4x4() -> (Array2<f64>, Array1<f64>) {
        // Zero pivot in A[0,0]: needs pivoting; solution x = [1, 2, -1, 3]
        let a = array![
            [0.0, 2.0, 1.0, -1.0],
            [1.0, 1.0, 1.0, 1.0],
            [4.0, -2.0, 1.0, 3.0],
            [2.0, 3.0, -1.0, 2.0],
        ];
        let b = array![0.0, 5.0, 8.0, 15.0];
        (a, b)
    }

    fn chapra_35() -> (Array2<f64>, Array1<f64>) {
        // Chapra 9.5 (E9.5.1–3); x = [3, -2.5, 7]
        let a = array![[3.0, -0.1, -0.2], [0.1, 7.0, -0.3], [0.3, -0.2, 10.0]];
        let b = array![7.85, -19.3, 71.4];
        (a, b)
    }

    #[test]
    fn test_ok_gauss_scaled_pivot_4x4() {
        let (a, b) = chapra_4x4();
        let result = gauss_scaled_pivot(&a, &b).unwrap();
        assert!((result.x[0] - 1.0).abs() < 1e-6);
        assert!((result.x[1] - 2.0).abs() < 1e-6);
        assert!((result.x[2] + 1.0).abs() < 1e-6);
        assert!((result.x[3] - 3.0).abs() < 1e-6);
        assert!(result.conv.residual_norm < 1e-10);
    }

    #[test]
    fn test_ok_gauss_scaled_pivot_chapra_35() {
        let (a, b) = chapra_35();
        let result = gauss_scaled_pivot(&a, &b).unwrap();
        assert!((result.x[0] - 3.0).abs() < 1e-6);
        assert!((result.x[1] + 2.5).abs() < 1e-6);
        assert!((result.x[2] - 7.0).abs() < 1e-6);
        assert!(result.conv.residual_norm < 1e-10);
    }

    #[test]
    fn test_scaled_pivot_varying_row_magnitudes() {
        // Rows have very different ∞-norms; pivot uses |a[i,k]|/scale[i], not |a[i,k]| alone.
        let x_true = array![1.0, -2.0, 3.0];
        let a = array![[1e8, 1e8, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 1e-6],];
        let b = a.dot(&x_true);
        let result = gauss_scaled_pivot(&a, &b).unwrap();
        for i in 0..3 {
            assert!((result.x[i] - x_true[i]).abs() < 1e-4);
        }
        assert!(result.conv.residual_norm < 1e-4);
    }
}
