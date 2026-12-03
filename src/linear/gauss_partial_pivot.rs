use crate::SolverError;
use crate::conv::Convergence;
use crate::linear::LinearResult;
use ndarray::{Array1, Array2};

pub fn gauss_partial_pivot(
    a_original: &Array2<f64>,
    b_original: &Array1<f64>,

)->Result<LinearResult, SolverError> {
    let mut a = a_original.clone();
    let mut b = b_original.clone();

    if a.shape()[0] != a.shape()[1] {
        return Err(SolverError::InvalidShape("Matrix must be square".to_string()));
    }
    if a.shape()[0] != b.len() {
        return Err(SolverError::InvalidShape(
            "Matrix and vector must have the same number of rows".to_string(),
        ));
    }

    let n: usize = a.shape()[0];

    let mut x = Array1::zeros(n);

    for k in 0..n {
        // find the pivot element in the k-th column
        let mut max_row = k;
        for i in k + 1..n {
            if a[[i, k]].abs() > a[[max_row, k]].abs() {
                max_row = i;
            }
        }
        if max_row != k {
            for j in 0..n {
                a.swap([k, j], [max_row, j])
            }
        }
        b.swap(k, max_row);

        if a[[k, k]].abs() < 1e-10 {
            return Err(SolverError::DivisionByZero);
        }

        // forward elimination loop 
        for i in k+1..n {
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
        for i in k+1..n {
            sum_b -= a[[k, i]] * x[i];
        }
        x[k] = sum_b / a[[k,k]];
    }

    let residual_norm = {
        let r = a_original.dot(&x) - b_original;
        r.iter().map(|v| v*v).sum::<f64>().sqrt()
    };

    return Ok(LinearResult {
        x,
        conv: Convergence {
            residual_norm,
            iterations: 1,
            nfev: 0,
            approx_error: 0.0,
        }
    });    
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn arr_1() -> (Array2<f64>, Array1<f64>) {
        let a = array![
            [0.0,2.0, 1.0,-1.0],
            [1.0, 1.0, 1.0, 1.0],
            [4.0, -2.0, 1.0, 3.0],
            [2.0, 3.0, -1.0, 2.0],
        ];
        let b = array![0.0, 5.0, 8.0,15.0];
        (a, b)
    }

    #[test]
    fn test_ok_gauss_partial_pivot() {
        let (a, b) = arr_1();
        let result = gauss_partial_pivot(&a, &b).unwrap();
        println!("result: {:?}", result);
        // Chapra 9.5: x = [3, -2.5, 7]
        assert!((result.x[0] - 1.0).abs() < 1e-6);
        assert!((result.x[1] - 2.0).abs() < 1e-6);
        assert!((result.x[2] + 1.0).abs() < 1e-6);
        assert!((result.x[3] - 3.0).abs() < 1e-6);
        assert!(result.conv.residual_norm < 1e-10);
        assert_eq!(result.conv.iterations, 1);
    }
}