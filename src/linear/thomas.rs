use crate::SolverError;
use crate::conv::Convergence;
use crate::linear::LinearResult;
use ndarray::Array1;

/// Thomas algorithm for a tridiagonal system.
///
/// Solves
/// ```text
/// lower[i] * x[i-1] + diag[i] * x[i] + upper[i] * x[i+1] = rhs[i]
/// ```
/// with `lower[0]` and `upper[n-1]` unused (may be any value).
pub fn thomas(
    lower: &[f64],
    diag: &[f64],
    upper: &[f64],
    rhs: &[f64],
) -> Result<LinearResult, SolverError> {
    let n = diag.len();
    if n == 0 {
        return Err(SolverError::InvalidShape(
            "Thomas: empty system".to_string(),
        ));
    }
    if lower.len() != n || upper.len() != n || rhs.len() != n {
        return Err(SolverError::InvalidShape(
            "Thomas: lower, diag, upper, rhs must have the same length".to_string(),
        ));
    }

    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];

    if diag[0].abs() < 1e-15 {
        return Err(SolverError::DivisionByZero);
    }
    c_prime[0] = upper[0] / diag[0];
    d_prime[0] = rhs[0] / diag[0];

    for i in 1..n {
        let denom = diag[i] - lower[i] * c_prime[i - 1];
        if denom.abs() < 1e-15 {
            return Err(SolverError::DivisionByZero);
        }
        c_prime[i] = if i < n - 1 { upper[i] / denom } else { 0.0 };
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom;
    }

    let mut x = Array1::zeros(n);
    x[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }

    // Residual ||T x - rhs|| using original coefficients
    let mut residual_norm = 0.0;
    for i in 0..n {
        let mut ti = diag[i] * x[i];
        if i > 0 {
            ti += lower[i] * x[i - 1];
        }
        if i + 1 < n {
            ti += upper[i] * x[i + 1];
        }
        let r = ti - rhs[i];
        residual_norm += r * r;
    }
    residual_norm = residual_norm.sqrt();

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

    #[test]
    fn test_thomas_3x3() {
        // [2 1 0; 1 2 1; 0 1 2] x = [1,2,3] → solve with dense check
        let lower = [0.0, 1.0, 1.0];
        let diag = [2.0, 2.0, 2.0];
        let upper = [1.0, 1.0, 0.0];
        let rhs = [1.0, 2.0, 3.0];
        let result = thomas(&lower, &diag, &upper, &rhs).unwrap();
        // Manual: from sympy-free verification via residual
        assert!(result.conv.residual_norm < 1e-12);
        let x = &result.x;
        assert!((2.0 * x[0] + 1.0 * x[1] - 1.0).abs() < 1e-10);
        assert!((1.0 * x[0] + 2.0 * x[1] + 1.0 * x[2] - 2.0).abs() < 1e-10);
        assert!((1.0 * x[1] + 2.0 * x[2] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_thomas_identity() {
        let n = 5;
        let lower = vec![0.0; n];
        let diag = vec![1.0; n];
        let upper = vec![0.0; n];
        let rhs = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = thomas(&lower, &diag, &upper, rhs.as_slice().unwrap()).unwrap();
        for i in 0..n {
            assert!((result.x[i] - rhs[i]).abs() < 1e-14);
        }
    }

    #[test]
    fn test_thomas_singular() {
        let lower = [0.0, 1.0];
        let diag = [0.0, 1.0];
        let upper = [1.0, 0.0];
        let rhs = [1.0, 1.0];
        assert!(matches!(
            thomas(&lower, &diag, &upper, &rhs),
            Err(SolverError::DivisionByZero)
        ));
    }
}
