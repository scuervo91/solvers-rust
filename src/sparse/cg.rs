use crate::SolverError;
use crate::conv::Convergence;
use crate::sparse::precond::{apply_precond, Preconditioner};
use crate::sparse::{CsrMatrix, SparseResult};
use ndarray::Array1;

/// Conjugate Gradient for SPD sparse systems `A x = b`.
///
/// Optional left preconditioner `M ≈ A` (Jacobi / ILU(0)). When `precond` is
/// `None`, the identity is used.
pub fn cg(
    a: &CsrMatrix,
    b: &Array1<f64>,
    tol: f64,
    max_iter: usize,
    precond: Option<&dyn Preconditioner>,
) -> Result<SparseResult, SolverError> {
    if a.nrows != a.ncols {
        return Err(SolverError::InvalidShape(
            "CG requires a square matrix".to_string(),
        ));
    }
    if b.len() != a.nrows {
        return Err(SolverError::InvalidShape(
            "CG: matrix and RHS dimension mismatch".to_string(),
        ));
    }
    if tol <= 0.0 {
        return Err(SolverError::InvalidInput(
            "tolerance must be positive".to_string(),
        ));
    }
    if max_iter == 0 {
        return Err(SolverError::InvalidInput(
            "max_iter must be positive".to_string(),
        ));
    }

    let n = a.nrows;
    let mut x = Array1::zeros(n);

    // r = b - A x0 (= b)
    let mut r = b.clone();
    let mut residual_norm = l2_norm(&r);
    if residual_norm < tol {
        return Ok(SparseResult {
            x,
            conv: Convergence {
                iterations: 0,
                nfev: 0,
                residual_norm,
                approx_error: residual_norm,
            },
        });
    }

    let mut z = apply_precond(precond, &r)?;
    let mut p = z.clone();
    let mut rz = dot(&r, &z);

    for iter in 1..=max_iter {
        let ap = a.spmv(&p)?;
        let p_ap = dot(&p, &ap);
        if p_ap.abs() < 1e-30 {
            return Err(SolverError::DivisionByZero);
        }
        let alpha = rz / p_ap;

        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }

        residual_norm = l2_norm(&r);
        if residual_norm < tol {
            return Ok(SparseResult {
                x,
                conv: Convergence {
                    iterations: iter,
                    nfev: iter, // SpMV count
                    residual_norm,
                    approx_error: residual_norm,
                },
            });
        }

        z = apply_precond(precond, &r)?;
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        rz = rz_new;

        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }

    return Err(SolverError::IterativeNotConverged {
        max_iter,
        residual_norm,
    });
}

fn dot(u: &Array1<f64>, v: &Array1<f64>) -> f64 {
    return u.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
}

fn l2_norm(v: &Array1<f64>) -> f64 {
    return v.iter().map(|x| x * x).sum::<f64>().sqrt();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::precond::{IlU0, Jacobi};
    use ndarray::{array, Array1, Array2};

    fn spd_3x3() -> (CsrMatrix, Array1<f64>, Array1<f64>) {
        let a = array![[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]];
        let x_true = array![1.0, 2.0, 3.0];
        let b = a.dot(&x_true);
        (CsrMatrix::from_dense(&a).unwrap(), b, x_true)
    }

    fn laplacian_1d(n: usize) -> CsrMatrix {
        let mut t = Vec::new();
        for i in 0..n {
            t.push((i, i, 2.0));
            if i > 0 {
                t.push((i, i - 1, -1.0));
            }
            if i + 1 < n {
                t.push((i, i + 1, -1.0));
            }
        }
        CsrMatrix::from_triplets(n, n, &t).unwrap()
    }

    /// 2D five-point Laplacian on an n×n grid (Dirichlet → interior unknowns).
    fn laplacian_2d(n: usize) -> CsrMatrix {
        let dim = n * n;
        let mut t = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let p = i * n + j;
                t.push((p, p, 4.0));
                if i > 0 {
                    t.push((p, (i - 1) * n + j, -1.0));
                }
                if i + 1 < n {
                    t.push((p, (i + 1) * n + j, -1.0));
                }
                if j > 0 {
                    t.push((p, i * n + (j - 1), -1.0));
                }
                if j + 1 < n {
                    t.push((p, i * n + (j + 1), -1.0));
                }
            }
        }
        CsrMatrix::from_triplets(dim, dim, &t).unwrap()
    }

    #[test]
    fn test_cg_spd_small() {
        let (a, b, x_true) = spd_3x3();
        let result = cg(&a, &b, 1e-12, 100, None).unwrap();
        for i in 0..3 {
            assert!((result.x[i] - x_true[i]).abs() < 1e-8);
        }
        assert!(result.conv.residual_norm < 1e-10);
    }

    #[test]
    fn test_cg_1d_laplacian() {
        let n = 20;
        let a = laplacian_1d(n);
        let x_true = Array1::from_iter((0..n).map(|i| ((i + 1) as f64 / (n + 1) as f64).sin()));
        let b = a.spmv(&x_true).unwrap();
        let result = cg(&a, &b, 1e-10, 200, None).unwrap();
        for i in 0..n {
            assert!((result.x[i] - x_true[i]).abs() < 1e-7);
        }
    }

    #[test]
    fn test_cg_2d_laplacian() {
        let n = 8;
        let a = laplacian_2d(n);
        let dim = n * n;
        let x_true = Array1::from_iter((0..dim).map(|i| ((i + 1) as f64).sin()));
        let b = a.spmv(&x_true).unwrap();
        let result = cg(&a, &b, 1e-10, 500, None).unwrap();
        for i in 0..dim {
            assert!((result.x[i] - x_true[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_cg_with_jacobi_and_ilu0() {
        let (a, b, x_true) = spd_3x3();
        let jac = Jacobi::new(&a).unwrap();
        let ilu = IlU0::new(&a).unwrap();
        for pre in [None, Some(&jac as &dyn Preconditioner), Some(&ilu)] {
            let result = cg(&a, &b, 1e-12, 100, pre).unwrap();
            for i in 0..3 {
                assert!((result.x[i] - x_true[i]).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn test_cg_zero_rhs() {
        let a = CsrMatrix::from_dense(&Array2::<f64>::eye(3)).unwrap();
        let b = Array1::zeros(3);
        let result = cg(&a, &b, 1e-12, 10, None).unwrap();
        assert_eq!(result.conv.iterations, 0);
        assert!(result.x.iter().all(|&v| v.abs() < 1e-15));
    }

    #[test]
    fn test_cg_not_converged() {
        let a = laplacian_1d(30);
        let b = Array1::ones(30);
        let err = cg(&a, &b, 1e-16, 2, None).unwrap_err();
        assert!(matches!(
            err,
            SolverError::IterativeNotConverged { max_iter: 2, .. }
        ));
    }
}
