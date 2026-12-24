use crate::SolverError;
use crate::conv::Convergence;
use crate::sparse::precond::{apply_precond, Preconditioner};
use crate::sparse::{CsrMatrix, SparseResult};
use ndarray::Array1;

/// BiCGSTAB for nonsymmetric sparse systems `A x = b`.
///
/// Optional left preconditioner. When `precond` is `None`, the identity is used.
pub fn bicgstab(
    a: &CsrMatrix,
    b: &Array1<f64>,
    tol: f64,
    max_iter: usize,
    precond: Option<&dyn Preconditioner>,
) -> Result<SparseResult, SolverError> {
    if a.nrows != a.ncols {
        return Err(SolverError::InvalidShape(
            "BiCGSTAB requires a square matrix".to_string(),
        ));
    }
    if b.len() != a.nrows {
        return Err(SolverError::InvalidShape(
            "BiCGSTAB: matrix and RHS dimension mismatch".to_string(),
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

    // r = b - A x0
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

    let r_hat = r.clone();
    let mut rho = 1.0_f64;
    let mut alpha = 1.0_f64;
    let mut omega = 1.0_f64;
    let mut v = Array1::zeros(n);
    let mut p = Array1::zeros(n);

    for iter in 1..=max_iter {
        let rho_new = dot(&r_hat, &r);
        if rho_new.abs() < 1e-30 {
            return Err(SolverError::DivisionByZero);
        }
        let beta = (rho_new / rho) * (alpha / omega);
        rho = rho_new;

        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }

        let y = apply_precond(precond, &p)?;
        v = a.spmv(&y)?;
        let rhat_v = dot(&r_hat, &v);
        if rhat_v.abs() < 1e-30 {
            return Err(SolverError::DivisionByZero);
        }
        alpha = rho / rhat_v;

        let mut s = Array1::zeros(n);
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }

        let s_norm = l2_norm(&s);
        if s_norm < tol {
            for i in 0..n {
                x[i] += alpha * y[i];
            }
            // Refresh residual for reporting
            let ax = a.spmv(&x)?;
            residual_norm = l2_norm_diff(b, &ax);
            return Ok(SparseResult {
                x,
                conv: Convergence {
                    iterations: iter,
                    nfev: iter * 2,
                    residual_norm,
                    approx_error: residual_norm,
                },
            });
        }

        let z = apply_precond(precond, &s)?;
        let t = a.spmv(&z)?;
        let t_t = dot(&t, &t);
        if t_t.abs() < 1e-30 {
            return Err(SolverError::DivisionByZero);
        }
        omega = dot(&t, &s) / t_t;
        if omega.abs() < 1e-30 {
            return Err(SolverError::DivisionByZero);
        }

        for i in 0..n {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }

        residual_norm = l2_norm(&r);
        if residual_norm < tol {
            return Ok(SparseResult {
                x,
                conv: Convergence {
                    iterations: iter,
                    nfev: iter * 2,
                    residual_norm,
                    approx_error: residual_norm,
                },
            });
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

fn l2_norm_diff(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    return a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::cg;
    use crate::sparse::precond::{IlU0, Jacobi};
    use ndarray::{array, Array1};

    fn nonsymmetric_convection_diffusion(n: usize, peclet: f64) -> CsrMatrix {
        // -u_xx + peclet * u_x  (central diffusion, upwind convection) → nonsymmetric
        let dx = 1.0 / (n + 1) as f64;
        let diff = 1.0 / (dx * dx);
        let conv = peclet / dx;
        let mut t = Vec::new();
        for i in 0..n {
            // upwind for positive velocity: -conv * (u_i - u_{i-1})/dx already folded
            let left = -diff - conv;
            let diag = 2.0 * diff + conv;
            let right = -diff;
            t.push((i, i, diag));
            if i > 0 {
                t.push((i, i - 1, left));
            }
            if i + 1 < n {
                t.push((i, i + 1, right));
            }
        }
        CsrMatrix::from_triplets(n, n, &t).unwrap()
    }

    #[test]
    fn test_bicgstab_nonsymmetric() {
        let n = 25;
        let a = nonsymmetric_convection_diffusion(n, 5.0);
        let x_true = Array1::from_iter((0..n).map(|i| ((i + 1) as f64 / (n + 1) as f64).sin()));
        let b = a.spmv(&x_true).unwrap();
        let result = bicgstab(&a, &b, 1e-10, 200, None).unwrap();
        for i in 0..n {
            assert!(
                (result.x[i] - x_true[i]).abs() < 1e-6,
                "i={i}: {} vs {}",
                result.x[i],
                x_true[i]
            );
        }
    }

    #[test]
    fn test_bicgstab_on_spd_matches_cg() {
        let a = array![[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]];
        let csr = CsrMatrix::from_dense(&a).unwrap();
        let x_true = array![1.0, -1.0, 0.5];
        let b = a.dot(&x_true);
        let cg_res = cg(&csr, &b, 1e-12, 50, None).unwrap();
        let bi_res = bicgstab(&csr, &b, 1e-12, 50, None).unwrap();
        for i in 0..3 {
            assert!((cg_res.x[i] - x_true[i]).abs() < 1e-8);
            assert!((bi_res.x[i] - x_true[i]).abs() < 1e-8);
        }
    }

    #[test]
    fn test_bicgstab_with_preconditioners() {
        let n = 20;
        let a = nonsymmetric_convection_diffusion(n, 2.0);
        let x_true = Array1::from_iter((0..n).map(|i| (i as f64 + 1.0).cos()));
        let b = a.spmv(&x_true).unwrap();
        let jac = Jacobi::new(&a).unwrap();
        let ilu = IlU0::new(&a).unwrap();

        let plain = bicgstab(&a, &b, 1e-10, 300, None).unwrap();
        let with_jac = bicgstab(&a, &b, 1e-10, 300, Some(&jac)).unwrap();
        let with_ilu = bicgstab(&a, &b, 1e-10, 300, Some(&ilu)).unwrap();

        for res in [&plain, &with_jac, &with_ilu] {
            for i in 0..n {
                assert!((res.x[i] - x_true[i]).abs() < 1e-6);
            }
        }
        assert!(with_jac.conv.iterations <= plain.conv.iterations + 2);
        assert!(with_ilu.conv.iterations <= with_jac.conv.iterations + 2);
    }

    #[test]
    fn test_bicgstab_not_converged() {
        let a = nonsymmetric_convection_diffusion(20, 3.0);
        let b = Array1::ones(20);
        let err = bicgstab(&a, &b, 1e-16, 1, None).unwrap_err();
        assert!(matches!(err, SolverError::IterativeNotConverged { .. }));
    }
}
