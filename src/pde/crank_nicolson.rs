use crate::SolverError;
use crate::linear::thomas;
use crate::pde::{Diffusion1d, Diffusion2d};
use crate::sparse::precond::Jacobi;
use crate::sparse::{cg, CsrMatrix};
use ndarray::Array1;

/// Time discretization weight for the diffusion equation.
///
/// - [`TimeScheme::ExplicitEuler`] — θ = 0 (conditionally stable)
/// - [`TimeScheme::ImplicitEuler`] — θ = 1 (unconditionally stable, 1st order)
/// - [`TimeScheme::CrankNicolson`] — θ = 1/2 (unconditionally stable, 2nd order)
///
/// Each step *assembles* `(I + θ Δt L) u^{n+1} = (I − (1−θ) Δt L) u^n` where `L`
/// is the discrete −α∇² operator, then solves the linear system.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeScheme {
    ExplicitEuler,
    ImplicitEuler,
    CrankNicolson,
}

impl TimeScheme {
    pub fn theta(self) -> f64 {
        match self {
            TimeScheme::ExplicitEuler => return 0.0,
            TimeScheme::ImplicitEuler => return 1.0,
            TimeScheme::CrankNicolson => return 0.5,
        }
    }
}

/// Advance a 1D Dirichlet diffusion problem for `n_steps` of size `dt`.
///
/// Homogeneous Dirichlet boundaries `u(0,t)=u(L,t)=0`. Interior values are
/// stored in `u` (length `n_interior`). For θ > 0 the step uses the **Thomas**
/// tridiagonal solver; Explicit Euler updates in place without a linear solve.
pub fn crank_nicolson_1d(
    problem: &Diffusion1d,
    u: &mut Array1<f64>,
    dt: f64,
    n_steps: usize,
    scheme: TimeScheme,
) -> Result<(), SolverError> {
    if u.len() != problem.n_interior {
        return Err(SolverError::InvalidShape(
            "u length must equal n_interior".to_string(),
        ));
    }
    if n_steps == 0 {
        return Ok(());
    }

    let r = problem.fourier(dt)?; // alpha * dt / dx^2
    let theta = scheme.theta();

    // Stability hint for explicit: r <= 1/2
    if matches!(scheme, TimeScheme::ExplicitEuler) && r > 0.5 + 1e-12 {
        return Err(SolverError::InvalidInput(format!(
            "Explicit Euler unstable for r={r} > 1/2; reduce dt or use Crank–Nicolson / Implicit Euler"
        )));
    }

    let n = problem.n_interior;

    if matches!(scheme, TimeScheme::ExplicitEuler) {
        let mut u_new = Array1::zeros(n);
        for _ in 0..n_steps {
            for i in 0..n {
                let left = if i == 0 { 0.0 } else { u[i - 1] };
                let right = if i + 1 == n { 0.0 } else { u[i + 1] };
                u_new[i] = u[i] + r * (left - 2.0 * u[i] + right);
            }
            u.assign(&u_new);
        }
        return Ok(());
    }

    // Implicit / CN: left matrix has lower=−θ r, diag=1+2 θ r, upper=−θ r
    // RHS uses (1-θ): lower contrib +(1-θ)r, diag 1−2(1-θ)r, upper +(1-θ)r
    let a_coef = -theta * r;
    let b_coef = 1.0 + 2.0 * theta * r;
    let c_coef = -theta * r;
    let lower: Vec<f64> = (0..n)
        .map(|i| if i == 0 { 0.0 } else { a_coef })
        .collect();
    let diag = vec![b_coef; n];
    let upper: Vec<f64> = (0..n)
        .map(|i| if i + 1 == n { 0.0 } else { c_coef })
        .collect();

    let one_minus = 1.0 - theta;
    let mut rhs = Array1::zeros(n);

    for _ in 0..n_steps {
        for i in 0..n {
            let left = if i == 0 { 0.0 } else { u[i - 1] };
            let right = if i + 1 == n { 0.0 } else { u[i + 1] };
            rhs[i] = one_minus * r * left
                + (1.0 - 2.0 * one_minus * r) * u[i]
                + one_minus * r * right;
        }
        let solved = thomas(&lower, &diag, &upper, rhs.as_slice().unwrap())?;
        u.assign(&solved.x);
    }

    return Ok(());
}

/// Advance a 2D Dirichlet diffusion problem using Crank–Nicolson (or Implicit
/// Euler) with sparse CG + Jacobi. Explicit Euler is also supported.
pub fn crank_nicolson_2d(
    problem: &Diffusion2d,
    u: &mut Array1<f64>,
    dt: f64,
    n_steps: usize,
    scheme: TimeScheme,
    tol: f64,
    max_iter: usize,
) -> Result<(), SolverError> {
    let dim = problem.n_unknowns();
    if u.len() != dim {
        return Err(SolverError::InvalidShape(
            "u length must equal nx*nx".to_string(),
        ));
    }
    if n_steps == 0 {
        return Ok(());
    }
    if dt <= 0.0 {
        return Err(SolverError::InvalidInput(
            "dt must be positive".to_string(),
        ));
    }

    let dx = problem.dx();
    let lap_scale = problem.alpha / (dx * dx); // multiply integer Laplacian
    let r = lap_scale * dt;
    let theta = scheme.theta();

    if matches!(scheme, TimeScheme::ExplicitEuler) {
        // 2D explicit stability roughly r <= 1/4
        if r > 0.25 + 1e-12 {
            return Err(SolverError::InvalidInput(format!(
                "Explicit Euler 2D unstable for r={r} > 1/4"
            )));
        }
        // L_h ≈ (−Δ)·dx² (positive diagonal). Then u_t = α Δu ⇒ u ← u − r L_h u.
        let lap = problem.laplacian_csr()?;
        let mut u_new = Array1::zeros(dim);
        for _ in 0..n_steps {
            let lu = lap.spmv(u)?;
            for i in 0..dim {
                u_new[i] = u[i] - r * lu[i];
            }
            u.assign(&u_new);
        }
        return Ok(());
    }

    // Build left operator I + θ dt * (alpha/dx²) L_h  and apply RHS similarly.
    let left = scale_shift_laplacian(&problem.laplacian_csr()?, theta * r, 1.0)?;
    let jac = Jacobi::new(&left)?;

    let one_minus = 1.0 - theta;
    for _ in 0..n_steps {
        let rhs = apply_rhs_laplacian(u, &problem.laplacian_csr()?, one_minus * r)?;
        let sol = cg(&left, &rhs, tol, max_iter, Some(&jac))?;
        u.assign(&sol.x);
    }

    return Ok(());
}

fn scale_shift_laplacian(
    lap: &CsrMatrix,
    scale: f64,
    shift: f64,
) -> Result<CsrMatrix, SolverError> {
    // shift * I + scale * L
    let mut triplets = Vec::with_capacity(lap.nnz() + lap.nrows);
    for i in 0..lap.nrows {
        let mut has_diag = false;
        for p in lap.row_range(i) {
            let j = lap.col_idx[p];
            let mut v = scale * lap.values[p];
            if j == i {
                v += shift;
                has_diag = true;
            }
            triplets.push((i, j, v));
        }
        if !has_diag {
            triplets.push((i, i, shift));
        }
    }
    return CsrMatrix::from_triplets(lap.nrows, lap.ncols, &triplets);
}

fn apply_rhs_laplacian(
    u: &Array1<f64>,
    lap: &CsrMatrix,
    scale: f64,
) -> Result<Array1<f64>, SolverError> {
    // (I - scale * L) u
    let lu = lap.spmv(u)?;
    let mut rhs = Array1::zeros(u.len());
    for i in 0..u.len() {
        rhs[i] = u[i] - scale * lu[i];
    }
    return Ok(rhs);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pde::Diffusion1d;

    /// Analytic solution: u(x,t) = sin(π x / L) exp(-alpha (π/L)^2 t), u(0)=u(L)=0.
    fn analytic(x: f64, t: f64, alpha: f64, length: f64) -> f64 {
        let k = std::f64::consts::PI / length;
        (k * x).sin() * (-alpha * k * k * t).exp()
    }

    #[test]
    fn test_cn_1d_matches_analytic() {
        let alpha = 0.1;
        let length = 1.0;
        let n = 40;
        let problem = Diffusion1d::new(alpha, length, n).unwrap();
        let x = problem.interior_x();
        let mut u = x.mapv(|xi| analytic(xi, 0.0, alpha, length));

        let dt = 0.01_f64;
        let t_end = 0.2_f64;
        let n_steps = (t_end / dt).round() as usize;
        crank_nicolson_1d(
            &problem,
            &mut u,
            dt,
            n_steps,
            TimeScheme::CrankNicolson,
        )
        .unwrap();

        let mut max_err = 0.0_f64;
        for i in 0..n {
            let exact = analytic(x[i], t_end, alpha, length);
            max_err = max_err.max((u[i] - exact).abs());
        }
        assert!(max_err < 5e-3, "max error {max_err}");
    }

    #[test]
    fn test_cn_second_order_better_than_implicit_euler() {
        let alpha = 0.05;
        let length = 1.0;
        let n = 50;
        let problem = Diffusion1d::new(alpha, length, n).unwrap();
        let x = problem.interior_x();
        let t_end = 0.25_f64;
        let dt = 0.05_f64;
        let n_steps = (t_end / dt).round() as usize;

        let mut u_cn = x.mapv(|xi| analytic(xi, 0.0, alpha, length));
        let mut u_be = x.mapv(|xi| analytic(xi, 0.0, alpha, length));
        crank_nicolson_1d(
            &problem,
            &mut u_cn,
            dt,
            n_steps,
            TimeScheme::CrankNicolson,
        )
        .unwrap();
        crank_nicolson_1d(
            &problem,
            &mut u_be,
            dt,
            n_steps,
            TimeScheme::ImplicitEuler,
        )
        .unwrap();

        let err = |u: &Array1<f64>| {
            (0..n)
                .map(|i| (u[i] - analytic(x[i], t_end, alpha, length)).abs())
                .fold(0.0_f64, f64::max)
        };
        let err_cn = err(&u_cn);
        let err_be = err(&u_be);
        assert!(
            err_cn < err_be,
            "CN error {err_cn} should beat Implicit Euler {err_be}"
        );
    }

    #[test]
    fn test_explicit_rejects_unstable_dt() {
        let problem = Diffusion1d::new(1.0, 1.0, 10).unwrap();
        let mut u = Array1::ones(10);
        // dx=1/11, r = dt/dx^2; pick dt so r > 0.5
        let dx = problem.dx();
        let dt = 0.6 * dx * dx;
        let err = crank_nicolson_1d(
            &problem,
            &mut u,
            dt,
            1,
            TimeScheme::ExplicitEuler,
        )
        .unwrap_err();
        assert!(matches!(err, SolverError::InvalidInput(_)));
    }

    #[test]
    fn test_cn_stable_for_large_dt_where_explicit_fails() {
        let problem = Diffusion1d::new(1.0, 1.0, 20).unwrap();
        let x = problem.interior_x();
        let mut u = x.mapv(|xi| (std::f64::consts::PI * xi).sin());
        let dx = problem.dx();
        let dt = 2.0 * dx * dx; // r = 2 > 0.5 → explicit unstable; CN OK
        crank_nicolson_1d(
            &problem,
            &mut u,
            dt,
            5,
            TimeScheme::CrankNicolson,
        )
        .unwrap();
        assert!(u.iter().all(|v| v.is_finite()));
        // Homogeneous Dirichlet heat equation → amplitude must decay, stay nonnegative for this mode
        assert!(u.iter().all(|&v| v >= -1e-12));
        assert!(u.iter().cloned().fold(f64::NEG_INFINITY, f64::max) < 1.0);
    }

    #[test]
    fn test_cn_2d_runs_and_decays() {
        let nx = 8;
        let problem = Diffusion2d::new(0.1, nx).unwrap();
        let dim = problem.n_unknowns();
        let dx = problem.dx();
        // sin(π x) sin(π y) mode
        let mut u = Array1::zeros(dim);
        for i in 0..nx {
            for j in 0..nx {
                let x = (i + 1) as f64 * dx;
                let y = (j + 1) as f64 * dx;
                u[i * nx + j] = (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sin();
            }
        }
        let u0_max = u.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        crank_nicolson_2d(
            &problem,
            &mut u,
            0.01,
            10,
            TimeScheme::CrankNicolson,
            1e-10,
            500,
        )
        .unwrap();
        let u1_max = u.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(u1_max < u0_max);
        assert!(u.iter().all(|v| v.is_finite()));
    }
}
