use crate::SolverError;
use crate::sparse::CsrMatrix;

/// 2D diffusion on the unit square with Dirichlet boundary (interior grid only).
///
/// PDE: `u_t = alpha * (u_xx + u_yy)`.
#[derive(Debug, Clone)]
pub struct Diffusion2d {
    pub alpha: f64,
    /// Interior points per direction (`nx * nx` unknowns).
    pub nx: usize,
}

impl Diffusion2d {
    pub fn new(alpha: f64, nx: usize) -> Result<Self, SolverError> {
        if alpha <= 0.0 {
            return Err(SolverError::InvalidInput(
                "diffusivity alpha must be positive".to_string(),
            ));
        }
        if nx == 0 {
            return Err(SolverError::InvalidInput(
                "nx must be positive".to_string(),
            ));
        }
        return Ok(Self { alpha, nx });
    }

    pub fn dx(&self) -> f64 {
        return 1.0 / (self.nx + 1) as f64;
    }

    pub fn n_unknowns(&self) -> usize {
        return self.nx * self.nx;
    }

    /// Assemble five-point Laplacian CSR (positive definite −Δ with diag 4/dx² style
    /// scaled later by the time scheme). Returns the unscaled integer stencil
    /// with 4 on the diagonal and −1 on neighbors (multiply by `alpha/dx²` outside).
    pub fn laplacian_csr(&self) -> Result<CsrMatrix, SolverError> {
        let n = self.nx;
        let dim = n * n;
        let mut triplets = Vec::with_capacity(dim * 5);
        for i in 0..n {
            for j in 0..n {
                let p = i * n + j;
                triplets.push((p, p, 4.0));
                if i > 0 {
                    triplets.push((p, (i - 1) * n + j, -1.0));
                }
                if i + 1 < n {
                    triplets.push((p, (i + 1) * n + j, -1.0));
                }
                if j > 0 {
                    triplets.push((p, i * n + (j - 1), -1.0));
                }
                if j + 1 < n {
                    triplets.push((p, i * n + (j + 1), -1.0));
                }
            }
        }
        return CsrMatrix::from_triplets(dim, dim, &triplets);
    }
}
