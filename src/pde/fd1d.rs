use crate::SolverError;
use ndarray::Array1;

/// 1D diffusion / pressure diffusivity on `[0, length]` with Dirichlet ends.
///
/// PDE: `u_t = alpha * u_xx`.
#[derive(Debug, Clone)]
pub struct Diffusion1d {
    pub alpha: f64,
    pub length: f64,
    /// Number of *interior* unknowns (boundaries are Dirichlet).
    pub n_interior: usize,
}

impl Diffusion1d {
    pub fn new(alpha: f64, length: f64, n_interior: usize) -> Result<Self, SolverError> {
        if alpha <= 0.0 {
            return Err(SolverError::InvalidInput(
                "diffusivity alpha must be positive".to_string(),
            ));
        }
        if length <= 0.0 {
            return Err(SolverError::InvalidInput(
                "length must be positive".to_string(),
            ));
        }
        if n_interior == 0 {
            return Err(SolverError::InvalidInput(
                "n_interior must be positive".to_string(),
            ));
        }
        return Ok(Self {
            alpha,
            length,
            n_interior,
        });
    }

    pub fn dx(&self) -> f64 {
        return self.length / (self.n_interior + 1) as f64;
    }

    /// Grid abscissae for interior nodes: `x_i = i * dx`, `i = 1..n`.
    pub fn interior_x(&self) -> Array1<f64> {
        let dx = self.dx();
        return Array1::from_iter((1..=self.n_interior).map(|i| i as f64 * dx));
    }

    /// Fourier number piece `r = alpha * dt / dx^2` (full, not half).
    pub fn fourier(&self, dt: f64) -> Result<f64, SolverError> {
        if dt <= 0.0 {
            return Err(SolverError::InvalidInput(
                "dt must be positive".to_string(),
            ));
        }
        let dx = self.dx();
        return Ok(self.alpha * dt / (dx * dx));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_diffusion1d_rejects_bad_input() {
        assert!(Diffusion1d::new(0.0, 1.0, 10).is_err());
        assert!(Diffusion1d::new(1.0, -1.0, 10).is_err());
        assert!(Diffusion1d::new(1.0, 1.0, 0).is_err());
    }
}
