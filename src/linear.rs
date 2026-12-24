use crate::conv::Convergence;
use ndarray::Array1;
pub mod gauss;
pub mod gauss_partial_pivot;
pub mod gauss_scaled_pivot;
pub mod naive_gauss;
pub mod thomas;

pub use thomas::thomas;

#[derive(Debug, Clone, Default)]
pub struct LinearResult {
    pub x: Array1<f64>,
    pub conv: Convergence,
}
