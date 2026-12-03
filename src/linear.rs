use crate::conv::Convergence;
use ndarray::Array1;
pub mod naive_gauss;
pub mod gauss_partial_pivot;

#[derive(Debug, Clone, Default)]
pub struct LinearResult {
    pub x: Array1<f64>,
    pub conv: Convergence,
}
