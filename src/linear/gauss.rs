pub enum Pivoting {
    None,
    Partial,
    ScaledPartial,
}
use crate::SolverError;
use crate::linear::LinearResult;
use crate::linear::gauss_partial_pivot::gauss_partial_pivot;
use crate::linear::gauss_scaled_pivot::gauss_scaled_pivot;
use crate::linear::naive_gauss::naive_gauss;
use ndarray::{Array1, Array2};

pub fn gauss(
    a: &Array2<f64>,
    b: &Array1<f64>,
    pivoting: Pivoting,
) -> Result<LinearResult, SolverError> {
    match pivoting {
        Pivoting::None => naive_gauss(a, b),
        Pivoting::Partial => gauss_partial_pivot(a, b),
        Pivoting::ScaledPartial => gauss_scaled_pivot(a, b),
    }
}
