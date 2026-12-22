use crate::SolverError;
pub mod linear;

#[derive(Default, Debug, Clone, Copy)]
pub enum ExtrapolationPolicy {
    #[default]
    Clamp,
    Linear,
    Error,
}

pub trait Interpolator {
    fn eval(&self, x: f64) -> Result<f64, SolverError>;

    fn eval_extrapolation(&self, x: f64, policy: ExtrapolationPolicy) -> Result<f64, SolverError>;
}
