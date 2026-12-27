use crate::Polynomial;
use crate::SolverError;
pub mod linear;
//pub mod quadratic;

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

pub struct FittedInterpolator {
    xs: Vec<f64>,
    segments: Vec<Polynomial>,
    policy: ExtrapolationPolicy,
}

impl FittedInterpolator {
    pub fn new(
        xs: Vec<f64>,
        segments: Vec<Polynomial>,
        policy: ExtrapolationPolicy,
    ) -> Result<Self, SolverError> {
        if xs.len() < 2 {
            return Err(SolverError::InvalidInput(
                "xs must have at least 2 elements".to_string(),
            ));
        }
        if xs.windows(2).any(|w| w[0] >= w[1]) {
            return Err(SolverError::InvalidInput(
                "xs must be sorted in ascending order".to_string(),
            ));
        }
        if segments.len() != xs.len() - 1 {
            return Err(SolverError::InvalidInput(
                "segments must have one less element than xs".to_string(),
            ));
        }

        Ok(FittedInterpolator {
            xs,
            segments,
            policy,
        })
    }
}

impl Interpolator for FittedInterpolator {
    fn eval_extrapolation(&self, x: f64, policy: ExtrapolationPolicy) -> Result<f64, SolverError> {
        match policy {
            ExtrapolationPolicy::Clamp => {
                if x < self.xs[0] {
                    Ok(self.segments[0].eval_at(0.0))
                } else {
                    let last_x = self.xs[self.xs.len() - 1];
                    let last_segment = &self.segments[self.segments.len() - 1];
                    Ok(last_segment.eval_at(last_x - self.xs[self.xs.len() - 2]))
                }
            }
            ExtrapolationPolicy::Linear => {
                if x < self.xs[0] {
                    Ok(self.segments[0].eval_at(x - self.xs[0]))
                } else {
                    let i = self.segments.len() - 1;
                    Ok(self.segments[i].eval_at(x - self.xs[i]))
                }
            }
            ExtrapolationPolicy::Error => {
                Err(SolverError::InvalidInput("x is out of range".to_string()))
            }
        }
    }

    fn eval(&self, x: f64) -> Result<f64, SolverError> {
        let min_x = self.xs[0];
        let max_x = self.xs[self.xs.len() - 1];

        if x < min_x || x > max_x {
            return self.eval_extrapolation(x, self.policy);
        }

        let i = self
            .xs
            .partition_point(|&xi| xi <= x)
            .saturating_sub(1)
            .min(self.segments.len() - 1);
        Ok(self.segments[i].eval_at(x - self.xs[i]))
    }
}
