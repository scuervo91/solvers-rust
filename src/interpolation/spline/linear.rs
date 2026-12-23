use super::ExtrapolationPolicy;
use super::Interpolator;
use crate::Polynomial;
use crate::SolverError;

#[derive(Default)]
pub struct LinearInterpolator {
    policy: ExtrapolationPolicy,
}

impl LinearInterpolator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn policy(mut self, policy: ExtrapolationPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn fit(&self, xs: &[f64], ys: &[f64]) -> Result<FittedLinearInterpolator, SolverError> {
        if xs.len() != ys.len() {
            return Err(SolverError::InvalidInput(
                "xs and ys must have the same length".to_string(),
            ));
        }
        if xs.windows(2).any(|w| w[0] >= w[1]) {
            return Err(SolverError::InvalidInput(
                "xs must be sorted in ascending order".to_string(),
            ));
        }
        let mut segments = Vec::with_capacity(xs.len() - 1);

        for i in 0..xs.len() - 1 {
            let poly = Polynomial::linear(0.0, ys[i], xs[i + 1]-xs[i], ys[i + 1])?;
            segments.push(poly);
        }
        Ok(FittedLinearInterpolator {
            xs: xs.to_vec(),
            segments,
            policy: self.policy,
        })
    }
}

pub struct FittedLinearInterpolator {
    xs: Vec<f64>,
    segments: Vec<Polynomial>,
    policy: ExtrapolationPolicy,
}

impl Interpolator for FittedLinearInterpolator {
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
                    let i = self.segments.len() -1;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn dataset1() -> (Vec<f64>, Vec<f64>) {
        let xs = vec![1000.0, 1500.0, 2500.0, 4000.0, 5000.0];
        let ys = vec![1.10, 1.20, 1.50, 1.35, 1.25];
        (xs, ys)
    }

    #[test]
    fn test_linear_interpolation1() {
        let (xs, ys) = dataset1();

        let interpolator = LinearInterpolator::new().fit(&xs, &ys).unwrap();

        assert_eq!(interpolator.eval(500.0).unwrap(), 1.10);
        assert_eq!(interpolator.eval(1000.0).unwrap(), 1.10);
        assert_eq!(interpolator.eval(1250.0).unwrap(), 1.15);
        assert_eq!(interpolator.eval(1750.0).unwrap(), 1.275);
        assert_eq!(interpolator.eval(2500.0).unwrap(), 1.50);
        assert_eq!(interpolator.eval(3000.0).unwrap(), 1.45);
        assert_eq!(interpolator.eval(5000.0).unwrap(), 1.25);
        assert_eq!(interpolator.eval(6000.0).unwrap(), 1.25);
    }

    #[test]
    fn test_linear_interpolation_extrapolation_linear() {
        let (xs, ys) = dataset1();

        let interpolator = LinearInterpolator::new()
            .policy(ExtrapolationPolicy::Linear)
            .fit(&xs, &ys)
            .unwrap();

        assert!((interpolator.eval(500.0).unwrap() - 1.0).abs() < 1e-9);
        assert!((interpolator.eval(5500.0).unwrap() - 1.20).abs() < 1e-9);
    }
}
