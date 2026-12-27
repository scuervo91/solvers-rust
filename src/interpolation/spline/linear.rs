use super::ExtrapolationPolicy;
use super::FittedInterpolator;
use crate::Polynomial;
use crate::SolverError;

#[derive(Default)]
pub struct LinearSpline {
    policy: ExtrapolationPolicy,
}

impl LinearSpline {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn policy(mut self, policy: ExtrapolationPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn fit(&self, xs: &[f64], ys: &[f64]) -> Result<FittedInterpolator, SolverError> {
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
            let poly = Polynomial::linear(0.0, ys[i], xs[i + 1] - xs[i], ys[i + 1])?;
            segments.push(poly);
        }

        let interpolator = FittedInterpolator::new(xs.to_vec(), segments, self.policy)?;
        Ok(interpolator)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interpolation::spline::Interpolator;

    fn dataset1() -> (Vec<f64>, Vec<f64>) {
        let xs = vec![1000.0, 1500.0, 2500.0, 4000.0, 5000.0];
        let ys = vec![1.10, 1.20, 1.50, 1.35, 1.25];
        (xs, ys)
    }

    #[test]
    fn test_linear_interpolation1() {
        let (xs, ys) = dataset1();

        let interpolator = LinearSpline::new().fit(&xs, &ys).unwrap();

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

        let interpolator = LinearSpline::new()
            .policy(ExtrapolationPolicy::Linear)
            .fit(&xs, &ys)
            .unwrap();

        assert!((interpolator.eval(500.0).unwrap() - 1.0).abs() < 1e-9);
        assert!((interpolator.eval(5500.0).unwrap() - 1.20).abs() < 1e-9);
    }
}
