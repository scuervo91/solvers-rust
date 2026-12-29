use super::ExtrapolationPolicy;
use super::FittedInterpolator;
use crate::Polynomial;
use crate::SolverError;
use ndarray::{Array1, Array2};

#[derive(Default)]
pub struct QuadraticSpline {
    policy: ExtrapolationPolicy,
}

impl QuadraticSpline {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn policy(mut self, policy: ExtrapolationPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn fit_matrix(&self, xs: &[f64], ys: &[f64]) -> Result<FittedInterpolator, SolverError> {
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

        let n = xs.len() -1;
        
        let mut segments = Vec::with_capacity(n);

        let f = ys.to_vec();
        let h: Vec<f64> = xs.windows(2).map(|w| w[1] - w[0]).collect();


        let a = Array2::zeros((2*n, 2*n));
        let rhs = Array1::zeros(2*n);

        let col_b = |i: usize| 2*i;
        let col_c = |i: usize| 2*i + 1;


        let mut row: usize = 0;

        //Block 1: Interpolation (endpoint) conditions

        for i in 0..n {
            a[[row, col_b(i)]] = h[i];
            a[[row, col_c(i)]] = h[i] * h[i];
            rhs[row] = h[i+1] - h[i];
            row += 1;
        };

        //Block 2: Derivative-continuity conditions

        for i in 0..n-1 {
            a[[row, col_b(i)]] = 1.0;
            a[[row, col_b(i+1)]] = -1.0;
            a[[row, col_c(i)]] = 2.0 * h[i];
        };

        //Block 3: **Boundary condition**

        a[[row, col_c(0)]] = 0.0;

        // Solve the system of linear equations

        










        
}