use crate::root::RootResult;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum SolverError {
    // -- Exiting Errors --
    #[error("f(a) and f(b) must have opposite signs")]
    NoRootInBrackets,

    #[error("Invalid Input: {0}")]
    InvalidInput(String),

    #[error("Failed to converge within {max_iter} iterations")]
    NotConverged { max_iter: usize, result: RootResult },

    #[error("Iterative solver failed to converge within {max_iter} iterations (residual {residual_norm})")]
    IterativeNotConverged {
        max_iter: usize,
        residual_norm: f64,
    },

    #[error("Division by zero")]
    DivisionByZero,

    #[error("Invalid Shape: {0}")]
    InvalidShape(String),
}
