pub mod conv;
pub mod error;
pub mod interpolation;
pub mod linear;
pub mod polynomials;
pub mod root;

pub use conv::Convergence;
pub use error::SolverError;
pub use polynomials::poly::Polynomial;
pub use root::RootResult;
