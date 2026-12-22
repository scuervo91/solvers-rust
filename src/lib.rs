pub mod conv;
pub mod error;
pub mod linear;
pub mod polynomials;
pub mod root;

pub use conv::Convergence;
pub use error::SolverError;
pub use root::RootResult;
pub use polynomials::poly::Polynomial;
