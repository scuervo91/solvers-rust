//! PDE time discretizations (finite differences).
//!
//! Crank–Nicolson is a **time-stepping scheme**, not a linear solver: each step
//! assembles a linear system and solves it with Thomas (1D tridiagonal) or a
//! sparse Krylov method (2D).

#![allow(clippy::needless_return)]

pub mod crank_nicolson;
pub mod fd1d;
pub mod fd2d;

pub use crank_nicolson::{crank_nicolson_1d, crank_nicolson_2d, TimeScheme};
pub use fd1d::Diffusion1d;
pub use fd2d::Diffusion2d;
