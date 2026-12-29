use crate::SolverError;
use ndarray::{Array1, Array2};

pub struct Plu {
    upper: Array2<f64>,
    lower: Array2<f64>,
    pivot: Vec<usize>,
}

pub enum PluMethod {
    Doolittle,
    Crout,
}

impl Plu {
    pub fn reconstruct_matrix(&self) -> Array2<f64> {
        let c: Array2<f64> = self.lower.dot(&self.upper);
        let n: usize = self.pivot.len();
        let mut a: Array2<f64> = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                a[[self.pivot[i], j]] = c[[i, j]]
            }
        }
        a
    }

    pub fn inverse(&self) -> Result<Array2<f64>, SolverError> {
        let n = self.pivot.len();
        let mut inverse = Array2::<f64>::zeros((n, n));

        let mut d = Array1::<f64>::zeros(n);

        // Loop over n columns of invers, each iteration giveas as result one column of the inverse

        for i in 0..n {
            let mut eye_vector = Array1::<f64>::zeros(n);
            eye_vector[i] = 1.0;

            for j in 0..n {
                let mut inner_sum = 0.0;
                for k in 0..j {
                    inner_sum += self.lower[[j, k]] * d[k];
                }
                d[j] = eye_vector[self.pivot[j]] - inner_sum;
            }
            let mut x = Array1::<f64>::zeros(n);

            for k in (0..n).rev() {
                let mut inner_sum = 0.0;
                for l in k + 1..n {
                    inner_sum += self.upper[[k, l]] * x[l];
                }
                x[k] = (d[k] - inner_sum) / self.upper[[k, k]];
            }
            inverse.column_mut(i).assign(&x);
        }
        Ok(inverse)
    }
}

pub fn doolittle_plu_factor(a: &Array2<f64>) -> Result<Plu, SolverError> {
    if a.shape()[0] != a.shape()[1] {
        return Err(SolverError::InvalidShape(
            "Matrix must be square".to_string(),
        ));
    }

    let mut upper = a.clone();

    let n: usize = a.shape()[0];

    let mut lower: Array2<f64> = Array2::<f64>::eye(n);
    let mut pivot: Vec<usize> = (0..n).collect();

    for k in 0..n {
        // find the pivot element in the k-th column
        let mut max_row = k;
        for i in k + 1..n {
            if upper[[i, k]].abs() > upper[[max_row, k]].abs() {
                max_row = i;
            }
        }
        if max_row != k {
            for j in 0..n {
                upper.swap([k, j], [max_row, j]);
            }
            for j in 0..k {
                lower.swap([k, j], [max_row, j]);
            }
        }
        pivot.swap(k, max_row);

        if upper[[k, k]].abs() < 1e-10 {
            return Err(SolverError::DivisionByZero);
        }

        // forward elimination loop
        for i in k + 1..n {
            let factor = upper[[i, k]] / upper[[k, k]];
            for j in k..n {
                upper[[i, j]] -= factor * upper[[k, j]]
            }
            lower[[i, k]] = factor;
        }
    }
    Ok(Plu {
        upper,
        lower,
        pivot,
    })
}

/// Partial row pivot on `work` only (same rule as Doolittle), updating `pivot`.
fn permute_rows_partial_pivot(
    work: &mut Array2<f64>,
    pivot: &mut [usize],
) -> Result<(), SolverError> {
    let n = work.nrows();
    for k in 0..n {
        let mut max_row = k;
        for i in k + 1..n {
            if work[[i, k]].abs() > work[[max_row, k]].abs() {
                max_row = i;
            }
        }
        if max_row != k {
            for j in 0..n {
                work.swap([k, j], [max_row, j]);
            }
        }
        pivot.swap(k, max_row);
        if work[[k, k]].abs() < 1e-10 {
            return Err(SolverError::DivisionByZero);
        }
    }
    Ok(())
}

pub fn crout_plu_factor(a: &Array2<f64>) -> Result<Plu, SolverError> {
    if a.shape()[0] != a.shape()[1] {
        return Err(SolverError::InvalidShape(
            "Matrix must be square".to_string(),
        ));
    }
    let n: usize = a.shape()[0];
    let mut work = a.clone();
    let mut lower = Array2::<f64>::zeros((n, n));
    let mut upper = Array2::<f64>::eye(n);
    let mut pivot: Vec<usize> = (0..n).collect();

    // Phase 1: build P·A in `work` (row swaps only), same partial-pivot rule as Doolittle.
    permute_rows_partial_pivot(&mut work, &mut pivot)?;

    // Phase 2: Crout factor PA = L·U (no further pivoting).
    for j in 0..n {
        for i in j..n {
            let mut sum = 0.0;
            for k in 0..j {
                sum += lower[[i, k]] * upper[[k, j]];
            }
            lower[[i, j]] = work[[i, j]] - sum;
        }

        if lower[[j, j]].abs() < 1e-10 {
            return Err(SolverError::DivisionByZero);
        }

        for k in j + 1..n {
            let mut sum = 0.0;
            for p in 0..j {
                sum += lower[[j, p]] * upper[[p, k]];
            }
            upper[[j, k]] = (work[[j, k]] - sum) / lower[[j, j]];
        }
    }

    Ok(Plu {
        upper,
        lower,
        pivot,
    })
}

pub fn lu_partial_pivot(
    a: &Array2<f64>,
    b: &Array1<f64>,
    method: PluMethod,
) -> Result<Array1<f64>, SolverError> {
    let plu = match method {
        PluMethod::Doolittle => doolittle_plu_factor(a)?,
        PluMethod::Crout => crout_plu_factor(a)?,
    };

    let n: usize = plu.pivot.len();
    let mut d: Array1<f64> = Array1::<f64>::zeros(n);
    d[0] = b[plu.pivot[0]];
    for i in 1..n {
        let mut inner_sum = 0.0;
        for j in 0..i {
            inner_sum += plu.lower[[i, j]] * d[j];
        }
        d[i] = b[plu.pivot[i]] - inner_sum;
    }

    let mut x: Array1<f64> = Array1::<f64>::zeros(n);

    x[n - 1] = d[n - 1] / plu.upper[[n - 1, n - 1]];

    for i in (0..n - 1).rev() {
        let mut inner_sum = 0.0;
        for j in i + 1..n {
            inner_sum += plu.upper[[i, j]] * x[j];
        }
        x[i] = (d[i] - inner_sum) / plu.upper[[i, i]];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    fn matrices_close(a: &Array2<f64>, b: &Array2<f64>, tol: f64) -> bool {
        a.shape() == b.shape() && a.iter().zip(b.iter()).all(|(a, b)| (a - b).abs() < tol)
    }

    fn vectors_close(a: &Array1<f64>, b: &Array1<f64>, tol: f64) -> bool {
        a.shape() == b.shape() && a.iter().zip(b.iter()).all(|(x, y)| (*x - *y).abs() < tol)
    }

    #[test]
    fn test_doolittle_plu_factor1() {
        let a = Array2::from_shape_vec(
            (3, 3),
            vec![3.0, -0.1, -0.2, 0.1, 7.0, -0.3, 0.3, -0.2, 10.0],
        )
        .unwrap();
        let plu = doolittle_plu_factor(&a).unwrap();

        let upper_expected = Array2::from_shape_vec(
            (3, 3),
            vec![
                3.0,
                -0.1,
                -0.2,
                0.0,
                7.003333333333333,
                -0.29333333333333333,
                0.0,
                0.0,
                10.012041884816753,
            ],
        )
        .unwrap();
        let lower_expected = Array2::from_shape_vec(
            (3, 3),
            vec![1.0, 0.0, 0.0, 0.0333, 1.0, 0.0, 0.1, -0.02713, 1.0],
        )
        .unwrap();

        let c = plu.reconstruct_matrix();

        assert!(matrices_close(&plu.upper, &upper_expected, 1e-4));
        assert!(matrices_close(&plu.lower, &lower_expected, 1e-4));
        assert!(matrices_close(&c, &a, 1e-4));
        assert_eq!(plu.pivot, vec![0, 1, 2]);
    }

    #[test]
    fn test_crout_plu_factor1() {
        let a = array![[4.0, -2.0, 2.0], [2.0, 3.0, -1.0], [-2.0, 3.0, 3.0]];
        let plu = crout_plu_factor(&a).unwrap();
        let c = plu.reconstruct_matrix();
        assert!(matrices_close(&c, &a, 1e-4));
    }

    #[test]
    fn test_crout_plu_factor2() {
        let a = array![[0.0, 2.0, 1.0], [4.0, -2.0, 2.0], [2.0, 3.0, -1.0]];
        let plu = crout_plu_factor(&a).unwrap();
        let c = plu.reconstruct_matrix();
        assert!(matrices_close(&c, &a, 1e-4));
        assert_eq!(plu.pivot, vec![1, 2, 0]);
    }

    #[test]
    fn test_plu_factor2() {
        let a = array![[4.0, -2.0, 2.0], [2.0, 3.0, -1.0], [-2.0, 3.0, 3.0]];
        let plu = doolittle_plu_factor(&a).unwrap();
        let upper_expected = array![[4.0, -2.0, 2.0], [0.0, 4.0, -2.0], [0.0, 0.0, 5.0]];
        let lower_expected = array![[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [-0.5, 0.5, 1.0]];
        let c = plu.reconstruct_matrix();
        assert!(matrices_close(&plu.upper, &upper_expected, 1e-4));
        assert!(matrices_close(&plu.lower, &lower_expected, 1e-4));
        assert!(matrices_close(&c, &a, 1e-4));
        assert_eq!(plu.pivot, vec![0, 1, 2]);
    }

    #[test]
    fn test_plu_factor3() {
        let a = array![[0.0, 2.0, 1.0], [4.0, -2.0, 2.0], [2.0, 3.0, -1.0]];
        let plu = doolittle_plu_factor(&a).unwrap();
        let upper_expected = array![[4.0, -2.0, 2.0], [0.0, 4.0, -2.0], [0.0, 0.0, 2.0]];
        let lower_expected = array![[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.5, 1.0]];
        let c = plu.reconstruct_matrix();
        assert!(matrices_close(&plu.upper, &upper_expected, 1e-4));
        assert!(matrices_close(&plu.lower, &lower_expected, 1e-4));
        assert!(matrices_close(&c, &a, 1e-4));
        assert_eq!(plu.pivot, vec![1, 2, 0]);
    }

    #[test]
    fn test_lu_partial_pivot1() {
        let a = array![[3.0, -0.1, -0.2], [0.1, 7.0, -0.3], [0.3, -0.2, 10.0]];
        let b = array![7.85, -19.3, 71.4];
        let expected_result = array![3.0, -2.5, 7.00003];
        let result = lu_partial_pivot(&a, &b, PluMethod::Doolittle).unwrap();

        assert!(vectors_close(&result, &expected_result, 1e-4));
    }

    #[test]
    fn test_plu_inverse1() {
        let a = array![[3.0, -0.1, -0.2], [0.1, 7.0, -0.3], [0.3, -0.2, 10.0]];
        let plu = doolittle_plu_factor(&a).unwrap();
        let inverse = plu.inverse().unwrap();
        let identity = Array2::<f64>::eye(3);
        let product = a.dot(&inverse);
        assert!(matrices_close(&product, &identity, 1e-4));
    }
}
