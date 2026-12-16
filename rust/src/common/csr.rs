//! Compressed sparse rows, borrowed from NumPy arrays.

use rayon::prelude::*;

/// Rows above which a single product is split over threads.
pub const PAR_ROWS: usize = 32_768;

#[derive(Clone, Copy)]
pub struct Csr<'a> {
    pub indptr: &'a [i64],
    pub indices: &'a [i64],
    pub data: &'a [f64],
    pub nrows: usize,
    pub ncols: usize,
}

impl<'a> Csr<'a> {
    pub fn check(&self) -> Result<(), String> {
        if self.indptr.len() != self.nrows + 1 {
            return Err("indptr length must be nrows + 1".into());
        }
        let nnz = *self.indptr.last().unwrap_or(&0) as usize;
        if self.indices.len() < nnz || self.data.len() < nnz {
            return Err("indices and data must hold indptr[-1] entries".into());
        }
        if self.indptr.windows(2).any(|w| w[1] < w[0]) || self.indptr[0] != 0 {
            return Err("indptr must start at 0 and be non-decreasing".into());
        }
        if self.indices[..nnz].iter().any(|&j| j < 0 || j as usize >= self.ncols) {
            return Err("column index out of range".into());
        }
        Ok(())
    }

    #[inline]
    fn row(&self, i: usize, x: &[f64], f: impl Fn(f64) -> f64) -> f64 {
        let (a, b) = (self.indptr[i] as usize, self.indptr[i + 1] as usize);
        let mut acc = 0.0;
        for k in a..b {
            acc += f(self.data[k]) * x[self.indices[k] as usize];
        }
        acc
    }

    /// y = M x (``par``: split the rows over threads).
    pub fn matvec(&self, x: &[f64], y: &mut [f64], par: bool) {
        if par && self.nrows >= PAR_ROWS {
            y.par_iter_mut().enumerate().for_each(|(i, yi)| *yi = self.row(i, x, |v| v));
        } else {
            for (i, yi) in y.iter_mut().enumerate() {
                *yi = self.row(i, x, |v| v);
            }
        }
    }

    /// y = (M ∘ M) x, the squared entries.
    pub fn matvec_sq(&self, x: &[f64], y: &mut [f64], par: bool) {
        if par && self.nrows >= PAR_ROWS {
            y.par_iter_mut().enumerate().for_each(|(i, yi)| *yi = self.row(i, x, |v| v * v));
        } else {
            for (i, yi) in y.iter_mut().enumerate() {
                *yi = self.row(i, x, |v| v * v);
            }
        }
    }
}

pub fn dot(a: &[f64], b: &[f64], par: bool) -> f64 {
    if par && a.len() >= PAR_ROWS {
        a.par_iter().zip(b.par_iter()).map(|(x, y)| x * y).sum()
    } else {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
}
