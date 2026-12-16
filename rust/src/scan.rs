//! ScanResampler solve: damped weighted least squares around the weighted
//! cell mean, one column (level) at a time.
//!
//! For each column with samples s and weights w, and the forward operator A
//! (samples x cells, non-negative, at most two entries per row):
//!
//!   m_ref = (Aᵀ W s) / (Aᵀ w)            on cells with Aᵀ w > 0, else 0
//!   H x = Aᵀ W (s - A m_ref),   H = Aᵀ W A + λ' I,
//!                                λ' = λ · mean over supported cells of diag(Aᵀ W A)
//!   m = m_ref + x
//!
//! This is the algorithm of the torch reference in ``healpix_resample/scan.py``,
//! solved by conjugate gradients preconditioned with the tridiagonal part of H
//! in path order. A row of A couples two consecutive nodes of the path, so H
//! is tridiagonal in the order of first crossing, except where the track
//! comes back to a cell: the preconditioner is then nearly exact and the
//! iteration converges in a few steps. It stops, like the reference, when
//! |residual| <= tol |rhs|.

use crate::common::csr::{dot, Csr};

pub struct ColumnResult {
    pub m: Vec<f64>,
    pub supported: Vec<bool>,
    pub niter: i64,
    pub rel: f64,
}

/// Tridiagonal matrix in path order, factorized (Thomas algorithm).
struct Tridiag {
    /// unknown at path position p
    ord: Vec<usize>,
    /// 1 / pivot at p
    inv_piv: Vec<f64>,
    /// off-diagonal between p and p+1
    e: Vec<f64>,
    /// e[p] / pivot[p]
    l: Vec<f64>,
}

impl Tridiag {
    /// Tridiagonal part of H = Aᵀ W A + λ' I in path order. Unsupported
    /// unknowns get a unit diagonal (they are not coupled to anything).
    fn new(a: &Csr, w: &[f64], lam_eff: f64, supported: &[bool], ord: &[usize], pos: &[usize]) -> Self {
        let k = a.ncols;
        let mut d = vec![0.0; k]; // in path order
        let mut e = vec![0.0; k.saturating_sub(1)];
        for i in 0..a.nrows {
            let wi = w[i];
            if wi == 0.0 {
                continue;
            }
            let (s, t) = (a.indptr[i] as usize, a.indptr[i + 1] as usize);
            for q in s..t {
                let pq = pos[a.indices[q] as usize];
                d[pq] += wi * a.data[q] * a.data[q];
                for r in (q + 1)..t {
                    let pr = pos[a.indices[r] as usize];
                    if pq + 1 == pr || pr + 1 == pq {
                        e[pq.min(pr)] += wi * a.data[q] * a.data[r];
                    }
                }
            }
        }
        for p in 0..k {
            if supported[ord[p]] {
                d[p] += lam_eff;
            } else {
                d[p] = 1.0;
            }
        }
        // Thomas factorization: pivots g[p] = d[p] - e[p-1]² / g[p-1]
        let mut inv_piv = vec![0.0; k];
        let mut l = vec![0.0; k.saturating_sub(1)];
        let mut g_prev = 0.0;
        for p in 0..k {
            let mut g = d[p];
            if p > 0 && g_prev != 0.0 {
                g -= e[p - 1] * e[p - 1] / g_prev;
            }
            if !(g > 0.0) {
                g = if d[p] > 0.0 { d[p] } else { 1.0 }; // safeguard, never expected (H is SPD)
            }
            inv_piv[p] = 1.0 / g;
            if p + 1 < k {
                l[p] = e[p] / g;
            }
            g_prev = g;
        }
        Tridiag { ord: ord.to_vec(), inv_piv, e, l }
    }

    /// z = T⁻¹ r (r, z indexed by unknown).
    fn solve(&self, r: &[f64], z: &mut [f64], y: &mut [f64]) {
        let k = self.ord.len();
        // forward: y[p] = r[p] - l[p-1] y[p-1]
        for p in 0..k {
            let mut v = r[self.ord[p]];
            if p > 0 {
                v -= self.l[p - 1] * y[p - 1];
            }
            y[p] = v;
        }
        // backward: x[p] = (y[p] - e[p] x[p+1]) / g[p]
        let mut next = 0.0;
        for p in (0..k).rev() {
            let mut v = y[p];
            if p + 1 < k {
                v -= self.e[p] * next;
            }
            next = v * self.inv_piv[p];
            z[self.ord[p]] = next;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve_column(
    a: &Csr,
    at: &Csr,
    ord: &[usize],
    pos: &[usize],
    s: &[f64],
    w: &[f64],
    lam: f64,
    tol: f64,
    max_iter: usize,
    par: bool,
) -> ColumnResult {
    let n = a.nrows;
    let k = a.ncols;
    let mut sup = vec![0.0; k];
    at.matvec(w, &mut sup, par);
    let ws: Vec<f64> = w.iter().zip(s).map(|(wi, si)| wi * si).collect();
    let mut m_ref = vec![0.0; k];
    at.matvec(&ws, &mut m_ref, par);
    let supported: Vec<bool> = sup.iter().map(|&v| v > 0.0).collect();
    for j in 0..k {
        m_ref[j] = if supported[j] { m_ref[j] / sup[j] } else { 0.0 };
    }
    // rhs = Aᵀ W (s - A m_ref)
    let mut t = vec![0.0; n];
    a.matvec(&m_ref, &mut t, par);
    for i in 0..n {
        t[i] = w[i] * (s[i] - t[i]);
    }
    let mut res = vec![0.0; k];
    at.matvec(&t, &mut res, par);
    // damping relative to the mean diagonal of Aᵀ W A
    let mut diag = vec![0.0; k];
    at.matvec_sq(w, &mut diag, par);
    let nsup = supported.iter().filter(|&&b| b).count();
    let mean_diag = if nsup > 0 {
        diag.iter().zip(&supported).filter(|(_, &b)| b).map(|(d, _)| d).sum::<f64>() / nsup as f64
    } else {
        1.0
    };
    let lam_eff = lam * mean_diag;

    let mut x = vec![0.0; k];
    let mut rr = dot(&res, &res, par);
    let bnorm = rr.sqrt();
    let limit = tol * bnorm;
    let mut niter = 0i64;
    if bnorm > 0.0 {
        let pre = Tridiag::new(a, w, lam_eff, &supported, ord, pos);
        let mut y = vec![0.0; k];
        let mut z = vec![0.0; k];
        pre.solve(&res, &mut z, &mut y);
        let mut p = z.clone();
        let mut rz = dot(&res, &z, par);
        let mut ap = vec![0.0; k];
        for it in 1..=max_iter {
            a.matvec(&p, &mut t, par);
            for i in 0..n {
                t[i] *= w[i];
            }
            at.matvec(&t, &mut ap, par);
            for j in 0..k {
                ap[j] += if supported[j] { lam_eff * p[j] } else { 0.0 };
            }
            let pap = dot(&p, &ap, par);
            niter = it as i64;
            if !(pap > 0.0) {
                break;
            }
            let alpha = rz / pap;
            for j in 0..k {
                x[j] += alpha * p[j];
                res[j] -= alpha * ap[j];
            }
            rr = dot(&res, &res, par);
            if rr.sqrt() <= limit {
                break;
            }
            pre.solve(&res, &mut z, &mut y);
            let rz_new = dot(&res, &z, par);
            let beta = if rz > 0.0 { rz_new / rz } else { 0.0 };
            for j in 0..k {
                p[j] = z[j] + beta * p[j];
            }
            rz = rz_new;
        }
    }
    for j in 0..k {
        x[j] += m_ref[j];
    }
    let rel = if bnorm > 0.0 { rr.sqrt() / bnorm } else { 0.0 };
    ColumnResult { m: x, supported, niter, rel }
}
