//! Compiled kernels of healpix-resample (``healpix_resample._rust``).
//!
//! Laid out per algorithm: ``scan`` (ScanResampler), ``knn`` (neighbour
//! search of the KNN-based resamplers, PSFResampler among them), ``common``
//! (sparse products, sorting and thread pools shared by the algorithms).

mod common;
mod knn;
mod scan;

use common::csr::Csr;
use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

type SolveOut<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Batched ScanResampler solve.
///
/// ``a_*``: CSR of the forward operator (n x k); ``at_*``: CSR of its
/// transpose (k x n). ``path_pos`` (k,): position of each unknown in the
/// order of first crossing along the path (a permutation of 0..k). ``s`` and
/// ``w``: (n, b) values and weights (finite, weights >= 0). Returns ``m``
/// (b, k), ``supported`` (b, k), ``niters`` (b,) and relative residuals (b,).
/// Columns run in parallel when there are several; a single column splits
/// its sparse products over threads.
#[pyfunction]
#[pyo3(signature = (a_indptr, a_indices, a_data, at_indptr, at_indices, at_data, n, k, path_pos, s, w, lam, tol, max_iter, threads=None))]
#[allow(clippy::too_many_arguments)]
fn scan_solve<'py>(
    py: Python<'py>,
    a_indptr: PyReadonlyArray1<'py, i64>,
    a_indices: PyReadonlyArray1<'py, i64>,
    a_data: PyReadonlyArray1<'py, f64>,
    at_indptr: PyReadonlyArray1<'py, i64>,
    at_indices: PyReadonlyArray1<'py, i64>,
    at_data: PyReadonlyArray1<'py, f64>,
    n: usize,
    k: usize,
    path_pos: PyReadonlyArray1<'py, i64>,
    s: PyReadonlyArray2<'py, f64>,
    w: PyReadonlyArray2<'py, f64>,
    lam: f64,
    tol: f64,
    max_iter: usize,
    threads: Option<usize>,
) -> PyResult<SolveOut<'py>> {
    let a = Csr {
        indptr: a_indptr.as_slice()?,
        indices: a_indices.as_slice()?,
        data: a_data.as_slice()?,
        nrows: n,
        ncols: k,
    };
    let at = Csr {
        indptr: at_indptr.as_slice()?,
        indices: at_indices.as_slice()?,
        data: at_data.as_slice()?,
        nrows: k,
        ncols: n,
    };
    a.check().map_err(PyValueError::new_err)?;
    at.check().map_err(PyValueError::new_err)?;
    let pp = path_pos.as_slice()?;
    if pp.len() != k {
        return Err(PyValueError::new_err("path_pos must have k entries"));
    }
    let mut ord = vec![usize::MAX; k];
    let mut pos = vec![0usize; k];
    for (j, &p) in pp.iter().enumerate() {
        if p < 0 || p as usize >= k || ord[p as usize] != usize::MAX {
            return Err(PyValueError::new_err("path_pos must be a permutation of 0..k"));
        }
        ord[p as usize] = j;
        pos[j] = p as usize;
    }
    let sv = s.as_array();
    let wv = w.as_array();
    if sv.shape() != wv.shape() || sv.shape()[0] != n {
        return Err(PyValueError::new_err("s and w must both be (n, b)"));
    }
    let b = sv.shape()[1];

    // Outputs are (b, k): each level writes its own contiguous row, in
    // parallel (a (k, b) layout would need strided writes).
    let mut m = vec![0.0f64; b * k];
    let mut sup = vec![false; b * k];
    let mut niters = vec![0i64; b];
    let mut rel = vec![0.0f64; b];
    let s_flat = s.as_slice().map_err(|_| PyValueError::new_err("s must be C-contiguous"))?;
    let w_flat = w.as_slice().map_err(|_| PyValueError::new_err("w must be C-contiguous"))?;
    let status = py.allow_threads(|| {
        let run = || {
            // levels as contiguous rows: (n, b) -> (b, n), in parallel blocks
            let st = common::transpose::to_rows(s_flat, n, b);
            let wt = common::transpose::to_rows(w_flat, n, b);
            let solve = |j: usize, par: bool, mrow: &mut [f64], srow: &mut [bool], it: &mut i64, rl: &mut f64| {
                let sj = &st[j * n..(j + 1) * n];
                let wj = &wt[j * n..(j + 1) * n];
                let r = scan::solve_column(&a, &at, &ord, &pos, sj, wj, lam, tol, max_iter, par);
                mrow.copy_from_slice(&r.m);
                srow.copy_from_slice(&r.supported);
                *it = r.niter;
                *rl = r.rel;
            };
            if b == 1 {
                solve(0, true, &mut m, &mut sup, &mut niters[0], &mut rel[0]);
            } else {
                m.par_chunks_mut(k)
                    .zip(sup.par_chunks_mut(k))
                    .zip(niters.par_iter_mut().zip(rel.par_iter_mut()))
                    .enumerate()
                    .for_each(|(j, ((mrow, srow), (it, rl)))| solve(j, false, mrow, srow, it, rl));
            }
        };
        common::with_threads(threads, run)
    });
    status.map_err(PyValueError::new_err)?;

    let m = Array2::from_shape_vec((b, k), m).expect("shape");
    let sup = Array2::from_shape_vec((b, k), sup).expect("shape");
    Ok((
        m.into_pyarray(py),
        sup.into_pyarray(py),
        Array1::from(niters).into_pyarray(py),
        Array1::from(rel).into_pyarray(py),
    ))
}

/// Sorted distinct values of ``v`` (uint64) and the position of each entry's
/// value among them: ``np.unique(v, return_inverse=True)``, sorted in
/// parallel.
#[pyfunction]
#[pyo3(signature = (v, threads=None))]
fn unique_inverse<'py>(
    py: Python<'py>,
    v: PyReadonlyArray1<'py, u64>,
    threads: Option<usize>,
) -> PyResult<(Bound<'py, PyArray1<u64>>, Bound<'py, PyArray1<i64>>)> {
    let s = v.as_slice()?;
    let (u, inv) = py
        .allow_threads(|| common::with_threads(threads, || common::unique::unique_inverse(s)))
        .map_err(PyValueError::new_err)?;
    Ok((u.into_pyarray(py), inv.into_pyarray(py)))
}

/// Per-cell sums of the Gaussian weights of the threshold stage of the
/// neighbour search (see ``knn.rs``). ``nb`` (nu, kw): indices into
/// ``xyz_c`` (u, 3); ``inv`` (n,); ``xyz`` (n, 3). Returns (u,).
#[pyfunction]
#[pyo3(signature = (nb, inv, xyz_c, xyz, radius, sigma, threads=None))]
#[allow(clippy::too_many_arguments)]
fn knn_weight_sums<'py>(
    py: Python<'py>,
    nb: PyReadonlyArray2<'py, i64>,
    inv: PyReadonlyArray1<'py, i64>,
    xyz_c: PyReadonlyArray2<'py, f64>,
    xyz: PyReadonlyArray2<'py, f64>,
    radius: f64,
    sigma: f64,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let kw = nb.shape()[1];
    let nu = nb.shape()[0];
    let u = xyz_c.shape()[0];
    let (nb, inv, xyz_c, xyz) = (nb.as_slice()?, inv.as_slice()?, xyz_c.as_slice()?, xyz.as_slice()?);
    if xyz.len() != 3 * inv.len() {
        return Err(PyValueError::new_err("xyz must be (n, 3) with n = len(inv)"));
    }
    if inv.iter().any(|&i| i < 0 || i as usize >= nu) || nb.iter().any(|&c| c < 0 || c as usize >= u) {
        return Err(PyValueError::new_err("index out of range"));
    }
    let sums = py
        .allow_threads(|| common::with_threads(threads, || knn::weight_sums(nb, kw, inv, xyz_c, xyz, radius, sigma)))
        .map_err(PyValueError::new_err)?;
    Ok(sums.into_pyarray(py))
}

/// The ``kk`` nearest kept cells of each sample among its neighbourhood
/// (see ``knn.rs``). Returns distances and kept indices, (t, kk) each.
#[pyfunction]
#[pyo3(signature = (nb, inv, cell_sorted, order, xyz_keep, xyz, radius, kk, threads=None))]
#[allow(clippy::too_many_arguments)]
fn knn_nearest<'py>(
    py: Python<'py>,
    nb: PyReadonlyArray2<'py, i64>,
    inv: PyReadonlyArray1<'py, i64>,
    cell_sorted: PyReadonlyArray1<'py, i64>,
    order: PyReadonlyArray1<'py, i64>,
    xyz_keep: PyReadonlyArray2<'py, f64>,
    xyz: PyReadonlyArray2<'py, f64>,
    radius: f64,
    kk: usize,
    threads: Option<usize>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>)> {
    let ks = nb.shape()[1];
    let nu = nb.shape()[0];
    let (nb, inv) = (nb.as_slice()?, inv.as_slice()?);
    let (cs, ord, xk, x) = (cell_sorted.as_slice()?, order.as_slice()?, xyz_keep.as_slice()?, xyz.as_slice()?);
    let t = inv.len();
    if x.len() != 3 * t || cs.len() != ord.len() || xk.len() != 3 * cs.len() || kk == 0 {
        return Err(PyValueError::new_err("inconsistent shapes"));
    }
    if inv.iter().any(|&i| i < 0 || i as usize >= nu) || ord.iter().any(|&o| o < 0 || o as usize >= cs.len()) {
        return Err(PyValueError::new_err("index out of range"));
    }
    let (d, i) = py
        .allow_threads(|| common::with_threads(threads, || knn::nearest_kept(nb, ks, inv, cs, ord, xk, x, radius, kk)))
        .map_err(PyValueError::new_err)?;
    Ok((
        Array2::from_shape_vec((t, kk), d).expect("shape").into_pyarray(py),
        Array2::from_shape_vec((t, kk), i).expect("shape").into_pyarray(py),
    ))
}

/// Number of threads of rayon's global pool.
#[pyfunction]
fn num_threads() -> usize {
    rayon::current_num_threads()
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scan_solve, m)?)?;
    m.add_function(wrap_pyfunction!(unique_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(knn_weight_sums, m)?)?;
    m.add_function(wrap_pyfunction!(knn_nearest, m)?)?;
    m.add_function(wrap_pyfunction!(num_threads, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
