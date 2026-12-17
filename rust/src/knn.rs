//! Kernels of the neighbour search of the KNN-based resamplers (knn.py):
//! the per-cell weight sums of the threshold stage, and the nearest kept
//! cells of each sample. Same formulas as the torch code, one sample at a
//! time, without the (N, ring cells) temporaries.

use rayon::prelude::*;

#[inline]
fn row3(a: &[f64], i: usize) -> [f64; 3] {
    [a[3 * i], a[3 * i + 1], a[3 * i + 2]]
}

/// Sum over the samples of ``exp(-2 d^2 / sigma^2)``, per cell, with ``d =
/// radius * acos(dot)`` from each sample to the centres of the cells of its
/// own cell's neighbourhood. ``nb`` (nu, kw): neighbourhood of each distinct
/// sample cell, as indices into the centres ``xyz_c`` (u, 3); ``inv`` (n,):
/// distinct cell of each sample; ``xyz`` (n, 3): the samples.
///
/// The sums are accumulated sample by sample, in the order of the
/// neighbourhood (as ``scatter_add_`` over the flattened (n, kw) indices).
pub fn weight_sums(
    nb: &[i64],
    kw: usize,
    inv: &[i64],
    xyz_c: &[f64],
    xyz: &[f64],
    radius: f64,
    sigma: f64,
) -> Vec<f64> {
    const BLOCK: usize = 8192; // samples per block: the weights stay in cache
    let n = inv.len();
    let u = xyz_c.len() / 3;
    let s2 = sigma * sigma;
    let mut sums = vec![0.0f64; u];
    let mut w = vec![0.0f64; BLOCK.min(n) * kw];
    for b0 in (0..n).step_by(BLOCK) {
        let b1 = (b0 + BLOCK).min(n);
        let wb = &mut w[..(b1 - b0) * kw];
        // weights of the block in parallel...
        wb.par_chunks_mut(kw).with_min_len(64).enumerate().for_each(|(o, wi)| {
            let i = b0 + o;
            let p = row3(xyz, i);
            let row = &nb[inv[i] as usize * kw..(inv[i] as usize + 1) * kw];
            for (wj, &c) in wi.iter_mut().zip(row) {
                let q = row3(xyz_c, c as usize);
                let dot = (q[0] * p[0] + q[1] * p[1] + q[2] * p[2]).clamp(-1.0, 1.0);
                let d = radius * dot.acos();
                *wj = (-2.0 * (d * d) / s2).exp();
            }
        });
        // ...accumulated in sample order: each thread owns a range of cells
        // and adds the weights that fall in it, so every sum is taken in
        // the same order as a sequential loop
        let wb = &w[..(b1 - b0) * kw];
        let part = u.div_ceil(rayon::current_num_threads().max(1) * 4).max(1 << 12);
        sums.par_chunks_mut(part).enumerate().for_each(|(pi, sp)| {
            let (c0, c1) = (pi * part, pi * part + sp.len());
            for i in b0..b1 {
                let row = &nb[inv[i] as usize * kw..(inv[i] as usize + 1) * kw];
                for (&c, &wj) in row.iter().zip(&wb[(i - b0) * kw..(i - b0 + 1) * kw]) {
                    let c = c as usize;
                    if c >= c0 && c < c1 {
                        sp[c - c0] += wj;
                    }
                }
            }
        });
    }
    sums
}

/// The ``kk`` nearest kept cells of each sample among the cells of its
/// neighbourhood, sorted by distance (ties in distance: neighbourhood order).
///
/// ``nb`` (nu, ks): neighbourhood of each distinct sample cell (HEALPix ids,
/// ``-1`` for none); ``inv`` (t,): distinct cell of each sample;
/// ``cell_sorted`` / ``order`` (k,): the kept cells, sorted, and their index
/// in the kept list; ``xyz_keep`` (k, 3); ``xyz`` (t, 3). Distance: great
/// circle from the chord, ``radius * 2 asin(min(|a - b| / 2, 1))``.
/// Returns distances (``inf`` where fewer than ``kk`` kept cells) and kept
/// indices (``-1`` there), (t, kk) each.
#[allow(clippy::too_many_arguments)]
pub fn nearest_kept(
    nb: &[i64],
    ks: usize,
    inv: &[i64],
    cell_sorted: &[i64],
    order: &[i64],
    xyz_keep: &[f64],
    xyz: &[f64],
    radius: f64,
    kk: usize,
) -> (Vec<f64>, Vec<i64>) {
    let t = inv.len();
    // the kept index of each neighbourhood cell, once per distinct sample cell
    let kept: Vec<i64> = nb
        .par_iter()
        .with_min_len(4096)
        .map(|&c| match cell_sorted.binary_search(&c) {
            Ok(pos) if c >= 0 => order[pos],
            _ => -1,
        })
        .collect();
    let mut d_out = vec![f64::INFINITY; t * kk];
    let mut i_out = vec![-1i64; t * kk];
    d_out
        .par_chunks_mut(kk)
        .zip(i_out.par_chunks_mut(kk))
        .with_min_len(256)
        .enumerate()
        .for_each(|(s, (ds, is_))| {
            let p = row3(xyz, s);
            let row = &kept[inv[s] as usize * ks..(inv[s] as usize + 1) * ks];
            // sorted insertion into the kk slots; a candidate goes after the
            // ones at the same distance (stable)
            let mut filled = 0usize;
            for &j in row {
                let (d, idx) = if j >= 0 {
                    let q = row3(xyz_keep, j as usize);
                    let (dx, dy, dz) = (q[0] - p[0], q[1] - p[1], q[2] - p[2]);
                    let chord = (dx * dx + dy * dy + dz * dz).sqrt();
                    (radius * 2.0 * (chord / 2.0).min(1.0).asin(), j)
                } else {
                    (f64::INFINITY, -1i64)
                };
                if filled == kk && !(d < ds[kk - 1]) {
                    continue;
                }
                let mut at = if filled < kk { filled } else { kk - 1 };
                while at > 0 && d < ds[at - 1] {
                    ds[at] = ds[at - 1];
                    is_[at] = is_[at - 1];
                    at -= 1;
                }
                ds[at] = d;
                is_[at] = idx;
                if filled < kk {
                    filled += 1;
                }
            }
        });
    (d_out, i_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_sorted_and_padded() {
        // three kept cells on the x axis, one sample; neighbourhood has a
        // missing cell (-1) and a cell that is not kept (7)
        let xyz_keep = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let cell_sorted = vec![10i64, 20, 30];
        let order = vec![2i64, 0, 1]; // cell 10 is kept index 2, ...
        let nb = vec![30i64, -1, 10, 7, 20];
        let (d, i) = nearest_kept(&nb, 5, &[0], &cell_sorted, &order, &xyz_keep, &[1.0, 0.0, 0.0], 1.0, 4);
        // sample at kept index 0 (cell 20): distance 0 first
        assert_eq!(i, vec![0, 1, 2, -1]);
        assert_eq!(d[0], 0.0);
        assert!(d[3].is_infinite());
    }
}
