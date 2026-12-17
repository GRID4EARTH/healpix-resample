//! Cache-friendly transposition of (n, b) row-major arrays.

use rayon::prelude::*;

const BLOCK: usize = 64;

/// The ``b`` columns of a row-major (n, b) array as ``b`` contiguous rows of
/// length ``n`` (a row-major (b, n) array). Columns are handled in blocks of
/// 64, in parallel: each block reads ``n`` short contiguous runs instead of
/// ``n`` scattered values per column.
pub fn to_rows(src: &[f64], n: usize, b: usize) -> Vec<f64> {
    if b == 1 {
        return src.to_vec();
    }
    let mut out = vec![0.0f64; n * b];
    out.par_chunks_mut(BLOCK * n).enumerate().for_each(|(blk, dst)| {
        let j0 = blk * BLOCK;
        let nb = dst.len() / n; // columns in this block
        for i in 0..n {
            let row = &src[i * b + j0..i * b + j0 + nb];
            for (c, &v) in row.iter().enumerate() {
                dst[c * n + i] = v;
            }
        }
    });
    out
}
