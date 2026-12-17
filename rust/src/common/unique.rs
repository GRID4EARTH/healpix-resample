//! Sorted unique values with the inverse map (as ``np.unique(...,
//! return_inverse=True)``), sorting in parallel.

use rayon::prelude::*;

/// ``(uniq, inverse)``: the sorted distinct values of ``v`` and, for each
/// entry, the position of its value in ``uniq`` (``uniq[inverse[i]] == v[i]``).
pub fn unique_inverse(v: &[u64]) -> (Vec<u64>, Vec<i64>) {
    let n = v.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if let Some(r) = unique_inverse_bitmap(v) {
        return r;
    }
    // Sort the values alone (half the bytes of (value, position) pairs),
    // drop the repeats, then find each entry by binary search, in parallel.
    // Many repeats (neighbourhoods of neighbouring cells) make the distinct
    // values few, and the search table small.
    let mut uniq = v.to_vec();
    uniq.par_sort_unstable();
    uniq.dedup();
    if uniq.len() <= n / 4 {
        let inv: Vec<i64> = v
            .par_iter()
            .with_min_len(4096)
            .map(|x| uniq.binary_search(x).expect("value present") as i64)
            .collect();
        return (uniq, inv);
    }
    drop(uniq);
    unique_inverse_pairs(v)
}

/// Without sorting when the values span a range of at most ``8 n + 2^20``
/// (the cells of one region, in nested numbering): one bit per value of the
/// range, then the rank of each value among the set bits. ``None`` for a
/// wider range.
fn unique_inverse_bitmap(v: &[u64]) -> Option<(Vec<u64>, Vec<i64>)> {
    use std::sync::atomic::{AtomicU64, Ordering};
    let n = v.len();
    let (lo, hi) = v
        .par_iter()
        .with_min_len(1 << 16)
        .fold(|| (u64::MAX, 0u64), |(a, b), &x| (a.min(x), b.max(x)))
        .reduce(|| (u64::MAX, 0u64), |(a, b), (c, d)| (a.min(c), b.max(d)));
    let range = hi - lo;
    if range > 8 * n as u64 + (1 << 20) {
        return None;
    }
    let nwords = (range / 64 + 1) as usize;
    let bits: Vec<AtomicU64> = (0..nwords).map(|_| AtomicU64::new(0)).collect();
    v.par_iter().with_min_len(1 << 14).for_each(|&x| {
        let o = x - lo;
        bits[(o / 64) as usize].fetch_or(1u64 << (o % 64), Ordering::Relaxed);
    });
    let bits: Vec<u64> = bits.into_iter().map(|a| a.into_inner()).collect();
    // number of set bits before each word
    let mut before = Vec::with_capacity(nwords);
    let mut total = 0u64;
    for w in &bits {
        before.push(total);
        total += w.count_ones() as u64;
    }
    let mut uniq = Vec::with_capacity(total as usize);
    for (k, &w) in bits.iter().enumerate() {
        let mut w = w;
        while w != 0 {
            let b = w.trailing_zeros() as u64;
            uniq.push(lo + 64 * k as u64 + b);
            w &= w - 1;
        }
    }
    let inv: Vec<i64> = v
        .par_iter()
        .with_min_len(1 << 14)
        .map(|&x| {
            let o = x - lo;
            let (k, b) = ((o / 64) as usize, o % 64);
            (before[k] + (bits[k] & ((1u64 << b) - 1)).count_ones() as u64) as i64
        })
        .collect();
    Some((uniq, inv))
}

fn unique_inverse_pairs(v: &[u64]) -> (Vec<u64>, Vec<i64>) {
    let n = v.len();
    // (value, position) pairs sorted by value; the position breaks ties, so
    // the order is deterministic and an unstable sort suffices
    let mut pairs: Vec<(u64, u32)> = if n <= u32::MAX as usize {
        v.par_iter().enumerate().map(|(i, &x)| (x, i as u32)).collect()
    } else {
        return unique_inverse_wide(v);
    };
    pairs.par_sort_unstable();
    let mut uniq = Vec::with_capacity(n / 4 + 1);
    let mut rank = vec![0i64; n];
    // rank of each sorted pair, then scattered back (sequential: memory bound)
    let mut last = pairs[0].0;
    uniq.push(last);
    for &(x, i) in pairs.iter() {
        if x != last {
            uniq.push(x);
            last = x;
        }
        rank[i as usize] = (uniq.len() - 1) as i64;
    }
    (uniq, rank)
}

fn unique_inverse_wide(v: &[u64]) -> (Vec<u64>, Vec<i64>) {
    let n = v.len();
    let mut pairs: Vec<(u64, usize)> = v.par_iter().enumerate().map(|(i, &x)| (x, i)).collect();
    pairs.par_sort_unstable();
    let mut uniq = Vec::new();
    let mut rank = vec![0i64; n];
    let mut last = pairs[0].0;
    uniq.push(last);
    for &(x, i) in pairs.iter() {
        if x != last {
            uniq.push(x);
            last = x;
        }
        rank[i] = (uniq.len() - 1) as i64;
    }
    (uniq, rank)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(v: &[u64]) {
        let (u, inv) = unique_inverse(v);
        let mut s = v.to_vec();
        s.sort_unstable();
        s.dedup();
        assert_eq!(u, s);
        for (i, &x) in v.iter().enumerate() {
            assert_eq!(u[inv[i] as usize], x);
        }
    }

    #[test]
    fn matches_definition() {
        check(&[5u64, 3, 5, 9, 3, 3, 0]); // bitmap
        check(&[5u64, 3, u64::MAX, 9, 3, 1 << 40, 0]); // wide range: sort
        check(&[7u64; 100]);
        check(&[0u64, 63, 64, 127, 128, 64]);
    }
}
