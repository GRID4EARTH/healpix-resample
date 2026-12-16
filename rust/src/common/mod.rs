pub mod csr;
pub mod transpose;
pub mod unique;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Runs ``f`` on a rayon pool of ``threads`` threads (the global pool for
/// ``None`` or 0). Pools are built once per size and kept: building one
/// starts its threads, which would cost more than a small kernel call.
pub fn with_threads<R: Send>(threads: Option<usize>, f: impl FnOnce() -> R + Send) -> Result<R, String> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    match threads {
        Some(t) if t > 0 => {
            let pool = {
                let mut pools = POOLS.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|e| e.to_string())?;
                match pools.get(&t) {
                    Some(p) => p.clone(),
                    None => {
                        let p = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(t).build().map_err(|e| e.to_string())?);
                        pools.insert(t, p.clone());
                        p
                    }
                }
            };
            Ok(pool.install(f))
        }
        _ => Ok(f()),
    }
}
