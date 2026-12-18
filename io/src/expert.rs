//! A process-local, single-model cache of immutable Flash Q4_K tensor parts.
//! Call init on every model change, after all outstanding uploads have drained.
use std::{collections::HashMap, sync::Mutex};

pub(super) const PART: usize = 4_718_592;
const EPOCH: u64 = 2048;
static CACHE: Mutex<Option<Cache>> = Mutex::new(None);
struct Line {
    last: u64,
    bytes: Vec<u8>,
    start: usize,
}
struct Cache {
    limit: usize,
    clock: u64,
    padded: bool,
    lines: HashMap<u64, Line>,
    counts: HashMap<u64, u8>,
}
impl Cache {
    fn new(mib: u32) -> Self {
        // Reserve 1 MiB for the two bounded maps at the maximum budget.
        let budget = (mib.min(4096) as usize).saturating_mul(1 << 20);
        // Aligned direct reads can include both a prefix and a suffix.
        // Small test caches keep their original exact-size slot semantics.
        let padded = budget >= 512 << 20;
        let stride = if padded { PART + 8192 } else { PART };
        let limit = budget.min(4095 << 20) / stride;
        Self {
            limit,
            clock: 0,
            padded,
            lines: HashMap::with_capacity(limit),
            counts: HashMap::new(),
        }
    }
    fn valid(&self, off: u64, n: u64) -> bool {
        n != 0
            && n <= (self.limit * PART) as u64
            && n.is_multiple_of(PART as u64)
            && off.checked_add(n).is_some()
    }
    fn observe(&mut self, key: u64) {
        self.clock = self.clock.wrapping_add(1);
        // One request per part. Each retained key consumes at least one
        // count, so at most two epochs of counts can be live at once.
        if self.clock.is_multiple_of(EPOCH) {
            self.counts.retain(|_, n| {
                *n /= 2;
                *n != 0
            });
        }
        let n = self.counts.entry(key).or_default();
        *n = n.saturating_add(1);
    }
    unsafe fn read(&mut self, off: u64, n: u64, dst: *mut u8) -> bool {
        if dst.is_null() || !self.valid(off, n) {
            return false;
        }
        let range = (0..n as usize).step_by(PART);
        let mut complete = true;
        for i in range.clone() {
            let key = off + i as u64;
            self.observe(key);
            if let Some(line) = self.lines.get_mut(&key) {
                line.last = self.clock
            } else {
                complete = false;
            }
        }
        // A miss leaves dst untouched. The caller can issue one file read.
        if !complete {
            return false;
        }
        for i in range {
            let line = &self.lines[&(off + i as u64)];
            unsafe {
                std::ptr::copy_nonoverlapping(line.bytes[line.start..].as_ptr(), dst.add(i), PART)
            };
        }
        true
    }
    fn score(&self, key: u64) -> u8 {
        self.counts.get(&key).copied().unwrap_or(0)
    }
    fn reserve_line(&mut self, key: u64) -> Option<Vec<u8>> {
        if self.limit == 0 || self.lines.contains_key(&key) {
            return None;
        }
        // A first-touch FIFO smaller than VRAM rotates before the same
        // part can miss on GPU again. Sample one in eight cold replacements
        // so some first touches survive a full GPU-cache turnover.
        if self.lines.len() == self.limit && self.score(key) <= 1 {
            let h = (key >> 5).wrapping_mul(0x9e3779b97f4a7c15);
            if h >> 61 != 0 {
                return None;
            }
        }
        let bytes = if self.lines.len() == self.limit {
            let (&victim, _) = self
                .lines
                .iter()
                .min_by_key(|(k, line)| (self.score(**k), line.last))?;
            // Equal frequency favors the new part. Prefetch-only fills
            // have zero frequency until an actual demand read observes them.
            if self.score(key) < self.score(victim) {
                return None;
            }
            let line = self.lines.remove(&victim)?;
            line.bytes
        } else {
            let mut data = Vec::new();
            if data.try_reserve_exact(PART).is_err() {
                return None;
            }
            data
        };
        Some(bytes)
    }
    fn insert(&mut self, key: u64, part: &[u8]) {
        let Some(mut bytes) = self.reserve_line(key) else {
            return;
        };
        bytes.clear();
        bytes.extend_from_slice(part);
        self.lines.insert(
            key,
            Line {
                last: self.clock,
                start: 0,
                bytes,
            },
        );
    }
}

/// A successful take has already copied the bytes to the pinned CUDA stage.
/// Hand the original allocation to the cache and recycle an evicted line.
/// The caller's normal store becomes an idempotent hit on success.
pub(super) fn adopt(key: u64, start: usize, buffer: &mut Vec<u8>) {
    if buffer.capacity() > PART + 8192
        || start.checked_add(PART).is_none_or(|end| end > buffer.len())
    {
        return;
    }
    let Ok(mut state) = CACHE.lock() else { return };
    let Some(cache) = state.as_mut() else { return };
    if !cache.padded || !cache.valid(key, PART as u64) {
        return;
    }
    let Some(recycled) = cache.reserve_line(key) else {
        return;
    };
    let bytes = std::mem::replace(buffer, recycled);
    cache.lines.insert(
        key,
        Line {
            bytes,
            start,
            last: cache.clock,
        },
    );
}

#[no_mangle]
pub extern "C" fn ds4_cache_init(mib: u32) {
    if let Ok(mut state) = CACHE.lock() {
        *state = None;
        if mib >= 5 {
            *state = Some(Cache::new(mib));
        }
    }
}
/// Non-mutating hint. Callers must re-check at read time.
#[no_mangle]
pub extern "C" fn ds4_cache_contains(off: u64, n: u64) -> i32 {
    let Ok(state) = CACHE.lock() else { return 0 };
    let Some(c) = state.as_ref() else { return 0 };
    (c.valid(off, n)
        && (0..n as usize)
            .step_by(PART)
            .all(|i| c.lines.contains_key(&(off + i as u64)))) as i32
}
/// # Safety
/// dst must be exclusively writable for n bytes until this call returns.
#[no_mangle]
pub unsafe extern "C" fn ds4_cache_read(off: u64, n: u64, dst: *mut u8) -> i32 {
    let Ok(mut state) = CACHE.lock() else {
        return 0;
    };
    let Some(c) = state.as_mut() else { return 0 };
    unsafe { c.read(off, n, dst) as i32 }
}
/// # Safety
/// src must contain n readable bytes of the current model at off.
#[no_mangle]
pub unsafe extern "C" fn ds4_cache_store(off: u64, n: u64, src: *const u8) {
    let Ok(mut state) = CACHE.lock() else { return };
    let Some(c) = state.as_mut() else { return };
    if src.is_null() || !c.valid(off, n) {
        return;
    }
    for i in (0..n as usize).step_by(PART) {
        c.insert(off + i as u64, unsafe {
            std::slice::from_raw_parts(src.add(i), PART)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_and_decay() {
        let mut c = Cache::new(9);
        let line = vec![7; PART];
        for key in [1, 1, 2, 2, 3] {
            c.observe(key);
            c.insert(key, &line);
        }
        assert!(!c.lines.contains_key(&3));
        c.observe(3);
        c.insert(3, &line);
        assert!(c.lines.contains_key(&3) && !c.lines.contains_key(&1));
        for k in 10..EPOCH * 3 {
            c.observe(k)
        }
        assert_eq!(c.score(3), 0);
        assert!(c.counts.len() <= 2 * EPOCH as usize);
        assert_eq!(Cache::new(2048).limit, 454);
        assert_eq!(Cache::new(4096).limit, 908);
        assert_eq!(Cache::new(u32::MAX).limit, 908);
        assert!(Cache::new(4096).limit * (PART + 8192) <= 4095 << 20);
    }
    #[test]
    fn ranges_reset_and_partial_miss() {
        let n = PART as u64;
        let mut src = vec![4; PART * 2];
        src[PART..].fill(8);
        let mut dst = vec![9; PART * 2];
        ds4_cache_init(9);
        unsafe {
            ds4_cache_store(32, n, src.as_ptr());
            assert_eq!(ds4_cache_contains(32, n), 1);
            assert_eq!(ds4_cache_contains(32, n * 2), 0);
            assert_eq!(CACHE.lock().unwrap().as_ref().unwrap().clock, 0);
            assert_eq!(ds4_cache_read(32, n * 2, dst.as_mut_ptr()), 0);
            assert!(dst.iter().all(|&v| v == 9));
            ds4_cache_store(32, 2 * n, src.as_ptr());
            assert_eq!(ds4_cache_read(32, n * 2, dst.as_mut_ptr()), 1);
            assert_eq!(dst, src);
            assert_eq!(ds4_cache_read(32, n - 1, dst.as_mut_ptr()), 0);
            assert_eq!(ds4_cache_read(u64::MAX, n, dst.as_mut_ptr()), 0);
            ds4_cache_init(512);
            let mut prefetched = vec![99; PART + 8191];
            prefetched[4032..4032 + PART].fill(71);
            let ptr = prefetched.as_ptr();
            adopt(32, 4032, &mut prefetched);
            assert!(prefetched.is_empty());
            assert_eq!(
                CACHE.lock().unwrap().as_ref().unwrap().lines[&32]
                    .bytes
                    .as_ptr(),
                ptr
            );
            assert_eq!(ds4_cache_read(32, n, dst.as_mut_ptr()), 1);
            assert!(dst[..PART].iter().all(|v| *v == 71));
            ds4_cache_init(0);
            assert_eq!(ds4_cache_read(32, n, dst.as_mut_ptr()), 0);
        }
    }
}
