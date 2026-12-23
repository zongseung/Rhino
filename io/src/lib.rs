//! Four disjoint positioned reads into the caller's pinned staging buffer.
//! Three persistent workers per CUDA process. The caller reads the last stripe.
pub use rhino_prefill as prefill;
use std::{
    ffi::c_void,
    io,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Sender, SyncSender},
        OnceLock,
    },
    thread,
};
extern "C" {
    fn pread(fd: i32, dst: *mut c_void, n: usize, offset: i64) -> isize;
}
struct Region {
    fd: i32,
    addr: usize,
    len: usize,
    offset: i64,
}
impl Region {
    fn fill(&self) -> i32 {
        let mut pos = 0;
        while pos < self.len {
            // Each region is exclusively owned until the completion message.
            let n = unsafe {
                pread(
                    self.fd,
                    (self.addr + pos) as *mut c_void,
                    self.len - pos,
                    self.offset + pos as i64,
                )
            };
            if n < 0 {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return e.raw_os_error().unwrap_or(5);
            }
            if n == 0 {
                return 5;
            }
            pos += n as usize;
        }
        0
    }
}
type Job = (Region, Sender<i32>);
static POOL: OnceLock<Vec<SyncSender<Job>>> = OnceLock::new();
static READS: AtomicU64 = AtomicU64::new(0);
fn pool() -> Vec<SyncSender<Job>> {
    let mut workers = Vec::new();
    for i in 0..3 {
        let (tx, rx) = mpsc::sync_channel::<Job>(1);
        let handle = thread::Builder::new()
            .name(format!("ds4-read-{i}"))
            .spawn(move || {
                while let Ok((region, done)) = rx.recv() {
                    let _ = done.send(region.fill());
                }
            });
        if handle.is_ok() {
            workers.push(tx)
        }
    }
    workers
}
#[no_mangle]
pub extern "C" fn ds4_rust_reads() -> u64 {
    READS.load(Ordering::Relaxed)
}
/// # Safety
/// Caller keeps fd open and dst writable and exclusive for bytes until return.
/// No worker may retain a buffer after acknowledging its read.
#[no_mangle]
pub unsafe extern "C" fn ds4_rust_pread(fd: i32, dst: *mut c_void, bytes: u64, offset: u64) -> i32 {
    if fd < 0 {
        return 9;
    }
    if bytes == 0 {
        return 0;
    }
    if dst.is_null()
        || bytes > isize::MAX as u64
        || offset > i64::MAX as u64 - bytes
        || (dst as usize).checked_add(bytes as usize).is_none()
    {
        return 22;
    }
    let total = bytes as usize;
    let step = (total / 4) & !65535;
    let part = |start: usize, len: usize| Region {
        fd,
        addr: dst as usize + start,
        len,
        offset: (offset + start as u64) as i64,
    };
    let workers = POOL.get_or_init(pool);
    let (done, wait) = mpsc::channel();
    let mut count = 0;
    if step > 0 {
        for w in workers {
            if w.send((part(count * step, step), done.clone())).is_err() {
                break;
            }
            count += 1;
        }
    }
    drop(done);
    let mut err = part(count * step, total - count * step).fill();
    // Drain all completions even when the synchronous read or a peer fails.
    for status in wait {
        count -= 1;
        if err == 0 {
            err = status
        }
    }
    if count != 0 {
        return 5;
    }
    if err == 0 {
        READS.fetch_add(1, Ordering::Relaxed);
    }
    err
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs::File, os::fd::AsRawFd};
    #[test]
    fn errors() {
        let mut v = vec![0u8; 2097152];
        let f = File::open("/dev/null").unwrap();
        unsafe {
            assert_eq!(ds4_rust_pread(-1, v.as_mut_ptr().cast(), 1, 0), 9);
            assert_eq!(
                ds4_rust_pread(f.as_raw_fd(), v.as_mut_ptr().cast(), 2097152, 0),
                5
            );
            assert_eq!(
                ds4_rust_pread(f.as_raw_fd(), v.as_mut_ptr().cast(), 1, u64::MAX),
                22
            );
        }
    }
    #[test]
    fn concurrent() {
        let f = File::open("/dev/zero").unwrap();
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut v = vec![1u8; 2097161];
                    assert_eq!(
                        unsafe { ds4_rust_pread(f.as_raw_fd(), v.as_mut_ptr().cast(), 2097161, 0) },
                        0
                    );
                    assert!(v.iter().all(|x| *x == 0));
                });
            }
        });
    }
}

pub mod budget;
mod expert;
mod prefetch;
pub mod spec_model;
mod staging;
