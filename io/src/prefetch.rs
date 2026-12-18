//! One outstanding expert range per process. Clear before changing models.
//! No caller-owned allocation is accessed by the background worker.
use std::{
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    sync::{
        mpsc::{sync_channel, Receiver, SyncSender},
        Mutex,
    },
    thread,
};

const PAGE: u64 = 4096;
const MAX: u64 = 32 << 20;

fn span(off: u64, n: u64) -> Option<(u64, u64)> {
    if n == 0 || n > MAX {
        return None;
    }
    let start = off & !(PAGE - 1);
    let end = off.checked_add(n)?.checked_add(PAGE - 1)? & !(PAGE - 1);
    (end <= i64::MAX as u64 && end - start <= MAX).then_some((start, end - start))
}

struct Request {
    fd: OwnedFd,
    start: u64,
    size: u64,
    buffer: Vec<u8>,
}
struct Reply {
    buffer: Vec<u8>,
    aligned: Option<usize>,
}
fn read(mut req: Request) -> Reply {
    let need = (req.size + PAGE - 1) as usize;
    let mut aligned = None;
    let b = &mut req.buffer;
    if b.len() >= need || b.try_reserve_exact(need - b.len()).is_ok() {
        if b.len() < need {
            b.resize(need, 0);
        }
        let pad = b.as_ptr().align_offset(PAGE as usize);
        // The duplicated descriptor retains the original O_DIRECT flags.
        // The buffer is exclusive until all positioned reads have joined.
        // Use this thread directly. Enqueuing speculative work in the
        // foreground stripe pool can stall demand I/O behind a future read.
        let status = crate::Region {
            fd: req.fd.as_raw_fd(),
            addr: b[pad..].as_mut_ptr() as usize,
            len: req.size as usize,
            offset: req.start as i64,
        }
        .fill();
        if status == 0 {
            aligned = Some(pad);
        }
    }
    Reply {
        buffer: req.buffer,
        aligned,
    }
}

struct Worker {
    send: SyncSender<Request>,
    done: Receiver<Reply>,
    key: Option<(u64, u64)>,
    buffer: Vec<u8>,
}
impl Worker {
    fn new() -> Option<Self> {
        let (send, inbox) = sync_channel(1);
        let (outbox, done) = sync_channel(1);
        thread::Builder::new()
            .name("ds4-prefetch".into())
            .spawn(move || {
                while let Ok(job) = inbox.recv() {
                    if outbox.send(read(job)).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            send,
            done,
            key: None,
            buffer: Vec::new(),
        })
    }
    fn finish(&mut self) -> Option<usize> {
        self.key.take()?;
        let reply = self.done.recv().ok()?;
        self.buffer = reply.buffer;
        reply.aligned
    }
}
static STATE: Mutex<Option<Worker>> = Mutex::new(None);
extern "C" {
    fn dup(fd: i32) -> i32;
}

#[no_mangle]
pub extern "C" fn ds4_pf_submit(fd: i32, off: u64, n: u64) -> i32 {
    let Some((start, size)) = span(off, n) else {
        return 0;
    };
    let Ok(mut state) = STATE.try_lock() else {
        return 0;
    };
    if state.is_none() {
        *state = Worker::new();
    }
    let Some(w) = state.as_mut() else { return 0 };
    if w.key.is_some() {
        return 0;
    }
    let raw = unsafe { dup(fd) };
    if raw < 0 {
        return 0;
    }
    let job = Request {
        fd: unsafe { OwnedFd::from_raw_fd(raw) },
        start,
        size,
        buffer: {
            let mut b = std::mem::take(&mut w.buffer);
            // Never transfer a large merged buffer into a single cache line.
            if n == crate::expert::PART as u64 && b.capacity() > crate::expert::PART + 8192 {
                b = Vec::new();
            }
            b
        },
    };
    if w.send.try_send(job).is_err() {
        return 0;
    }
    w.key = Some((off, n));
    1
}

/// # Safety
/// dst must be writable exclusively for n bytes until return. A nonmatching
/// request leaves the pending job intact. A failed read leaves dst untouched.
#[no_mangle]
pub unsafe extern "C" fn ds4_pf_take(off: u64, n: u64, dst: *mut u8) -> i32 {
    if dst.is_null() {
        return 0;
    }
    let Ok(mut state) = STATE.lock() else {
        return 0;
    };
    let Some(w) = state.as_mut() else { return 0 };
    if w.key != Some((off, n)) {
        return 0;
    }
    let Some(pad) = w.finish() else { return 0 };
    let from = pad + (off % PAGE) as usize;
    unsafe {
        std::ptr::copy_nonoverlapping(w.buffer[from..].as_ptr(), dst, n as usize);
    }
    if n == crate::expert::PART as u64 {
        crate::expert::adopt(off, from, &mut w.buffer);
    }
    1
}
#[no_mangle]
pub extern "C" fn ds4_pf_clear() {
    if let Ok(mut state) = STATE.lock() {
        if let Some(w) = state.as_mut() {
            w.finish();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs::File, io::Write};
    #[test]
    fn bounds() {
        assert_eq!(span(4095, 2), Some((0, 8192)));
        assert_eq!(span(4096, MAX), Some((4096, MAX)));
        for (off, n) in [
            (1, MAX),
            (0, 0),
            (u64::MAX, 1),
            (i64::MAX as u64, 1),
            (0, MAX + 1),
        ] {
            assert_eq!(span(off, n), None);
        }
    }
    #[test]
    fn lifecycle() {
        let path = std::env::temp_dir().join(format!("ds4-pf-{}", std::process::id()));
        let mut file = File::options()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        std::fs::remove_file(path).unwrap();
        let data: Vec<u8> = (0..12288).map(|i| (i % 251) as u8).collect();
        file.write_all(&data).unwrap();
        let fd = file.as_raw_fd();
        let mut dst = vec![42u8; 5012];
        assert_eq!(ds4_pf_submit(-1, 0, 1), 0);
        assert_eq!(ds4_pf_submit(fd, 10000, 5012), 1);
        assert_eq!(unsafe { ds4_pf_take(10000, 5012, dst.as_mut_ptr()) }, 0);
        assert!(dst.iter().all(|&b| b == 42));
        assert_eq!(ds4_pf_submit(fd, 17, 5012), 1);
        ds4_pf_clear();
        assert_eq!(unsafe { ds4_pf_take(17, 5012, dst.as_mut_ptr()) }, 0);
        assert_eq!(ds4_pf_submit(fd, 4095, 5012), 1);
        assert_eq!(ds4_pf_submit(fd, 0, 1), 0);
        drop(file);
        assert_eq!(unsafe { ds4_pf_take(4094, 5012, dst.as_mut_ptr()) }, 0);
        assert_eq!(unsafe { ds4_pf_take(4095, 5012, dst.as_mut_ptr()) }, 1);
        assert_eq!(dst, &data[4095..9107]);
        assert_eq!(unsafe { ds4_pf_take(4095, 5012, dst.as_mut_ptr()) }, 0);
    }
}
