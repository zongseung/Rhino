//! Submit one exact routed weight range to a persistent I/O lane.
//! The GPU owner joins the ticket before touching or recycling the pinned slot.
use super::{pool, Region, POOL};
use std::{ffi::c_void, sync::mpsc};

use std::os::fd::{AsRawFd, BorrowedFd, OwnedFd};
type Ticket = (mpsc::Receiver<i32>, OwnedFd);

/// # Safety
/// Pass an open descriptor at submission and keep the destination
/// exclusively writable and alive until rihno_stage_join returns.
#[no_mangle]
pub unsafe extern "C" fn rihno_stage_read(
    lane: u32,
    fd: i32,
    dst: *mut c_void,
    bytes: usize,
    offset: u64,
) -> *mut c_void {
    if fd < 0
        || dst.is_null()
        || bytes == 0
        || bytes > isize::MAX as usize
        || offset > i64::MAX as u64 - bytes as u64
        || (dst as usize).checked_add(bytes).is_none()
    {
        return std::ptr::null_mut();
    }
    let Some(worker) = POOL.get_or_init(pool).get(lane as usize) else {
        return std::ptr::null_mut();
    };
    // A fallback on another range may disable direct I/O and close the original fd.
    let Ok(owned) = (unsafe { BorrowedFd::borrow_raw(fd) }).try_clone_to_owned() else {
        return std::ptr::null_mut();
    };
    let (done, rx) = mpsc::channel();
    let read = Region {
        fd: owned.as_raw_fd(),
        addr: dst as usize,
        len: bytes,
        offset: offset as i64,
    };
    if worker.try_send((read, done)).is_err() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new((rx, owned))).cast()
}

/// # Safety
/// Consume a non-null ticket exactly once on the submitting thread.
#[no_mangle]
pub unsafe extern "C" fn rihno_stage_join(ticket: *mut c_void) -> i32 {
    if ticket.is_null() {
        return 0;
    }
    let rx = unsafe { Box::from_raw(ticket.cast::<Ticket>()) };
    i32::from(matches!(rx.0.recv(), Ok(0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;

    #[test]
    fn lanes_join_in_reverse_order_after_close() {
        let file = File::open("src/staging.rs").unwrap();
        let data = include_bytes!("staging.rs");
        let mut buf = [[0u8; 64]; 3];
        let mut tickets = Vec::new();
        for (i, slot) in buf.iter_mut().enumerate() {
            let mut ticket = std::ptr::null_mut();
            for _ in 0..100 {
                ticket = unsafe {
                    rihno_stage_read(
                        i as u32,
                        file.as_raw_fd(),
                        slot.as_mut_ptr().cast(),
                        slot.len(),
                        (i * 71) as u64,
                    )
                };
                if !ticket.is_null() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(!ticket.is_null());
            tickets.push(ticket);
        }
        drop(file);
        for t in tickets.into_iter().rev() {
            assert_eq!(unsafe { rihno_stage_join(t) }, 1);
        }
        for (i, slot) in buf.iter().enumerate() {
            assert_eq!(&slot[..], &data[i * 71..i * 71 + slot.len()]);
        }
    }

    #[test]
    fn reject_invalid_or_incomplete_ranges() {
        let file = File::open("src/staging.rs").unwrap();
        let fd = file.as_raw_fd();
        let mut buf = [0u8; 64];
        let dst = buf.as_mut_ptr().cast();
        unsafe {
            assert!(rihno_stage_read(0, fd, dst, 0, 0).is_null());
            assert!(rihno_stage_read(0, fd, dst, 64, u64::MAX).is_null());
            assert!(rihno_stage_read(4, fd, dst, 64, 0).is_null());
            let t = rihno_stage_read(1, fd, dst, 64, file.metadata().unwrap().len());
            assert_eq!(rihno_stage_join(t), 0);
        }
    }
}
