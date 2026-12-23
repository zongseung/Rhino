//! Synchronous row scheduling for the downstream Q4 Metal layer slice.
pub use rhino_prefill as prefill;
use std::ffi::{c_int, c_void};
type Evaluate = unsafe extern "C" fn(*mut c_void, u32, u32, u64, bool) -> c_int;

/// Schedules each row in timeline order. Offsets count FP32 elements.
/// Returns -1 for an invalid batch, 1 on a callback failure, 0 on success.
///
/// # Safety
/// The context must stay valid for the synchronous callbacks. Its hidden
/// buffers must hold count * width floats, and its token span count tokens.
/// The callback must not unwind or retain borrowed data beyond this call.
#[no_mangle]
pub unsafe extern "C" fn ds4_rust_metal_rows(
    context: *mut c_void,
    eval: Option<Evaluate>,
    count: u32,
    start: u32,
    width: u64,
    logits: bool,
) -> c_int {
    let Some(eval) = eval else { return -1 };
    if context.is_null()
        || count == 0
        || width == 0
        || start.checked_add(count - 1).is_none()
        || width > (isize::MAX as u64 / 4) / u64::from(count)
    {
        return -1;
    }
    for i in 0..count {
        if unsafe {
            eval(
                context,
                i,
                start + i,
                u64::from(i) * width,
                logits && i == count - 1,
            )
        } != 0
        {
            return 1;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Default)]
    struct Trace {
        rows: Vec<(u32, u32, u64, bool)>,
        fail: Option<u32>,
    }
    unsafe extern "C" fn record(
        ctx: *mut c_void,
        i: u32,
        pos: u32,
        off: u64,
        logits: bool,
    ) -> c_int {
        let trace = unsafe { &mut *ctx.cast::<Trace>() };
        trace.rows.push((i, pos, off, logits));
        (trace.fail == Some(i)) as c_int
    }
    fn run(trace: &mut Trace, count: u32, start: u32, width: u64, logits: bool) -> c_int {
        unsafe {
            ds4_rust_metal_rows(
                (trace as *mut Trace).cast(),
                Some(record),
                count,
                start,
                width,
                logits,
            )
        }
    }
    #[test]
    fn ordered() {
        let mut t = Trace::default();
        assert_eq!(run(&mut t, 2, 0, 16384, false), 0);
        assert_eq!(run(&mut t, 2, 2, 16384, true), 0);
        assert_eq!(
            t.rows,
            [
                (0, 0, 0, false),
                (1, 1, 16384, false),
                (0, 2, 0, false),
                (1, 3, 16384, true)
            ]
        );
    }
    #[test]
    fn wide_wire_batch_resumes_at_checkpoint() {
        let mut t = Trace::default();
        assert_eq!(run(&mut t, 16, 4096, 16384, true), 0);
        assert_eq!(t.rows.len(), 16);
        for (i, &row) in t.rows.iter().enumerate() {
            assert_eq!(row, (i as u32, 4096 + i as u32, i as u64 * 16384, i == 15));
        }
    }
    #[test]
    fn error_stops_batch() {
        let mut t = Trace {
            fail: Some(1),
            ..Trace::default()
        };
        assert_eq!(run(&mut t, 4, 7, 2, true), 1);
        assert_eq!(t.rows, [(0, 7, 0, false), (1, 8, 2, false)]);
    }
    #[test]
    fn bad_ranges_do_not_advance_kv() {
        let mut t = Trace::default();
        for (n, pos, width) in [
            (0, 0, 1),
            (2, u32::MAX, 1),
            (1, 0, 0),
            (4, 0, u64::MAX),
            (2, 0, isize::MAX as u64 / 4),
        ] {
            assert_eq!(run(&mut t, n, pos, width, true), -1);
        }
        assert!(t.rows.is_empty());
    }
}
