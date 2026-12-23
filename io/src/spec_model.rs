//! Small variable-order language model over committed history only.
//! Query conditional counts for the current suffix in a bounded window.
//! Unobserved and ambiguous contexts fall back to ordinary greedy decoding.
const WINDOW: usize = 8192;
fn next(history: &[i32], minimum: usize) -> Option<(i32, usize, usize)> {
    let n = history.len();
    for order in (minimum..=12.min(n.saturating_sub(1))).rev() {
        let suffix = &history[n - order..];
        let mut counts = [(0i32, 0usize); 16];
        let mut distinct = 0;
        let mut total = 0;
        for end in (order..n).rev() {
            if history[end - 1] != history[n - 1] || &history[end - order..end] != suffix {
                continue;
            }
            let token = history[end];
            let idx = counts[..distinct]
                .iter()
                .position(|&(k, _)| k == token)
                .unwrap_or(distinct);
            if idx == distinct {
                distinct += 1;
            }
            counts[idx] = (token, counts[idx].1 + 1);
            total += 1;
            if total == 16 {
                break;
            }
        }
        if total == 0 {
            continue;
        }
        let (token, votes) = counts[..distinct].iter().copied().max_by_key(|&(_, v)| v)?;
        if token < 0 || votes * 4 < total * 3 || (order < 3 && votes < 2) {
            return None;
        }
        return Some((token, order, votes));
    }
    None
}
pub fn propose(history: &[i32], first: i32, out: &mut [i32], ctx: usize) -> usize {
    let pos = history.len();
    let room = ctx.saturating_sub(pos + 1);
    let cap = if pos >= 262144 || room < 8 { 1 } else { 2 };
    if room == 0 || out.is_empty() || first < 0 {
        return 0;
    }
    let mut recent = history[pos.saturating_sub(WINDOW)..].to_vec();
    recent.push(first);
    let mut count = 0;
    for slot in out.iter_mut().take(room.min(cap)) {
        let Some((token, order, votes)) = next(&recent, if pos >= 131072 { 4 } else { 2 }) else {
            break;
        };
        if count > 0 && order < 5 && votes < 2 {
            break;
        }
        *slot = token;
        count += 1;
        recent.push(token);
    }
    count
}
/// # Safety
/// The input and output pointers designate disjoint buffers of len and max_extra IDs.
#[no_mangle]
pub unsafe extern "C" fn rihno_draft(
    history: *const i32,
    len: i32,
    first: i32,
    extra: *mut i32,
    max_extra: i32,
    ctx: i32,
) -> i32 {
    if history.is_null()
        || extra.is_null()
        || !(1..=1048576).contains(&ctx)
        || len < 1
        || len >= ctx
        || !(1..=2).contains(&max_extra)
    {
        return 0;
    }
    unsafe {
        propose(
            std::slice::from_raw_parts(history, len as usize),
            first,
            std::slice::from_raw_parts_mut(extra, max_extra as usize),
            ctx as usize,
        ) as i32
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_and_ambiguous() {
        let mut out = [-1; 2];
        assert_eq!(
            propose(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4], 5, &mut out, 50),
            2
        );
        assert_eq!(out, [6, 7]);
        assert_eq!(propose(&[1, 2, 3, 4, 1, 2, 3, 5, 1, 2], 3, &mut out, 50), 0);
    }
    #[test]
    fn bounded_width() {
        let mut out = [-1; 2];
        for (n, limit, expected) in [
            (50, 500000, 2),
            (50, 52, 1),
            (50, 51, 0),
            (262144, 500000, 1),
        ] {
            assert_eq!(propose(&vec![3; n], 3, &mut out, limit), expected);
        }
    }
    #[test]
    fn long_context_requires_a_longer_match() {
        let mut history = vec![0; 131071];
        let end = history.len();
        history[end - 7..].copy_from_slice(&[1, 2, 3, 4, 9, 1, 2]);
        let mut out = [0; 2];
        assert_eq!(propose(&history, 3, &mut out, 500000), 1);
        assert_eq!(out[0], 4);
        history.insert(0, 0);
        assert_eq!(propose(&history, 3, &mut out, 500000), 0);
    }

    #[test]
    fn ffi_obeys_the_output_limit() {
        let history = [7; 32];
        let mut out = [-1; 2];
        for (cap, expected) in [(0, 0), (3, 0), (1, 1)] {
            let n = unsafe { rihno_draft(history.as_ptr(), 32, 7, out.as_mut_ptr(), cap, 256) };
            assert_eq!(n, expected);
        }
        assert_eq!(out, [7, -1]);
    }
}
