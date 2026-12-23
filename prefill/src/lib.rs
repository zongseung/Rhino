//! Policies for a single distributed Flash Q4 session. The engine owns all KV.
//! Based on the full-block and pipeline scheduling ideas in vLLM.
const BLOCK: i32 = 128;

/// Choose one checkpoint during normal prefill. Common is an exact token
/// comparison against the previous live timeline, never a cache hit by itself.
/// Returning zero leaves the existing checkpoint policy unchanged.
#[no_mangle]
pub extern "C" fn rihno_prefix_target(
    prompt: i32,
    common: i32,
    restored: i32,
    minimum: i32,
    maximum: i32,
    alignment: i32,
) -> i32 {
    if prompt <= 1
        || common <= 0
        || common > prompt
        || restored < 0
        || minimum < 1
        || maximum < minimum
        || alignment < 0
    {
        return 0;
    }
    // Preserve any stricter snapshot boundary required by the operator.
    let align = alignment.max(1);
    let (mut a, mut b) = (BLOCK, align);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let Some(step) = (BLOCK / a).checked_mul(align) else {
        return 0;
    };
    let limit = common.min(prompt - 1).min(maximum);
    let target = limit - limit % step;
    // Rewriting a large checkpoint for a handful of new tokens is expensive.
    if target >= minimum && target - restored >= BLOCK {
        target
    } else {
        0
    }
}

/// Pipeline a short uncached tail across available stages. Keep a floor of
/// two rows on the streamed expert path. Long inputs keep the configured cap.
#[no_mangle]
pub extern "C" fn rihno_prefill_rows(remaining: u32, stages: u32, cap: u32) -> u32 {
    if remaining <= 2 || stages <= 1 || cap <= 2 {
        return cap;
    }
    remaining.div_ceil(stages).clamp(2, cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learn_a_branch_then_only_prefill_the_tail() {
        let base = vec![17; 4099];
        let prompts: Vec<_> = (1..=3)
            .map(|task| {
                let mut p = base.clone();
                p.extend([task; 12]);
                p
            })
            .collect();
        let common = prompts[0]
            .iter()
            .zip(&prompts[1])
            .take_while(|(a, b)| a == b)
            .count();
        let n = rihno_prefix_target(4111, common as i32, 128, 32, 500000, 1);
        assert_eq!(n, 4096);
        assert!(prompts[2].starts_with(&prompts[1][..n as usize]));
        assert_eq!(rihno_prefix_target(4111, 4099, n, 32, 500000, 1), 0);
        assert_eq!(rihno_prefill_rows(4111 - n as u32, 5, 8), 3);
    }

    #[test]
    fn checkpoint_bounds() {
        for (args, want) in [
            ([256, 256, 0, 32, 500000, 1], 128),
            ([257, 256, 0, 32, 500000, 1], 256),
            ([500, 499, 0, 32, 500, 96], 384),
            ([500, 499, 0, 32, 200, 0], 128),
            ([500, 499, 0, 32, 0, 1], 0),
            ([500, 499, 0, 385, 500, 1], 0),
            ([500, 499, 400, 32, 500, 1], 0),
            ([500, 499, 0, 32, 500, i32::MAX], 0),
            ([128, 128, 0, 32, 500, 1], 0),
            ([500, 0, 0, 32, 500, 1], 0),
            ([500, 501, 0, 32, 500, 1], 0),
            ([750000, 740000, 0, 32, 750000, 1], 739968),
        ] {
            let [n, c, r, min, max, a] = args;
            assert_eq!(rihno_prefix_target(n, c, r, min, max, a), want);
        }
    }

    #[test]
    fn bounded_pipeline() {
        for cap in [1, 2, 4, 8, 16] {
            for n in 1..=1024 {
                let rows = rihno_prefill_rows(n, 5, cap);
                assert!((1..=cap).contains(&rows));
                if n >= cap * 5 {
                    assert_eq!(rows, cap);
                }
                let chunks = n.div_ceil(rows);
                assert_eq!((chunks - 1) * rows + (n - 1) % rows + 1, n);
            }
        }
        assert_eq!(rihno_prefill_rows(750000, 5, 8), 8);
        assert_eq!(rihno_prefill_rows(16, 5, 8), 4);
        assert_eq!(rihno_prefill_rows(16, 1, 8), 8);
        assert_eq!(rihno_prefill_rows(16, 5, 0), 0);
    }
}
