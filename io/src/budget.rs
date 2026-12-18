//! Single-worker Q4 budget. Free bytes are sampled *before* new KV pages map.
//! All decisions are local; never count another device's free memory.
pub const MIB: u64 = 1 << 20;
pub const SLOT: u64 = 3 * 4718592;
pub const GROUP: u32 = 4; // 18 MiB in each of gate/up/down, aligned to 2 MiB
pub const MIN: u32 = 24; // four prefill tokens x six routed experts
pub const FLOOR: u64 = 4096 * MIB;

/// Keep 50 ms worth of host transfers as lookahead (128..1024 MiB).
/// A slow link gets more residents; growth waits for two whole free groups.
/// Zero asks the caller to reject the allocation, never to discard live KV.
#[no_mangle]
pub extern "C" fn ds4_repartition(
    free: u64,
    pending_kv: u64,
    current: u32,
    cap: u32,
    bandwidth_mib: u32,
) -> u32 {
    if !(1..=1_000_000).contains(&bandwidth_mib)
        || current > cap
        || !current.is_multiple_of(GROUP)
        || cap < MIN
    {
        return 0;
    }
    let pool = free
        .saturating_add(u64::from(current) * SLOT)
        .saturating_sub(pending_kv)
        .saturating_sub(FLOOR);
    if pool < u64::from(MIN) * SLOT {
        return 0;
    }
    let cushion = (u64::from(bandwidth_mib) / 20).clamp(128, 1024) * MIB;
    let usable = pool.saturating_sub(cushion) / SLOT;
    let target = usable.clamp(u64::from(MIN), u64::from(cap)) as u32 / GROUP * GROUP;
    if target > current && target - current < 2 * GROUP && current >= MIN {
        current
    } else {
        target
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slow_link_and_growth() {
        let f = FLOOR + 4400 * MIB;
        let fast = ds4_repartition(f, 0, 0, 450, 22798);
        let slow = ds4_repartition(f, 0, 0, 450, 1652);
        assert!(slow > fast);
        let after = ds4_repartition(f - u64::from(slow) * SLOT, 1100 * MIB, slow, 450, 1652);
        assert!(after < slow);
        assert_eq!(
            ds4_repartition(f - u64::from(after) * SLOT, 0, after, 450, 1652),
            slow
        );
    }
    #[test]
    fn exact_boundaries() {
        let f = FLOOR + 24 * SLOT;
        assert_eq!(ds4_repartition(f, 0, 0, 32, 100), 24);
        assert_eq!(ds4_repartition(f, 1, 0, 32, 100), 0);
        assert_eq!(ds4_repartition(f, 0, 0, 32, 0), 0);
        assert_eq!(
            ds4_repartition(FLOOR + 128 * MIB + 4 * SLOT, 0, 24, 32, 100),
            24
        );
        assert_eq!(ds4_repartition(0, u64::MAX, 24, 32, 100), 0);
    }
    #[test]
    fn capacity_invariants() {
        for free in (0..16000).step_by(17) {
            for bw in [1, 1652, 22798, 90000] {
                let mut last = 448;
                for kv in [0, 1, 64, 128, 1024, 3072, 16384] {
                    let slots = ds4_repartition(free * MIB, kv * MIB, 200, 451, bw);
                    assert!(slots <= last && slots.is_multiple_of(4));
                    if slots != 0 {
                        assert!(
                            slots >= MIN
                                && u64::from(slots) * SLOT + FLOOR + kv * MIB
                                    <= free * MIB + 200 * SLOT
                        );
                    }
                    last = slots;
                }
            }
        }
    }
}
