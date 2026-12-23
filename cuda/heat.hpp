#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include "expert_heat.hpp"

// One owner, like ds4's host-side CUDA slot table. Only top-6 Flash Q4 decode
// is eligible. All lookup, hit protection, transfers and publication stay in ds4.
class RihnoHeat {
    static constexpr int layers = 43, experts = 256, ways = 6;
    strata::hy4_flash::ExpertHeat heat;
    std::vector<int32_t> keys;
    std::vector<uint32_t> claimed;
    int cursor = 0, last = -1;
    int32_t route[ways]{};

public:
    void reset() {
        heat.reset(layers * experts);
        last = -1;
        cursor = 0;
    }

    // ds4 can look up the same selected IDs twice in immediate succession.
    // Count them once. A layer wrap advances the clock by one decode token.
    bool begin(unsigned layer, const int32_t *ids, unsigned n, size_t capacity) {
        if (!ids || layer >= layers || n != ways || capacity < 2 * ways ||
            capacity > layers * experts) return false;
        for (unsigned i = 0; i < n; ++i)
            if (ids[i] < 0 || ids[i] >= experts) return false;
        if (last == -1) reset();
        if (int(layer) == last && std::equal(ids, ids + n, route)) return true;
        if (int(layer) <= last) heat.advance_tokens(1);
        last = int(layer);
        std::copy(ids, ids + n, route);
        for (unsigned i = 0; i < n; ++i) heat.observe(key(layer, ids[i]));
        return true;
    }

    static int key(unsigned layer, unsigned expert) {
        return int(layer * experts + expert);
    }

    // First prefer unused slots. On rejection by the permanent pool, route
    // through six rotating tail slots within the existing VRAM allocation.
    // UINT32_MAX asks ds4 to perform its ordinary protected LRU scan.
    template<class Slots, class Protected>
    uint32_t victim(int incoming, const Slots &slots, uint64_t stamp, Protected reserved) {
        const int size = int(slots.size()), permanent = size - ways;
        if (last < 0 || size < 2 * ways || size > layers * experts ||
            incoming < 0 || incoming >= layers * experts) return UINT32_MAX;
        keys.resize(permanent);
        claimed.resize(permanent);
        uint64_t oldest = stamp;
        uint32_t spill = UINT32_MAX;
        for (int i = 0; i < size; ++i) {
            const auto &slot = slots[i];
            bool busy = slot.used >= stamp || reserved(slot);
            if (!busy && !slot.used) return uint32_t(i);
            if (i < permanent) {
                // Unread prefetch slots have no demand history.
                if (!busy && slot.heat_key < 0) return uint32_t(i);
                keys[i] = slot.heat_key;
                claimed[i] = busy ? 1 : 0;
            } else if (!busy && slot.used < oldest) {
                oldest = slot.used;
                spill = uint32_t(i);
            }
        }
        cursor %= permanent; // adaptive resizing may have shortened the table
        int admitted = heat.victim(incoming, 0, permanent, cursor, keys, claimed, 1);
        return admitted < 0 ? spill : uint32_t(admitted);
    }
};
