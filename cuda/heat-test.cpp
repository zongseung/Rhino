// Deterministic host-only replay. No GPU allocations, user prompts or model files.
#include "heat.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <random>

struct Slot {
    uint64_t used = 0;
    int heat_key = -1;
    bool protected_read = false;
};

static bool busy(const Slot &s) { return s.protected_read; }

static void safety() {
    RihnoHeat policy;
    int32_t ids[] = {0, 1, 2, 3, 4, 5};
    assert(!policy.begin(43, ids, 6, 40));
    assert(!policy.begin(0, ids, 12, 40));
    assert(!policy.begin(0, ids, 6, 11));
    assert(policy.begin(1, ids, 6, 40));
    std::vector<Slot> slots(40, Slot{4, 0, true});
    for (int i = 0; i < 10; ++i) slots[i] = {5, 2, false};
    assert(policy.victim(256, slots, 5, busy) == UINT32_MAX);
    slots[12] = {2, 3, false};
    assert(policy.victim(256, slots, 5, busy) == 12);
    slots.resize(12);
    slots[11] = {0, -1, false};
    assert(policy.victim(256, slots, 5, busy) == 11);
    policy.reset();
    assert(policy.victim(256, slots, 5, busy) == UINT32_MAX);
}

enum class Trace { Uniform, Reuse, Shift };
static unsigned replay(bool use_heat, Trace trace, unsigned seed) {
    std::mt19937 rng(seed);
    RihnoHeat policy;
    std::vector<Slot> slots(407);
    unsigned misses = 0;
    uint64_t stamp = 1;
    for (unsigned token = 0; token < 400; ++token) {
        for (unsigned layer = 17; layer <= 26; ++layer) {
            std::array<int32_t, 6> ids{};
            for (unsigned i = 0; i < ids.size();) {
                int id = rng() % 256;
                if (trace != Trace::Uniform && rng() % 10 < 8) {
                    id %= 32;
                    if (trace == Trace::Shift && token >= 200) id += 128;
                }
                if (std::find(ids.begin(), ids.begin()+i, id) == ids.begin()+i) ids[i++] = id;
            }
            ++stamp;
            if (use_heat) assert(policy.begin(layer, ids.data(), ids.size(), slots.size()));
            // Mark all hits before reserving any new destinations.
            std::vector<int> pending;
            for (int id : ids) {
                int key = RihnoHeat::key(layer, id);
                auto it = std::find_if(slots.begin(), slots.end(),
                                       [=](const Slot &s) { return s.heat_key == key; });
                if (it == slots.end()) pending.push_back(key);
                else it->used = stamp;
            }
            for (int key : pending) {
                unsigned index = use_heat ? policy.victim(key, slots, stamp, busy) : UINT32_MAX;
                if (index == UINT32_MAX) {
                    auto it = std::min_element(slots.begin(), slots.end(),
                        [](const Slot &a, const Slot &b) { return a.used < b.used; });
                    index = unsigned(it - slots.begin());
                }
                assert(index < slots.size() && slots[index].used < stamp);
                slots[index] = {stamp, key, false};
                ++misses;
            }
            for (int id : ids) {
                int key = RihnoHeat::key(layer, id);
                assert(std::count_if(slots.begin(), slots.end(),
                    [=](const Slot &s) { return s.used == stamp && s.heat_key == key; }) == 1);
            }
        }
    }
    return misses;
}

int main() {
    safety();
    puts("trace,requests,lru_misses,heat_misses");
    for (Trace trace : {Trace::Uniform, Trace::Reuse, Trace::Shift}) {
        unsigned lru = 0, heat = 0;
        for (unsigned seed = 1; seed <= 4; ++seed) {
            lru += replay(false, trace, seed);
            heat += replay(true, trace, seed);
        }
        printf("%s,96000,%u,%u\n", trace == Trace::Uniform ? "uniform" :
               trace == Trace::Reuse ? "reuse" : "shift", lru, heat);
    }
}
