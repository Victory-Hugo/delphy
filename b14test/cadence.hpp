#pragma once
#include <cstdint>
#include <stdexcept>
namespace b16_bench {
// Call exactly once per completed original cycle, after the B11 update.
// Indexing starts at 1. Period zero leaves the additional RNG untouched.
struct Cadence {
    std::uint64_t period, cycles=0, calls=0;
    template<class Action> bool tick(std::uint64_t cycle, Action&& schedule) {
        if(cycle!=cycles+1)throw std::logic_error("duplicate or skipped cycle");
        cycles=cycle;
        if(!period || cycle%period!=0)return false;
        ++calls;
        schedule(); // exactly one route; ineligible proposals are self-transitions
        return true;
    }
};
}
