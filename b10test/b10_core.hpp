#pragma once
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

namespace b10 {
// Standalone exact, fixed-support benchmark only. All terms refer to a full
// tree between completed batches. No cell approximation or outer correction.
struct Terms {
    double sequence, coalescent, calibration, partner, time;
    double log_ratio() const {
        const double r = sequence + coalescent + calibration + partner + time;
        if (!std::isfinite(r)) throw std::domain_error("nonfinite in-support log ratio");
        return r;
    }
};
inline bool accept(double r, double logu) {
    if (!(std::isfinite(r) && std::isfinite(logu) && logu < 0))
        throw std::domain_error("need a finite ratio and an open uniform");
    return logu < std::min(0., r);
}
// State owns ALL mutable tree and derived data. The caller must not alias
// those data through captured objects. No RNG rewind. A failed build or
// failed check is an audit failure and must propagate, never a rejection.
template<class State, class Build, class Check>
bool attempt(std::unique_ptr<State>& live, const Terms& terms, double logu,
             Build&& build, Check&& check) {
    if (!live) throw std::invalid_argument("empty state");
    if (!accept(terms.log_ratio(), logu)) return false;
    const State& old = *live;
    std::unique_ptr<State> candidate = std::forward<Build>(build)(old);
    if (!candidate) throw std::logic_error("missing candidate");
    if (candidate.get() == live.get()) {
        candidate.release();
        throw std::logic_error("aliased state");
    }
    std::forward<Check>(check)(old, std::as_const(*candidate));
    live.swap(candidate);
    return true;
}
} // namespace b10
