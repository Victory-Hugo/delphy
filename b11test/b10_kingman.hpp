#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace b10 {

// B9 exact labelled-tree Kingman log density, with all tips sampled on day 0.
// ages: one positive age in days per internal node, including the root.
// knots and gamma: SPR1 sky[3:] and gamma[2:] in their original order.
// For age t, log N(t) = gamma[min(lower_bound(knots,-t), m-1)] in days.
// The specified pair coalesces at 1/N. Only the waiting hazard contains
// choose(k,2). Topology, calibration and tip-date checks belong to the caller.
inline long double kingman(const std::vector<double>& ages,
                           const std::vector<double>& knots,
                           const std::vector<double>& gamma) {
    if (ages.empty() || knots.empty() || knots.size() != gamma.size()) {
        throw std::invalid_argument("expected internal ages and aligned skygrid vectors");
    }
    for (double t : ages) {
        if (!std::isfinite(t) || t <= 0) throw std::invalid_argument("invalid node age");
    }
    for (std::size_t i = 0; i < knots.size(); ++i) {
        if (!std::isfinite(knots[i]) || knots[i] > 0 ||
            (i && knots[i] <= knots[i-1]) || !std::isfinite(gamma[i])) {
            throw std::invalid_argument("invalid skygrid knot or log population");
        }
    }
    auto events = ages;
    std::sort(events.begin(), events.end());

    std::size_t band = knots.size()-1;
    const auto rate = [&]() {
        const auto r = std::exp(-static_cast<long double>(gamma[band]));
        if (!std::isfinite(r) || r <= 0) throw std::range_error("skygrid hazard out of range");
        return r;
    };
    long double inverse_n = rate();
    long double lineages = static_cast<long double>(events.size()) + 1;
    long double previous = 0;
    long double result = 0;
    for (long double event : events) {
        const auto pairs = lineages * (lineages-1) / 2;
        // Move from the present to the root. A knot coinciding with an
        // event changes the event rate, after integrating the younger band.
        while (band > 0 && -knots[band-1] <= event) {
            const long double boundary = -knots[band-1];
            result -= pairs * (boundary-previous) * inverse_n;
            previous = boundary;
            --band;
            inverse_n = rate();
        }
        result -= pairs * (event-previous) * inverse_n;
        result -= gamma[band];
        previous = event;
        --lineages;
    }
    if (!std::isfinite(result)) throw std::range_error("nonfinite Kingman log density");
    return result;
}

} // namespace b10
