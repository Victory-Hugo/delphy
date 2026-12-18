#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// B9 reference endpoint bridges for positive off-diagonal rates. Q is a
// generator in row convention, per day. Resolve missingness before calling.
// Every returned jump is real. Convert elapsed days to absolute ages and
// group ranks to physical labels in the caller, checking both mappings.
namespace b10 {

using Matrix = std::array<std::array<double, 4>, 4>;

struct Jump {
    std::int64_t row;  // zero-based index in the supplied arrays or group
    int from;
    int to;
    double elapsed;    // measured forward from the parent
    bool operator==(const Jump&) const = default;
};

namespace bridge_detail {

using Count = std::int64_t;
using Engine = std::mt19937_64;

inline long double uniform(Engine& rng) {
    return std::generate_canonical<long double, std::numeric_limits<long double>::digits>(rng);
}

inline Count poisson(double mean, Engine& rng) {
    if (mean >= 1.0) {
        return std::poisson_distribution<Count>(mean)(rng);
    }
    // Exponential interarrivals avoid rounding exp(-mean) to one on tiny edges.
    long double remaining = mean;
    Count k = 0;
    for (;;) {
        const long double wait = -std::log1p(-uniform(rng));
        if (wait > remaining) return k;
        remaining -= wait;
        if (k == std::numeric_limits<Count>::max()) throw std::overflow_error("Poisson count");
        ++k;
    }
}

struct Bridge {
    double days;
    double lambda;
    std::array<std::array<std::pair<long double, int>, 4>, 4> cdf{};
    Engine& rng;
    std::vector<Jump> jumps;

    Bridge(const Matrix& q, double length, Engine& engine)
        : days(length), lambda(0), rng(engine) {
        if (!std::isfinite(days) || days <= std::nextafter(0.0, 1.0)) {
            throw std::invalid_argument("branch needs an interior time");
        }
        std::array<long double, 4> rates{};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                if (!std::isfinite(q[i][j]) || (i != j && q[i][j] <= 0)) {
                    throw std::invalid_argument("expected finite Q with positive off-diagonals");
                }
                if (i != j) rates[i] += q[i][j];
            }
            if (!std::isfinite(rates[i]) ||
                std::abs(q[i][i] + rates[i]) > 2e-11L * rates[i]) {
                throw std::invalid_argument("generator row sum");
            }
        }
        const auto omega = *std::max_element(rates.begin(), rates.end()) * 1.0625L;
        lambda = static_cast<double>(omega * days);
        if (!(lambda > 0) || !std::isfinite(lambda) ||
            lambda >= static_cast<double>(std::numeric_limits<Count>::max())) {
            throw std::overflow_error("unrepresentable uniformization mean");
        }
        for (int i = 0; i < 4; ++i) {
            auto& row = cdf[i];
            for (int j = 0; j < 4; ++j) {
                row[j] = {i == j ? 1 - rates[i] / omega : q[i][j] / omega, j};
            }
            // Accumulate the smallest probabilities first.
            std::sort(row.begin(), row.end());
            long double sum = 0;
            for (auto& cell : row) {
                sum += cell.first;
                cell.first = sum;
            }
            row.back().first = 1;
        }
    }

    // Use first_k only for the first equal-endpoint attempt. A failed row
    // must restart with an unconditional count, including the possibility K=0.
    void one(Count row, int i, int j, Count first_k = -1) {
        std::vector<std::pair<Count, int>> changes;
        for (;;) {
            Count k;
            if (first_k >= 0) {
                k = std::exchange(first_k, -1);
            } else if (i != j && lambda < 1) {
                // Poi(k-1; lambda) / k = Poi(k; lambda) / lambda.
                // Rejecting with probability 1-1/k removes the size bias.
                k = poisson(lambda, rng) + 1;
                if (k > 1 && std::uniform_int_distribution<Count>(1, k)(rng) != 1) continue;
            } else {
                k = poisson(lambda, rng);
            }
            changes.clear();
            int state = i;
            for (Count slot = 0; slot < k; ++slot) {
                const auto u = uniform(rng);
                const auto& p = cdf[state];
                const int next = (u < p[0].first ? p[0] : u < p[1].first ? p[1] :
                                  u < p[2].first ? p[2] : p[3]).second;
                if (state != next) changes.emplace_back(slot, next);
                state = next;
            }
            if (state != j) continue;
            if (changes.empty()) return;

            // Virtual jumps occupy order-statistic slots too.
            std::vector<double> times(static_cast<std::size_t>(k));
            for (auto& t : times) t = static_cast<double>(uniform(rng) * days);
            std::sort(times.begin(), times.end());
            if (times.front() <= 0 || times.back() >= days ||
                std::adjacent_find(times.begin(), times.end()) != times.end()) {
                throw std::runtime_error("non-interior or tied virtual time");
            }
            state = i;
            for (const auto& [slot, next] : changes) {
                jumps.push_back({row, state, next, times[slot]});
                state = next;
            }
            return;
        }
    }

    template<class BaseAt>
    void same(Count count, BaseAt base_at) {
        // Poisson splitting gives each labelled row an independent first
        // count. Untouched rows succeeded with K=0. The chunk size bounds
        // the expected temporary storage only, never the Poisson count.
        Count first = 0;
        std::vector<Count> hit;
        while (first < count) {
            Count m = count - first;
            if (static_cast<long double>(m) * lambda > 65536.0L) {
                m = std::max<Count>(1, static_cast<Count>(65536.0L / lambda));
            }
            const Count total = poisson(static_cast<double>(m) * lambda, rng);
            hit.resize(static_cast<std::size_t>(total));
            std::uniform_int_distribution<Count> pick(0, m - 1);
            for (auto& id : hit) id = first + pick(rng);
            std::sort(hit.begin(), hit.end());
            for (auto it = hit.begin(); it != hit.end();) {
                auto stop = it + 1;
                while (stop != hit.end() && *stop == *it) ++stop;
                const int base = base_at(*it);
                if (base >= 0) one(*it, base, base, stop - it);
                it = stop;
            }
            first += m;
        }
    }

    std::vector<Jump> finish() {
        std::sort(jumps.begin(), jumps.end(),
                  [](const Jump& a, const Jump& b) { return a.elapsed < b.elapsed; });
        for (std::size_t k = 1; k < jumps.size(); ++k) {
            if (jumps[k - 1].elapsed >= jumps[k].elapsed) {
                throw std::runtime_error("tied real jump times");
            }
        }
        return std::move(jumps);
    }
};

} // namespace bridge_detail

inline std::vector<Jump> draw_same(const Matrix& q, double days, int base,
                                   std::int64_t count, std::mt19937_64& rng) {
    if (base < 0 || base >= 4 || count < 0) throw std::invalid_argument("base or count");
    bridge_detail::Bridge bridge(q, days, rng);
    bridge.same(count, [base](std::int64_t) { return base; });
    return bridge.finish();
}

inline std::vector<Jump> draw_bridge(const Matrix& q, double days,
                                     std::span<const std::uint8_t> start,
                                     std::span<const std::uint8_t> end,
                                     std::mt19937_64& rng) {
    if (start.size() != end.size() || !std::in_range<std::int64_t>(start.size())) {
        throw std::invalid_argument("unaligned endpoint arrays");
    }
    const auto count = static_cast<std::int64_t>(start.size());
    bool has_same = false;
    for (std::int64_t r = 0; r < count; ++r) {
        if (start[r] >= 4 || end[r] >= 4) throw std::invalid_argument("endpoint base");
        has_same |= (start[r] == end[r]);
    }
    bridge_detail::Bridge bridge(q, days, rng);
    if (has_same) {
        bridge.same(count, [&](std::int64_t r) { return start[r] == end[r] ? int(start[r]) : -1; });
    }
    for (std::int64_t r = 0; r < count; ++r) {
        if (start[r] != end[r]) bridge.one(r, start[r], end[r]);
    }
    return bridge.finish();
}

} // namespace b10
