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

// Conditional junctions on the B9 fixed-boundary skeleton. All matrices are
// transition probabilities P(days) = exp(Q * days) in parent-to-child rows.
// The caller supplies the active lift edges, anchors and physical site groups,
// draws lifts from top to bottom, then rebuilds masks, paths and cache entries.
namespace b11 {
using JunctionMatrix = std::array<std::array<double, 4>, 4>;
inline constexpr int junction_missing = 4;

namespace junction_detail {
constexpr long double neg_inf = -std::numeric_limits<long double>::infinity();
using Scores = std::array<long double, 4>;

inline void check_base(int i, bool missing = false) {
    if (i < 0 || i > (missing ? 4 : 3)) throw std::invalid_argument("invalid base");
}

// Continue after a leading all-zero word to preserve support below 2^-64.
// No log(0) or log(1 - 1), even on targets with double-sized long double.
inline long double open01(std::mt19937_64& rng) {
    int exponent = -64;
    auto bits = rng();
    while (!bits) {
        exponent -= 64;
        if (exponent < std::numeric_limits<long double>::min_exponent - 128)
            throw std::range_error("uniform exponent underflow");
        bits = rng();
    }
    const long double u = std::ldexp(static_cast<long double>(bits), exponent);
    if (!(u > 0)) throw std::range_error("uniform underflow");
    return std::min(u, std::nextafter(1.L, 0.L));
}

inline std::array<Scores, 4> log_matrix(const JunctionMatrix& p) {
    std::array<Scores, 4> out{};
    for (int i = 0; i < 4; ++i) {
        long double off = 0;
        for (int j = 0; j < 4; ++j) {
            const auto a = static_cast<long double>(p[i][j]);
            if (!(a > 0 && a <= 1)) throw std::invalid_argument("need positive transition entries");
            if (j != i) off += a;
            out[i][j] = std::log(a);
        }
        if (std::abs(p[i][i] + off - 1.L) > 2e-11L)
            throw std::invalid_argument("transition row sum");
        // A very short branch can have a stored diagonal equal to one.
        if (off < .5L) out[i][i] = std::log1p(-off);
    }
    return out;
}

// For selected outcomes, normalize relative to a mode, avoiding subtraction
// of nearly equal large log weights when the mode is almost certain.
struct Law {
    Scores lp{neg_inf, neg_inf, neg_inf, neg_inf};
    std::array<int, 4> order{};
    Scores cdf{};
    int count = 0;
    long double log_mass = 0;

    Law() = default;
    explicit Law(const Scores& logw, int omit = -1) {
        for (int i = 0; i < 4; ++i) {
            if (i == omit) continue;
            if (!std::isfinite(logw[i])) throw std::domain_error("junction log weight");
            int j = count++;
            while (j && logw[order[j - 1]] > logw[i]) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = i;
        }
        const long double peak = logw[order[count - 1]];
        long double rest = 0;
        for (int j = 0; j + 1 < count; ++j) {
            const auto v = std::exp(logw[order[j]] - peak);
            if (!(v > 0 && v <= 1)) throw std::range_error("junction probability underflow");
            rest += v;
            cdf[j] = rest;
        }
        const auto shift = std::log1p(rest);
        log_mass = peak + shift;
        for (int j = 0; j < count; ++j) {
            lp[order[j]] = (logw[order[j]] - peak) - shift;
            cdf[j] /= 1 + rest;
        }
    }
    int draw(std::mt19937_64& rng) const {
        if (!count) return junction_missing;
        const auto u = open01(rng);
        for (int j = 0; j + 1 < count; ++j)
            if (u < cdf[j]) return order[j];
        return order[count - 1];
    }
};
} // namespace junction_detail

class JunctionLaw {
    junction_detail::Law law_{};
    friend class JunctionTable;
public:
    // Unobserved on both sides means a deterministic missation. The nearest
    // newly missing edge, if any, is handled by the caller's mask traversal.
    bool visible() const { return law_.count != 0; }
    long double log_mass() const { return law_.log_mass; }
    long double log_prob(int base) const {
        junction_detail::check_base(base, true);
        if (base == junction_missing) return visible() ? junction_detail::neg_inf : 0.L;
        return law_.lp[base];
    }
    int draw(std::mt19937_64& rng) const { return law_.draw(rng); }
};

class JunctionTable {
    std::array<JunctionLaw, 100> rows_{};
    JunctionLaw absent_{};
public:
    // Lift at age t, parent age T: use P(T-t), P(t), then row (h,N,x).
    // The missing side contributes 1. X is observed at age 0. On the final
    // junction use (h,partner,x). No log_mass should be added twice.
    JunctionTable(const JunctionMatrix& top, const JunctionMatrix& side,
                  const JunctionMatrix& focal) {
        const auto a = junction_detail::log_matrix(top);
        const auto b = junction_detail::log_matrix(side);
        const auto c = junction_detail::log_matrix(focal);
        for (int h = 0; h < 4; ++h) for (int v = 0; v < 5; ++v) for (int x = 0; x < 5; ++x) {
            if (v == 4 && x == 4) continue;
            junction_detail::Scores logw{};
            for (int j = 0; j < 4; ++j)
                logw[j] = a[h][j] + (v < 4 ? b[j][v] : 0.L) + (x < 4 ? c[j][x] : 0.L);
            rows_[25*h + 5*v + x].law_ = junction_detail::Law(logw);
        }
    }
    JunctionTable(const JunctionMatrix& top, const JunctionMatrix& both)
        : JunctionTable(top, both, both) {}
    const JunctionLaw& operator()(int h, int v, int x) const {
        for (int i : {h, v, x}) junction_detail::check_base(i, true);
        if (v == 4 && x == 4) return absent_;
        if (h == 4) throw std::invalid_argument("restore lifted parent first");
        return rows_[25*h + 5*v + x];
    }
};

// Physical site IDs are zero-based. Exclude every previously exceptional
// column, including a reference mismatch or any mutation on a constant site.
// Resolve them explicitly with JunctionTable. The rank map is O(log k) for k
// exclusions, including consecutive excluded labels at either boundary.
class TailSites {
    using I = std::int64_t;
    I start_, stop_;
    std::vector<I> excluded_;
public:
    TailSites(I start, I stop, std::span<const I> excluded = {})
        : start_(start), stop_(stop), excluded_(excluded.begin(), excluded.end()) {
        if (start < 0 || start > stop) throw std::invalid_argument("tail interval");
        I previous = -1;
        for (I site : excluded_) {
            if (site <= previous || site < start || site >= stop)
                throw std::invalid_argument("need sorted unique in-group exclusions");
            previous = site;
        }
    }
    I size() const { return stop_ - start_ - static_cast<I>(excluded_.size()); }
    bool contains(I site) const {
        return start_ <= site && site < stop_ &&
            !std::binary_search(excluded_.begin(), excluded_.end(), site);
    }
    I physical(I rank) const {
        if (rank < 0 || rank >= size()) throw std::out_of_range("ordinary site rank");
        I lo = 0, hi = static_cast<I>(excluded_.size());
        while (lo < hi) {
            const I mid = lo + (hi - lo)/2;
            if (excluded_[mid] - start_ - mid <= rank) lo = mid + 1;
            else hi = mid;
        }
        return start_ + rank + lo;
    }
};

struct RareJunction {
    std::int64_t site;
    int base;
    bool operator==(const RareJunction&) const = default;
};

// Ordinary group has h=v=x=base. Geometric skips generate independent
// labelled junction states directly. Each return value is a physical site.
// Exclude these NEW rows too before calling draw_same on grouped branches.
// For each such row generate the four arm bridges explicitly. Even groups
// without a rare junction can contain true double hits on a bridge.
inline std::vector<RareJunction> draw_tail(const JunctionTable& table, int base,
                                         const TailSites& sites, std::mt19937_64& rng) {
    junction_detail::check_base(base);
    std::vector<RareJunction> result;
    if (!sites.size()) return result;
    const auto& law = table(base, base, base);
    const long double rate = -law.log_prob(base);
    if (!(rate > 0 && std::isfinite(rate))) throw std::range_error("tail log probability");
    junction_detail::Scores lp{};
    for (int j = 0; j < 4; ++j) lp[j] = law.log_prob(j);
    const junction_detail::Law changed(lp, base);
    for (std::int64_t rank = 0; rank < sites.size();) {
        const auto waiting = -std::log1p(-junction_detail::open01(rng));
        if (waiting >= rate * (sites.size() - rank)) break;
        const auto skip = std::floor(waiting / rate);
        if (!(skip >= 0 && skip < static_cast<long double>(sites.size() - rank)))
            throw std::range_error("tail skip rounding");
        rank += static_cast<std::int64_t>(skip);
        result.push_back({sites.physical(rank++), changed.draw(rng)});
    }
    return result;
}

// Probability of this exact labelled assignment. There is no multinomial
// factor. Use the same explicit/excluded partition when scoring either side.
// This accounts ONLY for the ordinary junctions, never for path densities.
inline long double log_tail_probability(const JunctionTable& table, int base,
                                        const TailSites& sites,
                                        std::span<const RareJunction> rare) {
    junction_detail::check_base(base);
    const auto& law = table(base, base, base);
    std::int64_t previous = -1;
    long double sum = 0;
    for (const auto& z : rare) {
        junction_detail::check_base(z.base);
        if (z.site <= previous || !sites.contains(z.site) || z.base == base)
            throw std::invalid_argument("invalid labelled tail assignment");
        previous = z.site;
        sum += law.log_prob(z.base);
    }
    return sum + (sites.size() - static_cast<std::int64_t>(rare.size())) * law.log_prob(base);
}
} // namespace b11
