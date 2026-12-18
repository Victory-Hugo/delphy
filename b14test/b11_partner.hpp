#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace b11 {

// Optional reference implementation of D(X,i). Each haploid column is 0..3
// or 4 for missing. Collapse columns only when weights preserve the physical
// mismatch count. This is a count, with no division by jointly visible sites.
// Caller can cache all D values for immutable tips in a common label space.
inline std::int64_t tip_distance(std::span<const std::uint8_t> x,
                                 std::span<const std::uint8_t> y,
                                 std::span<const std::int64_t> counts = {}) {
    if (x.size() != y.size() || (!counts.empty() && counts.size() != x.size()))
        throw std::invalid_argument("inconsistent endpoint columns");
    std::int64_t d = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const auto w = counts.empty() ? std::int64_t{1} : counts[i];
        if (x[i] > 4 || y[i] > 4 || w <= 0)
            throw std::invalid_argument("invalid base or column weight");
        if (x[i] < 4 && y[i] < 4 && x[i] != y[i]) {
            if (w > std::numeric_limits<std::int64_t>::max() - d)
                throw std::overflow_error("endpoint distance");
            d += w;
        }
    }
    return d;
}

struct PartnerTip {
    int node;    // Stable, nonnegative physical tip ID
    int parent;  // Parent on the common binary skeleton
    std::int64_t distance;
    bool operator==(const PartnerTip&) const = default;
};

struct PartnerProposal {
    int from, to;
    double q_forward, q_reverse, log_q_ratio;
};

// Conditional on the already selected X. The caller prunes X, suppresses
// its non-root parent p, recomputes skeleton visibility without X, tests
// calibration and time support, and supplies ALL legal external terminal
// arms on that skeleton, including the former sibling a. Never supply X
// itself or score a newly sampled internal base as an observed endpoint.
// If X cannot be cut or !eligible(a), keep the state, without resampling X.
// A state-dependent X/schedule probability needs a separate MH correction.
//
// This is B8 partner() with the B9 fixed mixture. Only the old sibling is
// excluded from a row. The reverse uses the same support and distances
// with the NEW sibling excluded. Verify this invariant by cutting again
// after staging the candidate. Pair-specific missingness or path failures
// must never silently cause retries that renormalize a row.
class PartnerKernel {
    using Index = std::size_t;
    std::vector<PartnerTip> tips_;
    std::map<int, Index> by_id_;
    std::vector<Index> sibling_;  // tips_.size() if no eligible sibling

    Index source(int node) const {
        const auto it = by_id_.find(node);
        if (tips_.size() < 2 || it == by_id_.end())
            throw std::invalid_argument("ineligible source: caller must self-loop");
        return it->second;
    }

    // Sorted by D. The first m indices after deleting i are all the nearest
    // eligible partners, including the case where i was the unique minimum.
    Index nearest_count(Index i) const {
        const auto d = tips_[i == 0 ? 1 : 0].distance;
        const auto end = std::upper_bound(tips_.begin(), tips_.end(), d,
            [](std::int64_t x, const PartnerTip& y) { return x < y.distance; });
        const auto prefix = static_cast<Index>(end - tips_.begin());
        return prefix - static_cast<Index>(i < prefix);
    }

    double q(Index i, Index j) const {
        const double flat = 1.0 / static_cast<double>(tips_.size() - 1);
        const auto m = nearest_count(i);
        const auto rank = j - static_cast<Index>(i < j);
        const double near = rank < m ? 1.0 / static_cast<double>(m) : 0.0;
        const double tree = sibling_[i] == tips_.size() ? flat
                                                       : static_cast<double>(sibling_[i] == j);
        return 0.10 * flat + 0.45 * near + 0.45 * tree;
    }

    PartnerProposal proposal(Index i, Index j) const {
        const auto f = q(i,j), r = q(j,i);
        return {tips_[i].node, tips_[j].node, f, r, std::log(r) - std::log(f)};
    }

public:
    explicit PartnerKernel(std::span<const PartnerTip> legal)
        : tips_(legal.begin(), legal.end()), sibling_(legal.size(), legal.size()) {
        std::sort(tips_.begin(), tips_.end(), [](const PartnerTip& l, const PartnerTip& r) {
            if (l.distance != r.distance) return l.distance < r.distance;
            return l.node < r.node;
        });
        std::map<int, Index> first;
        for (Index i = 0; i < tips_.size(); ++i) {
            const auto& t = tips_[i];
            if (t.node < 0 || t.parent < 0 || t.distance < 0 || !by_id_.emplace(t.node,i).second)
                throw std::invalid_argument("negative ID, invalid distance or duplicate tip");
            const auto [it, inserted] = first.emplace(t.parent,i);
            if (!inserted) {
                const auto k = it->second;
                if (sibling_[k] != tips_.size())
                    throw std::invalid_argument("nonbinary skeleton");
                sibling_[i] = k;
                sibling_[k] = i;
            }
        }
        for (const auto& t : tips_)
            if (by_id_.contains(t.parent))
                throw std::invalid_argument("parent is also a tip");
    }

    [[nodiscard]] bool eligible(int from) const {
        return tips_.size() > 1 && by_id_.contains(from);
    }

    [[nodiscard]] bool same_inputs(const PartnerKernel& other) const {
        return tips_ == other.tips_;
    }

    [[nodiscard]] double probability(int from, int to) const {
        const auto i = source(from);
        const auto it = by_id_.find(to);
        if (it == by_id_.end() || i == it->second) return 0;
        return q(i, it->second);
    }

    [[nodiscard]] PartnerProposal pair(int from, int to) const {
        const auto i = source(from), j = source(to);
        if (i == j) throw std::invalid_argument("partner must change");
        return proposal(i, j);
    }

    template<class URBG>
    [[nodiscard]] PartnerProposal draw(int from, URBG& rng) const {
        const auto i = source(from);
        // Exact 9:9:2 mixture. If a skeleton sibling is internal or excluded,
        // spread the entire tree component over all alternatives. The MH
        // ratio always uses the sum over components, regardless of this draw.
        const auto component = std::uniform_int_distribution<int>(0,19)(rng);
        if (component >= 9 && component < 18 && sibling_[i] != tips_.size())
            return proposal(i, sibling_[i]);
        const auto m = component < 9 ? nearest_count(i) : tips_.size() - 1;
        const auto rank = std::uniform_int_distribution<Index>(0,m-1)(rng);
        return proposal(i, rank + static_cast<Index>(rank >= i));
    }
};

} // namespace b11
