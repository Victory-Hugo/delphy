#pragma once
// B15 reference selector and reversible wiring on an owned, validated topology.
// Node indices stay fixed. Ages increase into the past, in a common unit.
// This module does not touch sequences, histories, caches, clocks or priors.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace delphy::b15 {

struct Node {
    int parent = -1;
    std::array<int, 2> child{-1, -1};
    double age = 0;
    std::uint64_t leaf_key = 0; // immutable, unique per tip, ignored at internal nodes
    [[nodiscard]] bool tip() const { return child[0] == -1; }
    bool operator==(const Node&) const = default;
};

enum class Extension { all_cherries, none, slot_0, slot_1, slot_2 };
enum class Source { uniform_edge, parent_of_anchor, sibling_of_anchor };
enum class Stop { proceed, no_edge, root_parent, hard_calibration };

struct Attempt {
    Source source;
    int anchor; // -1 for uniform
    int j;      // -1 for no edge
    Stop stop;
};

struct Block {
    int j, u, p, j_slot, outside;
    std::array<int, 3> roots; // sorted by the smallest leaf key in each subtree
    std::vector<int> expand;
    int anchor_count;
    double probability; // marginal over ALL auxiliary routes selecting this J
};

class Layout {
    std::vector<Node> t_;
    std::vector<int> anchors_, edges_;
    std::vector<unsigned char> hard_;
    std::vector<std::uint64_t> min_key_;
    int root_ = -1;
    double rho_;

    static void require(bool ok, const char* what) {
        if (!ok) throw std::invalid_argument(what);
    }
    [[nodiscard]] bool valid(int i) const {
        return i >= 0 && static_cast<std::size_t>(i) < t_.size();
    }
    [[nodiscard]] int slot(int child) const {
        return t_[t_[child].parent].child[0] == child ? 0 : 1;
    }
    [[nodiscard]] int sibling(int i) const {
        return i == root_ ? -1 : t_[t_[i].parent].child[1-slot(i)];
    }
    [[nodiscard]] bool cherry(int i) const {
        return !t_[i].tip() && t_[t_[i].child[0]].tip() && t_[t_[i].child[1]].tip();
    }
    [[nodiscard]] Stop status(int j) const {
        if (!valid(j) || j == root_ || t_[j].tip()) return Stop::no_edge;
        if (t_[j].parent == root_) return Stop::root_parent;
        if (hard_[j]) return Stop::hard_calibration;
        return Stop::proceed;
    }

public:
    // All anchors must be the distinct roots of a fixed list of hard-monophyletic
    // clades. Their leaf sets are verified by the caller against its calibration data.
    explicit Layout(std::vector<Node> nodes, std::vector<int> anchors = {}, double rho = 0.1)
        : t_(std::move(nodes)), anchors_(std::move(anchors)), hard_(t_.size(),0),
          min_key_(t_.size()), rho_(anchors_.empty() ? 0.0 : rho) {
        require(std::isfinite(rho) && 0 <= rho && rho < 1, "rho outside [0,1)");
        require(!t_.empty() && t_.size() <= std::numeric_limits<int>::max(), "bad node count");
        for (int c : anchors_) {
            require(valid(c) && !hard_[c], "invalid or duplicate calibration root");
            hard_[c] = 1;
        }
        std::vector<int> order;
        std::vector<std::uint64_t> keys;
        for (int i=0; i<static_cast<int>(t_.size()); ++i) {
            const auto& v = t_[i];
            require(std::isfinite(v.age), "nonfinite age");
            if (v.parent == -1) {
                require(root_ == -1, "multiple roots");
                root_ = i;
            } else {
                require(valid(v.parent), "bad parent");
                const auto& up = t_[v.parent];
                require((up.child[0] == i || up.child[1] == i) && up.age > v.age,
                        "parent or time mismatch");
                if (!v.tip()) edges_.push_back(i);
            }
            if (v.tip()) {
                require(v.child[1] == -1, "unary tree");
                keys.push_back(v.leaf_key);
            } else {
                require(v.child[0] != v.child[1], "duplicate child");
                for (int h : v.child)
                    require(valid(h) && t_[h].parent == i, "bad child");
            }
        }
        require(root_ >= 0, "no root");
        std::sort(keys.begin(),keys.end());
        require(std::adjacent_find(keys.begin(),keys.end()) == keys.end(), "duplicate leaf key");
        // Parent times strictly decrease along edges, so parent consistency excludes cycles.
        order.push_back(root_);
        for (std::size_t k=0; k<order.size(); ++k) {
            const auto& v = t_[order[k]];
            if (!v.tip()) for (int h : v.child) order.push_back(h);
        }
        require(order.size() == t_.size(), "disconnected tree");
        for (auto it=order.rbegin(); it!=order.rend(); ++it) {
            const auto& v = t_[*it];
            min_key_[*it] = v.tip() ? v.leaf_key :
                std::min(min_key_[v.child[0]],min_key_[v.child[1]]);
        }
    }

    [[nodiscard]] const auto& nodes() const { return t_; }
    [[nodiscard]] const auto& edges() const { return edges_; }
    [[nodiscard]] const auto& anchors() const { return anchors_; }
    [[nodiscard]] double rho() const { return rho_; }

    [[nodiscard]] Attempt uniform_route(std::size_t i) const {
        const int j = edges_.at(i);
        return {Source::uniform_edge,-1,j,status(j)};
    }
    [[nodiscard]] Attempt anchor_route(std::size_t k, bool take_parent) const {
        const int c = anchors_.at(k);
        const int j = take_parent ? t_[c].parent : sibling(c);
        return {take_parent ? Source::parent_of_anchor : Source::sibling_of_anchor,
                c,j,status(j)};
    }

    // Exactly one attempt. Stop != proceed is a self-transition, never redraw.
    template<class URBG>
    [[nodiscard]] Attempt draw(URBG& rng) const {
        auto pick = [&](std::size_t count) {
            return std::uniform_int_distribution<std::size_t>(0,count-1)(rng);
        };
        if (rho_ > 0 && std::bernoulli_distribution(rho_)(rng)) {
            auto k = pick(anchors_.size());
            return anchor_route(k,std::bernoulli_distribution(0.5)(rng));
        }
        if (edges_.empty()) return {Source::uniform_edge,-1,-1,Stop::no_edge};
        return uniform_route(pick(edges_.size()));
    }

    [[nodiscard]] Block block(int j, Extension mode = Extension::all_cherries) const {
        require(status(j) == Stop::proceed, "ineligible J");
        const int u = t_[j].parent;
        const int c = sibling(j);
        Block b{j,u,t_[u].parent,slot(j),c,{t_[j].child[0],t_[j].child[1],c},{},0,0};
        std::sort(b.roots.begin(),b.roots.end(),
                  [&](int a,int d) { return min_key_[a] < min_key_[d]; });
        for (int i : b.roots) {
            b.anchor_count += hard_[i];
            const auto slot = static_cast<int>(mode) - static_cast<int>(Extension::slot_0);
            const auto selected = mode == Extension::all_cherries || (0 <= slot && slot < 3 && b.roots[slot] == i);
            if (selected && cherry(i)) b.expand.push_back(i);
        }
        b.probability = (1-rho_)/static_cast<double>(edges_.size());
        if (rho_ > 0)
            b.probability += rho_*b.anchor_count/(2.0*static_cast<double>(anchors_.size()));
        return b;
    }

    // new_outside is a ROOT ID, the one of the three outside the new J clade.
    // Return a copy. Full target evaluation and commit/rollback belong to the caller.
    [[nodiscard]] Layout rewire(int j, int new_outside, double age) const {
        auto b = block(j);
        require(std::find(b.roots.begin(),b.roots.end(),new_outside) != b.roots.end(),
                "new outside is not a boundary root");
        auto z = t_;
        if (new_outside != b.outside) {
            std::swap(z[j].child[slot(new_outside)],z[b.u].child[1-b.j_slot]);
            z[new_outside].parent = b.u;
            z[b.outside].parent = j;
        }
        require(std::isfinite(age) && age < z[b.u].age &&
                age > std::max(z[z[j].child[0]].age,z[z[j].child[1]].age),
                "J age outside open interval");
        z[j].age = age;
        return Layout(std::move(z),anchors_,rho_);
    }
};

[[nodiscard]] inline double log_selection_ratio(const Block& old_b, const Block& new_b) {
    if (old_b.j != new_b.j || old_b.u != new_b.u || old_b.p != new_b.p ||
        old_b.j_slot != new_b.j_slot || old_b.roots != new_b.roots ||
        old_b.expand != new_b.expand || old_b.anchor_count != new_b.anchor_count ||
        !(old_b.probability > 0) || !(new_b.probability > 0))
        throw std::invalid_argument("incompatible reverse block");
    return std::log(new_b.probability)-std::log(old_b.probability);
}

} // namespace delphy::b15
