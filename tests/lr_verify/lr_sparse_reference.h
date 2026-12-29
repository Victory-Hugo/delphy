#ifndef DELPHY_TESTS_LR_SPARSE_REFERENCE_H_
#define DELPHY_TESTS_LR_SPARSE_REFERENCE_H_

// The reference of `lr_reference.h` for trees of realistic size, without per-column multipliers.
//
// Every node keeps the columns where it differs from the reference sequence and its missing intervals.  Every
// column sum of the dense reference is a sum over the distinct state patterns of a few nodes; columns that equal the
// reference at all those nodes are counted per (partition, reference base) with prefix sums.  The formulas are those
// of the dense reference (`log_target`, `branch_path_density`, `ref_log_z`, `ref_log_q`, `identity_error`), applied
// to these counts; none of them calls the code under test.  `lr_verify sparse` checks this file against the dense
// reference.  Test code only.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "lr_reference.h"

namespace delphy::lrref::sparse {

struct Model {
  std::vector<Matrix> q;                   // absolute generator per partition; Q_l = q[part(l)]
  const std::vector<int>* part = nullptr;  // partition of every column, or null for a single partition
  std::vector<std::array<double, 4>> pi;   // root distribution per partition
  const Instance* pop = nullptr;           // population curve (kind, knots, gamma, n0, growth, floor)
  // Log density of everything else that depends on the tree (calibrations), -inf where it is zero
  std::function<LD(const Phylo_tree&)> extra;
  auto part_of(int l) const -> int { return part ? (*part)[l] : 0; }
};

struct Seq {
  std::vector<std::pair<int, int>> diff;  // (column, state) where the state differs from the reference; sorted
  std::vector<std::pair<int, int>> miss;  // merged half-open intervals of missing columns; sorted
};

inline auto merge_intervals(std::vector<std::pair<int, int>> v) -> std::vector<std::pair<int, int>> {
  std::ranges::sort(v);
  auto out = std::vector<std::pair<int, int>>{};
  for (auto [a, b] : v) {
    if (a >= b) { continue; }
    if (!out.empty() && a <= out.back().second) { out.back().second = std::max(out.back().second, b); }
    else { out.emplace_back(a, b); }
  }
  return out;
}
inline auto in_intervals(const std::vector<std::pair<int, int>>& v, int l) -> bool {
  auto it = std::upper_bound(v.begin(), v.end(), std::pair{l, std::numeric_limits<int>::max()});
  return it != v.begin() && l < std::prev(it)->second;
}

struct Columns {
  int L = 0;
  int P = 1;
  std::vector<int> ref;                                   // reference base of every column
  std::vector<std::vector<std::array<std::int32_t, 4>>> prefix;  // [p][l]: columns < l of partition p per base
  Columns(const Phylo_tree& t, const Model& m) : L{t.num_sites()} {
    P = static_cast<int>(m.q.size());
    ref.resize(L);
    prefix.assign(P, std::vector<std::array<std::int32_t, 4>>(L + 1, std::array<std::int32_t, 4>{}));
    for (auto l = 0; l < L; ++l) {
      ref[l] = index_of(t.ref_sequence[l]);
      if (ref[l] < 0 || ref[l] > 3) { fail("sparse: reference base is not A, C, G or T"); }
      for (auto p = 0; p < P; ++p) { prefix[p][l + 1] = prefix[p][l]; }
      prefix[m.part_of(l)][l + 1][ref[l]]++;
    }
  }
  auto count(int p, int b, int lo, int hi) const -> long { return prefix[p][hi][b] - prefix[p][lo][b]; }
};

// Node sequences of a tree, top-down, with the same continuity checks as the dense `View`.  Index ssize(t) is the
// virtual parent of the root: the reference sequence, present everywhere.
struct View {
  std::vector<Seq> seq;
  View(const Phylo_tree& t, const Columns& c) {
    seq.resize(std::ssize(t) + 1);
    auto go = [&](auto&& self, int v, const Seq& above) -> void {
      auto here = Seq{};
      auto own = std::vector<std::pair<int, int>>{};
      for (auto [lo, hi] : t.at(v).missations.intervals) { own.emplace_back(lo, hi); }
      auto all = above.miss;
      all.insert(all.end(), own.begin(), own.end());
      here.miss = merge_intervals(all);
      auto state = std::map<int, int>{};
      for (auto [l, s] : above.diff) { if (!in_intervals(here.miss, l)) { state[l] = s; } }
      for (const auto& mu : t.at(v).mutations) {
        auto l = mu.site;
        if (in_intervals(here.miss, l)) { fail("sparse view: event at a missing column"); }
        auto cur = state.contains(l) ? state[l] : c.ref[l];
        if (cur != index_of(mu.from)) { fail("sparse view: event continuity"); }
        auto to = index_of(mu.to);
        if (to == c.ref[l]) { state.erase(l); } else { state[l] = to; }
      }
      here.diff.assign(state.begin(), state.end());
      seq[v] = here;
      for (auto ch : t.at(v).children) { self(self, ch, seq[v]); }
    };
    go(go, t.root, Seq{});
  }
  auto state(const Columns& c, int v, int l) const -> int {
    const auto& s = seq[v];
    if (in_intervals(s.miss, l)) { return 4; }
    auto it = std::lower_bound(s.diff.begin(), s.diff.end(), std::pair{l, -1});
    return it != s.diff.end() && it->first == l ? it->second : c.ref[l];
  }
};

// Column counts per (partition, state of each node in `nodes`), with 4 for a missing column.
using Pattern = std::vector<int>;
inline auto patterns(const Columns& c, const View& w, const std::vector<int>& nodes) -> std::map<Pattern, long> {
  auto cuts = std::vector<int>{0, c.L};
  auto singles = std::vector<int>{};
  for (auto v : nodes) {
    for (auto [l, s] : w.seq[v].diff) { singles.push_back(l); cuts.push_back(l); cuts.push_back(l + 1); }
    for (auto [a, b] : w.seq[v].miss) { cuts.push_back(a); cuts.push_back(b); }
  }
  std::ranges::sort(cuts);
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
  std::ranges::sort(singles);
  singles.erase(std::unique(singles.begin(), singles.end()), singles.end());
  auto out = std::map<Pattern, long>{};
  auto key = Pattern(nodes.size() + 1);
  for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
    auto a = cuts[i], b = cuts[i + 1];
    if (a >= c.L) { break; }
    if (b == a + 1 && std::ranges::binary_search(singles, a)) { continue; }  // counted by `all_patterns`
    auto miss = std::vector<bool>(nodes.size());
    for (std::size_t k = 0; k < nodes.size(); ++k) { miss[k] = in_intervals(w.seq[nodes[k]].miss, a); }
    for (auto p = 0; p < c.P; ++p) {
      for (auto base = 0; base < 4; ++base) {
        auto n = c.count(p, base, a, b);
        if (n == 0) { continue; }
        key[0] = p;
        for (std::size_t k = 0; k < nodes.size(); ++k) { key[k + 1] = miss[k] ? 4 : base; }
        out[key] += n;
      }
    }
  }
  return out;
}
// Single columns need their partition; done separately so that `patterns` stays a pure sweep.
inline auto all_patterns(const Columns& c, const View& w, const Model& m, const std::vector<int>& nodes)
    -> std::map<Pattern, long> {
  auto out = patterns(c, w, nodes);
  auto singles = std::vector<int>{};
  for (auto v : nodes) { for (auto [l, s] : w.seq[v].diff) { singles.push_back(l); } }
  std::ranges::sort(singles);
  singles.erase(std::unique(singles.begin(), singles.end()), singles.end());
  auto key = Pattern(nodes.size() + 1);
  for (auto l : singles) {
    key[0] = m.part_of(l);
    for (std::size_t k = 0; k < nodes.size(); ++k) { key[k + 1] = w.state(c, nodes[k], l); }
    out[key] += 1;
  }
  return out;
}

inline auto branch_path_density(const Phylo_tree& t, const Columns& c, const View& w, const Model& m, int v) -> LD {
  auto p = t.at(v).parent;
  auto t0 = t.at(p).t, t1 = t.at(v).t;
  auto out = 0.0L;
  for (const auto& [k, n] : all_patterns(c, w, m, {p, v})) {
    if (k[2] == 4) { continue; }
    out += static_cast<LD>(n) * static_cast<LD>(m.q[k[0]][k[1]][k[1]]) * (t1 - t0);
  }
  auto per = std::map<int, std::vector<Mutation>>{};
  for (const auto& mu : t.at(v).mutations) { per[mu.site].push_back(mu); }
  for (const auto& [l, ms] : per) {
    const auto& q = m.q[m.part_of(l)];
    auto st = w.state(c, p, l);
    out -= static_cast<LD>(q[st][st]) * (t1 - t0);
    auto last = t0;
    for (const auto& mu : ms) {
      out += static_cast<LD>(q[st][st]) * (mu.t - last) + std::log(static_cast<LD>(q[st][index_of(mu.to)]));
      st = index_of(mu.to);
      last = mu.t;
    }
    out += static_cast<LD>(q[st][st]) * (t1 - last);
  }
  return out;
}

// Path density of edge v, or for the root the stationary probability of its sequence.
inline auto edge_density(const Phylo_tree& t, const Columns& c, const View& w, const Model& m, int v) -> LD {
  if (v != t.root) { return branch_path_density(t, c, w, m, v); }
  auto out = 0.0L;
  for (const auto& [k, n] : all_patterns(c, w, m, {v})) {
    if (k[1] != 4) { out += static_cast<LD>(n) * std::log(static_cast<LD>(m.pi[k[0]][k[1]])); }
  }
  return out;
}
inline auto pi_rows(const Model& m, int p) -> M4 {
  auto out = M4{};
  for (auto i = 0; i < 4; ++i) { for (auto j = 0; j < 4; ++j) { out[i][j] = m.pi[p][j]; } }
  return out;
}

inline auto log_target(const Phylo_tree& t, const Columns& c, const View& w, const Model& m) -> LD {
  auto out = 0.0L;
  for (const auto& [k, n] : all_patterns(c, w, m, {t.root})) {
    if (k[1] != 4) { out += static_cast<LD>(n) * std::log(static_cast<LD>(m.pi[k[0]][k[1]])); }
  }
  for (auto v = 0; v < std::ssize(t); ++v) { if (v != t.root) { out += branch_path_density(t, c, w, m, v); } }
  out += kingman_ref(t, *m.pop);
  if (m.extra) { out += m.extra(t); }
  return out;
}

inline auto ref_log_z(const Phylo_tree& t, const Columns& c, const View& w, const Model& m, int X, int other_bottom)
    -> LD {
  auto P = t.at(X).parent, G = t.at(P).parent;
  auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
  auto G2 = t.at(other_bottom).parent;
  auto virt = static_cast<int>(std::ssize(t));
  auto out = 0.0L;
  for (const auto& [k, n] : all_patterns(c, w, m, {G == k_no_node ? virt : G, S, X, G2 == k_no_node ? virt : G2,
                                                    other_bottom})) {
    const auto& q = m.q[k[0]];
    auto a = G == k_no_node ? pi_rows(m, k[0]) : expm_ref(q, 1.0, t.at(P).t - t.at(G).t);
    auto b = expm_ref(q, 1.0, t.at(S).t - t.at(P).t);
    auto cx = expm_ref(q, 1.0, t.at(X).t - t.at(P).t);
    auto mm = G2 == k_no_node ? pi_rows(m, k[0]) : expm_ref(q, 1.0, t.at(other_bottom).t - t.at(G2).t);
    auto g = k[1], s = k[2], x = k[3], g2 = k[4], s2 = k[5];
    if (!(s == 4 && x == 4)) {
      auto sum = 0.0L;
      for (auto j = 0; j < 4; ++j) { sum += a[g][j] * (s == 4 ? 1 : b[j][s]) * (x == 4 ? 1 : cx[j][x]); }
      out += static_cast<LD>(n) * std::log(sum);
    }
    if (s2 != 4) { out += static_cast<LD>(n) * std::log(mm[g2][s2]); }
  }
  return out;
}

// The dense `ref_log_q` without multipliers.  With `forced`, X is not drawn and its selection term is left out.
inline auto ref_log_q(const Phylo_tree& t, const Columns& c, const View& w, const Model& m, const lr::Config& cfg,
                      int X, int target, double tau, bool forced) -> Ref_q {
  auto lambda = 0.0L;
  for (auto p = 0; p < c.P; ++p) {
    for (auto b = 0; b < 4; ++b) { lambda -= static_cast<LD>(c.count(p, b, 0, c.L)) * m.q[p][b][b]; }
  }
  auto wsum = 0.0L, wx = 0.0L;
  for (auto v = 0; v < std::ssize(t); ++v) {
    if (v == t.root || (!cfg.cross_root && t.at(v).parent == t.root)) { continue; }
    auto mu = static_cast<double>(lambda) * (t.at(v).t - t.at_parent_of(v).t);
    auto k = static_cast<double>(t.at(v).mutations.size());
    auto dev = mu > 0 ? 2.0 * ((k > 0 ? k * std::log(k / mu) : 0.0) - (k - mu)) : 0.0;
    auto wt = 1.0 + cfg.tension * std::max(0.0, dev);
    wsum += wt;
    if (v == X) { wx = wt; }
  }
  auto virt = static_cast<int>(std::ssize(t));
  auto P = t.at(X).parent, G = t.at(P).parent;
  auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
  auto in_x_subtree = [&](int v) { for (; v != k_no_node; v = t.at(v).parent) { if (v == X) { return true; } } return false; };
  auto top = [&](int v) { auto p = t.at(v).parent; return p == P ? G : p; };
  auto t_x = t.at(X).t;
  auto h_cache = std::map<int, long>{};
  auto H = [&](int v) {
    if (auto it = h_cache.find(v); it != h_cache.end()) { return it->second; }
    auto h = 0L;
    for (const auto& [k, n] : all_patterns(c, w, m, {X, v})) { if (k[1] != 4 && k[2] != 4 && k[1] != k[2]) { h += n; } }
    return h_cache[v] = h;
  };
  auto rank = std::vector<std::pair<double, int>>{};
  for (auto v = 0; v < std::ssize(t); ++v) {
    if (v == P || in_x_subtree(v)) { continue; }
    auto up = top(v);
    if (up == k_no_node) {
      if (cfg.cross_root) { rank.emplace_back(cfg.cost * H(v) + static_cast<double>(lambda) * std::max(0.0, t_x - t.at(v).t), v); }
      continue;
    }
    if (t.at(up).t >= t_x) { continue; }
    rank.emplace_back(std::min(cfg.cost * H(up) + static_cast<double>(lambda) * (t_x - t.at(up).t),
                               cfg.cost * H(v) + static_cast<double>(lambda) * std::max(0.0, t_x - t.at(v).t)), v);
  }
  std::ranges::sort(rank);
  auto list = std::vector<int>{};
  for (auto [cost, v] : rank) { if (v != S) { list.push_back(v); if (std::ssize(list) == cfg.shortlist) { break; } } }
  auto out = Ref_q{};
  out.in_shortlist = std::ranges::find(list, target) != list.end();
  if (!out.in_shortlist) { return out; }
  auto tips = std::vector<double>{}, coal = std::vector<double>{};
  for (auto v = 0; v < std::ssize(t); ++v) {
    if (t.at(v).is_tip()) { tips.push_back(t.at(v).t); } else if (v != P) { coal.push_back(t.at(v).t); }
  }
  std::ranges::sort(tips);
  std::ranges::sort(coal);
  auto youngest = tips.back();
  auto lineages = [&](double u) {
    auto k = static_cast<long>(tips.end() - std::lower_bound(tips.begin(), tips.end(), u));
    k -= static_cast<long>(coal.end() - std::lower_bound(coal.begin(), coal.end(), u));
    return static_cast<int>(k);
  };
  auto insertion = [&](double tm) -> LD {
    auto bp = std::vector<double>{youngest, tm};
    for (auto a : tips) { if (a < youngest && a > tm) { bp.push_back(a); } }
    for (auto a : coal) { if (a > tm && a < youngest) { bp.push_back(a); } }
    std::ranges::sort(bp, std::greater<>{});
    bp.erase(std::unique(bp.begin(), bp.end()), bp.end());
    auto area = 0.0L;
    for (std::size_t i = 1; i < bp.size(); ++i) {
      auto k = std::max(0, lineages(bp[i - 1]) - 1);
      area += static_cast<LD>(k) * ref_intensity(*m.pop, bp[i], bp[i - 1]);
    }
    return -ref_log_N(*m.pop, tm) - area;
  };
  auto mass = [&](int v, bool want_density, double tm, LD& density) -> LD {
    auto up = top(v);
    auto is_virt = up == k_no_node;
    auto key3 = all_patterns(c, w, m, {is_virt ? virt : up, v, X});
    for (const auto& [k, n] : key3) { if (k[1] == 4 && k[3] != 4) { return k_ninf; } }
    auto t1 = t.at(v).t;
    auto hi = std::min(t1, t_x);
    auto H = static_cast<double>(youngest - hi);
    auto N = static_cast<double>(std::exp(ref_log_N(*m.pop, hi)));
    auto D = is_virt ? (H > 0 ? H + std::min(N, H) : N) : 0.0;
    auto t0 = is_virt ? hi - D : t.at(up).t;
    if (!(t0 < hi) || !(t1 > t0)) { return k_ninf; }
    auto z1 = 0.0L;
    for (const auto& [k, n] : key3) {
      if (k[2] == 4) { continue; }
      auto P1 = is_virt ? pi_rows(m, k[0]) : expm_ref(m.q[k[0]], 1.0, t1 - t0);
      z1 += static_cast<LD>(n) * std::log(P1[k[1]][k[2]]);
    }
    auto cut = std::vector<double>{};
    for (auto k = 0; k <= cfg.bins; ++k) { cut.push_back(k == cfg.bins ? hi : t0 + (hi - t0) * k / cfg.bins); }
    auto logw = std::vector<LD>{};
    for (auto k = 0; k < cfg.bins; ++k) {
      auto mid = 0.5 * (cut[k] + cut[k + 1]);
      auto v2 = insertion(mid) - z1;
      for (const auto& [key, n] : key3) {
        auto p = key[0], a0 = key[1], b0 = key[2], c0 = key[3];
        if (b0 == 4 && c0 == 4) { continue; }
        auto A = is_virt ? pi_rows(m, p) : expm_ref(m.q[p], 1.0, mid - t0);
        auto B = expm_ref(m.q[p], 1.0, t1 - mid), C = expm_ref(m.q[p], 1.0, t_x - mid);
        auto s = 0.0L;
        for (auto j = 0; j < 4; ++j) { s += A[a0][j] * (b0 == 4 ? 1 : B[j][b0]) * (c0 == 4 ? 1 : C[j][c0]); }
        v2 += static_cast<LD>(n) * std::log(s);
      }
      logw.push_back(v2);
    }
    auto best = *std::ranges::max_element(logw);
    auto sum = 0.0L;
    for (auto k = 0; k < cfg.bins; ++k) { sum += std::exp(logw[k] - best) * (cut[k + 1] - cut[k]); }
    if (is_virt) { sum += std::exp(logw[0] - best) * D; }
    auto norm = best + std::log(sum);
    if (want_density) {
      density = k_ninf;
      if (is_virt && tm <= cut.front() && std::isfinite(tm)) {
        density = logw[0] - (cut.front() - tm) / static_cast<LD>(D) - norm;
      } else if (tm > cut.front() && tm < cut.back()) {
        auto k = std::upper_bound(cut.begin(), cut.end(), tm) - cut.begin() - 1;
        density = logw[k] - norm;
      }
    }
    return norm;
  };
  auto norms = std::vector<LD>{};
  auto mine = 0.0L, dens = 0.0L;
  for (auto v : list) {
    LD d = 0;
    auto mv = mass(v, v == target, tau, d);
    norms.push_back(mv);
    if (v == target) { mine = mv; dens = d; }
  }
  auto best = *std::ranges::max_element(norms);
  auto sum = 0.0L;
  for (auto mv : norms) { if (std::isfinite(mv)) { sum += std::exp(mv - best); } }
  out.log_q = (forced ? 0.0L : std::log(wx / wsum)) + mine - (best + std::log(sum)) + dens;
  return out;
}

struct Identity {
  LD expected = 0;
  double error = 0;
};
// The full identity of the dense `identity_error` for one complete proposal from s.
inline auto identity(const Phylo_tree& s, const lr::Proposal& p, const Columns& c, const Model& m,
                     const lr::Config& cfg, bool forced) -> Identity {
  const auto& cand = *p.candidate;
  auto ws = View{s, c}, wc = View{cand, c};
  auto lt_new = log_target(cand, c, wc, m), lt_old = log_target(s, c, ws, m);
  auto f_old = edge_density(s, c, ws, m, p.P) + edge_density(s, c, ws, m, p.S) +
               edge_density(s, c, ws, m, p.X) + edge_density(s, c, ws, m, p.S2);
  auto f_new = edge_density(cand, c, wc, m, p.S) + edge_density(cand, c, wc, m, p.P) +
               edge_density(cand, c, wc, m, p.S2) + edge_density(cand, c, wc, m, p.X);
  auto z_old = ref_log_z(s, c, ws, m, p.X, p.S2);
  auto z_new = ref_log_z(cand, c, wc, m, p.X, p.S);
  auto q_fwd = ref_log_q(s, c, ws, m, cfg, p.X, p.S2, p.tau, forced);
  auto q_rev = ref_log_q(cand, c, wc, m, cfg, p.X, p.S, p.t_old, forced);
  if (!q_fwd.in_shortlist) { fail("sparse: drawn target outside the reference shortlist"); }
  if (!q_rev.in_shortlist) { fail("sparse: complete proposal whose reverse is outside the reference shortlist"); }
  auto out = Identity{};
  out.expected = (lt_new - lt_old) + (q_rev.log_q + f_old - z_old) - (q_fwd.log_q + f_new - z_new);
  out.error = static_cast<double>(std::abs(out.expected - p.log_r));
  return out;
}

}  // namespace delphy::lrref::sparse

#endif  // DELPHY_TESTS_LR_SPARSE_REFERENCE_H_
