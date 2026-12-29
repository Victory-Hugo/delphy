#ifndef DELPHY_LONG_RANGE_REGRAFT_H_
#define DELPHY_LONG_RANGE_REGRAFT_H_

// Long-range regraft (LR) of a subtree X with the histories of the affected branches integrated out.
//
// Data-independent core: works on any Phylo_tree with reversible four-state generators, one per site partition,
// optional continuous per-column rate multipliers, any number of columns, optional groups of constant appended
// columns (per partition and base), heterochronous tips, any population curve of `Pop_model` (a staircase curve
// given by knots has its own exact fast path) and calibrations given as a Calibration_set.  Column l evolves under
// nu_l * Q_{partition(l)}, where Q_p already includes the overall and the partition rate.  The driver supplies the
// model; nothing here knows about a particular data set.
//
// State s: X hangs from P on branch G->S.  State s': X hangs from P on branch G2->S2 of the tree without X.
// Fixed exterior U: the sequences of G, S, X, G2, S2 and every path outside the affected branches.  Integrated:
// the state of P and the paths on G->P, P->S, P->X, G2->S2 (in s) or G->S, G2->P, P->S2, P->X (in s').
//
//   log r = log Z(s') - log Z(s) + log prior(s') - log prior(s) + log q(s | s') - log q(s' | s),
//
// Z is the product over columns of the integrated branch densities, the prior is the exact coalescent density of
// the node times (only P's time changes) times the calibration densities, and q is the choice of X, of the
// target branch and a piecewise-constant density of the new time.  Paths are drawn from their exact conditional
// distribution given U, so they do not enter log r.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "calibration.h"
#include "coalescent_grid.h"
#include "lr_ctmc.h"
#include "mutations.h"
#include "phylo_tree.h"
#include "pop_model.h"

namespace delphy::lr {

using Matrix = lr_ctmc::Matrix;
using Real = long double;
using Row = std::vector<std::uint8_t>;
// Grouped constant columns appended after the explicit ones, block by block (one block per site partition, or a
// single block): the counts of columns of reference A, C, G and T, in that order.
using Tail = std::vector<std::array<std::size_t, 4>>;
using Engine = std::mt19937_64;
inline constexpr std::uint8_t k_absent = 4;
inline constexpr Real k_neg_inf = -std::numeric_limits<Real>::infinity();

struct Lr_error : std::runtime_error {
  using std::runtime_error::runtime_error;
};
inline auto need(bool ok, const std::string& why) -> void {
  if (not ok) { throw Lr_error{"LR: " + why}; }
}
inline auto u01(Engine& g) -> double { return std::generate_canonical<double, 53>(g); }

// ---------------------------------------------------------------------------------------------------------------
// Columns.  The first V = L - sum(tail) columns are explicit.  The last sum(tail) columns are grouped in runs, one per
// block and base (run r has base r % 4); any grouped column whose reference differs or that carries an event is
// treated explicitly.  Grouped columns cannot be missing anywhere.
struct Columns {
  const Phylo_tree& tree;
  int V = 0, L = 0;
  std::vector<int> bounds;  // end (exclusive) of every run; run r starts at bounds[r - 1] (V for r = 0)
  std::vector<int> extra;
  std::vector<std::vector<int>> excluded;  // per run
  std::map<int, Row> cache;
  Row ref;

  // `ref_mismatch`, if given, is tail_ref_mismatches(t, sizes) for this reference sequence.
  Columns(const Phylo_tree& t, const Tail& sizes, const std::vector<int>* ref_mismatch = nullptr) : tree{t} {
    L = t.num_sites();
    auto total = std::size_t{0};
    for (const auto& block : sizes) { for (auto s : block) { total += s; } }
    need(total <= static_cast<std::size_t>(L), "grouped column counts exceed the alignment length");
    V = L - static_cast<int>(total);
    auto start = V;
    for (const auto& block : sizes) {
      for (auto s : block) { start += static_cast<int>(s); bounds.push_back(start); }
    }
    excluded.resize(bounds.size());
    if (ref_mismatch) {
      extra = *ref_mismatch;
    } else {
      start = V;
      for (auto r = 0; r < runs(); ++r) {
        for (; start < bounds[r]; ++start) {
          if (index_of(t.ref_sequence.at(start)) != run_base(r)) { extra.push_back(start); }
        }
      }
    }
    for (auto i : index_order_traversal(t)) {
      for (const auto& m : t.at(i).mutations) { if (m.site >= V) { extra.push_back(m.site); } }
    }
    std::ranges::sort(extra);
    extra.erase(std::unique(extra.begin(), extra.end()), extra.end());
    for (auto k : extra) { excluded.at(run_of(k)).push_back(k); }
    ref.resize(V + extra.size());
    for (auto j = 0; j < size(); ++j) { ref[j] = static_cast<std::uint8_t>(index_of(t.ref_sequence.at(label(j)))); }
  }
  auto runs() const -> int { return static_cast<int>(bounds.size()); }
  static auto run_base(int r) -> int { return r % 4; }
  auto run_start(int r) const -> int { return r == 0 ? V : bounds[r - 1]; }
  auto run_of(int site) const -> int {
    return static_cast<int>(std::upper_bound(bounds.begin(), bounds.end(), site) - bounds.begin());
  }
  auto size() const -> int { return V + static_cast<int>(extra.size()); }
  auto label(int j) const -> int { return j < V ? j : extra.at(j - V); }
  auto rank(int k) const -> int {
    if (k < V) { return k; }
    auto it = std::lower_bound(extra.begin(), extra.end(), k);
    need(it != extra.end() && *it == k, "unmapped event");
    return V + static_cast<int>(it - extra.begin());
  }
  // Number of grouped columns of run r without explicit treatment.
  auto ordinary(int r) const -> std::size_t {
    return static_cast<std::size_t>(bounds[r] - run_start(r)) - excluded[r].size();
  }
  auto extend(int i, Row& row) const -> void {
    const auto& n = tree.at(i);
    for (auto [lo, hi] : n.missations.intervals) {
      need(lo >= 0 && lo < hi && hi <= V, "missing data in a grouped constant column");
      for (auto j = lo; j < hi; ++j) {
        auto it = n.missations.from_states.find(j);
        auto b = it == n.missations.from_states.end() ? ref[j] : index_of(it->second);
        need(row[j] == b, "missing-data parent state");
        row[j] = k_absent;
      }
    }
    auto last = i == tree.root ? -std::numeric_limits<double>::infinity() : tree.at_parent_of(i).t;
    for (const auto& m : n.mutations) {
      auto j = rank(m.site);
      need(row[j] == index_of(m.from) && m.from != m.to, "event continuity");
      if (i != tree.root) { need(m.t >= last && m.t > tree.at_parent_of(i).t && m.t < n.t, "event time"); }
      last = m.t;
      row[j] = static_cast<std::uint8_t>(index_of(m.to));
    }
  }
  auto seq(int i) -> const Row& {
    if (auto it = cache.find(i); it != cache.end()) { return it->second; }
    auto data = (i == tree.root ? ref : seq(tree.at(i).parent));
    extend(i, data);
    return cache.emplace(i, std::move(data)).first->second;
  }
};

// Grouped columns whose reference base differs from their run's base; depends on the reference sequence only.
inline auto tail_ref_mismatches(const Phylo_tree& t, const Tail& sizes) -> std::vector<int> {
  auto total = std::size_t{0};
  for (const auto& block : sizes) { for (auto s : block) { total += s; } }
  need(total <= static_cast<std::size_t>(t.num_sites()), "grouped column counts exceed the alignment length");
  auto start = t.num_sites() - static_cast<int>(total);
  auto out = std::vector<int>{};
  for (const auto& block : sizes) {
    for (auto i = 0; i < 4; ++i) {
      auto end = start + static_cast<int>(block[i]);
      for (; start < end; ++start) { if (index_of(t.ref_sequence.at(start)) != i) { out.push_back(start); } }
    }
  }
  return out;
}

inline constexpr int k_series_order = 24;
inline constexpr int k_levels = 64;
inline constexpr int k_level_offset = 48;  // levels from 2^-12 to 2^3.75
// Power sums by level of the multipliers of one run of grouped columns.  Level b is nu_b = 2^((b - k_level_offset) / 4);
// power[b] holds the power sums of the columns with nu <= nu_b.  The multipliers sorted by level are `sorted`, with
// those of level b (nu_{b-1} < nu <= nu_b; b = k_levels: beyond the last level) at start[b] .. start[b + 1] - 1.
struct Tail_levels {
  std::vector<std::vector<Real>> power;
  std::vector<std::size_t> start;
  std::vector<double> sorted;
  auto columns(int b) const -> std::span<const double> {
    return std::span<const double>(sorted).subspan(start.at(b), start.at(b + 1) - start.at(b));
  }
};
// Per-run statistics of the rate multipliers of the grouped columns: the largest multiplier and the power sums
// sum_l nu_l^n, n = 0..order.  The split by levels is built for a run the first time it is needed (`levels`), which
// is only when the series over the whole run does not converge; the move runs on one thread.  A function of the
// multipliers and the column layout only.
struct Tail_stats {
  std::vector<double> nu_max;
  std::vector<std::vector<Real>> power;
  std::vector<std::size_t> begin, size;  // first column and number of columns of every run
  mutable std::vector<std::shared_ptr<const Tail_levels>> level_cache;
  auto levels(int r, const std::vector<double>& nu) const -> const Tail_levels&;
};
inline const auto k_level_nu = [] {
  auto t = std::array<double, k_levels>{};
  for (auto i = 0; i < k_levels; ++i) { t[i] = std::exp2((i - k_level_offset) / 4.0); }
  return t;
}();
inline auto level_nu(int b) -> double { return k_level_nu.at(b); }
// Smallest level b with nu <= nu_b, or k_levels if none.
inline auto level_of(double nu) -> int {
  // Binary exponent of a positive normal nu: 2^e <= nu < 2^(e + 1), so 4 e <= 4 log2(nu) < 4 e + 4
  auto e = static_cast<int>((std::bit_cast<std::uint64_t>(nu) >> 52) & 0x7ff) - 1023;
  auto b = std::clamp(4 * e + 4 + k_level_offset, 0, k_levels);
  while (b > 0 && nu <= k_level_nu[b - 1]) { --b; }
  while (b < k_levels && nu > k_level_nu[b]) { ++b; }
  return b;
}
inline auto make_tail_stats(int num_sites, const Tail& sizes, const std::vector<double>& nu) -> Tail_stats {
  need(std::ssize(nu) == num_sites, "rate multipliers");
  auto total = std::size_t{0};
  for (const auto& block : sizes) { for (auto s : block) { total += s; } }
  need(total <= static_cast<std::size_t>(num_sites), "grouped column counts exceed the alignment length");
  auto out = Tail_stats{};
  auto start = static_cast<std::size_t>(num_sites) - total;
  for (const auto& block : sizes) {
    for (auto s : block) {
      auto mx = 0.0;
      auto sums = std::vector<Real>(k_series_order + 1, 0.L);
      for (auto l = start; l < start + s; ++l) {
        auto v = nu[l];
        need(std::isfinite(v) && v > 0, "rate multiplier");
        mx = std::max(mx, v);
        auto p = 1.L;
        for (auto n = 0; n <= k_series_order; ++n) { sums[n] += p; p *= v; }
      }
      out.nu_max.push_back(mx);
      out.power.push_back(std::move(sums));
      out.begin.push_back(start);
      out.size.push_back(s);
      start += s;
    }
  }
  out.level_cache.resize(out.power.size());
  return out;
}
inline auto Tail_stats::levels(int r, const std::vector<double>& nu) const -> const Tail_levels& {
  auto& slot = level_cache.at(r);
  if (slot) { return *slot; }
  auto first = begin.at(r), s = size.at(r);
  need(first + s <= nu.size(), "rate multipliers of a run");
  auto out = std::make_shared<Tail_levels>();
  auto by_level = std::vector<std::vector<Real>>(k_levels + 1, std::vector<Real>(k_series_order + 1, 0.L));
  auto count = std::vector<std::size_t>(k_levels + 2, 0);
  auto level = std::vector<std::uint8_t>(s);
  for (std::size_t j = 0; j < s; ++j) {
    auto v = nu[first + j];
    auto b = level_of(v);
    level[j] = static_cast<std::uint8_t>(b);
    ++count[b + 1];
    auto& lv = by_level[b];
    auto p = 1.L;
    for (auto n = 0; n <= k_series_order; ++n) { lv[n] += p; p *= v; }
  }
  for (auto b = 1; b < k_levels + 2; ++b) { count[b] += count[b - 1]; }
  out->sorted.resize(s);
  auto fill = count;
  for (std::size_t j = 0; j < s; ++j) { out->sorted[fill[level[j]]++] = nu[first + j]; }
  for (auto b = 1; b <= k_levels; ++b) {
    for (auto n = 0; n <= k_series_order; ++n) { by_level[b][n] += by_level[b - 1][n]; }
  }
  by_level.pop_back();  // cumulative sums up to the last level only
  out->power = std::move(by_level);
  out->start = std::move(count);
  slot = std::move(out);
  return *slot;
}

// ---------------------------------------------------------------------------------------------------------------
// Exact Kingman density of the node times, with tips at any times.  Without `pop`, the population curve is the
// staircase log N(t) = gamma[k], k = first knot >= t (clipped to the last), as Skygrid_pop_model with
// Type::k_staircase.  With `pop`, any population curve: the insertion density uses its exact intensity integrals and
// `full` is the density of the run's target, `calc_exact_coalescent_log_prior`.
struct Sky {
  std::vector<double> knots, gamma;
  const Pop_model* pop = nullptr;
  std::vector<double> tips, events;  // times (days); events: coalescences other than P
  // Pieces of the insertion hazard (k_S - 1) / N between consecutive breakpoints.  Staircase: `hazard` is the
  // constant rate of each piece; otherwise `pairs` is k_S - 1 and the rate is integrated exactly.
  std::vector<double> cuts;
  std::vector<Real> hazard, area;
  std::vector<int> pairs;

  auto logN(double t) const -> double {
    if (pop) { return std::log(pop->pop_at_time(t)); }
    auto i = static_cast<std::size_t>(std::lower_bound(knots.begin(), knots.end(), t) - knots.begin());
    return gamma[std::min(i, gamma.size() - 1)];
  }
  auto prepare() -> void {
    if (not pop) {
      need(not knots.empty() && gamma.size() == knots.size(), "population grid");
      for (std::size_t i = 0; i < knots.size(); ++i) {
        need(std::isfinite(gamma[i]) && std::isfinite(knots[i]) && (i == 0 || knots[i - 1] < knots[i]),
             "population grid order");
      }
    }
    need(tips.size() >= 2 && events.size() + 2 == tips.size(), "coalescent skeleton");
    std::ranges::sort(tips);
    std::ranges::sort(events);
    // Breakpoints in decreasing time (towards the past).
    cuts.clear();
    cuts.insert(cuts.end(), tips.begin(), tips.end());
    cuts.insert(cuts.end(), events.begin(), events.end());
    cuts.insert(cuts.end(), knots.begin(), knots.end());
    std::ranges::sort(cuts, std::greater<>{});
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    hazard.clear();
    area.clear();
    pairs.clear();
    for (std::size_t i = 0; i < cuts.size(); ++i) {
      // Lineages of the skeleton just before (older than) cuts[i].
      auto t = cuts[i];
      auto k = lineages(t, nullptr);
      if (pop) {
        area.push_back(i ? area.back() + pairs.back() * static_cast<Real>(pop->intensity_integral(t, cuts[i - 1])) : 0.L);
        pairs.push_back(std::max(0, k - 1));
        need(std::isfinite(area.back()), "population intensity");
      } else {
        area.push_back(i ? area.back() + hazard.back() * (cuts[i - 1] - t) : 0.L);
        hazard.push_back(std::max(0, k - 1) * std::exp(-static_cast<Real>(logN(t))));
      }
    }
  }
  // Lineages strictly older than time t (tips at t count, coalescences at t count), optionally with P at time p.
  auto lineages(double t, const double* p) const -> int {
    auto n = static_cast<int>(tips.end() - std::lower_bound(tips.begin(), tips.end(), t));
    n -= static_cast<int>(events.end() - std::lower_bound(events.begin(), events.end(), t));
    if (p && *p >= t) { --n; }
    return n;
  }
  // Log density of inserting a coalescence at time t (up to a constant): -log N(t) - int_t^{t_youngest} hazard.
  auto prior(double t) const -> Real {
    need(not cuts.empty() && t <= cuts.front(), "insertion time younger than every tip");
    // cuts decreasing; find the last cut >= t
    auto it = std::upper_bound(cuts.begin(), cuts.end(), t, std::greater<>{});
    auto i = static_cast<std::size_t>(it - cuts.begin()) - 1;
    if (pop) {
      auto rest = t < cuts[i] ? pairs[i] * static_cast<Real>(pop->intensity_integral(t, cuts[i])) : 0.L;
      return -static_cast<Real>(logN(t)) - area[i] - rest;
    }
    return -static_cast<Real>(logN(t)) - area[i] - hazard[i] * (cuts[i] - t);
  }
  // Full log Kingman density with P at time p.
  auto full(double p) const -> Real {
    if (pop) {
      auto ev = Coalescent_event_times{tips, events};
      ev.coalescence_times.push_back(p);
      return static_cast<Real>(calc_exact_coalescent_log_prior(ev, *pop));
    }
    auto all = events;
    all.insert(std::upper_bound(all.begin(), all.end(), p), p);
    auto xs = std::vector<double>{};
    xs.insert(xs.end(), tips.begin(), tips.end());
    xs.insert(xs.end(), all.begin(), all.end());
    xs.insert(xs.end(), knots.begin(), knots.end());
    std::ranges::sort(xs, std::greater<>{});
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    auto l = 0.L;
    for (auto v : all) { l -= logN(v); }
    for (std::size_t i = 1; i < xs.size(); ++i) {
      auto young = xs[i - 1], old = xs[i];
      // lineages in (old, young): tips at or after `young`... count with t = young (strictly older than young).
      auto k = static_cast<Real>(lineages(young, &p));
      if (k < 2) { continue; }
      l -= k * (k - 1) / 2 * static_cast<Real>(young - old) * std::exp(-static_cast<Real>(logN(young)));
    }
    return l;
  }
};

// ---------------------------------------------------------------------------------------------------------------
// Spectral form of a reversible generator, P(t) = sum_k exp(e_k t) u_k v_k.  Used only for proposal weights.
struct Spectral {
  std::array<double, 4> e{};
  std::array<std::array<std::array<double, 4>, 4>, 4> uv{};
  std::array<double, 4> pi{};  // stationary distribution
  int sweeps = 0;
  bool converged = false;
  explicit Spectral(const Matrix& q, bool absolute_stop = false) {
    pi = {1., 0., 0., 0.};
    for (auto j = 1; j < 4; ++j) {
      need(q[j][0] > 0 && q[0][j] > 0, "generator with a zero rate");
      pi[j] = q[0][j] / q[j][0];
    }
    auto sum = pi[0] + pi[1] + pi[2] + pi[3];
    for (auto& v : pi) { v /= sum; }
    auto a = std::array<std::array<double, 4>, 4>{};
    for (auto i = 0; i < 4; ++i) {
      for (auto j = 0; j < 4; ++j) { a[i][j] = std::sqrt(pi[i] / pi[j]) * q[i][j]; }
    }
    for (auto i = 0; i < 4; ++i) {
      for (auto j = i + 1; j < 4; ++j) { a[i][j] = a[j][i] = 0.5 * (a[i][j] + a[j][i]); }
    }
    auto scale = 0.0;
    for (const auto& row : a) { for (auto v : row) { scale = std::max(scale, std::abs(v)); } }
    need(scale > 0 && std::isfinite(scale), "generator scale");
    auto vec = std::array<std::array<double, 4>, 4>{};
    for (auto i = 0; i < 4; ++i) { vec[i][i] = 1.; }
    for (sweeps = 0; sweeps < 100; ++sweeps) {
      auto off = 0.;
      for (auto i = 0; i < 4; ++i) { for (auto j = i + 1; j < 4; ++j) { off += a[i][j] * a[i][j]; } }
      if (absolute_stop ? off < 1e-30 : off <= 1e-30 * scale * scale) { converged = true; break; }
      for (auto p = 0; p < 4; ++p) {
        for (auto r = p + 1; r < 4; ++r) {
          if (std::abs(a[p][r]) < 1e-300) { continue; }
          auto theta = 0.5 * std::atan2(2 * a[p][r], a[r][r] - a[p][p]);
          auto c = std::cos(theta), sn = std::sin(theta);
          for (auto k = 0; k < 4; ++k) {
            auto akp = a[k][p], akr = a[k][r];
            a[k][p] = c * akp - sn * akr;
            a[k][r] = sn * akp + c * akr;
          }
          for (auto k = 0; k < 4; ++k) {
            auto apk = a[p][k], ark = a[r][k];
            a[p][k] = c * apk - sn * ark;
            a[r][k] = sn * apk + c * ark;
          }
          for (auto k = 0; k < 4; ++k) {
            auto vkp = vec[k][p], vkr = vec[k][r];
            vec[k][p] = c * vkp - sn * vkr;
            vec[k][r] = sn * vkp + c * vkr;
          }
        }
      }
    }
    // A non-converged decomposition only changes the proposal shape, which is evaluated by the same rule in both
    // directions; it is still refused because its accuracy is unknown.
    need(converged || absolute_stop, "spectral decomposition did not converge");
    for (auto k = 0; k < 4; ++k) {
      e[k] = a[k][k];
      for (auto i = 0; i < 4; ++i) {
        for (auto j = 0; j < 4; ++j) { uv[k][i][j] = std::sqrt(pi[j] / pi[i]) * vec[i][k] * vec[j][k]; }
      }
    }
  }
  auto operator()(double t) const -> Matrix {
    auto out = Matrix{};
    if (t == std::numeric_limits<double>::infinity()) {
      // Virtual branch above the root: the stationary rows
      for (auto i = 0; i < 4; ++i) { for (auto j = 0; j < 4; ++j) { out[i][j] = pi[j]; } }
      return out;
    }
    for (auto k = 0; k < 4; ++k) {
      auto x = std::exp(e[k] * t);
      for (auto i = 0; i < 4; ++i) { for (auto j = 0; j < 4; ++j) { out[i][j] += x * uv[k][i][j]; } }
    }
    for (auto& row : out) { for (auto& v : row) { v = std::max(v, 1e-300); } }
    return out;
  }
};

// Stationary distribution of a reversible generator, as the rows of lim exp(tQ).  The parent of the root is a
// virtual node at time -infinity: its transition to the root is this matrix, so that the root prior pi(root state)
// is the transition along the virtual branch.
inline auto stationary(const Matrix& q) -> Matrix {
  auto pi = std::array<double, 4>{1., 0., 0., 0.};
  for (auto j = 1; j < 4; ++j) {
    need(q[j][0] > 0 && q[0][j] > 0, "generator with a zero rate");
    pi[j] = q[0][j] / q[j][0];
  }
  auto sum = pi[0] + pi[1] + pi[2] + pi[3];
  auto out = Matrix{};
  for (auto i = 0; i < 4; ++i) { for (auto j = 0; j < 4; ++j) { out[i][j] = pi[j] / sum; } }
  return out;
}
// exp(len Q), or the stationary rows for the virtual branch above the root (len = +infinity).
inline auto transition_or_stationary(const Matrix& q, double len) -> Matrix {
  return len == std::numeric_limits<double>::infinity() ? stationary(q) : lr_ctmc::transition(q, len);
}

// W(g, s, x) = sum_j a[g][j] b[j][s] c[j][x]; an absent child contributes a factor 1.
inline auto three(const Matrix& a, const Matrix& b, const Matrix& c, int g, int s, int x) -> Real {
  if (s == k_absent && x == k_absent) { return 1.L; }
  need(g < 4, "absent parent of a present child");
  auto w = 0.L;
  for (auto j = 0; j < 4; ++j) {
    w += static_cast<Real>(a[g][j]) * (s == k_absent ? 1.L : b[j][s]) * (x == k_absent ? 1.L : c[j][x]);
  }
  return w;
}
inline auto one(const Matrix& a, int g, int s) -> Real {
  if (s == k_absent) { return 1.L; }
  need(g < 4, "absent parent of a present child");
  return a[g][s];
}
// Columns of one site class and states, with the sum of their rate multipliers.
struct Tally {
  std::size_t n = 0;
  double nu = 0;
  auto operator+=(const Tally& o) -> Tally& { n += o.n; nu += o.nu; return *this; }
};
using Counts3 = std::map<std::array<int, 4>, Tally>;  // (partition, top, bottom, X)
using Counts2 = std::map<std::array<int, 3>, Tally>;  // (partition, top, bottom)

struct Model {
  Matrix q{};                                             // generator when `partition_q` is empty
  std::vector<Matrix> partition_q;                        // generator of every site partition, rates included
  const std::vector<int>* partition_for_site = nullptr;   // null: every site in partition 0
  const std::vector<double>* nu = nullptr;                // rate multiplier of every site; null: all 1
  std::shared_ptr<const Tail_stats> tail_stats;           // make_tail_stats(L, tail, *nu); needed with `nu`
  Tail tail{};
  std::vector<double> knots, gamma;                       // staircase population curve (when `pop` is null)
  const Pop_model* pop = nullptr;                         // any other population curve
  const Calibration_set* calibrations = nullptr;
  std::vector<int> anchors;  // current calibration nodes
  // Optional cache of tail_ref_mismatches for the current reference sequence.
  std::shared_ptr<const std::vector<int>> ref_mismatch;
  // Check the integrity of every candidate (tests); otherwise the caller checks only the candidates it commits.
  bool verify_every_candidate = true;

  auto classes() const -> int { return partition_q.empty() ? 1 : static_cast<int>(partition_q.size()); }
  auto generator(int cls) const -> const Matrix& { return partition_q.empty() ? q : partition_q.at(cls); }
  auto cls_of(int site) const -> int { return partition_for_site ? (*partition_for_site)[site] : 0; }
  auto nu_of(int site) const -> double { return nu ? (*nu)[site] : 1.0; }
};
inline auto scaled(const Matrix& q, double f) -> Matrix {
  auto out = q;
  for (auto& row : out) { for (auto& v : row) { v *= f; } }
  return out;
}
// Grouped columns of run r without explicit treatment: their number and the sum of their multipliers.
inline auto ordinary_tally(const Model& m, const Columns& w, int r) -> Tally {
  auto out = Tally{w.ordinary(r), static_cast<double>(w.ordinary(r))};
  if (m.nu && out.n > 0) {
    auto sum = m.tail_stats->power.at(r).at(1);
    for (auto l : w.excluded[r]) { sum -= (*m.nu)[l]; }
    out.nu = static_cast<double>(sum);
  }
  return out;
}

// Exact sums for columns with one common rate multiplier per partition (`m.nu` null).
inline auto log_three(const Model& m, const Counts3& n, double t_top, double t_bottom, double t_x, double t) -> Real {
  auto cls = -1;
  auto a = Matrix{}, b = Matrix{}, c = Matrix{};
  auto out = 0.L;
  for (const auto& [k, tally] : n) {
    if (k[0] != cls) {
      cls = k[0];
      const auto& q = m.generator(cls);
      a = transition_or_stationary(q, t - t_top);
      b = lr_ctmc::transition(q, t_bottom - t);
      c = lr_ctmc::transition(q, t_x - t);
    }
    out += tally.n * std::log(three(a, b, c, k[1], k[2], k[3]));
  }
  return out;
}
inline auto log_one(const Model& m, const Counts2& n, double len) -> Real {
  auto cls = -1;
  auto a = Matrix{};
  auto out = 0.L;
  for (const auto& [k, tally] : n) {
    if (k[0] != cls) { cls = k[0]; a = transition_or_stationary(m.generator(cls), len); }
    out += tally.n * std::log(one(a, k[1], k[2]));
  }
  return out;
}

// Span (and tail scale) of the age proposal above the root, from the height `h` of the tree below the bins and the
// coalescent time scale `n` there.
inline auto above_root_span(double h, double n) -> double { return h > 0 ? h + std::min(n, h) : n; }

// Piecewise-constant age proposal on one target branch.  An empty interval has zero mass.
// On the virtual branch above the root the bins cover [hi - tail, hi] and an exponential tail of scale `tail`
// continues the first bin's weight below hi - tail.
struct Bins {
  std::vector<double> cut;
  std::vector<Real> logw;
  Real log_norm = k_neg_inf;
  double tail = 0;  // > 0: exponential tail below cut.front()
  Real tail_logw = k_neg_inf;
  auto log_density(double t) const -> Real {
    if (tail > 0 && not cut.empty() && t <= cut.front() && std::isfinite(t)) {
      return tail_logw - static_cast<Real>(cut.front() - t) / tail - log_norm;
    }
    if (cut.empty() || not (t > cut.front() && t < cut.back())) { return k_neg_inf; }
    auto k = std::upper_bound(cut.begin(), cut.end(), t) - cut.begin() - 1;
    if (k < 0 || k >= std::ssize(logw) || not (cut[k + 1] > cut[k])) { return k_neg_inf; }
    return logw[k] - log_norm;
  }
};
// Multiplier of the proposal shape for columns of mean multiplier g: g rounded to a quarter octave, so that keys
// share transition matrices.  Exactly 1 for g = 1.
inline auto shape_multiplier(double g) -> double { return std::exp2(std::round(4.0 * std::log2(g)) / 4.0); }
// Proposal shape only: columns of one key use the rounded mean multiplier of the key.
// With t_top = -infinity (the virtual branch above the root), `tail` > 0 is the span of the bins and the scale of the
// tail below them.
inline auto make_bins(const std::vector<Spectral>& q, const Sky& sky, const Counts3& n, double t_top, double t_bottom,
                      double t_x, int bins, Real offset, double tail = 0) -> Bins {
  auto out = Bins{};
  auto hi = std::min(t_bottom, t_x);
  if (not (t_top < hi)) { return out; }  // zero-length or inverted interval: no proposal mass
  auto virtual_top = t_top == -std::numeric_limits<double>::infinity();
  need(not virtual_top || (tail > 0 && std::isfinite(tail)), "tail of the branch above the root");
  auto lo = virtual_top ? hi - tail : t_top;
  out.tail = virtual_top ? tail : 0.0;
  for (auto k = 0; k <= bins; ++k) { out.cut.push_back(k == bins ? hi : lo + (hi - lo) * k / bins); }
  // exp(lambda_m f dt) on every bin for each (class, rounded multiplier): the bins are equally wide, so along the bins
  // these are geometric sequences, run in the direction where the ratio is at most 1
  struct Grid {
    int cls = 0;
    double f = 0;
    std::vector<std::array<double, 4>> xa, xb, xc;  // per bin; xa empty for the virtual branch (stationary rows)
  };
  auto grids = std::vector<Grid>{};
  auto grid_of = std::vector<std::size_t>{};
  auto width = (hi - lo) / bins;
  auto mid0 = 0.5 * (out.cut[0] + out.cut[1]), mid_last = 0.5 * (out.cut[bins - 1] + out.cut[bins]);
  for (const auto& [key, tally] : n) {
    auto f = shape_multiplier(tally.nu / static_cast<double>(tally.n));
    auto it = std::ranges::find_if(grids, [&](const Grid& g) { return g.cls == key[0] && g.f == f; });
    if (it == grids.end()) {
      auto g = Grid{key[0], f, {}, {}, {}};
      const auto& sq = q.at(key[0]);
      g.xb.resize(static_cast<std::size_t>(bins));
      g.xc.resize(static_cast<std::size_t>(bins));
      if (not virtual_top) { g.xa.resize(static_cast<std::size_t>(bins)); }
      for (auto m = 0; m < 4; ++m) {
        auto ratio = std::exp(sq.e[m] * (f * width));
        if (not virtual_top) {
          auto x = std::exp(sq.e[m] * (f * (mid0 - t_top)));
          for (auto k = 0; k < bins; ++k) { g.xa[k][m] = x; x *= ratio; }
        }
        auto xb = std::exp(sq.e[m] * (f * (t_bottom - mid_last)));
        auto xc = std::exp(sq.e[m] * (f * (t_x - mid_last)));
        for (auto k = bins - 1; k >= 0; --k) { g.xb[k][m] = xb; g.xc[k][m] = xc; xb *= ratio; xc *= ratio; }
      }
      grids.push_back(std::move(g));
      it = grids.end() - 1;
    }
    grid_of.push_back(static_cast<std::size_t>(it - grids.begin()));
  }
  // Element (i, j) of exp(tQ) from the exponentials of its eigenvalues, floored as in `Spectral`
  auto element = [](const Spectral& sq, const std::array<double, 4>& x, int i, int j) {
    auto v = 0.0;
    for (auto m = 0; m < 4; ++m) { v += x[m] * sq.uv[m][i][j]; }
    return std::max(v, 1e-300);
  };
  auto best = k_neg_inf;
  for (auto k = 0; k < bins; ++k) {
    auto mid = 0.5 * (out.cut[k] + out.cut[k + 1]);
    auto v = sky.prior(mid) - offset;
    auto i = std::size_t{0};
    for (const auto& [key, tally] : n) {
      const auto& g = grids[grid_of[i++]];
      const auto& sq = q.at(key[0]);
      auto [gs, ss, xs] = std::array{key[1], key[2], key[3]};
      if (ss == k_absent && xs == k_absent) { continue; }  // W = 1
      need(gs < 4, "absent parent of a present child");
      auto a = std::array<double, 4>{}, b = std::array<double, 4>{1., 1., 1., 1.}, c = b;
      for (auto j = 0; j < 4; ++j) {
        a[j] = virtual_top ? sq.pi[j] : element(sq, g.xa[k], gs, j);
        if (ss != k_absent) { b[j] = element(sq, g.xb[k], j, ss); }
        if (xs != k_absent) { c[j] = element(sq, g.xc[k], j, xs); }
      }
      // W in double precision, or in extended precision where the double sum would lose range
      auto wd = a[0] * b[0] * c[0] + a[1] * b[1] * c[1] + a[2] * b[2] * c[2] + a[3] * b[3] * c[3];
      if (wd > 1e-250) {
        v += tally.n * static_cast<Real>(std::log(wd));
      } else {
        auto w = 0.L;
        for (auto j = 0; j < 4; ++j) { w += static_cast<Real>(a[j]) * b[j] * c[j]; }
        v += tally.n * std::log(w);
      }
    }
    need(not std::isnan(v), "NaN bin weight");
    out.logw.push_back(v);
    if (out.cut[k + 1] > out.cut[k]) { best = std::max(best, v); }
  }
  if (not std::isfinite(best)) { out.log_norm = k_neg_inf; return out; }
  auto sum = 0.L;
  for (auto k = 0; k < bins; ++k) { sum += std::exp(out.logw[k] - best) * static_cast<Real>(out.cut[k + 1] - out.cut[k]); }
  if (out.tail > 0) {
    out.tail_logw = out.logw[0];
    sum += std::exp(out.tail_logw - best) * static_cast<Real>(out.tail);
  }
  out.log_norm = sum > 0 ? best + std::log(sum) : k_neg_inf;
  return out;
}

// H(X, v) for every node v of the tree without X's subtree: columns where both are observed and differ.
// P is skipped (S hangs from G); -1 marks nodes outside the pruned tree.
inline auto distances(const Phylo_tree& t, Columns& w, int X, int P, const Row& x) -> std::vector<int> {
  auto h = std::vector<int>(std::ssize(t), -1);
  auto cur = w.ref;
  auto differs = [&](int l) { return x[l] != k_absent && cur[l] != k_absent && cur[l] != x[l]; };
  auto cnt = 0;
  for (auto l = 0; l < w.size(); ++l) { cnt += differs(l); }
  auto visit = [&](auto&& self, int v) -> void {
    const auto& n = t.at(v);
    auto undo = std::vector<std::pair<int, std::uint8_t>>{};
    auto set = [&](int l, std::uint8_t b) {
      if (cur[l] == b) { return; }
      cnt -= differs(l);
      undo.emplace_back(l, cur[l]);
      cur[l] = b;
      cnt += differs(l);
    };
    for (auto [lo, hi] : n.missations.intervals) { for (auto l = lo; l < hi; ++l) { set(l, k_absent); } }
    for (const auto& m : n.mutations) { set(w.rank(m.site), static_cast<std::uint8_t>(index_of(m.to))); }
    if (v != P) { h[v] = cnt; }
    for (auto c : n.children) { if (c != X) { self(self, c); } }
    for (auto it = undo.rbegin(); it != undo.rend(); ++it) {
      cnt -= differs(it->first);
      cur[it->first] = it->second;
      cnt += differs(it->first);
    }
  };
  visit(visit, t.root);
  return h;
}

// Selection weight of X: 1 + tension * (Poisson deviance of its branch's event count), 0 for the root and, unless
// `cross_root`, for the children of the root.
inline auto x_weights(const Phylo_tree& t, double lambda, double a, bool cross_root = false)
    -> std::pair<std::vector<double>, double> {
  auto w = std::vector<double>(std::ssize(t), 0.0);
  auto sum = 0.0;
  for (auto v : index_order_traversal(t)) {
    if (v == t.root || (not cross_root && t.at(v).parent == t.root)) { continue; }
    auto mu = lambda * (t.at(v).t - t.at_parent_of(v).t);
    auto k = static_cast<double>(std::ssize(t.at(v).mutations));
    auto dev = mu > 0 ? 2.0 * ((k > 0 ? k * std::log(k / mu) : 0.0) - (k - mu)) : 0.0;
    w[v] = 1.0 + a * std::max(0.0, dev);
    need(std::isfinite(w[v]) && w[v] > 0, "selection weight");
    sum += w[v];
  }
  return {std::move(w), sum};
}

inline auto is_anc_or_eq(const Phylo_tree& t, int a, int b) -> bool {
  for (auto v = b; v != k_no_node; v = t.at(v).parent) { if (v == a) { return true; } }
  return false;
}

// Missing-data pattern of the pruned tree (X's subtree removed, S hanging from G), the same in s and s'.  Off X's
// ancestral line it is the tree's own pattern; a node on that line is present where a child in the pruned tree is.
// Only explicit columns (index < V) can be missing.  `anchor(u, l)` is the first node from u upwards in the pruned
// tree that is present at l, or k_no_node (the virtual parent of the root).
struct Minus {
  const Phylo_tree& t;
  Columns& w;
  int X, P, G, S;
  std::map<int, std::vector<char>> cache;
  Minus(const Phylo_tree& tree, Columns& cols, int x, int p) : t{tree}, w{cols}, X{x}, P{p} {
    G = t.at(P).parent;
    S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
  }
  auto parent(int u) const -> int { return u == S ? G : t.at(u).parent; }
  auto on_line(int u) const -> bool { return u != P && u != k_no_node && is_anc_or_eq(t, u, P); }
  auto present(int u) -> const std::vector<char>& {
    if (auto it = cache.find(u); it != cache.end()) { return it->second; }
    auto out = std::vector<char>(static_cast<std::size_t>(w.V), 0);
    if (not on_line(u)) {
      const auto& r = w.seq(u);
      for (auto l = 0; l < w.V; ++l) { out[l] = r[l] != k_absent; }
    } else {
      for (auto c : t.at(u).children) {
        const auto& pc = c == P ? present(S) : present(c);
        for (auto l = 0; l < w.V; ++l) { out[l] = out[l] || pc[l]; }
      }
    }
    return cache.emplace(u, std::move(out)).first->second;
  }
  auto present_at(int u, int j) -> bool { return u == k_no_node || j >= w.V || present(u)[j]; }
  auto anchor(int u, int j) -> int {
    auto v = u;
    while (v != k_no_node && not present_at(v, j)) { v = parent(v); }
    return v;
  }
  // Nodes strictly below anchor(u, j) down to u, top-down
  auto chain(int u, int j) -> std::vector<int> {
    auto out = std::vector<int>{};
    for (auto v = u; v != k_no_node && not present_at(v, j); v = parent(v)) { out.push_back(v); }
    std::ranges::reverse(out);
    return out;
  }
};

// Distances of the nodes on X's ancestral line counted with the pruned tree's missing-data pattern.
inline auto prune_distances(const Phylo_tree& t, Columns& w, Minus& mn, const Row& x, std::vector<int>& h) -> void {
  for (auto u = mn.G; u != k_no_node; u = t.at(u).parent) {
    const auto& r = w.seq(u);
    const auto& pr = mn.present(u);
    auto n = 0;
    for (auto l = 0; l < w.size(); ++l) {
      n += x[l] != k_absent && r[l] != k_absent && (l >= w.V || pr[l]) && r[l] != x[l];
    }
    h[u] = n;
  }
}
// log sum_j T(a -> j, t - t_a) T(j -> x, t_x - t) of one anchored column with its own multiplier (a = k_no_node:
// the virtual parent of the root)
inline auto log_anchored(const Model& m, Columns& w, const Phylo_tree& t, int l, int a, int sa, int sx, double tm,
                         double t_x) -> Real {
  auto site = w.label(l);
  auto qn = scaled(m.generator(m.cls_of(site)), m.nu_of(site));
  auto A = a == k_no_node ? stationary(qn) : lr_ctmc::transition(qn, tm - t.at(a).t);
  auto C = lr_ctmc::transition(qn, t_x - tm);
  auto sum = 0.L;
  for (auto j = 0; j < 4; ++j) { sum += static_cast<Real>(A[a == k_no_node ? 0 : sa][j]) * C[j][sx]; }
  return std::log(sum);
}

// ---------------------------------------------------------------------------------------------------------------
struct Config {
  double cost = 9.0;  // cheap score: nats per differing column
  int shortlist = 32;
  int bins = 32;
  double tension = 1.0;  // 0: X uniform
  // Full support: with probability `full_support` the target branch is drawn from every ranked branch, with weight
  // exp(-(score - best score) / full_temperature), instead of from the shortlist.  The target density is the mixture
  // of both rules, forward and reverse, so a branch outside the shortlist keeps a positive reverse probability.
  // 0 leaves the rule (and the random stream) of the shortlist alone.
  double full_support = 0.0;
  double full_temperature = 36.0;
  // Cross the root: children of the root may be moved (their parent, the root, is removed and the sibling becomes
  // the root) and the branch above the root of the pruned tree is a target (the junction becomes the new root).
  bool cross_root = false;
  // Move missing-data boundaries: where X is the only present descendant of the old junction's ancestors, or the new
  // junction's ancestors are missing where X is present, those ancestors become missing or present, with their
  // states and paths integrated out along the chain to the first present ancestor (instead of a stop).
  bool move_missing_boundaries = false;
  // Remap calibrations: the calibration targets of the candidate are found again from their sample sets, and the
  // change of every calibration density enters the ratio (instead of a stop whenever a target or its time would
  // change).  Candidates of zero density (a required monophyly broken, a time outside a hard bound) stop.
  bool remap_calibrations = false;
  // Reproduce the 9c7af44 numerics exactly (absolute Jacobi stop, library discrete sampling, unclamped binomial).
  bool legacy = false;
};
// Deliberate errors for negative controls in tests only.
// Production instantiation of `propose`: no deliberate errors.  Tests pass a type with the same members as runtime
// values to build negative controls.
struct No_faults {
  static constexpr bool drop_reverse_selection = false;
  static constexpr bool drop_old_merged_branch = false;  // omit T(g2, s2) from Z(s)
  static constexpr bool tamper_tail = false;             // one grouped column fewer in Z(s') than in Z(s)
  static constexpr std::array<double, 0> rate_factor{};  // per-partition factor applied once more in Z
  static constexpr bool pool_rates = false;              // per-column multipliers replaced by their group mean in Z
  static constexpr bool drop_full_support_reverse = false;  // reverse target probability without the full-support term
  static constexpr bool drop_root_prior = false;  // virtual branch above the root taken as probability 1 in Z
  static constexpr bool chain_from_old_state = false;  // old-side chain columns integrated from G's own state
  static constexpr bool stale_anchors = false;  // new calibration densities evaluated at the old targets
};
struct Series_use {
  std::int64_t groups = 0, fallback_groups = 0, single_columns = 0;
};
// Consistency of the model with the tree; throws Lr_error.
inline auto check_model(const Phylo_tree& t, const Model& m) -> void {
  auto L = t.num_sites();
  if (m.partition_for_site) {
    need(std::ssize(*m.partition_for_site) == L, "site partition map length");
  }
  for (auto cls = 0; cls < m.classes(); ++cls) {
    for (auto i = 0; i < 4; ++i) {
      for (auto j = 0; j < 4; ++j) { need(std::isfinite(m.generator(cls)[i][j]), "generator entry"); }
    }
  }
  if (m.nu) {
    need(std::ssize(*m.nu) == L, "rate multiplier length");
    auto grouped = std::size_t{0};
    for (const auto& block : m.tail) { grouped += block[0] + block[1] + block[2] + block[3]; }
    if (grouped > 0) {
      need(m.tail_stats && m.tail_stats->nu_max.size() == 4 * m.tail.size(), "grouped-column rate statistics");
    }
  }
  need(m.pop != nullptr || not m.knots.empty(), "population curve");
}
enum Stop : int {
  k_none = 0, k_no_target = 1, k_missing_pattern = 2, k_calibration = 3, k_age_boundary = 4, k_reverse_shortlist = 5,
  k_unrepresentable = 6, k_invalid = 7, k_reverse_unsupported = 8, k_calibration_zero = 9
};
struct Proposal {
  int stop = k_none;
  std::string reason;
  int X = -1, P = -1, G = -1, S = -1, G2 = -1, S2 = -1, e_old = -1, e_new = -1;
  double t_old = 0, tau = 0;
  Real dz = 0, dprior = 0, dq = 0, selection = 0, log_r = 0;
  Real dcal = 0;  // change of the calibration densities (part of dprior)
  bool remapped = false;  // a calibration target or its time changes (remap_calibrations)
  Real q_fwd = 0, q_rev = 0;  // log q(s'|s), log q(s|s') without the path factors
  std::optional<Phylo_tree> candidate;  // also kept after a k_calibration_zero stop, for checks
  std::vector<int> anchors;
  // Seconds since the start of propose() at the end of: setup and distances, targets and time, Z and densities,
  // candidate, calibrations and reverse selection (0: not reached)
  std::array<double, 5> stage{};
  Series_use series{};
  // Diagnostics: number of ranked target branches, positions of S and S2 in the ranking (-1 if absent) and whether
  // the full-support rule drew the target
  int ranked = 0, rank_s = -1, rank_s2 = -1;
  bool full_draw = false;
  // Columns whose old or new junction top is missing in the pruned tree (moving missing-data boundaries)
  int anchored_old = 0, anchored_new = 0;
};

inline auto lambda_of(const Model& m, Columns& w) -> double {
  auto lambda = 0.0;
  for (auto l = 0; l < w.size(); ++l) {
    auto site = w.label(l);
    const auto& q = m.generator(m.cls_of(site));
    lambda -= m.nu ? m.nu_of(site) * q[w.ref[l]][w.ref[l]] : q[w.ref[l]][w.ref[l]];
  }
  for (auto r = 0; r < w.runs(); ++r) {
    if (w.run_start(r) == w.bounds[r]) { continue; }
    auto c = Columns::run_base(r);
    const auto& q = m.generator(m.cls_of(w.run_start(r)));
    lambda -= (m.nu ? ordinary_tally(m, w, r).nu : static_cast<double>(w.ordinary(r))) * q[c][c];
  }
  return lambda;
}

// Coalescent skeleton (every internal node but P) and tips.
inline auto skeleton(const Phylo_tree& t, const Model& m, int P) -> Sky {
  auto sky = Sky{};
  sky.knots = m.knots;
  sky.gamma = m.gamma;
  sky.pop = m.pop;
  for (auto v : index_order_traversal(t)) {
    if (t.at(v).is_tip()) { sky.tips.push_back(t.at(v).t); }
    else if (v != P) { sky.events.push_back(t.at(v).t); }
  }
  sky.prepare();
  return sky;
}

// Shortlist ranking of target branches (bottom node v, top node in the pruned tree); a function of the pruned tree.
inline auto ranking(const Phylo_tree& t, const std::vector<int>& h, int P, int G, double t_x, double lambda,
                    const Config& cfg) -> std::vector<std::pair<double, int>> {
  auto top = [&](int v) { auto p = t.at(v).parent; return p == P ? G : p; };
  auto out = std::vector<std::pair<double, int>>{};
  for (auto v = 0; v < std::ssize(h); ++v) {
    if (h[v] < 0) { continue; }
    auto up = top(v);
    if (up == k_no_node) {
      // Root of the pruned tree: the virtual branch above it
      if (cfg.cross_root) { out.emplace_back(cfg.cost * h[v] + lambda * std::max(0.0, t_x - t.at(v).t), v); }
      continue;
    }
    if (t.at(up).t >= t_x) { continue; }
    auto near_top = cfg.cost * h[up] + lambda * (t_x - t.at(up).t);
    auto near_bottom = cfg.cost * h[v] + lambda * std::max(0.0, t_x - t.at(v).t);
    out.emplace_back(std::min(near_top, near_bottom), v);
  }
  std::ranges::sort(out);
  return out;
}
// log c_v - log sum_{u != excluded} c_u of the full-support rule, c_v = exp(-(score_v - best score) / temperature),
// for every ranked branch v (indexed by node; -inf elsewhere and for `excluded`).
inline auto full_support_log_probs(const std::vector<std::pair<double, int>>& rank, int excluded, double temperature,
                                   int nodes) -> std::vector<Real> {
  auto out = std::vector<Real>(static_cast<std::size_t>(nodes), -std::numeric_limits<Real>::infinity());
  if (rank.empty()) { return out; }
  auto best = rank.front().first;
  auto sum = 0.L;
  for (const auto& [c, v] : rank) {
    if (v == excluded) { continue; }
    out[v] = -static_cast<Real>(c - best) / temperature;
    sum += std::exp(out[v]);
  }
  if (not (sum > 0)) { return std::vector<Real>(out.size(), -std::numeric_limits<Real>::infinity()); }
  auto log_sum = std::log(sum);
  for (const auto& [c, v] : rank) { if (v != excluded) { out[v] -= log_sum; } }
  return out;
}
// log((1 - eps) a + eps b) from log a and log b
inline auto log_mixture(Real log_a, Real log_b, double eps) -> Real {
  auto x = std::log1p(-static_cast<Real>(eps)) + log_a;
  auto y = std::log(static_cast<Real>(eps)) + log_b;
  auto hi = std::max(x, y);
  if (not std::isfinite(hi)) { return hi; }
  return hi + std::log(std::exp(x - hi) + std::exp(y - hi));
}
inline auto shortlist(const std::vector<std::pair<double, int>>& rank, int excluded, int k) -> std::vector<int> {
  auto out = std::vector<int>{};
  for (const auto& [c, v] : rank) {
    if (v == excluded) { continue; }
    out.push_back(v);
    if (std::ssize(out) == k) { break; }
  }
  return out;
}

struct Branch {
  Bins bins;
  Counts3 n3;
  Real z1 = 0;
  // Columns (index) where X is present and the branch's top is missing in the pruned tree, with their anchors
  std::vector<std::pair<int, int>> anchored;
};
// Exact log T(top, bottom) of a branch of length len with a common rate per partition, from its n3 counts.
inline auto log_one_of(const Model& m, const Branch& b, double len) -> Real {
  auto n1 = Counts2{};
  for (const auto& [k, tally] : b.n3) { n1[{k[0], k[1], k[2]}] += tally; }
  return log_one(m, n1, len);
}
// Integrated quantities for joining X on the branch above v of the pruned tree.  `z1` is exact with a common rate
// per partition; with per-column multipliers it is the proposal-shape value of `make_bins`.
// With `minus`, presence is that of the pruned tree, and columns whose top is missing there are anchored.
inline auto branch_info(const Phylo_tree& t, Columns& w, const Model& m, const std::vector<Spectral>& spectral,
                        const Sky& sky, const Row& x, int v, int top, double t_x, int bins, Minus* minus = nullptr)
    -> Branch {
  auto b = Branch{};
  const auto& ru = top == k_no_node ? w.ref : w.seq(top);  // virtual parent of the root: present everywhere
  const auto& rv = w.seq(v);
  auto n1 = Counts2{};
  auto feasible = true;
  auto flat = std::vector<Tally>(static_cast<std::size_t>(125 * m.classes()));
  const auto* pu = minus && top != k_no_node ? &minus->present(top) : nullptr;
  const auto* pv = minus ? &minus->present(v) : nullptr;
  for (auto l = 0; l < w.size(); ++l) {
    auto su = static_cast<int>(ru[l]), sv = static_cast<int>(rv[l]);
    if (pu && l < w.V && not (*pu)[l]) { su = k_absent; }
    if (pv && l < w.V && not (*pv)[l]) { sv = k_absent; }
    if (su == k_absent && x[l] != k_absent) {
      if (minus) { b.anchored.emplace_back(l, minus->anchor(top, l)); continue; }
      feasible = false;
    }
    auto site = w.label(l);
    auto& f = flat[125 * m.cls_of(site) + 25 * su + 5 * sv + x[l]];
    ++f.n;
    f.nu += m.nu_of(site);
  }
  for (auto i = 0; i < std::ssize(flat); ++i) {
    if (not flat[i].n) { continue; }
    auto cls = i / 125, k = i % 125;
    b.n3[{cls, k / 25, (k / 5) % 5, k % 5}] += flat[i];
    n1[{cls, k / 25, (k / 5) % 5}] += flat[i];
  }
  if (not feasible) { return b; }  // joining here would change which nodes are missing: zero mass
  for (auto r = 0; r < w.runs(); ++r) {
    if (w.ordinary(r)) {
      auto c = Columns::run_base(r);
      auto cls = m.cls_of(w.run_start(r));
      auto tally = ordinary_tally(m, w, r);
      b.n3[{cls, c, c, c}] += tally;
      n1[{cls, c, c}] += tally;
    }
  }
  auto t_top = top == k_no_node ? -std::numeric_limits<double>::infinity() : t.at(top).t;
  auto len = t.at(v).t - t_top;
  if (not (len > 0)) { return b; }
  if (m.nu) {
    auto z = 0.L;
    for (const auto& [k, tally] : n1) {
      auto a = spectral.at(k[0])(tally.nu / static_cast<double>(tally.n) * len);
      z += tally.n * std::log(one(a, k[1], k[2]));
    }
    b.z1 = z;
  } else {
    b.z1 = log_one(m, n1, len);
  }
  auto tail = 0.0;
  if (top == k_no_node) {
    // Span of the bins above the root: the height H of the tree below them plus one coalescent time scale, at most
    // H, so that the bins stay within twice the tree's depth, where the population function is evaluated anyway
    auto hi = std::min(t.at(v).t, t_x);
    tail = above_root_span(sky.tips.back() - hi, std::exp(sky.logN(hi)));
  }
  b.bins = make_bins(spectral, sky, b.n3, t_top, t.at(v).t, t_x, bins, b.z1, tail);
  if (not b.anchored.empty() && std::isfinite(b.bins.log_norm)) {
    // Proposal shape of the anchored columns: sum_j T(a -> j, mid - t_A) T(j -> x, t_x - mid), keyed by the anchor,
    // its state, X's state and the rounded multiplier
    auto keys = std::map<std::tuple<int, int, int, int, double>, std::size_t>{};
    for (auto [l, a] : b.anchored) {
      auto site = w.label(l);
      auto sa = a == k_no_node ? 0 : static_cast<int>(w.seq(a)[l]);
      ++keys[{a, m.cls_of(site), sa, x[l], shape_multiplier(m.nu_of(site))}];
    }
    auto best = k_neg_inf;
    for (std::size_t k = 0; k < b.bins.logw.size(); ++k) {
      auto mid = 0.5 * (b.bins.cut[k] + b.bins.cut[k + 1]);
      for (const auto& [key, n] : keys) {
        auto [a, cls, sa, sx, f] = key;
        auto t_a = a == k_no_node ? -std::numeric_limits<double>::infinity() : t.at(a).t;
        const auto& sq = spectral.at(cls);
        auto A = sq(a == k_no_node ? std::numeric_limits<double>::infinity() : f * (mid - t_a));
        auto C = sq(f * (t_x - mid));
        auto sum = 0.L;
        for (auto j = 0; j < 4; ++j) { sum += static_cast<Real>(A[sa][j]) * C[j][sx]; }
        b.bins.logw[k] += static_cast<Real>(n) * std::log(sum);
      }
      if (b.bins.cut[k + 1] > b.bins.cut[k]) { best = std::max(best, b.bins.logw[k]); }
    }
    auto sum = 0.L;
    for (std::size_t k = 0; k < b.bins.logw.size(); ++k) {
      sum += std::exp(b.bins.logw[k] - best) * static_cast<Real>(b.bins.cut[k + 1] - b.bins.cut[k]);
    }
    if (b.bins.tail > 0) {
      b.bins.tail_logw = b.bins.logw[0];
      sum += std::exp(b.bins.tail_logw - best) * static_cast<Real>(b.bins.tail);
    }
    b.bins.log_norm = sum > 0 ? best + std::log(sum) : k_neg_inf;
  }
  return b;
}

inline auto log_sum_exp(const std::vector<Real>& v) -> Real {
  auto best = k_neg_inf;
  for (auto x : v) { best = std::max(best, x); }
  if (not std::isfinite(best)) { return best; }
  auto sum = 0.L;
  for (auto x : v) { sum += std::exp(x - best); }
  return best + std::log(sum);
}

// Columns grouped by the states (G, S, X, G2, S2), 4 = absent; constant grouped columns stay implicit.
struct Group {
  std::vector<std::size_t> explicit_ids;  // column labels + 1
  std::size_t start = 0, count = 0;       // implicit labels start .. start + count + holes - 1 (labels + 1)
  std::vector<std::size_t> holes;
  auto n() const -> std::size_t { return explicit_ids.size() + count - holes.size(); }
  auto at(std::size_t j) const -> std::size_t {
    need(j < n(), "group rank");
    if (j < explicit_ids.size()) { return explicit_ids[j]; }
    j -= explicit_ids.size();
    return start + j + static_cast<std::size_t>(std::upper_bound(holes.begin(), holes.end(), j) - holes.begin());
  }
};
using Key = std::array<int, 6>;  // partition, then the states of G, S, X, G2, S2
// With `minus`, presence is that of the pruned tree and the columns in `skip` (anchored) are left out.
inline auto groups(Columns& w, const Model& m, const std::array<int, 5>& nodes, Minus* minus = nullptr,
                   const std::vector<char>* skip = nullptr) -> std::map<Key, Group> {
  auto out = std::map<Key, Group>{};
  auto rows = std::array<const Row*, 5>{};
  for (auto k = 0; k < 5; ++k) { rows[k] = nodes[k] == k_no_node ? &w.ref : &w.seq(nodes[k]); }  // virtual: present
  auto pres = std::array<const std::vector<char>*, 5>{};
  if (minus) {
    for (auto k = 0; k < 5; ++k) {
      if (nodes[k] != k_no_node && k != 2) { pres[k] = &minus->present(nodes[k]); }  // X (k = 2) keeps its own row
    }
  }
  auto skipped = std::size_t{0};
  auto flat = std::vector<std::vector<std::size_t>>(static_cast<std::size_t>(3125 * m.classes()));
  for (auto l = 0; l < w.size(); ++l) {
    if (skip && (*skip)[l]) { ++skipped; continue; }
    auto site = w.label(l);
    auto i = 0;
    for (auto k = 0; k < 5; ++k) {
      auto st = static_cast<int>((*rows[k])[l]);
      if (pres[k] && l < w.V && not (*pres[k])[l]) { st = k_absent; }
      i = 5 * i + st;
    }
    flat[3125 * m.cls_of(site) + i].push_back(static_cast<std::size_t>(site) + 1);
  }
  for (auto i = 0; i < std::ssize(flat); ++i) {
    if (flat[i].empty()) { continue; }
    auto key = Key{};
    key[0] = i / 3125;
    for (auto k = 5, v = i % 3125; k >= 1; --k, v /= 5) { key[k] = v % 5; }
    out[key].explicit_ids = std::move(flat[i]);
  }
  for (auto r = 0; r < w.runs(); ++r) {
    auto start = static_cast<std::size_t>(w.run_start(r));
    auto size = static_cast<std::size_t>(w.bounds[r]) - start;
    if (size == 0) { continue; }
    auto c = Columns::run_base(r);
    auto& g = out[Key{m.cls_of(w.run_start(r)), c, c, c, c, c}];
    need(g.count == 0, "two runs of grouped columns with one partition and base");
    g.start = start + 1;
    g.count = size;
    for (auto l : w.excluded[r]) { g.holes.push_back(static_cast<std::size_t>(l) - start - g.holes.size()); }
  }
  auto coverage = skipped;
  for (const auto& [k, g] : out) { coverage += g.n(); }
  need(coverage == static_cast<std::size_t>(w.L), "column coverage");
  return out;
}

// Pool of column ranks 0..left-1 for drawing random subsets without replacement.
struct Pool {
  std::size_t left;
  std::map<std::size_t, std::size_t> swap;
  auto at(std::size_t i) const -> std::size_t { auto j = swap.find(i); return j == swap.end() ? i : j->second; }
  auto pop(Engine& rng) -> std::size_t {
    auto i = std::uniform_int_distribution<std::size_t>(0, left - 1)(rng);
    auto old = at(i), last = at(--left);
    if (i != left) { swap[i] = last; }
    swap.erase(left);
    return old;
  }
};

// A drawn event time that rounds onto an endpoint or onto the previous event.
struct Unrepresentable {};

// Draw the junction states and conditional paths of s' and write the candidate tree.
// Calls f(i) for every i in [0, n) independently with probability p, by geometric skips.
template <typename F>
inline auto thin(std::size_t n, double p, Engine& rng, F&& f) -> void {
  if (not (p > 0)) { return; }
  if (p >= 1) {
    for (std::size_t i = 0; i < n; ++i) { f(i); }
    return;
  }
  auto log_fail = std::log1p(-static_cast<Real>(p));
  for (std::size_t i = 0;;) {
    auto k = std::floor(std::log(lr_ctmc::detail::uniform(rng)) / log_fail);
    if (not (k < static_cast<Real>(n - i))) { return; }
    i += static_cast<std::size_t>(k);
    f(i);
    if (++i >= n) { return; }
  }
}
// Probability that the bridge a -> a of duration t under q has at least one jump.
inline auto nonempty_bridge(const Matrix& q, double t, int a) -> Real {
  auto law = lr_ctmc::detail::Law{q, t, a, a};
  return -std::expm1(law.logempty);
}

// Draw the junction states and conditional paths of s' and write the candidate tree.  With per-column multipliers
// (`m.nu`), every column of a group with differing states is drawn on its own; the columns of a group whose present
// states are all one base c are drawn by thinning: every column is proposed with a bound that holds for the largest
// multiplier of the group (the probability that P differs from c and that a bridge c -> c jumps both increase with
// the multiplier of a reversible generator) and kept with the ratio of its own probability to the bound.
// Columns whose old or new junction top is missing in the pruned tree (`old_anchored`, `new_anchored`: column index and
// anchor, see `Minus`) are left out of `gs` and handled here: the new chain's states are drawn top-down given the
// anchor's state and X's, its paths as bridges, and the old chain becomes missing.
struct Anchored {
  Minus* minus = nullptr;
  const std::vector<std::pair<int, int>>* old_cols = nullptr;
  const std::vector<std::pair<int, int>>* new_cols = nullptr;
};
inline auto write_candidate(const Phylo_tree& src, Columns& w, const std::map<Key, Group>& gs, const Model& m,
                            int X, int P, int G, int S, int G2, int S2, double tau, Engine& rng, bool legacy,
                            bool verify = true, const Anchored& anch = {}) -> Phylo_tree {
  auto t = src;
  // G or G2 may be the virtual parent of the root (k_no_node, time -infinity): no path on its edge, and the
  // junction state below it is drawn with the stationary distribution.
  constexpr auto neg_inf = -std::numeric_limits<double>::infinity();
  auto virtual_g = G == k_no_node, virtual_g2 = G2 == k_no_node;
  auto t_g = virtual_g ? neg_inf : t.at(G).t, t_s = t.at(S).t, t_x = t.at(X).t;
  auto t_g2 = virtual_g2 ? neg_inf : t.at(G2).t, t_s2 = t.at(S2).t;
  auto a = Matrix{}, b = Matrix{}, c = Matrix{};
  auto abc_cls = -1;
  // paths[edge][column label + 1], times relative to the edge start; edges: 0 G->S, 1 G2->P, 2 P->S2, 3 P->X
  auto paths = std::array<std::map<std::size_t, lr_ctmc::Path>, 4>{};
  auto p_state = std::vector<std::int8_t>(static_cast<std::size_t>(w.V) + 1, -1);
  const auto len = std::array<double, 4>{t_s - t_g, tau - t_g2, t_s2 - tau, t_x - tau};
  auto put = [&](int edge, std::size_t label, lr_ctmc::Path path) {
    need(paths[edge].emplace(label, std::move(path)).second, "duplicate path");
  };
  // Junction states of grouped columns (labels >= V) that differ from the reference, when the junction becomes the
  // root (no path above it carries the difference)
  auto root_grouped = std::map<int, int>{};
  auto set_p = [&](std::size_t col, int j) {
    if (col <= static_cast<std::size_t>(w.V)) {
      p_state[col] = static_cast<std::int8_t>(j);
    } else if (virtual_g2 && j != k_absent) {
      auto site = static_cast<int>(col) - 1;
      if (j != index_of(t.ref_sequence[site])) { root_grouped[site] = j; } else { root_grouped.erase(site); }
    }
  };
  // One column with its own multiplier: junction state and the paths of its four edges.
  auto single = [&](const Matrix& qn, std::size_t col, int g, int s, int x, int g2, int s2) {
    auto j = static_cast<int>(k_absent);
    if (s2 != k_absent || x != k_absent) {
      need(g2 < 4, "absent parent of a present junction");
      auto an = transition_or_stationary(qn, len[1]);
      auto bn = s2 == k_absent ? Matrix{} : lr_ctmc::transition(qn, len[2]);
      auto cn = x == k_absent ? Matrix{} : lr_ctmc::transition(qn, len[3]);
      auto wj = std::array<Real, 4>{};
      auto total = 0.L;
      for (auto k = 0; k < 4; ++k) {
        wj[k] = static_cast<Real>(an[g2][k]) * (s2 == k_absent ? 1.L : bn[k][s2]) * (x == k_absent ? 1.L : cn[k][x]);
        total += wj[k];
      }
      need(total > 0 && std::isfinite(total), "junction normalisation");
      auto u = static_cast<Real>(u01(rng)) * total;
      j = -1;
      for (auto k = 0; k < 4; ++k) {
        if (not (wj[k] > 0)) { continue; }
        j = k;
        u -= wj[k];
        if (u <= 0) { break; }
      }
      need(j >= 0, "junction choice");
    }
    set_p(col, j);
    auto one_path = [&](int edge, int from, int to) {
      auto smp = lr_ctmc::sample(qn, len[edge], from, to, 1, rng);
      for (auto& [i, path] : smp) { put(edge, col, std::move(path)); }
    };
    if (j != k_absent) {
      if (not virtual_g2) { one_path(1, g2, j); }
      if (s2 != k_absent) { one_path(2, j, s2); }
      if (x != k_absent) { one_path(3, j, x); }
    }
    if (s != k_absent && not virtual_g) { one_path(0, g, s); }
  };
  auto hetero = [&](int cls, const Group& site, int g, int s, int x, int g2, int s2) {
    const auto& q = m.generator(cls);
    auto n = site.n();
    auto col_of = [&](std::size_t i) { return site.at(i); };
    auto nu_at = [&](std::size_t i) { return m.nu_of(static_cast<int>(col_of(i)) - 1); };
    auto states = std::array<int, 5>{g, s, x, g2, s2};
    auto base = -1;
    auto constant = true;
    for (auto v : states) {
      if (v == k_absent) { continue; }
      if (base < 0) { base = v; }
      constant = constant && v == base;
    }
    if (base < 0) {  // absent everywhere
      for (std::size_t i = 0; i < n; ++i) { set_p(col_of(i), k_absent); }
      return;
    }
    auto all_single = [&]() {
      for (std::size_t i = 0; i < n; ++i) { single(scaled(q, nu_at(i)), col_of(i), g, s, x, g2, s2); }
    };
    if (not constant) { all_single(); return; }
    auto nu_max = 0.0;
    for (auto id : site.explicit_ids) { nu_max = std::max(nu_max, m.nu_of(static_cast<int>(id) - 1)); }
    if (site.count > site.holes.size()) {
      nu_max = std::max(nu_max, m.tail_stats->nu_max.at(w.run_of(static_cast<int>(site.start) - 1)));
    }
    auto qmax = scaled(q, nu_max);
    auto junction = s2 != k_absent || x != k_absent;
    auto special = std::map<std::size_t, int>{};
    if (junction) {
      need(g2 < 4, "absent parent of a present junction");
      auto am = transition_or_stationary(qmax, len[1]);
      auto off = 0.L;
      for (auto k = 0; k < 4; ++k) { if (k != base) { off += am[base][k]; } }
      auto den = static_cast<Real>(am[base][base]);
      if (s2 != k_absent) { den *= lr_ctmc::transition(qmax, len[2])[base][base]; }
      if (x != k_absent) { den *= lr_ctmc::transition(qmax, len[3])[base][base]; }
      auto bound = static_cast<double>(off / den * (1 + 1e-9L));
      if (not (bound < 1)) { all_single(); return; }
      thin(n, bound, rng, [&](std::size_t i) {
        auto qn = scaled(q, nu_at(i));
        auto an = transition_or_stationary(qn, len[1]);
        auto bn = s2 == k_absent ? Matrix{} : lr_ctmc::transition(qn, len[2]);
        auto cn = x == k_absent ? Matrix{} : lr_ctmc::transition(qn, len[3]);
        auto wj = std::array<Real, 4>{};
        auto total = 0.L;
        for (auto k = 0; k < 4; ++k) {
          wj[k] = static_cast<Real>(an[base][k]) * (s2 == k_absent ? 1.L : bn[k][base]) *
                  (x == k_absent ? 1.L : cn[k][base]);
          total += wj[k];
        }
        auto u = static_cast<Real>(u01(rng)) * static_cast<Real>(bound);
        for (auto k = 0; k < 4; ++k) {
          if (k == base) { continue; }
          u -= wj[k] / total;
          if (u < 0) { special.emplace(i, k); return; }
        }
      });
      for (std::size_t i = 0; i < n; ++i) { set_p(col_of(i), base); }
      for (const auto& [i, j] : special) {
        auto qn = scaled(q, nu_at(i));
        auto col = col_of(i);
        set_p(col, j);
        auto one_path = [&](int edge, int from, int to) {
          auto smp = lr_ctmc::sample(qn, len[edge], from, to, 1, rng);
          for (auto& [k, path] : smp) { put(edge, col, std::move(path)); }
        };
        if (not virtual_g2) { one_path(1, base, j); }
        if (s2 != k_absent) { one_path(2, j, base); }
        if (x != k_absent) { one_path(3, j, base); }
      }
    } else {
      for (std::size_t i = 0; i < n; ++i) { set_p(col_of(i), k_absent); }
    }
    // Bridges base -> base: edges below P for the columns whose junction is base, and G -> S for all.
    for (auto edge = 0; edge < 4; ++edge) {
      auto present = edge == 0 ? (s != k_absent && not virtual_g)
                   : edge == 1 ? (junction && not virtual_g2)
                   : edge == 2 ? (junction && s2 != k_absent)
                               : (junction && x != k_absent);
      if (not present) { continue; }
      auto bound = static_cast<double>(nonempty_bridge(qmax, len[edge], base) * (1 + 1e-9L));
      thin(n, std::min(1.0, bound), rng, [&](std::size_t i) {
        if (edge != 0 && special.contains(i)) { return; }
        auto qn = scaled(q, nu_at(i));
        auto law = lr_ctmc::detail::Law{qn, len[edge], base, base};
        auto p = -std::expm1(law.logempty);
        if (static_cast<Real>(u01(rng)) * static_cast<Real>(std::min(1.0, bound)) < p) {
          put(edge, col_of(i), law.draw(len[edge], rng));
        }
      });
    }
  };
  for (const auto& [key, site] : gs) {
    auto [cls, g, s, x, g2, s2] = key;
    if (site.n() == 0) { continue; }
    if (m.nu) { hetero(cls, site, g, s, x, g2, s2); continue; }
    const auto& q = m.generator(cls);
    if (cls != abc_cls) {
      abc_cls = cls;
      a = transition_or_stationary(q, tau - t_g2);
      b = lr_ctmc::transition(q, t_s2 - tau);
      c = lr_ctmc::transition(q, t_x - tau);
    }
    auto options = std::vector<std::pair<Real, int>>{};
    if (s2 == k_absent && x == k_absent) {
      options.emplace_back(1.L, k_absent);
    } else {
      need(g2 < 4, "absent parent of a present junction");
      for (auto j = 0; j < 4; ++j) {
        options.emplace_back(static_cast<Real>(a[g2][j]) * (s2 == k_absent ? 1.L : b[j][s2]) *
                             (x == k_absent ? 1.L : c[j][x]), j);
      }
      std::ranges::sort(options);
    }
    auto total = 0.L;
    for (auto& o : options) {
      need(std::isfinite(o.first) && o.first >= 0, "junction weight");
      total += o.first;
    }
    need(total > 0 && std::isfinite(total), "junction normalisation");
    auto pool = Pool{site.n(), {}};
    auto rem = total;
    auto subsets = std::vector<std::pair<int, std::vector<std::size_t>>>{};
    auto main_state = options.back().second;
    for (auto i = 0; i + 1 < std::ssize(options); ++i) {
      auto [wt, j] = options[i];
      auto p = static_cast<double>(wt / rem);
      if (not legacy) { p = std::clamp(p, 0.0, 1.0); }
      auto n = wt > 0 ? std::binomial_distribution<std::size_t>(pool.left, p)(rng) : 0;
      rem -= wt;
      auto cols = std::vector<std::size_t>{};
      for (std::size_t h = 0; h < n; ++h) { cols.push_back(site.at(pool.pop(rng))); }
      subsets.emplace_back(j, std::move(cols));
    }
    auto main_n = pool.left;
    auto main_at = [&](std::size_t i) { return site.at(pool.at(i)); };
    auto draw = [&](int edge, double len, int from, int to, std::size_t n, auto&& label) {
      if (n == 0) { return; }
      auto smp = lr_ctmc::sample(q, len, from, to, n, rng);
      for (auto& [i, path] : smp) { need(paths[edge].emplace(label(i), std::move(path)).second, "duplicate path"); }
    };
    for (const auto& [j, cols] : subsets) {
      auto lab = [&](std::size_t i) { return cols[i]; };
      if (j != k_absent) {
        if (not virtual_g2) { draw(1, tau - t_g2, g2, j, cols.size(), lab); }
        if (s2 != k_absent) { draw(2, t_s2 - tau, j, s2, cols.size(), lab); }
        if (x != k_absent) { draw(3, t_x - tau, j, x, cols.size(), lab); }
      }
      for (auto col : cols) { set_p(col, j); }
    }
    if (main_state != k_absent) {
      if (not virtual_g2) { draw(1, tau - t_g2, g2, main_state, main_n, main_at); }
      if (s2 != k_absent) { draw(2, t_s2 - tau, main_state, s2, main_n, main_at); }
      if (x != k_absent) { draw(3, t_x - tau, main_state, x, main_n, main_at); }
    }
    for (auto col : site.explicit_ids) {
      if (col <= static_cast<std::size_t>(w.V) && p_state[col] < 0) { p_state[col] = static_cast<std::int8_t>(main_state); }
    }
    if (virtual_g2 && main_state != k_absent && main_state != g2) {  // g2: the reference state of the group
      for (std::size_t i = 0; i < main_n; ++i) {
        auto col = main_at(i);
        if (col > static_cast<std::size_t>(w.V)) { set_p(col, main_state); }
      }
    }
    if (s != k_absent && not virtual_g) {
      auto lab = [&](std::size_t i) { return site.at(i); };
      draw(0, t_s - t_g, g, s, site.n(), lab);
    }
  }

  // Anchored columns: new states of chain nodes (k_absent for the old chain) and the paths above them
  auto overrides = std::map<int, std::map<int, std::uint8_t>>{};
  auto chain_paths = std::map<int, std::map<std::size_t, lr_ctmc::Path>>{};
  if (anch.minus) {
    auto& mn = *anch.minus;
    auto old_set = std::set<int>{};
    for (auto [l, a] : *anch.old_cols) {
      old_set.insert(l);
      for (auto n : mn.chain(G, l)) { overrides[n][l] = k_absent; }
    }
    auto new_set = std::set<int>{};
    for (auto [l, a] : *anch.new_cols) { new_set.insert(l); }
    auto state_of = [&](int v, int l) -> int {  // pruned-tree state
      if (v == k_no_node) { return w.ref[l]; }
      return mn.present_at(v, l) ? static_cast<int>(w.seq(v)[l]) : static_cast<int>(k_absent);
    };
    auto draw_among = [&](const std::array<Real, 4>& wj) {
      auto total = wj[0] + wj[1] + wj[2] + wj[3];
      need(total > 0 && std::isfinite(total), "chain state normalisation");
      auto u = static_cast<Real>(u01(rng)) * total;
      auto j = -1;
      for (auto k = 0; k < 4; ++k) {
        if (not (wj[k] > 0)) { continue; }
        j = k;
        u -= wj[k];
        if (u <= 0) { break; }
      }
      need(j >= 0, "chain state choice");
      return j;
    };
    auto bridge = [&](const Matrix& qn, double len, int from, int to) {
      auto smp = lr_ctmc::sample(qn, len, from, to, 1, rng);
      need(smp.size() <= 1, "bridge sample");
      return smp.empty() ? lr_ctmc::Path{} : std::move(smp.begin()->second);
    };
    for (auto [l, a] : *anch.new_cols) {
      auto site = w.label(l);
      auto col = static_cast<std::size_t>(site) + 1;
      auto qn = scaled(m.generator(m.cls_of(site)), m.nu_of(site));
      auto xs = static_cast<int>(w.seq(X)[l]);
      auto prev = a == k_no_node ? -1 : static_cast<int>(w.seq(a)[l]);
      auto t_prev = a == k_no_node ? neg_inf : t.at(a).t;
      auto step = [&](double t_here) {
        auto A = prev < 0 ? stationary(qn) : lr_ctmc::transition(qn, t_here - t_prev);
        auto C = lr_ctmc::transition(qn, t_x - t_here);
        auto wj = std::array<Real, 4>{};
        for (auto j = 0; j < 4; ++j) { wj[j] = static_cast<Real>(A[prev < 0 ? 0 : prev][j]) * C[j][xs]; }
        return draw_among(wj);
      };
      for (auto n : mn.chain(G2, l)) {
        auto j = step(t.at(n).t);
        if (prev >= 0) {
          auto path = bridge(qn, t.at(n).t - t_prev, prev, j);
          if (n == S) { put(0, col, std::move(path)); } else { chain_paths[n].emplace(col, std::move(path)); }
        }
        overrides[n][l] = static_cast<std::uint8_t>(j);
        prev = j;
        t_prev = t.at(n).t;
      }
      need(prev >= 0, "chain without a top state");
      auto j = step(tau);
      set_p(col, j);
      put(1, col, bridge(qn, tau - t_prev, prev, j));
      put(3, col, bridge(qn, t_x - tau, j, xs));
      auto s_state = state_of(S, l);
      if (s_state != k_absent && not virtual_g && not old_set.contains(l)) {
        put(0, col, bridge(qn, t_s - t_g, state_of(G, l), s_state));
      }
    }
    for (auto [l, a] : *anch.old_cols) {
      if (new_set.contains(l)) { continue; }
      auto site = w.label(l);
      single(scaled(m.generator(m.cls_of(site)), m.nu_of(site)), static_cast<std::size_t>(site) + 1, k_absent,
             k_absent, static_cast<int>(w.seq(X)[l]), state_of(G2, l), state_of(S2, l));
    }
  }
  // Rows of the candidate: those of s with the chain overrides
  auto overridden = std::map<int, Row>{};
  for (const auto& [v, changed] : overrides) {
    auto r = v == k_no_node ? w.ref : w.seq(v);
    for (auto [l, st] : changed) { r[l] = st; }
    overridden.emplace(v, std::move(r));
  }
  auto row_of = [&](int v) -> const Row& {
    if (auto it = overridden.find(v); it != overridden.end()) { return it->second; }
    return v == k_no_node ? w.ref : w.seq(v);
  };

  auto replace_child = [&](int parent, int from, int to) {
    auto& ch = t.at(parent).children;
    auto it = std::ranges::find(ch, from);
    need(it != ch.end(), "child slot");
    *it = to;
  };
  if (virtual_g) { t.root = S; } else { replace_child(G, P, S); }
  t.at(S).parent = G;
  if (virtual_g2) { t.root = P; } else { replace_child(G2, S2, P); }
  t.at(P).parent = G2;
  replace_child(P, S, S2);
  t.at(S2).parent = P;
  t.at(P).t = tau;

  // The root's mutations and missing intervals are differences from the reference sequence
  const auto& row_g = row_of(virtual_g ? k_no_node : G);
  const auto& row_g2 = row_of(virtual_g2 ? k_no_node : G2);
  const auto& row_s = row_of(S);
  const auto& row_s2 = row_of(S2);
  const auto& row_x = w.seq(X);
  auto row_p = Row(static_cast<std::size_t>(w.V));
  for (auto l = 0; l < w.V; ++l) {
    auto v = p_state[static_cast<std::size_t>(l) + 1];
    need(v >= 0, "junction state");
    row_p[l] = static_cast<std::uint8_t>(v);
  }
  auto edge_nodes = std::array<int, 4>{S, P, S2, X};
  auto parent_rows = std::array<const Row*, 4>{&row_g, &row_g2, &row_p, &row_p};
  auto child_rows = std::array<const Row*, 4>{&row_s, &row_p, &row_s2, &row_x};
  for (auto e = 0; e < 4; ++e) {
    auto& v = t.at(edge_nodes[e]);
    const auto& up = *parent_rows[e];
    const auto& down = *child_rows[e];
    v.mutations.clear();
    v.missations.from_states.clear();
    v.missations.intervals.clear();
    for (auto l = 0; l < w.V;) {
      if (down[l] == k_absent && up[l] != k_absent) {
        auto lo = l;
        while (l < w.V && down[l] == k_absent && up[l] != k_absent) {
          if (up[l] != w.ref[l]) { v.missations.from_states.emplace(l, real_seq_letter_from_index(up[l])); }
          ++l;
        }
        v.missations.intervals.insert({lo, l});
      } else {
        need(down[l] == k_absent || up[l] != k_absent, "present child below absent parent");
        ++l;
      }
    }
    if (v.parent == k_no_node) {
      // New root: its state as differences from the reference (explicit columns from its row; for a new junction
      // root, the grouped columns from the recorded junction states)
      auto delta = [&](int site, int from, int to) {
        v.mutations.push_back({real_seq_letter_from_index(from), site, real_seq_letter_from_index(to),
                               -std::numeric_limits<double>::max()});
      };
      auto n_cols = e == 1 ? w.V : w.size();
      for (auto j = 0; j < n_cols; ++j) {
        if (down[j] != k_absent && down[j] != w.ref[j]) { delta(w.label(j), w.ref[j], down[j]); }
      }
      if (e == 1) {
        for (auto [site, j] : root_grouped) { delta(site, index_of(t.ref_sequence[site]), j); }
      }
      sort_mutations(v.mutations);
      continue;
    }
    auto start = t.at(v.parent).t;
    for (const auto& [col, path] : paths[e]) {
      auto site = static_cast<int>(col - 1);
      auto last = start;
      for (auto mm : path) {
        auto time = start + mm.time;
        // Rounding to an endpoint is rejected by the caller (stop 6).
        if (not (time > last && time < v.t)) { throw Unrepresentable{}; }
        v.mutations.push_back({real_seq_letter_from_index(mm.from), site, real_seq_letter_from_index(mm.to), time});
        last = time;
      }
    }
    sort_mutations(v.mutations);
  }
  if (not overrides.empty()) {
    // Chain nodes and the other children of chain nodes: events at the changed columns and missing intervals rebuilt
    // from the candidate's rows
    auto standard = std::set<int>{S, P, S2, X};
    auto rebuild = [&](int n, bool events) {
      auto& v = t.at(n);
      const auto& up = row_of(v.parent);  // k_no_node: the reference
      const auto& down = row_of(n);
      v.missations.from_states.clear();
      v.missations.intervals.clear();
      for (auto l = 0; l < w.V;) {
        if (down[l] == k_absent && up[l] != k_absent) {
          auto lo = l;
          while (l < w.V && down[l] == k_absent && up[l] != k_absent) {
            if (up[l] != w.ref[l]) { v.missations.from_states.emplace(l, real_seq_letter_from_index(up[l])); }
            ++l;
          }
          v.missations.intervals.insert({lo, l});
        } else {
          need(down[l] == k_absent || up[l] != k_absent, "present chain node below a missing parent");
          ++l;
        }
      }
      if (not events) { return; }
      const auto& changed = overrides.at(n);
      std::erase_if(v.mutations, [&](const Mutation& mu) { return mu.site < w.V && changed.contains(mu.site); });
      if (v.parent == k_no_node) {
        for (auto [l, st] : changed) {
          if (st != k_absent && st != w.ref[l]) {
            v.mutations.push_back({real_seq_letter_from_index(w.ref[l]), l, real_seq_letter_from_index(st),
                                   -std::numeric_limits<double>::max()});
          }
        }
      } else if (auto it = chain_paths.find(n); it != chain_paths.end()) {
        auto start = t.at(v.parent).t;
        for (const auto& [col, path] : it->second) {
          auto last = start;
          for (auto mm : path) {
            auto time = start + mm.time;
            if (not (time > last && time < v.t)) { throw Unrepresentable{}; }
            v.mutations.push_back({real_seq_letter_from_index(mm.from), static_cast<int>(col - 1),
                                   real_seq_letter_from_index(mm.to), time});
            last = time;
          }
        }
      }
      sort_mutations(v.mutations);
    };
    for (const auto& [n, changed] : overrides) {
      if (not standard.contains(n)) { rebuild(n, true); }
    }
    for (const auto& [n, changed] : overrides) {
      for (auto c : t.at(n).children) {
        if (not standard.contains(c) && not overrides.contains(c)) { rebuild(c, false); }
      }
    }
  }
  if (verify) { assert_phylo_tree_integrity(t, true); }
  return t;
}


// ---------------------------------------------------------------------------------------------------------------
// Exact log Z(s') - log Z(s) with per-column rate multipliers.  For one column of multiplier nu,
//   f(nu) = log W(g2, s2, x; tau) + log T(g, s) - log W(g, s, x; t_P) - log T(g2, s2),
// with every matrix exp(nu t Q).  Columns whose present states differ are summed one by one.  For the columns of a
// group whose present states are all one base, f is analytic in nu with f(0) = 0, so the group sum is
// sum_n d_n S_n with S_n = sum nu^n, the Taylor coefficients d_n of f computed from (tQ)^n / n! in long double.  The
// series is used only while the bound on the omitted terms is negligible; otherwise those columns are summed one
// by one as well.
using Mat_ld = std::array<std::array<Real, 4>, 4>;
inline auto exp_series(const Matrix& q, double t, int order) -> std::vector<Mat_ld> {
  auto out = std::vector<Mat_ld>(static_cast<std::size_t>(order) + 1);
  for (auto i = 0; i < 4; ++i) { out[0][i][i] = 1; }
  for (auto n = 1; n <= order; ++n) {
    for (auto i = 0; i < 4; ++i) {
      for (auto j = 0; j < 4; ++j) {
        auto v = 0.L;
        for (auto k = 0; k < 4; ++k) { v += out[n - 1][i][k] * static_cast<Real>(q[k][j]); }
        out[n][i][j] = v * t / n;
      }
    }
  }
  return out;
}
// Taylor coefficients of log of W(nu) = sum_j A_cj B_jc C_jc (absent factors 1), given W(0) = 1.
inline auto log_series(const std::vector<Real>& w) -> std::vector<Real> {
  auto l = std::vector<Real>(w.size(), 0.L);
  for (std::size_t n = 1; n < w.size(); ++n) {
    auto v = w[n] * static_cast<Real>(n);
    for (std::size_t k = 1; k < n; ++k) { v -= static_cast<Real>(k) * l[k] * w[n - k]; }
    l[n] = v / static_cast<Real>(n);
  }
  return l;
}
inline auto three_series(const Matrix& q, int c, double t1, double t2, bool has2, double t3, bool has3, int order)
    -> std::vector<Real> {
  auto e1 = exp_series(q, t1, order);
  auto e2 = has2 ? exp_series(q, t2, order) : std::vector<Mat_ld>{};
  auto e3 = has3 ? exp_series(q, t3, order) : std::vector<Mat_ld>{};
  auto w = std::vector<Real>(static_cast<std::size_t>(order) + 1, 0.L);
  for (auto j = 0; j < 4; ++j) {
    auto bc = std::vector<Real>(w.size(), 0.L);
    for (auto n = 0; n <= order; ++n) {
      for (auto k = 0; k <= n; ++k) {
        auto bk = has2 ? e2[k][j][c] : (k == 0 ? 1.L : 0.L);
        auto cm = has3 ? e3[n - k][j][c] : (n - k == 0 ? 1.L : 0.L);
        bc[n] += bk * cm;
      }
    }
    for (auto n = 0; n <= order; ++n) {
      for (auto k = 0; k <= n; ++k) { w[n] += e1[k][c][j] * bc[n - k]; }
    }
  }
  return log_series(w);
}
// Same with the virtual parent of the root above the junction: W(nu) = sum_j pi_j B_jc C_jc, divided by W(0) = pi_c.
inline auto stationary_three_series(const Matrix& q, int c, double t2, bool has2, double t3, bool has3, int order)
    -> std::vector<Real> {
  auto pi = stationary(q);
  auto e2 = has2 ? exp_series(q, t2, order) : std::vector<Mat_ld>{};
  auto e3 = has3 ? exp_series(q, t3, order) : std::vector<Mat_ld>{};
  auto w = std::vector<Real>(static_cast<std::size_t>(order) + 1, 0.L);
  for (auto j = 0; j < 4; ++j) {
    auto f = static_cast<Real>(pi[0][j]) / static_cast<Real>(pi[0][c]);
    for (auto n = 0; n <= order; ++n) {
      for (auto k = 0; k <= n; ++k) {
        auto bk = has2 ? e2[k][j][c] : (k == 0 ? 1.L : 0.L);
        auto cm = has3 ? e3[n - k][j][c] : (n - k == 0 ? 1.L : 0.L);
        w[n] += f * bk * cm;
      }
    }
  }
  return log_series(w);
}
struct Times {
  double t_g, t_s, t_x, t_p, t_g2, t_s2, tau;
};
// f(nu) of one column, from exact transition matrices.
inline auto column_log_ratio(const Matrix& qn, const Times& tm, int g, int s, int x, int g2, int s2) -> Real {
  auto tr = [&](double len, bool use) { return use ? transition_or_stationary(qn, len) : Matrix{}; };
  auto w_new = three(tr(tm.tau - tm.t_g2, s2 != k_absent || x != k_absent), tr(tm.t_s2 - tm.tau, s2 != k_absent),
                     tr(tm.t_x - tm.tau, x != k_absent), g2, s2, x);
  auto w_old = three(tr(tm.t_p - tm.t_g, s != k_absent || x != k_absent), tr(tm.t_s - tm.t_p, s != k_absent),
                     tr(tm.t_x - tm.t_p, x != k_absent), g, s, x);
  auto t_new = one(tr(tm.t_s - tm.t_g, s != k_absent), g, s);
  auto t_old = one(tr(tm.t_s2 - tm.t_g2, s2 != k_absent), g2, s2);
  return std::log(w_new) + std::log(t_new) - std::log(w_old) - std::log(t_old);
}
inline auto hetero_log_z_ratio(const Columns& w, const std::map<Key, Group>& gs, const Model& m, const Times& tm,
                               Series_use* use = nullptr, bool pool_rates = false) -> Real {
  auto total = 0.L;
  for (const auto& [key, site] : gs) {
    auto [cls, g, s, x, g2, s2] = key;
    auto n = site.n();
    if (n == 0) { continue; }
    const auto& q = m.generator(cls);
    auto mean = 0.0;
    if (pool_rates) {
      for (std::size_t i = 0; i < n; ++i) { mean += m.nu_of(static_cast<int>(site.at(i)) - 1); }
      mean /= static_cast<double>(n);
    }
    auto nu_at = [&](std::size_t i) { return pool_rates ? mean : m.nu_of(static_cast<int>(site.at(i)) - 1); };
    auto base = -1;
    auto constant = true;
    for (auto v : {g, s, x, g2, s2}) {
      if (v == k_absent) { continue; }
      if (base < 0) { base = v; }
      constant = constant && v == base;
    }
    if (base < 0) { continue; }
    auto one_by_one = [&]() {
      for (std::size_t i = 0; i < n; ++i) { total += column_log_ratio(scaled(q, nu_at(i)), tm, g, s, x, g2, s2); }
      if (use) { use->single_columns += static_cast<std::int64_t>(n); }
    };
    if (not constant || pool_rates) { one_by_one(); continue; }
    if (use) { ++use->groups; }
    // f(nu) of the group is analytic with f(0) = 0: its Taylor coefficients d_n, summed against the power sums of
    // the multipliers, give the group total for the columns with nu * rate * span < 1/4.  Columns with larger
    // multipliers are evaluated one by one.
    constexpr auto order = k_series_order;
    auto has_p = s2 != k_absent || x != k_absent;
    auto has_old_p = s != k_absent || x != k_absent;
    auto d = std::vector<Real>(order + 1, 0.L);
    auto acc = [&](const std::vector<Real>& v, Real sign) { for (auto k = 0; k <= order; ++k) { d[k] += sign * v[k]; } };
    constexpr auto inf = std::numeric_limits<double>::infinity();
    auto virtual_g = tm.t_g == -inf, virtual_g2 = tm.t_g2 == -inf;
    auto three_of = [&](bool virtual_top, double t1, double t2, bool has2, double t3, bool has3) {
      return virtual_top ? stationary_three_series(q, base, t2, has2, t3, has3, order)
                         : three_series(q, base, t1, t2, has2, t3, has3, order);
    };
    if (has_p) { acc(three_of(virtual_g2, tm.tau - tm.t_g2, tm.t_s2 - tm.tau, s2 != k_absent, tm.t_x - tm.tau, x != k_absent), 1.L); }
    if (has_old_p) { acc(three_of(virtual_g, tm.t_p - tm.t_g, tm.t_s - tm.t_p, s != k_absent, tm.t_x - tm.t_p, x != k_absent), -1.L); }
    auto single_branch = [&](double len, Real sign) {
      if (len == inf) { return; }  // pi_c: a constant, cancelled by the constant of the stationary three-branch term
      auto e = exp_series(q, len, order);
      auto v = std::vector<Real>(order + 1);
      for (auto k = 0; k <= order; ++k) { v[k] = e[k][base][base]; }
      acc(log_series(v), sign);
    };
    if (s != k_absent) { single_branch(tm.t_s - tm.t_g, 1.L); }
    if (s2 != k_absent) { single_branch(tm.t_s2 - tm.t_g2, -1.L); }
    auto rate = 0.0;
    for (auto i = 0; i < 4; ++i) { rate = std::max(rate, -q[i][i]); }
    // Below a virtual parent the expansion is in the children's lengths, with its deviation from 1 scaled by 1 / pi_c
    auto pi_c = stationary(q)[0][base];
    auto span = std::max(virtual_g ? std::max(tm.t_s - tm.t_p, tm.t_x - tm.t_p) / pi_c
                                   : std::max(tm.t_s - tm.t_g, tm.t_x - tm.t_g),
                         virtual_g2 ? std::max(tm.t_s2 - tm.tau, tm.t_x - tm.tau) / pi_c
                                    : std::max(tm.t_s2 - tm.t_g2, tm.t_x - tm.t_g2));
    auto f_one = [&](double v) { return column_log_ratio(scaled(q, v), tm, g, s, x, g2, s2); };
    const auto run = site.count > 0 ? w.run_of(static_cast<int>(site.start) - 1) : -1;
    auto bound_ok = [&](double nu_b, const std::vector<Real>& sums) {
      if (not (nu_b * rate * span < 0.25)) { return false; }
      auto tail_bound = 0.L;
      for (auto k = order - 2; k <= order; ++k) {
        tail_bound = std::max(tail_bound, std::abs(d[k]) * std::pow(static_cast<Real>(nu_b), k) * sums[0]);
      }
      return tail_bound < 1e-13L;
    };
    // Every column of the group at once
    {
      auto sums = run >= 0 ? m.tail_stats->power.at(run) : std::vector<Real>(order + 1, 0.L);
      auto nu_top = run >= 0 ? m.tail_stats->nu_max.at(run) : 0.0;
      auto add = [&](double v, Real sign) {
        auto p = 1.L;
        for (auto k = 0; k <= order; ++k) { sums[k] += sign * p; p *= v; }
      };
      for (auto id : site.explicit_ids) {
        auto v = m.nu_of(static_cast<int>(id) - 1);
        nu_top = std::max(nu_top, v);
        add(v, 1.L);
      }
      if (run >= 0) {
        for (std::size_t h = 0; h < site.holes.size(); ++h) {
          add(m.nu_of(static_cast<int>(site.start + site.holes[h] + h) - 1), -1.L);  // label + 1 of the hole
        }
      }
      if (bound_ok(nu_top, sums)) {
        for (auto k = 1; k <= order; ++k) { total += d[k] * sums[k]; }
        continue;
      }
    }
    // Otherwise the columns up to the highest convergent level by the series, the others one by one
    const auto* tail_levels = run >= 0 ? &m.tail_stats->levels(run, *m.nu) : nullptr;
    // Explicit columns (sign +1) and holes of the run (sign -1) by level, with their cumulative power sums
    auto own = std::vector<std::vector<Real>>(k_levels + 1, std::vector<Real>(order + 1, 0.L));
    auto own_above = std::vector<std::vector<std::pair<double, Real>>>(k_levels + 1);
    auto put_own = [&](double v, Real sign) {
      auto lvl = level_of(v);
      own_above[lvl].emplace_back(v, sign);
      auto p = 1.L;
      for (auto k = 0; k <= order; ++k) { own[lvl][k] += sign * p; p *= v; }
    };
    for (auto id : site.explicit_ids) { put_own(m.nu_of(static_cast<int>(id) - 1), 1.L); }
    if (run >= 0) {
      for (std::size_t h = 0; h < site.holes.size(); ++h) {
        auto label = site.start + site.holes[h] + h;  // label + 1 of the hole
        put_own(m.nu_of(static_cast<int>(label) - 1), -1.L);
      }
    }
    for (auto lvl = 1; lvl <= k_levels; ++lvl) {
      for (auto k = 0; k <= order; ++k) { own[lvl][k] += own[lvl - 1][k]; }
    }
    // Highest level whose multipliers satisfy the radius and truncation conditions
    auto accepted_level = -1;
    auto sums = std::vector<Real>(order + 1, 0.L);
    for (auto lvl = k_levels - 1; lvl >= 0; --lvl) {
      auto nu_b = level_nu(lvl);
      if (not (nu_b * rate * span < 0.25)) { continue; }
      for (auto k = 0; k <= order; ++k) { sums[k] = own[lvl][k] + (tail_levels ? tail_levels->power.at(lvl)[k] : 0.L); }
      if (bound_ok(nu_b, sums)) { accepted_level = lvl; break; }
    }
    if (accepted_level < 0) {
      if (use) { ++use->fallback_groups; }
      one_by_one();
      continue;
    }
    for (auto k = 1; k <= order; ++k) { total += d[k] * sums[k]; }
    // Columns beyond the level
    for (auto lvl = accepted_level + 1; lvl <= k_levels; ++lvl) {
      for (auto [v, sign] : own_above[lvl]) { total += sign * f_one(v); }
      if (use) { use->single_columns += static_cast<std::int64_t>(own_above[lvl].size()); }
      if (run >= 0) {
        auto cols = tail_levels->columns(lvl);
        for (auto v : cols) { total += f_one(v); }
        if (use) { use->single_columns += static_cast<std::int64_t>(cols.size()); }
      }
    }
  }
  return total;
}

struct Options {
  std::optional<std::string> forced_x;  // diagnostics: a state-independent choice of X by tip or node name
  // Tests only: enumerate a given X, target branch (bottom node) and time instead of drawing them.  The densities
  // are those of drawing them; the random stream is used only for the paths.
  std::optional<int> fixed_x, fixed_target;
  std::optional<double> fixed_tau;
};

inline auto elapsed_since(std::chrono::steady_clock::time_point t0) -> double {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Propose s' from s.  The caller accepts with probability min(1, exp(log_r)) when stop == 0 (see accept()).
template <typename Faults = No_faults>
auto propose(const Phylo_tree& t, const Model& m, const Config& cfg, Engine& rng, const Options& opt = {},
             const Faults& faults = {}) -> Proposal {
  auto tick = std::chrono::steady_clock::now();
  need(cfg.cost >= 0 && cfg.shortlist >= 1 && cfg.bins >= 1 && cfg.tension >= 0 && std::isfinite(cfg.cost) &&
       std::isfinite(cfg.tension) && cfg.full_support >= 0 && cfg.full_support < 1 && cfg.full_temperature > 0 &&
       std::isfinite(cfg.full_temperature) && not (cfg.legacy && cfg.cross_root), "settings");
  auto mix = cfg.full_support > 0;
  auto d = Proposal{};
  check_model(t, m);
  auto w = Columns{t, m.tail, m.ref_mismatch.get()};
  auto spectral = std::vector<Spectral>{};
  for (auto cls = 0; cls < m.classes(); ++cls) { spectral.emplace_back(m.generator(cls), cfg.legacy); }
  auto lambda = lambda_of(m, w);
  need(std::isfinite(lambda) && lambda > 0, "total rate");

  // 1. X.
  auto [wx, wsum] = x_weights(t, lambda, cfg.tension, cfg.cross_root);
  need(wsum > 0, "no eligible subtree");
  auto X = -1;
  if (opt.fixed_x) {
    need(*opt.fixed_x >= 0 && *opt.fixed_x < std::ssize(wx) && wx[*opt.fixed_x] > 0, "fixed X not selectable");
    X = *opt.fixed_x;
  } else {
    auto u = u01(rng) * wsum;
    for (auto v = 0; v < std::ssize(wx); ++v) {
      if (wx[v] <= 0) { continue; }
      X = v;
      u -= wx[v];
      if (u <= 0) { break; }
    }
  }
  auto forced = false;
  if (opt.forced_x) {
    auto found = -1;
    for (auto v = 0; v < std::ssize(wx); ++v) { if (t.at(v).name == *opt.forced_x) { found = v; } }
    need(found >= 0, "forced X not found: " + *opt.forced_x);
    need(wx[found] > 0, "forced X is not selectable: " + *opt.forced_x);
    X = found;
    forced = true;
  }
  auto P = t.at(X).parent;
  auto G = t.at(P).parent;
  auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
  d.X = X; d.P = P; d.G = G; d.S = S;
  const auto& x = w.seq(X);
  auto t_x = t.at(X).t;
  auto h = distances(t, w, X, P, x);
  auto minus = cfg.move_missing_boundaries ? std::optional<Minus>{std::in_place, t, w, X, P} : std::nullopt;
  auto* mn = minus ? &*minus : nullptr;
  if (mn) { prune_distances(t, w, *mn, x, h); }
  auto top = [&](int v) { auto p = t.at(v).parent; return p == P ? G : p; };
  d.stage[0] = elapsed_since(tick);

  // 2. Shortlists.
  auto rank = ranking(t, h, P, G, t_x, lambda, cfg);
  d.ranked = static_cast<int>(rank.size());
  for (auto i = 0; i < std::ssize(rank); ++i) { if (rank[i].second == S) { d.rank_s = i; } }
  auto k_fwd = shortlist(rank, S, cfg.shortlist);
  if (k_fwd.empty()) { d.stop = k_no_target; return d; }
  auto full_fwd = mix ? full_support_log_probs(rank, S, cfg.full_temperature, static_cast<int>(std::ssize(t)))
                      : std::vector<Real>{};
  auto sky = skeleton(t, m, P);
  auto info = std::map<int, Branch>{};
  auto branch = [&](int v) -> const Branch& {
    if (auto it = info.find(v); it != info.end()) { return it->second; }
    return info.emplace(v, branch_info(t, w, m, spectral, sky, x, v, top(v), t_x, cfg.bins, mn)).first->second;
  };
  auto lse = [&](const std::vector<int>& set) {
    auto v = std::vector<Real>{};
    for (auto b : set) { v.push_back(branch(b).bins.log_norm); }
    return log_sum_exp(v);
  };
  auto lse_fwd = lse(k_fwd);
  need(not std::isnan(lse_fwd) && lse_fwd < std::numeric_limits<Real>::infinity(), "forward normalisation");
  if (not mix && not std::isfinite(lse_fwd)) { d.stop = k_no_target; return d; }
  auto S2 = -1;
  if (opt.fixed_target) {
    auto v = *opt.fixed_target;
    auto listed = std::ranges::find(k_fwd, v) != k_fwd.end() && std::isfinite(lse_fwd);
    auto full = mix && v >= 0 && v < std::ssize(full_fwd) && std::isfinite(full_fwd[v]);
    if (not (listed || full) || not std::isfinite(branch(v).bins.log_norm)) { d.stop = k_no_target; return d; }
    S2 = v;
  } else if (mix && u01(rng) < cfg.full_support) {
    d.full_draw = true;
    auto u = static_cast<Real>(u01(rng));
    for (const auto& [c, v] : rank) {
      if (not std::isfinite(full_fwd[v])) { continue; }
      S2 = v;
      u -= std::exp(full_fwd[v]);
      if (u <= 0) { break; }
    }
    if (S2 < 0 || not std::isfinite(branch(S2).bins.log_norm)) { d.stop = k_no_target; return d; }
  } else if (not std::isfinite(lse_fwd)) {
    d.stop = k_no_target;
    return d;
  } else {
    auto u = static_cast<Real>(u01(rng));
    for (auto v : k_fwd) {
      if (not std::isfinite(branch(v).bins.log_norm)) { continue; }
      S2 = v;
      u -= std::exp(branch(v).bins.log_norm - lse_fwd);
      if (u <= 0) { break; }
    }
  }
  auto G2 = top(S2);
  need(G2 != P && S2 != P && S2 != X && S2 != S, "target");
  d.S2 = S2; d.G2 = G2;
  d.e_old = h[S];
  d.e_new = h[S2];
  for (auto i = 0; i < std::ssize(rank); ++i) { if (rank[i].second == S2) { d.rank_s2 = i; } }
  auto k_rev = shortlist(rank, S2, cfg.shortlist);
  auto s_listed = std::ranges::find(k_rev, S) != k_rev.end();
  if (not mix && not s_listed) { d.stop = k_reverse_shortlist; return d; }
  auto lse_rev = s_listed ? lse(k_rev) : k_neg_inf;
  if (not std::isfinite(branch(S).bins.log_norm)) { d.stop = k_missing_pattern; return d; }
  // log of the probability of the target branch: the shortlist rule alone, or the mixture
  auto log_target_prob = [&](int v, bool listed, Real lse_list, int excluded) -> Real {
    auto log_a = listed && std::isfinite(lse_list) ? branch(v).bins.log_norm - lse_list : k_neg_inf;
    auto full = full_support_log_probs(rank, excluded, cfg.full_temperature, static_cast<int>(std::ssize(t)));
    return log_mixture(log_a, full[v], cfg.full_support);
  };

  // 3. The missing-data pattern of every node other than the junction must be unchanged (unless missing-data
  // boundaries move).  The virtual parent of the root is present everywhere, and a removed root leaves no node above S.
  if (not mn) {
    auto check_g = G != k_no_node && (G2 == k_no_node || not is_anc_or_eq(t, G, G2));
    auto check_g2 = G2 != k_no_node && (G == k_no_node || not is_anc_or_eq(t, G2, G));
    auto O = G == k_no_node ? S : t.at(G).children[0] == P ? t.at(G).children[1] : t.at(G).children[0];
    const auto& rs = w.seq(S);
    const auto& ro = w.seq(O);
    const auto& rg2 = G2 == k_no_node ? w.ref : w.seq(G2);
    for (auto l = 0; l < w.V; ++l) {
      if (x[l] == k_absent) { continue; }
      if ((check_g && rs[l] == k_absent && ro[l] == k_absent) || (check_g2 && rg2[l] == k_absent)) {
        d.stop = k_missing_pattern;
        return d;
      }
    }
  }

  // 4. New time and the ratio terms that do not depend on the paths.
  const auto& b_new = branch(S2);
  const auto& b_old = branch(S);
  auto k = 0;
  if (opt.fixed_tau) {
    // handled below
  } else if (cfg.legacy) {
    auto bin_mass = std::vector<double>{};
    for (auto i = 0; i < cfg.bins; ++i) {
      bin_mass.push_back(static_cast<double>(std::exp(b_new.bins.logw[i] - b_new.bins.log_norm)) *
                         (b_new.bins.cut[i + 1] - b_new.bins.cut[i]));
    }
    k = std::discrete_distribution<int>(bin_mass.begin(), bin_mass.end())(rng);
  } else {
    // Same long-double masses as the recorded density; above the root, the tail is the last option (index bins).
    auto mass = std::vector<Real>{};
    auto total = 0.L;
    for (auto i = 0; i < cfg.bins; ++i) {
      mass.push_back(std::exp(b_new.bins.logw[i] - b_new.bins.log_norm) *
                     static_cast<Real>(b_new.bins.cut[i + 1] - b_new.bins.cut[i]));
      total += mass.back();
    }
    if (b_new.bins.tail > 0) {
      mass.push_back(std::exp(b_new.bins.tail_logw - b_new.bins.log_norm) * static_cast<Real>(b_new.bins.tail));
      total += mass.back();
    }
    need(total > 0 && std::isfinite(total), "bin masses");
    auto u = static_cast<Real>(u01(rng)) * total;
    k = -1;
    for (auto i = 0; i < std::ssize(mass); ++i) {
      if (not (mass[i] > 0)) { continue; }
      k = i;
      u -= mass[i];
      if (u <= 0) { break; }
    }
    need(k >= 0, "bin choice");
  }
  auto tau = 0.0;
  if (opt.fixed_tau) {
    tau = *opt.fixed_tau;
  } else if (k == cfg.bins) {
    tau = b_new.bins.cut.front() + b_new.bins.tail * std::log(1.0 - u01(rng));  // exponential tail
  } else {
    tau = b_new.bins.cut[k] + (b_new.bins.cut[k + 1] - b_new.bins.cut[k]) * u01(rng);
  }
  constexpr auto neg_inf = -std::numeric_limits<double>::infinity();
  auto t_g2 = G2 == k_no_node ? neg_inf : t.at(G2).t, t_s2 = t.at(S2).t;
  auto t_g = G == k_no_node ? neg_inf : t.at(G).t, t_s = t.at(S).t, t_p = t.at(P).t;
  d.t_old = t_p;
  d.tau = tau;
  if (not (tau > t_g2 && tau < std::min(t_s2, t_x) && std::isfinite(tau))) { d.stop = k_age_boundary; return d; }
  auto z_old_merged = faults.drop_old_merged_branch ? 0.L : b_new.z1;  // T(g2, s2) belongs to Z(s)
  auto z_new_merged = b_old.z1;
  if (faults.drop_root_prior) {
    if (G2 == k_no_node) { z_old_merged = 0.L; }
    if (G == k_no_node) { z_new_merged = 0.L; }
  }
  auto n3_new = b_new.n3;
  if (faults.tamper_tail) {
    for (auto& [key, n] : n3_new) {
      if (key[1] == key[2] && key[2] == key[3] && key[1] < 4 && n.n > 0) { --n.n; n.nu -= 1; break; }
    }
  }
  d.stage[1] = elapsed_since(tick);
  auto skip = std::vector<char>{};
  if (mn) {
    skip.assign(static_cast<std::size_t>(w.size()), 0);
    for (auto [l, a] : b_old.anchored) { skip[l] = 1; }
    for (auto [l, a] : b_new.anchored) { skip[l] = 1; }
  }
  auto gs = groups(w, m, {G, S, X, G2, S2}, mn, mn ? &skip : nullptr);
  d.anchored_old = static_cast<int>(b_old.anchored.size());
  d.anchored_new = static_cast<int>(b_new.anchored.size());
  auto faulty = std::optional<Model>{};  // the model of Z under a rate fault
  if (not faults.rate_factor.empty()) {
    faulty = m;
    auto n = std::min(faults.rate_factor.size(), static_cast<std::size_t>(m.classes()));
    for (std::size_t cls = 0; cls < n; ++cls) {
      if (faulty->partition_q.empty()) { faulty->q = scaled(faulty->q, faults.rate_factor[cls]); }
      else { faulty->partition_q.at(cls) = scaled(faulty->partition_q[cls], faults.rate_factor[cls]); }
    }
  }
  const auto& mz = faulty ? *faulty : m;
  if (m.nu) {
    d.dz = hetero_log_z_ratio(w, gs, mz, Times{t_g, t_s, t_x, t_p, t_g2, t_s2, tau}, &d.series,
                              faults.pool_rates);
  } else if (not faults.rate_factor.empty()) {
    d.dz = (log_three(mz, n3_new, t_g2, t_s2, t_x, tau) + log_one_of(mz, b_old, t_s - t_g))
         - (log_three(mz, b_old.n3, t_g, t_s, t_x, t_p) + log_one_of(mz, b_new, t_s2 - t_g2));
  } else {
    d.dz = (log_three(m, n3_new, t_g2, t_s2, t_x, tau) + z_new_merged)
         - (log_three(m, b_old.n3, t_g, t_s, t_x, t_p) + z_old_merged);
  }
  if (mn) {
    // Anchored columns: the chain from the first present ancestor down to X, one column at a time.  With per-column
    // multipliers they were left out of the groups, so the other side's ordinary terms are added here too.
    if (m.nu) {
      auto is_old = std::set<int>{}, is_new = std::set<int>{};
      for (auto [l, a] : b_old.anchored) { is_old.insert(l); }
      for (auto [l, a] : b_new.anchored) { is_new.insert(l); }
      auto st = [&](int v, int l) -> int {
        if (v == k_no_node) { return w.ref[l]; }
        return mn->present_at(v, l) ? static_cast<int>(w.seq(v)[l]) : static_cast<int>(k_absent);
      };
      for (auto l = 0; l < w.size(); ++l) {
        if (not skip[l]) { continue; }
        auto site = w.label(l);
        auto qn = scaled(mz.generator(mz.cls_of(site)), mz.nu_of(site));
        auto tr = [&](double len, bool use) { return use ? transition_or_stationary(qn, len) : Matrix{}; };
        auto xs = static_cast<int>(x[l]);
        if (not is_new.contains(l)) {
          auto g2 = st(G2, l), s2 = st(S2, l);
          d.dz += std::log(three(tr(tau - t_g2, true), tr(t_s2 - tau, s2 != k_absent), tr(t_x - tau, true), g2, s2, xs))
                - std::log(one(tr(t_s2 - t_g2, s2 != k_absent), g2, s2));
        }
        if (not is_old.contains(l)) {
          auto g = st(G, l), sv = st(S, l);
          d.dz += std::log(one(tr(t_s - t_g, sv != k_absent), g, sv))
                - std::log(three(tr(t_p - t_g, true), tr(t_s - t_p, sv != k_absent), tr(t_x - t_p, true), g, sv, xs));
        }
      }
    }
    for (auto [l, a] : b_new.anchored) {
      d.dz += log_anchored(mz, w, t, l, a, a == k_no_node ? 0 : w.seq(a)[l], x[l], tau, t_x);
    }
    for (auto [l, a] : b_old.anchored) {
      if (faults.chain_from_old_state) {
        d.dz -= log_anchored(mz, w, t, l, G, w.seq(G)[l], x[l], t_p, t_x);
      } else {
        d.dz -= log_anchored(mz, w, t, l, a, a == k_no_node ? 0 : w.seq(a)[l], x[l], t_p, t_x);
      }
    }
  }
  d.dprior = sky.full(tau) - sky.full(t_p);
  auto rev_density = b_old.bins.log_density(t_p);
  auto fwd_density = b_new.bins.log_density(tau);
  if (not mix) {
    if (not std::isfinite(rev_density) || not std::isfinite(lse_rev)) {
      need(not std::isnan(rev_density) && not std::isnan(lse_rev), "NaN reverse density");
      d.stop = k_reverse_unsupported;
      return d;
    }
    need(std::isfinite(fwd_density), "forward density of the drawn time");
    d.q_rev = b_old.bins.log_norm - lse_rev + rev_density;
    d.q_fwd = b_new.bins.log_norm - lse_fwd + fwd_density;
  } else {
    auto rev_branch = faults.drop_full_support_reverse
        ? (s_listed && std::isfinite(lse_rev) ? b_old.bins.log_norm - lse_rev : k_neg_inf)
        : log_target_prob(S, s_listed, lse_rev, S2);
    auto fwd_branch = log_target_prob(S2, std::ranges::find(k_fwd, S2) != k_fwd.end(), lse_fwd, S);
    if (not std::isfinite(rev_density) || not std::isfinite(rev_branch)) {
      need(not std::isnan(rev_density) && not std::isnan(rev_branch), "NaN reverse density");
      d.stop = k_reverse_unsupported;
      return d;
    }
    need(std::isfinite(fwd_density) && std::isfinite(fwd_branch), "forward density of the drawn target and time");
    d.q_rev = rev_branch + rev_density;
    d.q_fwd = fwd_branch + fwd_density;
  }
  d.dq = d.q_rev - d.q_fwd;

  // 5. Paths, calibration targets and the path-dependent choice of X.
  d.stage[2] = elapsed_since(tick);
  try {
    d.candidate = write_candidate(t, w, gs, m, X, P, G, S, G2, S2, tau, rng, cfg.legacy, m.verify_every_candidate,
                                  Anchored{mn, &b_old.anchored, &b_new.anchored});
  } catch (const Unrepresentable&) {
    d.stop = k_unrepresentable;
    return d;
  } catch (const std::domain_error& e) {
    if (std::string{e.what()} == "CTMC ordered times not representable") { d.stop = k_unrepresentable; return d; }
    throw;
  }
  d.stage[3] = elapsed_since(tick);
  auto anchors = std::vector<int>{};
  auto bound = true;
  if (m.calibrations && m.calibrations->size() > 0) {
    try {
      anchors = bind_calibrations_ignoring_times(*m.calibrations, *d.candidate);
    } catch (const std::exception&) {
      anchors.clear();
      bound = false;
    }
  }
  auto same = anchors == m.anchors;
  for (auto a : anchors) { same = same && a != P; }
  for (auto a : m.anchors) { same = same && a != P; }
  if (not same && not cfg.remap_calibrations) { d.stop = k_calibration; d.candidate.reset(); return d; }
  if (not same) {
    if (not bound) { d.stop = k_calibration_zero; return d; }
    const auto& cals = m.calibrations->calibrations;
    need(std::ssize(m.anchors) == std::ssize(cals), "calibration targets of the current state");
    auto log_old = 0.0, log_new = 0.0;
    for (auto i = 0; i < std::ssize(cals); ++i) {
      log_old += cals[i].log_density_at(t.at(m.anchors[i]).t);
      auto a = faults.stale_anchors ? m.anchors[i] : anchors[i];
      log_new += cals[i].log_density_at(d.candidate->at(a).t);
    }
    need(std::isfinite(log_old), "calibration density of the current state");
    need(not std::isnan(log_new), "NaN calibration density");
    if (not std::isfinite(log_new)) { d.stop = k_calibration_zero; return d; }
    d.dcal = log_new - log_old;
    d.dprior += d.dcal;
    d.remapped = true;
  }
  d.anchors = std::move(anchors);
  if (not forced) {
    auto [wy, wysum] = x_weights(*d.candidate, lambda, cfg.tension, cfg.cross_root);
    need(wy[X] > 0, "reverse choice of X");
    d.selection = std::log(wy[X] / wysum) - std::log(wx[X] / wsum);
    d.q_rev += std::log(wy[X] / wysum);
    d.q_fwd += std::log(wx[X] / wsum);
    if (not faults.drop_reverse_selection) { d.dq += d.selection; }
    else { d.dq -= std::log(wx[X] / wsum); }
  }
  d.log_r = d.dz + d.dprior + d.dq;
  if (std::isnan(d.log_r) || d.log_r == std::numeric_limits<Real>::infinity()) {
    d.stop = k_invalid;
    d.reason = "non-finite log ratio";
    d.candidate.reset();
  }
  d.stage[4] = elapsed_since(tick);
  return d;
}

// Accept with probability min(1, exp(log_r)).  The uniform is drawn exactly once for every complete proposal.
// A NaN or +inf never reaches this point (stop k_invalid); -inf rejects.
inline auto accept(const Proposal& d, Engine& rng) -> bool {
  need(d.stop == k_none, "accept called on a stopped proposal");
  auto u = std::log(u01(rng));
  return std::isfinite(static_cast<double>(d.log_r)) ? (d.log_r >= 0 || u < d.log_r) : false;
}

// Recomputation from scratch of log q (choice of X, target branch above `target`, time `tau`) in `t`, with the
// path factors excluded.  -inf if `target` is outside the shortlist.
inline auto log_q(const Phylo_tree& t, const Model& m, const Config& cfg, int X, int target, double tau) -> Real {
  check_model(t, m);
  auto w = Columns{t, m.tail, m.ref_mismatch.get()};
  auto spectral = std::vector<Spectral>{};
  for (auto cls = 0; cls < m.classes(); ++cls) { spectral.emplace_back(m.generator(cls), cfg.legacy); }
  auto lambda = lambda_of(m, w);
  auto [wx, wsum] = x_weights(t, lambda, cfg.tension, cfg.cross_root);
  if (not (wx[X] > 0)) { return k_neg_inf; }
  auto P = t.at(X).parent;
  auto G = t.at(P).parent;
  auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
  const auto& x = w.seq(X);
  auto h = distances(t, w, X, P, x);
  auto minus = cfg.move_missing_boundaries ? std::optional<Minus>{std::in_place, t, w, X, P} : std::nullopt;
  auto* mn = minus ? &*minus : nullptr;
  if (mn) { prune_distances(t, w, *mn, x, h); }
  auto rank = ranking(t, h, P, G, t.at(X).t, lambda, cfg);
  auto list = shortlist(rank, S, cfg.shortlist);
  auto listed = std::ranges::find(list, target) != list.end();
  auto full = cfg.full_support > 0
      ? full_support_log_probs(rank, S, cfg.full_temperature, static_cast<int>(std::ssize(t))) : std::vector<Real>{};
  if (not listed && (full.empty() || target < 0 || target >= std::ssize(full) || not std::isfinite(full[target]))) {
    return k_neg_inf;
  }
  auto sky = skeleton(t, m, P);
  auto top = [&](int v) { auto p = t.at(v).parent; return p == P ? G : p; };
  auto norms = std::vector<Real>{};
  for (auto v : list) {
    auto b = branch_info(t, w, m, spectral, sky, x, v, top(v), t.at(X).t, cfg.bins, mn);
    norms.push_back(b.bins.log_norm);
  }
  auto mine = branch_info(t, w, m, spectral, sky, x, target, top(target), t.at(X).t, cfg.bins, mn).bins;
  if (not std::isfinite(mine.log_norm)) { return k_neg_inf; }
  auto lse_list = log_sum_exp(norms);
  auto log_a = listed && std::isfinite(lse_list) ? mine.log_norm - lse_list : k_neg_inf;
  auto log_branch = full.empty() ? log_a : log_mixture(log_a, full[target], cfg.full_support);
  return std::log(wx[X] / wsum) + mine.log_density(tau) + log_branch;
}

}  // namespace delphy::lr

#endif  // DELPHY_LONG_RANGE_REGRAFT_H_
