#ifndef DELPHY_LONG_RANGE_REGRAFT_H_
#define DELPHY_LONG_RANGE_REGRAFT_H_

// Long-range regraft (LR) of a subtree X with the histories of the affected branches integrated out.
//
// Data-independent core: works on any Phylo_tree with a reversible four-state generator, any number of columns,
// optional groups of constant appended columns, heterochronous tips, a staircase population curve and calibrations
// given as a Calibration_set.  The driver supplies the model; nothing here knows about a particular data set.
//
// State s: X hangs from P on branch G->S.  State s': X hangs from P on branch G2->S2 of the tree without X.
// Fixed exterior U: the sequences of G, S, X, G2, S2 and every path outside the affected branches.  Integrated:
// the state of P and the paths on G->P, P->S, P->X, G2->S2 (in s) or G->S, G2->P, P->S2, P->X (in s').
//
//   log r = log Z(s') - log Z(s) + log prior(s') - log prior(s) + log q(s | s') - log q(s' | s),
//
// Z is the product over columns of the integrated branch densities, the prior is the exact coalescent density of
// the node times (only P's time changes; calibration targets must be unchanged), and q is the choice of X, of the
// target branch and a piecewise-constant density of the new time.  Paths are drawn from their exact conditional
// distribution given U, so they do not enter log r.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "calibration.h"
#include "lr_ctmc.h"
#include "mutations.h"
#include "phylo_tree.h"

namespace delphy::lr {

using Matrix = lr_ctmc::Matrix;
using Real = long double;
using Row = std::vector<std::uint8_t>;
using Tail = std::array<std::size_t, 4>;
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
// Columns.  The first V = L - sum(tail) columns are explicit.  The last sum(tail) columns are grouped by reference
// base (tail[0] columns of A, then C, G, T); any grouped column whose reference differs or that carries an event is
// treated explicitly.  Grouped columns cannot be missing anywhere.
struct Columns {
  const Phylo_tree& tree;
  int V = 0, L = 0;
  std::array<int, 4> bounds{};
  std::vector<int> extra;
  std::array<std::vector<int>, 4> excluded;
  std::map<int, Row> cache;
  Row ref;

  // `ref_mismatch`, if given, is tail_ref_mismatches(t, sizes) for this reference sequence.
  Columns(const Phylo_tree& t, Tail sizes, const std::vector<int>* ref_mismatch = nullptr) : tree{t} {
    L = t.num_sites();
    auto total = std::size_t{0};
    for (auto s : sizes) { total += s; }
    need(total <= static_cast<std::size_t>(L), "grouped column counts exceed the alignment length");
    V = L - static_cast<int>(total);
    auto start = V;
    for (auto i = 0; i < 4; ++i) { bounds[i] = start + static_cast<int>(sizes[i]); start = bounds[i]; }
    if (ref_mismatch) {
      extra = *ref_mismatch;
    } else {
      start = V;
      for (auto i = 0; i < 4; ++i) {
        for (; start < bounds[i]; ++start) {
          if (index_of(t.ref_sequence.at(start)) != i) { extra.push_back(start); }
        }
      }
    }
    for (auto i : index_order_traversal(t)) {
      for (const auto& m : t.at(i).mutations) { if (m.site >= V) { extra.push_back(m.site); } }
    }
    std::ranges::sort(extra);
    extra.erase(std::unique(extra.begin(), extra.end()), extra.end());
    for (auto k : extra) { excluded.at(base(k)).push_back(k); }
    ref.resize(V + extra.size());
    for (auto j = 0; j < size(); ++j) { ref[j] = static_cast<std::uint8_t>(index_of(t.ref_sequence.at(label(j)))); }
  }
  auto base(int site) const -> int { return static_cast<int>(std::upper_bound(bounds.begin(), bounds.end(), site) - bounds.begin()); }
  auto size() const -> int { return V + static_cast<int>(extra.size()); }
  auto label(int j) const -> int { return j < V ? j : extra.at(j - V); }
  auto rank(int k) const -> int {
    if (k < V) { return k; }
    auto it = std::lower_bound(extra.begin(), extra.end(), k);
    need(it != extra.end() && *it == k, "unmapped event");
    return V + static_cast<int>(it - extra.begin());
  }
  // Number of grouped columns of base c without explicit treatment.
  auto ordinary(int c) const -> std::size_t {
    return static_cast<std::size_t>(bounds[c] - (c == 0 ? V : bounds[c - 1])) - excluded[c].size();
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

// Grouped columns whose reference base differs from their group's base; depends on the reference sequence only.
inline auto tail_ref_mismatches(const Phylo_tree& t, Tail sizes) -> std::vector<int> {
  auto total = std::size_t{0};
  for (auto s : sizes) { total += s; }
  need(total <= static_cast<std::size_t>(t.num_sites()), "grouped column counts exceed the alignment length");
  auto start = t.num_sites() - static_cast<int>(total);
  auto out = std::vector<int>{};
  for (auto i = 0; i < 4; ++i) {
    auto end = start + static_cast<int>(sizes[i]);
    for (; start < end; ++start) { if (index_of(t.ref_sequence.at(start)) != i) { out.push_back(start); } }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Exact Kingman density of the node times for a staircase population curve, with tips at any times.
// log N(t) = gamma[k], k = first knot >= t (clipped to the last), as Skygrid_pop_model with Type::k_staircase.
struct Sky {
  std::vector<double> knots, gamma;
  std::vector<double> tips, events;  // times (days); events: coalescences other than P
  // Piecewise-constant pieces of the insertion hazard (k_S - 1) / N between consecutive breakpoints.
  std::vector<double> cuts;
  std::vector<Real> hazard, area;

  auto logN(double t) const -> double {
    auto i = static_cast<std::size_t>(std::lower_bound(knots.begin(), knots.end(), t) - knots.begin());
    return gamma[std::min(i, gamma.size() - 1)];
  }
  auto prepare() -> void {
    need(not knots.empty() && gamma.size() == knots.size(), "population grid");
    for (std::size_t i = 0; i < knots.size(); ++i) {
      need(std::isfinite(gamma[i]) && std::isfinite(knots[i]) && (i == 0 || knots[i - 1] < knots[i]), "population grid order");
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
    for (std::size_t i = 0; i < cuts.size(); ++i) {
      // Lineages of the skeleton just before (older than) cuts[i].
      auto t = cuts[i];
      auto k = lineages(t, nullptr);
      area.push_back(i ? area.back() + hazard.back() * (cuts[i - 1] - t) : 0.L);
      hazard.push_back(std::max(0, k - 1) * std::exp(-static_cast<Real>(logN(t))));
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
    return -static_cast<Real>(logN(t)) - area[i] - hazard[i] * (cuts[i] - t);
  }
  // Full log Kingman density with P at time p.
  auto full(double p) const -> Real {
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
  int sweeps = 0;
  bool converged = false;
  explicit Spectral(const Matrix& q, bool absolute_stop = false) {
    auto pi = std::array<double, 4>{1., 0., 0., 0.};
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
    for (auto k = 0; k < 4; ++k) {
      auto x = std::exp(e[k] * t);
      for (auto i = 0; i < 4; ++i) { for (auto j = 0; j < 4; ++j) { out[i][j] += x * uv[k][i][j]; } }
    }
    for (auto& row : out) { for (auto& v : row) { v = std::max(v, 1e-300); } }
    return out;
  }
};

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
using Counts3 = std::map<std::array<int, 3>, std::size_t>;
using Counts2 = std::map<std::array<int, 2>, std::size_t>;
inline auto log_three(const Matrix& q, const Counts3& n, double t_top, double t_bottom, double t_x, double t) -> Real {
  auto a = lr_ctmc::transition(q, t - t_top);
  auto b = lr_ctmc::transition(q, t_bottom - t);
  auto c = lr_ctmc::transition(q, t_x - t);
  auto out = 0.L;
  for (const auto& [k, m] : n) { out += m * std::log(three(a, b, c, k[0], k[1], k[2])); }
  return out;
}
inline auto log_one(const Matrix& q, const Counts2& n, double len) -> Real {
  auto a = lr_ctmc::transition(q, len);
  auto out = 0.L;
  for (const auto& [k, m] : n) { out += m * std::log(one(a, k[0], k[1])); }
  return out;
}

// Piecewise-constant age proposal on one target branch.  An empty interval has zero mass.
struct Bins {
  std::vector<double> cut;
  std::vector<Real> logw;
  Real log_norm = k_neg_inf;
  auto log_density(double t) const -> Real {
    if (cut.empty() || not (t > cut.front() && t < cut.back())) { return k_neg_inf; }
    auto k = std::upper_bound(cut.begin(), cut.end(), t) - cut.begin() - 1;
    if (k < 0 || k >= std::ssize(logw) || not (cut[k + 1] > cut[k])) { return k_neg_inf; }
    return logw[k] - log_norm;
  }
};
inline auto make_bins(const Spectral& q, const Sky& sky, const Counts3& n, double t_top, double t_bottom, double t_x,
                      int bins, Real offset) -> Bins {
  auto out = Bins{};
  auto hi = std::min(t_bottom, t_x);
  if (not (t_top < hi)) { return out; }  // zero-length or inverted interval: no proposal mass
  for (auto k = 0; k <= bins; ++k) { out.cut.push_back(k == bins ? hi : t_top + (hi - t_top) * k / bins); }
  auto best = k_neg_inf;
  for (auto k = 0; k < bins; ++k) {
    auto mid = 0.5 * (out.cut[k] + out.cut[k + 1]);
    auto a = q(mid - t_top), b = q(t_bottom - mid), c = q(t_x - mid);
    auto v = sky.prior(mid) - offset;
    for (const auto& [key, m] : n) { v += m * std::log(three(a, b, c, key[0], key[1], key[2])); }
    need(not std::isnan(v), "NaN bin weight");
    out.logw.push_back(v);
    if (out.cut[k + 1] > out.cut[k]) { best = std::max(best, v); }
  }
  if (not std::isfinite(best)) { out.log_norm = k_neg_inf; return out; }
  auto sum = 0.L;
  for (auto k = 0; k < bins; ++k) { sum += std::exp(out.logw[k] - best) * static_cast<Real>(out.cut[k + 1] - out.cut[k]); }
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

// Selection weight of X: 1 + tension * (Poisson deviance of its branch's event count), 0 for the root and the
// children of the root.
inline auto x_weights(const Phylo_tree& t, double lambda, double a) -> std::pair<std::vector<double>, double> {
  auto w = std::vector<double>(std::ssize(t), 0.0);
  auto sum = 0.0;
  for (auto v : index_order_traversal(t)) {
    if (v == t.root || t.at(v).parent == t.root) { continue; }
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

// ---------------------------------------------------------------------------------------------------------------
struct Config {
  double cost = 9.0;  // cheap score: nats per differing column
  int shortlist = 32;
  int bins = 32;
  double tension = 1.0;  // 0: X uniform
  // Reproduce the 9c7af44 numerics exactly (absolute Jacobi stop, library discrete sampling, unclamped binomial).
  bool legacy = false;
};
// Deliberate errors for negative controls in tests only.
struct Faults {
  bool drop_reverse_selection = false;
  bool drop_old_merged_branch = false;  // omit T(g2, s2) from Z(s)
  bool tamper_tail = false;             // one grouped column fewer in Z(s') than in Z(s)
};
struct Model {
  Matrix q{};
  Tail tail{};
  std::vector<double> knots, gamma;
  const Calibration_set* calibrations = nullptr;
  std::vector<int> anchors;  // current calibration nodes
  // Optional cache of tail_ref_mismatches for the current reference sequence.
  std::shared_ptr<const std::vector<int>> ref_mismatch;
  // Check the integrity of every candidate (tests); otherwise the caller checks only the candidates it commits.
  bool verify_every_candidate = true;
};
enum Stop : int {
  k_none = 0, k_no_target = 1, k_missing_pattern = 2, k_calibration = 3, k_age_boundary = 4, k_reverse_shortlist = 5,
  k_unrepresentable = 6, k_invalid = 7, k_reverse_unsupported = 8
};
struct Proposal {
  int stop = k_none;
  std::string reason;
  int X = -1, P = -1, G = -1, S = -1, G2 = -1, S2 = -1, e_old = -1, e_new = -1;
  double t_old = 0, tau = 0;
  Real dz = 0, dprior = 0, dq = 0, selection = 0, log_r = 0;
  Real q_fwd = 0, q_rev = 0;  // log q(s'|s), log q(s|s') without the path factors
  std::optional<Phylo_tree> candidate;
  std::vector<int> anchors;
  std::array<double, 4> stage{};
};

inline auto lambda_of(const Matrix& q, Columns& w) -> double {
  auto lambda = 0.0;
  for (auto l = 0; l < w.size(); ++l) { lambda -= q[w.ref[l]][w.ref[l]]; }
  for (auto c = 0; c < 4; ++c) { lambda -= static_cast<double>(w.ordinary(c)) * q[c][c]; }
  return lambda;
}

// Coalescent skeleton (every internal node but P) and tips.
inline auto skeleton(const Phylo_tree& t, const Model& m, int P) -> Sky {
  auto sky = Sky{};
  sky.knots = m.knots;
  sky.gamma = m.gamma;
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
    if (h[v] < 0 || v == t.root || t.at(top(v)).t >= t_x) { continue; }
    auto up = top(v);
    auto near_top = cfg.cost * h[up] + lambda * (t_x - t.at(up).t);
    auto near_bottom = cfg.cost * h[v] + lambda * std::max(0.0, t_x - t.at(v).t);
    out.emplace_back(std::min(near_top, near_bottom), v);
  }
  std::ranges::sort(out);
  return out;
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
};
// Integrated quantities for joining X on the branch above v of the pruned tree.
inline auto branch_info(const Phylo_tree& t, Columns& w, const Model& m, const Spectral& spectral, const Sky& sky,
                        const Row& x, int v, int top, double t_x, int bins) -> Branch {
  auto b = Branch{};
  const auto& ru = w.seq(top);
  const auto& rv = w.seq(v);
  auto n1 = Counts2{};
  auto feasible = true;
  auto flat = std::array<std::size_t, 125>{};
  for (auto l = 0; l < w.size(); ++l) {
    feasible = feasible && (ru[l] != k_absent || x[l] == k_absent);
    ++flat[25 * ru[l] + 5 * rv[l] + x[l]];
  }
  for (auto i = 0; i < 125; ++i) {
    if (not flat[i]) { continue; }
    b.n3[{i / 25, (i / 5) % 5, i % 5}] += flat[i];
    n1[{i / 25, (i / 5) % 5}] += flat[i];
  }
  if (not feasible) { return b; }  // joining here would change which nodes are missing: zero mass
  for (auto c = 0; c < 4; ++c) {
    if (w.ordinary(c)) {
      b.n3[{c, c, c}] += w.ordinary(c);
      n1[{c, c}] += w.ordinary(c);
    }
  }
  auto len = t.at(v).t - t.at(top).t;
  if (not (len > 0)) { return b; }
  b.z1 = log_one(m.q, n1, len);
  b.bins = make_bins(spectral, sky, b.n3, t.at(top).t, t.at(v).t, t_x, bins, b.z1);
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
using Key = std::array<int, 5>;
inline auto groups(Columns& w, const Tail& sizes, const std::array<int, 5>& nodes) -> std::map<Key, Group> {
  auto out = std::map<Key, Group>{};
  auto rows = std::array<const Row*, 5>{};
  for (auto k = 0; k < 5; ++k) { rows[k] = &w.seq(nodes[k]); }
  auto flat = std::vector<std::vector<std::size_t>>(3125);
  for (auto l = 0; l < w.size(); ++l) {
    auto i = 0;
    for (auto k = 0; k < 5; ++k) { i = 5 * i + (*rows[k])[l]; }
    flat[i].push_back(static_cast<std::size_t>(w.label(l)) + 1);
  }
  for (auto i = 0; i < 3125; ++i) {
    if (flat[i].empty()) { continue; }
    auto key = Key{};
    for (auto k = 4, v = i; k >= 0; --k, v /= 5) { key[k] = v % 5; }
    out[key].explicit_ids = std::move(flat[i]);
  }
  auto start = static_cast<std::size_t>(w.V);
  for (auto c = 0; c < 4; ++c) {
    if (sizes[c] == 0) { continue; }
    auto& g = out[Key{c, c, c, c, c}];
    g.start = start + 1;
    g.count = sizes[c];
    for (auto l : w.excluded[c]) { g.holes.push_back(static_cast<std::size_t>(l) - start - g.holes.size()); }
    start += sizes[c];
  }
  auto coverage = std::size_t{};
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
inline auto write_candidate(const Phylo_tree& src, Columns& w, const std::map<Key, Group>& gs, const Matrix& q,
                            int X, int P, int G, int S, int G2, int S2, double tau, Engine& rng, bool legacy,
                            bool verify = true) -> Phylo_tree {
  auto t = src;
  auto t_g = t.at(G).t, t_s = t.at(S).t, t_x = t.at(X).t, t_g2 = t.at(G2).t, t_s2 = t.at(S2).t;
  auto a = lr_ctmc::transition(q, tau - t_g2);
  auto b = lr_ctmc::transition(q, t_s2 - tau);
  auto c = lr_ctmc::transition(q, t_x - tau);
  // paths[edge][column label + 1], times relative to the edge start; edges: 0 G->S, 1 G2->P, 2 P->S2, 3 P->X
  auto paths = std::array<std::map<std::size_t, lr_ctmc::Path>, 4>{};
  auto p_state = std::vector<std::int8_t>(static_cast<std::size_t>(w.V) + 1, -1);
  for (const auto& [key, site] : gs) {
    auto [g, s, x, g2, s2] = key;
    if (site.n() == 0) { continue; }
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
        draw(1, tau - t_g2, g2, j, cols.size(), lab);
        if (s2 != k_absent) { draw(2, t_s2 - tau, j, s2, cols.size(), lab); }
        if (x != k_absent) { draw(3, t_x - tau, j, x, cols.size(), lab); }
      }
      for (auto col : cols) { if (col <= static_cast<std::size_t>(w.V)) { p_state[col] = static_cast<std::int8_t>(j); } }
    }
    if (main_state != k_absent) {
      draw(1, tau - t_g2, g2, main_state, main_n, main_at);
      if (s2 != k_absent) { draw(2, t_s2 - tau, main_state, s2, main_n, main_at); }
      if (x != k_absent) { draw(3, t_x - tau, main_state, x, main_n, main_at); }
    }
    for (auto col : site.explicit_ids) {
      if (col <= static_cast<std::size_t>(w.V) && p_state[col] < 0) { p_state[col] = static_cast<std::int8_t>(main_state); }
    }
    if (s != k_absent) {
      auto lab = [&](std::size_t i) { return site.at(i); };
      draw(0, t_s - t_g, g, s, site.n(), lab);
    }
  }

  auto replace_child = [&](int parent, int from, int to) {
    auto& ch = t.at(parent).children;
    auto it = std::ranges::find(ch, from);
    need(it != ch.end(), "child slot");
    *it = to;
  };
  replace_child(G, P, S);
  t.at(S).parent = G;
  replace_child(G2, S2, P);
  t.at(P).parent = G2;
  replace_child(P, S, S2);
  t.at(S2).parent = P;
  t.at(P).t = tau;

  const auto& row_g = w.seq(G);
  const auto& row_g2 = w.seq(G2);
  const auto& row_s = w.seq(S);
  const auto& row_s2 = w.seq(S2);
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
  if (verify) { assert_phylo_tree_integrity(t, true); }
  return t;
}


struct Options {
  std::optional<std::string> forced_x;  // diagnostics: a state-independent choice of X by tip or node name
  Faults faults{};
  // Tests only: enumerate a given X, target branch (bottom node) and time instead of drawing them.  The densities
  // are those of drawing them; the random stream is used only for the paths.
  std::optional<int> fixed_x, fixed_target;
  std::optional<double> fixed_tau;
};

inline auto elapsed_since(std::chrono::steady_clock::time_point t0) -> double {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Propose s' from s.  The caller accepts with probability min(1, exp(log_r)) when stop == 0 (see accept()).
inline auto propose(const Phylo_tree& t, const Model& m, const Config& cfg, Engine& rng, const Options& opt = {})
    -> Proposal {
  auto tick = std::chrono::steady_clock::now();
  need(cfg.cost >= 0 && cfg.shortlist >= 1 && cfg.bins >= 1 && cfg.tension >= 0 && std::isfinite(cfg.cost) &&
       std::isfinite(cfg.tension), "settings");
  auto d = Proposal{};
  auto w = Columns{t, m.tail, m.ref_mismatch.get()};
  auto spectral = Spectral{m.q, cfg.legacy};
  auto lambda = lambda_of(m.q, w);
  need(std::isfinite(lambda) && lambda > 0, "total rate");

  // 1. X.
  auto [wx, wsum] = x_weights(t, lambda, cfg.tension);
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
    need(wx[found] > 0, "forced X is not selectable (root or child of the root): " + *opt.forced_x);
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
  auto top = [&](int v) { auto p = t.at(v).parent; return p == P ? G : p; };
  d.stage[0] = elapsed_since(tick);

  // 2. Shortlists.
  auto rank = ranking(t, h, P, G, t_x, lambda, cfg);
  auto k_fwd = shortlist(rank, S, cfg.shortlist);
  if (k_fwd.empty()) { d.stop = k_no_target; return d; }
  auto sky = skeleton(t, m, P);
  auto info = std::map<int, Branch>{};
  auto branch = [&](int v) -> const Branch& {
    if (auto it = info.find(v); it != info.end()) { return it->second; }
    return info.emplace(v, branch_info(t, w, m, spectral, sky, x, v, top(v), t_x, cfg.bins)).first->second;
  };
  auto lse = [&](const std::vector<int>& set) {
    auto v = std::vector<Real>{};
    for (auto b : set) { v.push_back(branch(b).bins.log_norm); }
    return log_sum_exp(v);
  };
  auto lse_fwd = lse(k_fwd);
  need(not std::isnan(lse_fwd) && lse_fwd < std::numeric_limits<Real>::infinity(), "forward normalisation");
  if (not std::isfinite(lse_fwd)) { d.stop = k_no_target; return d; }
  auto S2 = -1;
  if (opt.fixed_target) {
    if (std::ranges::find(k_fwd, *opt.fixed_target) == k_fwd.end() ||
        not std::isfinite(branch(*opt.fixed_target).bins.log_norm)) { d.stop = k_no_target; return d; }
    S2 = *opt.fixed_target;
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
  auto k_rev = shortlist(rank, S2, cfg.shortlist);
  if (std::ranges::find(k_rev, S) == k_rev.end()) { d.stop = k_reverse_shortlist; return d; }
  auto lse_rev = lse(k_rev);
  if (not std::isfinite(branch(S).bins.log_norm)) { d.stop = k_missing_pattern; return d; }

  // 3. The missing-data pattern of every node other than the junction must be unchanged.
  {
    auto O = t.at(G).children[0] == P ? t.at(G).children[1] : t.at(G).children[0];
    auto check_g = not is_anc_or_eq(t, G, G2);
    auto check_g2 = not is_anc_or_eq(t, G2, G);
    const auto& rs = w.seq(S);
    const auto& ro = w.seq(O);
    const auto& rg2 = w.seq(G2);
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
    // Same long-double masses as the recorded density.
    auto mass = std::vector<Real>{};
    auto total = 0.L;
    for (auto i = 0; i < cfg.bins; ++i) {
      mass.push_back(std::exp(b_new.bins.logw[i] - b_new.bins.log_norm) *
                     static_cast<Real>(b_new.bins.cut[i + 1] - b_new.bins.cut[i]));
      total += mass.back();
    }
    need(total > 0 && std::isfinite(total), "bin masses");
    auto u = static_cast<Real>(u01(rng)) * total;
    k = -1;
    for (auto i = 0; i < cfg.bins; ++i) {
      if (not (mass[i] > 0)) { continue; }
      k = i;
      u -= mass[i];
      if (u <= 0) { break; }
    }
    need(k >= 0, "bin choice");
  }
  auto tau = opt.fixed_tau ? *opt.fixed_tau : b_new.bins.cut[k] + (b_new.bins.cut[k + 1] - b_new.bins.cut[k]) * u01(rng);
  auto t_g2 = t.at(G2).t, t_s2 = t.at(S2).t, t_g = t.at(G).t, t_s = t.at(S).t, t_p = t.at(P).t;
  d.t_old = t_p;
  d.tau = tau;
  if (not (tau > t_g2 && tau < std::min(t_s2, t_x))) { d.stop = k_age_boundary; return d; }
  auto z_old_merged = opt.faults.drop_old_merged_branch ? 0.L : b_new.z1;  // T(g2, s2) belongs to Z(s)
  auto n3_new = b_new.n3;
  if (opt.faults.tamper_tail) {
    for (auto& [key, n] : n3_new) { if (key[0] == key[1] && key[1] == key[2] && key[0] < 4 && n > 0) { --n; break; } }
  }
  d.dz = (log_three(m.q, n3_new, t_g2, t_s2, t_x, tau) + b_old.z1)
       - (log_three(m.q, b_old.n3, t_g, t_s, t_x, t_p) + z_old_merged);
  d.dprior = sky.full(tau) - sky.full(t_p);
  auto rev_density = b_old.bins.log_density(t_p);
  auto fwd_density = b_new.bins.log_density(tau);
  if (not std::isfinite(rev_density) || not std::isfinite(lse_rev)) {
    need(not std::isnan(rev_density) && not std::isnan(lse_rev), "NaN reverse density");
    d.stop = k_reverse_unsupported;
    return d;
  }
  need(std::isfinite(fwd_density), "forward density of the drawn time");
  d.q_rev = b_old.bins.log_norm - lse_rev + rev_density;
  d.q_fwd = b_new.bins.log_norm - lse_fwd + fwd_density;
  d.dq = d.q_rev - d.q_fwd;

  // 5. Paths, calibration targets and the path-dependent choice of X.
  d.stage[1] = elapsed_since(tick);
  auto gs = groups(w, m.tail, {G, S, X, G2, S2});
  try {
    d.candidate = write_candidate(t, w, gs, m.q, X, P, G, S, G2, S2, tau, rng, cfg.legacy, m.verify_every_candidate);
  } catch (const Unrepresentable&) {
    d.stop = k_unrepresentable;
    return d;
  } catch (const std::domain_error& e) {
    if (std::string{e.what()} == "CTMC ordered times not representable") { d.stop = k_unrepresentable; return d; }
    throw;
  }
  d.stage[2] = elapsed_since(tick);
  auto anchors = std::vector<int>{};
  if (m.calibrations && m.calibrations->size() > 0) {
    try {
      anchors = bind_calibrations_ignoring_times(*m.calibrations, *d.candidate);
    } catch (const std::exception&) {
      anchors.clear();
    }
  }
  auto same = anchors == m.anchors;
  for (auto a : anchors) { same = same && a != P; }
  for (auto a : m.anchors) { same = same && a != P; }
  if (not same) { d.stop = k_calibration; d.candidate.reset(); return d; }
  d.anchors = std::move(anchors);
  if (not forced) {
    auto [wy, wysum] = x_weights(*d.candidate, lambda, cfg.tension);
    need(wy[X] > 0, "reverse choice of X");
    d.selection = std::log(wy[X] / wysum) - std::log(wx[X] / wsum);
    d.q_rev += std::log(wy[X] / wysum);
    d.q_fwd += std::log(wx[X] / wsum);
    if (not opt.faults.drop_reverse_selection) { d.dq += d.selection; }
    else { d.dq -= std::log(wx[X] / wsum); }
  }
  d.log_r = d.dz + d.dprior + d.dq;
  if (std::isnan(d.log_r) || d.log_r == std::numeric_limits<Real>::infinity()) {
    d.stop = k_invalid;
    d.reason = "non-finite log ratio";
    d.candidate.reset();
  }
  d.stage[3] = elapsed_since(tick);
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
  auto w = Columns{t, m.tail, m.ref_mismatch.get()};
  auto spectral = Spectral{m.q, cfg.legacy};
  auto lambda = lambda_of(m.q, w);
  auto [wx, wsum] = x_weights(t, lambda, cfg.tension);
  auto P = t.at(X).parent;
  auto G = t.at(P).parent;
  auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
  const auto& x = w.seq(X);
  auto h = distances(t, w, X, P, x);
  auto rank = ranking(t, h, P, G, t.at(X).t, lambda, cfg);
  auto list = shortlist(rank, S, cfg.shortlist);
  if (std::ranges::find(list, target) == list.end()) { return k_neg_inf; }
  auto sky = skeleton(t, m, P);
  auto top = [&](int v) { auto p = t.at(v).parent; return p == P ? G : p; };
  auto norms = std::vector<Real>{};
  auto mine = Bins{};
  for (auto v : list) {
    auto b = branch_info(t, w, m, spectral, sky, x, v, top(v), t.at(X).t, cfg.bins);
    norms.push_back(b.bins.log_norm);
    if (v == target) { mine = b.bins; }
  }
  return std::log(wx[X] / wsum) + mine.log_density(tau) + mine.log_norm - log_sum_exp(norms);
}

}  // namespace delphy::lr

#endif  // DELPHY_LONG_RANGE_REGRAFT_H_
