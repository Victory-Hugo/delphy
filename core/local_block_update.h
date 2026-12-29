#ifndef DELPHY_LOCAL_BLOCK_UPDATE_H_
#define DELPHY_LOCAL_BLOCK_UPDATE_H_

// Local block update: joint update of the resolution and the time of one internal node J, with the histories of
// the branches of a small block integrated out.
//
// J has parent U and grandparent P.  The three "roots" of the block are the two children of J and the sibling of J
// (the "outside" root).  A root that is a cherry (two tip children) is expanded: its two tips join the block and
// the root's own state is integrated as well.  Slots: 0 = P, 1 = U, 2 = J, 3..5 = the roots, ordered by the smallest
// tip name in their subtree, 6..11 = the tips of expanded roots (2k, 2k + 1 below root k).
//
// Fixed exterior: the sequences of P, of unexpanded roots and of tips of expanded roots, every node time except J's
// and every path outside the block.  Integrated: the states of U, J and expanded roots and the paths on the block
// branches (P->U, U->J, U->outside, J->roots and expanded root->tip).  A proposal chooses which root is outside the
// new J clade (resolution r) and the new time of J from a mixture of a binned approximation of
//
//   W(r, t) = log Z(r, t) + log prior(t),
//
// (Z: product over columns of the block likelihood given the exterior; prior: exact coalescent density of the
// node times as a function of J's time, every other time fixed) and a uniform density.  The proposal depends on the
// exterior only, which the move does not change, so
//
//   log alpha = W(r', t') - W(r, t) + log q(r, t) - log q(r', t') + log p_sel(J | s') - log p_sel(J | s),
//
// and the paths drawn from their exact conditional distribution given the exterior do not enter it.
//
// J is selected uniformly among internal non-root nodes or, with probability rho when calibrations exist, as the
// parent or the sibling of a uniformly chosen calibration node.  The move is a self-transition if J is the root's
// child, a calibration node, or if the calibration nodes would change.  Site partitions (one generator per
// partition), any `Pop_model` and continuous per-column rate multipliers nu_l (column l evolves under nu_l Q_p) are
// supported.  With multipliers, the columns of a group whose present states are all one base are summed by a series
// in nu against power sums of the multipliers (with a per-column fallback), and their paths are drawn by thinning
// with bounds that hold for the largest multiplier of the group; every other column is evaluated on its own.  For a
// reversible generator the matrices and series come from its spectral form, and everything that does not depend on
// J's time (branches below the roots and to U, power sums) is computed once per frame.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "calibration.h"
#include "long_range_regraft.h"
#include "lr_ctmc.h"
#include "mutations.h"
#include "phylo_tree.h"
#include "pop_model.h"

namespace delphy::lblock {

using lr::Engine;
using lr::Matrix;
using lr::Real;
using lr::Row;
using lr::Tail;
using Bases = std::array<int, 12>;
using Ages = std::array<double, 12>;
inline constexpr int k_absent = 4;
inline constexpr int k_hidden = 5;

struct Block_error : std::runtime_error {
  using std::runtime_error::runtime_error;
};
inline auto need(bool ok, const std::string& why) -> void {
  if (not ok) { throw Block_error{"local block: " + why}; }
}
inline auto outer(int r) -> int {
  need(r >= 0 && r < 3, "resolution");
  return 5 - r;
}
inline auto lse(Real a, Real b) -> Real {
  if (a < b) { std::swap(a, b); }
  return not std::isfinite(b) ? a : a + std::log1p(std::exp(b - a));
}

// Spectral form of a reversible generator with positive off-diagonal rates, Q = u diag(lambda) w with w = u^-1, in
// long double: Jacobi rotations on the symmetrized generator pi^(1/2) Q pi^(-1/2).  `ok` is false for any other
// generator or when the reconstruction of Q is not accurate; callers then use the uniformization of `lr_ctmc`.
struct Spectral {
  using Mat = std::array<std::array<Real, 4>, 4>;
  bool ok = false;
  std::array<Real, 4> lambda{};
  Mat u{}, w{};
  std::array<double, 4> lambda_d{};
  std::array<Matrix, 4> uw{};  // uw[i][a][b] = u[a][i] w[i][b]

  Spectral() = default;
  explicit Spectral(const Matrix& q) {
    auto rate = 0.L;
    for (auto i = 0; i < 4; ++i) { rate = std::max(rate, -static_cast<Real>(q[i][i])); }
    if (not (rate > 0 && std::isfinite(rate))) { return; }
    auto pi = std::array<Real, 4>{1, 0, 0, 0};
    for (auto j = 1; j < 4; ++j) {
      if (not (q[0][j] > 0 && q[j][0] > 0)) { return; }
      pi[j] = static_cast<Real>(q[0][j]) / static_cast<Real>(q[j][0]);
    }
    for (auto i = 0; i < 4; ++i) {
      for (auto j = i + 1; j < 4; ++j) {
        auto a = pi[i] * static_cast<Real>(q[i][j]), b = pi[j] * static_cast<Real>(q[j][i]);
        if (not (a > 0 && b > 0 && std::abs(a - b) <= 1e-12L * a)) { return; }
      }
    }
    auto total = pi[0] + pi[1] + pi[2] + pi[3];
    auto root = std::array<Real, 4>{};
    for (auto i = 0; i < 4; ++i) { pi[i] /= total; root[i] = std::sqrt(pi[i]); }
    auto a = Mat{};
    for (auto i = 0; i < 4; ++i) {
      for (auto j = 0; j < 4; ++j) {
        auto x = root[i] / root[j] * static_cast<Real>(q[i][j]);
        auto y = root[j] / root[i] * static_cast<Real>(q[j][i]);
        a[i][j] = (x + y) / 2;
      }
    }
    auto v = Mat{};
    for (auto i = 0; i < 4; ++i) { v[i][i] = 1; }
    for (auto sweep = 0; sweep < 60; ++sweep) {
      auto off = 0.L;
      for (auto i = 0; i < 4; ++i) { for (auto j = i + 1; j < 4; ++j) { off += a[i][j] * a[i][j]; } }
      if (off <= 1e-44L * rate * rate) { break; }
      for (auto p = 0; p < 4; ++p) {
        for (auto r = p + 1; r < 4; ++r) {
          if (a[p][r] == 0) { continue; }
          auto theta = (a[r][r] - a[p][p]) / (2 * a[p][r]);
          auto t = (theta >= 0 ? 1.L : -1.L) / (std::abs(theta) + std::sqrt(theta * theta + 1));
          auto c = 1 / std::sqrt(t * t + 1), sn = t * c;
          for (auto k = 0; k < 4; ++k) {
            auto x = a[k][p], y = a[k][r];
            a[k][p] = c * x - sn * y;
            a[k][r] = sn * x + c * y;
          }
          for (auto k = 0; k < 4; ++k) {
            auto x = a[p][k], y = a[r][k];
            a[p][k] = c * x - sn * y;
            a[r][k] = sn * x + c * y;
          }
          for (auto k = 0; k < 4; ++k) {
            auto x = v[k][p], y = v[k][r];
            v[k][p] = c * x - sn * y;
            v[k][r] = sn * x + c * y;
          }
        }
      }
    }
    for (auto i = 0; i < 4; ++i) {
      lambda[i] = a[i][i];
      for (auto k = 0; k < 4; ++k) {
        u[k][i] = v[k][i] / root[k];
        w[i][k] = v[k][i] * root[k];
      }
    }
    for (auto i = 0; i < 4; ++i) {
      for (auto j = 0; j < 4; ++j) {
        auto qq = 0.L, id = 0.L;
        for (auto k = 0; k < 4; ++k) {
          qq += u[i][k] * lambda[k] * w[k][j];
          id += u[i][k] * w[k][j];
        }
        if (not (std::abs(qq - static_cast<Real>(q[i][j])) <= 1e-13L * rate &&
                 std::abs(id - (i == j ? 1 : 0)) <= 1e-15L)) {
          return;
        }
      }
    }
    for (auto i = 0; i < 4; ++i) {
      lambda_d[i] = static_cast<double>(lambda[i]);
      for (auto a = 0; a < 4; ++a) {
        for (auto b = 0; b < 4; ++b) { uw[i][a][b] = static_cast<double>(u[a][i] * w[i][b]); }
      }
    }
    ok = true;
  }
  // exp(t Q) = I + sum_i u_i w_i expm1(t lambda_i), in double from the products uw_i = u_i w_i; empty when an entry
  // is not positive and finite
  auto transition(double t) const -> std::optional<Matrix> {
    auto e = std::array<double, 4>{};
    for (auto i = 0; i < 4; ++i) { e[i] = std::expm1(t * lambda_d[i]); }
    auto out = Matrix{};
    for (auto a = 0; a < 4; ++a) {
      for (auto b = 0; b < 4; ++b) {
        auto x = 0.0;
        for (auto i = 0; i < 4; ++i) { x += uw[i][a][b] * e[i]; }
        out[a][b] = (a == b ? 1.0 : 0.0) + x;
        if (not (out[a][b] > 0 && std::isfinite(out[a][b]))) { return std::nullopt; }
      }
    }
    return out;
  }
};

struct Config {
  int bins = 48;       // equal-width bins of the J time per resolution (plus breakpoints of the prior)
  double eps = 0.05;   // weight of the uniform component of the time proposal
  double rho = 0.1;    // probability of a route through a calibration node, when calibrations exist
};

// Three independent streams: selection and proposal, acceptance, paths.
struct Streams {
  Engine choice, accept, paths;
  auto operator==(const Streams&) const -> bool = default;
};

enum Stop : int { k_none = 0, k_no_edge = 1, k_root_parent = 2, k_anchor = 3, k_calibration = 4 };
inline constexpr int k_num_stops = 5;
enum class Route { uniform_edge, parent_of_anchor, sibling_of_anchor };

struct Model {
  std::vector<Matrix> q;                                 // generator of each site partition
  const std::vector<int>* partition_for_site = nullptr;  // null: one partition
  const Pop_model* pop = nullptr;
  std::vector<double> knots;                             // breakpoints of the population curve (times), if any
  Tail tail;
  std::shared_ptr<const std::vector<int>> ref_mismatch;  // lr::tail_ref_mismatches(tree, tail), optional
  const Calibration_set* calibrations = nullptr;
  std::vector<int> anchors;                              // current calibration nodes, as bound by the run
  const std::vector<double>* nu = nullptr;               // rate multiplier of every site; null: all 1
  std::shared_ptr<const lr::Tail_stats> tail_stats;      // lr::make_tail_stats(L, tail, *nu); needed with `nu`

  auto part(int site) const -> int { return partition_for_site ? (*partition_for_site)[site] : 0; }
  auto nu_of(std::size_t site) const -> double { return nu ? (*nu)[site] : 1.0; }
};

// Production instantiation of `propose`: no deliberate errors.  Tests pass a type with the same members as runtime
// flags to build negative controls.
struct No_faults {
  static constexpr bool drop_reverse_selection = false;  // leave out log p_sel(J | s')
  static constexpr bool omit_prior = false;              // leave out the change of the coalescent prior
  static constexpr bool pool_rates = false;              // one mean multiplier per group of columns in Z
};

// ---------------------------------------------------------------------------------------------------------------
// Selection of J.
struct Pick {
  Route route = Route::uniform_edge;
  int anchor = -1;
  int j = -1;
  Stop stop = k_no_edge;
};

struct Selection {
  std::vector<int> edges;    // internal nodes other than the root, increasing index
  std::vector<int> anchors;  // distinct calibration nodes, increasing
  double rho = 0;

  Selection(const Phylo_tree& t, const std::vector<int>& calibration_nodes, double rho_in) {
    need(std::isfinite(rho_in) && rho_in >= 0 && rho_in < 1, "rho outside [0, 1)");
    for (auto i = 0; i < std::ssize(t); ++i) {
      if (i != t.root && not t.at(i).is_tip()) { edges.push_back(i); }
    }
    auto s = std::set<int>{calibration_nodes.begin(), calibration_nodes.end()};
    for (auto a : s) { need(a >= 0 && a < std::ssize(t), "calibration node"); }
    anchors.assign(s.begin(), s.end());
    rho = anchors.empty() ? 0.0 : rho_in;
  }
  auto is_anchor(int v) const -> bool { return std::ranges::binary_search(anchors, v); }
  auto status(const Phylo_tree& t, int j) const -> Stop {
    if (j < 0 || j >= std::ssize(t) || j == t.root || t.at(j).is_tip()) { return k_no_edge; }
    if (t.at(j).parent == t.root) { return k_root_parent; }
    if (is_anchor(j)) { return k_anchor; }
    return k_none;
  }
  // Exactly one attempt; a stop is a self-transition.
  auto draw(const Phylo_tree& t, Engine& rng) const -> Pick {
    auto pick = [&](std::size_t count) { return std::uniform_int_distribution<std::size_t>(0, count - 1)(rng); };
    if (rho > 0 && std::bernoulli_distribution(rho)(rng)) {
      auto c = anchors[pick(anchors.size())];
      auto take_parent = std::bernoulli_distribution(0.5)(rng);
      auto j = -1;
      if (c != t.root) {
        if (take_parent) {
          j = t.at(c).parent;
        } else {
          const auto& p = t.at_parent_of(c);
          j = p.left_child() == c ? p.right_child() : p.left_child();
        }
      }
      return {take_parent ? Route::parent_of_anchor : Route::sibling_of_anchor, c, j, status(t, j)};
    }
    if (edges.empty()) { return {Route::uniform_edge, -1, -1, k_no_edge}; }
    auto j = edges[pick(edges.size())];
    return {Route::uniform_edge, -1, j, status(t, j)};
  }
  // Marginal probability of selecting J over every route, given its three roots.
  auto probability(const std::array<int, 3>& roots) const -> double {
    auto p = (1 - rho) / static_cast<double>(edges.size());
    if (rho > 0) {
      auto count = 0;
      for (auto v : roots) { count += is_anchor(v); }
      p += rho * count / (2.0 * static_cast<double>(anchors.size()));
    }
    return p;
  }
};

// Slot mapping of the block around J.
struct Mapping {
  std::array<int, 12> node{};
  std::array<int, 3> roots{};
  int outside = -1;
  int r = -1;  // current resolution: the outside root is in slot outer(r)
  int mask = 0;
  double probability = 0;

  auto expanded(int k) const -> bool { return (mask & (1 << (k - 3))) != 0; }
};

inline auto min_tip_name(const Phylo_tree& t, int v) -> std::string {
  auto best = std::optional<std::string>{};
  auto go = [&](auto&& self, int i) -> void {
    const auto& n = t.at(i);
    if (n.is_tip()) {
      if (not best || n.name < *best) { best = n.name; }
      return;
    }
    for (auto c : n.children) { self(self, c); }
  };
  go(go, v);
  return *best;
}

inline auto map_block(const Phylo_tree& t, const Selection& sel, int j) -> Mapping {
  need(sel.status(t, j) == k_none, "ineligible J");
  auto m = Mapping{};
  m.node.fill(-1);
  const auto u = t.at(j).parent;
  const auto& un = t.at(u);
  m.outside = un.left_child() == j ? un.right_child() : un.left_child();
  m.roots = {t.at(j).left_child(), t.at(j).right_child(), m.outside};
  auto keys = std::map<int, std::string>{};
  for (auto v : m.roots) { keys[v] = min_tip_name(t, v); }
  std::ranges::sort(m.roots, [&](int a, int b) { return keys[a] < keys[b]; });
  m.node[0] = un.parent;
  m.node[1] = u;
  m.node[2] = j;
  for (auto k = 3; k <= 5; ++k) {
    auto a = m.node[k] = m.roots[k - 3];
    if (a == m.outside) { m.r = 5 - k; }
    const auto& an = t.at(a);
    if (not an.is_tip() && t.at(an.left_child()).is_tip() && t.at(an.right_child()).is_tip()) {
      m.mask |= 1 << (k - 3);
      m.node[2 * k] = an.left_child();
      m.node[2 * k + 1] = an.right_child();
    }
  }
  need(m.r >= 0, "outside root");
  m.probability = sel.probability(m.roots);
  return m;
}

// ---------------------------------------------------------------------------------------------------------------
// Physical columns of one exterior pattern: explicit columns, then runs of grouped columns with holes.
struct Run_sites {
  std::size_t start = 0, count = 0;
  std::vector<std::size_t> holes;  // hole h is at rank holes[h] + h of the run
  auto n() const -> std::size_t { return count - holes.size(); }
  auto at(std::size_t j) const -> std::size_t {
    return start + j + static_cast<std::size_t>(std::upper_bound(holes.begin(), holes.end(), j) - holes.begin());
  }
};
struct Sites {
  std::vector<std::size_t> explicit_ids;
  std::vector<Run_sites> runs;
  auto n() const -> std::size_t {
    auto s = explicit_ids.size();
    for (const auto& r : runs) { s += r.n(); }
    return s;
  }
  auto at(std::size_t j) const -> std::size_t {
    need(j < n(), "site rank");
    if (j < explicit_ids.size()) { return explicit_ids[j]; }
    j -= explicit_ids.size();
    for (const auto& r : runs) {
      if (j < r.n()) { return r.at(j); }
      j -= r.n();
    }
    need(false, "site rank");
    return 0;
  }
};
using Group_key = std::pair<int, Bases>;  // partition, exterior pattern
using Series = std::vector<Real>;
using Ser = std::array<double, lr::k_series_order + 1>;

// What the evaluation of one group of columns with multipliers needs that depends neither on J's resolution nor on
// its time, built on first use and kept for the frame
struct Hetero_group {
  bool ready = false;
  Series sums;                                                     // power sums of every multiplier of the group
  double nu_top = 0;                                               // largest multiplier of the group
  std::vector<Series> level_sums;                                  // per level, of the multipliers up to it
  std::vector<std::vector<std::pair<double, Real>>> own_above;     // explicit (+1) and hole (-1) multipliers by level
  std::vector<const lr::Tail_levels*> levels;                      // of the grouped runs
  bool partial_ready = false;
  std::array<std::array<Ser, 4>, 6> partial{};                     // series at expanded roots 3..5 from their tips
  std::array<bool, 6> partial_started{};
  std::array<std::optional<std::array<Ser, 4>>, 6> to_u{};         // branch series from roots 3..5 to U
  std::vector<std::pair<double, std::array<Matrix, 12>>> columns;  // groups evaluated by column: multiplier, fixed
                                                                   // branch matrices (as in Frame::fixed_matrices)
};

struct Frame {
  const Phylo_tree& tree;
  Mapping map;
  lr::Columns w;
  Ages age{};
  lr::Sky sky;
  std::map<Group_key, Sites> groups;
  std::array<const Row*, 12> row{};
  std::vector<double> sky_cuts_age;  // breakpoints of the prior, as ages
  bool pool_rates = false;           // negative control only: the mean multiplier of every group in Z
  std::vector<Spectral> spectral;    // per partition, with multipliers only
  // With multipliers: per group, and per partition and multiplier the transition matrices of the block branches whose
  // length does not depend on J's time (slot 1, slots 6..11, and slots 3..5 for a branch to U)
  mutable std::map<Group_key, Hetero_group> hetero;
  mutable std::map<std::pair<int, double>, std::array<Matrix, 12>> fixed_matrices;

  auto exterior(Bases s) const -> Bases {
    s[1] = s[2] = k_hidden;
    for (auto k = 3; k <= 5; ++k) {
      if (not map.expanded(k)) {
        s[2 * k] = s[2 * k + 1] = k_absent;
        continue;
      }
      auto missing = s[2 * k] == k_absent && s[2 * k + 1] == k_absent;
      need((s[k] == k_absent) == missing, "noncanonical missing data at an expanded root");
      s[k] = missing ? k_absent : k_hidden;
    }
    return s;
  }
  auto site(int l) const -> Bases {
    auto s = Bases{};
    s.fill(k_absent);
    for (auto k = 0; k < 12; ++k) { if (row[k]) { s[k] = (*row[k])[l]; } }
    return s;
  }

  Frame(const Phylo_tree& t, const Model& m, Mapping mp)
      : tree{t}, map{mp}, w{t, m.tail, m.ref_mismatch.get()} {
    for (auto k = 0; k < 12; ++k) {
      if (auto i = map.node[k]; i >= 0) {
        age[k] = -t.at(i).t;
        row[k] = &w.seq(i);
      }
    }
    // Coalescent skeleton without J
    sky.pop = m.pop;
    sky.knots = m.knots;
    sky.gamma.assign(m.knots.size(), 0.0);
    for (auto v : index_order_traversal(t)) {
      if (t.at(v).is_tip()) { sky.tips.push_back(t.at(v).t); }
      else if (v != map.node[2]) { sky.events.push_back(t.at(v).t); }
    }
    need(m.pop != nullptr, "population model");
    sky.prepare();
    for (auto c : sky.cuts) { sky_cuts_age.push_back(-c); }
    std::ranges::sort(sky_cuts_age);
    // Explicit columns in increasing physical order, then the grouped runs
    for (auto l = 0; l < w.size(); ++l) {
      groups[{m.part(w.label(l)), exterior(site(l))}].explicit_ids.push_back(static_cast<std::size_t>(w.label(l)));
    }
    for (auto r = 0; r < w.runs(); ++r) {
      auto start = static_cast<std::size_t>(w.run_start(r));
      auto count = static_cast<std::size_t>(w.bounds[r]) - start;
      if (count == 0) { continue; }
      auto s = Bases{};
      s.fill(lr::Columns::run_base(r));
      auto run = Run_sites{start, count, {}};
      for (auto l : w.excluded[r]) { run.holes.push_back(static_cast<std::size_t>(l) - start - run.holes.size()); }
      need(run.n() == w.ordinary(r), "grouped column holes");
      groups[{m.part(static_cast<int>(start)), exterior(s)}].runs.push_back(std::move(run));
    }
    if (m.nu) { for (const auto& q : m.q) { spectral.emplace_back(q); } }
    auto coverage = std::size_t{0};
    for (const auto& [k, g] : groups) { coverage += g.n(); }
    need(coverage == static_cast<std::size_t>(t.num_sites()), "physical column coverage");
  }

  auto lo(int r) const -> double {
    auto a = 0.0;
    auto first = true;
    for (auto k = 3; k <= 5; ++k) {
      if (outer(r) != k) { a = first ? age[k] : std::max(a, age[k]); first = false; }
    }
    return a;
  }
  auto split(int r, int bins) const -> std::vector<double> {
    auto l = lo(r), h = age[1];
    auto v = std::vector<double>{l, h};
    for (auto j = 1; j < bins; ++j) { v.push_back(l + (h - l) * j / bins); }
    for (auto a : sky_cuts_age) { if (l < a && a < h) { v.push_back(a); } }
    std::ranges::sort(v);
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
  }
};

// Block likelihood for resolution r and J at age `a`.
using Edge_matrices = std::array<Matrix, 12>;

struct Eval {
  const Frame& f;
  const Model& model;
  int r;
  Ages age;
  std::array<int, 12> parent{};
  std::vector<Edge_matrices> T;  // per partition

  Eval(const Frame& fr, const Model& m, int mode, double a) : f{fr}, model{m}, r{mode}, age{fr.age} {
    need(a > f.lo(r) && a < age[1], "J time outside its open interval");
    age[2] = a;
    parent.fill(-1);
    parent[1] = 0;
    parent[2] = 1;
    for (auto k = 3; k < 6; ++k) {
      parent[k] = k == outer(r) ? 1 : 2;
      if (f.map.expanded(k)) { parent[2 * k] = parent[2 * k + 1] = k; }
    }
    T.resize(m.q.size());
    for (auto p = 0; p < std::ssize(m.q); ++p) {
      for (auto k = 1; k < 12; ++k) {
        if (parent[k] < 0) { continue; }
        auto len = age[parent[k]] - age[k];
        need(len > 0, "nonpositive branch length");
        T[p][k] = lr_ctmc::transition(m.q[p], len);
      }
    }
  }
  auto masks(Bases s) const -> Bases {
    auto mj = true;
    for (auto k = 3; k <= 5; ++k) { if (parent[k] == 2 && s[k] != k_absent) { mj = false; } }
    if (mj) { s[2] = k_absent; }
    if (mj && s[outer(r)] == k_absent) { s[1] = k_absent; }
    need(s[0] != k_absent || s[1] == k_absent, "missing exterior parent");
    return s;
  }
  auto prune(int p, const Bases& fixed) const -> Real { return prune_with(T[p], fixed); }
  auto prune_with(const Edge_matrices& tm, const Bases& fixed) const -> Real {
    const auto s = masks(fixed);
    if (s[1] == k_absent) { return 1; }
    auto work = std::array<std::array<Real, 4>, 12>{};
    for (auto& v : work) { v.fill(1); }
    for (auto k = 11; k >= 1; --k) {
      auto h = parent[k];
      if (h < 0 || s[k] == k_absent) { continue; }
      for (auto a = 0; a < 4; ++a) {
        auto x = Real{0};
        if (s[k] == k_hidden) {
          for (auto b = 0; b < 4; ++b) { x += tm[k][a][b] * work[k][b]; }
        } else {
          x = tm[k][a][s[k]];
        }
        work[h][a] *= x;
      }
    }
    need(work[0][s[0]] > 0, "zero block likelihood");
    return work[0][s[0]];
  }
  auto len(int k) const -> double { return age[parent[k]] - age[k]; }
  // Transition matrices of the block branches for one column with multiplier nu (partition p)
  auto transition(int p, double nu, double t) const -> Matrix {
    const auto* sp = p < std::ssize(f.spectral) && f.spectral[p].ok ? &f.spectral[p] : nullptr;
    auto tm = sp ? sp->transition(nu * t) : std::nullopt;
    return tm ? *tm : lr_ctmc::transition(lr::scaled(model.q[p], nu), t);
  }
  auto fill_fixed(int p, double nu, std::array<Matrix, 12>& fixed) const -> void {
    fixed[1] = transition(p, nu, age[0] - age[1]);
    for (auto k = 3; k <= 5; ++k) {
      fixed[k] = transition(p, nu, age[1] - age[k]);
      if (f.map.expanded(k)) {
        fixed[2 * k] = transition(p, nu, age[k] - age[2 * k]);
        fixed[2 * k + 1] = transition(p, nu, age[k] - age[2 * k + 1]);
      }
    }
  }
  // Block likelihood of one column with multiplier nu, from the matrices of the branches of fixed length
  auto prune_column(int p, double nu, const std::array<Matrix, 12>& fixed, const Bases& fixed_bases) const -> Real {
    auto tm = Edge_matrices{};
    for (auto k = 2; k < 6; ++k) {
      if (parent[k] >= 0 && (k == 2 || parent[k] == 2)) { tm[k] = transition(p, nu, len(k)); }
    }
    const auto s = masks(fixed_bases);
    if (s[1] == k_absent) { return 1; }
    auto work = std::array<std::array<Real, 4>, 12>{};
    for (auto& v : work) { v.fill(1); }
    for (auto k = 11; k >= 1; --k) {
      auto h = parent[k];
      if (h < 0 || s[k] == k_absent) { continue; }
      const auto& m = k == 2 || h == 2 ? tm[k] : fixed[k];
      for (auto a = 0; a < 4; ++a) {
        auto x = Real{0};
        if (s[k] == k_hidden) {
          for (auto b = 0; b < 4; ++b) { x += m[a][b] * work[k][b]; }
        } else {
          x = m[a][s[k]];
        }
        work[h][a] *= x;
      }
    }
    need(work[0][s[0]] > 0, "zero block likelihood");
    return work[0][s[0]];
  }
  auto column_matrices(int p, double nu) const -> Edge_matrices {
    auto [it, fresh] = f.fixed_matrices.try_emplace({p, nu});
    auto& fixed = it->second;
    if (fresh) { fill_fixed(p, nu, fixed); }
    auto out = Edge_matrices{};
    for (auto k = 1; k < 12; ++k) {
      if (parent[k] < 0) { continue; }
      out[k] = k == 2 || parent[k] == 2 ? transition(p, nu, len(k)) : fixed[k];
    }
    return out;
  }
  // The base of a group whose present states are all one base (after the masks), or -1
  auto constant_base(const Bases& fixed) const -> int {
    const auto s = masks(fixed);
    auto base = -1;
    for (auto k = 0; k < 12; ++k) {
      if (s[k] >= 4) { continue; }
      if (base >= 0 && s[k] != base) { return -1; }
      base = s[k];
    }
    return base;
  }
  // Taylor coefficients in nu of log Z of one column of a group whose present states are all `base`
  auto log_z_series(int p, const Bases& fixed, int base) const -> Series {
    if (p < std::ssize(f.spectral) && f.spectral[p].ok) { return log_z_series_spectral(p, f.spectral[p], fixed, base); }
    constexpr auto order = lr::k_series_order;
    const auto s = masks(fixed);
    auto conv = [](const Series& a, const Series& b) {
      auto c = Series(order + 1, 0.L);
      for (auto i = 0; i <= order; ++i) {
        if (a[i] == 0) { continue; }
        for (auto j = 0; i + j <= order; ++j) { c[i + j] += a[i] * b[j]; }
      }
      return c;
    };
    auto one = Series(order + 1, 0.L);
    one[0] = 1;
    auto work = std::array<std::array<Series, 4>, 12>{};
    for (auto& v : work) { v.fill(one); }
    for (auto k = 11; k >= 1; --k) {
      auto h = parent[k];
      if (h < 0 || s[k] == k_absent) { continue; }
      auto e = lr::exp_series(model.q[p], len(k), order);
      for (auto a = 0; a < 4; ++a) {
        auto x = Series(order + 1, 0.L);
        if (s[k] == k_hidden) {
          for (auto b = 0; b < 4; ++b) {
            auto tab = Series(order + 1);
            for (auto n = 0; n <= order; ++n) { tab[n] = e[n][a][b]; }
            auto y = conv(tab, work[k][b]);
            for (auto n = 0; n <= order; ++n) { x[n] += y[n]; }
          }
        } else {
          for (auto n = 0; n <= order; ++n) { x[n] = e[n][a][s[k]]; }
        }
        work[h][a] = conv(work[h][a], x);
      }
    }
    const auto& w = work[0][base];
    need(s[0] == base && std::abs(w[0] - 1) < 1e-15L, "series of a constant group");
    return lr::log_series(w);
  }
  // The same from the spectral form: with exp(nu t Q) = I + sum_i u_i w_i expm1(nu t lambda_i), the series of a
  // branch applied to the series of its child's partial likelihoods is the child's series plus
  // sum_i u_i (g_i * (w_i . child)), g_i(nu) = expm1(nu t lambda_i): four products of series instead of sixteen
  auto log_z_series_spectral(int p, const Spectral& sp, const Bases& fixed, int base) const -> Series {
    constexpr auto order = lr::k_series_order;
    const auto s = masks(fixed);
    auto& hg = f.hetero[{p, fixed}];
    auto u = std::array<std::array<double, 4>, 4>{}, w = u;
    auto lambda = std::array<double, 4>{};
    for (auto i = 0; i < 4; ++i) {
      lambda[i] = static_cast<double>(sp.lambda[i]);
      for (auto j = 0; j < 4; ++j) { u[i][j] = static_cast<double>(sp.u[i][j]); w[i][j] = static_cast<double>(sp.w[i][j]); }
    }
    auto mul = [](const Ser& x, const Ser& y) {
      auto c = Ser{};
      for (auto i = 0; i <= order; ++i) {
        if (x[i] == 0) { continue; }
        for (auto j = 0; i + j <= order; ++j) { c[i + j] += x[i] * y[j]; }
      }
      return c;
    };
    auto work = std::array<std::array<Ser, 4>, 12>{};
    auto started = std::array<bool, 12>{};
    // Series of the branch above slot k, of length t, applied to the partial likelihoods below it
    auto branch = [&](int k, double t) {
      auto g = std::array<Ser, 4>{};  // g_i, zero constant term
      for (auto i = 0; i < 4; ++i) {
        auto c = t * lambda[i], v = 1.0;
        for (auto n = 1; n <= order; ++n) { v *= c / n; g[i][n] = v; }
      }
      auto x = std::array<Ser, 4>{};
      if (s[k] == k_hidden) {
        auto child = started[k] ? work[k] : std::array<Ser, 4>{};
        if (not started[k]) { for (auto& v : child) { v[0] = 1; } }
        for (auto i = 0; i < 4; ++i) {
          auto y = Ser{};
          for (auto b = 0; b < 4; ++b) { for (auto n = 0; n <= order; ++n) { y[n] += w[i][b] * child[b][n]; } }
          auto z = mul(g[i], y);
          for (auto a = 0; a < 4; ++a) { for (auto n = 1; n <= order; ++n) { x[a][n] += u[a][i] * z[n]; } }
        }
        for (auto a = 0; a < 4; ++a) { for (auto n = 0; n <= order; ++n) { x[a][n] += child[a][n]; } }
      } else {
        for (auto a = 0; a < 4; ++a) {
          x[a][0] = a == s[k] ? 1 : 0;
          for (auto i = 0; i < 4; ++i) {
            auto c = u[a][i] * w[i][s[k]];
            for (auto n = 1; n <= order; ++n) { x[a][n] += c * g[i][n]; }
          }
        }
      }
      return x;
    };
    auto absorb = [&](int h, const std::array<Ser, 4>& x) {
      for (auto a = 0; a < 4; ++a) { work[h][a] = started[h] ? mul(work[h][a], x[a]) : x[a]; }
      started[h] = true;
    };
    // The tips of expanded roots, once per frame
    if (not hg.partial_ready) {
      for (auto k = 11; k >= 6; --k) {
        if (parent[k] < 0 || s[k] == k_absent) { continue; }
        absorb(parent[k], branch(k, len(k)));
      }
      for (auto k = 3; k <= 5; ++k) { hg.partial[k] = work[k]; hg.partial_started[k] = started[k]; }
      hg.partial_ready = true;
    } else {
      for (auto k = 3; k <= 5; ++k) { work[k] = hg.partial[k]; started[k] = hg.partial_started[k]; }
    }
    for (auto k = 5; k >= 1; --k) {
      auto h = parent[k];
      if (h < 0 || s[k] == k_absent) { continue; }
      if (k >= 3 && h == 1) {
        if (not hg.to_u[k]) { hg.to_u[k] = branch(k, age[1] - age[k]); }
        absorb(h, *hg.to_u[k]);
      } else {
        absorb(h, branch(k, len(k)));
      }
    }
    const auto& w0 = work[0][base];
    need(s[0] == base && started[0] && std::abs(w0[0] - 1) < 1e-15, "series of a constant group");
    return lr::log_series(Series(w0.begin(), w0.end()));
  }
  // Sum over the columns of one group of log Z_l, each column with its own multiplier.
  auto hetero_log_z(int p, const Bases& fixed, const Sites& sites) const -> Real {
    if (masks(fixed)[1] == k_absent) { return 0; }
    auto n = sites.n();
    auto total = Real{0};
    auto f_one = [&](double v) { return std::log(prune_with(column_matrices(p, v), fixed)); };
    auto base = constant_base(fixed);
    if (f.pool_rates) {
      auto mean = 0.0;
      for (std::size_t j = 0; j < n; ++j) { mean += model.nu_of(sites.at(j)); }
      mean /= static_cast<double>(n);
      for (std::size_t j = 0; j < n; ++j) { total += f_one(mean); }
      return total;
    }
    if (base < 0) {
      auto& hg = f.hetero[{p, fixed}];
      if (hg.columns.empty()) {
        auto add = [&](double v) { fill_fixed(p, v, hg.columns.emplace_back(v, std::array<Matrix, 12>{}).second); };
        for (auto id : sites.explicit_ids) { add(model.nu_of(id)); }
        for (const auto& run : sites.runs) { for (std::size_t j = 0; j < run.n(); ++j) { add(model.nu_of(run.at(j))); } }
      }
      for (const auto& [v, mats] : hg.columns) { total += std::log(prune_column(p, v, mats, fixed)); }
      return total;
    }
    constexpr auto order = lr::k_series_order;
    auto& hg = f.hetero[{p, fixed}];
    if (not hg.ready) { prepare_hetero(hg, sites); }
    auto d = log_z_series(p, fixed, base);
    auto rate = 0.0;
    for (auto i = 0; i < 4; ++i) { rate = std::max(rate, -model.q[p][i][i]); }
    auto span = 0.0;
    const auto s = masks(fixed);
    for (auto k = 1; k < 12; ++k) { if (parent[k] >= 0 && s[k] != k_absent) { span = std::max(span, age[0] - age[k]); } }
    auto bound_ok = [&](double nu_b, const Series& sums) {
      if (not (nu_b * rate * span < 0.25)) { return false; }
      auto tail_bound = 0.L;
      for (auto k = order - 2; k <= order; ++k) {
        tail_bound = std::max(tail_bound, std::abs(d[k]) * std::pow(static_cast<Real>(nu_b), k) * sums[0]);
      }
      return tail_bound < 1e-13L;
    };
    // Every column of the group at once
    if (bound_ok(hg.nu_top, hg.sums)) {
      for (auto k = 1; k <= order; ++k) { total += d[k] * hg.sums[k]; }
      return total;
    }
    // Otherwise the columns up to the highest convergent level by the series, the others one by one
    auto accepted_level = -1;
    for (auto lvl = lr::k_levels - 1; lvl >= 0; --lvl) {
      auto nu_b = lr::level_nu(lvl);
      if (not (nu_b * rate * span < 0.25)) { continue; }
      if (bound_ok(nu_b, hg.level_sums[lvl])) { accepted_level = lvl; break; }
    }
    if (accepted_level < 0) {
      for (std::size_t j = 0; j < n; ++j) { total += f_one(model.nu_of(sites.at(j))); }
      return total;
    }
    for (auto k = 1; k <= order; ++k) { total += d[k] * hg.level_sums[accepted_level][k]; }
    for (auto lvl = accepted_level + 1; lvl <= lr::k_levels; ++lvl) {
      for (auto [v, sign] : hg.own_above[lvl]) { total += sign * f_one(v); }
      for (const auto* tl : hg.levels) { for (auto v : tl->columns(lvl)) { total += f_one(v); } }
    }
    return total;
  }
  // The power sums of a group whose present states are all one base: of all its multipliers, and per level
  auto prepare_hetero(Hetero_group& hg, const Sites& sites) const -> void {
    constexpr auto order = lr::k_series_order;
    auto add = [](Series& sums, double v, Real sign) {
      auto pw = 1.L;
      for (auto k = 0; k <= order; ++k) { sums[k] += sign * pw; pw *= v; }
    };
    hg.sums.assign(order + 1, 0.L);
    hg.nu_top = 0.0;
    for (auto id : sites.explicit_ids) {
      auto v = model.nu_of(id);
      hg.nu_top = std::max(hg.nu_top, v);
      add(hg.sums, v, 1.L);
    }
    auto run_index = std::vector<int>{};
    for (const auto& run : sites.runs) {
      auto ri = f.w.run_of(static_cast<int>(run.start));
      run_index.push_back(ri);
      const auto& power = model.tail_stats->power.at(ri);
      for (auto k = 0; k <= order; ++k) { hg.sums[k] += power[k]; }
      hg.nu_top = std::max(hg.nu_top, model.tail_stats->nu_max.at(ri));
      for (std::size_t h = 0; h < run.holes.size(); ++h) { add(hg.sums, model.nu_of(run.start + run.holes[h] + h), -1.L); }
    }
    auto own = std::vector<Series>(lr::k_levels + 1, Series(order + 1, 0.L));
    hg.own_above.assign(lr::k_levels + 1, {});
    auto put_own = [&](double v, Real sign) {
      auto lvl = lr::level_of(v);
      hg.own_above[lvl].emplace_back(v, sign);
      add(own[lvl], v, sign);
    };
    for (auto id : sites.explicit_ids) { put_own(model.nu_of(id), 1.L); }
    for (const auto& run : sites.runs) {
      for (std::size_t h = 0; h < run.holes.size(); ++h) { put_own(model.nu_of(run.start + run.holes[h] + h), -1.L); }
    }
    hg.levels.clear();
    for (auto ri : run_index) { hg.levels.push_back(&model.tail_stats->levels(ri, *model.nu)); }
    for (auto lvl = 1; lvl <= lr::k_levels; ++lvl) {
      for (auto k = 0; k <= order; ++k) { own[lvl][k] += own[lvl - 1][k]; }
    }
    hg.level_sums.assign(lr::k_levels, Series(order + 1, 0.L));
    for (auto lvl = 0; lvl < lr::k_levels; ++lvl) {
      for (auto k = 0; k <= order; ++k) {
        hg.level_sums[lvl][k] = own[lvl][k];
        for (const auto* tl : hg.levels) { hg.level_sums[lvl][k] += tl->power.at(lvl)[k]; }
      }
    }
    hg.ready = true;
  }
  auto log_z() const -> Real {
    auto a = Real{0};
    for (const auto& [key, g] : f.groups) {
      if (g.n() == 0) { continue; }
      if (model.nu) {
        a += hetero_log_z(key.first, key.second, g);
      } else {
        a += static_cast<Real>(g.n()) * std::log(prune(key.first, key.second));
      }
    }
    return a;
  }
  auto weight() const -> Real { return log_z() + f.sky.prior(-age[2]); }
};

struct Segment {
  int r;
  double a, b;
  Real mass;
};
struct Time_proposal {
  std::vector<Segment> seg;
  Time_proposal(const Frame& f, const Model& m, const Config& cfg) {
    need(cfg.bins > 0 && cfg.eps > 0 && cfg.eps <= 1, "time proposal settings");
    auto z = -std::numeric_limits<Real>::infinity();
    for (auto r = 0; r < 3; ++r) {
      auto v = f.split(r, cfg.bins);
      for (std::size_t j = 1; j < v.size(); ++j) {
        auto a = v[j - 1], c = v[j];
        auto logm = Eval{f, m, r, std::midpoint(a, c)}.weight() + std::log(static_cast<Real>(c - a));
        z = lse(z, logm);
        seg.push_back({r, a, c, logm});
      }
    }
    auto sum = Real{0};
    for (auto& s : seg) {
      s.mass = (1 - cfg.eps) * std::exp(s.mass - z) + cfg.eps * (s.b - s.a) / (3 * (f.age[1] - f.lo(s.r)));
      sum += s.mass;
    }
    for (auto& s : seg) { s.mass /= sum; }
  }
  auto logq(int r, double t) const -> Real {
    for (const auto& s : seg) {
      if (r == s.r && s.a <= t && t < s.b) { return std::log(s.mass / (s.b - s.a)); }
    }
    need(false, "time outside the proposal support");
    return 0;
  }
  auto draw(Engine& rng) const -> std::pair<int, double> {
    auto u = static_cast<Real>(lr::u01(rng));
    for (const auto& s : seg) {
      if (u < s.mass) {
        auto t = s.a + (s.b - s.a) * lr::u01(rng);
        need(s.a < t && t < s.b, "floating-point endpoint in the time draw");
        return {s.r, t};
      }
      u -= s.mass;
    }
    need(false, "proposal mass rounding");
    return {};
  }
};

// ---------------------------------------------------------------------------------------------------------------
// Conditional paths of the block branches given the exterior.
struct Assignment {
  Bases s;
  Real w;
};
inline auto assignments_with(const Eval& e, const Edge_matrices& tm, Bases s) -> std::vector<Assignment> {
  s = e.masks(s);
  auto z = std::vector<Assignment>{};
  auto rec = [&](auto&& self, int k, Real w) -> void {
    if (k == 12) { z.push_back({s, w}); return; }
    auto h = e.parent[k];
    if (h < 0 || s[k] == k_absent) { self(self, k + 1, w); return; }
    need(s[h] < 4, "missing parent state");
    if (s[k] != k_hidden) { self(self, k + 1, w * tm[k][s[h]][s[k]]); return; }
    for (auto b = 0; b < 4; ++b) {
      s[k] = b;
      self(self, k + 1, w * tm[k][s[h]][b]);
    }
    s[k] = k_hidden;
  };
  rec(rec, 1, 1);
  std::sort(z.begin(), z.end(), [](const auto& a, const auto& b) { return a.w < b.w; });
  return z;
}
inline auto assignments(const Eval& e, int p, Bases s) -> std::vector<Assignment> {
  return assignments_with(e, e.T[p], s);
}

// Sparse Fisher-Yates: rank i corresponds to the i-th unassigned physical column.
struct Pool {
  std::size_t left;
  std::map<std::size_t, std::size_t> swap;
  auto at(std::size_t i) const -> std::size_t {
    auto j = swap.find(i);
    return j == swap.end() ? i : j->second;
  }
  auto pop(Engine& rng) -> std::size_t {
    auto i = std::uniform_int_distribution<std::size_t>(0, left - 1)(rng);
    auto old = at(i), last = at(--left);
    if (i != left) { swap[i] = last; }
    swap.erase(left);
    return old;
  }
};

struct History {
  std::array<lr_ctmc::Sparse, 12> path;  // keyed by physical column
  Real raw = 0, conditional = 0, log_z = 0;
  std::size_t n_events = 0;
};

// Histories of one group of columns with their own multipliers (see the header comment).
inline auto sample_hetero_group(const Eval& e, const Model& m, int p, const Bases& fixed, const Sites& sites,
                                Engine& rng, bool score, History& out) -> void {
  const auto n = sites.n();
  const auto& q = m.q[p];
  const auto s = e.masks(fixed);
  auto present = false;
  for (auto k = 1; k < 12; ++k) { present = present || (e.parent[k] >= 0 && s[k] != k_absent); }
  if (not present) { return; }
  auto put = [&](int k, std::size_t col, lr_ctmc::Path path) {
    out.n_events += path.size();
    need(out.path[k].emplace(col, std::move(path)).second, "duplicate path");
  };
  // Paths of one column for an assignment of the hidden states
  auto column_paths = [&](std::size_t col, const lr_ctmc::Matrix& qn, const Bases& a) {
    for (auto k = 1; k < 12; ++k) {
      auto h = e.parent[k];
      if (h < 0 || a[k] == k_absent) { continue; }
      for (auto& [j, v] : lr_ctmc::sample(qn, e.len(k), a[h], a[k], 1, rng)) { put(k, col, std::move(v)); }
    }
  };
  auto draw_assignment = [&](const std::vector<Assignment>& options, Real total) -> const Assignment& {
    auto u = static_cast<Real>(lr::u01(rng)) * total;
    for (const auto& item : options) {
      u -= item.w;
      if (u < 0) { return item; }
    }
    return options.back();
  };
  auto chosen = std::map<std::size_t, Bases>{};  // per rank j, the assignment of columns not all `base`
  auto base = e.constant_base(fixed);
  if (base < 0) {
    for (std::size_t j = 0; j < n; ++j) {
      auto col = sites.at(j);
      auto nu = m.nu_of(col);
      auto options = assignments_with(e, e.column_matrices(p, nu), fixed);
      auto total = Real{0};
      for (const auto& v : options) { total += v.w; }
      const auto& a = draw_assignment(options, total);
      chosen.emplace(j, a.s);
      column_paths(col, lr::scaled(q, nu), a.s);
    }
  } else {
    auto nu_max = 0.0;
    for (auto id : sites.explicit_ids) { nu_max = std::max(nu_max, m.nu_of(id)); }
    for (const auto& run : sites.runs) {
      nu_max = std::max(nu_max, m.tail_stats->nu_max.at(e.f.w.run_of(static_cast<int>(run.start))));
    }
    auto qmax = lr::scaled(q, nu_max);
    auto all_base = s;
    auto hidden = false;
    for (auto k = 0; k < 12; ++k) {
      if (all_base[k] == k_hidden) { all_base[k] = base; hidden = true; }
    }
    // (i) Columns whose hidden states are not all `base`: 1 - prod P_cc / Z <= sum over branches of 1 - P_cc,
    // at the largest multiplier (P_cc decreases with the multiplier of a reversible generator)
    if (hidden) {
      auto bound = 0.L;
      for (auto k = 1; k < 12; ++k) {
        if (e.parent[k] < 0 || s[k] == k_absent) { continue; }
        auto tm = lr_ctmc::transition(qmax, e.len(k));
        for (auto b = 0; b < 4; ++b) { if (b != base) { bound += tm[base][b]; } }
      }
      auto b1 = std::min(1.0, static_cast<double>(bound * (1 + 1e-9L)));
      lr::thin(n, b1, rng, [&](std::size_t j) {
        auto options = assignments_with(e, e.column_matrices(p, m.nu_of(sites.at(j))), fixed);
        auto total = Real{0}, rest = Real{0};
        for (const auto& v : options) {
          total += v.w;
          if (v.s != all_base) { rest += v.w; }
        }
        need(rest / total <= b1, "thinning bound of the hidden states");
        auto u = static_cast<Real>(lr::u01(rng)) * static_cast<Real>(b1) * total;
        if (not (u < rest)) { return; }
        for (const auto& v : options) {
          if (v.s == all_base) { continue; }
          u -= v.w;
          if (u < 0) { chosen.emplace(j, v.s); return; }
        }
        for (auto it = options.rbegin(); it != options.rend(); ++it) {
          if (it->s != all_base) { chosen.emplace(j, it->s); return; }
        }
      });
      for (const auto& [j, a] : chosen) { column_paths(sites.at(j), lr::scaled(q, m.nu_of(sites.at(j))), a); }
    }
    // (ii) Bridges base -> base of the other columns (the probability of a jump increases with the multiplier)
    for (auto k = 1; k < 12; ++k) {
      if (e.parent[k] < 0 || s[k] == k_absent) { continue; }
      auto len = e.len(k);
      auto bound = std::min(1.0, static_cast<double>(lr::nonempty_bridge(qmax, len, base) * (1 + 1e-9L)));
      lr::thin(n, bound, rng, [&](std::size_t j) {
        if (chosen.contains(j)) { return; }
        auto col = sites.at(j);
        auto law = lr_ctmc::detail::Law{lr::scaled(q, m.nu_of(col)), len, base, base};
        auto pj = -std::expm1(law.logempty);
        need(pj <= bound, "thinning bound of a bridge");
        if (static_cast<Real>(lr::u01(rng)) * static_cast<Real>(bound) < pj) { put(k, col, law.draw(len, rng)); }
      });
    }
    if (score) {
      for (std::size_t j = 0; j < n; ++j) { chosen.emplace(j, all_base); }  // keeps the drawn ones
    }
  }
  if (not score) { return; }
  // Path densities and the conditional density of every column
  for (std::size_t j = 0; j < n; ++j) {
    auto col = sites.at(j);
    auto nu = m.nu_of(col);
    auto qn = lr::scaled(q, nu);
    auto options = assignments_with(e, e.column_matrices(p, nu), fixed);
    auto total = Real{0}, mine = Real{-1};
    const auto& a = chosen.at(j);
    for (const auto& v : options) {
      total += v.w;
      if (v.s == a) { mine = v.w; }
    }
    need(mine > 0, "drawn assignment of the hidden states");
    out.log_z += std::log(total);
    out.conditional += std::log(mine / total);
    for (auto k = 1; k < 12; ++k) {
      auto h = e.parent[k];
      if (h < 0 || a[k] == k_absent) { continue; }
      auto one = lr_ctmc::Sparse{};
      if (auto it = out.path[k].find(col); it != out.path[k].end()) { one.emplace(0, it->second); }
      auto d = lr_ctmc::score(qn, e.len(k), a[h], a[k], 1, one);
      out.raw += d.raw;
      out.conditional += d.conditional;
    }
  }
}

// With `score`, also accumulate the path densities, so that raw - conditional = log Z can be checked.
inline auto sample_history(const Eval& e, const Model& m, Engine& rng, bool score) -> History {
  auto out = History{};
  for (const auto& [key, sites] : e.f.groups) {
    if (sites.n() == 0) { continue; }
    if (m.nu) {
      sample_hetero_group(e, m, key.first, key.second, sites, rng, score, out);
      continue;
    }
    const auto p = key.first;
    const auto& q = m.q[p];
    auto options = assignments(e, p, key.second);
    auto total = Real{0};
    for (const auto& v : options) { total += v.w; }
    auto norm = e.prune(p, key.second);
    need(std::abs(total / norm - 1) < 2.e-12L, "enumeration and pruning disagree");
    out.log_z += static_cast<Real>(sites.n()) * std::log(norm);
    auto pool = Pool{sites.n(), {}};
    auto rem = total;
    for (std::size_t i = 0; i < options.size() && pool.left; ++i) {
      const auto& item = options[i];
      const auto& a = item.s;
      auto main = i + 1 == options.size();
      need(item.w > 0 && rem > 0, "hidden state probability");
      auto n = main ? pool.left
                    : std::binomial_distribution<std::size_t>(pool.left, static_cast<double>(item.w / rem))(rng);
      rem -= item.w;
      if (n == 0) { continue; }
      if (score) { out.conditional += static_cast<Real>(n) * std::log(item.w / total); }
      auto subset = std::vector<std::size_t>{};
      if (not main) {
        for (std::size_t h = 0; h < n; ++h) { subset.push_back(sites.at(pool.pop(rng))); }
      }
      for (auto k = 1; k < 12; ++k) {
        auto h = e.parent[k];
        if (h < 0 || a[k] == k_absent) { continue; }
        auto len = e.age[h] - e.age[k];
        auto paths = lr_ctmc::sample(q, len, a[h], a[k], n, rng);
        if (score) {
          auto d = lr_ctmc::score(q, len, a[h], a[k], n, paths);
          out.raw += d.raw;
          out.conditional += d.conditional;
        }
        for (auto& [j, v] : paths) {
          auto col = main ? sites.at(pool.at(j)) : subset.at(j);
          out.n_events += v.size();
          need(out.path[k].emplace(col, std::move(v)).second, "duplicate path");
        }
      }
      if (main) { pool.left = 0; }
    }
    need(pool.left == 0, "unassigned column");
  }
  return out;
}

// Topology and time of the proposed state, without histories (enough to bind calibrations).
inline auto rewire(const Phylo_tree& t, const Mapping& mp, int new_r, double new_age) -> Phylo_tree {
  auto c = t;
  const auto j = mp.node[2], u = mp.node[1];
  const auto no = mp.node[outer(new_r)];
  if (no != mp.outside) {
    auto& jn = c.at(j);
    auto& un = c.at(u);
    auto js = jn.left_child() == no ? 0 : 1;
    need(jn.children[js] == no, "new outside root is not a child of J");
    auto us = un.left_child() == j ? 1 : 0;
    need(un.children[us] == mp.outside, "outside root is not a child of U");
    jn.children[js] = mp.outside;
    un.children[us] = no;
    c.at(no).parent = u;
    c.at(mp.outside).parent = j;
  }
  c.at(j).t = -new_age;
  return c;
}

// Write the block branches of the rewired tree `c` from the sampled histories.
inline auto write_block(const Frame& f, const Eval& e, const History& h, Phylo_tree& c) -> void {
  const auto& ids = f.map.node;
  const auto V = f.w.V;
  auto masks = std::vector<Bases>(V);
  for (auto l = 0; l < V; ++l) { masks[l] = e.masks(f.exterior(f.site(l))); }
  auto values = std::array<Row, 12>{};
  values[0] = *f.row[0];
  for (auto k = 1; k < 12; ++k) {
    auto p = e.parent[k];
    if (p < 0) { continue; }
    auto& v = c.at(ids[k]);
    need(v.parent == ids[p], "block edge mapping");
    auto& row = values[k];
    row = values[p];
    v.mutations.clear();
    auto& missing = v.missations;
    missing.from_states.clear();
    missing.intervals.clear();
    for (auto l = 0; l < V;) {
      if (masks[l][k] != k_absent) {
        need(row[l] < 4, "child present below a missing state");
        ++l;
      } else if (row[l] == k_absent) {
        ++l;
      } else {
        auto lo = l;
        while (l < V && masks[l][k] == k_absent && row[l] != k_absent) {
          if (row[l] != f.w.ref[l]) { missing.from_states.emplace(l, real_seq_letter_from_index(row[l])); }
          row[l++] = k_absent;
        }
        missing.intervals.insert({lo, l});
      }
    }
    auto t0 = c.at(v.parent).t;
    for (const auto& [col, path] : h.path[k]) {
      auto site = static_cast<int>(col);
      need(site >= 0 && site < c.num_sites(), "column outside the alignment");
      auto last = t0;
      for (const auto& m : path) {
        auto time = t0 + m.time;
        need(time > last && time < v.t, "rounded jump time");
        if (site < V) {
          need(row[site] == m.from, "generated path discontinuity");
          row[site] = static_cast<std::uint8_t>(m.to);
        }
        v.mutations.push_back({real_seq_letter_from_index(m.from), site, real_seq_letter_from_index(m.to), time});
        last = time;
      }
    }
    sort_mutations(v.mutations);
  }
}

// ---------------------------------------------------------------------------------------------------------------
struct Proposal {
  Pick pick;
  int stop = k_no_edge;
  int r_old = -1, r_new = -1, mask = 0;
  double age_old = 0, age_new = 0;
  double p_fwd = 0, p_rev = 0;
  Real w_old = 0, w_new = 0, q_old = 0, q_new = 0, log_alpha = 0, log_u = 0;
  bool accepted = false;
  Mapping map;
  std::optional<Phylo_tree> candidate;  // with histories, only when accepted (or when `always_write`)
  std::vector<int> anchors;
  History history;
};

struct Options {
  bool always_write = false;  // write the candidate even when rejected (tests)
  bool score = false;         // accumulate path densities in `history` (tests)
  std::optional<int> fixed_j;  // tests: skip the selection draw
};

inline auto check_model(const Phylo_tree& t, const Model& m) -> void {
  need(not m.q.empty(), "generators");
  if (m.partition_for_site) {
    need(std::ssize(*m.partition_for_site) == t.num_sites(), "partition map size");
    for (auto p : *m.partition_for_site) { need(p >= 0 && p < std::ssize(m.q), "partition index"); }
  } else {
    need(m.q.size() == 1, "one generator without a partition map");
  }
  need(m.pop != nullptr, "population model");
  if (m.nu) {
    need(std::ssize(*m.nu) == t.num_sites(), "rate multipliers");
    need(m.tail_stats && m.tail_stats->nu_max.size() == 4 * m.tail.size(), "grouped-column rate statistics");
  }
}

template <typename Faults = No_faults>
auto propose(const Phylo_tree& t, const Model& m, const Config& cfg, Streams& rng, const Options& opt = {},
             const Faults& faults = {}) -> Proposal {
  check_model(t, m);
  auto d = Proposal{};
  auto sel = Selection{t, m.anchors, cfg.rho};
  if (opt.fixed_j) {
    d.pick = {Route::uniform_edge, -1, *opt.fixed_j, sel.status(t, *opt.fixed_j)};
  } else {
    d.pick = sel.draw(t, rng.choice);
  }
  d.stop = d.pick.stop;
  if (d.stop != k_none) { return d; }
  d.map = map_block(t, sel, d.pick.j);
  d.r_old = d.map.r;
  d.mask = d.map.mask;
  d.p_fwd = d.map.probability;
  auto f = Frame{t, m, d.map};
  f.pool_rates = faults.pool_rates;
  d.age_old = f.age[2];
  auto q = Time_proposal{f, m, cfg};
  auto [r, a] = q.draw(rng.choice);
  d.r_new = r;
  d.age_new = a;
  auto c = rewire(t, d.map, r, a);
  // Reverse selection and mapping on the proposed tree
  auto back_sel = Selection{c, m.anchors, cfg.rho};
  auto back = map_block(c, back_sel, d.pick.j);
  need(back.r == r && back.node == d.map.node && back.mask == d.map.mask, "reverse block mapping");
  d.p_rev = back.probability;
  // Calibration nodes must not change (they then keep their times: only J's time changes and J is not one)
  if (m.calibrations && m.calibrations->size() > 0) {
    try {
      d.anchors = bind_calibrations_ignoring_times(*m.calibrations, c);
    } catch (const Calibration_error&) {
      d.anchors.clear();
    }
    auto same = d.anchors == m.anchors;
    for (auto x : d.anchors) { same = same && x != d.pick.j; }
    if (not same) { d.stop = k_calibration; return d; }
  }
  auto e_new = Eval{f, m, r, a};
  auto e_old = Eval{f, m, d.r_old, d.age_old};
  d.w_new = e_new.weight();
  d.w_old = e_old.weight();
  if (faults.omit_prior) {
    d.w_new = e_new.log_z();
    d.w_old = e_old.log_z();
  }
  d.q_old = q.logq(d.r_old, d.age_old);
  d.q_new = q.logq(r, a);
  auto selection = std::log(static_cast<Real>(d.p_rev)) - std::log(static_cast<Real>(d.p_fwd));
  if (faults.drop_reverse_selection) { selection = -std::log(static_cast<Real>(d.p_fwd)); }
  d.log_alpha = d.w_new - d.w_old + d.q_old - d.q_new + selection;
  d.log_u = std::log1p(-lr::u01(rng.accept));
  need(std::isfinite(d.log_alpha) && std::isfinite(d.log_u), "invalid acceptance ratio");
  d.accepted = d.log_u < std::min(Real{0}, d.log_alpha);
  if (d.accepted || opt.always_write) {
    d.history = sample_history(e_new, m, rng.paths, opt.score);
    write_block(f, e_new, d.history, c);
    d.candidate = std::move(c);
  }
  return d;
}

}  // namespace delphy::lblock

#endif  // DELPHY_LOCAL_BLOCK_UPDATE_H_
