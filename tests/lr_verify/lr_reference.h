#ifndef DELPHY_TESTS_LR_REFERENCE_H_
#define DELPHY_TESTS_LR_REFERENCE_H_

// Independent reference for the long-range regraft of `core/long_range_regraft.h` on small trees.
//
// Joint generative instances (genealogy from a coalescent under one of four population curves, explicit CTMC paths
// per column with partition rates and per-column rate multipliers, missing data, grouped constant columns per
// partition block and base, an optional MRCA calibration) and reference computations that do not call the code under
// test: a Taylor matrix exponential, explicit node sequences, explicit path densities, closed-form intensity integrals
// of each population curve, and a separate implementation of the proposal rule.  Test code only.

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "long_range_regraft.h"
#include "pop_model.h"

namespace delphy::lrref {

using lr::Matrix;
using LD = long double;
using M4 = std::array<std::array<LD, 4>, 4>;
inline constexpr LD k_ninf = -std::numeric_limits<LD>::infinity();

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};
[[noreturn]] inline auto fail(const std::string& why) -> void { throw Failure{why}; }

// Scaling and squaring of a 30-term Taylor series in long double.
inline auto expm_ref(const Matrix& q, double f, double t) -> M4 {
  auto norm = 0.0L;
  for (auto i = 0; i < 4; ++i) { norm = std::max(norm, std::abs(static_cast<LD>(q[i][i]) * f * t)); }
  auto s = 0;
  while (norm > 0.05L) { norm /= 2; ++s; }
  auto a = M4{};
  for (auto i = 0; i < 4; ++i) {
    for (auto j = 0; j < 4; ++j) { a[i][j] = static_cast<LD>(q[i][j]) * f * t / std::ldexp(1.0L, s); }
  }
  auto sum = M4{}, term = M4{};
  for (auto i = 0; i < 4; ++i) { sum[i][i] = term[i][i] = 1; }
  for (auto n = 1; n <= 30; ++n) {
    auto next = M4{};
    for (auto i = 0; i < 4; ++i) {
      for (auto k = 0; k < 4; ++k) { for (auto j = 0; j < 4; ++j) { next[i][j] += term[i][k] * a[k][j] / n; } }
    }
    term = next;
    for (auto i = 0; i < 4; ++i) { for (auto j = 0; j < 4; ++j) { sum[i][j] += term[i][j]; } }
  }
  for (auto k = 0; k < s; ++k) {
    auto next = M4{};
    for (auto i = 0; i < 4; ++i) {
      for (auto m = 0; m < 4; ++m) { for (auto j = 0; j < 4; ++j) { next[i][j] += sum[i][m] * sum[m][j]; } }
    }
    sum = next;
  }
  return sum;
}

// ---------------------------------------------------------------------------------------------------------------
enum class Pop_kind { staircase, log_linear, exponential, constant };
inline auto pop_name(Pop_kind k) -> std::string {
  switch (k) {
    case Pop_kind::staircase: return "staircase";
    case Pop_kind::log_linear: return "loglinear";
    case Pop_kind::exponential: return "exponential";
    case Pop_kind::constant: return "constant";
  }
  return "?";
}

struct Scenario {
  std::string name;
  int tips = 5;
  int columns = 12;                // explicit columns
  int tail_columns = 0;            // candidate grouped constant columns per partition
  double rate = 1.0;               // expected substitutions per column per unit of time scale
  double scale = 1.0;              // time unit (days)
  bool hetero = false;             // tip dates
  int knots = 2;                   // Skygrid knots
  double missing = 0.0;            // per tip-column probability
  double pure_missing = 0.0;       // probability that a column is missing at every tip but one
  bool calibration = false;
  // Further calibrations (remapping of calibration targets); kinds: 'u' uniform, 'n' normal, 'l' lognormal.  Ages
  // are in units of `scale` (converted to years), and an empty `taxa` means every tip.
  struct Cal {
    std::vector<std::string> taxa;
    bool mono = true;
    char kind = 'n';
    double centre = 1.0, spread = 0.5;  // normal: mean, sd; lognormal: median, sigma (dimensionless)
    double youngest = 0.0, oldest = 1e9;  // hard bounds of the age
  };
  std::vector<Cal> cals{};
  lr::Config cfg{};
  double pop = 1.0;                // population size in time units
  Pop_kind pop_kind = Pop_kind::staircase;
  int partitions = 1;
  double gamma_alpha = 0.0;        // 0: no per-column multipliers (all 1, `Model::nu` null)
  bool partition_matrices = false;  // pass `partition_q` even with one partition
  double tail_nu_scale = 0.05;     // multipliers of the grouped-column candidates are drawn this much smaller
  double sim_pop_factor = 1.0;     // genealogies drawn with the population sizes times this (model unchanged)
};

struct Instance {
  Matrix q{};  // normalised base generator
  std::array<double, 4> pi{};
  std::vector<double> part_rate;  // relative rate of each partition
  Pop_kind kind = Pop_kind::staircase;
  std::vector<double> knots, gamma;  // Skygrid
  double n0 = 1, growth = 0, floor = 0;
  std::shared_ptr<Pop_model> pop;
  Calibration_set cal;
  std::vector<std::string> cal_taxa;
  double cal_lo = 0, cal_hi = 0;  // allowed MRCA times
  std::vector<Scenario::Cal> cals;  // in units of years (copied from the scenario, scaled)
  std::vector<std::string> tips;    // every tip name (calibrations on all tips)
  // Per original column (simulation order) and, after a draw, per tree column
  std::vector<int> part0;
  std::vector<double> nu0;
  std::vector<int> part;
  std::vector<double> nu;
  auto gen(int p) const -> Matrix { return lr::scaled(q, part_rate.at(p)); }
  auto col_q(int l) const -> Matrix { return lr::scaled(gen(part.at(l)), nu.at(l)); }
};

// ---------------------------------------------------------------------------------------------------------------
// Population curves written independently of `pop_model.cpp`: log N(t) and the closed-form integral of 1/N.
inline auto ref_log_N(const Instance& in, double t) -> LD {
  switch (in.kind) {
    case Pop_kind::constant: return std::log(static_cast<LD>(in.n0));
    case Pop_kind::exponential: {
      auto v = std::log(static_cast<LD>(in.n0)) + static_cast<LD>(in.growth) * t;
      return in.floor > 0 ? std::max(v, std::log(static_cast<LD>(in.floor))) : v;
    }
    default: break;
  }
  const auto& x = in.knots;
  const auto& g = in.gamma;
  auto k = static_cast<std::size_t>(std::lower_bound(x.begin(), x.end(), t) - x.begin());
  if (k == 0) { return g.front(); }
  if (k >= x.size()) { return g.back(); }
  if (in.kind == Pop_kind::staircase) { return g[k]; }
  auto c = (static_cast<LD>(t) - x[k - 1]) / (static_cast<LD>(x[k]) - x[k - 1]);
  return (1 - c) * g[k - 1] + c * g[k];
}
// int_a^b exp(-(alpha + beta u)) du, stable for beta -> 0
inline auto exp_linear_integral(LD alpha, LD beta, LD a, LD b) -> LD {
  auto d = b - a;
  if (std::abs(beta * d) < 1e-6L) {
    auto x = -beta * d;
    return std::exp(-(alpha + beta * a)) * d * (1 + x / 2 + x * x / 6 + x * x * x / 24);
  }
  return std::exp(-(alpha + beta * a)) * (-std::expm1(-beta * d)) / beta;
}
inline auto ref_intensity(const Instance& in, double a, double b) -> LD {
  if (!(b > a)) { return 0; }
  auto bps = std::vector<double>{a, b};
  if (in.kind == Pop_kind::staircase || in.kind == Pop_kind::log_linear) {
    for (auto x : in.knots) { if (x > a && x < b) { bps.push_back(x); } }
  }
  if (in.kind == Pop_kind::exponential && in.floor > 0 && in.growth != 0) {
    auto tc = std::log(in.floor / in.n0) / in.growth;
    if (tc > a && tc < b) { bps.push_back(tc); }
  }
  std::ranges::sort(bps);
  auto out = 0.0L;
  for (std::size_t i = 1; i < bps.size(); ++i) {
    LD lo = bps[i - 1], hi = bps[i];
    auto mid = static_cast<double>(0.5L * (lo + hi));
    switch (in.kind) {
      case Pop_kind::constant: out += (hi - lo) / in.n0; break;
      case Pop_kind::exponential: {
        auto above = std::log(static_cast<LD>(in.n0)) + static_cast<LD>(in.growth) * mid;
        if (in.floor > 0 && above < std::log(static_cast<LD>(in.floor))) { out += (hi - lo) / in.floor; }
        else { out += exp_linear_integral(std::log(static_cast<LD>(in.n0)), in.growth, lo, hi); }
        break;
      }
      case Pop_kind::staircase: out += (hi - lo) * std::exp(-ref_log_N(in, mid)); break;
      case Pop_kind::log_linear: {
        const auto& x = in.knots;
        auto k = static_cast<std::size_t>(std::lower_bound(x.begin(), x.end(), mid) - x.begin());
        if (k == 0 || k >= x.size()) { out += (hi - lo) * std::exp(-ref_log_N(in, mid)); break; }
        auto beta = (static_cast<LD>(in.gamma[k]) - in.gamma[k - 1]) / (static_cast<LD>(x[k]) - x[k - 1]);
        auto alpha = in.gamma[k - 1] - beta * x[k - 1];
        out += exp_linear_integral(alpha, beta, lo, hi);
        break;
      }
    }
  }
  return out;
}

inline auto make_pop(Instance& in) -> void {
  switch (in.kind) {
    case Pop_kind::constant: in.pop = std::make_shared<Exp_pop_model>(0.0, in.n0, 0.0, 0.0); break;
    case Pop_kind::exponential: in.pop = std::make_shared<Exp_pop_model>(0.0, in.n0, in.growth, in.floor); break;
    case Pop_kind::staircase:
      in.pop = std::make_shared<Skygrid_pop_model>(in.knots, in.gamma, Skygrid_pop_model::Type::k_staircase);
      break;
    case Pop_kind::log_linear:
      in.pop = std::make_shared<Skygrid_pop_model>(in.knots, in.gamma, Skygrid_pop_model::Type::k_log_linear);
      break;
  }
}

inline auto random_instance(const Scenario& sc, lr::Engine& g) -> Instance {
  auto in = Instance{};
  auto u = [&] { return lr::u01(g); };
  auto ex = std::array<double, 6>{};
  for (auto& e : ex) { e = 0.3 + 2.0 * u(); }
  auto sum = 0.0;
  for (auto& p : in.pi) { p = 0.4 + u(); sum += p; }
  for (auto& p : in.pi) { p /= sum; }
  auto idx = 0;
  for (auto i = 0; i < 4; ++i) {
    for (auto j = i + 1; j < 4; ++j) { in.q[i][j] = ex[idx] * in.pi[j]; in.q[j][i] = ex[idx] * in.pi[i]; ++idx; }
  }
  auto total = 0.0;
  for (auto i = 0; i < 4; ++i) {
    auto r = 0.0;
    for (auto j = 0; j < 4; ++j) { if (j != i) { r += in.q[i][j]; } }
    in.q[i][i] = -r;
    total += in.pi[i] * r;
  }
  for (auto& row : in.q) { for (auto& v : row) { v *= sc.rate / total / sc.scale; } }
  for (auto p = 0; p < sc.partitions; ++p) { in.part_rate.push_back(p == 0 ? 1.0 : 0.3 + 3.0 * u()); }
  in.kind = sc.pop_kind;
  auto pieces = std::max(sc.knots, 2);
  for (auto k = 0; k < pieces; ++k) {
    in.knots.push_back(-sc.scale * (0.4 + 0.6 * (pieces - 1 - k)));
    in.gamma.push_back(std::log(sc.pop * sc.scale * (0.5 + u())));
  }
  in.n0 = sc.pop * sc.scale * (0.5 + u());
  in.growth = sc.pop_kind == Pop_kind::exponential ? (0.5 + u()) / sc.scale : 0.0;
  in.floor = sc.pop_kind == Pop_kind::exponential ? 0.3 * in.n0 : 0.0;
  make_pop(in);
  // Columns: explicit ones in random partitions, then `tail_columns` candidates per partition
  auto L0 = sc.columns + sc.partitions * sc.tail_columns;
  for (auto l = 0; l < L0; ++l) {
    in.part0.push_back(l < sc.columns ? static_cast<int>(u() * sc.partitions) : (l - sc.columns) / sc.tail_columns);
    if (sc.gamma_alpha > 0) {
      auto v = std::max(1e-6, std::gamma_distribution<double>{sc.gamma_alpha, 1 / sc.gamma_alpha}(g));
      in.nu0.push_back(l < sc.columns ? v : v * sc.tail_nu_scale);
    } else {
      in.nu0.push_back(1.0);
    }
  }
  return in;
}

// ---------------------------------------------------------------------------------------------------------------
struct Jump { double time; int from, to; };
struct Sim {
  int n = 0;
  std::vector<int> parent;
  std::vector<std::array<int, 2>> kids;
  std::vector<double> t;
  int root = -1;
  std::vector<std::vector<int>> state;              // node x column
  std::vector<std::vector<std::vector<Jump>>> path;  // node x column
  std::vector<std::vector<bool>> tip_missing;
};

inline auto simulate(const Scenario& sc, const Instance& model_in, lr::Engine& g) -> Sim {
  auto u = [&] { return lr::u01(g); };
  auto scaled_in = model_in;
  if (sc.sim_pop_factor != 1.0) {
    scaled_in.n0 *= sc.sim_pop_factor;
    scaled_in.floor *= sc.sim_pop_factor;
    for (auto& gm : scaled_in.gamma) { gm += std::log(sc.sim_pop_factor); }
    make_pop(scaled_in);
  }
  const auto& in = scaled_in;
  auto s = Sim{};
  auto n = sc.tips;
  s.n = n;
  s.parent.assign(2 * n - 1, -1);
  s.kids.assign(2 * n - 1, {-1, -1});
  s.t.assign(2 * n - 1, 0.0);
  for (auto i = 0; i < n; ++i) { s.t[i] = sc.hetero ? -sc.scale * 0.5 * u() * (i % 3 != 0) : 0.0; }
  auto order = std::vector<int>(n);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, [&](int a, int b) { return s.t[a] > s.t[b]; });
  auto active = std::vector<int>{};
  auto next_tip = 0;
  auto cur = s.t[order[0]];
  auto next_node = n;
  while (next_tip < n && s.t[order[next_tip]] >= cur) { active.push_back(order[next_tip++]); }
  while (next_node < 2 * n - 1) {
    // Time rescaling: solve sum C(k,2) int 1/N = E by bisection within each piece between tip entries.
    auto e = static_cast<LD>(-std::log(u()));
    for (;;) {
      auto k = static_cast<LD>(active.size());
      auto c2 = k * (k - 1) / 2;
      auto tip_bp = next_tip < n ? s.t[order[next_tip]] : -1e300;
      if (c2 > 0) {
        auto lo = tip_bp, hi = cur;
        auto avail = tip_bp > -1e299 ? c2 * ref_intensity(in, tip_bp, cur) : std::numeric_limits<LD>::infinity();
        if (e < avail) {
          if (tip_bp < -1e299) {  // no more tips: find a bracket
            auto span = sc.scale;
            while (c2 * ref_intensity(in, cur - span, cur) < e) { span *= 2; }
            lo = cur - span;
          }
          for (auto it = 0; it < 200; ++it) {
            auto mid = 0.5 * (lo + hi);
            if (c2 * ref_intensity(in, mid, cur) < e) { hi = mid; } else { lo = mid; }
          }
          cur = 0.5 * (lo + hi);
          break;
        }
        e -= avail;
      }
      cur = tip_bp;
      while (next_tip < n && s.t[order[next_tip]] >= cur) { active.push_back(order[next_tip++]); }
    }
    auto i = static_cast<int>(u() * active.size());
    auto a = active[i];
    active.erase(active.begin() + i);
    auto j = static_cast<int>(u() * active.size());
    auto b = active[j];
    active.erase(active.begin() + j);
    auto p = next_node++;
    s.t[p] = cur;
    s.kids[p] = {a, b};
    s.parent[a] = s.parent[b] = p;
    active.push_back(p);
    while (next_tip < n && s.t[order[next_tip]] >= cur) { active.push_back(order[next_tip++]); }
  }
  s.root = 2 * n - 2;
  auto L = static_cast<int>(in.part0.size());
  s.state.assign(2 * n - 1, std::vector<int>(L, 0));
  s.path.assign(2 * n - 1, std::vector<std::vector<Jump>>(L));
  for (auto l = 0; l < L; ++l) {
    auto x = u(), c = 0.0;
    auto st = 3;
    for (auto k = 0; k < 4; ++k) { c += in.pi[k]; if (x < c) { st = k; break; } }
    s.state[s.root][l] = st;
  }
  for (auto v = 2 * n - 3; v >= 0; --v) {
    auto p = s.parent[v];
    auto len = s.t[v] - s.t[p];
    for (auto l = 0; l < L; ++l) {
      auto q = lr::scaled(in.gen(in.part0[l]), in.nu0[l]);
      auto st = s.state[p][l];
      auto time = 0.0;
      for (;;) {
        auto r = -q[st][st];
        time += -std::log(u()) / r;
        if (time >= len) { break; }
        auto x = u() * r, c = 0.0;
        auto to = -1;
        for (auto k = 0; k < 4; ++k) { if (k == st) { continue; } c += q[st][k]; to = k; if (x < c) { break; } }
        s.path[v][l].push_back({time, st, to});
        st = to;
      }
      s.state[v][l] = st;
    }
  }
  s.tip_missing.assign(n, std::vector<bool>(L, false));
  for (auto l = 0; l < sc.columns; ++l) {
    if (u() < sc.pure_missing) {
      auto keep = static_cast<int>(u() * n);
      for (auto i = 0; i < n; ++i) { s.tip_missing[i][l] = i != keep; }
      continue;
    }
    for (auto i = 0; i < n; ++i) { s.tip_missing[i][l] = u() < sc.missing; }
  }
  return s;
}

inline auto absent_matrix(const Sim& s) -> std::vector<std::vector<bool>> {
  auto L = static_cast<int>(s.state[0].size());
  auto a = std::vector<std::vector<bool>>(2 * s.n - 1, std::vector<bool>(L, true));
  for (auto i = 0; i < s.n; ++i) { for (auto l = 0; l < L; ++l) { a[i][l] = s.tip_missing[i][l]; } }
  for (auto v = s.n; v < 2 * s.n - 1; ++v) {
    for (auto l = 0; l < L; ++l) { a[v][l] = a[s.kids[v][0]][l] && a[s.kids[v][1]][l]; }
  }
  return a;
}

// Accept the simulation only if the grouped columns are constant at the tips; order them by partition, then base.
inline auto to_tree(const Scenario& sc, Sim& s, Instance& in, lr::Tail& tail_out) -> std::optional<Phylo_tree> {
  auto n = s.n;
  auto L = static_cast<int>(s.state[0].size());
  auto order = std::vector<int>{};
  for (auto l = 0; l < sc.columns; ++l) { order.push_back(l); }
  tail_out.clear();
  if (sc.tail_columns > 0) {
    for (auto p = 0; p < sc.partitions; ++p) {
      auto by_base = std::array<std::vector<int>, 4>{};
      for (auto l = sc.columns + p * sc.tail_columns; l < sc.columns + (p + 1) * sc.tail_columns; ++l) {
        auto b = s.state[0][l];
        for (auto i = 1; i < n; ++i) { if (s.state[i][l] != b) { return std::nullopt; } }
        by_base[b].push_back(l);
      }
      auto& block = tail_out.emplace_back();
      for (auto c = 0; c < 4; ++c) { block[c] = by_base[c].size(); for (auto l : by_base[c]) { order.push_back(l); } }
    }
  }
  auto perm = [&](auto& rows) {
    for (auto& r : rows) { auto copy = r; for (auto j = 0; j < L; ++j) { r[j] = copy[order[j]]; } }
  };
  perm(s.state);
  perm(s.path);
  perm(s.tip_missing);
  in.part.assign(L, 0);
  in.nu.assign(L, 1.0);
  for (auto j = 0; j < L; ++j) { in.part[j] = in.part0[order[j]]; in.nu[j] = in.nu0[order[j]]; }
  auto absent = absent_matrix(s);
  auto t = Phylo_tree(2 * n - 1);
  t.root = s.root;
  t.ref_sequence.resize(L);
  for (auto l = 0; l < L; ++l) { t.ref_sequence[l] = real_seq_letter_from_index(s.state[s.root][l]); }
  for (auto v = 0; v < 2 * n - 1; ++v) {
    auto& node = t.at(v);
    node.name = (v < n ? "T" : "N") + std::to_string(v);
    node.t = s.t[v];
    if (v < n) { node.t_min = node.t_max = static_cast<float>(s.t[v]); }
    else { node.t_min = -std::numeric_limits<float>::max(); node.t_max = std::numeric_limits<float>::max(); }
    node.parent = v == s.root ? k_no_node : s.parent[v];
    if (v >= n) { node.children = Binary_child_indices{s.kids[v][0], s.kids[v][1]}; }
    auto parent_absent = [&](int l) { return v == s.root ? false : absent[s.parent[v]][l]; };
    for (auto l = 0; l < L;) {
      if (absent[v][l] && !parent_absent(l)) {
        auto lo = l;
        while (l < L && absent[v][l] && !parent_absent(l)) {
          auto up = v == s.root ? s.state[v][l] : s.state[s.parent[v]][l];
          if (real_seq_letter_from_index(up) != t.ref_sequence[l]) {
            node.missations.from_states.emplace(l, real_seq_letter_from_index(up));
          }
          ++l;
        }
        node.missations.intervals.insert({lo, l});
      } else {
        ++l;
      }
    }
    if (v != s.root) {
      for (auto l = 0; l < L; ++l) {
        if (absent[v][l]) { continue; }
        for (const auto& j : s.path[v][l]) {
          node.mutations.push_back({real_seq_letter_from_index(j.from), l, real_seq_letter_from_index(j.to),
                                    s.t[s.parent[v]] + j.time});
        }
      }
      sort_mutations(node.mutations);
    }
  }
  assert_phylo_tree_integrity(t, true);
  return t;
}

inline auto tip_index(const Phylo_tree& t, const std::string& name) -> int {
  for (auto v = 0; v < std::ssize(t); ++v) { if (t.at(v).name == name) { return v; } }
  fail("tip " + name);
}
inline auto is_clade(const Phylo_tree& t, const std::vector<std::string>& names) -> std::pair<bool, int> {
  auto nodes = std::vector<int>{};
  for (const auto& s : names) { nodes.push_back(tip_index(t, s)); }
  auto anc = [&](int v) { auto a = std::vector<int>{}; for (; v != k_no_node; v = t.at(v).parent) { a.push_back(v); } return a; };
  auto a0 = anc(nodes[0]);
  auto m = nodes[0];
  for (auto x : a0) {
    auto all = true;
    for (auto y : nodes) { auto ay = anc(y); all = all && std::ranges::find(ay, x) != ay.end(); }
    if (all) { m = x; break; }
  }
  auto count = 0;
  auto go = [&](auto&& self, int v) -> void { if (t.at(v).is_tip()) { ++count; } for (auto c : t.at(v).children) { self(self, c); } };
  go(go, m);
  return {count == std::ssize(names), m};
}

// Sum of the log calibration densities of `Instance::cals` in t, up to constants: targets found from the sample
// names, monophyly and hard bounds checked here; -inf for a state of zero density.  With `relative`, each term is
// taken relative to its maximum over ages (for the generative accept-reject).
inline auto ref_log_cals(const Phylo_tree& t, const Instance& in, bool relative = false) -> LD {
  auto out = 0.0L;
  for (const auto& c : in.cals) {
    auto [mono, m] = is_clade(t, c.taxa.empty() ? in.tips : c.taxa);
    if (c.mono && !mono) { return k_ninf; }
    auto age = -static_cast<LD>(t.at(m).t) / 365;
    if (!(age >= c.youngest && age <= c.oldest)) { return k_ninf; }
    if (c.kind == 'n') {
      auto z = (age - c.centre) / c.spread;
      out -= z * z / 2;
    } else if (c.kind == 'l') {
      auto g = [&](LD a) { auto z = (std::log(a) - std::log(static_cast<LD>(c.centre))) / c.spread; return -std::log(a) - z * z / 2; };
      out += g(age) - (relative ? g(c.centre * std::exp(-static_cast<LD>(c.spread) * c.spread)) : 0.0L);
    }
  }
  return out;
}

inline auto draw_state(const Scenario& sc, Instance& in, lr::Engine& g, lr::Tail& tail) -> Phylo_tree {
  for (auto tries = 0; tries < 2000000; ++tries) {
    auto sim = simulate(sc, in, g);
    auto t = to_tree(sc, sim, in, tail);
    if (!t) { continue; }
    if (!in.cal_taxa.empty()) {
      auto [ok, m] = is_clade(*t, in.cal_taxa);
      if (!ok || !(t->at(m).t >= in.cal_lo && t->at(m).t <= in.cal_hi)) { continue; }
    }
    if (!in.cals.empty()) {
      auto w = ref_log_cals(*t, in, true);
      if (!(w > k_ninf) || !(std::log(std::uniform_real_distribution<double>{0, 1}(g)) < w)) { continue; }
    }
    return *t;
  }
  fail("generative rejection rate");
}

inline auto setup_cals(const Scenario& sc, Instance& in) -> void;
inline auto setup_calibration(const Scenario& sc, Instance& in) -> void {
  if (!sc.cals.empty()) { setup_cals(sc, in); }
  if (!sc.calibration) { return; }
  in.cal_taxa = {"T0", "T1"};
  in.cal_lo = -sc.scale * 0.9;
  in.cal_hi = -sc.scale * 0.05;
  auto c = Calibration{};
  c.name = "c0";
  c.taxa = in.cal_taxa;
  c.require_monophyly = true;
  c.prior.distribution = Calibration_distribution::uniform;
  c.prior.oldest_age = -in.cal_lo / 365;
  c.prior.youngest_age = -in.cal_hi / 365;
  in.cal.calibrations.push_back(c);
}

// Calibrations of `Scenario::cals`: the core's Calibration_set and the reference's copy, ages in years.
inline auto setup_cals(const Scenario& sc, Instance& in) -> void {
  in.tips.clear();
  for (auto i = 0; i < sc.tips; ++i) { in.tips.push_back("T" + std::to_string(i)); }
  auto years = sc.scale / 365;
  for (auto k = 0; k < std::ssize(sc.cals); ++k) {
    auto r = sc.cals[k];
    r.youngest *= years;
    r.oldest *= years;
    if (r.kind == 'n') { r.centre *= years; r.spread *= years; }
    if (r.kind == 'l') { r.centre *= years; }
    in.cals.push_back(r);
    auto c = Calibration{};
    c.name = "r" + std::to_string(k);
    c.taxa = r.taxa;
    std::ranges::sort(c.taxa);
    c.all_tips = r.taxa.empty();
    c.require_monophyly = r.mono;
    c.prior.distribution = r.kind == 'n' ? Calibration_distribution::normal
        : r.kind == 'l' ? Calibration_distribution::lognormal : Calibration_distribution::uniform;
    if (r.kind == 'n') { c.prior.mean = r.centre; c.prior.stddev = r.spread; }
    if (r.kind == 'l') { c.prior.median = r.centre; c.prior.sigma = r.spread; }
    c.prior.youngest_age = r.youngest;
    c.prior.oldest_age = r.oldest;
    in.cal.calibrations.push_back(c);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Independent views and densities.
struct View {
  int L;
  std::vector<std::vector<int>> seq;  // node x column, 4 = absent
  explicit View(const Phylo_tree& t) : L{t.num_sites()} {
    seq.assign(std::ssize(t), std::vector<int>(L, -1));
    auto go = [&](auto&& self, int v, std::vector<int> row) -> void {
      const auto& node = t.at(v);
      for (auto [lo, hi] : node.missations.intervals) { for (auto l = lo; l < hi; ++l) { row[l] = 4; } }
      for (const auto& m : node.mutations) {
        if (row[m.site] != index_of(m.from)) { fail("view: event continuity"); }
        row[m.site] = index_of(m.to);
      }
      seq[v] = row;
      for (auto c : node.children) { self(self, c, row); }
    };
    auto r = std::vector<int>(L);
    for (auto l = 0; l < L; ++l) { r[l] = index_of(t.ref_sequence[l]); }
    go(go, t.root, r);
  }
};

inline auto branch_path_density(const Phylo_tree& t, const View& w, const Instance& in, int v) -> LD {
  auto p = t.at(v).parent;
  auto t0 = t.at(p).t, t1 = t.at(v).t;
  auto per = std::map<int, std::vector<Mutation>>{};
  for (const auto& m : t.at(v).mutations) { per[m.site].push_back(m); }
  auto out = 0.0L;
  for (auto l = 0; l < w.L; ++l) {
    if (w.seq[v][l] == 4) { continue; }
    auto q = in.col_q(l);
    auto st = w.seq[p][l];
    auto last = t0;
    for (const auto& m : per[l]) {
      out += static_cast<LD>(q[st][st]) * (m.t - last) + std::log(static_cast<LD>(q[st][index_of(m.to)]));
      st = index_of(m.to);
      last = m.t;
    }
    out += static_cast<LD>(q[st][st]) * (t1 - last);
  }
  return out;
}

// Log density of the state of edge v given its parent: the path density, or for the root the stationary
// probability of its sequence (the edge from a virtual parent at -infinity).
inline auto edge_density(const Phylo_tree& t, const View& w, const Instance& in, int v) -> LD {
  if (v != t.root) { return branch_path_density(t, w, in, v); }
  auto out = 0.0L;
  for (auto l = 0; l < w.L; ++l) {
    if (w.seq[v][l] != 4) { out += std::log(static_cast<LD>(in.pi[w.seq[v][l]])); }
  }
  return out;
}

// Missing-data pattern of the tree without X's subtree, from the tips: a node is present at a column iff one of its
// tips outside X's subtree is.  Index by node; X's subtree and P are left empty.
struct Pruned {
  std::vector<std::vector<bool>> present;
  int P = -1, G = -1, S = -1;
  Pruned(const Phylo_tree& t, const View& w, int X) {
    P = t.at(X).parent;
    G = t.at(P).parent;
    S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
    present.assign(std::ssize(t), std::vector<bool>(w.L, false));
    auto in_x = [&](int v) { for (; v != k_no_node; v = t.at(v).parent) { if (v == X) { return true; } } return false; };
    for (auto tip = 0; tip < std::ssize(t); ++tip) {
      if (!t.at(tip).is_tip() || in_x(tip)) { continue; }
      for (auto l = 0; l < w.L; ++l) {
        if (w.seq[tip][l] == 4) { continue; }
        for (auto v = tip; v != k_no_node; v = t.at(v).parent) { present[v][l] = true; }
      }
    }
  }
  auto up(const Phylo_tree& t, int v) const -> int { auto p = t.at(v).parent; return p == P ? G : p; }
  auto at(int v, int l) const -> bool { return v == k_no_node || present[v][l]; }
  auto anchor(const Phylo_tree& t, int v, int l) const -> int { while (v != k_no_node && !at(v, l)) { v = up(t, v); } return v; }
};

// Independent Kingman density with closed-form intensity integrals.
inline auto kingman_ref(const Phylo_tree& t, const Instance& in) -> LD {
  struct Ev { double t; int d; };
  auto ev = std::vector<Ev>{};
  for (auto v = 0; v < std::ssize(t); ++v) { ev.push_back({t.at(v).t, t.at(v).is_tip() ? +1 : -1}); }
  // Younger first; at equal times coalescences (older side) are processed after tips.
  std::ranges::sort(ev, [](const Ev& a, const Ev& b) { return a.t != b.t ? a.t > b.t : a.d > b.d; });
  auto k = 0;
  auto out = 0.0L;
  for (std::size_t i = 0; i < ev.size(); ++i) {
    if (i > 0 && k >= 2) { out -= static_cast<LD>(k) * (k - 1) / 2 * ref_intensity(in, ev[i].t, ev[i - 1].t); }
    if (ev[i].d == -1) { out -= ref_log_N(in, ev[i].t); --k; }
    else { ++k; }
  }
  return out;
}

inline auto log_target(const Phylo_tree& t, const Instance& in) -> LD {
  auto w = View{t};
  auto out = 0.0L;
  for (auto l = 0; l < w.L; ++l) {
    if (w.seq[t.root][l] != 4) { out += std::log(static_cast<LD>(in.pi[w.seq[t.root][l]])); }
  }
  for (auto v = 0; v < std::ssize(t); ++v) { if (v != t.root) { out += branch_path_density(t, w, in, v); } }
  out += kingman_ref(t, in);
  if (!in.cal_taxa.empty()) {
    auto [ok, m] = is_clade(t, in.cal_taxa);
    if (!ok || !(t.at(m).t >= in.cal_lo && t.at(m).t <= in.cal_hi)) { return k_ninf; }
  }
  if (!in.cals.empty()) { out += ref_log_cals(t, in); }
  return out;
}

// Reference proposal density (choice of X, target and time; no path factor) in tree t.
struct Ref_q {
  LD log_q = k_ninf;
  bool in_shortlist = false;
  bool supported = false;  // the target has a positive probability (in the shortlist, or any ranked branch with
                           // the full-support mixture)
};
inline auto ref_log_q(const Phylo_tree& t, const Instance& in, const lr::Config& cfg, bool hetero, int X, int target,
                      double tau) -> Ref_q {
  auto w = View{t};
  auto L = w.L;
  auto lambda = 0.0L;
  for (auto l = 0; l < L; ++l) {
    auto r = index_of(t.ref_sequence[l]);
    lambda -= in.col_q(l)[r][r];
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
  auto out = Ref_q{};
  if (!(wx > 0)) { return out; }
  auto P = t.at(X).parent, G = t.at(P).parent;
  auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
  auto in_x_subtree = [&](int v) { for (; v != k_no_node; v = t.at(v).parent) { if (v == X) { return true; } } return false; };
  auto top = [&](int v) { auto p = t.at(v).parent; return p == P ? G : p; };
  const auto& x = w.seq[X];
  auto t_x = t.at(X).t;
  auto mb = cfg.move_missing_boundaries;
  auto pr = Pruned{t, w, X};
  // With moving missing-data boundaries, presence is that of the pruned tree
  auto seen = [&](int v, int l) { return w.seq[v][l] != 4 && (!mb || pr.at(v, l)); };
  auto H = [&](int v) { auto h = 0; for (auto l = 0; l < L; ++l) { h += x[l] != 4 && seen(v, l) && w.seq[v][l] != x[l]; } return h; };
  auto rank = std::vector<std::pair<double, int>>{};
  for (auto v = 0; v < std::ssize(t); ++v) {
    if (v == P || in_x_subtree(v)) { continue; }
    auto up = top(v);
    if (up == k_no_node) {
      // Root of the pruned tree, below the virtual node at -infinity
      if (cfg.cross_root) { rank.emplace_back(cfg.cost * H(v) + static_cast<double>(lambda) * std::max(0.0, t_x - t.at(v).t), v); }
      continue;
    }
    if (t.at(up).t >= t_x) { continue; }
    rank.emplace_back(std::min(cfg.cost * H(up) + static_cast<double>(lambda) * (t_x - t.at(up).t),
                               cfg.cost * H(v) + static_cast<double>(lambda) * std::max(0.0, t_x - t.at(v).t)), v);
  }
  std::ranges::sort(rank);
  auto list = std::vector<int>{};
  for (auto [c, v] : rank) { if (v != S) { list.push_back(v); if (std::ssize(list) == cfg.shortlist) { break; } } }
  out.in_shortlist = std::ranges::find(list, target) != list.end();
  // Full-support rule: every ranked branch but S, weight exp(-(score - best score) / T)
  auto full_weight = 0.0L, full_total = 0.0L;
  auto ranked_target = false;
  for (auto [c, v] : rank) {
    if (v == S) { continue; }
    auto wv = std::exp(-static_cast<LD>(c - rank.front().first) / static_cast<LD>(cfg.full_temperature));
    full_total += wv;
    if (v == target) { full_weight = wv; ranked_target = true; }
  }
  out.supported = out.in_shortlist || (cfg.full_support > 0 && ranked_target);
  if (!out.supported) { return out; }
  auto tips = std::vector<double>{}, coal = std::vector<double>{};
  for (auto v = 0; v < std::ssize(t); ++v) {
    if (t.at(v).is_tip()) { tips.push_back(t.at(v).t); } else if (v != P) { coal.push_back(t.at(v).t); }
  }
  auto youngest = *std::ranges::max_element(tips);
  auto lineages = [&](double u) {
    auto k = 0;
    for (auto a : tips) { k += a >= u; }
    for (auto a : coal) { k -= a >= u; }
    return k;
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
      area += static_cast<LD>(k) * ref_intensity(in, bp[i], bp[i - 1]);
    }
    return -ref_log_N(in, tm) - area;
  };
  auto mass = [&](int v, bool want_density, double tm, LD& density) -> LD {
    auto up = top(v);
    auto virt = up == k_no_node;
    // The virtual parent's row: any present state (its transitions are the stationary rows)
    auto ref_row = std::vector<int>(L);
    for (auto l = 0; l < L; ++l) { ref_row[l] = index_of(t.ref_sequence[l]); }
    auto ru = virt ? ref_row : w.seq[up];
    auto rv = w.seq[v];
    // Anchored columns: top missing in the pruned tree where X is present; key (anchor, partition, state, X, f)
    auto anchored = std::map<std::tuple<int, int, int, int, double>, long>{};
    auto skip = std::vector<bool>(L, false);
    if (mb) {
      for (auto l = 0; l < L; ++l) {
        if (!virt && !pr.at(up, l)) { ru[l] = 4; }
        if (!pr.at(v, l)) { rv[l] = 4; }
        if (ru[l] == 4 && x[l] != 4) {
          auto a = pr.anchor(t, up, l);
          auto f = hetero ? std::exp2(std::round(4.0 * std::log2(in.nu[l])) / 4.0) : 1.0;
          ++anchored[{a, in.part[l], a == k_no_node ? 0 : w.seq[a][l], x[l], f}];
          skip[l] = true;
        }
      }
    }
    for (auto l = 0; l < L; ++l) { if (ru[l] == 4 && x[l] != 4 && !skip[l]) { return k_ninf; } }
    auto t1 = t.at(v).t;
    auto hi = std::min(t1, t_x);
    // Above the root: bins on [hi - D, hi], D = tree height below hi plus N(hi), and an exponential tail of scale D
    auto H = static_cast<double>(youngest - hi);
    auto N = static_cast<double>(std::exp(ref_log_N(in, hi)));
    auto D = virt ? (H > 0 ? H + std::min(N, H) : N) : 0.0;
    auto t0 = virt ? hi - D : t.at(up).t;
    if (!(t0 < hi) || !(t1 > t0)) { return k_ninf; }
    auto pi_row = [&](int p) {
      auto P1 = M4{};
      for (auto i = 0; i < 4; ++i) { for (auto j = 0; j < 4; ++j) { P1[i][j] = in.pi[j]; } }
      (void)p;
      return P1;
    };
    // Keys (partition, top, bottom, X) with the mean multiplier of their columns
    auto key3 = std::map<std::array<int, 4>, std::pair<long, LD>>{};
    auto key2 = std::map<std::array<int, 3>, std::pair<long, LD>>{};
    for (auto l = 0; l < L; ++l) {
      if (skip[l]) { continue; }
      auto& a = key3[{in.part[l], ru[l], rv[l], x[l]}];
      ++a.first;
      a.second += in.nu[l];
      auto& b = key2[{in.part[l], ru[l], rv[l]}];
      ++b.first;
      b.second += in.nu[l];
    }
    auto z1 = 0.0L;
    if (hetero) {
      for (const auto& [k, c] : key2) {
        if (k[2] == 4) { continue; }
        auto P1 = virt ? pi_row(k[0]) : expm_ref(in.gen(k[0]), static_cast<double>(c.second / c.first), t1 - t0);
        z1 += c.first * std::log(P1[k[1]][k[2]]);
      }
    } else {
      for (auto l = 0; l < L; ++l) {
        if (rv[l] == 4 || skip[l]) { continue; }
        auto P1 = virt ? pi_row(in.part[l]) : expm_ref(in.gen(in.part[l]), 1.0, t1 - t0);
        z1 += std::log(P1[ru[l]][rv[l]]);
      }
    }
    auto cut = std::vector<double>{};
    for (auto k = 0; k <= cfg.bins; ++k) { cut.push_back(k == cfg.bins ? hi : t0 + (hi - t0) * k / cfg.bins); }
    auto logw = std::vector<LD>{};
    for (auto k = 0; k < cfg.bins; ++k) {
      auto mid = 0.5 * (cut[k] + cut[k + 1]);
      auto v2 = insertion(mid) - z1;
      for (const auto& [key, c] : key3) {
        auto [p, a0, b0, c0] = key;
        if (b0 == 4 && c0 == 4) { continue; }
        // Rule of the proposal shape: the mean multiplier of the key rounded to a quarter octave
        auto f = hetero ? std::exp2(std::round(4.0 * std::log2(static_cast<double>(c.second / c.first))) / 4.0) : 1.0;
        auto A = virt ? pi_row(p) : expm_ref(in.gen(p), f, mid - t0);
        auto B = expm_ref(in.gen(p), f, t1 - mid), C = expm_ref(in.gen(p), f, t_x - mid);
        auto s = 0.0L;
        for (auto j = 0; j < 4; ++j) { s += A[a0][j] * (b0 == 4 ? 1 : B[j][b0]) * (c0 == 4 ? 1 : C[j][c0]); }
        v2 += c.first * std::log(s);
      }
      for (const auto& [key, n] : anchored) {
        auto [a, p, sa, sx, f] = key;
        auto A = a == k_no_node ? pi_row(p) : expm_ref(in.gen(p), f, mid - t.at(a).t);
        auto C = expm_ref(in.gen(p), f, t_x - mid);
        auto s = 0.0L;
        for (auto j = 0; j < 4; ++j) { s += A[sa][j] * C[j][sx]; }
        v2 += n * std::log(s);
      }
      logw.push_back(v2);
    }
    auto best = *std::ranges::max_element(logw);
    auto sum = 0.0L;
    for (auto k = 0; k < cfg.bins; ++k) { sum += std::exp(logw[k] - best) * (cut[k + 1] - cut[k]); }
    if (virt) { sum += std::exp(logw[0] - best) * D; }  // tail: weight of the first bin, exponential of scale D
    auto norm = best + std::log(sum);
    if (want_density) {
      density = k_ninf;
      if (virt && tm <= cut.front() && std::isfinite(tm)) {
        density = logw[0] - (cut.front() - tm) / static_cast<LD>(D) - norm;
      } else if (tm > cut.front() && tm < cut.back()) {
        auto k = std::upper_bound(cut.begin(), cut.end(), tm) - cut.begin() - 1;
        density = logw[k] - norm;
      }
    }
    return norm;
  };
  auto norms = std::vector<LD>{};
  for (auto v : list) {
    LD d = 0;
    norms.push_back(mass(v, false, tau, d));
  }
  LD dens = 0;
  auto mine = mass(target, true, tau, dens);
  auto best = *std::ranges::max_element(norms);
  auto sum = 0.0L;
  for (auto m : norms) { if (std::isfinite(m)) { sum += std::exp(m - best); } }
  // Probability of the target branch: shortlist share of its mass, mixed with the full-support weight
  auto p_list = out.in_shortlist && std::isfinite(best) && std::isfinite(mine) ? std::exp(mine - best) / sum : 0.0L;
  auto eps = static_cast<LD>(cfg.full_support);
  auto p_branch = (1 - eps) * p_list + (eps > 0 ? eps * full_weight / full_total : 0.0L);
  out.log_q = std::isfinite(mine) ? std::log(wx / wsum) + std::log(p_branch) + dens : k_ninf;
  return out;
}

// log Z over the affected segments with explicit sequences and per-column generators.
inline auto ref_log_z(const Phylo_tree& t, const Instance& in, int X, int other_bottom, bool mb = false) -> LD {
  auto w = View{t};
  auto pr = Pruned{t, w, X};
  auto P = t.at(X).parent, G = t.at(P).parent;
  auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
  auto G2 = t.at(other_bottom).parent;
  auto out = 0.0L;
  // A virtual parent at -infinity above the root: transitions to the stationary distribution
  auto pi_rows = M4{};
  for (auto i = 0; i < 4; ++i) { for (auto j = 0; j < 4; ++j) { pi_rows[i][j] = in.pi[j]; } }
  for (auto l = 0; l < w.L; ++l) {
    auto q = in.col_q(l);
    auto a = G == k_no_node ? pi_rows : expm_ref(q, 1.0, t.at(P).t - t.at(G).t);
    auto b = expm_ref(q, 1.0, t.at(S).t - t.at(P).t);
    auto c = expm_ref(q, 1.0, t.at(X).t - t.at(P).t);
    auto m = G2 == k_no_node ? pi_rows : expm_ref(q, 1.0, t.at(other_bottom).t - t.at(G2).t);
    auto r = index_of(t.ref_sequence[l]);
    auto g = G == k_no_node ? r : w.seq[G][l], s = w.seq[S][l], x = w.seq[X][l];
    auto g2 = G2 == k_no_node ? r : w.seq[G2][l], s2 = w.seq[other_bottom][l];
    if (mb) {
      // Presence of the pruned tree; X's junction below a missing top: the chain from the anchor down to X
      if (!pr.at(other_bottom, l)) { s2 = 4; }
      if (G2 != k_no_node && !pr.at(G2, l)) { g2 = 4; }
      if (G != k_no_node && !pr.at(G, l) && x != 4) {
        auto A = pr.anchor(t, G, l);
        auto PA = A == k_no_node ? pi_rows : expm_ref(q, 1.0, t.at(P).t - t.at(A).t);
        auto sa = A == k_no_node ? 0 : w.seq[A][l];
        auto sum = 0.0L;
        for (auto j = 0; j < 4; ++j) { sum += PA[sa][j] * c[j][x]; }
        out += std::log(sum);
        if (s2 != 4) { out += std::log(m[g2][s2]); }
        continue;
      }
    }
    if (!(s == 4 && x == 4)) {
      auto sum = 0.0L;
      for (auto j = 0; j < 4; ++j) { sum += a[g][j] * (s == 4 ? 1 : b[j][s]) * (x == 4 ? 1 : c[j][x]); }
      out += std::log(sum);
    }
    if (s2 != 4) { out += std::log(m[g2][s2]); }
  }
  return out;
}

inline auto subtree_of(const Phylo_tree& t, int v) -> std::set<int> {
  auto out = std::set<int>{};
  auto go = [&](auto&& self, int u) -> void { out.insert(u); for (auto c : t.at(u).children) { self(self, c); } };
  go(go, v);
  return out;
}

// Full identity log r = log pi(s') - log pi(s) + log q(s | s') - log q(s' | s), paths included, for one complete
// proposal.  Returns the absolute error.
inline auto identity_expected(const Phylo_tree& s, const lr::Proposal& p, const Instance& in, const lr::Config& cfg,
                              bool hetero) -> LD {
  const auto& c = *p.candidate;
  auto lt_new = log_target(c, in), lt_old = log_target(s, in);
  auto ws = View{s}, wc = View{c};
  // Edges whose content changes: the four of the move and, with moving missing-data boundaries, every chain node
  // between the first ancestor present in the pruned tree and the old or new junction
  auto edges = std::set<int>{p.P, p.S, p.X, p.S2};
  if (cfg.move_missing_boundaries) {
    auto ps = Pruned{s, ws, p.X}, pc = Pruned{c, wc, p.X};
    for (auto l = 0; l < ws.L; ++l) {
      if (ws.seq[p.X][l] == 4) { continue; }
      for (auto v = ps.G; v != k_no_node && !ps.at(v, l); v = ps.up(s, v)) { edges.insert(v); }
      for (auto v = pc.G; v != k_no_node && !pc.at(v, l); v = pc.up(c, v)) { edges.insert(v); }
    }
  }
  auto f_old = 0.0L, f_new = 0.0L;
  for (auto v : edges) { f_old += edge_density(s, ws, in, v); f_new += edge_density(c, wc, in, v); }
  auto z_old = ref_log_z(s, in, p.X, p.S2, cfg.move_missing_boundaries);
  auto z_new = ref_log_z(c, in, p.X, p.S, cfg.move_missing_boundaries);
  auto q_fwd = ref_log_q(s, in, cfg, hetero, p.X, p.S2, p.tau);
  auto q_rev = ref_log_q(c, in, cfg, hetero, p.X, p.S, p.t_old);
  if (!q_fwd.supported) { fail("drawn target outside the reference support"); }
  if (!q_rev.supported) { fail("complete proposal whose reverse is outside the reference support"); }
  return (lt_new - lt_old) + (q_rev.log_q + f_old - z_old) - (q_fwd.log_q + f_new - z_new);
}
inline auto identity_error(const Phylo_tree& s, const lr::Proposal& p, const Instance& in, const lr::Config& cfg,
                           bool hetero) -> double {
  return static_cast<double>(std::abs(identity_expected(s, p, in, cfg, hetero) - p.log_r));
}

// Model of the code under test for an instance and a drawn state.
inline auto make_model(const Scenario& sc, const Instance& in, const lr::Tail& tail, const Phylo_tree& t) -> lr::Model {
  auto m = lr::Model{};
  if (sc.partitions > 1 || sc.partition_matrices) {
    for (auto p = 0; p < sc.partitions; ++p) { m.partition_q.push_back(in.gen(p)); }
    m.partition_for_site = &in.part;
  } else {
    m.q = in.gen(0);
  }
  if (sc.gamma_alpha > 0) {
    m.nu = &in.nu;
    m.tail_stats = std::make_shared<const lr::Tail_stats>(lr::make_tail_stats(t.num_sites(), tail, in.nu));
  }
  m.tail = tail;
  if (in.kind == Pop_kind::staircase) {
    m.knots = in.knots;
    m.gamma = in.gamma;
  } else {
    m.pop = in.pop.get();
  }
  if (!in.cal.empty()) {
    m.calibrations = &in.cal;
    m.anchors = bind_calibrations_ignoring_times(in.cal, t);
  }
  return m;
}

}  // namespace delphy::lrref

#endif  // DELPHY_TESTS_LR_REFERENCE_H_
