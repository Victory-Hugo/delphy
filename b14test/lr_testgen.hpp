#pragma once
// Generative small-tree instances for testing the long-range regraft: random reversible generators and staircase
// population curves, coalescent genealogies with tip dates, explicit CTMC paths, missing data and grouped constant
// columns, converted to Delphy EMAT trees.  Test code only.
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "pop_model.h"
#include "lr_core.hpp"

namespace delphy::lrtest {
using lrc::Matrix;
using LD = long double;

[[noreturn]] inline void fail(const std::string& why) {
  std::cerr << "FAIL " << why << '\n';
  std::exit(2);
}

struct Scenario {
  std::string name;
  int tips = 5;
  int columns = 12;           // explicit columns
  lrc::Tail tail{0, 0, 0, 0};  // grouped constant columns per base
  double rate = 1.0;          // expected substitutions per column per unit of time scale
  double scale = 1.0;         // time unit (days); generator entries ~ rate / scale
  bool hetero = false;        // tip dates
  int knots = 1;              // staircase pieces
  double missing = 0.0;       // per tip-column probability
  double pure_missing = 0.0;  // probability that a column is missing at every tip but one
  bool calibration = false;
  lrc::Config cfg{};
  double pop = 1.0;           // population size in time units
};

struct Instance {
  Matrix q{};
  std::array<double, 4> pi{};
  std::vector<double> knots, gamma;
  std::shared_ptr<Skygrid_pop_model> pop;
  Calibration_set cal;
  std::vector<std::string> cal_taxa;
  double cal_lo = 0, cal_hi = 0;  // allowed MRCA times
};

inline auto random_instance(const Scenario& sc, lrc::Engine& g) -> Instance {
  auto in = Instance{};
  auto u = [&] { return lrc::u01(g); };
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
  // Staircase population, knots in the past.
  // Skygrid needs two knots at least; one piece means a constant size.
  auto pieces = std::max(sc.knots, 2);
  auto first = std::log(sc.pop * sc.scale * (0.5 + u()));
  for (auto k = 0; k < pieces; ++k) {
    in.knots.push_back(-sc.scale * (0.4 + 0.6 * (pieces - 1 - k)));
    in.gamma.push_back(sc.knots == 1 ? first : std::log(sc.pop * sc.scale * (0.5 + u())));
  }
  in.pop = std::make_shared<Skygrid_pop_model>(in.knots, in.gamma, Skygrid_pop_model::Type::k_staircase);
  return in;
}

// Simulated genealogy with explicit paths and data.
struct Sim {
  int n = 0;
  std::vector<int> parent;
  std::vector<std::array<int, 2>> kids;
  std::vector<double> t;
  int root = -1;
  std::vector<std::vector<int>> state;                              // node x column (0..3)
  std::vector<std::vector<std::vector<b15ctmc::Jump>>> path;        // node x column: jumps on the branch above
  std::vector<std::vector<bool>> tip_missing;                       // tip x column
};

inline auto logN_of(const Instance& in, double t) -> double { return in.pop->log_N(t); }

inline auto simulate(const Scenario& sc, const Instance& in, lrc::Engine& g) -> Sim {
  auto u = [&] { return lrc::u01(g); };
  auto s = Sim{};
  auto n = sc.tips;
  s.n = n;
  s.parent.assign(2 * n - 1, -1);
  s.kids.assign(2 * n - 1, {-1, -1});
  s.t.assign(2 * n - 1, 0.0);
  for (auto i = 0; i < n; ++i) { s.t[i] = sc.hetero ? -sc.scale * 0.5 * u() * (i % 3 != 0) : 0.0; }
  // Backward simulation: tips enter at their times; piecewise-constant rate between breakpoints.
  auto order = std::vector<int>(n);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, [&](int a, int b) { return s.t[a] > s.t[b]; });
  auto active = std::vector<int>{};
  auto next_tip = 0;
  auto cur = s.t[order[0]];
  auto next_node = n;
  while (next_tip < n && s.t[order[next_tip]] >= cur) { active.push_back(order[next_tip++]); }
  while (next_node < 2 * n - 1) {
    auto e = -std::log(u());
    for (;;) {
      auto k = static_cast<double>(active.size());
      auto tip_bp = next_tip < n ? s.t[order[next_tip]] : -std::numeric_limits<double>::infinity();
      auto knot_bp = -std::numeric_limits<double>::infinity();
      for (auto x : in.knots) { if (x < cur) { knot_bp = std::max(knot_bp, x); } }
      auto bp = std::max(tip_bp, knot_bp);
      auto rate = k * (k - 1) / 2 * std::exp(-logN_of(in, cur - 1e-12 * sc.scale));
      if (rate > 0 && (bp == -std::numeric_limits<double>::infinity() || e < rate * (cur - bp))) {
        cur -= e / rate;
        break;
      }
      if (rate > 0) { e -= rate * (cur - bp); }
      cur = bp;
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
  auto L = sc.columns + static_cast<int>(sc.tail[0] + sc.tail[1] + sc.tail[2] + sc.tail[3]);
  s.state.assign(2 * n - 1, std::vector<int>(L, 0));
  s.path.assign(2 * n - 1, std::vector<std::vector<b15ctmc::Jump>>(L));
  for (auto l = 0; l < L; ++l) {
    auto x = u(), c = 0.0;
    auto st = 3;
    for (auto k = 0; k < 4; ++k) { c += in.pi[k]; if (x < c) { st = k; break; } }
    s.state[s.root][l] = st;
  }
  // Preorder: children after parents (parents have larger indices).
  for (auto v = 2 * n - 3; v >= 0; --v) {
    auto p = s.parent[v];
    auto len = s.t[v] - s.t[p];
    for (auto l = 0; l < L; ++l) {
      auto st = s.state[p][l];
      auto time = 0.0;
      for (;;) {
        auto r = -in.q[st][st];
        time += -std::log(u()) / r;
        if (time >= len) { break; }
        auto x = u() * r, c = 0.0;
        auto to = -1;
        for (auto k = 0; k < 4; ++k) { if (k == st) { continue; } c += in.q[st][k]; to = k; if (x < c) { break; } }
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

// Accept the simulation only if grouped columns are constant at the tips, then order grouped columns by base.
inline auto to_tree(const Scenario& sc, Sim& s, lrc::Tail& tail_out) -> std::optional<Phylo_tree> {
  auto n = s.n;
  auto L = static_cast<int>(s.state[0].size());
  auto order = std::vector<int>{};
  for (auto l = 0; l < sc.columns; ++l) { order.push_back(l); }
  auto by_base = std::array<std::vector<int>, 4>{};
  for (auto l = sc.columns; l < L; ++l) {
    auto b = s.state[0][l];
    for (auto i = 1; i < n; ++i) { if (s.state[i][l] != b) { return std::nullopt; } }
    by_base[b].push_back(l);
  }
  for (auto c = 0; c < 4; ++c) { tail_out[c] = by_base[c].size(); for (auto l : by_base[c]) { order.push_back(l); } }
  // Reorder columns.
  auto perm = [&](auto& rows) {
    for (auto& r : rows) { auto copy = r; for (auto j = 0; j < L; ++j) { r[j] = copy[order[j]]; } }
  };
  perm(s.state);
  perm(s.path);
  perm(s.tip_missing);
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
          node.mutations.push_back({real_seq_letter_from_index(j.from), l, real_seq_letter_from_index(j.to), s.t[s.parent[v]] + j.time});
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
  // MRCA by walking up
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

// Draw a state from the joint generative model (rejection on grouped columns and the calibration).
inline auto draw_state(const Scenario& sc, Instance& in, lrc::Engine& g, lrc::Tail& tail) -> Phylo_tree {
  for (auto tries = 0; tries < 2000000; ++tries) {
    auto sim = simulate(sc, in, g);
    auto t = to_tree(sc, sim, tail);
    if (!t) { continue; }
    if (!in.cal_taxa.empty()) {
      auto [ok, m] = is_clade(*t, in.cal_taxa);
      if (!ok || !(t->at(m).t >= in.cal_lo && t->at(m).t <= in.cal_hi)) { continue; }
    }
    return *t;
  }
  fail("generative rejection rate");
}

inline auto setup_calibration(const Scenario& sc, Instance& in) -> void {
  if (!sc.calibration) { return; }
  in.cal_taxa = {"T0", "T1"};
  in.cal_lo = -sc.scale * 0.9;
  in.cal_hi = -sc.scale * 0.05;
  auto c = Calibration{};
  c.name = "c0";
  c.taxa = in.cal_taxa;
  c.require_monophyly = true;
  in.cal.calibrations.push_back(c);
}


// A dispersed start with the same tip data as `data`: random coalescent topology and times, internal states copied
// from a present child, the root at the reference state, one event per branch whose end states differ.
inline auto random_start(const Phylo_tree& data, const Instance& /*in*/, double scale, lrc::Engine& g) -> Phylo_tree {
  auto u = [&] { return lrc::u01(g); };
  auto L = data.num_sites();
  // Tip rows from the data tree.
  auto rows = std::map<std::string, std::vector<int>>{};
  auto times = std::map<std::string, double>{};
  {
    auto go = [&](auto&& self, int v, std::vector<int> row) -> void {
      const auto& node = data.at(v);
      for (auto [lo, hi] : node.missations.intervals) { for (auto l = lo; l < hi; ++l) { row[l] = 4; } }
      for (const auto& m : node.mutations) { row[m.site] = index_of(m.to); }
      if (node.is_tip()) { rows[node.name] = row; times[node.name] = node.t; }
      for (auto c : node.children) { self(self, c, row); }
    };
    auto r = std::vector<int>(L);
    for (auto l = 0; l < L; ++l) { r[l] = index_of(data.ref_sequence[l]); }
    go(go, data.root, r);
  }
  auto n = static_cast<int>(rows.size());
  auto names = std::vector<std::string>{};
  for (const auto& [k, v] : rows) { names.push_back(k); }
  auto t = Phylo_tree(2 * n - 1);
  t.ref_sequence = data.ref_sequence;
  auto row = std::vector<std::vector<int>>(2 * n - 1);
  auto active = std::vector<int>{};
  auto youngest_first = std::vector<int>(n);
  std::iota(youngest_first.begin(), youngest_first.end(), 0);
  for (auto i = 0; i < n; ++i) {
    auto& node = t.at(i);
    node.name = names[i];
    node.t = times[names[i]];
    node.t_min = node.t_max = static_cast<float>(node.t);
    row[i] = rows[names[i]];
  }
  std::ranges::sort(youngest_first, [&](int a, int b) { return t.at(a).t > t.at(b).t; });
  auto cur = t.at(youngest_first[0]).t;
  auto next = 0, made = n;
  while (made < 2 * n - 1) {
    while (next < n && t.at(youngest_first[next]).t >= cur) { active.push_back(youngest_first[next++]); }
    if (active.size() < 2) { cur = t.at(youngest_first[next]).t; continue; }
    auto step = -std::log(u()) * scale * 0.3 / active.size();
    if (next < n && cur - step < t.at(youngest_first[next]).t) { cur = t.at(youngest_first[next]).t; continue; }
    cur -= step;
    auto i = static_cast<int>(u() * active.size());
    auto a = active[i]; active.erase(active.begin() + i);
    auto j = static_cast<int>(u() * active.size());
    auto b = active[j]; active.erase(active.begin() + j);
    auto p = made++;
    auto& node = t.at(p);
    node.name = "N" + std::to_string(p);
    node.t = cur;
    node.t_min = -std::numeric_limits<float>::max();
    node.t_max = std::numeric_limits<float>::max();
    node.children = Binary_child_indices{a, b};
    t.at(a).parent = t.at(b).parent = p;
    row[p].assign(L, 4);
    for (auto l = 0; l < L; ++l) { row[p][l] = row[a][l] != 4 ? row[a][l] : row[b][l]; }
    active.push_back(p);
  }
  t.root = 2 * n - 2;
  for (auto l = 0; l < L; ++l) { if (row[t.root][l] != 4) { row[t.root][l] = index_of(t.ref_sequence[l]); } }
  for (auto v = 0; v < 2 * n - 1; ++v) {
    auto& node = t.at(v);
    auto parent_absent = [&](int l) { return v == t.root ? false : row[node.parent][l] == 4; };
    for (auto l = 0; l < L;) {
      if (row[v][l] == 4 && !parent_absent(l)) {
        auto lo = l;
        while (l < L && row[v][l] == 4 && !parent_absent(l)) {
          auto up = v == t.root ? index_of(t.ref_sequence[l]) : row[node.parent][l];
          if (real_seq_letter_from_index(up) != t.ref_sequence[l]) { node.missations.from_states.emplace(l, real_seq_letter_from_index(up)); }
          ++l;
        }
        node.missations.intervals.insert({lo, l});
      } else {
        ++l;
      }
    }
    if (v == t.root) { continue; }
    for (auto l = 0; l < L; ++l) {
      if (row[v][l] == 4) { continue; }
      auto a = row[node.parent][l], b = row[v][l];
      if (a != b) {
        auto tp = t.at(node.parent).t;
        node.mutations.push_back({real_seq_letter_from_index(a), l, real_seq_letter_from_index(b), tp + (node.t - tp) * (0.2 + 0.6 * u())});
      }
    }
    sort_mutations(node.mutations);
  }
  assert_phylo_tree_integrity(t, true);
  return t;
}

}  // namespace delphy::lrtest
