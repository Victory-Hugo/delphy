// Small-tree verification of the long-range regraft core (lr_core.hpp) against independent reference code.
//
// Every expected value is computed here without calling the functions under test: a Taylor matrix exponential,
// explicit node sequences, the path density of the explicit mutation histories, Delphy's exact coalescent density,
// and a separate implementation of the proposal rule.  Modes:
//   identity  : full explicit-path identity  log r = log pi(s') - log pi(s) + log q(s|s') - log q(s'|s)
//               for drawn proposals and for every enumerated (X, target, time) of random states
//   normal    : numerical integration of each target branch's time density and of the total proposal mass
//   bridge    : endpoint-conditioned paths against expm-based expectations
//   stationary: joint generative draws (tree, paths, data), k LR steps, two-sample comparison with fresh draws
//   negative  : the same checks with deliberate errors must fail
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "coalescent_grid.h"
#include "exact_coalescent.h"
#include "pop_model.h"
#include "lr_core.hpp"
#include "lr_testgen.hpp"

using namespace delphy;
using lrc::Matrix;
using LD = long double;
using M4 = std::array<std::array<LD, 4>, 4>;

using namespace delphy::lrtest;
namespace {


// ---------------------------------------------------------------------------------------------------------------
// Reference matrix exponential: scaling and squaring of a 30-term Taylor series in long double.
auto expm_ref(const Matrix& q, double t) -> M4 {
  auto norm = 0.0L;
  for (auto i = 0; i < 4; ++i) { norm = std::max(norm, std::abs(static_cast<LD>(q[i][i]) * t)); }
  auto s = 0;
  while (norm > 0.05L) { norm /= 2; ++s; }
  auto a = M4{};
  for (auto i = 0; i < 4; ++i) { for (auto j = 0; j < 4; ++j) { a[i][j] = static_cast<LD>(q[i][j]) * t / std::ldexp(1.0L, s); } }
  auto sum = M4{}, term = M4{};
  for (auto i = 0; i < 4; ++i) { sum[i][i] = term[i][i] = 1; }
  for (auto n = 1; n <= 30; ++n) {
    auto next = M4{};
    for (auto i = 0; i < 4; ++i) for (auto k = 0; k < 4; ++k) for (auto j = 0; j < 4; ++j) next[i][j] += term[i][k] * a[k][j] / n;
    term = next;
    for (auto i = 0; i < 4; ++i) for (auto j = 0; j < 4; ++j) sum[i][j] += term[i][j];
  }
  for (auto k = 0; k < s; ++k) {
    auto next = M4{};
    for (auto i = 0; i < 4; ++i) for (auto m = 0; m < 4; ++m) for (auto j = 0; j < 4; ++j) next[i][j] += sum[i][m] * sum[m][j];
    sum = next;
  }
  return sum;
}

// ---------------------------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------------------------
// Independent views of an EMAT tree.
struct View {
  const Phylo_tree& t;
  int L;
  std::vector<std::vector<int>> seq;  // node x column, 4 = absent
  explicit View(const Phylo_tree& tree) : t{tree}, L{tree.num_sites()} {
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

// Log density of the mutation history on the branch above v (present columns only).
auto branch_path_density(const Phylo_tree& t, const View& w, const Matrix& q, int v) -> LD {
  auto p = t.at(v).parent;
  auto t0 = t.at(p).t, t1 = t.at(v).t;
  auto per = std::map<int, std::vector<Mutation>>{};
  for (const auto& m : t.at(v).mutations) { per[m.site].push_back(m); }
  auto out = 0.0L;
  for (auto l = 0; l < w.L; ++l) {
    if (w.seq[v][l] == 4) { continue; }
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

// Reference log target: root prior + path densities + exact coalescent + calibration indicator.
auto log_target(const Phylo_tree& t, const Instance& in) -> LD {
  auto w = View{t};
  auto out = 0.0L;
  for (auto l = 0; l < w.L; ++l) { if (w.seq[t.root][l] != 4) { out += std::log(static_cast<LD>(in.pi[w.seq[t.root][l]])); } }
  for (auto v = 0; v < std::ssize(t); ++v) { if (v != t.root) { out += branch_path_density(t, w, in.q, v); } }
  out += Exact_coalescent_events{coalescent_event_times_of(t)}.calc_log_prior(*in.pop);
  if (!in.cal_taxa.empty()) {
    auto [ok, m] = is_clade(t, in.cal_taxa);
    if (!ok || !(t.at(m).t >= in.cal_lo && t.at(m).t <= in.cal_hi)) { return -std::numeric_limits<LD>::infinity(); }
  }
  return out;
}

// Independent Kingman density (cross-check of the coalescent term).
auto kingman_ref(const Phylo_tree& t, const Instance& in) -> LD {
  struct Ev { double t; int d; };
  auto ev = std::vector<Ev>{};
  for (auto v = 0; v < std::ssize(t); ++v) { ev.push_back({t.at(v).t, t.at(v).is_tip() ? +1 : -1}); }
  for (auto x : in.knots) { ev.push_back({x, 0}); }
  std::ranges::sort(ev, [](const Ev& a, const Ev& b) { return a.t > b.t; });
  auto k = 0;
  auto out = 0.0L;
  for (std::size_t i = 0; i < ev.size(); ++i) {
    if (i > 0 && k >= 2) {
      // N constant on (ev[i].t, ev[i-1].t]: value at the upper end
      out -= static_cast<LD>(k) * (k - 1) / 2 * (ev[i - 1].t - ev[i].t) * std::exp(-static_cast<LD>(in.pop->log_N(ev[i - 1].t)));
    }
    if (ev[i].d == -1) { out -= in.pop->log_N(ev[i].t); --k; }
    else if (ev[i].d == +1) { ++k; }
  }
  return out;
}

// Reference proposal density (choice of X, target and time; no path factor) in tree t.
struct Ref_q {
  LD log_q = -std::numeric_limits<LD>::infinity();
  bool in_shortlist = false;
};
auto ref_log_q(const Phylo_tree& t, const Instance& in, const lrc::Tail& tail, const lrc::Config& cfg, int X, int target,
               double tau) -> Ref_q {
  auto w = View{t};
  auto L = w.L;
  auto V = L - static_cast<int>(tail[0] + tail[1] + tail[2] + tail[3]);
  (void)V;
  auto lambda = 0.0L;
  for (auto l = 0; l < L; ++l) { auto r = index_of(t.ref_sequence[l]); lambda -= in.q[r][r]; }
  // X weights
  auto wsum = 0.0L, wx = 0.0L;
  for (auto v = 0; v < std::ssize(t); ++v) {
    if (v == t.root || t.at(v).parent == t.root) { continue; }
    auto mu = static_cast<double>(lambda) * (t.at(v).t - t.at_parent_of(v).t);
    auto k = static_cast<double>(t.at(v).mutations.size());
    auto dev = mu > 0 ? 2.0 * ((k > 0 ? k * std::log(k / mu) : 0.0) - (k - mu)) : 0.0;
    auto wt = 1.0 + cfg.tension * std::max(0.0, dev);
    wsum += wt;
    if (v == X) { wx = wt; }
  }
  auto P = t.at(X).parent, G = t.at(P).parent;
  auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
  auto in_x_subtree = [&](int v) { for (; v != k_no_node; v = t.at(v).parent) { if (v == X) { return true; } } return false; };
  auto top = [&](int v) { auto p = t.at(v).parent; return p == P ? G : p; };
  const auto& x = w.seq[X];
  auto t_x = t.at(X).t;
  auto H = [&](int v) { auto h = 0; for (auto l = 0; l < L; ++l) { h += x[l] != 4 && w.seq[v][l] != 4 && w.seq[v][l] != x[l]; } return h; };
  auto rank = std::vector<std::pair<double, int>>{};
  for (auto v = 0; v < std::ssize(t); ++v) {
    if (v == P || v == t.root || in_x_subtree(v)) { continue; }
    auto up = top(v);
    if (t.at(up).t >= t_x) { continue; }
    rank.emplace_back(std::min(cfg.cost * H(up) + static_cast<double>(lambda) * (t_x - t.at(up).t),
                               cfg.cost * H(v) + static_cast<double>(lambda) * std::max(0.0, t_x - t.at(v).t)), v);
  }
  std::ranges::sort(rank);
  auto list = std::vector<int>{};
  for (auto [c, v] : rank) { if (v != S) { list.push_back(v); if (std::ssize(list) == cfg.shortlist) { break; } } }
  auto out = Ref_q{};
  out.in_shortlist = std::ranges::find(list, target) != list.end();
  if (!out.in_shortlist) { return out; }
  // Skeleton lineages for the insertion weight: tips and coalescences other than P.
  auto tips = std::vector<double>{}, coal = std::vector<double>{};
  for (auto v = 0; v < std::ssize(t); ++v) { if (t.at(v).is_tip()) { tips.push_back(t.at(v).t); } else if (v != P) { coal.push_back(t.at(v).t); } }
  auto youngest = *std::ranges::max_element(tips);
  auto lineages = [&](double u) {  // skeleton lineages just older than u
    auto k = 0;
    for (auto a : tips) { k += a >= u; }
    for (auto a : coal) { k -= a >= u; }
    return k;
  };
  auto insertion = [&](double tm) -> LD {
    auto bp = std::vector<double>{youngest, tm};
    for (auto a : tips) { if (a < youngest && a > tm) { bp.push_back(a); } }
    for (auto a : coal) { if (a > tm && a < youngest) { bp.push_back(a); } }
    for (auto a : in.knots) { if (a > tm && a < youngest) { bp.push_back(a); } }
    std::ranges::sort(bp, std::greater<>{});
    bp.erase(std::unique(bp.begin(), bp.end()), bp.end());
    auto area = 0.0L;
    for (std::size_t i = 1; i < bp.size(); ++i) {
      auto k = std::max(0, lineages(bp[i - 1]) - 1);
      area += static_cast<LD>(k) * (bp[i - 1] - bp[i]) * std::exp(-static_cast<LD>(in.pop->log_N(bp[i - 1])));
    }
    return -static_cast<LD>(in.pop->log_N(tm)) - area;
  };
  auto mass = [&](int v, bool want_density, double tm, LD& density) -> LD {
    auto up = top(v);
    const auto& ru = w.seq[up];
    const auto& rv = w.seq[v];
    for (auto l = 0; l < L; ++l) { if (ru[l] == 4 && x[l] != 4) { return -std::numeric_limits<LD>::infinity(); } }
    auto t0 = t.at(up).t, t1 = t.at(v).t;
    auto hi = std::min(t1, t_x);
    if (!(t0 < hi) || !(t1 > t0)) { return -std::numeric_limits<LD>::infinity(); }
    auto P1 = expm_ref(in.q, t1 - t0);
    auto z1 = 0.0L;
    for (auto l = 0; l < L; ++l) { if (rv[l] != 4) { z1 += std::log(P1[ru[l]][rv[l]]); } }
    auto cut = std::vector<double>{};
    for (auto k = 0; k <= cfg.bins; ++k) { cut.push_back(k == cfg.bins ? hi : t0 + (hi - t0) * k / cfg.bins); }
    auto logw = std::vector<LD>{};
    for (auto k = 0; k < cfg.bins; ++k) {
      auto mid = 0.5 * (cut[k] + cut[k + 1]);
      auto a = expm_ref(in.q, mid - t0), b = expm_ref(in.q, t1 - mid), c = expm_ref(in.q, t_x - mid);
      auto v2 = insertion(mid) - z1;
      for (auto l = 0; l < L; ++l) {
        if (rv[l] == 4 && x[l] == 4) { continue; }
        auto s = 0.0L;
        for (auto j = 0; j < 4; ++j) { s += a[ru[l]][j] * (rv[l] == 4 ? 1 : b[j][rv[l]]) * (x[l] == 4 ? 1 : c[j][x[l]]); }
        v2 += std::log(s);
      }
      logw.push_back(v2);
    }
    auto best = *std::ranges::max_element(logw);
    auto sum = 0.0L;
    for (auto k = 0; k < cfg.bins; ++k) { sum += std::exp(logw[k] - best) * (cut[k + 1] - cut[k]); }
    auto norm = best + std::log(sum);
    if (want_density) {
      density = -std::numeric_limits<LD>::infinity();
      if (tm > cut.front() && tm < cut.back()) {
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
    auto m = mass(v, v == target, tau, d);
    norms.push_back(m);
    if (v == target) { mine = m; dens = d; }
  }
  auto best = *std::ranges::max_element(norms);
  auto sum = 0.0L;
  for (auto m : norms) { if (std::isfinite(m)) { sum += std::exp(m - best); } }
  out.log_q = std::log(wx / wsum) + mine - (best + std::log(sum)) + dens;
  return out;
}

// log Z over the affected segments, with explicit sequences (bottom nodes s1, s2 of the two-branch junction).
auto ref_log_z(const Phylo_tree& t, const Instance& in, int X, int other_bottom) -> LD {
  // Junction P = parent(X), children X and S; merged branch above `other_bottom` (its top is its parent).
  auto w = View{t};
  auto P = t.at(X).parent, G = t.at(P).parent;
  auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
  auto G2 = t.at(other_bottom).parent;
  auto a = expm_ref(in.q, t.at(P).t - t.at(G).t), b = expm_ref(in.q, t.at(S).t - t.at(P).t), c = expm_ref(in.q, t.at(X).t - t.at(P).t);
  auto m = expm_ref(in.q, t.at(other_bottom).t - t.at(G2).t);
  auto out = 0.0L;
  for (auto l = 0; l < w.L; ++l) {
    auto g = w.seq[G][l], s = w.seq[S][l], x = w.seq[X][l], g2 = w.seq[G2][l], s2 = w.seq[other_bottom][l];
    if (!(s == 4 && x == 4)) {
      auto sum = 0.0L;
      for (auto j = 0; j < 4; ++j) { sum += a[g][j] * (s == 4 ? 1 : b[j][s]) * (x == 4 ? 1 : c[j][x]); }
      out += std::log(sum);
    }
    if (s2 != 4) { out += std::log(m[g2][s2]); }
  }
  return out;
}

auto subtree_of(const Phylo_tree& t, int v) -> std::set<int> {
  auto out = std::set<int>{};
  auto go = [&](auto&& self, int u) -> void { out.insert(u); for (auto c : t.at(u).children) { self(self, c); } };
  go(go, v);
  return out;
}

struct Tally {
  std::map<std::string, long> n;
  double worst = 0;
  long checked = 0, failed = 0;
  void add(const std::string& k) { ++n[k]; }
};

// Full identity for one complete proposal.  Returns the absolute error.
auto identity_error(const Phylo_tree& s, const lrc::Proposal& p, const Instance& in, const lrc::Tail& tail,
                    const lrc::Config& cfg) -> double {
  const auto& c = *p.candidate;
  auto lt_new = log_target(c, in), lt_old = log_target(s, in);
  auto ws = View{s}, wc = View{c};
  // Affected path densities.  In s: branches above P, S, X and S2 (merged G2->S2).  In s': above S, P, S2, X.
  auto f_old = branch_path_density(s, ws, in.q, p.P) + branch_path_density(s, ws, in.q, p.S) +
               branch_path_density(s, ws, in.q, p.X) + branch_path_density(s, ws, in.q, p.S2);
  auto f_new = branch_path_density(c, wc, in.q, p.S) + branch_path_density(c, wc, in.q, p.P) +
               branch_path_density(c, wc, in.q, p.S2) + branch_path_density(c, wc, in.q, p.X);
  auto z_old = ref_log_z(s, in, p.X, p.S2);
  auto z_new = ref_log_z(c, in, p.X, p.S);
  auto q_fwd = ref_log_q(s, in, tail, cfg, p.X, p.S2, p.tau);
  auto q_rev = ref_log_q(c, in, tail, cfg, p.X, p.S, p.t_old);
  if (!q_fwd.in_shortlist) { fail("drawn target outside the reference shortlist"); }
  if (!q_rev.in_shortlist) { fail("complete proposal whose reverse is outside the reference shortlist"); }
  auto expected = (lt_new - lt_old) + (q_rev.log_q + f_old - z_old) - (q_fwd.log_q + f_new - z_new);
  return static_cast<double>(std::abs(expected - p.log_r));
}

auto make_model(const Instance& in, const lrc::Tail& tail, const Phylo_tree& t) -> lrc::Model {
  auto m = lrc::Model{};
  m.q = in.q;
  m.tail = tail;
  m.knots = in.knots;
  m.gamma = in.gamma;
  if (!in.cal_taxa.empty()) {
    m.calibrations = &in.cal;
    m.anchors = bind_calibrations_ignoring_times(in.cal, t);
  }
  return m;
}

auto scenarios() -> std::vector<Scenario> {
  auto v = std::vector<Scenario>{};
  auto a = Scenario{"basic5"};
  a.cfg.bins = 8;
  v.push_back(a);
  auto b = Scenario{"tail_hetero_missing6", 6, 10, {1, 0, 1, 1}, 0.4, 1.0, true, 3, 0.15, 0.0, false};
  b.cfg.shortlist = 3;
  b.cfg.bins = 6;
  v.push_back(b);
  auto c = Scenario{"fast_puremiss_cal4", 4, 8, {0, 0, 0, 0}, 3.0, 1.0, false, 2, 0.1, 0.15, true};
  c.cfg.bins = 5;
  v.push_back(c);
  auto d = Scenario{"slow_private7", 7, 20, {1, 0, 1, 0}, 0.15, 1.0, true, 2, 0.05, 0.0, false};
  d.cfg.shortlist = 4;
  d.cfg.bins = 4;
  d.cfg.cost = 2.0;
  v.push_back(d);
  auto e = Scenario{"perday_scale5", 5, 12, {1, 1, 0, 0}, 0.3, 3.0e7, false, 2, 0.1, 0.0, false};
  e.cfg.bins = 7;
  e.pop = 1.0;
  v.push_back(e);
  auto f = Scenario{"uniformX_k1", 5, 10, {0, 0, 0, 0}, 1.0, 1.0, true, 1, 0.0, 0.0, false};
  f.cfg.tension = 0;
  f.cfg.shortlist = 1;
  f.cfg.bins = 3;
  v.push_back(f);
  return v;
}

// ---------------------------------------------------------------------------------------------------------------
auto run_identity(int states, int draws, std::uint64_t seed, const lrc::Faults& faults, bool enumerate) -> int {
  auto failures = 0L;
  auto total_checked = 0L;
  for (const auto& sc : scenarios()) {
    auto g = lrc::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    auto tally = Tally{};
    for (auto st = 0; st < states; ++st) {
      auto in = random_instance(sc, g);
      setup_calibration(sc, in);
      auto tail = lrc::Tail{};
      auto s = draw_state(sc, in, g, tail);
      if (st == 0) {
        auto e = std::abs(kingman_ref(s, in) - static_cast<LD>(Exact_coalescent_events{coalescent_event_times_of(s)}.calc_log_prior(*in.pop)));
        if (e > 1e-8) { fail("independent Kingman density disagrees with Exact_coalescent_events"); }
      }
      auto m = make_model(in, tail, s);
      auto check = [&](const lrc::Proposal& p) {
        tally.add(p.stop == 0 ? "complete" : "stop" + std::to_string(p.stop));
        if (p.stop == lrc::k_invalid) { fail(sc.name + ": invalid proposal " + p.reason); }
        if (p.stop == lrc::k_reverse_shortlist) {
          auto c = ref_log_q(s, in, tail, sc.cfg, p.X, p.S2, p.tau);
          (void)c;
        }
        if (p.stop != 0) { return; }
        auto opt_rev = lrc::log_q(*p.candidate, m, sc.cfg, p.X, p.S, p.t_old);
        (void)opt_rev;
        auto err = identity_error(s, p, in, tail, sc.cfg);
        ++tally.checked;
        tally.worst = std::max(tally.worst, err);
        if (!(err < 1e-7)) { ++tally.failed; }
      };
      auto opt = lrc::Options{};
      opt.faults = faults;
      for (auto k = 0; k < draws; ++k) { check(lrc::propose(s, m, sc.cfg, g, opt)); }
      if (enumerate) {
        // Every selectable X, every branch of the pruned tree, three times per branch.
        for (auto X = 0; X < std::ssize(s); ++X) {
          if (X == s.root || s.at(X).parent == s.root) { continue; }
          auto sub = subtree_of(s, X);
          auto P = s.at(X).parent;
          for (auto v = 0; v < std::ssize(s); ++v) {
            if (v == s.root || v == P || sub.contains(v)) { continue; }
            auto top = s.at(v).parent == P ? s.at(P).parent : s.at(v).parent;
            auto hi = std::min(s.at(v).t, s.at(X).t);
            auto lo = s.at(top).t;
            for (auto f : {0.17, 0.5, 0.83}) {
              auto e = opt;
              e.fixed_x = X;
              e.fixed_target = v;
              e.fixed_tau = lo + f * (hi - lo);
              if (!(hi > lo)) { e.fixed_tau = lo; }
              auto p = lrc::propose(s, m, sc.cfg, g, e);
              // Reference shortlist membership must agree with the stop code.
              auto r = ref_log_q(s, in, tail, sc.cfg, X, v, *e.fixed_tau);
              auto s_sib = s.at(P).children[0] == X ? s.at(P).children[1] : s.at(P).children[0];
              if (v != s_sib && !r.in_shortlist && p.stop != lrc::k_no_target) { fail(sc.name + ": target outside the shortlist accepted"); }
              tally.add(std::string{"enum_"} + (p.stop == 0 ? "complete" : "stop" + std::to_string(p.stop)));
              if (p.stop == 0) {
                if (!(std::abs(static_cast<double>(r.log_q - p.q_fwd)) < 1e-7)) {
                  fail(sc.name + ": forward density " + std::to_string(static_cast<double>(r.log_q)) + " vs " +
                       std::to_string(static_cast<double>(p.q_fwd)));
                }
                auto err = identity_error(s, p, in, tail, sc.cfg);
                ++tally.checked;
                tally.worst = std::max(tally.worst, err);
                if (!(err < 1e-7)) { ++tally.failed; }
              }
            }
          }
        }
      }
    }
    std::cout << "identity " << sc.name << " checked " << tally.checked << " failed " << tally.failed << " worst "
              << std::setprecision(3) << tally.worst;
    for (const auto& [k, n] : tally.n) { std::cout << ' ' << k << '=' << n; }
    std::cout << '\n';
    failures += tally.failed;
    total_checked += tally.checked;
  }
  std::cout << "identity total_checked " << total_checked << " failed " << failures << '\n';
  return failures == 0 ? 0 : 1;
}

// Numerical integration of each branch density and of the total proposal probability over X and targets.
auto run_normal(int states, std::uint64_t seed) -> int {
  auto worst = 0.0;
  auto count = 0;
  for (const auto& sc : scenarios()) {
    auto g = lrc::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    for (auto st = 0; st < states; ++st) {
      auto in = random_instance(sc, g);
      setup_calibration(sc, in);
      auto tail = lrc::Tail{};
      auto s = draw_state(sc, in, g, tail);
      auto m = make_model(in, tail, s);
      for (auto X = 0; X < std::ssize(s); ++X) {
        if (X == s.root || s.at(X).parent == s.root) { continue; }
        auto sub = subtree_of(s, X);
        auto P = s.at(X).parent;
        auto total = 0.0L;
        for (auto v = 0; v < std::ssize(s); ++v) {
          if (v == s.root || v == P || sub.contains(v)) { continue; }
          auto top = s.at(v).parent == P ? s.at(P).parent : s.at(v).parent;
          auto lo = s.at(top).t, hi = std::min(s.at(v).t, s.at(X).t);
          if (!(hi > lo)) { continue; }
          // q(X, v, tau) without the X factor, integrated over tau by the midpoint rule.
          auto steps = 50 * sc.cfg.bins;  // sub-intervals aligned with the bins
          auto integral = 0.0L;
          auto any = false;
          for (auto i = 0; i < steps; ++i) {
            auto tau = lo + (hi - lo) * (i + 0.5) / steps;
            auto lq = lrc::log_q(s, m, sc.cfg, X, v, tau);
            if (!std::isfinite(lq)) { continue; }
            any = true;
            integral += std::exp(lq) * (hi - lo) / steps;
          }
          if (any) { total += integral; }
        }
        // Remove the X factor: compare with w(X)/sum w.
        auto w = lrc::Columns{s, tail};
        auto lambda = lrc::lambda_of(in.q, w);
        auto [wx, wsum] = lrc::x_weights(s, lambda, sc.cfg.tension);
        auto expect = wx[X] / wsum;
        if (total > 0) {
          auto err = std::abs(static_cast<double>(total / expect) - 1.0);
          worst = std::max(worst, err);
          ++count;
          if (err > 1e-6) { fail(sc.name + ": proposal mass " + std::to_string(static_cast<double>(total / expect))); }
        }
      }
    }
  }
  std::cout << "normal cases " << count << " worst_relative_error " << worst << '\n';
  return 0;
}

// Endpoint-conditioned paths against expm-based expectations.
auto run_bridge(int reps, std::uint64_t seed) -> int {
  auto g = lrc::Engine{seed};
  auto sc = Scenario{};
  auto bad = 0;
  auto cases = 0;
  for (auto rate : {0.05, 0.7, 4.0}) {
    sc.rate = rate;
    auto in = random_instance(sc, g);
    for (auto a = 0; a < 4; ++a) {
      for (auto b = 0; b < 4; ++b) {
        auto len = 1.0;
        auto P = expm_ref(in.q, len);
        // Expected jump count and probability of an empty path (a == b), by quadrature of the expm derivative.
        auto steps = 2000;
        auto en = 0.0L, efirst = 0.0L;
        for (auto i = 0; i < steps; ++i) {
          auto u = len * (i + 0.5) / steps;
          auto A = expm_ref(in.q, u), B = expm_ref(in.q, len - u);
          for (auto x = 0; x < 4; ++x) for (auto y = 0; y < 4; ++y) if (x != y) en += A[a][x] * in.q[x][y] * B[y][b] * len / steps;
          for (auto y = 0; y < 4; ++y) if (y != a) efirst += u * std::exp(static_cast<LD>(in.q[a][a]) * u) * in.q[a][y] * B[y][b] * len / steps;
        }
        en /= P[a][b];
        efirst /= P[a][b];  // E[first jump time; first jump exists]
        auto p_empty = a == b ? std::exp(static_cast<LD>(in.q[a][a]) * len) / P[a][a] : 0.0L;
        auto smp = b15ctmc::sample(in.q, len, a, b, static_cast<std::size_t>(reps), g);
        auto sn = 0.0L, sn2 = 0.0L, sf = 0.0L, sf2 = 0.0L;
        auto nonempty = static_cast<LD>(smp.size());
        for (const auto& [i, path] : smp) {
          auto k = static_cast<LD>(path.size());
          sn += k; sn2 += k * k;
          sf += path.front().time; sf2 += path.front().time * path.front().time;
          if (path.back().to != b || path.front().from != a) { fail("bridge endpoints"); }
          for (std::size_t j = 1; j < path.size(); ++j) {
            if (path[j].from != path[j - 1].to || !(path[j].time > path[j - 1].time)) { fail("bridge order"); }
          }
        }
        auto mean_n = sn / reps, var_n = sn2 / reps - mean_n * mean_n;
        auto z_n = (mean_n - en) / std::sqrt(var_n / reps + 1e-300L);
        auto mean_f = sf / reps, var_f = sf2 / reps - mean_f * mean_f;
        auto z_f = (mean_f - efirst) / std::sqrt(var_f / reps + 1e-300L);
        auto z_e = 0.0L;
        if (a == b) {
          auto pe = 1 - nonempty / reps;
          z_e = (pe - p_empty) / std::sqrt(p_empty * (1 - p_empty) / reps + 1e-300L);
        }
        ++cases;
        auto ok = std::abs(z_n) < 4.5 && std::abs(z_f) < 4.5 && std::abs(z_e) < 4.5;
        bad += !ok;
        std::cout << "bridge rate " << rate << ' ' << a << "->" << b << " E[N] " << std::setprecision(6) << static_cast<double>(en)
                  << " mean " << static_cast<double>(mean_n) << " z " << std::setprecision(3) << static_cast<double>(z_n)
                  << " first z " << static_cast<double>(z_f) << " empty z " << static_cast<double>(z_e) << (ok ? "" : " FAIL") << '\n';
      }
    }
  }
  std::cout << "bridge cases " << cases << " beyond_4.5sd " << bad << '\n';
  return bad == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------
// Stationarity: statistics of joint generative draws after k LR steps against independent generative draws.
auto topology_key(const Phylo_tree& t) -> std::string {
  auto go = [&](auto&& self, int v) -> std::string {
    if (t.at(v).is_tip()) { return t.at(v).name; }
    auto a = self(self, t.at(v).children[0]), b = self(self, t.at(v).children[1]);
    if (b < a) { std::swap(a, b); }
    return "(" + a + "," + b + ")";
  };
  return go(go, t.root);
}
auto stats(const Phylo_tree& t) -> std::vector<double> {
  auto n = (std::ssize(t) + 1) / 2;
  auto tip = [&](int i) { return tip_index(t, "T" + std::to_string(i)); };
  auto anc = [&](int v) { auto a = std::vector<int>{}; for (; v != k_no_node; v = t.at(v).parent) { a.push_back(v); } return a; };
  auto mrca2 = [&](int a, int b) { auto x = anc(a); for (auto v : anc(b)) { if (std::ranges::find(x, v) != x.end()) { return v; } } return t.root; };
  auto events = 0.0, len = 0.0, tipev = 0.0, zero_tips = 0.0;
  for (auto v = 0; v < std::ssize(t); ++v) {
    if (v == t.root) { continue; }
    events += t.at(v).mutations.size();
    len += t.at(v).t - t.at_parent_of(v).t;
    if (t.at(v).is_tip()) { tipev += t.at(v).mutations.size(); zero_tips += t.at(v).mutations.empty(); }
  }
  auto m01 = mrca2(tip(0), tip(1)), m02 = mrca2(tip(0), tip(2)), m12 = mrca2(tip(1), tip(n - 1));
  auto p0 = t.at(tip(0)).parent;
  auto cherry01 = t.at(tip(0)).parent == t.at(tip(1)).parent ? 1.0 : 0.0;
  auto sib0 = t.at(p0).children[0] == tip(0) ? t.at(p0).children[1] : t.at(p0).children[0];
  return {t.at(m01).t, t.at(m02).t, t.at(m12).t, events, len, tipev, zero_tips, t.at(p0).t, cherry01,
          static_cast<double>(t.at(sib0).is_tip()), static_cast<double>(t.at(tip(0)).mutations.size())};
}
const char* stat_names[] = {"t_mrca01", "t_mrca02", "t_mrca1n", "events", "length", "tip_events", "zero_tips", "t_parent0",
                            "cherry01", "sib0_tip", "events0"};

auto ks_p(std::vector<double> a, std::vector<double> b) -> double {
  std::ranges::sort(a);
  std::ranges::sort(b);
  auto i = std::size_t{}, j = std::size_t{};
  auto d = 0.0;
  while (i < a.size() && j < b.size()) {
    auto x = std::min(a[i], b[j]);
    while (i < a.size() && a[i] <= x) { ++i; }
    while (j < b.size() && b[j] <= x) { ++j; }
    d = std::max(d, std::abs(static_cast<double>(i) / a.size() - static_cast<double>(j) / b.size()));
  }
  auto ne = static_cast<double>(a.size()) * b.size() / (a.size() + b.size());
  auto lam = (std::sqrt(ne) + 0.12 + 0.11 / std::sqrt(ne)) * d;
  auto p = 0.0;
  for (auto k = 1; k < 100; ++k) { p += 2 * (k % 2 ? 1 : -1) * std::exp(-2 * lam * lam * k * k); }
  return std::clamp(p, 0.0, 1.0);
}
auto chi2_p(const std::map<std::string, long>& a, const std::map<std::string, long>& b) -> std::pair<double, int> {
  auto keys = std::set<std::string>{};
  for (const auto& [k, v] : a) { keys.insert(k); }
  for (const auto& [k, v] : b) { keys.insert(k); }
  auto na = 0.0, nb = 0.0;
  for (const auto& [k, v] : a) { na += v; }
  for (const auto& [k, v] : b) { nb += v; }
  auto x2 = 0.0;
  auto df = -1;
  for (const auto& k : keys) {
    auto x = a.contains(k) ? static_cast<double>(a.at(k)) : 0.0, y = b.contains(k) ? static_cast<double>(b.at(k)) : 0.0;
    if (x + y < 10) { continue; }
    auto ex = (x + y) * na / (na + nb), ey = (x + y) * nb / (na + nb);
    x2 += (x - ex) * (x - ex) / ex + (y - ey) * (y - ey) / ey;
    ++df;
  }
  if (df < 1) { return {1.0, 0}; }
  // Wilson-Hilferty normal approximation of the chi-square upper tail.
  auto z = (std::cbrt(x2 / df) - (1 - 2.0 / (9 * df))) / std::sqrt(2.0 / (9 * df));
  return {0.5 * std::erfc(z / std::sqrt(2.0)), df};
}

auto run_stationary(int samples, int steps, std::uint64_t seed, const lrc::Faults& faults, double alpha) -> int {
  auto tests = 0, rejected = 0;
  auto sc_all = scenarios();
  auto per_test = alpha / (static_cast<double>(sc_all.size()) * (std::size(stat_names) * 2 + 1));
  for (const auto& sc : sc_all) {
    auto g = lrc::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    // One fixed instance (model) per scenario; the data vary with each joint draw.
    auto in = random_instance(sc, g);
    setup_calibration(sc, in);
    auto after = std::vector<std::vector<double>>(std::size(stat_names));
    auto ref = std::vector<std::vector<double>>(std::size(stat_names));
    auto topo_after = std::map<std::string, long>{}, topo_ref = std::map<std::string, long>{};
    auto counts = std::map<std::string, long>{};
    for (auto i = 0; i < samples; ++i) {
      auto tail = lrc::Tail{};
      auto s = draw_state(sc, in, g, tail);
      auto m = make_model(in, tail, s);
      auto opt = lrc::Options{};
      opt.faults = faults;
      for (auto k = 0; k < steps; ++k) {
        auto p = lrc::propose(s, m, sc.cfg, g, opt);
        if (p.stop == lrc::k_invalid) { fail(sc.name + ": invalid " + p.reason); }
        if (p.stop != 0) { counts["stop" + std::to_string(p.stop)]++; continue; }
        auto ok = lrc::accept(p, g);
        counts[ok ? "accept" : "reject"]++;
        if (ok) {
          s = *p.candidate;
          m.anchors = p.anchors;
        }
      }
      auto x = stats(s);
      for (std::size_t j = 0; j < x.size(); ++j) { after[j].push_back(x[j]); }
      topo_after[topology_key(s)]++;
      auto tail2 = lrc::Tail{};
      auto r = draw_state(sc, in, g, tail2);
      auto y = stats(r);
      for (std::size_t j = 0; j < y.size(); ++j) { ref[j].push_back(y[j]); }
      topo_ref[topology_key(r)]++;
    }
    std::cout << "stationary " << sc.name << " samples " << samples << " steps " << steps;
    for (const auto& [k, n] : counts) { std::cout << ' ' << k << '=' << n; }
    std::cout << '\n';
    for (std::size_t j = 0; j < std::size(stat_names); ++j) {
      auto mean = [](const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / v.size(); };
      auto var = [&](const std::vector<double>& v) { auto mu = mean(v); auto s2 = 0.0; for (auto x : v) { s2 += (x - mu) * (x - mu); } return s2 / (v.size() - 1); };
      auto ma = mean(after[j]), mr = mean(ref[j]);
      auto se = std::sqrt(var(after[j]) / after[j].size() + var(ref[j]) / ref[j].size());
      auto z = se > 0 ? (ma - mr) / se : 0.0;
      auto pz = std::erfc(std::abs(z) / std::sqrt(2.0));
      auto pk = ks_p(after[j], ref[j]);
      tests += 2;
      auto rz = pz < per_test, rk = pk < per_test;
      rejected += rz + rk;
      std::cout << "  " << stat_names[j] << " mean_after " << std::setprecision(6) << ma << " mean_ref " << mr << " se " << se
                << " z " << std::setprecision(3) << z << " p_mean " << pz << " p_ks " << pk << (rz || rk ? " REJECT" : "") << '\n';
    }
    auto [pc, df] = chi2_p(topo_after, topo_ref);
    ++tests;
    rejected += pc < per_test;
    std::cout << "  topology classes " << topo_ref.size() << " df " << df << " p_chi2 " << pc << (pc < per_test ? " REJECT" : "") << '\n';
  }
  std::cout << "stationary tests " << tests << " per_test_alpha " << per_test << " (Bonferroni, family " << alpha
            << ") rejected " << rejected << '\n';
  return rejected == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) try {
  auto scope = Local_arena_scope{};
  if (argc < 2) { fail("mode: identity|enumerate|normal|bridge|stationary|negative [args]"); }
  auto mode = std::string{argv[1]};
  auto arg = [&](int i, long d) { return argc > i ? std::stol(argv[i]) : d; };
  auto seed = static_cast<std::uint64_t>(arg(3, 12345));
  if (mode == "identity") { return run_identity(static_cast<int>(arg(2, 40)), 25, seed, {}, false); }
  if (mode == "enumerate") { return run_identity(static_cast<int>(arg(2, 6)), 0, seed, {}, true); }
  if (mode == "normal") { return run_normal(static_cast<int>(arg(2, 2)), seed); }
  if (mode == "bridge") { return run_bridge(static_cast<int>(arg(2, 200000)), seed); }
  if (mode == "stationary") {
    auto steps = static_cast<int>(arg(4, 1));
    return run_stationary(static_cast<int>(arg(2, 20000)), steps, seed, {}, 0.01);
  }
  if (mode == "negative") {
    // Each deliberate error must make the identity check fail.
    auto names = std::vector<std::string>{"drop_reverse_selection", "drop_old_merged_branch", "tamper_tail"};
    auto detected = 0;
    for (std::size_t i = 0; i < names.size(); ++i) {
      auto f = lrc::Faults{};
      if (i == 0) { f.drop_reverse_selection = true; }
      if (i == 1) { f.drop_old_merged_branch = true; }
      if (i == 2) { f.tamper_tail = true; }
      std::cout << "negative control " << names[i] << '\n';
      auto r = run_identity(static_cast<int>(arg(2, 10)), 20, seed, f, false);
      std::cout << "negative control " << names[i] << (r != 0 ? " DETECTED" : " MISSED") << '\n';
      detected += r != 0;
    }
    return detected == static_cast<int>(names.size()) ? 0 : 1;
  }
  if (mode == "negative_stationary") {
    auto f = lrc::Faults{};
    f.drop_reverse_selection = argc > 5 && std::string{argv[5]} == "selection";
    f.drop_old_merged_branch = argc > 5 && std::string{argv[5]} == "merged";
    f.tamper_tail = argc > 5 && std::string{argv[5]} == "tail";
    auto r = run_stationary(static_cast<int>(arg(2, 20000)), static_cast<int>(arg(4, 5)), seed, f, 0.01);
    std::cout << "negative_stationary " << (r != 0 ? "DETECTED" : "MISSED") << '\n';
    return r != 0 ? 0 : 1;
  }
  fail("unknown mode " + mode);
} catch (const std::exception& e) {
  std::cerr << "FAIL exception: " << e.what() << '\n';
  return 2;
}
