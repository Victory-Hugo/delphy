// Small-tree verification of the local block update of `core/local_block_update.h` (the production code) against an
// independent reference built on `lr_reference.h`.  Modes:
//   identity   : explicit-path identity log alpha = log pi(s') - log pi(s) + log q(s|s') - log q(s'|s) for drawn
//                proposals, accepted or not; q includes the selection of J, the time proposal and the conditional
//                density of the block histories
//   enumerate  : the same for every eligible J, every resolution and three times per resolution, and the time
//                proposal density against an independent implementation of its rule
//   normal     : numerical integration of the time proposal density (total mass one for every J)
//   stationary : joint generative draws, k block steps, two-sample comparison with fresh draws
//   stationary_order lr-first|block-first : the same with k steps of a long-range regraft and a block update composed
//                in the given order (the two orders of Run::Boundary_move_order)
//   unit       : multipliers all one give the time proposal (and so W) of the model without multipliers
//   negative   : deliberate errors must fail the identity check
//   negative_stationary : a deliberate error must fail the stationarity check
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "local_block_update.h"
#include "lr_reference.h"

using namespace delphy;
using namespace delphy::lrref;

namespace {

struct Test_faults {
  bool drop_reverse_selection = false;
  bool omit_prior = false;
  bool pool_rates = false;
};

auto scenarios() -> std::vector<Scenario> {
  auto v = std::vector<Scenario>{};
  auto add = [&](Scenario s) { v.push_back(std::move(s)); };
  {
    auto a = Scenario{"b_basic6"};
    a.tips = 6; a.columns = 10;
    add(a);
  }
  {
    auto b = Scenario{"b_tail_hetero_missing7"};
    b.tips = 7; b.columns = 10; b.tail_columns = 3; b.rate = 0.4; b.hetero = true; b.knots = 3; b.missing = 0.15;
    add(b);
  }
  {
    auto c = Scenario{"b_fast_puremiss_cal5"};
    c.tips = 5; c.columns = 8; c.rate = 3.0; c.missing = 0.1; c.pure_missing = 0.15; c.calibration = true;
    add(c);
  }
  {
    auto d = Scenario{"b_perday_scale6"};
    d.tips = 6; d.columns = 12; d.tail_columns = 2; d.rate = 0.3; d.scale = 3.0e7; d.missing = 0.1;
    add(d);
  }
  for (auto kind : {Pop_kind::staircase, Pop_kind::log_linear, Pop_kind::exponential, Pop_kind::constant}) {
    auto g = Scenario{"b_parts2_" + pop_name(kind)};
    g.tips = 6; g.columns = 12; g.tail_columns = 2; g.rate = 0.5; g.hetero = true; g.knots = 3; g.missing = 0.1;
    g.partitions = 2; g.pop_kind = kind; g.calibration = kind == Pop_kind::log_linear || kind == Pop_kind::constant;
    add(g);
  }
  {
    auto h = Scenario{"b_parts3_cal8"};
    h.tips = 8; h.columns = 12; h.tail_columns = 1; h.rate = 0.3; h.hetero = true; h.partitions = 3;
    h.pop_kind = Pop_kind::exponential; h.missing = 0.08; h.calibration = true;
    add(h);
  }
  // Continuous per-column rate multipliers (item 12)
  {
    auto a = Scenario{"b_gamma_basic6"};
    a.tips = 6; a.columns = 10; a.gamma_alpha = 0.5;
    add(a);
  }
  {
    auto b = Scenario{"b_gamma_tail_missing7"};
    b.tips = 7; b.columns = 10; b.tail_columns = 4; b.rate = 0.4; b.hetero = true; b.knots = 3; b.missing = 0.15;
    b.gamma_alpha = 0.8;
    add(b);
  }
  {
    auto c = Scenario{"b_gamma_parts2_cal_tail"};
    c.tips = 6; c.columns = 12; c.tail_columns = 5; c.rate = 0.6; c.partitions = 2; c.gamma_alpha = 0.4;
    c.pop_kind = Pop_kind::log_linear; c.knots = 3; c.missing = 0.1; c.pure_missing = 0.1; c.calibration = true;
    c.tail_nu_scale = 0.2;
    add(c);
  }
  {
    auto d = Scenario{"b_gamma_fast_perday"};
    d.tips = 6; d.columns = 12; d.tail_columns = 3; d.rate = 1.5; d.scale = 3.0e7; d.gamma_alpha = 1.5;
    d.pop_kind = Pop_kind::exponential; d.partitions = 2; d.tail_nu_scale = 0.2;
    add(d);
  }
  return v;
}
auto selected(const std::string& filter) -> std::vector<Scenario> {
  auto out = std::vector<Scenario>{};
  for (auto& s : scenarios()) { if (filter.empty() || s.name.find(filter) != std::string::npos) { out.push_back(s); } }
  return out;
}

auto block_config() -> lblock::Config {
  auto c = lblock::Config{};
  c.bins = 4;
  c.eps = 0.1;
  c.rho = 0.3;
  return c;
}

auto make_block_model(const Scenario& sc, const Instance& in, const lr::Tail& tail, const Phylo_tree& t)
    -> lblock::Model {
  auto m = lblock::Model{};
  for (auto p = 0; p < sc.partitions; ++p) { m.q.push_back(in.gen(p)); }
  if (sc.partitions > 1) { m.partition_for_site = &in.part; }
  m.pop = in.pop.get();
  if (in.kind == Pop_kind::staircase || in.kind == Pop_kind::log_linear) { m.knots = in.knots; }
  m.tail = tail;
  if (not in.cal_taxa.empty()) {
    m.calibrations = &in.cal;
    m.anchors = bind_calibrations_ignoring_times(in.cal, t);
  }
  if (sc.gamma_alpha > 0) {
    m.nu = &in.nu;
    m.tail_stats = std::make_shared<const lr::Tail_stats>(lr::make_tail_stats(t.num_sites(), tail, in.nu));
  }
  return m;
}

// ---------------------------------------------------------------------------------------------------------------
// Independent reference.
auto sibling(const Phylo_tree& t, int v) -> int {
  const auto& p = t.at_parent_of(v);
  return p.left_child() == v ? p.right_child() : p.left_child();
}
auto is_cherry(const Phylo_tree& t, int v) -> bool {
  return not t.at(v).is_tip() && t.at(t.at(v).left_child()).is_tip() && t.at(t.at(v).right_child()).is_tip();
}

// Probability of selecting J in tree t, by summing over every route.
auto ref_selection(const Phylo_tree& t, const std::vector<int>& calibration_nodes, double rho, int J) -> LD {
  auto internal = 0;
  for (auto v = 0; v < std::ssize(t); ++v) { internal += v != t.root && not t.at(v).is_tip(); }
  auto anchors = std::set<int>{calibration_nodes.begin(), calibration_nodes.end()};
  auto eff = anchors.empty() ? 0.0L : static_cast<LD>(rho);
  auto p = (1 - eff) / internal;
  for (auto c : anchors) {
    if (c == t.root) { continue; }
    if (t.at(c).parent == J) { p += eff / anchors.size() * 0.5L; }
    if (sibling(t, c) == J) { p += eff / anchors.size() * 0.5L; }
  }
  return p;
}

// Block around J in the original tree: U, P, the three roots and which roots are cherries.
struct Ref_block {
  int J, U, P;
  std::array<int, 3> roots;
  std::array<bool, 3> cherry;
};
auto ref_block(const Phylo_tree& t, int J) -> Ref_block {
  auto b = Ref_block{};
  b.J = J;
  b.U = t.at(J).parent;
  b.P = t.at(b.U).parent;
  b.roots = {t.at(J).left_child(), t.at(J).right_child(), sibling(t, J)};
  for (auto i = 0; i < 3; ++i) { b.cherry[i] = is_cherry(t, b.roots[i]); }
  return b;
}

// log Z of the block with root `outside` hanging from U and J at time tj; the exterior comes from the view w of a
// tree with the same exterior.  Hidden states enumerated explicitly.
auto ref_log_z(const Phylo_tree& t, const View& w, const Instance& in, const Ref_block& b, int outside, double tj)
    -> LD {
  auto tu = t.at(b.U).t, tp = t.at(b.P).t;
  auto under_j = std::vector<int>{};
  auto oi = -1;
  for (auto i = 0; i < 3; ++i) { if (b.roots[i] == outside) { oi = i; } else { under_j.push_back(i); } }
  auto out = 0.0L;
  for (auto l = 0; l < w.L; ++l) {
    auto q = in.col_q(l);
    // Absent flags of the block nodes in the new configuration
    auto root_absent = std::array<bool, 3>{};
    for (auto i = 0; i < 3; ++i) {
      auto v = b.roots[i];
      if (b.cherry[i]) {
        root_absent[i] = w.seq[t.at(v).left_child()][l] == 4 && w.seq[t.at(v).right_child()][l] == 4;
      } else {
        root_absent[i] = w.seq[v][l] == 4;
      }
    }
    auto j_absent = root_absent[under_j[0]] && root_absent[under_j[1]];
    auto u_absent = j_absent && root_absent[oi];
    if (u_absent) { continue; }
    auto p_state = w.seq[b.P][l];
    if (p_state == 4) { fail("exterior parent absent with the block present"); }
    auto Pu = expm_ref(q, 1.0, tu - tp), Pj = expm_ref(q, 1.0, tj - tu);
    auto sum = 0.0L;
    for (auto su = 0; su < 4; ++su) {
      auto wu = Pu[p_state][su];
      // root factor given its parent's state
      auto root_factor = [&](int i, int parent_state, double parent_t) -> LD {
        if (root_absent[i]) { return 1; }
        auto v = b.roots[i];
        auto P1 = expm_ref(q, 1.0, t.at(v).t - parent_t);
        if (not b.cherry[i]) { return P1[parent_state][w.seq[v][l]]; }
        auto a = t.at(v).left_child(), c = t.at(v).right_child();
        auto Pa = expm_ref(q, 1.0, t.at(a).t - t.at(v).t), Pc = expm_ref(q, 1.0, t.at(c).t - t.at(v).t);
        auto s = 0.0L;
        for (auto x = 0; x < 4; ++x) {
          auto fa = w.seq[a][l] == 4 ? 1.0L : Pa[x][w.seq[a][l]];
          auto fc = w.seq[c][l] == 4 ? 1.0L : Pc[x][w.seq[c][l]];
          s += P1[parent_state][x] * fa * fc;
        }
        return s;
      };
      auto wo = root_factor(oi, su, tu);
      auto wj = 1.0L;
      if (not j_absent) {
        wj = 0;
        for (auto sj = 0; sj < 4; ++sj) {
          wj += Pj[su][sj] * root_factor(under_j[0], sj, tj) * root_factor(under_j[1], sj, tj);
        }
      }
      sum += wu * wo * wj;
    }
    out += std::log(sum);
  }
  return out;
}

// Tree t with root `outside` moved under U and J at time tj (topology and times only).
auto ref_rewire(const Phylo_tree& t, const Ref_block& b, int outside, double tj) -> Phylo_tree {
  auto c = t;
  auto old_out = sibling(t, b.J);
  if (outside != old_out) {
    auto& jn = c.at(b.J);
    auto& un = c.at(b.U);
    for (auto& ch : jn.children) { if (ch == outside) { ch = old_out; } }
    for (auto& ch : un.children) { if (ch == old_out) { ch = outside; } }
    c.at(outside).parent = b.U;
    c.at(old_out).parent = b.J;
  }
  c.at(b.J).t = tj;
  return c;
}

// W(outside, tj) = log Z + exact Kingman density of the tree with J at tj (other times fixed).
auto ref_w(const Phylo_tree& t, const View& w, const Instance& in, const Ref_block& b, int outside, double tj) -> LD {
  return ref_log_z(t, w, in, b, outside, tj) + kingman_ref(ref_rewire(t, b, outside, tj), in);
}

// Time proposal of the block around J (defined on the original tree t), log density of (outside, tj).
auto ref_log_q_time(const Phylo_tree& t, const Instance& in, const lblock::Config& cfg, int J, int outside, double tj)
    -> LD {
  auto w = View{t};
  auto b = ref_block(t, J);
  auto tu = t.at(b.U).t;
  auto breaks = std::vector<double>{};
  for (auto v = 0; v < std::ssize(t); ++v) { if (v != J) { breaks.push_back(t.at(v).t); } }
  if (in.kind == Pop_kind::staircase || in.kind == Pop_kind::log_linear) {
    for (auto x : in.knots) { breaks.push_back(x); }
  }
  struct Seg { int outside; double lo, hi; LD logm; };
  auto seg = std::vector<Seg>{};
  for (auto i = 0; i < 3; ++i) {
    auto o = b.roots[i];
    auto hi = std::numeric_limits<double>::infinity();
    for (auto k = 0; k < 3; ++k) { if (k != i) { hi = std::min(hi, t.at(b.roots[k]).t); } }
    // Equal-width points between U and the younger bound, plus every breakpoint inside
    auto pts = std::vector<double>{tu, hi};
    for (auto j = 1; j < cfg.bins; ++j) {
      // the production splits ages; the same points in times
      auto la = -hi, ha = -tu;
      pts.push_back(-(la + (ha - la) * j / cfg.bins));
    }
    for (auto x : breaks) { if (x > tu && x < hi) { pts.push_back(x); } }
    std::ranges::sort(pts);
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
    for (std::size_t k = 1; k < pts.size(); ++k) {
      auto mid = std::midpoint(-pts[k], -pts[k - 1]);
      seg.push_back({o, pts[k - 1], pts[k], ref_w(t, w, in, b, o, -mid) + std::log(static_cast<LD>(pts[k] - pts[k - 1]))});
    }
  }
  auto best = k_ninf;
  for (const auto& s : seg) { best = std::max(best, s.logm); }
  auto z = 0.0L;
  for (const auto& s : seg) { z += std::exp(s.logm - best); }
  auto total = 0.0L, mine = k_ninf;
  auto masses = std::vector<LD>{};
  for (const auto& s : seg) {
    auto hi = std::numeric_limits<double>::infinity();
    for (auto k = 0; k < 3; ++k) { if (b.roots[k] != s.outside) { hi = std::min(hi, t.at(b.roots[k]).t); } }
    auto m = (1 - static_cast<LD>(cfg.eps)) * std::exp(s.logm - best) / z +
             static_cast<LD>(cfg.eps) * (s.hi - s.lo) / (3 * (hi - tu));
    masses.push_back(m);
    total += m;
  }
  for (std::size_t k = 0; k < seg.size(); ++k) {
    // Segments are half-open in age: [age_lo, age_hi), i.e. (time_lo, time_hi] in time
    if (seg[k].outside == outside && seg[k].lo < tj && tj <= seg[k].hi) {
      mine = std::log(masses[k] / total / (seg[k].hi - seg[k].lo));
    }
  }
  return mine;
}

// Conditional log density of the block histories of tree c given its exterior: sum of the explicit path densities
// of the block branches (with the hidden states read from c) minus log Z.
auto ref_history(const Phylo_tree& c, const Instance& in, const Ref_block& b) -> LD {
  auto w = View{c};
  auto nodes = std::vector<int>{b.U, b.J};
  for (auto i = 0; i < 3; ++i) {
    nodes.push_back(b.roots[i]);
    if (b.cherry[i]) {
      nodes.push_back(c.at(b.roots[i]).left_child());
      nodes.push_back(c.at(b.roots[i]).right_child());
    }
  }
  auto f = 0.0L;
  for (auto v : nodes) { f += branch_path_density(c, w, in, v); }
  return f - ref_log_z(c, w, in, b, sibling(c, b.J), c.at(b.J).t);
}

auto identity_error(const Phylo_tree& s, const lblock::Proposal& p, const Instance& in, const lblock::Model& m,
                    const lblock::Config& cfg) -> double {
  const auto& c = *p.candidate;
  auto J = p.pick.j;
  auto b = ref_block(s, J);
  auto lt_new = log_target(c, in), lt_old = log_target(s, in);
  auto sel_fwd = ref_selection(s, m.anchors, cfg.rho, J);
  auto sel_rev = ref_selection(c, m.anchors, cfg.rho, J);
  auto q_fwd = ref_log_q_time(s, in, cfg, J, sibling(c, J), c.at(J).t);
  auto q_rev = ref_log_q_time(c, in, cfg, J, sibling(s, J), s.at(J).t);
  auto h_fwd = ref_history(c, in, b), h_rev = ref_history(s, in, b);
  auto expected = (lt_new - lt_old) + (std::log(sel_rev) + q_rev + h_rev) - (std::log(sel_fwd) + q_fwd + h_fwd);
  return static_cast<double>(std::abs(expected - p.log_alpha));
}

struct Tally {
  std::map<std::string, long> n;
  double worst = 0;
  long checked = 0, failed = 0;
};

auto run_identity(const std::string& filter, int states, int draws, std::uint64_t seed, const Test_faults& faults,
                  bool enumerate) -> int {
  auto failures = 0L, total = 0L;
  auto cfg = block_config();
  for (const auto& sc : selected(filter)) {
    auto g = lr::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    auto tally = Tally{};
    for (auto st = 0; st < states; ++st) {
      auto in = random_instance(sc, g);
      setup_calibration(sc, in);
      auto tail = lr::Tail{};
      auto s = draw_state(sc, in, g, tail);
      auto m = make_block_model(sc, in, tail, s);
      auto streams = lblock::Streams{lr::Engine{g()}, lr::Engine{g()}, lr::Engine{g()}};
      auto opt = lblock::Options{};
      opt.always_write = true;
      opt.score = true;
      auto check = [&](const lblock::Proposal& p) {
        tally.n[p.stop == 0 ? (p.accepted ? "accept" : "reject") : "stop" + std::to_string(p.stop)]++;
        if (p.stop != 0) { return; }
        if (std::abs(static_cast<double>(p.history.raw - p.history.conditional - p.history.log_z)) > 1e-6) {
          fail(sc.name + ": production path identity");
        }
        auto err = identity_error(s, p, in, m, cfg);
        ++tally.checked;
        tally.worst = std::max(tally.worst, err);
        if (not(err < 1e-7)) { ++tally.failed; }
      };
      for (auto k = 0; k < draws; ++k) { check(lblock::propose(s, m, cfg, streams, opt, faults)); }
      if (enumerate) {
        auto sel = lblock::Selection{s, m.anchors, cfg.rho};
        for (auto J = 0; J < std::ssize(s); ++J) {
          if (sel.status(s, J) != lblock::k_none) { continue; }
          auto mp = lblock::map_block(s, sel, J);
          auto f = lblock::Frame{s, m, mp};
          auto q = lblock::Time_proposal{f, m, cfg};
          auto mass = 0.0L;
          for (const auto& sg : q.seg) { mass += sg.mass; }
          if (std::abs(static_cast<double>(mass) - 1) > 1e-12) { fail(sc.name + ": proposal mass"); }
          for (auto r = 0; r < 3; ++r) {
            auto lo = f.lo(r), hi = f.age[1];
            for (auto fr : {0.13, 0.5, 0.91}) {
              auto age = lo + fr * (hi - lo);
              auto lq = q.logq(r, age);
              auto rq = ref_log_q_time(s, in, cfg, J, mp.node[lblock::outer(r)], -age);
              if (std::abs(static_cast<double>(lq - rq)) > 1e-7) {
                fail(sc.name + ": time proposal density " + std::to_string(static_cast<double>(lq)) + " vs " +
                     std::to_string(static_cast<double>(rq)));
              }
              ++tally.n["enum_density"];
            }
          }
          // Complete proposals with this J from the production code
          for (auto k = 0; k < 6; ++k) {
            auto o = opt;
            o.fixed_j = J;
            check(lblock::propose(s, m, cfg, streams, o, faults));
          }
        }
      }
    }
    std::cout << "identity " << sc.name << " checked " << tally.checked << " failed " << tally.failed << " worst "
              << std::setprecision(3) << tally.worst;
    for (const auto& [k, n] : tally.n) { std::cout << ' ' << k << '=' << n; }
    std::cout << '\n';
    failures += tally.failed;
    total += tally.checked;
  }
  std::cout << "identity total_checked " << total << " failed " << failures << '\n';
  return failures == 0 && total > 0 ? 0 : 1;
}

auto run_normal(const std::string& filter, int states, std::uint64_t seed) -> int {
  auto cfg = block_config();
  auto worst = 0.0;
  auto count = 0;
  for (const auto& sc : selected(filter)) {
    auto g = lr::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    for (auto st = 0; st < states; ++st) {
      auto in = random_instance(sc, g);
      setup_calibration(sc, in);
      auto tail = lr::Tail{};
      auto s = draw_state(sc, in, g, tail);
      auto m = make_block_model(sc, in, tail, s);
      auto sel = lblock::Selection{s, m.anchors, cfg.rho};
      for (auto J = 0; J < std::ssize(s); ++J) {
        if (sel.status(s, J) != lblock::k_none) { continue; }
        auto mp = lblock::map_block(s, sel, J);
        auto f = lblock::Frame{s, m, mp};
        auto q = lblock::Time_proposal{f, m, cfg};
        auto total = 0.0L;
        for (auto r = 0; r < 3; ++r) {
          auto lo = f.lo(r), hi = f.age[1];
          auto steps = 4000;
          for (auto i = 0; i < steps; ++i) {
            auto a = lo + (hi - lo) * (i + 0.5) / steps;
            total += std::exp(q.logq(r, a)) * (hi - lo) / steps;
          }
        }
        auto err = std::abs(static_cast<double>(total) - 1);
        worst = std::max(worst, err);
        ++count;
        if (err > 2e-3) { fail(sc.name + ": integrated proposal mass " + std::to_string(static_cast<double>(total))); }
      }
    }
  }
  std::cout << "normal cases " << count << " worst_abs_error " << worst << " (midpoint rule, 4000 points)\n";
  return count > 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------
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
  auto events = 0.0, len = 0.0, tipev = 0.0;
  for (auto v = 0; v < std::ssize(t); ++v) {
    if (v == t.root) { continue; }
    events += t.at(v).mutations.size();
    len += t.at(v).t - t.at_parent_of(v).t;
    if (t.at(v).is_tip()) { tipev += t.at(v).mutations.size(); }
  }
  auto p0 = t.at(tip(0)).parent;
  return {t.at(mrca2(tip(0), tip(1))).t, t.at(mrca2(tip(0), tip(2))).t,
          t.at(mrca2(tip(1), tip(static_cast<int>(n) - 1))).t, events, len, tipev, t.at(p0).t,
          t.at(tip(0)).parent == t.at(tip(1)).parent ? 1.0 : 0.0, static_cast<double>(t.at(sibling(t, tip(0))).is_tip()),
          t.at(t.root).t};
}
const char* stat_names[] = {"t_mrca01", "t_mrca02", "t_mrca1n", "events", "length", "tip_events", "t_parent0",
                            "cherry01", "sib0_tip", "t_root"};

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
  auto z = (std::cbrt(x2 / df) - (1 - 2.0 / (9 * df))) / std::sqrt(2.0 / (9 * df));
  return {0.5 * std::erfc(z / std::sqrt(2.0)), df};
}

// Which kernel one step of `run_stationary` applies
enum class Composite { block_only, lr_then_block, block_then_lr };

auto run_stationary(const std::string& filter, int samples, int steps, std::uint64_t seed, const Test_faults& faults,
                    double alpha, Composite composite = Composite::block_only) -> int {
  auto cfg = block_config();
  auto tests = 0, rejected = 0;
  auto all = selected(filter);
  auto per_test = alpha / (static_cast<double>(all.size()) * (std::size(stat_names) * 2 + 1));
  for (const auto& sc : all) {
    auto g = lr::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    auto in = random_instance(sc, g);
    setup_calibration(sc, in);
    auto after = std::vector<std::vector<double>>(std::size(stat_names));
    auto ref = std::vector<std::vector<double>>(std::size(stat_names));
    auto topo_after = std::map<std::string, long>{}, topo_ref = std::map<std::string, long>{};
    auto counts = std::map<std::string, long>{};
    auto streams = lblock::Streams{lr::Engine{g()}, lr::Engine{g()}, lr::Engine{g()}};
    auto lr_rng = composite == Composite::block_only ? lr::Engine{} : lr::Engine{g()};
    for (auto i = 0; i < samples; ++i) {
      auto tail = lr::Tail{};
      auto s = draw_state(sc, in, g, tail);
      auto m = make_block_model(sc, in, tail, s);
      auto lr_m = make_model(sc, in, tail, s);
      auto block_step = [&] {
        auto p = lblock::propose(s, m, cfg, streams, {}, faults);
        if (p.stop != 0) { counts["stop" + std::to_string(p.stop)]++; return; }
        counts[p.accepted ? (p.r_new != p.r_old ? "accept_topology" : "accept_time") : "reject"]++;
        if (p.accepted) { s = std::move(*p.candidate); }
      };
      auto lr_step = [&] {
        auto p = lr::propose(s, lr_m, sc.cfg, lr_rng);
        if (p.stop == lr::k_invalid) { fail(sc.name + ": invalid " + p.reason); }
        if (p.stop != 0) { counts["lr_stop" + std::to_string(p.stop)]++; return; }
        auto ok = lr::accept(p, lr_rng);
        counts[ok ? "lr_accept" : "lr_reject"]++;
        if (ok) {
          s = *p.candidate;
          lr_m.anchors = p.anchors;
          m.anchors = p.anchors;
        }
      };
      for (auto k = 0; k < steps; ++k) {
        switch (composite) {
          case Composite::block_only: block_step(); break;
          case Composite::lr_then_block: lr_step(); block_step(); break;
          case Composite::block_then_lr: block_step(); lr_step(); break;
        }
      }
      auto x = stats(s);
      for (std::size_t j = 0; j < x.size(); ++j) { after[j].push_back(x[j]); }
      topo_after[topology_key(s)]++;
      auto tail2 = lr::Tail{};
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
      std::cout << "  " << stat_names[j] << " mean_after " << std::setprecision(6) << ma << " mean_ref " << mr
                << " z " << std::setprecision(3) << z << " p_mean " << pz << " p_ks " << pk
                << (rz || rk ? " REJECT" : "") << '\n';
    }
    auto [pc, df] = chi2_p(topo_after, topo_ref);
    ++tests;
    rejected += pc < per_test;
    std::cout << "  topology classes " << topo_ref.size() << " df " << df << " p_chi2 " << pc
              << (pc < per_test ? " REJECT" : "") << '\n';
  }
  std::cout << "stationary tests " << tests << " per_test_alpha " << per_test << " (Bonferroni, family " << alpha
            << ") rejected " << rejected << '\n';
  return rejected == 0 ? 0 : 1;
}

// Multipliers all one against no multipliers: the time proposal masses of every eligible J (they are exp(W) at the
// bin midpoints, normalised and mixed) agree, through both the per-column and the series evaluations.
auto run_unit(const std::string& filter, int states, std::uint64_t seed) -> int {
  auto cfg = block_config();
  auto worst = 0.0, spectral_worst = 0.0;
  auto count = 0;
  for (const auto& sc : selected(filter)) {
    if (sc.gamma_alpha > 0) { continue; }
    auto g = lr::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    for (auto st = 0; st < states; ++st) {
      auto in = random_instance(sc, g);
      setup_calibration(sc, in);
      auto tail = lr::Tail{};
      auto s = draw_state(sc, in, g, tail);
      auto m0 = make_block_model(sc, in, tail, s);
      auto ones = std::vector<double>(static_cast<std::size_t>(s.num_sites()), 1.0);
      auto m1 = m0;
      m1.nu = &ones;
      m1.tail_stats = std::make_shared<const lr::Tail_stats>(lr::make_tail_stats(s.num_sites(), tail, ones));
      auto sel = lblock::Selection{s, m0.anchors, cfg.rho};
      for (auto J = 0; J < std::ssize(s); ++J) {
        if (sel.status(s, J) != lblock::k_none) { continue; }
        auto mp = lblock::map_block(s, sel, J);
        auto f = lblock::Frame{s, m0, mp};
        auto f1 = lblock::Frame{s, m1, mp};
        auto q0 = lblock::Time_proposal{f, m0, cfg};
        auto q1 = lblock::Time_proposal{f1, m1, cfg};
        // The spectral transition matrices against the uniformization, over four orders of magnitude of rate x time
        for (std::size_t p = 0; p < m1.q.size(); ++p) {
          const auto& sp = f1.spectral.at(p);
          if (not sp.ok) { fail(sc.name + ": no spectral form of a reversible generator"); }
          auto rate = 0.0;
          for (auto i = 0; i < 4; ++i) { rate = std::max(rate, -m1.q[p][i][i]); }
          for (auto x : {1e-4, 1e-3, 1e-2, 0.1, 1.0, 3.0}) {
            auto t = x / rate;
            auto a = sp.transition(t);
            auto b = lr_ctmc::transition(m1.q[p], t);
            if (not a) { fail(sc.name + ": spectral transition not positive"); }
            for (auto i = 0; i < 4; ++i) {
              for (auto j = 0; j < 4; ++j) { spectral_worst = std::max(spectral_worst, std::abs((*a)[i][j] / b[i][j] - 1)); }
            }
          }
        }
        if (q0.seg.size() != q1.seg.size()) { fail(sc.name + ": unit multipliers change the bins"); }
        for (std::size_t k = 0; k < q0.seg.size(); ++k) {
          auto e = std::abs(static_cast<double>(q0.seg[k].mass / q1.seg[k].mass - 1));
          worst = std::max(worst, e);
          ++count;
        }
      }
    }
  }
  std::cout << "unit segments " << count << " worst relative difference " << worst
            << ", spectral transitions worst relative difference " << spectral_worst << '\n';
  return count > 0 && worst < 1e-12 && spectral_worst < 1e-12 ? 0 : 1;
}

auto fault_named(const std::string& name) -> Test_faults {
  auto f = Test_faults{};
  if (name == "selection") { f.drop_reverse_selection = true; }
  else if (name == "prior") { f.omit_prior = true; }
  else if (name == "pool") { f.pool_rates = true; }
  else { fail("unknown fault " + name); }
  return f;
}

}  // namespace

int main(int argc, char** argv) try {
  auto scope = Local_arena_scope{};
  if (argc < 2) { fail("mode: identity|enumerate|normal|stationary|negative|negative_stationary [args]"); }
  auto mode = std::string{argv[1]};
  auto arg = [&](int i, long d) { return argc > i ? std::stol(argv[i]) : d; };
  auto seed = static_cast<std::uint64_t>(arg(3, 12345));
  auto filter = std::string{std::getenv("LR_VERIFY_FILTER") ? std::getenv("LR_VERIFY_FILTER") : ""};
  if (mode == "identity") { return run_identity(filter, static_cast<int>(arg(2, 20)), 30, seed, {}, false); }
  if (mode == "enumerate") { return run_identity(filter, static_cast<int>(arg(2, 2)), 0, seed, {}, true); }
  if (mode == "normal") { return run_normal(filter, static_cast<int>(arg(2, 2)), seed); }
  if (mode == "unit") { return run_unit(filter, static_cast<int>(arg(2, 4)), seed); }
  if (mode == "stationary") {
    return run_stationary(filter, static_cast<int>(arg(2, 20000)), static_cast<int>(arg(4, 1)), seed, {}, 0.01);
  }
  if (mode == "stationary_order") {
    auto order = std::string{argc > 5 ? argv[5] : ""};
    if (order != "lr-first" && order != "block-first") { fail("stationary_order needs lr-first or block-first"); }
    return run_stationary(filter, static_cast<int>(arg(2, 20000)), static_cast<int>(arg(4, 1)), seed, {}, 0.01,
                          order == "lr-first" ? Composite::lr_then_block : Composite::block_then_lr);
  }
  if (mode == "negative") {
    struct Case { std::string fault, scenarios; };
    auto cases = std::vector<Case>{{"selection", "b_fast_puremiss_cal5"}, {"selection", "b_parts3_cal8"},
                                   {"prior", "b_basic6"}, {"prior", "b_parts2_exponential"},
                                   {"pool", "b_gamma_basic6"}, {"pool", "b_gamma_parts2_cal_tail"}};
    auto detected = 0;
    for (const auto& c : cases) {
      auto r = 1;
      try {
        r = run_identity(c.scenarios, static_cast<int>(arg(2, 6)), 20, seed, fault_named(c.fault), false);
      } catch (const Failure& e) {
        std::cout << "  failure: " << e.what() << '\n';
      }
      std::cout << "negative control " << c.fault << " on " << c.scenarios << (r != 0 ? " DETECTED" : " MISSED") << '\n';
      detected += r != 0;
    }
    std::cout << "negative detected " << detected << " of " << cases.size() << '\n';
    return detected == std::ssize(cases) ? 0 : 1;
  }
  if (mode == "negative_stationary") {
    auto f = fault_named(argc > 5 ? argv[5] : "prior");
    auto r = run_stationary(filter, static_cast<int>(arg(2, 20000)), static_cast<int>(arg(4, 5)), seed, f, 0.01);
    std::cout << "negative_stationary " << (r != 0 ? "DETECTED" : "MISSED") << '\n';
    return r != 0 ? 0 : 1;
  }
  fail("unknown mode " + mode);
} catch (const std::exception& e) {
  std::cerr << "FAIL exception: " << e.what() << '\n';
  return 2;
}
