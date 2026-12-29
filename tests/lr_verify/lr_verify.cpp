// Small-tree verification of the long-range regraft of `core/long_range_regraft.h` (the production code) against
// the independent reference of `lr_reference.h`.  Modes:
//   identity   : explicit-path identity log r = log pi(s') - log pi(s) + log q(s|s') - log q(s'|s) for drawn proposals
//   enumerate  : the same for every selectable X, every target branch and three times per branch, plus the forward
//                density against the reference proposal rule
//   normal     : numerical integration of the proposal density over targets and times (total mass of each X)
//   stationary : joint generative draws, k LR steps, two-sample comparison with fresh draws
//   negative   : deliberate errors must fail the identity check
//   negative_stationary : a deliberate error must fail the stationarity check
// Every scenario covers one population curve, site partitions, per-column rate multipliers, missing data, grouped
// constant columns and calibrations in the combinations listed in `scenarios()`.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "lr_reference.h"
#include "lr_sparse_reference.h"

using namespace delphy;
using namespace delphy::lrref;

namespace {

auto scenarios() -> std::vector<Scenario> {
  auto v = std::vector<Scenario>{};
  auto add = [&](Scenario s) { v.push_back(std::move(s)); };
  {
    auto a = Scenario{"basic5"};
    a.cfg.bins = 8;
    add(a);
  }
  {
    auto b = Scenario{"tail_hetero_missing6"};
    b.tips = 6; b.columns = 10; b.tail_columns = 3; b.rate = 0.4; b.hetero = true; b.knots = 3; b.missing = 0.15;
    b.cfg.shortlist = 3; b.cfg.bins = 6;
    add(b);
  }
  {
    auto c = Scenario{"fast_puremiss_cal4"};
    c.tips = 4; c.columns = 8; c.rate = 3.0; c.missing = 0.1; c.pure_missing = 0.15; c.calibration = true;
    c.cfg.bins = 5;
    add(c);
  }
  {
    auto d = Scenario{"slow_private7"};
    d.tips = 7; d.columns = 20; d.tail_columns = 2; d.rate = 0.15; d.hetero = true; d.missing = 0.05;
    d.cfg.shortlist = 4; d.cfg.bins = 4; d.cfg.cost = 2.0;
    add(d);
  }
  {
    auto e = Scenario{"perday_scale5"};
    e.tips = 5; e.columns = 12; e.tail_columns = 2; e.rate = 0.3; e.scale = 3.0e7; e.missing = 0.1;
    e.cfg.bins = 7;
    add(e);
  }
  {
    auto f = Scenario{"uniformX_k1"};
    f.tips = 5; f.columns = 10; f.hetero = true; f.cfg.tension = 0; f.cfg.shortlist = 1; f.cfg.bins = 3;
    add(f);
  }
  // Site partitions and per-column multipliers under each population curve
  for (auto kind : {Pop_kind::staircase, Pop_kind::log_linear, Pop_kind::exponential, Pop_kind::constant}) {
    auto g = Scenario{"parts2_gamma_" + pop_name(kind)};
    g.tips = 6; g.columns = 14; g.tail_columns = 4; g.rate = 0.5; g.hetero = true; g.knots = 3; g.missing = 0.1;
    g.partitions = 2; g.gamma_alpha = 0.7; g.pop_kind = kind; g.calibration = kind == Pop_kind::log_linear;
    g.cfg.shortlist = 5; g.cfg.bins = 6;
    add(g);
  }
  {
    auto h = Scenario{"parts3_fixed_rates_exp"};
    h.tips = 6; h.columns = 12; h.tail_columns = 1; h.rate = 0.12; h.hetero = true; h.partitions = 3;
    h.pop_kind = Pop_kind::exponential; h.missing = 0.08;
    h.cfg.bins = 5;
    add(h);
  }
  {
    auto i = Scenario{"gamma_one_part_deep"};
    i.tips = 5; i.columns = 10; i.tail_columns = 6; i.rate = 0.2; i.scale = 3.0e7; i.gamma_alpha = 0.4;
    i.partition_matrices = true; i.pop_kind = Pop_kind::log_linear; i.knots = 4;
    i.cfg.bins = 5;
    add(i);
  }
  {
    auto j = Scenario{"gamma_fast_cal_missing"};
    j.tips = 5; j.columns = 10; j.tail_columns = 3; j.rate = 2.5; j.gamma_alpha = 1.5; j.partitions = 2;
    j.missing = 0.12; j.pure_missing = 0.1; j.calibration = true; j.pop_kind = Pop_kind::constant;
    j.cfg.bins = 4;
    add(j);
  }
  // Full-support mixture of the target branch (item 08): short shortlists, so that many positions lie outside them
  {
    auto k = Scenario{"full_mix_k1"};
    k.tips = 7; k.columns = 14; k.tail_columns = 2; k.rate = 0.3; k.knots = 3; k.missing = 0.08;
    k.cfg.shortlist = 1; k.cfg.bins = 5; k.cfg.full_support = 0.3; k.cfg.full_temperature = 4.0;
    add(k);
  }
  {
    auto l = Scenario{"full_mix_gamma_cal_parts"};
    l.tips = 6; l.columns = 12; l.tail_columns = 3; l.rate = 0.6; l.gamma_alpha = 0.8; l.partitions = 2;
    l.missing = 0.1; l.pure_missing = 0.1; l.calibration = true; l.pop_kind = Pop_kind::log_linear; l.knots = 3;
    l.cfg.shortlist = 2; l.cfg.bins = 4; l.cfg.full_support = 0.5; l.cfg.full_temperature = 9.0;
    add(l);
  }
  {
    auto m = Scenario{"full_uniform_exp"};
    m.tips = 6; m.columns = 10; m.rate = 0.25; m.hetero = true; m.pop_kind = Pop_kind::exponential;
    m.cfg.shortlist = 2; m.cfg.bins = 4; m.cfg.full_support = 0.2; m.cfg.full_temperature = 1e12;
    add(m);
  }
  // Crossing the root (item 15): small trees so that moves of the root's children and above the root are common
  {
    auto a = Scenario{"root_basic5"};
    a.tips = 5; a.columns = 12; a.tail_columns = 2; a.rate = 0.4; a.missing = 0.05;
    a.cfg.bins = 5; a.cfg.cross_root = true;
    add(a);
  }
  {
    // The span above the root: coalescent scale far above the tree height (capped), and far below it.  The first
    // draws its genealogies from a smaller population than the model's, so it is not used for stationarity.
    auto a = Scenario{"root_large_pop"};
    a.tips = 5; a.columns = 12; a.tail_columns = 2; a.rate = 0.4; a.missing = 0.05; a.sim_pop_factor = 0.02;
    a.cfg.bins = 5; a.cfg.cross_root = true;
    add(a);
    auto c = Scenario{"root_small_pop_exponential"};
    c.tips = 5; c.columns = 12; c.tail_columns = 2; c.rate = 0.4; c.pop = 0.05; c.pop_kind = Pop_kind::exponential;
    c.cfg.bins = 5; c.cfg.cross_root = true;
    add(c);
  }
  {
    auto b = Scenario{"root_hetero_missing_const"};
    b.tips = 6; b.columns = 12; b.tail_columns = 3; b.rate = 0.3; b.hetero = true; b.missing = 0.12;
    b.pure_missing = 0.1; b.pop_kind = Pop_kind::constant; b.partitions = 2;
    b.cfg.bins = 6; b.cfg.cross_root = true;
    add(b);
  }
  for (auto kind : {Pop_kind::exponential, Pop_kind::log_linear}) {
    auto c = Scenario{"root_gamma_" + pop_name(kind)};
    c.tips = 5; c.columns = 10; c.tail_columns = 4; c.rate = 0.5; c.hetero = true; c.gamma_alpha = 0.6;
    c.partitions = 2; c.missing = 0.08; c.pop_kind = kind; c.knots = 3;
    c.cfg.bins = 5; c.cfg.cross_root = true;
    add(c);
  }
  {
    auto d = Scenario{"root_cal_staircase_full"};
    d.tips = 6; d.columns = 12; d.tail_columns = 2; d.rate = 0.35; d.calibration = true; d.knots = 3;
    d.cfg.bins = 5; d.cfg.cross_root = true; d.cfg.shortlist = 2; d.cfg.full_support = 0.3;
    d.cfg.full_temperature = 6.0;
    add(d);
  }
  {
    auto e = Scenario{"root_gamma_cal_deep"};
    e.tips = 5; e.columns = 10; e.tail_columns = 5; e.rate = 1.5; e.scale = 3.0e7; e.gamma_alpha = 1.2;
    e.calibration = true; e.pop_kind = Pop_kind::staircase; e.missing = 0.1; e.partition_matrices = true;
    e.cfg.bins = 4; e.cfg.cross_root = true;
    add(e);
  }
  // Moving missing-data boundaries (item 14): heavy missing data, whole subtrees missing, one end visible
  {
    auto a = Scenario{"miss_heavy6"};
    a.tips = 6; a.columns = 12; a.tail_columns = 2; a.rate = 0.4; a.missing = 0.35; a.pure_missing = 0.25;
    a.cfg.bins = 5; a.cfg.move_missing_boundaries = true;
    add(a);
  }
  {
    auto b = Scenario{"miss_parts_hetero_root"};
    b.tips = 7; b.columns = 14; b.tail_columns = 2; b.rate = 0.3; b.hetero = true; b.missing = 0.3;
    b.pure_missing = 0.2; b.partitions = 2; b.pop_kind = Pop_kind::constant;
    b.cfg.bins = 5; b.cfg.move_missing_boundaries = true; b.cfg.cross_root = true;
    add(b);
  }
  {
    auto c = Scenario{"miss_gamma_cal"};
    c.tips = 6; c.columns = 12; c.tail_columns = 3; c.rate = 0.6; c.gamma_alpha = 0.7; c.partitions = 2;
    c.missing = 0.3; c.pure_missing = 0.2; c.calibration = true; c.pop_kind = Pop_kind::log_linear; c.knots = 3;
    c.cfg.bins = 4; c.cfg.move_missing_boundaries = true;
    add(c);
  }
  {
    auto d = Scenario{"miss_short_branches_full"};
    d.tips = 6; d.columns = 10; d.tail_columns = 2; d.rate = 0.2; d.scale = 3.0e7; d.pop = 0.02; d.missing = 0.3;
    d.pure_missing = 0.3; d.pop_kind = Pop_kind::exponential;
    d.cfg.bins = 4; d.cfg.move_missing_boundaries = true; d.cfg.shortlist = 2; d.cfg.full_support = 0.3;
    d.cfg.full_temperature = 6.0;
    add(d);
  }
  // Remapping calibration targets (item 05).  Ages in units of `scale`.
  using Cal = Scenario::Cal;
  {
    auto a = Scenario{"cal_remap_mono"};
    a.tips = 5; a.columns = 10; a.rate = 0.6; a.cfg.bins = 5; a.cfg.remap_calibrations = true;
    a.cals = {Cal{{"T0", "T1"}, true, 'n', 0.5, 0.3, 0.02, 3.0}};
    add(a);
  }
  {
    auto b = Scenario{"cal_remap_mrca"};
    b.tips = 5; b.columns = 10; b.rate = 0.6; b.hetero = true; b.pop_kind = Pop_kind::constant;
    b.cfg.bins = 5; b.cfg.remap_calibrations = true;
    b.cals = {Cal{{"T0", "T2"}, false, 'n', 0.8, 0.4, 0.05, 4.0}};
    add(b);
  }
  {
    auto c = Scenario{"cal_remap_nested"};
    c.tips = 6; c.columns = 12; c.tail_columns = 2; c.rate = 0.5; c.knots = 3;
    c.cfg.bins = 5; c.cfg.remap_calibrations = true;
    c.cals = {Cal{{"T0", "T1"}, true, 'n', 0.4, 0.3, 0.02, 3.0}, Cal{{"T0", "T1", "T2"}, false, 'l', 0.9, 0.5, 0.05, 5.0}};
    add(c);
  }
  {
    auto d = Scenario{"cal_remap_root_cross"};
    d.tips = 5; d.columns = 10; d.tail_columns = 2; d.rate = 0.5; d.pop_kind = Pop_kind::exponential;
    d.cfg.bins = 5; d.cfg.cross_root = true; d.cfg.remap_calibrations = true;
    d.cals = {Cal{{}, true, 'n', 1.6, 0.8, 0.2, 6.0}};
    add(d);
  }
  {
    auto e = Scenario{"cal_remap_shared"};
    e.tips = 5; e.columns = 10; e.rate = 0.6; e.pop_kind = Pop_kind::log_linear; e.knots = 3;
    e.cfg.bins = 5; e.cfg.remap_calibrations = true; e.cfg.cross_root = true;
    e.cals = {Cal{{"T0", "T1"}, false, 'n', 0.9, 0.5, 0.02, 4.0}, Cal{{"T1", "T2"}, false, 'u', 0, 0, 0.02, 3.0}};
    add(e);
  }
  {
    auto f = Scenario{"cal_remap_gamma_full_miss"};
    f.tips = 6; f.columns = 12; f.tail_columns = 3; f.rate = 0.6; f.gamma_alpha = 0.7; f.partitions = 2;
    f.missing = 0.25; f.pure_missing = 0.15; f.hetero = true; f.pop_kind = Pop_kind::staircase; f.knots = 3;
    f.cfg.bins = 4; f.cfg.remap_calibrations = true; f.cfg.cross_root = true; f.cfg.move_missing_boundaries = true;
    f.cfg.shortlist = 2; f.cfg.full_support = 0.3; f.cfg.full_temperature = 6.0;
    f.cals = {Cal{{"T0", "T1", "T2"}, true, 'l', 0.7, 0.5, 0.02, 4.0}, Cal{{}, true, 'n', 1.8, 1.0, 0.2, 8.0}};
    add(f);
  }
  return v;
}

// Kind of a complete proposal with respect to the root.
auto root_case(const Phylo_tree& s, const lr::Proposal& p) -> std::string {
  if (p.G == k_no_node) { return "case_root_removed"; }
  if (p.G2 == k_no_node) { return "case_above_root"; }
  auto side = [&](int v) { for (; s.at(v).parent != s.root; v = s.at(v).parent) {} return v; };
  return p.S != s.root && p.S2 != s.root && side(p.S) != side(p.S2) ? "case_other_side" : "case_same_side";
}
// Bins span of the branch above the root of the pruned tree (as in the proposal rule)
auto above_root_span(const Phylo_tree& s, const Instance& in, double hi, bool* capped = nullptr) -> double {
  auto youngest = -std::numeric_limits<double>::infinity();
  for (auto v = 0; v < std::ssize(s); ++v) { if (s.at(v).is_tip()) { youngest = std::max(youngest, s.at(v).t); } }
  auto H = static_cast<double>(youngest - hi);
  auto N = static_cast<double>(std::exp(ref_log_N(in, hi)));
  if (capped) { *capped = H > 0 && N > H; }
  return H > 0 ? H + std::min(N, H) : N;
}

auto selected(const std::string& filter) -> std::vector<Scenario> {
  auto out = std::vector<Scenario>{};
  for (auto& s : scenarios()) { if (filter.empty() || s.name.find(filter) != std::string::npos) { out.push_back(s); } }
  return out;
}

struct Test_faults {
  bool drop_reverse_selection = false;
  bool drop_old_merged_branch = false;
  bool tamper_tail = false;
  std::vector<double> rate_factor;
  bool pool_rates = false;
  bool drop_full_support_reverse = false;
  bool drop_root_prior = false;
  bool chain_from_old_state = false;
  bool stale_anchors = false;
};

struct Count {
  std::map<std::string, long> n;
  double worst = 0;
  long checked = 0, failed = 0;
};

// A stop for zero calibration density must be confirmed by the reference target of the candidate.
auto confirm_zero(const Scenario& sc, const Instance& in, const lr::Proposal& p) -> void {
  if (p.stop != lr::k_calibration_zero) { return; }
  if (!p.candidate) { fail(sc.name + ": zero calibration density stop without its candidate"); }
  if (log_target(*p.candidate, in) > k_ninf) { fail(sc.name + ": zero calibration density not confirmed"); }
}

auto run_identity(const std::string& filter, int states, int draws, std::uint64_t seed, const Test_faults& faults,
                  bool enumerate, bool quiet = false) -> int {
  auto failures = 0L;
  auto total_checked = 0L;
  for (const auto& sc : selected(filter)) {
    auto g = lr::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    auto tally = Count{};
    auto hetero = sc.gamma_alpha > 0;
    auto series = lr::Series_use{};
    for (auto st = 0; st < states; ++st) {
      auto in = random_instance(sc, g);
      setup_calibration(sc, in);
      auto tail = lr::Tail{};
      auto s = draw_state(sc, in, g, tail);
      if (st == 0) {
        auto e = std::abs(kingman_ref(s, in) - static_cast<LD>(calc_exact_coalescent_log_prior(coalescent_event_times_of(s), *in.pop)));
        if (e > 1e-8) { fail(sc.name + ": independent Kingman density disagrees with the core exact density"); }
      }
      auto m = make_model(sc, in, tail, s);
      auto check = [&](const lr::Proposal& p) {
        tally.n[p.stop == 0 ? "complete" : "stop" + std::to_string(p.stop)]++;
        series.groups += p.series.groups;
        series.fallback_groups += p.series.fallback_groups;
        series.single_columns += p.series.single_columns;
        if (p.stop == lr::k_invalid) { fail(sc.name + ": invalid proposal " + p.reason); }
        confirm_zero(sc, in, p);
        if (p.stop != 0) { return; }
        if (p.remapped) { tally.n["remapped"]++; }
        if (sc.cfg.cross_root) {
          tally.n[root_case(s, p)]++;
          if (p.G2 == k_no_node) {
            // X joined above the root of the pruned tree: is the span of the bins capped by the tree height?
            auto pruned_root = p.S2;
            auto capped = false;
            (void)above_root_span(s, in, std::min(s.at(pruned_root).t, s.at(p.X).t), &capped);
            if (capped) { tally.n["span_capped"]++; }
          }
        }
        if (p.anchored_old > 0) { tally.n["boundary_old"]++; }
        if (p.anchored_new > 0) { tally.n["boundary_new"]++; }
        auto err = identity_error(s, p, in, sc.cfg, hetero);
        ++tally.checked;
        tally.worst = std::max(tally.worst, err);
        if (!(err < 1e-7)) { ++tally.failed; }
      };
      auto opt = lr::Options{};
      for (auto k = 0; k < draws; ++k) { check(lr::propose(s, m, sc.cfg, g, opt, faults)); }
      if (enumerate) {
        for (auto X = 0; X < std::ssize(s); ++X) {
          if (X == s.root || (!sc.cfg.cross_root && s.at(X).parent == s.root)) { continue; }
          auto sub = subtree_of(s, X);
          auto P = s.at(X).parent;
          for (auto v = 0; v < std::ssize(s); ++v) {
            if (v == P || sub.contains(v)) { continue; }
            auto top = s.at(v).parent == P ? s.at(P).parent : s.at(v).parent;
            if (top == k_no_node && !sc.cfg.cross_root) { continue; }
            auto hi = std::min(s.at(v).t, s.at(X).t);
            // Above the root: times in the bins and in the tail below them
            auto span = top == k_no_node ? above_root_span(s, in, hi) : 0.0;
            auto lo = top == k_no_node ? hi - span : s.at(top).t;
            for (auto f : {0.17, 0.5, 0.83, -1.7}) {
              if (f < 0 && top != k_no_node) { continue; }
              auto e = opt;
              e.fixed_x = X;
              e.fixed_target = v;
              e.fixed_tau = f < 0 ? lo + f * span : hi > lo ? lo + f * (hi - lo) : lo;
              auto p = lr::propose(s, m, sc.cfg, g, e, faults);
              auto r = ref_log_q(s, in, sc.cfg, hetero, X, v, *e.fixed_tau);
              auto s_sib = s.at(P).children[0] == X ? s.at(P).children[1] : s.at(P).children[0];
              if (v != s_sib && !r.supported && p.stop != lr::k_no_target) {
                fail(sc.name + ": target outside the support accepted");
              }
              tally.n[std::string{"enum_"} + (p.stop == 0 ? "complete" : "stop" + std::to_string(p.stop))]++;
              confirm_zero(sc, in, p);
              if (sc.cfg.remap_calibrations && p.stop == 0 && p.remapped) {
                // The same move without remapping: a calibration stop before
                auto cfg0 = sc.cfg;
                cfg0.remap_calibrations = false;
                auto g0 = lr::Engine{1};
                auto p0 = lr::propose(s, m, cfg0, g0, e, faults);
                if (p0.stop == lr::k_calibration) { ++tally.n["enum_old_calibration_stop_now_complete"]; }
              }
              if (sc.cfg.move_missing_boundaries && p.stop == 0) {
                auto cfg0 = sc.cfg;
                cfg0.move_missing_boundaries = false;
                auto g0 = lr::Engine{1};
                auto p0 = lr::propose(s, m, cfg0, g0, e, faults);
                if (p0.stop == lr::k_missing_pattern || p0.stop == lr::k_no_target) {
                  ++tally.n[p0.stop == lr::k_missing_pattern ? "enum_old_missing_pattern_now_complete"
                                                             : "enum_old_zero_mass_now_complete"];
                }
              }
              if (sc.cfg.full_support > 0 && p.stop == 0) {
                // The same move under the shortlist rule alone: positions it excludes in either direction
                auto cfg0 = sc.cfg;
                cfg0.full_support = 0;
                auto g0 = lr::Engine{1};
                auto p0 = lr::propose(s, m, cfg0, g0, e, faults);
                if (p0.stop == lr::k_no_target || p0.stop == lr::k_reverse_shortlist) {
                  ++tally.n[p0.stop == lr::k_no_target ? "enum_old_forward_excluded_now_complete"
                                                       : "enum_old_reverse_excluded_now_complete"];
                }
              }
              if (p.stop == 0) {
                if (sc.cfg.cross_root) { tally.n["enum_" + root_case(s, p)]++; }
                if (p.anchored_old > 0) { tally.n["enum_boundary_old"]++; }
                if (p.anchored_new > 0) { tally.n["enum_boundary_new"]++; }
                if (!(std::abs(static_cast<double>(r.log_q - p.q_fwd)) < 1e-7)) {
                  fail(sc.name + ": forward density " + std::to_string(static_cast<double>(r.log_q)) + " vs " +
                       std::to_string(static_cast<double>(p.q_fwd)));
                }
                auto err = identity_error(s, p, in, sc.cfg, hetero);
                ++tally.checked;
                tally.worst = std::max(tally.worst, err);
                if (!(err < 1e-7)) { ++tally.failed; }
              }
            }
          }
        }
      }
    }
    if (!quiet) {
      std::cout << "identity " << sc.name << " checked " << tally.checked << " failed " << tally.failed << " worst "
                << std::setprecision(3) << tally.worst;
      for (const auto& [k, n] : tally.n) { std::cout << ' ' << k << '=' << n; }
      if (hetero) {
        std::cout << " series_groups=" << series.groups << " series_fallbacks=" << series.fallback_groups
                  << " single_columns=" << series.single_columns;
      }
      std::cout << '\n';
    }
    failures += tally.failed;
    total_checked += tally.checked;
  }
  std::cout << "identity total_checked " << total_checked << " failed " << failures << '\n';
  return failures == 0 && total_checked > 0 ? 0 : 1;
}

auto run_normal(const std::string& filter, int states, std::uint64_t seed) -> int {
  auto worst = 0.0;
  auto count = 0;
  for (const auto& sc : selected(filter)) {
    auto g = lr::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    for (auto st = 0; st < states; ++st) {
      auto in = random_instance(sc, g);
      setup_calibration(sc, in);
      auto tail = lr::Tail{};
      auto s = draw_state(sc, in, g, tail);
      auto m = make_model(sc, in, tail, s);
      for (auto X = 0; X < std::ssize(s); ++X) {
        if (X == s.root || (!sc.cfg.cross_root && s.at(X).parent == s.root)) { continue; }
        auto sub = subtree_of(s, X);
        auto P = s.at(X).parent;
        auto total = 0.0L;
        auto positive = std::set<int>{};
        for (auto v = 0; v < std::ssize(s); ++v) {
          if (v == P || sub.contains(v)) { continue; }
          auto top = s.at(v).parent == P ? s.at(P).parent : s.at(v).parent;
          if (top == k_no_node && !sc.cfg.cross_root) { continue; }
          auto hi = std::min(s.at(v).t, s.at(X).t);
          auto span = top == k_no_node ? above_root_span(s, in, hi) : 0.0;
          auto lo = top == k_no_node ? hi - span : s.at(top).t;
          if (!(hi > lo)) { continue; }
          auto steps = 50 * sc.cfg.bins;
          auto integral = 0.0L;
          for (auto i = 0; i < steps; ++i) {
            auto tau = lo + (hi - lo) * (i + 0.5) / steps;
            auto lq = lr::log_q(s, m, sc.cfg, X, v, tau);
            if (!std::isfinite(lq)) { continue; }
            integral += std::exp(lq) * (hi - lo) / steps;
          }
          if (top == k_no_node) {
            // Tail below lo: tau = lo + span log(u), u in (0, 1), where the exponential density is uniform in u
            for (auto i = 0; i < steps; ++i) {
              auto u = (i + 0.5) / steps;
              auto lq = lr::log_q(s, m, sc.cfg, X, v, lo + span * std::log(u));
              if (!std::isfinite(lq)) { continue; }
              integral += std::exp(lq) * span / u / steps;
            }
          }
          total += integral;
          if (integral > 0) { positive.insert(v); }
        }
        auto w = lr::Columns{s, tail};
        auto lambda = lr::lambda_of(m, w);
        auto [wx, wsum] = lr::x_weights(s, lambda, sc.cfg.tension, sc.cfg.cross_root);
        auto expect = static_cast<long double>(wx[X] / wsum);
        if (sc.cfg.full_support > 0) {
          // The full-support rule loses the weight of branches without mass (stops); the shortlist rule loses
          // everything only when no listed branch has mass
          auto G = s.at(P).parent;
          auto S = s.at(P).children[0] == X ? s.at(P).children[1] : s.at(P).children[0];
          auto h = lr::distances(s, w, X, P, w.seq(X));
          auto rank = lr::ranking(s, h, P, G, s.at(X).t, lambda, sc.cfg);
          auto full = lr::full_support_log_probs(rank, S, sc.cfg.full_temperature, static_cast<int>(std::ssize(s)));
          auto kept = 0.0L;
          for (auto v : positive) { kept += std::exp(full[v]); }
          auto list = lr::shortlist(rank, S, sc.cfg.shortlist);
          auto listed_mass = std::ranges::any_of(list, [&](int v) { return positive.contains(v); });
          expect *= (1 - sc.cfg.full_support) * (listed_mass ? 1.0L : 0.0L) + sc.cfg.full_support * kept;
        }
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
  auto events = 0.0, len = 0.0, tipev = 0.0, zero_tips = 0.0;
  for (auto v = 0; v < std::ssize(t); ++v) {
    if (v == t.root) { continue; }
    events += t.at(v).mutations.size();
    len += t.at(v).t - t.at_parent_of(v).t;
    if (t.at(v).is_tip()) { tipev += t.at(v).mutations.size(); zero_tips += t.at(v).mutations.empty(); }
  }
  auto m01 = mrca2(tip(0), tip(1)), m02 = mrca2(tip(0), tip(2)), m12 = mrca2(tip(1), tip(static_cast<int>(n) - 1));
  auto p0 = t.at(tip(0)).parent;
  auto cherry01 = t.at(tip(0)).parent == t.at(tip(1)).parent ? 1.0 : 0.0;
  auto sib0 = t.at(p0).children[0] == tip(0) ? t.at(p0).children[1] : t.at(p0).children[0];
  return {t.at(m01).t, t.at(m02).t, t.at(m12).t, events, len, tipev, zero_tips, t.at(p0).t, cherry01,
          static_cast<double>(t.at(sib0).is_tip()), static_cast<double>(t.at(tip(0)).mutations.size()),
          t.at(t.root).t};
}
const char* stat_names[] = {"t_mrca01", "t_mrca02", "t_mrca1n", "events", "length", "tip_events", "zero_tips",
                            "t_parent0", "cherry01", "sib0_tip", "events0", "t_root"};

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

// The sparse reference against the dense one, on every scenario without per-column multipliers.
auto run_sparse(const std::string& filter, int states, int draws, std::uint64_t seed) -> int {
  auto checked = 0L, failed = 0L;
  auto worst_dense = 0.0, worst_lr = 0.0;
  for (const auto& sc : selected(filter)) {
    // The sparse reference has no pruned-tree missing-data pattern: scenarios that move missing-data boundaries are
    // checked by the dense reference only
    if (sc.gamma_alpha > 0 || sc.cfg.full_support > 0 || sc.cfg.move_missing_boundaries || !sc.cals.empty()) {
      continue;
    }
    auto g = lr::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    auto n = 0L;
    for (auto st = 0; st < states; ++st) {
      auto in = random_instance(sc, g);
      setup_calibration(sc, in);
      auto tail = lr::Tail{};
      auto s = draw_state(sc, in, g, tail);
      auto m = make_model(sc, in, tail, s);
      auto sm = sparse::Model{};
      for (auto p = 0; p < std::max(1, sc.partitions); ++p) { sm.q.push_back(in.gen(p)); sm.pi.push_back(in.pi); }
      sm.part = &in.part;
      sm.pop = &in;
      sm.extra = [&](const Phylo_tree& t) -> LD {
        if (in.cal_taxa.empty()) { return 0; }
        auto [ok, mrca] = is_clade(t, in.cal_taxa);
        return ok && t.at(mrca).t >= in.cal_lo && t.at(mrca).t <= in.cal_hi ? 0 : k_ninf;
      };
      auto cols = sparse::Columns{s, sm};
      for (auto k = 0; k < draws; ++k) {
        auto p = lr::propose(s, m, sc.cfg, g);
        if (p.stop == lr::k_invalid) { fail(sc.name + ": invalid " + p.reason); }
        if (p.stop != 0) { continue; }
        auto dense = identity_expected(s, p, in, sc.cfg, false);
        auto sp = sparse::identity(s, p, cols, sm, sc.cfg, false);
        auto e1 = static_cast<double>(std::abs(sp.expected - dense));
        worst_dense = std::max(worst_dense, e1);
        worst_lr = std::max(worst_lr, sp.error);
        ++checked;
        ++n;
        if (!(e1 < 1e-9) || !(sp.error < 1e-7)) {
          ++failed;
          std::cout << "  " << sc.name << " sparse " << static_cast<double>(sp.expected) << " dense "
                    << static_cast<double>(dense) << " log_r " << p.log_r << '\n';
        }
      }
    }
    std::cout << "sparse " << sc.name << " checked " << n << '\n';
  }
  std::cout << "sparse checked " << checked << " failed " << failed << " worst_vs_dense " << worst_dense
            << " worst_vs_lr " << worst_lr << '\n';
  return checked > 0 && failed == 0 ? 0 : 1;
}

auto run_stationary(const std::string& filter, int samples, int steps, std::uint64_t seed, const Test_faults& faults,
                    double alpha) -> int {
  auto tests = 0, rejected = 0;
  // The chains start from, and are compared with, draws of the generative model, which is the target only when the
  // genealogies are drawn with the model's own population sizes
  auto sc_all = std::vector<Scenario>{};
  for (const auto& sc : selected(filter)) {
    if (sc.sim_pop_factor != 1.0) {
      std::cout << "stationary " << sc.name << " skipped: its genealogies are not drawn from the target\n";
      continue;
    }
    sc_all.push_back(sc);
  }
  auto per_test = alpha / (static_cast<double>(sc_all.size()) * (std::size(stat_names) * 2 + 1));
  // LR_VERIFY_INSTANCE_SEED: draw the problem instance from this seed and the chains from `seed`, to repeat one
  // instance with independent chains.
  const auto* inst_env = std::getenv("LR_VERIFY_INSTANCE_SEED");
  for (const auto& sc : sc_all) {
    auto g = lr::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    auto in = [&] {
      if (not inst_env) { return random_instance(sc, g); }
      auto gi = lr::Engine{std::stoull(inst_env) ^ std::hash<std::string>{}(sc.name)};
      return random_instance(sc, gi);
    }();
    setup_calibration(sc, in);
    auto after = std::vector<std::vector<double>>(std::size(stat_names));
    auto ref = std::vector<std::vector<double>>(std::size(stat_names));
    auto topo_after = std::map<std::string, long>{}, topo_ref = std::map<std::string, long>{};
    auto counts = std::map<std::string, long>{};
    for (auto i = 0; i < samples; ++i) {
      auto tail = lr::Tail{};
      auto s = draw_state(sc, in, g, tail);
      auto m = make_model(sc, in, tail, s);
      for (auto k = 0; k < steps; ++k) {
        auto p = lr::propose(s, m, sc.cfg, g, {}, faults);
        if (p.stop == lr::k_invalid) { fail(sc.name + ": invalid " + p.reason); }
        if (p.stop != 0) { counts["stop" + std::to_string(p.stop)]++; continue; }
        auto ok = lr::accept(p, g);
        counts[ok ? "accept" : "reject"]++;
        if (ok) {
          s = *p.candidate;
          m.anchors = p.anchors;
          // Grouped columns that gained an event change the explicit set, not the multiplier statistics
        }
      }
      auto x = stats(s);
      for (std::size_t j = 0; j < x.size(); ++j) { after[j].push_back(x[j]); }
      topo_after[topology_key(s)]++;
      auto tail2 = lr::Tail{};
      auto keep_part = in.part;
      auto keep_nu = in.nu;
      auto r = draw_state(sc, in, g, tail2);
      auto y = stats(r);
      for (std::size_t j = 0; j < y.size(); ++j) { ref[j].push_back(y[j]); }
      topo_ref[topology_key(r)]++;
      (void)keep_part;
      (void)keep_nu;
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

auto fault_named(const std::string& name) -> Test_faults {
  auto f = Test_faults{};
  if (name == "selection") { f.drop_reverse_selection = true; }
  else if (name == "merged") { f.drop_old_merged_branch = true; }
  else if (name == "tail") { f.tamper_tail = true; }
  else if (name == "rate") { f.rate_factor = {1.0, 2.5, 2.5}; }
  else if (name == "pool") { f.pool_rates = true; }
  else if (name == "full") { f.drop_full_support_reverse = true; }
  else if (name == "root") { f.drop_root_prior = true; }
  else if (name == "chain") { f.chain_from_old_state = true; }
  else if (name == "stale_anchors") { f.stale_anchors = true; }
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
  if (mode == "identity") { return run_identity(filter, static_cast<int>(arg(2, 40)), 25, seed, {}, false); }
  if (mode == "enumerate") { return run_identity(filter, static_cast<int>(arg(2, 4)), 0, seed, {}, true); }
  if (mode == "sparse") { return run_sparse(filter, static_cast<int>(arg(2, 4)), 25, seed); }
  if (mode == "normal") { return run_normal(filter, static_cast<int>(arg(2, 2)), seed); }
  if (mode == "stationary") {
    return run_stationary(filter, static_cast<int>(arg(2, 20000)), static_cast<int>(arg(4, 1)), seed, {}, 0.01);
  }
  if (mode == "negative") {
    // Each deliberate error must make the identity check fail on the scenarios it applies to.
    struct Case { std::string fault, scenarios; };
    auto cases = std::vector<Case>{{"selection", "basic5"}, {"merged", "tail_hetero"}, {"tail", "tail_hetero"},
                                   {"rate", "parts3_fixed"}, {"rate", "parts2_gamma_staircase"},
                                   {"pool", "parts2_gamma_exponential"}, {"full", "full_mix_k1"},
                                   {"full", "full_mix_gamma_cal_parts"}, {"root", "root_basic5"},
                                   {"root", "root_cal_staircase"}, {"chain", "miss_heavy6"},
                                   {"chain", "miss_gamma_cal"}, {"stale_anchors", "cal_remap_mrca"},
                                   {"stale_anchors", "cal_remap_root_cross"}};
    auto detected = 0;
    for (const auto& c : cases) {
      std::cout << "negative control " << c.fault << " on " << c.scenarios << '\n';
      auto r = 1;
      try {
        r = run_identity(c.scenarios, static_cast<int>(arg(2, 10)), 20, seed, fault_named(c.fault), false);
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
    auto f = fault_named(argc > 5 ? argv[5] : "selection");
    auto r = run_stationary(filter, static_cast<int>(arg(2, 20000)), static_cast<int>(arg(4, 5)), seed, f, 0.01);
    std::cout << "negative_stationary " << (r != 0 ? "DETECTED" : "MISSED") << '\n';
    return r != 0 ? 0 : 1;
  }
  fail("unknown mode " + mode);
} catch (const std::exception& e) {
  std::cerr << "FAIL exception: " << e.what() << '\n';
  return 2;
}
