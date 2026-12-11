#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <sstream>

#include "ctpl_stl.h"

#include "calibration.h"
#include "phylo_tree.h"
#include "pop_model.h"
#include "run.h"

namespace delphy {

namespace {

constexpr auto k_n0 = 1000.0;  // days
constexpr auto k_sites = 120;
constexpr auto k_mu = 2e-4;    // per site per day

// Kingman tree under a constant population, Jukes-Cantor mutations
auto make_tree(const std::vector<double>& tip_times, uint64_t seed) -> Phylo_tree {
  auto g = std::mt19937_64{seed};
  auto num_tips = static_cast<int>(tip_times.size());
  auto tree = Phylo_tree{2 * num_tips - 1};
  tree.ref_sequence = Real_sequence(k_sites, Real_seq_letter::A);
  auto pending = std::vector<std::pair<double, Node_index>>{};
  for (auto i = 0; i != num_tips; ++i) {
    tree.at(i).t = tree.at(i).t_min = tree.at(i).t_max = tip_times[i];
    tree.at(i).name = "S" + std::to_string(i);
    pending.emplace_back(-tip_times[i], i);
  }
  std::ranges::sort(pending);
  auto active = std::vector<Node_index>{};
  auto next_tip = 0;
  auto age = 0.0;
  auto next = Node_index{num_tips};
  while (next_tip < num_tips || std::ssize(active) > 1) {
    while (next_tip < num_tips && pending[next_tip].first <= age) { active.push_back(pending[next_tip++].second); }
    auto k = static_cast<double>(std::ssize(active));
    auto wait = k >= 2 ? std::exponential_distribution<double>{k * (k - 1) / 2.0 / k_n0}(g)
                       : std::numeric_limits<double>::infinity();
    if (next_tip < num_tips && age + wait > pending[next_tip].first) { age = pending[next_tip].first; continue; }
    age += wait;
    auto i = g() % active.size(); auto x = active[i]; active[i] = active.back(); active.pop_back();
    auto j = g() % active.size(); auto y = active[j]; active[j] = active.back(); active.pop_back();
    auto& node = tree.at(next);
    node.t = -age;
    node.t_min = -std::numeric_limits<float>::max();
    node.t_max = +std::numeric_limits<float>::max();
    node.children = {x, y};
    tree.at(x).parent = next;
    tree.at(y).parent = next;
    active.push_back(next++);
  }
  tree.root = next - 1;
  tree.at(tree.root).parent = k_no_node;

  auto stack = std::vector<std::pair<Node_index, std::vector<int>>>{{tree.root, std::vector<int>(k_sites, 0)}};
  while (not stack.empty()) {
    auto [p, state] = std::move(stack.back()); stack.pop_back();
    if (tree.at(p).is_tip()) { continue; }
    for (auto c : tree.at(p).children) {
      auto t0 = tree.at(p).t, t1 = tree.at(c).t;
      auto st = state;
      auto m = std::poisson_distribution<int>{k_sites * k_mu * (t1 - t0)}(g);
      auto times = std::vector<double>(m);
      for (auto& x : times) { x = t0 + (t1 - t0) * std::uniform_real_distribution<double>{0.0, 1.0}(g); }
      std::ranges::sort(times);
      for (auto tm : times) {
        auto site = static_cast<int>(g() % k_sites);
        auto to = (st[site] + 1 + static_cast<int>(g() % 3)) % 4;
        tree.at(c).mutations.push_back(
            Mutation{static_cast<Real_seq_letter>(st[site]), site, static_cast<Real_seq_letter>(to), tm});
        st[site] = to;
      }
      stack.push_back({c, std::move(st)});
    }
  }
  return tree;
}

auto tip_times(int n, bool dated) -> std::vector<double> {
  auto out = std::vector<double>(n, 0.0);
  if (dated) { for (auto i = 0; i < n / 3; ++i) { out[i] = -150.0 * (i + 1); } }
  return out;
}

auto tips_under(const Phylo_tree& tree, Node_index node) -> std::vector<std::string> {
  auto out = std::vector<std::string>{};
  auto stack = std::vector<Node_index>{node};
  while (not stack.empty()) {
    auto v = stack.back(); stack.pop_back();
    if (tree.at(v).is_tip()) { out.push_back(tree.at(v).name); continue; }
    for (auto c : tree.at(v).children) { stack.push_back(c); }
  }
  return out;
}

// The root and every inner node with 3 to 6 samples below, lognormal around their current ages
auto make_calibrations(const Phylo_tree& tree) -> Calibration_set {
  auto cfg = std::ostringstream{};
  cfg.precision(17);
  cfg << "version 1\n\n";
  auto count = 0;
  for (Node_index node = 0; node != std::ssize(tree); ++node) {
    if (tree.at(node).is_tip()) { continue; }
    auto tips = tips_under(tree, node);
    if (node != tree.root && (std::ssize(tips) < 3 || std::ssize(tips) > 6)) { continue; }
    auto age_years = -tree.at(node).t / 365.0;
    cfg << "calibration c" << count++ << "\n  taxa ";
    if (node == tree.root) { cfg << "all"; } else { for (const auto& s : tips) { cfg << s << " "; } }
    cfg << "\n  age_units years_bp\n  age_reference_year 2020\n  distribution lognormal\n  median " << age_years * 1.1
        << "\n  sigma 0.3\nend\n";
  }
  auto is = std::istringstream{cfg.str()};
  return read_calibration_config(is);
}

struct Case {
  bool dated = false;
  bool calibrated = false;
  bool anchor_calibrated = false;
  int parts = 1;
  int tips = 8;
};

auto describe(const Case& c) -> std::string {
  return std::to_string(c.tips) + " tips" + (c.dated ? ", dated" : ", one date") + (c.calibrated ? ", calibrated" : "")
      + (c.anchor_calibrated ? ", calibrated anchors" : "") + ", " + std::to_string(c.parts) + " part(s)";
}

auto make_run(ctpl::thread_pool& pool, const Phylo_tree& tree, const Case& c, uint32_t seed = 8) -> std::unique_ptr<Run> {
  auto t_step = k_n0 / 20.0;
  auto run = std::make_unique<Run>(pool, std::mt19937{seed}, seed, tree, t_step);
  run->set_pop_model(std::make_shared<Exp_pop_model>(0.0, k_n0, 5e-4, 0.0));
  run->set_mu(k_mu);
  run->set_hky_kappa(1.0);
  run->set_hky_pi({0.25, 0.25, 0.25, 0.25});
  run->set_alpha_move_enabled(false);
  run->set_local_moves_per_global_move(1);
  run->set_topology_moves_enabled(true);
  run->set_coal_prior_fixed_t_step(t_step);
  if (c.parts > 1) {
    run->set_num_parts(c.parts);
    run->set_threshold_partition_params(0.5, 1.0, 4, 0.02);
    run->set_threshold_partitioning(true);
  }
  if (c.calibrated) { run->set_calibrations(make_calibrations(tree)); }
  run->set_ratio_move_anchor_calibrated(c.anchor_calibrated);
  run->set_ratio_move_weight(1.0);
  return run;
}

// The map of the local ratio move at node v, written from its definition independently of Subrun: inner-node times
// and mutation times of the part in, the same out.  `anchor[w]` marks the nodes whose times stay.
struct Mapper {
  const Phylo_tree& tree;
  std::vector<bool> anchor;
  Node_index v;
  bool is_top;

  auto variables(const Phylo_tree& t) const -> std::vector<double> {
    auto x = std::vector<double>{};
    for (Node_index i = 0; i != std::ssize(t); ++i) { if (not t.at(i).is_tip()) { x.push_back(t.at(i).t); } }
    for (Node_index i = 0; i != std::ssize(t); ++i) {
      if (i == t.root) { continue; }
      for (const auto& m : t.at(i).mutations) { x.push_back(m.t); }
    }
    return x;
  }

  auto map(const std::vector<double>& x, double u) const -> std::vector<double> {
    auto n = static_cast<Node_index>(std::ssize(tree));
    auto t = std::vector<double>(n);
    auto next = size_t{0};
    for (Node_index i = 0; i != n; ++i) { t[i] = tree.at(i).is_tip() ? tree.at(i).t : x[next++]; }
    auto anchor_t = std::vector<double>(n, 0.0);
    auto anchor_of = [&](auto&& self, Node_index w) -> double {
      auto m = std::numeric_limits<double>::infinity();
      for (auto c : tree.at(w).children) { m = std::min(m, anchor[c] ? t[c] : self(self, c)); }
      return anchor_t[w] = m;
    };
    anchor_of(anchor_of, v);
    auto new_t = t;
    if (is_top) {
      new_t[v] = anchor_t[v] - (anchor_t[v] - t[v]) * std::exp(u);
    } else {
      auto p = tree.at(v).parent;
      auto y = std::log((anchor_t[v] - t[v]) / (t[v] - t[p])) + u;
      auto r = 1.0 / (1.0 + std::exp(-y));
      new_t[v] = anchor_t[v] - r * (anchor_t[v] - t[p]);
    }
    auto visit = [&](auto&& self, Node_index w) -> void {
      for (auto c : tree.at(w).children) {
        if (anchor[c]) { continue; }
        auto r = (anchor_t[c] - t[c]) / (anchor_t[c] - t[w]);
        new_t[c] = anchor_t[c] - r * (anchor_t[c] - new_t[w]);
        self(self, c);
      }
    };
    visit(visit, v);
    auto out = std::vector<double>{};
    for (Node_index i = 0; i != n; ++i) { if (not tree.at(i).is_tip()) { out.push_back(new_t[i]); } }
    for (Node_index i = 0; i != n; ++i) {
      if (i == tree.root) { continue; }
      auto p = tree.at(i).parent;
      for (auto k = size_t{0}; k != tree.at(i).mutations.size(); ++k) {
        auto a = x[next++];
        auto frac = (a - t[p]) / (t[i] - t[p]);
        out.push_back(new_t[p] + frac * (new_t[i] - new_t[p]));
      }
    }
    return out;
  }
};

auto log_abs_determinant(std::vector<std::vector<double>> m) -> double {
  auto n = m.size();
  auto result = 0.0;
  for (auto k = size_t{0}; k != n; ++k) {
    auto pivot = k;
    for (auto i = k + 1; i != n; ++i) { if (std::abs(m[i][k]) > std::abs(m[pivot][k])) { pivot = i; } }
    std::swap(m[k], m[pivot]);
    result += std::log(std::abs(m[k][k]));
    for (auto i = k + 1; i != n; ++i) {
      auto f = m[i][k] / m[k][k];
      for (auto j = k; j != n; ++j) { m[i][j] -= f * m[k][j]; }
    }
  }
  return result;
}

auto max_time_diff(const Phylo_tree& a, const Phylo_tree& b) -> double {
  auto d = 0.0;
  for (Node_index i = 0; i != std::ssize(a); ++i) {
    d = std::max(d, std::abs(a.at(i).t - b.at(i).t));
    for (size_t k = 0; k != a.at(i).mutations.size(); ++k) {
      d = std::max(d, std::abs(a.at(i).mutations[k].t - b.at(i).mutations[k].t));
    }
  }
  return d;
}

auto cases() -> std::vector<Case> {
  auto out = std::vector<Case>{};
  for (auto dated : {false, true}) {
    out.push_back({.dated = dated});
    out.push_back({.dated = dated, .calibrated = true});
    out.push_back({.dated = dated, .calibrated = true, .anchor_calibrated = true});
    out.push_back({.dated = dated, .calibrated = true, .parts = 3, .tips = 20});
  }
  return out;
}

// Fresh values of the three terms of the part's target that a time move changes
struct Terms { double log_G, log_coalescent, log_calibration; };
auto fresh_terms(Subrun& subrun) -> Terms {
  subrun.invalidate_derived_quantities();
  return {subrun.log_G(), subrun.coalescent_prior_part().calc_partial_log_prior(), subrun.calc_cur_log_calibration_prior()};
}

}  // namespace

// Every term of log alpha against the target recomputed from scratch before and after an accepted proposal, the
// Jacobian against the numerical determinant of the independent map of `Mapper`, the map itself, and the inverse
// proposal
TEST(Local_ratio_move, every_term_matches_a_full_recomputation_and_the_numerical_jacobian) {
  auto pool = ctpl::thread_pool{3};
  auto worst_terms = 0.0, worst_jacobian = 0.0;
  auto checked = 0, checked_top = 0, checked_calibrated = 0, checked_parts = 0;
  for (const auto& c : cases()) {
    SCOPED_TRACE(describe(c));
    auto tree = make_tree(tip_times(c.tips, c.dated), 31);
    auto run = make_run(pool, tree, c);
    run->do_mcmc_steps(1);
    for (auto& subrun : run->subruns_for_testing()) {
      const auto& part = subrun.tree();
      if (c.parts > 1) { ++checked_parts; }
      for (Node_index v = 0; v != std::ssize(part); ++v) {
        if (part.at(v).is_tip() || subrun.is_ratio_anchor(v)) { continue; }
        for (auto u : {0.31, -0.27}) {
          auto before = part;
          auto anchor = std::vector<bool>(std::ssize(part));
          for (Node_index i = 0; i != std::ssize(part); ++i) { anchor[i] = subrun.is_ratio_anchor(i); }
          auto mapper = Mapper{before, anchor, v, v == part.root};
          auto x = mapper.variables(before);
          auto n = x.size();
          auto jacobian = std::vector<std::vector<double>>(n, std::vector<double>(n));
          for (auto j = size_t{0}; j != n; ++j) {
            auto h = 1e-6 * std::max(std::abs(x[j]), 1.0);
            auto at = [&](double k) { auto y = x; y[j] += k * h; return mapper.map(y, u); };
            auto p1 = at(1), m1 = at(-1), p2 = at(2), m2 = at(-2);
            for (auto i = size_t{0}; i != n; ++i) { jacobian[i][j] = (8 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12 * h); }
          }

          auto t0 = fresh_terms(subrun);
          auto result = subrun.ratio_move_with(v, u, -std::numeric_limits<double>::infinity());
          ASSERT_TRUE(result.proposed);
          ASSERT_TRUE(result.accepted);
          auto t1 = fresh_terms(subrun);
          auto check = [&](double incremental, double full) {
            auto d = std::abs(incremental - full);
            worst_terms = std::max(worst_terms, d);
            EXPECT_LT(d, 1e-9 * std::max(1.0, std::abs(full)));
          };
          check(result.delta_log_G, t1.log_G - t0.log_G);
          check(result.delta_log_coalescent_prior, t1.log_coalescent - t0.log_coalescent);
          check(result.delta_log_calibration_prior, t1.log_calibration - t0.log_calibration);
          EXPECT_NEAR(result.log_alpha, result.delta_log_G + result.delta_log_coalescent_prior
                                            + result.delta_log_calibration_prior + result.log_jacobian, 1e-12);

          auto expected_jacobian = log_abs_determinant(jacobian);
          worst_jacobian = std::max(worst_jacobian, std::abs(result.log_jacobian - expected_jacobian));
          EXPECT_NEAR(result.log_jacobian, expected_jacobian, 1e-7);
          auto expected = mapper.map(x, u);
          auto actual = mapper.variables(subrun.tree());
          for (auto i = size_t{0}; i != n; ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-9 * std::max(1.0, std::abs(expected[i]))) << i;
          }

          auto back = subrun.ratio_move_with(v, -u, -std::numeric_limits<double>::infinity());
          ASSERT_TRUE(back.accepted);
          EXPECT_NEAR(back.log_alpha, -result.log_alpha, 1e-7 * (1.0 + std::abs(result.log_alpha)));
          EXPECT_LT(max_time_diff(subrun.tree(), before), 1e-7);
          ++checked;
          if (v == part.root) { ++checked_top; }
          if (c.calibrated && result.delta_log_calibration_prior != 0.0) { ++checked_calibrated; }
        }
      }
    }
  }
  std::cerr << checked << " proposals (" << checked_top << " at the root, " << checked_calibrated
            << " moving a calibrated node); largest term difference " << worst_terms << ", largest Jacobian difference "
            << worst_jacobian << "\n";
  EXPECT_GT(checked_top, 0);
  EXPECT_GT(checked_calibrated, 0);
  EXPECT_GT(checked_parts, 3);
}

// A rejected proposal leaves the part exactly as it was, and anchors never move
TEST(Local_ratio_move, rejection_restores_the_part_and_anchors_stay) {
  auto pool = ctpl::thread_pool{3};
  for (const auto& c : cases()) {
    SCOPED_TRACE(describe(c));
    auto tree = make_tree(tip_times(c.tips, c.dated), 37);
    auto run = make_run(pool, tree, c);
    run->do_mcmc_steps(1);
    for (auto& subrun : run->subruns_for_testing()) {
      for (Node_index v = 0; v != std::ssize(subrun.tree()); ++v) {
        if (subrun.tree().at(v).is_tip() || subrun.is_ratio_anchor(v)) { continue; }
        auto before = subrun.tree();
        auto t0 = fresh_terms(subrun);
        auto result = subrun.ratio_move_with(v, 0.4, std::numeric_limits<double>::infinity());
        EXPECT_FALSE(result.accepted);
        EXPECT_EQ(max_time_diff(subrun.tree(), before), 0.0);
        auto t1 = fresh_terms(subrun);
        EXPECT_EQ(t1.log_G, t0.log_G);
        EXPECT_NEAR(t1.log_coalescent, t0.log_coalescent, 1e-10 * std::max(1.0, std::abs(t0.log_coalescent)));

        auto accepted = subrun.ratio_move_with(v, -0.4, -std::numeric_limits<double>::infinity());
        ASSERT_TRUE(accepted.accepted);
        for (Node_index i = 0; i != std::ssize(before); ++i) {
          if (subrun.is_ratio_anchor(i)) { EXPECT_EQ(subrun.tree().at(i).t, before.at(i).t) << i; }
        }
      }
    }
  }
}

}  // namespace delphy
