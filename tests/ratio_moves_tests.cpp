#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <sstream>

#include "ctpl_stl.h"

#include "api.h"

#include "calibration.h"
#include "phylo_tree.h"
#include "pop_model.h"
#include "run.h"

namespace delphy {

namespace {

constexpr auto k_n0 = 1000.0;  // days
constexpr auto k_sites = 120;
constexpr auto k_mu = 2e-4;    // per site per day

using Anchors = Run::Global_scale_anchors;

// Kingman tree under a constant population, Jukes-Cantor mutations.  `tip_times` gives the sampling times (all 0 for
// one date); tips are added to the active set as the walk backwards reaches them.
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
    node.name = "n" + std::to_string(next);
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

auto one_date(int n) -> std::vector<double> { return std::vector<double>(n, 0.0); }
auto dated(int n) -> std::vector<double> {
  auto out = std::vector<double>(n, 0.0);
  for (auto i = 0; i < n / 3; ++i) { out[i] = -150.0 * (i + 1); }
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
  std::ranges::sort(out);
  return out;
}

// Root and a clade below it, lognormal around their current ages with wide hard bounds
auto make_calibrations(const Phylo_tree& tree) -> Calibration_set {
  auto cfg = std::ostringstream{};
  cfg.precision(17);
  cfg << "version 1\n\n";
  auto add = [&](const std::string& name, Node_index node) {
    auto age_years = -tree.at(node).t / 365.0;
    cfg << "calibration " << name << "\n  taxa ";
    if (node == tree.root) { cfg << "all"; } else { for (const auto& s : tips_under(tree, node)) { cfg << s << " "; } }
    cfg << "\n  age_units years_bp\n  age_reference_year 2020\n  distribution lognormal\n  median " << age_years * 1.1
        << "\n  sigma 0.25\n  oldest " << age_years * 6 << "\n  youngest " << age_years * 0.2 << "\nend\n";
  };
  add("root", tree.root);
  for (auto c : tree.at(tree.root).children) {
    if (not tree.at(c).is_tip() && std::ssize(tips_under(tree, c)) >= 3) { add("clade", c); break; }
  }
  auto is = std::istringstream{cfg.str()};
  return read_calibration_config(is);
}

enum class Population { exponential, staircase, log_linear };

struct Case {
  Population population = Population::exponential;
  bool dated = false;
  bool sample_mu = true;
  bool sample_g = true;
  bool calibrated = false;
  bool correct = true;
  Anchors anchors = Anchors::ratio;
};

auto describe(const Case& c) -> std::string {
  return std::string{c.population == Population::exponential ? "exp"
                     : c.population == Population::staircase ? "staircase" : "log-linear"}
      + (c.dated ? ", dated" : ", one date") + (c.sample_mu ? "" : ", mu fixed") + (c.sample_g ? "" : ", g fixed")
      + (c.calibrated ? ", calibrated" : "") + (c.correct ? ", exact" : ", cell prior")
      + (c.anchors == Anchors::ratio_with_calibrations ? ", calibrated anchors" : "");
}

auto make_pop(const Case& c) -> std::shared_ptr<Pop_model> {
  if (c.population == Population::exponential) { return std::make_shared<Exp_pop_model>(0.0, k_n0, 5e-4, 0.0); }
  return std::make_shared<Skygrid_pop_model>(
      std::vector<double>{-2000.0, -900.0, -300.0, 0.0}, std::vector<double>{7.2, 6.5, 6.9, 6.1},
      c.population == Population::staircase ? Skygrid_pop_model::Type::k_staircase
                                            : Skygrid_pop_model::Type::k_log_linear);
}

auto copy_of(const Pop_model& pop) -> std::shared_ptr<Pop_model> {
  if (typeid(pop) == typeid(Exp_pop_model)) { return std::make_shared<Exp_pop_model>(static_cast<const Exp_pop_model&>(pop)); }
  return std::make_shared<Skygrid_pop_model>(static_cast<const Skygrid_pop_model&>(pop));
}

auto make_run(ctpl::thread_pool& pool, const Phylo_tree& tree, const Case& c, const Phylo_tree& calibration_tree,
              uint32_t seed = 8) -> std::unique_ptr<Run> {
  auto t_step = k_n0 / 20.0;
  auto run = std::make_unique<Run>(pool, std::mt19937{seed}, seed, tree, t_step);
  run->set_pop_model(make_pop(c));
  run->set_mu(k_mu);
  run->set_hky_kappa(1.0);
  run->set_hky_pi({0.25, 0.25, 0.25, 0.25});
  run->set_mu_prior_alpha(20.0);
  run->set_mu_prior_beta(20.0 / k_mu);
  run->set_pop_g_prior_mu(0.0);
  run->set_pop_g_prior_scale(2e-4);
  run->set_pop_g_min(-2e-3);
  run->set_pop_g_max(2e-3);
  run->set_alpha_move_enabled(false);
  run->set_local_moves_per_global_move(200);
  run->set_topology_moves_enabled(true);
  run->set_coal_prior_fixed_t_step(t_step);
  run->set_mu_move_enabled(c.sample_mu);
  run->set_pop_growth_rate_move_enabled(c.population == Population::exponential && c.sample_g);
  if (c.correct) { run->set_exact_coalescent_correction(true); }
  if (c.calibrated) { run->set_calibrations(make_calibrations(calibration_tree)); }
  run->set_global_scale_anchors(c.anchors);
  return run;
}

auto exactly_equal(const Phylo_tree& a, const Phylo_tree& b) -> bool {
  if (a.root != b.root || std::ssize(a) != std::ssize(b)) { return false; }
  for (Node_index i = 0; i != std::ssize(a); ++i) { if (not (a.at(i) == b.at(i))) { return false; } }
  return true;
}

auto max_time_diff(const Phylo_tree& a, const Phylo_tree& b) -> double {
  auto d = 0.0;
  for (Node_index i = 0; i != std::ssize(a); ++i) {
    d = std::max(d, std::abs(a.at(i).t - b.at(i).t));
    if (a.at(i).mutations.size() != b.at(i).mutations.size()) { return std::numeric_limits<double>::infinity(); }
    for (size_t k = 0; k != a.at(i).mutations.size(); ++k) {
      d = std::max(d, std::abs(a.at(i).mutations[k].t - b.at(i).mutations[k].t));
    }
  }
  return d;
}

auto same_bits(double a, double b) -> bool {
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}

}  // namespace

// With one sampling date and no calibrated anchors every anchor is zero, and the ratio move is the joint time-scale
// move of `global_scale_move_with`: the same proposal and the same acceptance give bit-identical states
TEST(Ratio_root_move, with_one_date_it_is_bit_for_bit_the_joint_time_scale_move) {
  auto pool = ctpl::thread_pool{1};
  auto draws = std::mt19937_64{12};
  for (auto population : {Population::exponential, Population::staircase}) {
    for (auto calibrated : {false, true}) {
      for (auto correct : {true, false}) {
        auto c = Case{.population = population, .calibrated = calibrated, .correct = correct};
        SCOPED_TRACE(describe(c));
        auto tree = make_tree(one_date(10), 5);
        auto old_run = make_run(pool, tree, c, tree);
        auto new_run = make_run(pool, tree, c, tree);
        auto accepted = 0;
        for (auto i = 0; i != 40; ++i) {
          old_run->do_mcmc_steps(200);
          new_run->do_mcmc_steps(200);
          ASSERT_TRUE(exactly_equal(old_run->tree(), new_run->tree())) << i;
          auto u = std::uniform_real_distribution<double>{-0.3, 0.3}(draws);
          auto draw = std::uniform_real_distribution<double>{0.0, 1.0}(draws);
          auto a = old_run->global_scale_move_with(u, draw);
          auto b = new_run->ratio_root_move_with(u, draw);
          ASSERT_EQ(a.accepted, b.accepted) << i;
          ASSERT_TRUE(same_bits(a.log_jacobian, b.log_jacobian)) << i << ": " << a.log_jacobian << " " << b.log_jacobian;
          ASSERT_TRUE(same_bits(a.log_alpha, b.log_alpha)) << i;
          ASSERT_TRUE(exactly_equal(old_run->tree(), new_run->tree())) << i;
          ASSERT_TRUE(same_bits(old_run->mu(), new_run->mu()));
          ASSERT_TRUE(same_bits(old_run->log_posterior(), new_run->log_posterior()));
          accepted += a.accepted ? 1 : 0;
        }
        EXPECT_GT(accepted, 2);
        EXPECT_LT(accepted, 40);
      }
    }
  }
}

namespace {

// The map of the ratio move written from its definition, independently of Run: inner-node ages and mutation ages
// (back from the latest sample), then mu, then n0 and g or the gammas.
struct Mapper {
  const Phylo_tree& tree;
  Case c;
  std::vector<bool> frozen;     // samples, and the calibrated anchors
  double t_ref;

  auto variables(const Phylo_tree& t, double mu, const Pop_model& pop) const -> std::vector<double> {
    auto x = std::vector<double>{};
    for (Node_index i = 0; i != std::ssize(t); ++i) { if (not t.at(i).is_tip()) { x.push_back(t_ref - t.at(i).t); } }
    for (Node_index i = 0; i != std::ssize(t); ++i) { for (const auto& m : t.at(i).mutations) { x.push_back(t_ref - m.t); } }
    if (c.sample_mu) { x.push_back(mu); }
    if (c.population == Population::exponential) {
      const auto& e = static_cast<const Exp_pop_model&>(pop);
      x.push_back(e.pop_at_t0());
      if (c.sample_g) { x.push_back(e.growth_rate()); }
    } else {
      for (auto g : static_cast<const Skygrid_pop_model&>(pop).gamma()) { x.push_back(g); }
    }
    return x;
  }

  auto map(const std::vector<double>& x, double u) const -> std::vector<double> {
    auto n = static_cast<Node_index>(std::ssize(tree));
    auto age = std::vector<double>(n);
    auto next = size_t{0};
    for (Node_index i = 0; i != n; ++i) { age[i] = tree.at(i).is_tip() ? t_ref - tree.at(i).t : x[next++]; }
    // anchor m_v: oldest frozen node below v
    auto anchor = std::vector<double>(n, -1.0);
    auto anchor_of = [&](auto&& self, Node_index v) -> double {
      auto m = -std::numeric_limits<double>::infinity();
      for (auto c : tree.at(v).children) { m = std::max(m, frozen[c] ? age[c] : self(self, c)); }
      return anchor[v] = m;
    };
    anchor_of(anchor_of, tree.root);
    auto new_age = age;
    auto moved = std::vector<bool>(n, false);
    auto visit = [&](auto&& self, Node_index v) -> void {
      if (tree.at(v).is_tip() || (frozen[v] && v != tree.root)) { return; }
      moved[v] = true;
      if (v == tree.root) {
        new_age[v] = anchor[v] + std::exp(std::log(age[v] - anchor[v]) + u);
      } else {
        auto p = tree.at(v).parent;
        auto r = (age[v] - anchor[v]) / (age[p] - anchor[v]);
        new_age[v] = anchor[v] + r * (new_age[p] - anchor[v]);
      }
      for (auto c : tree.at(v).children) { self(self, c); }
    };
    visit(visit, tree.root);
    auto out = std::vector<double>{};
    for (Node_index i = 0; i != n; ++i) { if (not tree.at(i).is_tip()) { out.push_back(new_age[i]); } }
    for (Node_index i = 0; i != n; ++i) {
      for (auto k = size_t{0}; k != tree.at(i).mutations.size(); ++k) {
        auto p = tree.at(i).parent;
        auto a = x[next++];
        auto frac = (a - age[i]) / (age[p] - age[i]);
        out.push_back(new_age[i] + frac * (new_age[p] - new_age[i]));
      }
    }
    auto s = std::exp(u);
    if (c.sample_mu) { out.push_back(x[next++] / s); }
    if (c.population == Population::exponential) {
      out.push_back(x[next++] * s);
      if (c.sample_g) { out.push_back(x[next++] / s); }
    } else {
      while (next != x.size()) { out.push_back(x[next++] + u); }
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

auto cases() -> std::vector<Case> {
  auto out = std::vector<Case>{};
  for (auto dated : {false, true}) {
    for (auto sample_mu : {true, false}) {
      for (auto sample_g : {true, false}) { out.push_back({.dated = dated, .sample_mu = sample_mu, .sample_g = sample_g}); }
      out.push_back({.population = Population::staircase, .dated = dated, .sample_mu = sample_mu, .sample_g = false});
      out.push_back({.population = Population::log_linear, .dated = dated, .sample_mu = sample_mu, .sample_g = false});
    }
    out.push_back({.dated = dated, .calibrated = true});
    out.push_back({.dated = dated, .calibrated = true, .anchors = Anchors::ratio_with_calibrations});
  }
  return out;
}

}  // namespace

// The Jacobian of the move against the determinant of the Jacobian matrix of the map, by a five-point central
// difference of the independent map of `Mapper` (n = 8 tips, so the matrix is small)
TEST(Ratio_root_move, jacobian_matches_a_numerical_determinant_of_the_whole_map) {
  auto pool = ctpl::thread_pool{1};
  auto worst = 0.0;
  for (const auto& c : cases()) {
    SCOPED_TRACE(describe(c));
    auto tree = make_tree(c.dated ? dated(8) : one_date(8), 23);
    for (auto u : {0.07, -0.05}) {
      auto run = make_run(pool, tree, c, tree);
      run->do_mcmc_steps(0);
      auto before = run->tree();
      auto t_ref = -std::numeric_limits<double>::infinity();
      for (Node_index i = 0; i != std::ssize(before); ++i) { if (before.at(i).is_tip()) { t_ref = std::max(t_ref, static_cast<double>(before.at(i).t_max)); } }
      auto frozen = std::vector<bool>(std::ssize(before));
      for (Node_index i = 0; i != std::ssize(before); ++i) { frozen[i] = before.at(i).is_tip(); }
      if (c.anchors == Anchors::ratio_with_calibrations) {
        for (auto v : run->calibration_nodes()) { if (v != before.root) { frozen[v] = true; } }
      }
      auto mapper = Mapper{before, c, frozen, t_ref};
      auto x = mapper.variables(before, run->mu(), run->pop_model());
      auto n = x.size();
      auto jacobian = std::vector<std::vector<double>>(n, std::vector<double>(n));
      for (auto j = size_t{0}; j != n; ++j) {
        auto h = 1e-3 * std::max(std::abs(x[j]), 1e-6);
        auto at = [&](double k) { auto y = x; y[j] += k * h; return mapper.map(y, u); };
        auto p1 = at(1), m1 = at(-1), p2 = at(2), m2 = at(-2);
        for (auto i = size_t{0}; i != n; ++i) { jacobian[i][j] = (8 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12 * h); }
      }
      auto result = run->ratio_root_move_with(u, 0.0);
      ASSERT_TRUE(result.accepted);
      auto expected_jacobian = log_abs_determinant(jacobian);
      worst = std::max(worst, std::abs(result.log_jacobian - expected_jacobian));
      EXPECT_NEAR(result.log_jacobian, expected_jacobian, 1e-8);
      auto expected = mapper.map(x, u);
      auto actual = mapper.variables(run->tree(), run->mu(), run->pop_model());
      ASSERT_EQ(actual.size(), expected.size());
      for (auto i = size_t{0}; i != actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-9 * std::max(1.0, std::abs(expected[i]))) << i;
      }

      // The inverse proposal restores the state and has the opposite ratio
      auto back = run->ratio_root_move_with(-u, 0.0);
      ASSERT_TRUE(back.accepted);
      EXPECT_NEAR(back.log_alpha, -result.log_alpha, 1e-7 * (1.0 + std::abs(result.log_alpha)));
      EXPECT_LT(max_time_diff(run->tree(), before), 1e-8);
    }
  }
  std::cerr << "largest Jacobian difference " << worst << "\n";
}

// log alpha against the difference of the full posteriors of two freshly built runs, plus the Jacobian
TEST(Ratio_root_move, ratio_equals_the_difference_of_freshly_built_runs) {
  auto pool = ctpl::thread_pool{1};
  for (auto c : cases()) {
    for (auto correct : {true, false}) {
      c.correct = correct;
      SCOPED_TRACE(describe(c));
      auto tree = make_tree(c.dated ? dated(12) : one_date(12), 31);
      auto run = make_run(pool, tree, c, tree);
      run->do_mcmc_steps(0);
      auto before = run->log_posterior();
      auto result = run->ratio_root_move_with(0.04, 0.0);
      ASSERT_TRUE(std::isfinite(result.log_alpha));
      ASSERT_TRUE(result.accepted);
      auto fresh = make_run(pool, run->tree(), c, tree);
      fresh->set_pop_model(copy_of(run->pop_model()));
      fresh->set_mu(run->mu());
      auto after = fresh->log_posterior();
      EXPECT_NEAR(result.log_alpha, after - before + result.log_jacobian, 1e-7 * (1.0 + std::abs(before)));
      EXPECT_NEAR(run->log_posterior(), after, 1e-7 * (1.0 + std::abs(after)));
    }
  }
}

// A rejected proposal restores the state exactly; samples and calibrated anchors never move
TEST(Ratio_root_move, rejection_restores_the_state_and_frozen_nodes_stay) {
  auto pool = ctpl::thread_pool{1};
  auto c = Case{.dated = true, .calibrated = true, .anchors = Anchors::ratio_with_calibrations};
  auto tree = make_tree(dated(12), 3);
  auto run = make_run(pool, tree, c, tree);
  run->do_mcmc_steps(0);
  auto before = run->tree();
  auto posterior = run->log_posterior();
  // The random tree differs between standard libraries: find a scale whose ratio is below 1, so that a draw of 1 rejects
  auto log_scale = 0.0;
  for (auto u : {0.2, -0.2, 0.5, -0.5, 1.0, -1.0}) {
    auto probe = make_run(pool, tree, c, tree);
    probe->do_mcmc_steps(0);
    auto trial = probe->ratio_root_move_with(u, 1.0);
    if (not trial.accepted && std::isfinite(trial.log_alpha)) { log_scale = u; break; }
  }
  ASSERT_NE(log_scale, 0.0);
  auto result = run->ratio_root_move_with(log_scale, 1.0);
  EXPECT_FALSE(result.accepted);
  EXPECT_TRUE(exactly_equal(run->tree(), before));
  EXPECT_EQ(run->log_posterior(), posterior);
  auto calibrated = run->calibration_nodes();
  ASSERT_TRUE(run->ratio_root_move_with(-0.3, 0.0).accepted);
  for (Node_index i = 0; i != std::ssize(before); ++i) {
    auto frozen = before.at(i).is_tip()
        || (i != before.root && std::ranges::find(calibrated, i) != calibrated.end());
    if (frozen) { EXPECT_EQ(run->tree().at(i).t, before.at(i).t) << i; }
  }
  EXPECT_NE(run->tree().at_root().t, before.at_root().t);
}

// Large shrinking proposals that would put a node below a sample are no longer outside the support: nodes stay above
// their anchors
TEST(Ratio_root_move, large_shrinking_proposals_keep_every_node_above_its_samples) {
  auto pool = ctpl::thread_pool{1};
  auto c = Case{.dated = true, .sample_g = false};  // g / s would leave its bounds
  auto tree = make_tree(dated(12), 9);
  auto old_run = make_run(pool, tree, c, tree);
  auto new_run = make_run(pool, tree, c, tree);
  auto a = old_run->global_scale_move_with(-3.0, 0.0);
  auto b = new_run->ratio_root_move_with(-3.0, 0.0);
  EXPECT_EQ(a.log_alpha, -std::numeric_limits<double>::infinity());
  EXPECT_TRUE(std::isfinite(b.log_alpha));
}

// The anchors and the fast population moves are written to and read back from the API parameters; a file without them
// means the youngest-sample anchors and the historical population moves
TEST(Ratio_root_move, the_configuration_round_trips_through_the_api_params) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(dated(10), 4);
  for (auto anchors : {Anchors::youngest_sample, Anchors::ratio, Anchors::ratio_with_calibrations}) {
    for (auto fast : {false, true}) {
      auto c = Case{.dated = true, .calibrated = true, .anchors = anchors};
      auto run = make_run(pool, tree, c, tree);
      run->set_fast_global_step(fast);
      run->set_global_scale_move_window(0.07);
      run->set_global_scale_moves_per_global_move(2);
      run->set_global_scale_move_enabled(true);
      run->do_mcmc_steps(400);
      auto params = run_to_api_params(*run);
      auto restored = std::make_unique<delphy::Run>(pool, std::mt19937{77}, 77, run->tree(), run->coalescent_prior_t_step());
      restored->set_topology_moves_enabled(false);
      apply_api_params_to_run(params.data(), *restored);
      EXPECT_EQ(restored->global_scale_anchors(), anchors);
      EXPECT_EQ(restored->fast_global_step(), fast);
      EXPECT_TRUE(restored->global_scale_move_enabled());
    }
  }
}

}  // namespace delphy
