// Tests for the exact coalescent correction with a free topology (single tree partition part).
//
// The reference genealogies here come from a forward Kingman simulation that shares no code with the
// production coalescent: the pairwise hazard 1 / N(t) is integrated numerically from `Pop_model::pop_at_time`,
// which is the definition of the population curve, not part of the density being tested.  All numbers are
// test inputs.

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <numbers>
#include <numeric>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "ctpl_stl.h"

#include "api.h"
#include "calibration.h"
#include "coalescent_grid.h"
#include "history_gibbs.h"
#include "estd.h"
#include "phylo_tree.h"
#include "phylo_tree_calc.h"
#include "pop_model.h"
#include "run.h"

namespace delphy {

namespace {

using Type = Skygrid_pop_model::Type;

constexpr auto k_n0 = 1000.0;  // days

// Integrates the pair coalescence hazard backwards from `t` until `budget` is used up or `t_stop` is reached.
// Returns the time reached and leaves the unused budget in `budget`.
auto integrate_hazard_back(const Pop_model& pop, double t, double t_stop, double pairs, double& budget) -> double {
  while (t > t_stop) {
    auto n = pop.pop_at_time(t);
    auto dt = std::min(t - t_stop, n / pairs / 400.0);
    auto h = pairs / pop.pop_at_time(t - 0.5 * dt);   // midpoint rule
    if (h * dt >= budget) { return t - budget / h; }
    budget -= h * dt;
    t -= dt;
  }
  return t_stop;
}

// A Kingman genealogy for tips sampled at `tip_times` under the curve `pop`, no mutations (one invariant site)
// `merges`, if given, fixes the topology: the pairs of nodes (tips 0..n-1, then inner nodes n, n+1, ... in the order
// they are made) that coalesce, in order; only the times are drawn then
auto ref_kingman_tree(const std::vector<double>& tip_times, const Pop_model& pop, std::mt19937_64& g,
                      const std::vector<std::pair<Node_index, Node_index>>* merges = nullptr) -> Phylo_tree {
  auto num_tips = std::ssize(tip_times);
  auto tree = Phylo_tree{static_cast<int>(2 * num_tips - 1)};
  tree.ref_sequence = Real_sequence(1, Real_seq_letter::A);
  auto order = std::vector<int>{};
  for (auto i = 0; i != num_tips; ++i) {
    tree.at(i).t = tree.at(i).t_min = tree.at(i).t_max = tip_times[i];
    tree.at(i).name = "S" + std::to_string(i);
    order.push_back(i);
  }
  std::ranges::sort(order, [&](int a, int b) { return tip_times[a] > tip_times[b]; });
  auto active = std::vector<Node_index>{};
  auto next_tip = 0;
  auto t = tip_times[order[0]];
  while (next_tip != num_tips && tip_times[order[next_tip]] == t) { active.push_back(order[next_tip++]); }
  auto next = static_cast<Node_index>(num_tips);
  while (next_tip != num_tips || std::ssize(active) > 1) {
    auto budget = std::exponential_distribution<double>{1.0}(g);
    while (true) {
      auto k = static_cast<double>(std::ssize(active));
      auto t_stop = next_tip != num_tips ? tip_times[order[next_tip]] : -1e300;
      if (k < 2) {   // nothing can coalesce before the next sample joins
        t = t_stop;
      } else {
        t = integrate_hazard_back(pop, t, t_stop, k * (k - 1) / 2.0, budget);
        if (t > t_stop) { break; }
      }
      while (next_tip != num_tips && tip_times[order[next_tip]] == t) { active.push_back(order[next_tip++]); }
    }
    auto x = Node_index{}, y = Node_index{};
    if (merges == nullptr) {
      auto i = g() % active.size(); x = active[i]; active[i] = active.back(); active.pop_back();
      auto j = g() % active.size(); y = active[j]; active[j] = active.back(); active.pop_back();
    } else {
      std::tie(x, y) = merges->at(next - num_tips);
      std::erase(active, x);
      std::erase(active, y);
    }
    auto& node = tree.at(next);
    node.t = t;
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
  return tree;
}

auto topology_signature(const Phylo_tree& tree, Node_index node) -> std::string {
  if (tree.at(node).is_tip()) { return tree.at(node).name; }
  auto a = topology_signature(tree, tree.at(node).left_child());
  auto b = topology_signature(tree, tree.at(node).right_child());
  if (b < a) { std::swap(a, b); }
  return absl::StrCat("(", a, ",", b, ")");
}
auto topology_signature(const Phylo_tree& tree) -> std::string { return topology_signature(tree, tree.root); }

struct Summary {
  std::string topology;
  double root_age;    // relative to the youngest tip
  double first_age;   // age of the youngest coalescence
};

auto summarize(const Phylo_tree& tree) -> Summary {
  auto t_ref = -std::numeric_limits<double>::max();
  auto first = std::numeric_limits<double>::max();
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) { t_ref = std::max(t_ref, tree.at(node).t); }
  }
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_inner_node()) { first = std::min(first, t_ref - tree.at(node).t); }
  }
  return {topology_signature(tree), t_ref - tree.at_root().t, first};
}

// Configuration of a test chain
struct Chain_config {
  std::shared_ptr<Pop_model> pop = {};
  double t_step = 0.0;
  double cell_growth = 1.0;             // geometric grid when above 1; `t_step` is then the youngest cell
  bool correct = true;
  bool topology = true;
  int parts = 1;
  int batch = 5;
  // Skygrid only: smoothness (fixed) and the Gamma(alpha, beta) prior on 1 / N_bar, proper so that joint draws exist
  double tau = 1.0;
  double inv_nbar_alpha = 0.0;
  double inv_nbar_beta = 0.0;
  Calibration_set calibrations = {};
  bool threshold = false;               // threshold partitioning on `parts` parts
  double single_part_probability = 0.02;
};

auto make_run(ctpl::thread_pool& pool, const Phylo_tree& tree, uint32_t seed, const Chain_config& c)
    -> std::unique_ptr<Run> {
  auto run = std::make_unique<Run>(pool, std::mt19937{seed}, seed, tree, c.t_step);
  run->set_pop_model(c.pop);
  run->set_mu(1e-13);
  run->set_mu_move_enabled(false);
  run->set_alpha_move_enabled(false);
  run->set_final_pop_size_move_enabled(false);
  run->set_pop_growth_rate_move_enabled(false);
  run->set_skygrid_tau(c.tau);
  run->set_skygrid_inv_nbar_prior_alpha(c.inv_nbar_alpha);
  run->set_skygrid_inv_nbar_prior_beta(c.inv_nbar_beta);
  run->set_skygrid_low_gamma_barrier_enabled(false);
  run->set_num_parts(c.parts);
  if (c.threshold) {
    run->set_threshold_partition_params(0.5, 1.0, 4, c.single_part_probability);
    run->set_threshold_partitioning(true);
  }
  run->set_local_moves_per_global_move(c.batch);
  run->set_topology_moves_enabled(c.topology);
  run->set_coal_prior_fixed_t_step(c.t_step);
  if (c.cell_growth != 1.0) { run->set_coal_prior_cell_growth(c.cell_growth); }
  if (not c.calibrations.empty()) { run->set_calibrations(c.calibrations); }
  if (c.correct) { run->set_exact_coalescent_correction(true); }
  return run;
}

// A Skygrid curve drawn from the prior of `make_run`: 1 / N_bar ~ Gamma(alpha, beta), increments ~ Normal(0, 1/tau)
auto ref_skygrid_draw(const std::vector<double>& x, Type type, const Chain_config& c, std::mt19937_64& g)
    -> std::shared_ptr<Skygrid_pop_model> {
  auto u = std::gamma_distribution<double>{c.inv_nbar_alpha, 1.0 / c.inv_nbar_beta}(g);
  auto gamma = std::vector<double>(x.size(), 0.0);
  for (auto k = 1; k != std::ssize(x); ++k) {
    gamma[k] = gamma[k - 1] + std::normal_distribution<double>{0.0, 1.0 / std::sqrt(c.tau)}(g);
  }
  auto mean = 0.0; for (auto v : gamma) { mean += v; } mean /= std::ssize(gamma);
  for (auto& v : gamma) { v += -std::log(u) - mean; }
  return std::make_shared<Skygrid_pop_model>(x, gamma, type);
}

// Pearson statistic of the homogeneity of two samples of categories, and its degrees of freedom
auto two_sample_chi2(const std::map<std::string, int>& a, const std::map<std::string, int>& b) -> std::pair<double, int> {
  auto na = 0.0, nb = 0.0;
  for (const auto& [k, v] : a) { na += v; }
  for (const auto& [k, v] : b) { nb += v; }
  auto keys = std::map<std::string, int>{};
  for (const auto& [k, v] : a) { keys[k] += v; }
  for (const auto& [k, v] : b) { keys[k] += v; }
  auto chi2 = 0.0;
  for (const auto& [k, total] : keys) {
    auto oa = a.contains(k) ? a.at(k) : 0;
    auto ob = b.contains(k) ? b.at(k) : 0;
    auto ea = total * na / (na + nb), eb = total * nb / (na + nb);
    chi2 += (oa - ea) * (oa - ea) / ea + (ob - eb) * (ob - eb) / eb;
  }
  return {chi2, static_cast<int>(std::ssize(keys)) - 1};
}

// Upper 1e-4 quantile of chi-squared with `df` degrees of freedom (Wilson-Hilferty), a deliberately strict gate
// for a unit test that runs on every build
auto chi2_gate(int df) -> double {
  auto z = 3.719;
  auto h = 2.0 / (9.0 * df);
  return df * std::pow(1.0 - h + z * std::sqrt(h), 3);
}

auto z_of_means(const std::vector<double>& a, const std::vector<double>& b) -> double {
  auto moments = [](const std::vector<double>& v) {
    auto m = 0.0; for (auto x : v) { m += x; } m /= std::ssize(v);
    auto s = 0.0; for (auto x : v) { s += (x - m) * (x - m); } s /= (std::ssize(v) - 1);
    return std::pair{m, s / std::ssize(v)};
  };
  auto [ma, va] = moments(a);
  auto [mb, vb] = moments(b);
  return (ma - mb) / std::sqrt(va + vb);
}

struct Stationarity {
  std::pair<double, int> topology_chi2;
  double z_root_age;
  double z_first_age;
  int64_t topology_changes;
  double batch_acceptance;
};

// `chains` chains, each started from an independent reference draw and run for `iterations` batches; their
// endpoints are compared with a second, independent set of reference draws.  For a kernel that leaves the
// target invariant the endpoints are exact draws.
auto run_stationarity(int chains, int iterations, const std::vector<double>& tip_times, const Chain_config& c,
                      uint64_t seed, const std::vector<double>& skygrid_x = {}, Type type = Type::k_staircase)
    -> Stationarity {
  auto pool = ctpl::thread_pool{1};
  auto g = std::mt19937_64{seed};
  auto ref_topologies = std::map<std::string, int>{};
  auto mcmc_topologies = std::map<std::string, int>{};
  auto ref_root = std::vector<double>{}, mcmc_root = std::vector<double>{};
  auto ref_first = std::vector<double>{}, mcmc_first = std::vector<double>{};
  auto changes = int64_t{0};
  auto proposed = int64_t{0}, accepted = int64_t{0};
  for (auto i = 0; i != chains; ++i) {
    auto config = c;
    if (not skygrid_x.empty()) { config.pop = ref_skygrid_draw(skygrid_x, type, c, g); }
    auto ref = summarize(ref_kingman_tree(tip_times, *config.pop, g));
    ++ref_topologies[ref.topology];
    ref_root.push_back(ref.root_age);
    ref_first.push_back(ref.first_age);

    if (not skygrid_x.empty()) { config.pop = ref_skygrid_draw(skygrid_x, type, c, g); }
    auto run = make_run(pool, ref_kingman_tree(tip_times, *config.pop, g), static_cast<uint32_t>(g()), config);
    auto last = topology_signature(run->tree());
    for (auto it = 0; it != iterations; ++it) {
      run->do_mcmc_steps(c.batch);
      auto now = topology_signature(run->tree());
      if (now != last) { ++changes; last = now; }
    }
    auto end = summarize(run->tree());
    ++mcmc_topologies[end.topology];
    mcmc_root.push_back(end.root_age);
    mcmc_first.push_back(end.first_age);
    proposed += run->exact_coalescent_batches_proposed();
    accepted += run->exact_coalescent_batches_accepted();
  }
  return {two_sample_chi2(mcmc_topologies, ref_topologies), z_of_means(mcmc_root, ref_root),
          z_of_means(mcmc_first, ref_first), changes,
          proposed > 0 ? static_cast<double>(accepted) / proposed : 1.0};
}

auto print(const std::string& label, const Stationarity& s) -> void {
  std::cerr << absl::StreamFormat(
      "EXACT-FREE %s: topology chi2 %.1f on %d df (gate %.1f), z(root age) %+.2f, z(first age) %+.2f, "
      "%d topology changes, batch acceptance %.3f\n",
      label, s.topology_chi2.first, s.topology_chi2.second, chi2_gate(s.topology_chi2.second),
      s.z_root_age, s.z_first_age, s.topology_changes, s.batch_acceptance);
}

auto staircase_knots() -> std::vector<double> { return {-1.5 * k_n0, -1.0 * k_n0, -0.5 * k_n0, -0.2 * k_n0, 0.0}; }

}  // namespace

// ---------------------------------------------------------------------------------------------
// 1. What is accepted and what is still refused
// ---------------------------------------------------------------------------------------------

TEST(Exact_free_topology_test, a_free_topology_is_accepted_with_one_part_only) {
  auto pool = ctpl::thread_pool{2};
  auto g = std::mt19937_64{1};
  auto pop = std::make_shared<Const_pop_model>(k_n0);
  auto tree = ref_kingman_tree(std::vector<double>(8, 0.0), *pop, g);
  auto c = Chain_config{.pop = pop, .t_step = k_n0, .correct = false};

  {  // topology moves first, then the correction
    auto run = make_run(pool, tree, 7, c);
    EXPECT_NO_THROW(run->set_exact_coalescent_correction(true));
    EXPECT_NO_THROW(run->do_mcmc_steps(50));
  }
  {  // the correction first (fixed topology), then topology moves
    auto fixed = c;
    fixed.topology = false;
    auto run = make_run(pool, tree, 7, fixed);
    run->set_exact_coalescent_correction(true);
    EXPECT_NO_THROW(run->set_topology_moves_enabled(true));
  }
  {  // several parts are refused, in either order and when the parts change afterwards
    auto two = c;
    two.parts = 2;
    auto run = make_run(pool, tree, 7, two);
    EXPECT_THROW(run->set_exact_coalescent_correction(true), std::invalid_argument);
    EXPECT_FALSE(run->exact_coalescent_correction());

    auto fixed = two;
    fixed.topology = false;
    auto run2 = make_run(pool, tree, 7, fixed);
    run2->set_exact_coalescent_correction(true);
    EXPECT_THROW(run2->set_topology_moves_enabled(true), std::invalid_argument);

    auto run3 = make_run(pool, ref_kingman_tree(std::vector<double>(60, 0.0), *pop, g), 7, c);
    run3->set_exact_coalescent_correction(true);
    run3->set_num_parts(2);
    EXPECT_THROW(run3->do_mcmc_steps(50), std::invalid_argument);
  }
  {  // calibrations with a free topology combine with the correction in either order, still on one part only
    auto config = std::string{
        "version 1\n\ncalibration root\n  taxa all\n  age_units years_bp\n  age_reference_year 2020\n"
        "  distribution uniform\n  youngest 0.1\n  oldest 100\nend\n"};
    auto is = std::istringstream{config};
    auto calibrations = read_calibration_config(is);

    auto run = make_run(pool, tree, 7, c);
    run->set_exact_coalescent_correction(true);
    EXPECT_NO_THROW(run->set_calibrations(calibrations));
    EXPECT_NO_THROW(run->do_mcmc_steps(50));

    auto run2 = make_run(pool, tree, 7, c);
    run2->set_calibrations(calibrations);
    EXPECT_NO_THROW(run2->set_exact_coalescent_correction(true));
    EXPECT_NO_THROW(run2->do_mcmc_steps(50));

    auto run3 = make_run(pool, ref_kingman_tree(std::vector<double>(60, 0.0), *pop, g), 7, c);
    run3->set_calibrations(calibrations);
    run3->set_exact_coalescent_correction(true);
    run3->set_num_parts(2);
    EXPECT_THROW(run3->do_mcmc_steps(50), std::invalid_argument);
  }
}

// The refusal follows the configured number of parts.  An 8-tip tree is too small for any stencil to cut it, so every
// partition has one part; a refusal that looked at the cut partition would never fire here, and on larger trees it
// would depend on the random stencils, and hence on the standard library's distributions.
TEST(Exact_free_topology_test, several_configured_parts_are_refused_even_when_the_tree_cannot_be_cut) {
  auto pool = ctpl::thread_pool{2};
  auto g = std::mt19937_64{1};
  auto pop = std::make_shared<Const_pop_model>(k_n0);
  auto tree = ref_kingman_tree(std::vector<double>(8, 0.0), *pop, g);
  auto c = Chain_config{.pop = pop, .t_step = k_n0, .correct = false};

  {
    auto run = make_run(pool, tree, 7, c);
    run->set_exact_coalescent_correction(true);
    run->set_num_parts(2);
    EXPECT_THROW(run->do_mcmc_steps(50), std::invalid_argument);
  }
  {
    auto config = std::string{
        "version 1\n\ncalibration root\n  taxa all\n  age_units years_bp\n  age_reference_year 2020\n"
        "  distribution uniform\n  youngest 0.1\n  oldest 100\nend\n"};
    auto is = std::istringstream{config};
    auto run = make_run(pool, tree, 7, c);
    run->set_calibrations(read_calibration_config(is));
    run->set_exact_coalescent_correction(true);
    run->set_num_parts(2);
    EXPECT_THROW(run->do_mcmc_steps(50), std::invalid_argument);
  }
}

// ---------------------------------------------------------------------------------------------
// 2. Bookkeeping through topology changes and rolled-back batches
// ---------------------------------------------------------------------------------------------

TEST(Exact_free_topology_test, the_coalescent_term_stays_exact_through_topology_changes_and_rollbacks) {
  auto pool = ctpl::thread_pool{1};
  auto g = std::mt19937_64{3};
  for (auto type : {Type::k_staircase, Type::k_log_linear}) {
    auto c = Chain_config{.t_step = 2.0 * k_n0, .batch = 40, .tau = 4.0};
    c.pop = std::make_shared<Skygrid_pop_model>(
        staircase_knots(), std::vector<double>{std::log(400.0), std::log(2000.0), std::log(300.0),
                                                std::log(1500.0), std::log(800.0)}, type);
    auto tip_times = std::vector<double>{0.0, 0.0, 0.0, -30.0, -30.0, -200.0, -450.0, -450.0, -700.0, -900.0};
    auto run = make_run(pool, ref_kingman_tree(tip_times, *c.pop, g), 11, c);
    auto exact = [](const delphy::Run& r) {
      return calc_exact_coalescent_log_prior(coalescent_event_times_of(r.tree()), r.pop_model());
    };
    // At least 150 batches, and more (each one checked) until more than 5 topologies were visited
    auto topologies = std::map<std::string, int>{};
    for (auto i = 0; i < 150 || (std::ssize(topologies) <= 5 && i < 1500); ++i) {
      run->do_mcmc_steps(c.batch);
      ++topologies[topology_signature(run->tree())];
      ASSERT_NEAR(run->log_coalescent_prior(), exact(*run), 1e-8) << "batch " << i;

      // A Run rebuilt from the current state agrees on every derived quantity
      auto fresh_config = c;
      fresh_config.pop = std::make_shared<Skygrid_pop_model>(
          static_cast<const Skygrid_pop_model&>(run->pop_model()));
      auto fresh = make_run(pool, run->tree(), 5, fresh_config);
      fresh->set_hky_kappa(run->hky_kappa());
      fresh->set_hky_pi(run->hky_pi());
      ASSERT_NEAR(fresh->log_G(), run->log_G(), 1e-6 * std::max(1.0, std::abs(run->log_G())));
      ASSERT_NEAR(fresh->log_coalescent_prior(), run->log_coalescent_prior(), 1e-8);
      ASSERT_NEAR(fresh->log_other_priors(), run->log_other_priors(), 1e-8);
    }
    EXPECT_GT(std::ssize(topologies), 5) << "the topology hardly moved";
    EXPECT_GT(run->exact_coalescent_batches_accepted(), 0);
    EXPECT_LT(run->exact_coalescent_batches_accepted(), run->exact_coalescent_batches_proposed())
        << "no batch was rolled back, so the rollback path was not exercised";
  }
}

// ---------------------------------------------------------------------------------------------
// 3. Chains started from exact draws stay on the exact target: topology and node ages
// ---------------------------------------------------------------------------------------------

TEST(Exact_free_topology_test, four_tips_same_date_constant_population) {
  auto chains = estd::is_debug_enabled ? 300 : 3000;
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 2.0 * k_n0};
  auto tips = std::vector<double>(4, 0.0);
  auto exact = run_stationarity(chains, 40, tips, c, 101);
  print("4 tips, constant, corrected", exact);
  EXPECT_LT(exact.topology_chi2.first, chi2_gate(exact.topology_chi2.second));
  EXPECT_LT(std::abs(exact.z_root_age), 4.0);
  EXPECT_LT(std::abs(exact.z_first_age), 4.0);
  EXPECT_GT(exact.topology_changes, chains / 2);

  // The same grid without the correction is biased in the node ages, which shows the test has power
  if (not estd::is_debug_enabled) {
    c.correct = false;
    auto cells = run_stationarity(chains, 40, tips, c, 102);
    print("4 tips, constant, cell prior", cells);
    EXPECT_GT(std::max(std::abs(cells.z_root_age), std::abs(cells.z_first_age)), 6.0);
  }
}

TEST(Exact_free_topology_test, four_tips_different_dates_constant_population) {
  auto chains = estd::is_debug_enabled ? 300 : 3000;
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 1.5 * k_n0};
  auto exact = run_stationarity(chains, 40, {0.0, 0.0, -300.0, -800.0}, c, 103);
  print("4 tips at 3 dates, constant, corrected", exact);
  EXPECT_LT(exact.topology_chi2.first, chi2_gate(exact.topology_chi2.second));
  EXPECT_LT(std::abs(exact.z_root_age), 4.0);
  EXPECT_LT(std::abs(exact.z_first_age), 4.0);
}

TEST(Exact_free_topology_test, five_tips_skygrid_with_the_curve_sampled) {
  auto chains = estd::is_debug_enabled ? 200 : 2000;
  for (auto type : {Type::k_staircase, Type::k_log_linear}) {
    auto c = Chain_config{.t_step = 1.5 * k_n0, .tau = 2.0, .inv_nbar_alpha = 4.0, .inv_nbar_beta = 3.0 * k_n0};
    auto s = run_stationarity(chains, 40, {0.0, 0.0, 0.0, -250.0, -600.0}, c, 104, staircase_knots(), type);
    print(type == Type::k_staircase ? "5 tips, staircase Skygrid" : "5 tips, log-linear Skygrid", s);
    EXPECT_LT(s.topology_chi2.first, chi2_gate(s.topology_chi2.second));
    EXPECT_LT(std::abs(s.z_root_age), 4.0);
    EXPECT_LT(std::abs(s.z_first_age), 4.0);
  }
}

// ---------------------------------------------------------------------------------------------
// 4. Age calibrations whose targets follow the topology, with and without monophyly
// ---------------------------------------------------------------------------------------------
//
// The target is  Kingman(genealogy) x prod_c f_c(age of MRCA(A_c)) x prod_{c requires monophyly} 1{A_c is a clade}.
// Its exact draws come from rejection sampling of the forward Kingman simulation, with the calibration densities,
// MRCAs and clade checks written out again below (no data, so the likelihood is flat).

namespace {

enum class Ref_density { uniform, normal, lognormal };

// One calibration, as the reference sees it.  Ages are in years before 2020-01-01; `taxa` empty means the root.
struct Ref_calibration {
  std::string name = {};
  std::vector<std::string> taxa = {};
  bool require_monophyly = true;
  Ref_density density = Ref_density::uniform;
  double a = 0.0;  // uniform: youngest; normal: mean; lognormal: median
  double b = 0.0;  // uniform: oldest; normal: stddev; lognormal: sigma
  double youngest = -std::numeric_limits<double>::infinity();  // extra hard bounds (normal, lognormal)
  double oldest = +std::numeric_limits<double>::infinity();

  // Unnormalized log density and its maximum, for rejection sampling
  auto log_f(double age) const -> double {
    auto lo = density == Ref_density::uniform ? a : youngest;
    auto hi = density == Ref_density::uniform ? b : oldest;
    if (not (age >= lo && age <= hi)) { return -std::numeric_limits<double>::infinity(); }
    switch (density) {
      case Ref_density::uniform: return 0.0;
      case Ref_density::normal: return -0.5 * (age - a) * (age - a) / (b * b);
      case Ref_density::lognormal: {
        if (not (age > 0.0)) { return -std::numeric_limits<double>::infinity(); }
        auto y = std::log(age) - std::log(a);
        return -0.5 * y * y / (b * b) - std::log(age);
      }
    }
    return 0.0;
  }
  auto log_f_max() const -> double {
    return density == Ref_density::lognormal ? 0.5 * b * b - std::log(a) : 0.0;
  }

  auto stanza() const -> std::string {
    auto out = absl::StrCat("\ncalibration ", name, "\n  taxa ", taxa.empty() ? "all" : absl::StrJoin(taxa, " "), "\n");
    if (not require_monophyly) { absl::StrAppend(&out, "  monophyly not_required\n"); }
    absl::StrAppend(&out, "  age_units years_bp\n  age_reference_year 2020\n");
    switch (density) {
      case Ref_density::uniform:
        absl::StrAppend(&out, absl::StrFormat("  distribution uniform\n  youngest %.17g\n  oldest %.17g\n", a, b));
        break;
      case Ref_density::normal:
        absl::StrAppend(&out, absl::StrFormat("  distribution normal\n  mean %.17g\n  stddev %.17g\n", a, b));
        break;
      case Ref_density::lognormal:
        absl::StrAppend(&out, absl::StrFormat("  distribution lognormal\n  median %.17g\n  sigma %.17g\n", a, b));
        break;
    }
    if (density != Ref_density::uniform && std::isfinite(youngest)) {
      absl::StrAppend(&out, absl::StrFormat("  youngest %.17g\n", youngest));
    }
    if (density != Ref_density::uniform && std::isfinite(oldest)) {
      absl::StrAppend(&out, absl::StrFormat("  oldest %.17g\n", oldest));
    }
    return out + "end\n";
  }
};

auto parse_ref_calibrations(const std::vector<Ref_calibration>& cals) -> Calibration_set {
  auto text = std::string{"version 1\n"};
  for (const auto& c : cals) { text += c.stanza(); }
  auto is = std::istringstream{text};
  auto set = read_calibration_config(is);
  for (const auto& c : set.calibrations) { CHECK_EQ(c.reference_t, 0.0); }
  return set;
}

// The MRCA of `taxa` (the root if empty) and whether `taxa` is a clade, from the tip names below every node
auto ref_mrca(const Phylo_tree& tree, const std::vector<std::string>& taxa) -> std::pair<Node_index, bool> {
  if (taxa.empty()) { return {tree.root, true}; }
  auto best = k_no_node;
  auto best_size = std::numeric_limits<int>::max();
  std::function<std::pair<int, int>(Node_index)> visit = [&](Node_index node) -> std::pair<int, int> {
    auto marked = 0, all = 0;
    if (tree.at(node).is_tip()) {
      all = 1;
      marked = std::ranges::count(taxa, tree.at(node).name) > 0 ? 1 : 0;
    } else {
      for (auto child : tree.at(node).children) {
        auto [m, a] = visit(child);
        marked += m; all += a;
      }
    }
    if (marked == std::ssize(taxa) && all < best_size) { best = node; best_size = all; }
    return {marked, all};
  };
  visit(tree.root);
  return {best, best_size == std::ssize(taxa)};
}

// log of the calibration factor of the target, up to a constant (-infinity on zero density)
auto ref_log_weight(const Phylo_tree& tree, const std::vector<Ref_calibration>& cals) -> double {
  auto result = 0.0;
  for (const auto& c : cals) {
    auto [mrca, clade] = ref_mrca(tree, c.taxa);
    if (c.require_monophyly && not clade) { return -std::numeric_limits<double>::infinity(); }
    result += c.log_f(-tree.at(mrca).t / 365.0) - c.log_f_max();
  }
  return result;
}

// An exact draw of the genealogy, and of the Skygrid curve too if `skygrid_x` is given (the curve from its prior,
// as in ref_skygrid_draw, redrawn on every attempt, so that accepted pairs follow the joint calibrated target)
auto ref_calibrated_draw(const std::vector<double>& tip_times, const Chain_config& c,
                         const std::vector<Ref_calibration>& cals, std::mt19937_64& g,
                         const std::vector<double>& skygrid_x = {}, Type type = Type::k_staircase)
    -> std::pair<Phylo_tree, std::shared_ptr<Pop_model>> {
  // With every sample at one time, the order of the coalescences is independent of their times, so the sets that
  // must be clades can be checked on the merge order alone, before any time is drawn or any tree built.  The
  // accepted draws have the same distribution; it only spares the trees that the monophyly test would reject.
  auto num_tips = std::ssize(tip_times);
  auto same_time = num_tips <= 64 && std::ranges::all_of(tip_times, [&](double t) { return t == tip_times[0]; });
  auto clade_masks = std::vector<uint64_t>{};
  for (const auto& cal : cals) {
    if (not cal.require_monophyly || std::ssize(cal.taxa) < 2) { continue; }   // empty: the root, always a clade
    auto mask = uint64_t{0};
    for (const auto& name : cal.taxa) { mask |= uint64_t{1} << std::stoi(name.substr(1)); }
    clade_masks.push_back(mask);
  }
  auto topology_first = same_time && skygrid_x.empty() && not clade_masks.empty();
  auto merges = std::vector<std::pair<Node_index, Node_index>>{};
  auto draw_merges = [&]() {
    auto active = std::vector<std::pair<Node_index, uint64_t>>{};
    for (auto i = 0; i != num_tips; ++i) { active.emplace_back(i, uint64_t{1} << i); }
    auto formed = std::vector<uint64_t>{};
    merges.clear();
    for (auto next = static_cast<Node_index>(num_tips); std::ssize(active) > 1; ++next) {
      auto i = g() % active.size(); auto x = active[i]; active[i] = active.back(); active.pop_back();
      auto j = g() % active.size(); auto y = active[j]; active[j] = active.back(); active.pop_back();
      merges.emplace_back(x.first, y.first);
      formed.push_back(x.second | y.second);
      active.emplace_back(next, x.second | y.second);
    }
    return std::ranges::all_of(clade_masks, [&](uint64_t m) { return std::ranges::find(formed, m) != formed.end(); });
  };
  for (auto attempt = 0; attempt != 10'000'000; ++attempt) {
    if (topology_first && not draw_merges()) { continue; }
    auto pop = skygrid_x.empty() ? c.pop : ref_skygrid_draw(skygrid_x, type, c, g);
    auto tree = ref_kingman_tree(tip_times, *pop, g, topology_first ? &merges : nullptr);
    if (std::log(std::uniform_real_distribution<double>{0.0, 1.0}(g)) < ref_log_weight(tree, cals)) {
      return {std::move(tree), pop};
    }
  }
  CHECK(false) << "the calibrated target has almost no mass under the Kingman prior";
  return {};
}

struct Calibrated_stationarity {
  Stationarity base;
  std::vector<double> z_calibrated_age;   // one per calibration: age of the MRCA of its set
  std::vector<int64_t> not_a_clade;       // per calibration: states after a batch in which its set is not a clade
  int64_t states = 0;
};

// As run_stationarity, with every state after every batch checked against the reference: the calibration term of
// the Run equals the production densities at the independently found MRCAs, every set that requires monophyly is a
// clade, and the state has nonzero reference density.
auto run_calibrated_stationarity(int chains, int iterations, const std::vector<double>& tip_times, Chain_config c,
                                 const std::vector<Ref_calibration>& cals, uint64_t seed,
                                 const std::vector<double>& skygrid_x = {}, Type type = Type::k_staircase,
                                 const std::vector<Ref_calibration>* chain_cals = nullptr)
    -> Calibrated_stationarity {
  // `chain_cals`, if given, is what the chains run with (same sample sets, in the same order); for the controls
  const auto& run_cals = chain_cals != nullptr ? *chain_cals : cals;
  c.calibrations = parse_ref_calibrations(run_cals);
  auto pool = ctpl::thread_pool{1};
  auto g = std::mt19937_64{seed};
  auto ref_topologies = std::map<std::string, int>{}, mcmc_topologies = std::map<std::string, int>{};
  auto ref_root = std::vector<double>{}, mcmc_root = std::vector<double>{};
  auto ref_first = std::vector<double>{}, mcmc_first = std::vector<double>{};
  auto num_cals = std::ssize(cals);
  auto ref_age = std::vector<std::vector<double>>(num_cals), mcmc_age = std::vector<std::vector<double>>(num_cals);
  auto result = Calibrated_stationarity{};
  result.not_a_clade.assign(num_cals, 0);
  auto changes = int64_t{0}, proposed = int64_t{0}, accepted = int64_t{0};
  auto record = [&](const Phylo_tree& tree, std::map<std::string, int>& topologies, std::vector<double>& root,
                    std::vector<double>& first, std::vector<std::vector<double>>& age) {
    auto s = summarize(tree);
    ++topologies[s.topology];
    root.push_back(s.root_age);
    first.push_back(s.first_age);
    for (auto i = 0; i != num_cals; ++i) { age[i].push_back(-tree.at(ref_mrca(tree, cals[i].taxa).first).t); }
  };
  for (auto chain = 0; chain != chains; ++chain) {
    record(ref_calibrated_draw(tip_times, c, cals, g, skygrid_x, type).first, ref_topologies, ref_root, ref_first,
           ref_age);

    auto config = c;
    auto [start, pop] = ref_calibrated_draw(tip_times, c, cals, g, skygrid_x, type);
    config.pop = pop;
    auto run = make_run(pool, start, static_cast<uint32_t>(g()), config);
    auto last = topology_signature(run->tree());
    for (auto it = 0; it != iterations; ++it) {
      run->do_mcmc_steps(c.batch);
      const auto& tree = run->tree();
      auto now = topology_signature(tree);
      if (now != last) { ++changes; last = now; }

      auto expected = 0.0;
      for (auto i = 0; i != num_cals; ++i) {
        auto [mrca, clade] = ref_mrca(tree, run_cals[i].taxa);
        if (run_cals[i].require_monophyly) {
          CHECK(clade) << "calibration " << run_cals[i].name << " left its clade in " << now;
        }
        if (not clade) { ++result.not_a_clade[i]; }
        expected += c.calibrations.calibrations[i].log_density_at(tree.at(mrca).t);
      }
      ++result.states;
      CHECK(std::isfinite(ref_log_weight(tree, run_cals))) << "a state of zero density in " << now;
      CHECK(std::abs(run->log_calibration_prior() - expected) < 1e-8)
          << run->log_calibration_prior() << " != " << expected << " in " << now;
    }
    record(run->tree(), mcmc_topologies, mcmc_root, mcmc_first, mcmc_age);
    proposed += run->exact_coalescent_batches_proposed();
    accepted += run->exact_coalescent_batches_accepted();
  }
  result.base = {two_sample_chi2(mcmc_topologies, ref_topologies), z_of_means(mcmc_root, ref_root),
                 z_of_means(mcmc_first, ref_first), changes,
                 proposed > 0 ? static_cast<double>(accepted) / proposed : 1.0};
  for (auto i = 0; i != num_cals; ++i) { result.z_calibrated_age.push_back(z_of_means(mcmc_age[i], ref_age[i])); }
  return result;
}

auto print(const std::string& label, const Calibrated_stationarity& s) -> void {
  print(label, s.base);
  auto zs = std::vector<std::string>{};
  for (auto z : s.z_calibrated_age) { zs.push_back(absl::StrFormat("%+.2f", z)); }
  std::cerr << absl::StreamFormat("EXACT-FREE %s: z(calibrated MRCA ages) %s, states where the set is not a clade %s "
                                  "of %d\n", label, absl::StrJoin(zs, " "), absl::StrJoin(s.not_a_clade, " "), s.states);
}

auto expect_stationary(const Calibrated_stationarity& s) -> void {
  EXPECT_LT(s.base.topology_chi2.first, chi2_gate(s.base.topology_chi2.second));
  EXPECT_LT(std::abs(s.base.z_root_age), 4.0);
  EXPECT_LT(std::abs(s.base.z_first_age), 4.0);
  for (auto z : s.z_calibrated_age) { EXPECT_LT(std::abs(z), 4.0); }
}

auto calibrated_chains() -> int { return estd::is_debug_enabled ? 300 : 3000; }

}  // namespace

TEST(Exact_free_topology_calibration_test, the_monophyly_key_is_parsed_written_and_bound) {
  auto cal = Ref_calibration{.name = "pair", .taxa = {"S0", "S2"}, .require_monophyly = false,
                             .density = Ref_density::uniform, .a = 0.1, .b = 20.0};
  auto set = parse_ref_calibrations({cal});
  ASSERT_EQ(set.size(), 1);
  EXPECT_FALSE(set.calibrations[0].require_monophyly);
  auto text = calibration_config_to_string(set);
  EXPECT_NE(text.find("monophyly not_required"), std::string::npos);
  auto is = std::istringstream{text};
  EXPECT_FALSE(read_calibration_config(is).calibrations[0].require_monophyly);

  // The default is unchanged and is not written, so existing canonical texts stay identical
  cal.require_monophyly = true;
  auto required = parse_ref_calibrations({cal});
  EXPECT_TRUE(required.calibrations[0].require_monophyly);
  EXPECT_EQ(calibration_config_to_string(required).find("monophyly"), std::string::npos);

  auto bad = [](const std::string& body) {
    auto is = std::istringstream{"version 1\n\ncalibration c\n" + body +
                                 "  age_units years_bp\n  age_reference_year 2020\n  distribution uniform\n"
                                 "  youngest 0.1\n  oldest 2\nend\n"};
    EXPECT_THROW(read_calibration_config(is), Calibration_error) << body;
  };
  bad("  taxa S0 S1\n  monophyly maybe\n");
  bad("  taxa all\n  monophyly not_required\n");
  bad("  taxa S0 S1\n  monophyly required\n  monophyly not_required\n");

  // ((S0,S1),(S2,S3)): {S0,S2} is not a clade; its MRCA is the root
  auto tree = Phylo_tree{7};
  tree.ref_sequence = Real_sequence(1, Real_seq_letter::A);
  for (auto i = 0; i != 4; ++i) { tree.at(i).name = absl::StrCat("S", i); tree.at(i).t = tree.at(i).t_min = tree.at(i).t_max = 0.0; }
  auto join = [&](Node_index p, Node_index l, Node_index r, double t) {
    tree.at(p).children = {l, r}; tree.at(p).t = t; tree.at(l).parent = p; tree.at(r).parent = p;
  };
  join(4, 0, 1, -300.0); join(5, 2, 3, -400.0); join(6, 4, 5, -1000.0);
  tree.root = 6;
  tree.at(6).parent = k_no_node;
  EXPECT_EQ(bind_calibrations(set, tree), std::vector<Node_index>{6});
  EXPECT_THROW(bind_calibrations(required, tree), Calibration_error);

  // Two age-only sets may share their MRCA; two sets that require monophyly may not
  auto other = cal;
  other.name = "other"; other.taxa = {"S1", "S3"}; other.require_monophyly = false;
  cal.require_monophyly = false;
  EXPECT_EQ(bind_calibrations(parse_ref_calibrations({cal, other}), tree), (std::vector<Node_index>{6, 6}));
  auto root = Ref_calibration{.name = "root", .density = Ref_density::uniform, .a = 0.1, .b = 20.0};
  auto root2 = root;
  root2.name = "root2"; root2.taxa = {"S0", "S1", "S2", "S3"};
  EXPECT_THROW(bind_calibrations(parse_ref_calibrations({root, root2}), tree), Calibration_error);
}

TEST(Exact_free_topology_calibration_test, conflicting_and_out_of_support_calibrations_are_refused) {
  auto pool = ctpl::thread_pool{1};
  auto g = std::mt19937_64{41};
  auto pop = std::make_shared<Const_pop_model>(k_n0);
  auto c = Chain_config{.pop = pop, .t_step = 2.0 * k_n0};
  auto run = make_run(pool, ref_kingman_tree(std::vector<double>(4, 0.0), *pop, g), 3, c);

  // Nested sets whose supports cannot be ordered (the parent must be older than its child)
  auto inner = Ref_calibration{.name = "inner", .taxa = {"S0", "S1"}, .density = Ref_density::uniform,
                               .a = 5.0, .b = 9.0};
  auto outer = Ref_calibration{.name = "outer", .taxa = {"S0", "S1", "S2"}, .density = Ref_density::uniform,
                               .a = 0.1, .b = 4.0};
  EXPECT_ANY_THROW(run->set_calibrations(parse_ref_calibrations({inner, outer})));

  // A starting tree outside a hard bound is refused, not rescaled
  auto root = Ref_calibration{.name = "root", .density = Ref_density::uniform, .a = 500.0, .b = 900.0};
  EXPECT_ANY_THROW(run->set_calibrations(parse_ref_calibrations({root})));
  EXPECT_TRUE(run->calibrations().empty());
}

TEST(Exact_free_topology_calibration_test, four_tips_root_and_clade_calibrations) {
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 2.0 * k_n0};
  auto cals = std::vector<Ref_calibration>{
    {.name = "root", .density = Ref_density::uniform, .a = 2.0, .b = 7.0},
    {.name = "pair", .taxa = {"S0", "S1"}, .density = Ref_density::normal, .a = 1.0, .b = 0.6, .youngest = 0.05}};
  auto s = run_calibrated_stationarity(calibrated_chains(), 40, std::vector<double>(4, 0.0), c, cals, 201);
  print("4 tips, root + clade", s);
  expect_stationary(s);
  // The clade constraint leaves 3 rooted topologies, so fewer changes than in the unconstrained tests
  EXPECT_GT(s.base.topology_changes, calibrated_chains() / 10);
  EXPECT_LT(s.base.batch_acceptance, 1.0);

  // Control: chains that keep the clade constraint but drop the age prior on the pair are detected
  if (not estd::is_debug_enabled) {
    auto dropped = cals;
    dropped[1].density = Ref_density::uniform;
    dropped[1].a = 0.0;
    dropped[1].b = 1e3;
    auto control = run_calibrated_stationarity(calibrated_chains(), 40, std::vector<double>(4, 0.0), c, cals, 206, {},
                                               Type::k_staircase, &dropped);
    print("4 tips, root + clade, chains without the pair's age prior", control);
    auto worst = std::max({std::abs(control.base.z_root_age), std::abs(control.base.z_first_age),
                           std::abs(control.z_calibrated_age[0]), std::abs(control.z_calibrated_age[1])});
    EXPECT_GT(worst, 6.0);
  }
}

TEST(Exact_free_topology_calibration_test, four_tips_mrca_ages_without_monophyly) {
  // Two crossing age-only sets.  In some topologies they share their MRCA, which then carries both densities.
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 2.0 * k_n0};
  auto cals = std::vector<Ref_calibration>{
    {.name = "a", .taxa = {"S0", "S1"}, .require_monophyly = false, .density = Ref_density::uniform,
     .a = 0.1, .b = 5.0},
    {.name = "b", .taxa = {"S0", "S2"}, .require_monophyly = false, .density = Ref_density::lognormal,
     .a = 3.0, .b = 0.5, .youngest = 1.0}};
  auto s = run_calibrated_stationarity(calibrated_chains(), 40, {0.0, 0.0, -200.0, -500.0}, c, cals, 202);
  print("4 tips, MRCA ages without monophyly", s);
  expect_stationary(s);
  for (auto i = 0; i != 2; ++i) {  // each set's MRCA identity really changes: sometimes a clade, sometimes not
    EXPECT_GT(s.not_a_clade[i], s.states / 50) << cals[i].name;
    EXPECT_LT(s.not_a_clade[i], s.states - s.states / 50) << cals[i].name;
  }
}

TEST(Exact_free_topology_calibration_test, five_tips_disjoint_and_nested_calibrations) {
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 1.5 * k_n0};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, -250.0, -600.0};
  {
    auto cals = std::vector<Ref_calibration>{
      {.name = "left", .taxa = {"S0", "S1"}, .density = Ref_density::uniform, .a = 0.1, .b = 2.5},
      {.name = "right", .taxa = {"S2", "S3"}, .density = Ref_density::normal, .a = 2.0, .b = 0.7, .youngest = 0.7}};
    auto s = run_calibrated_stationarity(calibrated_chains(), 40, tips, c, cals, 203);
    print("5 tips, disjoint clades", s);
    expect_stationary(s);
  }
  {
    auto cals = std::vector<Ref_calibration>{
      {.name = "inner", .taxa = {"S0", "S1"}, .density = Ref_density::uniform, .a = 0.05, .b = 3.0},
      {.name = "outer", .taxa = {"S0", "S1", "S2"}, .density = Ref_density::lognormal, .a = 2.5, .b = 0.5},
      {.name = "loose", .taxa = {"S2", "S4"}, .require_monophyly = false, .density = Ref_density::normal,
       .a = 4.0, .b = 1.0},
      {.name = "root", .density = Ref_density::uniform, .a = 2.5, .b = 12.0}};
    auto s = run_calibrated_stationarity(calibrated_chains(), 40, tips, c, cals, 204);
    print("5 tips, nested clades + age-only set + root", s);
    expect_stationary(s);
  }
}

TEST(Exact_free_topology_calibration_test, five_tips_skygrid_curve_sampled_with_calibrations) {
  auto c = Chain_config{.t_step = 1.5 * k_n0, .tau = 2.0, .inv_nbar_alpha = 4.0, .inv_nbar_beta = 3.0 * k_n0};
  auto chains = estd::is_debug_enabled ? 200 : 2000;
  auto cals = std::vector<Ref_calibration>{
    {.name = "pair", .taxa = {"S0", "S1"}, .density = Ref_density::normal, .a = 0.8, .b = 0.5, .youngest = 0.02},
    {.name = "root", .density = Ref_density::lognormal, .a = 4.0, .b = 0.5}};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, -250.0, -600.0};
  for (auto type : {Type::k_staircase, Type::k_log_linear}) {
    auto s = run_calibrated_stationarity(chains, 40, tips, c, cals, 205, staircase_knots(), type);
    print(type == Type::k_staircase ? "5 tips, staircase Skygrid, calibrations"
                                    : "5 tips, log-linear Skygrid, calibrations", s);
    expect_stationary(s);
  }
}

TEST(Exact_free_topology_calibration_test, bookkeeping_through_rollbacks_and_a_checkpoint) {
  auto pool = ctpl::thread_pool{1};
  auto g = std::mt19937_64{43};
  auto c = Chain_config{.t_step = 2.0 * k_n0, .batch = 40, .tau = 4.0};
  c.pop = std::make_shared<Skygrid_pop_model>(
      staircase_knots(), std::vector<double>{std::log(400.0), std::log(2000.0), std::log(300.0),
                                              std::log(1500.0), std::log(800.0)}, Type::k_log_linear);
  auto tip_times = std::vector<double>{0.0, 0.0, 0.0, -30.0, -30.0, -200.0, -450.0, -450.0, -700.0, -900.0};
  auto cals = std::vector<Ref_calibration>{
    {.name = "clade", .taxa = {"S0", "S1", "S2"}, .density = Ref_density::normal, .a = 1.5, .b = 1.0,
     .youngest = 0.01},
    {.name = "loose", .taxa = {"S3", "S8"}, .require_monophyly = false, .density = Ref_density::lognormal,
     .a = 4.0, .b = 0.6},
    {.name = "root", .density = Ref_density::uniform, .a = 2.6, .b = 40.0}};
  c.calibrations = parse_ref_calibrations(cals);
  auto run = make_run(pool, ref_calibrated_draw(tip_times, c, cals, g).first, 13, c);
  auto exact_coal = [](const delphy::Run& r) {
    return calc_exact_coalescent_log_prior(coalescent_event_times_of(r.tree()), r.pop_model());
  };
  auto check = [&](const delphy::Run& r, int i) {
    auto expected = 0.0;
    for (auto k = 0; k != std::ssize(cals); ++k) {
      auto [mrca, clade] = ref_mrca(r.tree(), cals[k].taxa);
      ASSERT_TRUE(clade || not cals[k].require_monophyly) << "batch " << i;
      expected += c.calibrations.calibrations[k].log_density_at(r.tree().at(mrca).t);
    }
    ASSERT_NEAR(r.log_calibration_prior(), expected, 1e-8) << "batch " << i;
    ASSERT_NEAR(r.log_coalescent_prior(), exact_coal(r), 1e-8) << "batch " << i;
  };
  // At least 150 batches, and more (each one checked) until the chain has visited more than 5
  // topologies: how soon that happens depends on the random stream, which differs between standard
  // libraries.
  auto topologies = std::map<std::string, int>{};
  auto num_batches = 0;
  for (; num_batches < 150 || (std::ssize(topologies) <= 5 && num_batches < 1500); ++num_batches) {
    run->do_mcmc_steps(c.batch);
    ++topologies[topology_signature(run->tree())];
    check(*run, num_batches);
  }
  EXPECT_GT(std::ssize(topologies), 5) << "the topology hardly moved";
  EXPECT_LT(run->exact_coalescent_batches_accepted(), run->exact_coalescent_batches_proposed())
      << "no batch was rolled back, so the rollback path was not exercised";

  // A checkpoint carries the calibrations (with the monophyly setting), the free topology and the correction
  auto api_tree = phylo_tree_to_api_tree(run->tree());
  auto api_tree_info = phylo_tree_to_api_tree_info(run->tree());
  auto api_params = run_to_api_params(*run);
  auto restored = std::make_unique<delphy::Run>(
      pool, std::mt19937{17}, 17, api_tree_and_tree_info_to_phylo_tree(api_tree.data(), api_tree_info.data()));
  apply_api_params_to_run(api_params.data(), *restored);
  restored->set_num_parts(1);
  ASSERT_TRUE(restored->exact_coalescent_correction());
  ASSERT_TRUE(restored->topology_moves_enabled());
  ASSERT_EQ(restored->calibrations().size(), std::ssize(cals));
  EXPECT_FALSE(restored->calibrations().calibrations[1].require_monophyly);
  // Same tolerance as the other checkpoint tests: the saved state is rounded at the 1e-9 relative level
  EXPECT_NEAR(restored->log_calibration_prior(), run->log_calibration_prior(),
              1e-6 * std::max(1.0, std::abs(run->log_calibration_prior())));
  EXPECT_NEAR(restored->log_coalescent_prior(), run->log_coalescent_prior(),
              1e-6 * std::max(1.0, std::abs(run->log_coalescent_prior())));
  for (auto i = 0; i != 50; ++i) {
    restored->do_mcmc_steps(c.batch);
    check(*restored, num_batches + i);
  }
}

// ---------------------------------------------------------------------------------------------
// 5. Threshold partitioning: several parts with a free topology
// ---------------------------------------------------------------------------------------------

namespace {

// Builds a tree from a nested list of tip indices written as a Newick-like string of digits, e.g. "((0,1),2)".
// All tips at time 0, inner nodes 1 day older than their oldest child.
auto shape_tree(const std::string& shape, int num_tips) -> Phylo_tree {
  auto tree = Phylo_tree{2 * num_tips - 1};
  tree.ref_sequence = Real_sequence(1, Real_seq_letter::A);
  for (auto i = 0; i != num_tips; ++i) {
    tree.at(i).t = tree.at(i).t_min = tree.at(i).t_max = 0.0;
    tree.at(i).name = "S" + std::to_string(i);
  }
  auto next = static_cast<Node_index>(num_tips);
  auto pos = std::size_t{0};
  std::function<Node_index()> parse = [&]() -> Node_index {
    if (shape[pos] == '(') {
      ++pos;
      auto a = parse();
      ++pos;  // ','
      auto b = parse();
      ++pos;  // ')'
      auto node = next++;
      tree.at(node).children = {a, b};
      tree.at(a).parent = node;
      tree.at(b).parent = node;
      tree.at(node).t = std::min(tree.at(a).t, tree.at(b).t) - 1.0;
      tree.at(node).t_min = -std::numeric_limits<float>::max();
      tree.at(node).t_max = +std::numeric_limits<float>::max();
      return node;
    }
    auto end = shape.find_first_of(",)", pos);
    auto tip = std::stoi(shape.substr(pos, end - pos));
    pos = end;
    return tip;
  };
  tree.root = parse();
  tree.at(tree.root).parent = k_no_node;
  return tree;
}

// The tip sets of the cut points, as sorted name lists joined by '+'
auto cut_clades(const Phylo_tree& tree, int max_cut_tips, int min_cut_tips) -> std::vector<std::string> {
  auto result = std::vector<std::string>{};
  for (const auto& info : threshold_partition_stencil(tree, max_cut_tips, min_cut_tips)) {
    auto names = std::vector<std::string>{};
    auto stack = std::vector<Node_index>{info.cut_point};
    while (not stack.empty()) {
      auto node = stack.back();
      stack.pop_back();
      if (tree.at(node).is_tip()) { names.push_back(tree.at(node).name); }
      for (auto child : tree.at(node).children) { stack.push_back(child); }
    }
    std::ranges::sort(names);
    result.push_back(absl::StrJoin(names, "+"));
  }
  std::ranges::sort(result);
  return result;
}

// Summaries of a larger genealogy whose full topology has too many values for a two-sample test
struct Shape_summary {
  std::string root_split;  // tips below the smaller child of the root
  std::string cherries;    // number of cherries
  std::string clade_01;    // whether S0 and S1 form a cherry
  double root_age;
  double first_age;
  double length;           // total branch length
};

auto summarize_shape(const Phylo_tree& tree) -> Shape_summary {
  auto tips = calc_clade_tip_counts(tree);
  auto t_ref = -std::numeric_limits<double>::max();
  auto first = std::numeric_limits<double>::max();
  auto length = 0.0;
  auto cherries = 0;
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) { t_ref = std::max(t_ref, tree.at(node).t); }
  }
  for (const auto& node : index_order_traversal(tree)) {
    if (node != tree.root) { length += tree.at(node).t - tree.at_parent_of(node).t; }
    if (tree.at(node).is_inner_node()) {
      first = std::min(first, t_ref - tree.at(node).t);
      if (tips[node] == 2) { ++cherries; }
    }
  }
  auto small = std::min(tips[tree.at_root().left_child()], tips[tree.at_root().right_child()]);
  auto pair = tree.at(0).parent == tree.at(1).parent;
  return {std::to_string(small), std::to_string(cherries), pair ? "yes" : "no",
          t_ref - tree.at_root().t, first, length};
}

struct Shape_stationarity {
  std::pair<double, int> root_split_chi2;
  std::pair<double, int> cherries_chi2;
  std::pair<double, int> clade_01_chi2;
  double z_root_age;
  double z_first_age;
  double z_length;
  int64_t topology_changes;
  double batch_acceptance;
  double mean_parts;
  int64_t blocked_by_partition;
};

// As `run_stationarity`, for summaries that stay testable with many tips, on a pool of `threads` threads
auto run_shape_stationarity(int chains, int iterations, const std::vector<double>& tip_times, const Chain_config& c,
                            uint64_t seed, int threads, const std::vector<double>& skygrid_x = {},
                            Type type = Type::k_staircase)
    -> Shape_stationarity {
  auto pool = ctpl::thread_pool{threads};
  auto g = std::mt19937_64{seed};
  auto ref_split = std::map<std::string, int>{}, mcmc_split = std::map<std::string, int>{};
  auto ref_cherries = std::map<std::string, int>{}, mcmc_cherries = std::map<std::string, int>{};
  auto ref_pair = std::map<std::string, int>{}, mcmc_pair = std::map<std::string, int>{};
  auto ref_root = std::vector<double>{}, mcmc_root = std::vector<double>{};
  auto ref_first = std::vector<double>{}, mcmc_first = std::vector<double>{};
  auto ref_length = std::vector<double>{}, mcmc_length = std::vector<double>{};
  auto changes = int64_t{0};
  auto proposed = int64_t{0}, accepted = int64_t{0};
  auto drawn = int64_t{0}, parts = int64_t{0}, blocked = int64_t{0};
  for (auto i = 0; i != chains; ++i) {
    auto config = c;
    if (not skygrid_x.empty()) { config.pop = ref_skygrid_draw(skygrid_x, type, c, g); }
    auto ref = summarize_shape(ref_kingman_tree(tip_times, *config.pop, g));
    ++ref_split[ref.root_split];
    ++ref_cherries[ref.cherries];
    ++ref_pair[ref.clade_01];
    ref_root.push_back(ref.root_age);
    ref_first.push_back(ref.first_age);
    ref_length.push_back(ref.length);

    if (not skygrid_x.empty()) { config.pop = ref_skygrid_draw(skygrid_x, type, c, g); }
    auto run = make_run(pool, ref_kingman_tree(tip_times, *config.pop, g), static_cast<uint32_t>(g()), config);
    auto last = topology_signature(run->tree());
    for (auto it = 0; it != iterations; ++it) {
      run->do_mcmc_steps(c.batch);
      auto now = topology_signature(run->tree());
      if (now != last) { ++changes; last = now; }
    }
    auto end = summarize_shape(run->tree());
    ++mcmc_split[end.root_split];
    ++mcmc_cherries[end.cherries];
    ++mcmc_pair[end.clade_01];
    mcmc_root.push_back(end.root_age);
    mcmc_first.push_back(end.first_age);
    mcmc_length.push_back(end.length);
    proposed += run->exact_coalescent_batches_proposed();
    accepted += run->exact_coalescent_batches_accepted();
    drawn += run->threshold_partitions_drawn();
    parts += run->threshold_partition_parts_drawn();
    for (const auto& counts : run->move_counts()) { blocked += counts.blocked_by_partition; }
  }
  return {two_sample_chi2(mcmc_split, ref_split), two_sample_chi2(mcmc_cherries, ref_cherries),
          two_sample_chi2(mcmc_pair, ref_pair), z_of_means(mcmc_root, ref_root), z_of_means(mcmc_first, ref_first),
          z_of_means(mcmc_length, ref_length), changes,
          proposed > 0 ? static_cast<double>(accepted) / proposed : 1.0,
          drawn > 0 ? static_cast<double>(parts) / drawn : 1.0, blocked};
}

auto print(const std::string& label, const Shape_stationarity& s) -> void {
  std::cerr << absl::StreamFormat(
      "EXACT-THRESHOLD %s: chi2 root split %.1f/%d, cherries %.1f/%d, S0S1 cherry %.1f/%d; z(root age) %+.2f, "
      "z(first age) %+.2f, z(length) %+.2f; %d topology changes, batch acceptance %.3f, mean parts %.2f, "
      "%d proposals blocked by the partition\n",
      label, s.root_split_chi2.first, s.root_split_chi2.second, s.cherries_chi2.first, s.cherries_chi2.second,
      s.clade_01_chi2.first, s.clade_01_chi2.second, s.z_root_age, s.z_first_age, s.z_length, s.topology_changes,
      s.batch_acceptance, s.mean_parts, s.blocked_by_partition);
}

auto expect_stationary(const Shape_stationarity& s) -> void {
  // A summary that one value takes in every state (S0S1 a cherry when a calibration requires it) has no test
  for (const auto& [chi2, df] : {s.root_split_chi2, s.cherries_chi2, s.clade_01_chi2}) {
    if (df > 0) { EXPECT_LT(chi2, chi2_gate(df)); }
  }
  EXPECT_LT(std::abs(s.z_root_age), 4.0);
  EXPECT_LT(std::abs(s.z_first_age), 4.0);
  EXPECT_LT(std::abs(s.z_length), 4.0);
}

}  // namespace

TEST(Exact_threshold_partition_test, the_cut_points_are_the_maximal_clades_in_the_window) {
  auto balanced = shape_tree("(((0,1),(2,3)),((4,5),(6,7)))", 8);
  EXPECT_EQ(cut_clades(balanced, 2, 2), (std::vector<std::string>{"S0+S1", "S2+S3", "S4+S5", "S6+S7"}));
  EXPECT_EQ(cut_clades(balanced, 3, 2), (std::vector<std::string>{"S0+S1", "S2+S3", "S4+S5", "S6+S7"}));
  EXPECT_EQ(cut_clades(balanced, 4, 2), (std::vector<std::string>{"S0+S1+S2+S3", "S4+S5+S6+S7"}));
  EXPECT_EQ(cut_clades(balanced, 4, 3), (std::vector<std::string>{"S0+S1+S2+S3", "S4+S5+S6+S7"}));
  EXPECT_TRUE(cut_clades(balanced, 4, 5).empty());   // empty window
  EXPECT_TRUE(cut_clades(balanced, 8, 2).empty());   // no parent has more than 8 tips

  // A caterpillar has one cut point at most, and small clades hanging off the spine stay in the root part
  auto caterpillar = shape_tree("(((((0,1),2),3),4),5)", 6);
  EXPECT_EQ(cut_clades(caterpillar, 2, 2), (std::vector<std::string>{"S0+S1"}));
  EXPECT_EQ(cut_clades(caterpillar, 4, 2), (std::vector<std::string>{"S0+S1+S2+S3"}));
  EXPECT_TRUE(cut_clades(caterpillar, 4, 5).empty());

  // Mixed: the 3-tip clade is a cut point at m = 3; at m = 2 its cherry is, and the sibling tip is not (too small)
  auto mixed = shape_tree("(((0,1),2),((3,4),(5,(6,7))))", 8);
  EXPECT_EQ(cut_clades(mixed, 3, 2), (std::vector<std::string>{"S0+S1+S2", "S3+S4", "S5+S6+S7"}));
  EXPECT_EQ(cut_clades(mixed, 2, 2), (std::vector<std::string>{"S0+S1", "S3+S4", "S6+S7"}));
  EXPECT_EQ(cut_clades(mixed, 5, 3), (std::vector<std::string>{"S0+S1+S2", "S3+S4+S5+S6+S7"}));

  // The parts of the partition: no cut point lies below another, and the root part holds everything else
  auto partition = partition_tree(mixed, threshold_partition_stencil(mixed, 3, 2));
  ASSERT_EQ(std::ssize(partition.parts()), 4);
  auto total_inner = 0;
  for (const auto& part : partition.parts()) {
    for (auto node : index_order_traversal(part)) {
      if (part.at(node).is_inner_node()) { ++total_inner; }
    }
  }
  EXPECT_EQ(total_inner, 7);  // every inner node belongs to exactly one part
}

TEST(Exact_threshold_partition_test, free_topologies_on_several_parts_are_accepted_and_keep_their_partition) {
  auto pool = ctpl::thread_pool{3};
  auto g = std::mt19937_64{21};
  auto pop = std::make_shared<Const_pop_model>(k_n0);
  auto tree = ref_kingman_tree(std::vector<double>(40, 0.0), *pop, g);
  auto c = Chain_config{.pop = pop, .t_step = k_n0, .parts = 3, .batch = 60, .threshold = true};

  {  // accepted in either order; `reassemble` checks after every batch that the partition is the one drawn
    auto run = make_run(pool, tree, 7, c);
    EXPECT_TRUE(run->exact_coalescent_correction());
    // Include enough batches to exercise rejections even with sparse mutations.
    EXPECT_NO_THROW(run->do_mcmc_steps(60 * 200));
    EXPECT_GT(run->threshold_partitions_drawn(), 30);
    EXPECT_GT(run->threshold_partition_parts_drawn(), 2 * run->threshold_partitions_drawn());
    auto blocked = int64_t{0};
    for (const auto& counts : run->move_counts()) { blocked += counts.blocked_by_partition; }
    EXPECT_GT(blocked, 0) << "the root-part constraint was never exercised";

    auto fixed = c;
    fixed.topology = false;
    auto run2 = make_run(pool, tree, 7, fixed);
    EXPECT_NO_THROW(run2->set_topology_moves_enabled(true));
    EXPECT_NO_THROW(run2->do_mcmc_steps(600));
  }
  {  // without threshold partitioning several parts stay refused
    auto stencil = c;
    stencil.threshold = false;
    EXPECT_THROW(make_run(pool, tree, 7, stencil), std::invalid_argument);
  }
  {  // age calibrations on a free topology are accepted, in any order
    auto config = std::string{
        "version 1\n\ncalibration root\n  taxa all\n  age_units years_bp\n  age_reference_year 2020\n"
        "  distribution uniform\n  youngest 0.1\n  oldest 100\nend\n"};
    auto is = std::istringstream{config};
    auto calibrations = read_calibration_config(is);
    auto with = c;
    with.calibrations = calibrations;
    EXPECT_NO_THROW(make_run(pool, tree, 7, with)->do_mcmc_steps(300));

    auto run = make_run(pool, tree, 7, c);
    EXPECT_NO_THROW(run->set_calibrations(calibrations));
    EXPECT_NO_THROW(run->do_mcmc_steps(300));

    auto fixed = c;
    fixed.topology = false;
    fixed.calibrations = calibrations;
    auto run2 = make_run(pool, tree, 7, fixed);
    EXPECT_NO_THROW(run2->do_mcmc_steps(300));
    EXPECT_NO_THROW(run2->set_topology_moves_enabled(true));
    EXPECT_NO_THROW(run2->do_mcmc_steps(300));
  }
  {  // invalid parameters
    auto run = make_run(pool, tree, 7, c);
    EXPECT_THROW(run->set_threshold_partition_params(0.0, 1.0, 4, 0.0), std::invalid_argument);
    EXPECT_THROW(run->set_threshold_partition_params(0.8, 0.5, 4, 0.0), std::invalid_argument);
    EXPECT_THROW(run->set_threshold_partition_params(0.5, 1.0, 0, 0.0), std::invalid_argument);
    EXPECT_THROW(run->set_threshold_partition_params(0.5, 1.0, 4, 1.5), std::invalid_argument);
  }
}

TEST(Exact_threshold_partition_test, the_coalescent_term_stays_exact_through_parallel_batches_and_rollbacks) {
  auto pool = ctpl::thread_pool{4};
  auto g = std::mt19937_64{23};
  for (auto type : {Type::k_staircase, Type::k_log_linear}) {
    auto c = Chain_config{.t_step = 2.0 * k_n0, .parts = 3, .batch = 80, .tau = 4.0, .threshold = true};
    c.pop = std::make_shared<Skygrid_pop_model>(
        staircase_knots(), std::vector<double>{std::log(400.0), std::log(2000.0), std::log(300.0),
                                                std::log(1500.0), std::log(800.0)}, type);
    auto tip_times = std::vector<double>{};
    for (auto i = 0; i != 30; ++i) { tip_times.push_back(-30.0 * (i % 7)); }
    auto run = make_run(pool, ref_kingman_tree(tip_times, *c.pop, g), 13, c);
    auto exact = [](const delphy::Run& r) {
      return calc_exact_coalescent_log_prior(coalescent_event_times_of(r.tree()), r.pop_model());
    };
    auto topologies = std::map<std::string, int>{};
    // Retain the topology coverage check across changes in random-number consumption.
    for (auto i = 0; i != 480; ++i) {
      run->do_mcmc_steps(c.batch);
      ++topologies[topology_signature(run->tree())];
      ASSERT_NEAR(run->log_coalescent_prior(), exact(*run), 1e-8) << "batch " << i;

      auto fresh_config = c;
      fresh_config.threshold = false;
      fresh_config.parts = 1;
      fresh_config.pop = std::make_shared<Skygrid_pop_model>(
          static_cast<const Skygrid_pop_model&>(run->pop_model()));
      auto fresh = make_run(pool, run->tree(), 5, fresh_config);
      fresh->set_hky_kappa(run->hky_kappa());
      fresh->set_hky_pi(run->hky_pi());
      ASSERT_NEAR(fresh->log_G(), run->log_G(), 1e-6 * std::max(1.0, std::abs(run->log_G())));
      ASSERT_NEAR(fresh->log_coalescent_prior(), run->log_coalescent_prior(), 1e-8);
      ASSERT_NEAR(fresh->log_other_priors(), run->log_other_priors(), 1e-8);
    }
    EXPECT_GT(std::ssize(topologies), 20) << "the topology hardly moved";
    EXPECT_GT(run->exact_coalescent_batches_accepted(), 0);
    EXPECT_LT(run->exact_coalescent_batches_accepted(), run->exact_coalescent_batches_proposed())
        << "no batch was rolled back, so the rollback path was not exercised";
    EXPECT_GT(run->threshold_partition_parts_drawn(), 2 * run->threshold_partitions_drawn());
  }
}

TEST(Exact_threshold_partition_test, the_number_of_threads_does_not_change_the_chain) {
  auto g = std::mt19937_64{25};
  auto pop = std::make_shared<Const_pop_model>(k_n0);
  auto tree = ref_kingman_tree(std::vector<double>(50, 0.0), *pop, g);
  auto c = Chain_config{.pop = pop, .t_step = k_n0, .parts = 4, .batch = 100, .threshold = true};
  auto states = std::vector<std::string>{};
  for (auto threads : {1, 2, 5}) {
    auto pool = ctpl::thread_pool{threads};
    auto run = make_run(pool, tree, 9, c);
    run->do_mcmc_steps(100 * 30);
    auto state = topology_signature(run->tree());
    for (const auto& node : index_order_traversal(run->tree())) {
      state += absl::StrFormat(" %.17g", run->tree().at(node).t);
    }
    states.push_back(state);
  }
  EXPECT_EQ(states[0], states[1]);
  EXPECT_EQ(states[0], states[2]);
}

namespace {

// Mutations drawn on every branch of `tree` at `rate` per day (Jukes-Cantor), on a reference of `L` sites
auto add_random_mutations(Phylo_tree& tree, int L, double rate, std::mt19937_64& g) -> void {
  tree.ref_sequence = Real_sequence(L, Real_seq_letter::A);
  for (auto l = 0; l != L; ++l) { tree.ref_sequence[l] = static_cast<Real_seq_letter>(g() % 4); }
  auto seqs = Node_vector<Real_sequence>(std::ssize(tree));
  seqs[tree.root] = tree.ref_sequence;
  auto stack = std::vector<Node_index>{tree.root};
  while (not stack.empty()) {
    auto parent = stack.back();
    stack.pop_back();
    for (auto child : tree.at(parent).children) {
      auto seq = seqs[parent];
      auto t0 = tree.at(parent).t, t1 = tree.at(child).t;
      auto k = std::poisson_distribution<int>{rate * (t1 - t0)}(g);
      auto times = std::vector<double>{};
      for (auto i = 0; i != k; ++i) { times.push_back(std::uniform_real_distribution<double>{t0, t1}(g)); }
      std::ranges::sort(times);
      auto& ms = tree.at(child).mutations;
      for (auto t : times) {
        if (not (t > t0 && t < t1)) { continue; }
        auto l = static_cast<Site_index>(g() % L);
        auto from = seq[l];
        auto to = static_cast<Real_seq_letter>((static_cast<int>(from) + 1 + g() % 3) % 4);
        ms.push_back(Mutation{from, l, to, t});
        seq[l] = to;
      }
      seqs[child] = std::move(seq);
      stack.push_back(child);
    }
  }
}

}  // namespace

TEST(Exact_threshold_partition_test, parallel_batches_with_mutation_histories_keep_every_derived_quantity) {
  auto pool = ctpl::thread_pool{4};
  auto g = std::mt19937_64{27};
  auto pop = std::make_shared<Const_pop_model>(k_n0);
  auto tree = ref_kingman_tree(std::vector<double>(48, 0.0), *pop, g);
  auto L = 300;
  auto rate = 3.0 / k_n0;  // about three mutations per branch of mean length
  add_random_mutations(tree, L, rate, g);
  assert_phylo_tree_integrity(tree);
  auto c = Chain_config{.pop = pop, .t_step = k_n0, .parts = 4, .batch = 100, .threshold = true};
  auto run = make_run(pool, tree, 17, c);
  run->set_mu(rate / L);
  auto topologies = std::map<std::string, int>{};
  for (auto i = 0; i != 60; ++i) {
    run->do_mcmc_steps(c.batch);
    ++topologies[topology_signature(run->tree())];
    auto fresh_config = c;
    fresh_config.threshold = false;
    fresh_config.parts = 1;
    auto fresh = make_run(pool, run->tree(), 5, fresh_config);
    fresh->set_mu(run->mu());
    fresh->set_hky_kappa(run->hky_kappa());
    fresh->set_hky_pi(run->hky_pi());
    ASSERT_NEAR(fresh->log_G(), run->log_G(), 1e-6 * std::max(1.0, std::abs(run->log_G()))) << "batch " << i;
    ASSERT_NEAR(fresh->log_coalescent_prior(), run->log_coalescent_prior(), 1e-8) << "batch " << i;
  }
  auto spr = run->move_counts()[static_cast<int>(Move_kind::spr1)];
  EXPECT_GT(spr.accepted, 0);
  EXPECT_GT(std::ssize(topologies), 10);
  EXPECT_LT(run->exact_coalescent_batches_accepted(), run->exact_coalescent_batches_proposed());
}

TEST(Exact_threshold_partition_test, eight_tips_same_date_constant_population_two_parts) {
  auto chains = estd::is_debug_enabled ? 200 : 2000;
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 2.0 * k_n0, .parts = 2,
                        .batch = 20, .threshold = true};
  auto tips = std::vector<double>(8, 0.0);
  auto s = run_shape_stationarity(chains, 30, tips, c, 201, 2);
  print("8 tips, constant, 2 parts", s);
  expect_stationary(s);
  EXPECT_GT(s.mean_parts, 1.5);
  EXPECT_GT(s.blocked_by_partition, 0);

  // The same grid without the correction is biased in the node ages, which shows the test has power
  if (not estd::is_debug_enabled) {
    c.correct = false;
    auto cells = run_shape_stationarity(chains, 30, tips, c, 202, 2);
    print("8 tips, constant, 2 parts, cell prior", cells);
    EXPECT_GT(std::max({std::abs(cells.z_root_age), std::abs(cells.z_first_age), std::abs(cells.z_length)}), 6.0);
  }
}

TEST(Exact_threshold_partition_test, sixteen_tips_at_several_dates_four_parts) {
  auto chains = estd::is_debug_enabled ? 150 : 1500;
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 1.5 * k_n0, .parts = 4,
                        .batch = 40, .threshold = true};
  auto tips = std::vector<double>{};
  for (auto i = 0; i != 16; ++i) { tips.push_back(-100.0 * (i % 5)); }
  auto s = run_shape_stationarity(chains, 30, tips, c, 203, 4);
  print("16 tips at 5 dates, constant, 4 parts", s);
  expect_stationary(s);
  EXPECT_GT(s.mean_parts, 2.0);
}

TEST(Exact_threshold_partition_test, twelve_tips_skygrid_with_the_curve_sampled_three_parts) {
  auto chains = estd::is_debug_enabled ? 150 : 1500;
  for (auto type : {Type::k_staircase, Type::k_log_linear}) {
    auto c = Chain_config{.t_step = 1.5 * k_n0, .parts = 3, .batch = 30, .tau = 2.0, .inv_nbar_alpha = 4.0,
                          .inv_nbar_beta = 3.0 * k_n0, .threshold = true};
    auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
    auto s = run_shape_stationarity(chains, 30, tips, c, 204, 3, staircase_knots(), type);
    print(type == Type::k_staircase ? "12 tips, staircase Skygrid, 3 parts" : "12 tips, log-linear Skygrid, 3 parts",
          s);
    expect_stationary(s);
  }
}

// Calibrations with a free topology on several parts
// ==================================================

namespace {

struct Calibrated_shape_stationarity {
  Shape_stationarity shape;
  std::vector<double> z_calibrated_age;
  std::vector<int64_t> not_a_clade;
  int64_t states = 0;
  int64_t weighted_leaves = 0;  // batches in which some part saw a calibrated set through a cut-point leaf
};

// As run_shape_stationarity, for a target with calibrations: every chain starts from an exact draw of the calibrated
// target, and its state after `iterations` batches is compared with independent exact draws.  After every batch the
// calibration term of the Run is checked against the production densities at independently found MRCAs, and every set
// that requires monophyly against the tree.
auto run_calibrated_shape_stationarity(int chains, int iterations, const std::vector<double>& tip_times, Chain_config c,
                                       const std::vector<Ref_calibration>& cals, uint64_t seed, int threads)
    -> Calibrated_shape_stationarity {
  c.calibrations = parse_ref_calibrations(cals);
  auto pool = ctpl::thread_pool{threads};
  auto g = std::mt19937_64{seed};
  auto num_cals = std::ssize(cals);
  auto ref_split = std::map<std::string, int>{}, mcmc_split = std::map<std::string, int>{};
  auto ref_cherries = std::map<std::string, int>{}, mcmc_cherries = std::map<std::string, int>{};
  auto ref_pair = std::map<std::string, int>{}, mcmc_pair = std::map<std::string, int>{};
  auto ref_root = std::vector<double>{}, mcmc_root = std::vector<double>{};
  auto ref_first = std::vector<double>{}, mcmc_first = std::vector<double>{};
  auto ref_length = std::vector<double>{}, mcmc_length = std::vector<double>{};
  auto ref_age = std::vector<std::vector<double>>(num_cals), mcmc_age = std::vector<std::vector<double>>(num_cals);
  auto result = Calibrated_shape_stationarity{};
  result.not_a_clade.assign(num_cals, 0);
  auto changes = int64_t{0}, proposed = int64_t{0}, accepted = int64_t{0};
  auto drawn = int64_t{0}, parts = int64_t{0}, blocked = int64_t{0};
  auto record = [&](const Phylo_tree& tree, std::map<std::string, int>& split, std::map<std::string, int>& cherries,
                    std::map<std::string, int>& pair, std::vector<double>& root, std::vector<double>& first,
                    std::vector<double>& length, std::vector<std::vector<double>>& age) {
    auto s = summarize_shape(tree);
    ++split[s.root_split];
    ++cherries[s.cherries];
    ++pair[s.clade_01];
    root.push_back(s.root_age);
    first.push_back(s.first_age);
    length.push_back(s.length);
    for (auto i = 0; i != num_cals; ++i) { age[i].push_back(-tree.at(ref_mrca(tree, cals[i].taxa).first).t); }
  };
  for (auto chain = 0; chain != chains; ++chain) {
    record(ref_calibrated_draw(tip_times, c, cals, g).first, ref_split, ref_cherries, ref_pair, ref_root, ref_first,
           ref_length, ref_age);
    auto run = make_run(pool, ref_calibrated_draw(tip_times, c, cals, g).first, static_cast<uint32_t>(g()), c);
    auto last = topology_signature(run->tree());
    for (auto it = 0; it != iterations; ++it) {
      run->do_mcmc_steps(c.batch);
      const auto& tree = run->tree();
      auto now = topology_signature(tree);
      if (now != last) { ++changes; last = now; }
      auto expected = 0.0;
      for (auto i = 0; i != num_cals; ++i) {
        auto [mrca, clade] = ref_mrca(tree, cals[i].taxa);
        if (cals[i].require_monophyly) { CHECK(clade) << "calibration " << cals[i].name << " left its clade in " << now; }
        if (not clade) { ++result.not_a_clade[i]; }
        expected += c.calibrations.calibrations[i].log_density_at(tree.at(mrca).t);
      }
      ++result.states;
      CHECK(std::abs(run->log_calibration_prior() - expected) < 1e-8)
          << run->log_calibration_prior() << " != " << expected << " in " << now;
      for (const auto& subrun : run->subruns()) {
        for (const auto& lc : subrun.calibrations()) {
          if (not lc.tip_weights.empty()) { ++result.weighted_leaves; break; }
        }
      }
    }
    record(run->tree(), mcmc_split, mcmc_cherries, mcmc_pair, mcmc_root, mcmc_first, mcmc_length, mcmc_age);
    proposed += run->exact_coalescent_batches_proposed();
    accepted += run->exact_coalescent_batches_accepted();
    drawn += run->threshold_partitions_drawn();
    parts += run->threshold_partition_parts_drawn();
    for (const auto& counts : run->move_counts()) { blocked += counts.blocked_by_partition; }
  }
  result.shape = {two_sample_chi2(mcmc_split, ref_split), two_sample_chi2(mcmc_cherries, ref_cherries),
                  two_sample_chi2(mcmc_pair, ref_pair), z_of_means(mcmc_root, ref_root),
                  z_of_means(mcmc_first, ref_first), z_of_means(mcmc_length, ref_length), changes,
                  proposed > 0 ? static_cast<double>(accepted) / proposed : 1.0,
                  drawn > 0 ? static_cast<double>(parts) / drawn : 1.0, blocked};
  for (auto i = 0; i != num_cals; ++i) { result.z_calibrated_age.push_back(z_of_means(mcmc_age[i], ref_age[i])); }
  return result;
}

auto print(const std::string& label, const Calibrated_shape_stationarity& s) -> void {
  print(label, s.shape);
  auto zs = std::vector<std::string>{};
  for (auto z : s.z_calibrated_age) { zs.push_back(absl::StrFormat("%+.2f", z)); }
  std::cerr << absl::StreamFormat("EXACT-THRESHOLD %s: z(calibrated MRCA ages) %s, states where the set is not a clade "
                                  "%s of %d, states with a cut-point leaf in a calibrated set %d\n", label,
                                  absl::StrJoin(zs, " "), absl::StrJoin(s.not_a_clade, " "), s.states,
                                  s.weighted_leaves);
}

auto twelve_tip_calibrations() -> std::vector<Ref_calibration> {
  return {
    {.name = "clade", .taxa = {"S0", "S1", "S2"}, .density = Ref_density::uniform, .a = 0.2, .b = 4.0},
    {.name = "loose", .taxa = {"S3", "S7"}, .require_monophyly = false, .density = Ref_density::normal,
     .a = 3.0, .b = 1.0},
    {.name = "root", .density = Ref_density::uniform, .a = 2.0, .b = 12.0}};
}

}  // namespace

TEST(Exact_threshold_partition_calibration_test, twelve_tips_three_parts_keep_the_calibrated_target) {
  auto chains = estd::is_debug_enabled ? 150 : 1500;
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 1.5 * k_n0, .parts = 3,
                        .batch = 30, .threshold = true};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
  auto s = run_calibrated_shape_stationarity(chains, 30, tips, c, twelve_tip_calibrations(), 301, 3);
  print("12 tips, clade + age-only set + root, 3 parts", s);
  expect_stationary(s.shape);
  for (auto z : s.z_calibrated_age) { EXPECT_LT(std::abs(z), 4.0); }
  EXPECT_GT(s.shape.mean_parts, 1.5) << "the batches did not run on several parts";
  EXPECT_GT(s.weighted_leaves, s.states / 20) << "no part saw a calibrated set through a cut-point leaf";
  EXPECT_GT(s.not_a_clade[1], 0);
  EXPECT_LT(s.shape.batch_acceptance, 1.0);
}

TEST(Exact_threshold_partition_calibration_test, sixteen_tips_four_parts_nested_clades) {
  auto chains = estd::is_debug_enabled ? 150 : 1500;
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 1.5 * k_n0, .parts = 4,
                        .batch = 40, .threshold = true};
  auto tips = std::vector<double>(16, 0.0);
  auto cals = std::vector<Ref_calibration>{
    {.name = "inner", .taxa = {"S0", "S1"}, .density = Ref_density::uniform, .a = 0.05, .b = 3.0},
    {.name = "outer", .taxa = {"S0", "S1", "S2", "S3"}, .density = Ref_density::lognormal, .a = 1.5, .b = 0.6},
    {.name = "loose", .taxa = {"S4", "S9", "S12"}, .require_monophyly = false, .density = Ref_density::normal,
     .a = 3.5, .b = 1.2}};
  auto s = run_calibrated_shape_stationarity(chains, 30, tips, c, cals, 302, 4);
  print("16 tips, nested clades + age-only set, 4 parts", s);
  expect_stationary(s.shape);
  for (auto z : s.z_calibrated_age) { EXPECT_LT(std::abs(z), 4.0); }
  EXPECT_GT(s.shape.mean_parts, 1.5);
  EXPECT_GT(s.weighted_leaves, s.states / 20);
}

TEST(Exact_threshold_partition_calibration_test, the_number_of_threads_does_not_change_the_chain) {
  auto g = std::mt19937_64{31};
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 1.5 * k_n0, .parts = 3,
                        .batch = 30, .threshold = true};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
  auto cals = twelve_tip_calibrations();
  auto tree = ref_calibrated_draw(tips, c, cals, g).first;
  c.calibrations = parse_ref_calibrations(cals);
  auto states = std::vector<std::string>{};
  for (auto threads : {1, 2, 5}) {
    auto pool = ctpl::thread_pool{threads};
    auto run = make_run(pool, tree, 9, c);
    run->do_mcmc_steps(c.batch * 300);
    EXPECT_GT(run->threshold_partition_parts_drawn(), run->threshold_partitions_drawn() * 3 / 2);
    auto state = topology_signature(run->tree()) + absl::StrFormat(" %.17g", run->log_calibration_prior());
    for (const auto& node : index_order_traversal(run->tree())) {
      state += absl::StrFormat(" %.17g", run->tree().at(node).t);
    }
    states.push_back(state);
  }
  EXPECT_EQ(states[0], states[1]);
  EXPECT_EQ(states[0], states[2]);
}

// The same with the ratio form of the joint time-scale move, anchored at the calibrated nodes, in every global step
TEST(Exact_threshold_partition_calibration_test, the_number_of_threads_does_not_change_a_chain_with_the_ratio_move) {
  auto g = std::mt19937_64{32};
  auto c = Chain_config{.pop = std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 0.0), .t_step = 1.5 * k_n0,
                        .parts = 3, .batch = 30, .threshold = true};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
  auto cals = twelve_tip_calibrations();
  auto tree = ref_calibrated_draw(tips, c, cals, g).first;
  c.calibrations = parse_ref_calibrations(cals);
  auto states = std::vector<std::string>{};
  for (auto anchors : {Run::Global_scale_anchors::ratio, Run::Global_scale_anchors::ratio_with_calibrations}) {
    for (auto threads : {1, 2, 5}) {
      auto pool = ctpl::thread_pool{threads};
      auto run = make_run(pool, tree, 9, c);
      run->set_global_scale_anchors(anchors);
      run->set_global_scale_move_window(0.3);
      run->set_global_scale_moves_per_global_move(2);
      run->set_global_scale_move_enabled(true);
      run->do_mcmc_steps(c.batch * 300);
      EXPECT_GT(run->global_scale_moves_accepted(), 50);
      auto state = topology_signature(run->tree()) + absl::StrFormat(" %.17g", run->log_calibration_prior());
      for (const auto& node : index_order_traversal(run->tree())) {
        state += absl::StrFormat(" %.17g", run->tree().at(node).t);
      }
      states.push_back(state);
    }
  }
  EXPECT_EQ(states[0], states[1]);
  EXPECT_EQ(states[0], states[2]);
  EXPECT_EQ(states[3], states[4]);
  EXPECT_EQ(states[3], states[5]);
  EXPECT_NE(states[0], states[3]);
}

// The same with the local ratio move in the batches, with and without calibrated anchors
TEST(Exact_threshold_partition_calibration_test, the_number_of_threads_does_not_change_a_chain_with_the_local_ratio_move) {
  auto g = std::mt19937_64{33};
  auto c = Chain_config{.pop = std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 0.0), .t_step = 1.5 * k_n0,
                        .parts = 3, .batch = 30, .threshold = true};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
  auto cals = twelve_tip_calibrations();
  auto tree = ref_calibrated_draw(tips, c, cals, g).first;
  c.calibrations = parse_ref_calibrations(cals);
  auto states = std::vector<std::string>{};
  for (auto anchored : {false, true}) {
    for (auto threads : {1, 2, 5}) {
      auto pool = ctpl::thread_pool{threads};
      auto run = make_run(pool, tree, 9, c);
      run->set_ratio_move_weight(20.0);
      run->set_ratio_move_anchor_calibrated(anchored);
      run->do_mcmc_steps(c.batch * 300);
      EXPECT_GT(run->move_counts()[static_cast<int>(Move_kind::ratio)].accepted, 500);
      auto state = topology_signature(run->tree()) + absl::StrFormat(" %.17g", run->log_calibration_prior());
      for (const auto& node : index_order_traversal(run->tree())) {
        state += absl::StrFormat(" %.17g", run->tree().at(node).t);
      }
      states.push_back(state);
    }
  }
  EXPECT_EQ(states[0], states[1]);
  EXPECT_EQ(states[0], states[2]);
  EXPECT_EQ(states[3], states[4]);
  EXPECT_EQ(states[3], states[5]);
  EXPECT_NE(states[0], states[3]);
}

TEST(Exact_threshold_partition_calibration_test, the_number_of_threads_does_not_change_a_chain_with_node_hmc) {
  auto g = std::mt19937_64{34};
  auto c = Chain_config{.pop = std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 0.0), .t_step = 1.5 * k_n0,
                        .parts = 3, .batch = 30, .threshold = true};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
  auto cals = twelve_tip_calibrations();
  auto tree = ref_calibrated_draw(tips, c, cals, g).first;
  c.calibrations = parse_ref_calibrations(cals);
  auto states = std::vector<std::string>{};
  for (auto threads : {1, 2, 5}) {
    auto pool = ctpl::thread_pool{threads};
    auto run = make_run(pool, tree, 9, c);
    run->set_node_hmc_trajectories(2);
    run->do_mcmc_steps(c.batch * 300);
    EXPECT_GT(run->node_hmc_stats().accepted, 100);
    auto state = topology_signature(run->tree()) + absl::StrFormat(" %.17g", run->log_calibration_prior());
    for (const auto& node : index_order_traversal(run->tree())) {
      state += absl::StrFormat(" %.17g", run->tree().at(node).t);
    }
    states.push_back(state);
  }
  EXPECT_EQ(states[0], states[1]);
  EXPECT_EQ(states[0], states[2]);
}

// Control for the two tests above: the same chains without the age prior of the clade are detected
TEST(Exact_threshold_partition_calibration_test, chains_that_drop_a_calibration_are_detected) {
  if (estd::is_debug_enabled) { GTEST_SKIP() << "statistical control, Release only"; }
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 1.5 * k_n0, .parts = 3,
                        .batch = 30, .threshold = true};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
  auto cals = twelve_tip_calibrations();
  // The chains run with the loose set's prior shifted; the reference keeps it
  auto chain_c = c;
  auto shifted = cals;
  shifted[1].a = 6.0;
  chain_c.calibrations = parse_ref_calibrations(shifted);
  auto pool = ctpl::thread_pool{3};
  auto g = std::mt19937_64{303};
  auto ref_age = std::vector<double>{}, mcmc_age = std::vector<double>{};
  for (auto chain = 0; chain != 1000; ++chain) {
    auto ref = ref_calibrated_draw(tips, c, cals, g).first;
    ref_age.push_back(-ref.at(ref_mrca(ref, cals[1].taxa).first).t);
    auto start = ref_calibrated_draw(tips, c, cals, g).first;
    auto run = make_run(pool, start, static_cast<uint32_t>(g()), chain_c);
    for (auto it = 0; it != 30; ++it) { run->do_mcmc_steps(c.batch); }
    mcmc_age.push_back(-run->tree().at(ref_mrca(run->tree(), cals[1].taxa).first).t);
  }
  EXPECT_GT(std::abs(z_of_means(mcmc_age, ref_age)), 6.0);
}

// Geometric coalescent grid
// =========================

namespace {

// Draws from the cell prior on the grid of `c` by sampling-importance-resampling of exact draws, with weights
// P_cell / P_exact computed by the standalone functions of coalescent_grid.h (not by the sampler's classes)
auto log_cell_weight(const Phylo_tree& tree, const Chain_config& c) -> double {
  auto events = coalescent_event_times_of(tree);
  auto t_ref = *std::ranges::max_element(events.tip_times);
  return calc_cell_coalescent_log_prior(events, *c.pop, t_ref, c.t_step, c.cell_growth)
      - calc_exact_coalescent_log_prior(events, *c.pop);
}

auto ref_cell_prior_draw(const std::vector<double>& tip_times, const Chain_config& c, std::mt19937_64& g,
                         int pool_size) -> Phylo_tree {
  auto trees = std::vector<Phylo_tree>{};
  auto log_w = std::vector<double>{};
  for (auto i = 0; i != pool_size; ++i) {
    trees.push_back(ref_kingman_tree(tip_times, *c.pop, g));
    log_w.push_back(log_cell_weight(trees.back(), c));
  }
  auto top = *std::ranges::max_element(log_w);
  auto w = std::vector<double>{};
  for (auto x : log_w) { w.push_back(std::exp(x - top)); }
  auto pick = std::discrete_distribution<int>{w.begin(), w.end()}(g);
  return trees[pick];
}

// Self-normalized importance estimate of the mean of `f` under the cell prior, and its variance
auto weighted_mean(const std::vector<double>& x, const std::vector<double>& log_w) -> std::pair<double, double> {
  auto top = *std::ranges::max_element(log_w);
  auto sw = 0.0, swx = 0.0;
  for (auto i = 0; i != std::ssize(x); ++i) { auto w = std::exp(log_w[i] - top); sw += w; swx += w * x[i]; }
  auto m = swx / sw;
  auto v = 0.0;
  for (auto i = 0; i != std::ssize(x); ++i) {
    auto w = std::exp(log_w[i] - top) / sw;
    v += w * w * (x[i] - m) * (x[i] - m);
  }
  return {m, v};
}

struct Cell_prior_check {
  double z_root_vs_cells;
  double z_first_vs_cells;
  double z_root_vs_exact;
  double z_first_vs_exact;
  double reference_ess;
};

// Chains without the correction, started from (approximate) draws of the cell prior on the geometric grid; their
// endpoints are compared with an importance-weighted reference of the same cell prior, and with the exact prior
auto run_cell_prior_check(int chains, int iterations, const std::vector<double>& tips, const Chain_config& c,
                          uint64_t seed, int threads) -> Cell_prior_check {
  auto pool = ctpl::thread_pool{threads};
  auto g = std::mt19937_64{seed};
  auto ref_root = std::vector<double>{}, ref_first = std::vector<double>{}, log_w = std::vector<double>{};
  for (auto i = 0; i != 20 * chains; ++i) {
    auto tree = ref_kingman_tree(tips, *c.pop, g);
    auto s = summarize(tree);
    ref_root.push_back(s.root_age);
    ref_first.push_back(s.first_age);
    log_w.push_back(log_cell_weight(tree, c));
  }
  auto mcmc_root = std::vector<double>{}, mcmc_first = std::vector<double>{};
  for (auto i = 0; i != chains; ++i) {
    auto run = make_run(pool, ref_cell_prior_draw(tips, c, g, 50), static_cast<uint32_t>(g()), c);
    for (auto it = 0; it != iterations; ++it) { run->do_mcmc_steps(c.batch); }
    auto end = summarize(run->tree());
    mcmc_root.push_back(end.root_age);
    mcmc_first.push_back(end.first_age);
  }
  auto z_weighted = [&](const std::vector<double>& mcmc, const std::vector<double>& ref) {
    auto [m, v] = weighted_mean(ref, log_w);
    auto mm = 0.0; for (auto x : mcmc) { mm += x; } mm /= std::ssize(mcmc);
    auto vm = 0.0; for (auto x : mcmc) { vm += (x - mm) * (x - mm); } vm /= (std::ssize(mcmc) - 1) * std::ssize(mcmc);
    return (mm - m) / std::sqrt(vm + v);
  };
  auto top = *std::ranges::max_element(log_w);
  auto sw = 0.0, sw2 = 0.0;
  for (auto x : log_w) { auto w = std::exp(x - top); sw += w; sw2 += w * w; }
  return {z_weighted(mcmc_root, ref_root), z_weighted(mcmc_first, ref_first), z_of_means(mcmc_root, ref_root),
          z_of_means(mcmc_first, ref_first), sw * sw / sw2};
}

}  // namespace

TEST(Geometric_grid_run_test, unsupported_combinations_are_refused) {
  auto pool = ctpl::thread_pool{1};
  auto g = std::mt19937_64{1};
  auto tree = ref_kingman_tree({0.0, 0.0, 0.0, -100.0}, Const_pop_model{k_n0}, g);
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 0.2 * k_n0, .correct = false};

  auto unpinned = std::make_unique<delphy::Run>(pool, std::mt19937{1}, 1, tree, 1.0);
  EXPECT_THROW(unpinned->set_coal_prior_cell_growth(1.5), std::invalid_argument);

  auto run = make_run(pool, tree, 2, c);
  EXPECT_THROW(run->set_coal_prior_cell_growth(0.5), std::invalid_argument);
  EXPECT_THROW(run->set_coal_prior_cell_growth(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
  EXPECT_NO_THROW(run->set_coal_prior_cell_growth(1.5));
  EXPECT_THROW(run->set_coal_prior_fixed_t_step(0.0), std::invalid_argument);
  EXPECT_THROW(run->retarget_coal_prior_grid(), std::invalid_argument);
  EXPECT_THROW(run->set_pop_model(std::make_shared<Skygrid_pop_model>(staircase_knots(),
                                                                      std::vector<double>(5, std::log(k_n0)),
                                                                      Type::k_staircase)),
               std::invalid_argument);
  EXPECT_NO_THROW(run->do_mcmc_steps(200));

  auto skygrid = make_run(pool, tree, 3, c);
  skygrid->set_pop_model(std::make_shared<Skygrid_pop_model>(staircase_knots(), std::vector<double>(5, std::log(k_n0)),
                                                             Type::k_staircase));
  EXPECT_THROW(skygrid->set_coal_prior_cell_growth(1.5), std::invalid_argument);
}

TEST(Geometric_grid_run_test, the_sampler_keeps_the_cell_prior_of_the_geometric_grid_and_survives_a_checkpoint) {
  auto pool = ctpl::thread_pool{1};
  auto g = std::mt19937_64{2};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, -100.0, -300.0, -300.0};
  // The exponential model with no growth: the checkpoint format holds no constant model
  auto c = Chain_config{.pop = std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 0.0), .t_step = 0.1 * k_n0,
                        .cell_growth = 1.6,
                        .correct = false, .batch = 10};
  auto run = make_run(pool, ref_kingman_tree(tips, *c.pop, g), 5, c);
  for (auto i = 0; i != 50; ++i) {
    run->do_mcmc_steps(c.batch);
    auto events = coalescent_event_times_of(run->tree());
    auto expected = calc_cell_coalescent_log_prior(events, *c.pop, *std::ranges::max_element(events.tip_times),
                                                   c.t_step, c.cell_growth);
    ASSERT_NEAR(run->log_coalescent_prior(), expected, 1e-8 * (1.0 + std::abs(expected))) << "batch " << i;
  }
  auto api_tree = phylo_tree_to_api_tree(run->tree());
  auto api_tree_info = phylo_tree_to_api_tree_info(run->tree());
  auto api_params = run_to_api_params(*run);
  auto restored = std::make_unique<delphy::Run>(
      pool, std::mt19937{17}, 17, api_tree_and_tree_info_to_phylo_tree(api_tree.data(), api_tree_info.data()));
  apply_api_params_to_run(api_params.data(), *restored);
  EXPECT_EQ(restored->coal_prior_cell_growth(), c.cell_growth);
  EXPECT_EQ(restored->coal_prior_fixed_t_step(), c.t_step);
  EXPECT_NEAR(restored->log_coalescent_prior(), run->log_coalescent_prior(), 1e-8 * (1.0 + std::abs(run->log_coalescent_prior())));

  // A uniform run writes no growth ratio, and reads back as uniform
  auto uniform = make_run(pool, ref_kingman_tree(tips, *c.pop, g), 6, Chain_config{.pop = c.pop, .t_step = 0.1 * k_n0,
                                                                                    .correct = false});
  auto uniform_params = run_to_api_params(*uniform);
  auto restored_uniform = std::make_unique<delphy::Run>(pool, std::mt19937{18}, 18, uniform->tree());
  apply_api_params_to_run(uniform_params.data(), *restored_uniform);
  EXPECT_EQ(restored_uniform->coal_prior_cell_growth(), 1.0);
}

TEST(Geometric_grid_run_test, without_the_correction_one_part_samples_the_cell_prior_of_the_geometric_grid) {
  auto chains = estd::is_debug_enabled ? 200 : 8000;
  // A coarse grid, so that the cell prior and the exact prior differ enough for the test to tell them apart
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 0.6 * k_n0, .cell_growth = 3.0,
                        .correct = false, .batch = 10};
  auto s = run_cell_prior_check(chains, 30, {0.0, 0.0, 0.0, 0.0, -200.0, -500.0}, c, 401, 1);
  std::cerr << absl::StreamFormat("GEOMETRIC-GRID cell prior, 1 part: z(root) %+.2f z(first) %+.2f against the "
                                  "weighted cell prior; %+.2f %+.2f against the exact prior; reference ESS %.0f\n",
                                  s.z_root_vs_cells, s.z_first_vs_cells, s.z_root_vs_exact, s.z_first_vs_exact,
                                  s.reference_ess);
  EXPECT_LT(std::abs(s.z_root_vs_cells), 4.0);
  EXPECT_LT(std::abs(s.z_first_vs_cells), 4.0);
  if (not estd::is_debug_enabled) {
    EXPECT_GT(std::max(std::abs(s.z_root_vs_exact), std::abs(s.z_first_vs_exact)), 6.0) << "the test has no power";
  }
}

TEST(Geometric_grid_run_test, without_the_correction_threshold_parts_sample_the_cell_prior_of_the_geometric_grid) {
  auto chains = estd::is_debug_enabled ? 150 : 6000;
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 1.0 * k_n0, .cell_growth = 3.0,
                        .correct = false, .parts = 3, .batch = 30, .threshold = true};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -300.0, -300.0, -600.0, -900.0};
  auto s = run_cell_prior_check(chains, 30, tips, c, 402, 3);
  std::cerr << absl::StreamFormat("GEOMETRIC-GRID cell prior, 3 threshold parts: z(root) %+.2f z(first) %+.2f against "
                                  "the weighted cell prior; %+.2f %+.2f against the exact prior; reference ESS %.0f\n",
                                  s.z_root_vs_cells, s.z_first_vs_cells, s.z_root_vs_exact, s.z_first_vs_exact,
                                  s.reference_ess);
  EXPECT_LT(std::abs(s.z_root_vs_cells), 4.0);
  EXPECT_LT(std::abs(s.z_first_vs_cells), 4.0);
  if (not estd::is_debug_enabled) {
    EXPECT_GT(std::max(std::abs(s.z_root_vs_exact), std::abs(s.z_first_vs_exact)), 6.0) << "the test has no power";
  }
}

TEST(Geometric_grid_run_test, with_the_correction_one_part_keeps_the_exact_target) {
  auto chains = estd::is_debug_enabled ? 300 : 3000;
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 0.2 * k_n0, .cell_growth = 1.8};
  auto s = run_stationarity(chains, 40, {0.0, 0.0, -300.0, -800.0, -800.0}, c, 403);
  print("geometric grid, 5 tips at 3 dates, corrected", s);
  EXPECT_LT(s.topology_chi2.first, chi2_gate(s.topology_chi2.second));
  EXPECT_LT(std::abs(s.z_root_age), 4.0);
  EXPECT_LT(std::abs(s.z_first_age), 4.0);
}

TEST(Geometric_grid_run_test, with_the_correction_threshold_parts_and_calibrations_keep_the_exact_target) {
  auto chains = estd::is_debug_enabled ? 150 : 1500;
  auto c = Chain_config{.pop = std::make_shared<Const_pop_model>(k_n0), .t_step = 0.1 * k_n0, .cell_growth = 1.5,
                        .parts = 3, .batch = 30, .threshold = true};
  auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
  auto s = run_calibrated_shape_stationarity(chains, 30, tips, c, twelve_tip_calibrations(), 404, 3);
  print("geometric grid, 12 tips, calibrations, 3 parts", s);
  expect_stationary(s.shape);
  for (auto z : s.z_calibrated_age) { EXPECT_LT(std::abs(z), 4.0); }
  EXPECT_GT(s.shape.mean_parts, 1.5);
}

// ---------------------------------------------------------------------------------------------
// Joint time-scale move: successive-conditional stationarity with sampled parameters
// ---------------------------------------------------------------------------------------------

namespace {

struct Scale_case {
  std::vector<double> tips;
  std::vector<double> skygrid_x = {};          // empty: exponential population model
  Type type = Type::k_staircase;
  std::vector<Ref_calibration> cals = {};
  bool threshold = false;
  bool smoothness_and_barrier = false;         // Skygrid with the smoothness sampled and the low-population barrier on
  bool warp = false;                           // the intensity-preserving time move instead of the uniform scaling
  Run::Global_scale_anchors anchors = Run::Global_scale_anchors::youngest_sample;
  bool refit = false;                          // the joint time-scale move refits the Skygrid curve
  bool batched = false;                        // ... and runs on the event times alone
  bool scale_move = true;                      // propose the joint time-scale move between batches
  double local_ratio_weight = 0.0;             // weight of the local ratio move in the batches
  bool local_ratio_anchor_calibrated = false;
  int node_hmc = 0;                            // node-age HMC trajectories in every global step
  bool node_hmc_only = false;                  // no batches: 4 trajectories per iteration and nothing else
  // Mutational-history operators (doc/extended/history_gibbs.md); any of them adds the number of mutations to the
  // compared features
  double history_gibbs_weight = 0.0;           // C1 and C2 in the batches
  int site_refreshes = 0;                      // C3 sites in every global step
  bool parallel_refresh = false;
  bool variable_site_weights = false;
  double marginal_node_time_weight = 0.0;      // the node-time move with the histories integrated out (6b)
  // Moves at batch boundaries: long-range regrafts after every batch, local block updates after every
  // `local_block_every`-th, in the order `boundary_order` when both are due
  int long_range_regrafts = 0;
  bool lr_cross_root = false;                  // the long-range regrafts may change the root
  int local_block_every = 0;
  Run::Boundary_move_order boundary_order = Run::Boundary_move_order::lr_first;
  auto has_history_operators() const -> bool {
    return history_gibbs_weight > 0.0 || site_refreshes > 0 || marginal_node_time_weight > 0.0;
  }
};

// Gamma prior of the sampled smoothness, and a barrier high enough to carry weight at these population sizes
constexpr auto k_tau_alpha = 4.0, k_tau_beta = 2.0;
constexpr auto k_barrier_scale = 0.5;
auto barrier_loc() -> double { return std::log(0.8 * k_n0); }

// Mistakes put into the acceptance ratio from outside, for the negative controls
enum class Scale_error {
  none, rate_not_in_the_jacobian, one_factor_per_mutation, uniform_age_jacobian, ratio_without_the_root_term
};

struct Scale_stationarity {
  std::vector<std::pair<std::string, double>> z;  // paired z of (final - initial) over the chains
  double acceptance = 0.0;
  auto max_abs_z() const -> double {
    auto result = 0.0;
    for (const auto& [name, value] : z) { result = std::max(result, std::abs(value)); }
    return result;
  }
};

constexpr auto k_scale_sites = 200;
constexpr auto k_scale_mu = 2e-5;
constexpr auto k_scale_shape = 8.0;
constexpr auto k_scale_g = 2e-4;
constexpr auto k_scale_g_max = 2e-3;

// Parameters, genealogy and sequences are drawn from the joint model, then a chain moves the first two with the
// sequences held fixed: every function of the state keeps its distribution
auto run_scale_stationarity(int chains, int iterations, const Scale_case& sc, uint64_t seed,
                            Scale_error error = Scale_error::none) -> Scale_stationarity {
  auto pool = ctpl::thread_pool{sc.threshold ? 3 : 1};
  auto g = std::mt19937_64{seed};
  auto c = Chain_config{.t_step = 0.05 * k_n0, .batch = 30};
  c.tau = 2.0;
  c.inv_nbar_alpha = k_scale_shape;
  c.inv_nbar_beta = k_scale_shape * k_n0;
  if (sc.threshold) { c.threshold = true; c.parts = 3; }
  if (not sc.cals.empty()) { c.calibrations = parse_ref_calibrations(sc.cals); }
  auto uniform = std::uniform_real_distribution<double>{0.0, 1.0};
  auto names = std::vector<std::string>{"log mu", "log root age", "log tree length", "log N", "shape"};
  if (sc.has_history_operators()) { names.push_back("mutations"); }
  auto differences = std::vector<std::vector<double>>(names.size());
  auto proposed = int64_t{0}, accepted = int64_t{0};

  auto features = [&](const Run& run) {
    const auto& tree = run.tree();
    auto length = 0.0;
    for (const auto& node : index_order_traversal(tree)) {
      if (tree.at(node).parent != k_no_node) { length += tree.at(node).t - tree.at_parent_of(node).t; }
    }
    auto size = 0.0, shape = 0.0;
    if (sc.skygrid_x.empty()) {
      const auto& pop = static_cast<const Exp_pop_model&>(run.pop_model());
      size = std::log(pop.pop_at_t0());
      shape = pop.growth_rate() / k_scale_g;
    } else {
      const auto& pop = static_cast<const Skygrid_pop_model&>(run.pop_model());
      size = pop.gamma_bar();
      shape = pop.gamma().back() - pop.gamma().front();
    }
    auto out = std::vector<double>{std::log(run.mu()), std::log(-tree.at_root().t), std::log(length), size, shape};
    if (sc.has_history_operators()) { out.push_back(run.calc_cur_num_muts()); }
    return out;
  };

  for (auto chain = 0; chain != chains; ++chain) {
    auto mu = 0.0;
    auto pop = std::shared_ptr<Pop_model>{};
    auto tree = Phylo_tree{};
    while (true) {
      mu = std::gamma_distribution<double>{k_scale_shape, k_scale_mu / k_scale_shape}(g);
      if (sc.skygrid_x.empty()) {
        auto n0 = 1.0 / std::gamma_distribution<double>{k_scale_shape, 1.0 / (k_scale_shape * k_n0)}(g);
        auto growth = std::exponential_distribution<double>{1.0 / k_scale_g}(g);
        if (growth > k_scale_g_max) { continue; }
        pop = std::make_shared<Exp_pop_model>(0.0, n0, growth, 0.0);
      } else if (not sc.smoothness_and_barrier) {
        pop = ref_skygrid_draw(sc.skygrid_x, sc.type, c, g);
      } else {
        c.tau = std::gamma_distribution<double>{k_tau_alpha, 1.0 / k_tau_beta}(g);
        auto skygrid = ref_skygrid_draw(sc.skygrid_x, sc.type, c, g);
        auto log_barrier = 0.0;
        for (auto value : skygrid->gamma()) { log_barrier -= std::pow(std::max(0.0, barrier_loc() - value) / k_barrier_scale, 2); }
        if (not (std::log(uniform(g)) < log_barrier)) { continue; }
        pop = skygrid;
      }
      tree = ref_kingman_tree(sc.tips, *pop, g);
      if (sc.cals.empty() || std::log(uniform(g)) < ref_log_weight(tree, sc.cals)) { break; }
    }
    add_random_mutations(tree, k_scale_sites, mu * k_scale_sites, g);

    auto config = c;
    config.pop = pop;
    auto run = make_run(pool, tree, static_cast<uint32_t>(g()), config);
    run->set_mu(mu);
    run->set_mu_prior_alpha(k_scale_shape);
    run->set_mu_prior_beta(k_scale_shape / k_scale_mu);
    run->set_mu_move_enabled(true);
    run->set_subst_exchangeability_move_enabled(false);
    run->set_subst_frequencies_move_enabled(false);
    if (sc.skygrid_x.empty()) {
      run->set_final_pop_size_move_enabled(true);
      run->set_pop_growth_rate_move_enabled(true);
      run->set_pop_inv_n0_prior_alpha(k_scale_shape);
      run->set_pop_inv_n0_prior_beta(k_scale_shape * k_n0);
      run->set_pop_g_prior_mu(0.0);
      run->set_pop_g_prior_scale(k_scale_g);
      run->set_pop_g_min(0.0);
      run->set_pop_g_max(k_scale_g_max);
    }
    if (sc.smoothness_and_barrier) {
      run->set_skygrid_tau_prior_alpha(k_tau_alpha);
      run->set_skygrid_tau_prior_beta(k_tau_beta);
      run->set_skygrid_tau_move_enabled(true);
      run->set_skygrid_low_gamma_barrier_loc(barrier_loc());
      run->set_skygrid_low_gamma_barrier_scale(k_barrier_scale);
      run->set_skygrid_low_gamma_barrier_enabled(true);
    }

    run->set_global_scale_anchors(sc.anchors);
    run->set_global_scale_refits_skygrid(sc.refit);
    run->set_global_scale_batched(sc.batched);
    run->set_global_scale_move_window(0.3);
    run->set_ratio_move_weight(sc.local_ratio_weight);
    run->set_ratio_move_anchor_calibrated(sc.local_ratio_anchor_calibrated);
    run->set_node_hmc_trajectories(sc.node_hmc);
    if (sc.history_gibbs_weight > 0.0) { run->set_history_gibbs_weight(sc.history_gibbs_weight); }
    run->set_site_history_refreshes_per_global_move(sc.site_refreshes);
    run->set_site_history_refresh_parallel(sc.parallel_refresh);
    if (sc.variable_site_weights) {
      run->set_site_history_refresh_weights(Run::Site_refresh_weights::alignment_variable, 0.25);
    }
    if (sc.marginal_node_time_weight > 0.0) { run->set_marginal_node_time_weight(sc.marginal_node_time_weight); }
    if (sc.long_range_regrafts > 0) {
      auto lr = Run::Long_range_regraft_settings{};
      lr.every = 1;
      lr.count = sc.long_range_regrafts;
      lr.seed = g();
      lr.cross_root = sc.lr_cross_root;
      run->set_long_range_regraft_settings(lr);
    }
    if (sc.local_block_every > 0) {
      auto lb = Run::Local_block_settings{};
      lb.every = sc.local_block_every;
      lb.seed = g();
      run->set_local_block_settings(lb);
    }
    run->set_boundary_move_order(sc.boundary_order);
    auto move = [&](double u, double draw) {
      return sc.anchors == Run::Global_scale_anchors::youngest_sample ? run->global_scale_move_with(u, draw)
                                                                      : run->ratio_root_move_with(u, draw);
    };
    run->do_mcmc_steps(0);
    auto before = features(*run);
    for (auto it = 0; it != iterations; ++it) {
      if (sc.node_hmc_only) {
        for (auto k = 0; k != 4; ++k) {
          auto dt = std::exponential_distribution<double>{100.0 / (2.0 * std::numbers::pi)}(g);
          auto momenta = std::vector<double>(std::ssize(run->tree()) + 4);
          for (auto& p : momenta) { p = std::normal_distribution<double>{}(g); }
          ++proposed;
          accepted += run->node_hmc_move_with(dt, momenta, uniform(g)).accepted ? 1 : 0;
        }
        continue;
      }
      run->do_mcmc_steps(c.batch);
      if (sc.batched) {
        CHECK(run->can_batch_scale_moves());
        auto old_proposed = run->global_scale_moves_proposed(), old_accepted = run->global_scale_moves_accepted();
        run->batched_scale_moves(4);
        proposed += run->global_scale_moves_proposed() - old_proposed;
        accepted += run->global_scale_moves_accepted() - old_accepted;
        continue;
      }
      for (auto k = 0; k != (sc.scale_move ? 4 : 0); ++k) {
        auto u = 0.6 * uniform(g) - 0.3;
        auto n_internal = 0, n_mutations = 0;
        for (const auto& node : index_order_traversal(run->tree())) {
          n_internal += run->tree().at(node).is_tip() ? 0 : 1;
          n_mutations += node == run->tree().root ? 0 : static_cast<int>(run->tree().at(node).mutations.size());
        }
        auto draw = uniform(g);
        ++proposed;
        if (sc.warp) {
          if (error == Scale_error::none) {
            accepted += run->global_warp_move_with(u, draw).accepted ? 1 : 0;
            continue;
          }
          auto result = run->global_warp_move_with(u, 0.0);  // taken whenever it is in the support
          if (not result.accepted) { continue; }
          // Control: the age Jacobian of the uniform scaling in place of the warp's
          auto log_alpha = result.log_alpha - result.log_jacobian_ages + n_internal * u;
          if (std::log(draw) < log_alpha) {
            ++accepted;
          } else {
            CHECK(run->global_warp_move_with(-u, 0.0).accepted);
          }
          continue;
        }
        if (error == Scale_error::none) {
          accepted += move(u, draw).accepted ? 1 : 0;
          continue;
        }
        auto result = move(u, 0.0);   // taken whenever it is in the support
        if (not result.accepted) { continue; }
        auto log_alpha = result.log_alpha;
        if (error == Scale_error::rate_not_in_the_jacobian) {
          log_alpha += u;
        } else if (error == Scale_error::ratio_without_the_root_term) {
          log_alpha -= u;
        } else {
          // the exponential model with mu, n0 and g sampled has (n_internal - 1) u besides the mutation terms
          log_alpha += u * n_mutations - (result.log_jacobian - (n_internal - 1) * u);
        }
        if (std::log(draw) < log_alpha) {
          ++accepted;
        } else {
          CHECK(move(-u, 0.0).accepted);
        }
      }
    }
    auto after = features(*run);
    for (auto i = size_t{0}; i != names.size(); ++i) { differences[i].push_back(after[i] - before[i]); }
  }

  auto result = Scale_stationarity{};
  result.acceptance = proposed > 0 ? static_cast<double>(accepted) / static_cast<double>(proposed) : 1.0;
  for (auto i = size_t{0}; i != names.size(); ++i) {
    auto mean = 0.0, square = 0.0;
    for (auto d : differences[i]) { mean += d; square += d * d; }
    mean /= chains;
    auto variance = (square - chains * mean * mean) / (chains - 1);
    result.z.emplace_back(names[i], mean / std::sqrt(variance / chains));
  }
  return result;
}

auto print(const std::string& label, const Scale_stationarity& s) -> void {
  auto zs = std::vector<std::string>{};
  for (const auto& [name, value] : s.z) { zs.push_back(absl::StrFormat("z(%s) %+.2f", name, value)); }
  std::cerr << absl::StreamFormat("SCALE %s: %s, scale-move acceptance %.3f\n", label, absl::StrJoin(zs, ", "),
                                  s.acceptance);
}

auto scale_chains() -> int { return estd::is_debug_enabled ? 200 : 3000; }

auto one_date_tips() -> std::vector<double> { return std::vector<double>(8, 0.0); }
auto dated_tips() -> std::vector<double> { return {0.0, 0.0, 0.0, -150.0, -150.0, -400.0, -700.0, -700.0}; }

auto check_scale_stationarity(const std::string& label, const Scale_case& sc, uint64_t seed) -> void {
  auto s = run_scale_stationarity(scale_chains(), 40, sc, seed);
  print(label, s);
  EXPECT_LT(s.max_abs_z(), 4.0);
  EXPECT_GT(s.acceptance, 0.02);
}

}  // namespace

TEST(Global_scale_move_stationarity, one_date_exponential_free_topology) {
  check_scale_stationarity("one date, exponential", {.tips = one_date_tips()}, 401);
}

TEST(Global_scale_move_stationarity, dated_exponential_free_topology) {
  check_scale_stationarity("dated, exponential", {.tips = dated_tips()}, 402);
}

TEST(Global_scale_move_stationarity, dated_staircase_skygrid) {
  check_scale_stationarity("dated, staircase", {.tips = dated_tips(), .skygrid_x = staircase_knots()}, 403);
}

TEST(Global_scale_move_stationarity, dated_log_linear_skygrid) {
  check_scale_stationarity("dated, log-linear",
                           {.tips = dated_tips(), .skygrid_x = staircase_knots(), .type = Type::k_log_linear}, 404);
}

TEST(Global_scale_move_stationarity, dated_skygrid_with_sampled_smoothness_and_barrier) {
  check_scale_stationarity("dated, staircase, smoothness sampled, barrier",
                           {.tips = dated_tips(), .skygrid_x = staircase_knots(), .smoothness_and_barrier = true}, 407);
}

TEST(Global_scale_move_stationarity, dated_staircase_skygrid_refitted) {
  check_scale_stationarity("dated, staircase, refitted",
                           {.tips = dated_tips(), .skygrid_x = staircase_knots(), .refit = true}, 421);
}

TEST(Global_scale_move_stationarity, dated_skygrid_refitted_with_sampled_smoothness_and_barrier) {
  check_scale_stationarity("dated, staircase, smoothness sampled, barrier, refitted",
                           {.tips = dated_tips(), .skygrid_x = staircase_knots(), .smoothness_and_barrier = true,
                            .refit = true}, 422);
}

TEST(Global_scale_move_stationarity, one_date_skygrid_batched) {
  check_scale_stationarity("one date, staircase, batched",
                           {.tips = one_date_tips(), .skygrid_x = staircase_knots(), .batched = true}, 423);
}

TEST(Global_scale_move_stationarity, one_date_skygrid_refitted_and_batched_with_smoothness_and_barrier) {
  check_scale_stationarity("one date, staircase, smoothness sampled, barrier, refitted, batched",
                           {.tips = one_date_tips(), .skygrid_x = staircase_knots(), .smoothness_and_barrier = true,
                            .refit = true, .batched = true}, 424);
}

TEST(Global_scale_move_stationarity, dated_exponential_with_calibrations) {
  auto cals = std::vector<Ref_calibration>{
    {.name = "clade", .taxa = {"S0", "S1", "S3"}, .density = Ref_density::uniform, .a = 0.5, .b = 5.0},
    {.name = "root", .density = Ref_density::uniform, .a = 3.0, .b = 9.0}};
  check_scale_stationarity("dated, calibrated", {.tips = dated_tips(), .cals = cals}, 405);
}

TEST(Global_scale_move_stationarity, dated_exponential_on_several_parts) {
  auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
  check_scale_stationarity("dated, three parts", {.tips = tips, .threshold = true}, 406);
}

TEST(Global_warp_move_stationarity, one_date_staircase_skygrid) {
  check_scale_stationarity("warp, one date, staircase",
                           {.tips = one_date_tips(), .skygrid_x = staircase_knots(), .warp = true}, 411);
}

TEST(Global_warp_move_stationarity, one_date_staircase_skygrid_with_calibrations_smoothness_and_barrier) {
  auto cals = std::vector<Ref_calibration>{
    {.name = "clade", .taxa = {"S0", "S1", "S3"}, .density = Ref_density::uniform, .a = 0.5, .b = 5.0},
    {.name = "root", .density = Ref_density::uniform, .a = 3.0, .b = 9.0}};
  check_scale_stationarity("warp, one date, staircase, calibrated, smoothness sampled, barrier",
                           {.tips = one_date_tips(), .skygrid_x = staircase_knots(), .cals = cals,
                            .smoothness_and_barrier = true, .warp = true}, 412);
}

TEST(Global_warp_move_stationarity, a_wrong_age_jacobian_is_detected) {
  auto wrong = run_scale_stationarity(scale_chains(), 40,
                                      {.tips = one_date_tips(), .skygrid_x = staircase_knots(), .warp = true}, 411,
                                      Scale_error::uniform_age_jacobian);
  print("control: warp with the uniform scaling's age Jacobian", wrong);
  EXPECT_GT(wrong.max_abs_z(), 5.0);
}

// The ratio form of the move (anchors at the oldest sample below each node; optionally at calibrated nodes)
namespace {
constexpr auto k_ratio = Run::Global_scale_anchors::ratio;
constexpr auto k_ratio_cal = Run::Global_scale_anchors::ratio_with_calibrations;
auto scale_cals() -> std::vector<Ref_calibration> {
  return {{.name = "clade", .taxa = {"S0", "S1", "S3"}, .density = Ref_density::uniform, .a = 0.5, .b = 5.0},
          {.name = "root", .density = Ref_density::uniform, .a = 3.0, .b = 9.0}};
}
}  // namespace

TEST(Ratio_root_move_stationarity, one_date_exponential_free_topology) {
  check_scale_stationarity("ratio, one date, exponential", {.tips = one_date_tips(), .anchors = k_ratio}, 411);
}

TEST(Ratio_root_move_stationarity, dated_exponential_free_topology) {
  check_scale_stationarity("ratio, dated, exponential", {.tips = dated_tips(), .anchors = k_ratio}, 412);
}

TEST(Ratio_root_move_stationarity, dated_staircase_skygrid) {
  check_scale_stationarity("ratio, dated, staircase",
                           {.tips = dated_tips(), .skygrid_x = staircase_knots(), .anchors = k_ratio}, 413);
}

TEST(Ratio_root_move_stationarity, dated_skygrid_with_sampled_smoothness_and_barrier) {
  check_scale_stationarity("ratio, dated, staircase, smoothness sampled, barrier",
                           {.tips = dated_tips(), .skygrid_x = staircase_knots(), .smoothness_and_barrier = true,
                            .anchors = k_ratio}, 417);
}

TEST(Ratio_root_move_stationarity, dated_exponential_with_calibrations) {
  check_scale_stationarity("ratio, dated, calibrated", {.tips = dated_tips(), .cals = scale_cals(), .anchors = k_ratio},
                           415);
}

TEST(Ratio_root_move_stationarity, dated_exponential_with_calibrations_as_anchors) {
  check_scale_stationarity("ratio, dated, calibrated anchors",
                           {.tips = dated_tips(), .cals = scale_cals(), .anchors = k_ratio_cal}, 418);
}

TEST(Ratio_root_move_stationarity, dated_exponential_on_several_parts) {
  auto tips = std::vector<double>{0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
  check_scale_stationarity("ratio, dated, three parts", {.tips = tips, .threshold = true, .anchors = k_ratio}, 416);
}

// The local ratio move, given most of the weight of the local mix (the other moves add up to 32), without the joint
// time-scale move
namespace {
auto twelve_dated_tips() -> std::vector<double> {
  return {0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -250.0, -250.0, -400.0, -600.0, -600.0, -800.0};
}
}  // namespace

TEST(Local_ratio_move_stationarity, one_date_exponential_free_topology) {
  check_scale_stationarity("local ratio, one date", {.tips = one_date_tips(), .scale_move = false,
                                                     .local_ratio_weight = 60.0}, 421);
}

TEST(Local_ratio_move_stationarity, dated_exponential_free_topology) {
  check_scale_stationarity("local ratio, dated", {.tips = dated_tips(), .scale_move = false,
                                                  .local_ratio_weight = 60.0}, 422);
}

TEST(Local_ratio_move_stationarity, dated_staircase_skygrid) {
  check_scale_stationarity("local ratio, dated, staircase",
                           {.tips = dated_tips(), .skygrid_x = staircase_knots(), .scale_move = false,
                            .local_ratio_weight = 60.0}, 423);
}

TEST(Local_ratio_move_stationarity, dated_exponential_with_calibrations) {
  check_scale_stationarity("local ratio, dated, calibrated",
                           {.tips = dated_tips(), .cals = scale_cals(), .scale_move = false,
                            .local_ratio_weight = 60.0}, 425);
}

TEST(Local_ratio_move_stationarity, dated_exponential_with_calibrations_as_anchors) {
  check_scale_stationarity("local ratio, dated, calibrated anchors",
                           {.tips = dated_tips(), .cals = scale_cals(), .scale_move = false,
                            .local_ratio_weight = 60.0, .local_ratio_anchor_calibrated = true}, 428);
}

TEST(Local_ratio_move_stationarity, dated_exponential_on_three_parts_with_calibrations) {
  check_scale_stationarity("local ratio, dated, three parts, calibrated",
                           {.tips = twelve_dated_tips(), .cals = scale_cals(), .threshold = true, .scale_move = false,
                            .local_ratio_weight = 60.0}, 426);
}

TEST(Local_ratio_move_stationarity, together_with_the_ratio_root_move_on_three_parts) {
  check_scale_stationarity("local ratio + ratio root move, dated, three parts, calibrated",
                           {.tips = twelve_dated_tips(), .cals = scale_cals(), .threshold = true, .anchors = k_ratio,
                            .local_ratio_weight = 30.0}, 427);
}

// Node-age HMC trajectories in every global step (6.2 d), and trajectories alone with nothing else moving (6.2 e)
TEST(Node_hmc_stationarity, one_date_exponential) {
  check_scale_stationarity("node HMC, one date", {.tips = one_date_tips(), .scale_move = false, .node_hmc = 2}, 431);
}

TEST(Node_hmc_stationarity, dated_exponential_with_calibrations) {
  check_scale_stationarity("node HMC, dated, calibrated", {.tips = dated_tips(), .cals = scale_cals(),
                                                           .scale_move = false, .node_hmc = 2}, 432);
}

TEST(Node_hmc_stationarity, dated_staircase_skygrid) {
  check_scale_stationarity("node HMC, dated, staircase", {.tips = dated_tips(), .skygrid_x = staircase_knots(),
                                                          .scale_move = false, .node_hmc = 2}, 433);
}

TEST(Node_hmc_stationarity, twenty_dated_tips_with_calibrations_on_three_parts) {
  auto tips = twelve_dated_tips();
  for (auto i = 0; i != 8; ++i) { tips.push_back(-50.0 * i); }
  check_scale_stationarity("node HMC, 20 dated tips, three parts, calibrated",
                           {.tips = tips, .cals = scale_cals(), .threshold = true, .scale_move = false, .node_hmc = 2},
                           434);
}

// Node-age HMC trajectories in every global step with long-range regrafts at every batch boundary
TEST(Node_hmc_stationarity, with_long_range_regrafts_dated_with_calibrations) {
  check_scale_stationarity("node HMC with long-range regrafts, dated, calibrated",
                           {.tips = dated_tips(), .cals = scale_cals(), .scale_move = false, .node_hmc = 2,
                            .long_range_regrafts = 2}, 435);
}

TEST(Node_hmc_stationarity, with_long_range_regrafts_twenty_dated_tips_staircase_on_three_parts) {
  auto tips = twelve_dated_tips();
  for (auto i = 0; i != 8; ++i) { tips.push_back(-50.0 * i); }
  check_scale_stationarity("node HMC with long-range regrafts, 20 dated tips, staircase, three parts",
                           {.tips = tips, .skygrid_x = staircase_knots(), .threshold = true, .scale_move = false,
                            .node_hmc = 2, .long_range_regrafts = 2}, 436);
}

// Long-range regrafts that may change the root (removing it, or joining above it)
TEST(Long_range_cross_root_stationarity, dated_with_calibrations) {
  check_scale_stationarity("long-range regrafts across the root, dated, calibrated",
                           {.tips = dated_tips(), .cals = scale_cals(), .scale_move = false, .long_range_regrafts = 2,
                            .lr_cross_root = true}, 441);
}

TEST(Long_range_cross_root_stationarity, twenty_dated_tips_staircase_on_three_parts) {
  auto tips = twelve_dated_tips();
  for (auto i = 0; i != 8; ++i) { tips.push_back(-50.0 * i); }
  check_scale_stationarity("long-range regrafts across the root, 20 dated tips, staircase, three parts",
                           {.tips = tips, .skygrid_x = staircase_knots(), .threshold = true, .scale_move = false,
                            .long_range_regrafts = 2, .lr_cross_root = true}, 442);
}

// Long-range regrafts and local block updates due at every boundary, in either order
TEST(Boundary_order_stationarity, lr_first) {
  check_scale_stationarity("long-range regrafts then local blocks, dated, calibrated",
                           {.tips = dated_tips(), .cals = scale_cals(), .scale_move = false, .long_range_regrafts = 2,
                            .local_block_every = 1, .boundary_order = Run::Boundary_move_order::lr_first}, 437);
}

TEST(Boundary_order_stationarity, block_first) {
  check_scale_stationarity("local blocks then long-range regrafts, dated, calibrated",
                           {.tips = dated_tips(), .cals = scale_cals(), .scale_move = false, .long_range_regrafts = 2,
                            .local_block_every = 1, .boundary_order = Run::Boundary_move_order::block_first}, 438);
}

TEST(Boundary_order_stationarity, lr_first_staircase_on_three_parts) {
  auto tips = twelve_dated_tips();
  for (auto i = 0; i != 8; ++i) { tips.push_back(-50.0 * i); }
  check_scale_stationarity("long-range regrafts then local blocks, 20 dated tips, staircase, three parts",
                           {.tips = tips, .skygrid_x = staircase_knots(), .threshold = true, .scale_move = false,
                            .long_range_regrafts = 2, .local_block_every = 1,
                            .boundary_order = Run::Boundary_move_order::lr_first}, 440);
}

TEST(Boundary_order_stationarity, block_first_staircase_on_three_parts) {
  auto tips = twelve_dated_tips();
  for (auto i = 0; i != 8; ++i) { tips.push_back(-50.0 * i); }
  check_scale_stationarity("local blocks then long-range regrafts, 20 dated tips, staircase, three parts",
                           {.tips = tips, .skygrid_x = staircase_knots(), .threshold = true, .scale_move = false,
                            .long_range_regrafts = 2, .local_block_every = 1,
                            .boundary_order = Run::Boundary_move_order::block_first}, 439);
}

// The mutational-history operators together with the moves of the efficiency arms: exact correction, threshold
// partition on three parts, one calibration that requires a clade, the ratio root move between batches
namespace {
auto one_clade_calibration() -> std::vector<Ref_calibration> {
  return {{.name = "clade", .taxa = {"S0", "S1", "S3"}, .density = Ref_density::uniform, .a = 0.5, .b = 5.0}};
}
auto twenty_dated_tips() -> std::vector<double> {
  auto tips = twelve_dated_tips();
  for (auto i = 0; i != 8; ++i) { tips.push_back(-50.0 * i); }
  return tips;
}
}  // namespace

TEST(History_operator_stationarity, twelve_tips_three_parts_calibrated_c1_c2_c3_and_the_marginal_node_time_move) {
  check_scale_stationarity("C1 + C2 + serial C3 + 6b + ratio root move, 12 dated tips, three parts, calibrated",
                           {.tips = twelve_dated_tips(), .cals = one_clade_calibration(), .threshold = true,
                            .anchors = k_ratio, .history_gibbs_weight = 15.0, .site_refreshes = 16,
                            .marginal_node_time_weight = 7.5}, 451);
}

TEST(History_operator_stationarity, twenty_tips_three_parts_calibrated_parallel_c3_with_variable_site_weights) {
  check_scale_stationarity("C1 + C2 + parallel C3 (variable-site weights) + 6b + ratio moves + node HMC, 20 dated "
                           "tips, three parts, calibrated",
                           {.tips = twenty_dated_tips(), .cals = one_clade_calibration(), .threshold = true,
                            .anchors = k_ratio, .local_ratio_weight = 7.5, .node_hmc = 2, .history_gibbs_weight = 15.0,
                            .site_refreshes = 16, .parallel_refresh = true, .variable_site_weights = true,
                            .marginal_node_time_weight = 7.5}, 452);
}

TEST(History_operator_stationarity, whole_site_refreshes_alone_keep_the_history_distribution) {
  check_scale_stationarity("parallel C3 alone with the clock and population moves, 12 dated tips, three parts",
                           {.tips = twelve_dated_tips(), .cals = one_clade_calibration(), .threshold = true,
                            .scale_move = false, .site_refreshes = 32, .parallel_refresh = true}, 453);
}

namespace {

// A calibrated 20-tip genealogy with a JC history at 300 sites, and a run on three threshold parts
auto history_test_run(ctpl::thread_pool& pool, uint32_t seed, double mu = 2e-5) -> std::unique_ptr<Run> {
  auto g = std::mt19937_64{seed};
  auto c = Chain_config{.pop = std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 0.0), .t_step = 0.05 * k_n0,
                        .parts = 3, .batch = 30, .threshold = true};
  auto cals = one_clade_calibration();
  auto tree = ref_calibrated_draw(twenty_dated_tips(), c, cals, g).first;
  add_random_mutations(tree, 300, mu * 300, g);
  c.calibrations = parse_ref_calibrations(cals);
  auto run = make_run(pool, tree, seed, c);
  run->set_mu(mu);
  run->set_mu_move_enabled(true);
  run->set_mu_prior_alpha(8.0);
  run->set_mu_prior_beta(8.0 / mu);
  return run;
}

auto state_string(const Run& run) -> std::string {
  auto state = topology_signature(run.tree()) + absl::StrFormat(" mu %.17g", run.mu());
  for (const auto& node : index_order_traversal(run.tree())) {
    state += absl::StrFormat(" %.17g", run.tree().at(node).t);
    for (const auto& m : run.tree().at(node).mutations) {
      state += absl::StrFormat(" %d%c%c%.17g", m.site, to_char(m.from), to_char(m.to), m.t);
    }
  }
  return state;
}

}  // namespace

TEST(History_operator_parallel_refresh, the_number_of_threads_does_not_change_the_chain) {
  for (auto weights : {Run::Site_refresh_weights::uniform, Run::Site_refresh_weights::alignment_variable}) {
    auto states = std::vector<std::string>{};
    auto refreshed = std::vector<int64_t>{};
    auto expected = 0.0;
    for (auto threads : {1, 2, 5, 8}) {
      auto pool = ctpl::thread_pool{threads};
      auto run = history_test_run(pool, 61);
      run->set_history_gibbs_weight(15.0);
      run->set_marginal_node_time_weight(7.5);
      run->set_site_history_refreshes_per_global_move(24);
      run->set_site_history_refresh_parallel(true);
      run->set_site_history_refresh_weights(weights, 0.25);
      run->do_mcmc_steps(30 * 200);
      states.push_back(state_string(*run));
      refreshed.push_back(run->history_gibbs_stats().site_refreshes);
      if (threads == 1) {
        // A parallel refresh draws 24 sites and refreshes each distinct one once, so a global move refreshes
        // sum_l 1 - (1 - p_l)^24 sites on average, with p_l the chance of drawing site l
        auto L = run->tree().num_sites();
        auto V = std::ssize(run->alignment_variable_sites());
        auto is_variable = std::vector<bool>(L, false);
        for (auto l : run->alignment_variable_sites()) { is_variable[l] = true; }
        auto uniform_part = (weights == Run::Site_refresh_weights::uniform || V == 0) ? 1.0 : 0.25;
        expected = 0.0;
        for (auto l = 0; l != L; ++l) {
          auto p = uniform_part / L + (is_variable[l] ? (1.0 - uniform_part) / V : 0.0);
          expected += 200 * (1.0 - std::pow(1.0 - p, 24));
        }
      }
    }
    // The count varies by about 0.5% between random streams; 5% below the mean means the refresh did not run
    EXPECT_GT(refreshed[0], 0.95 * expected);
    for (auto i = 1; i != std::ssize(states); ++i) {
      EXPECT_EQ(states[i], states[0]) << i;
      EXPECT_EQ(refreshed[i], refreshed[0]);
    }
  }
}

// Serial and parallel C3 sample the same conditional distribution of the histories at a fixed genealogy and fixed
// parameters: 3,000 independent replicates of 30 global steps of C3 alone from one start, the total number of
// mutations and the number at five sites compared by a two-sample chi-squared test
TEST(History_operator_parallel_refresh, serial_and_parallel_refreshes_sample_the_same_histories) {
  auto pool = ctpl::thread_pool{4};
  auto start = history_test_run(pool, 62, 1e-4);
  auto tree0 = start->tree();
  auto L = tree0.num_sites();
  auto sampler = Site_history_sampler{start->evo()};
  auto g = std::mt19937_64{63};
  auto record = [&](const Phylo_tree& tree, std::vector<int>& total,
                    std::vector<std::map<std::string, int>>& per_site) {
    auto n = 0;
    auto at = std::vector<int>(5, 0);
    for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
      if (node == tree.root) { continue; }
      for (const auto& m : tree.at(node).mutations) {
        ++n;
        if (m.site < 5) { ++at[m.site]; }
      }
    }
    total.push_back(n);
    for (auto l = 0; l != 5; ++l) { ++per_site[l][absl::StrCat(std::min(at[l], 4))]; }
  };
  auto serial_n = std::vector<int>{}, parallel_n = std::vector<int>{};
  auto serial_site = std::vector<std::map<std::string, int>>(5), parallel_site = std::vector<std::map<std::string, int>>(5);
  for (auto rep = 0; rep != 3000; ++rep) {
    auto serial = tree0, parallel = tree0;
    for (auto step = 0; step != 30; ++step) {
      for (auto i = 0; i != 8; ++i) {
        gibbs_refresh_site_history(serial, static_cast<Site_index>(g() % L), sampler, g);
      }
      auto sites = std::vector<Site_index>{};
      for (auto i = 0; i != 8; ++i) { sites.push_back(static_cast<Site_index>(g() % L)); }
      std::ranges::sort(sites);
      sites.erase(std::ranges::unique(sites).begin(), sites.end());
      auto plans = std::vector<Site_refresh_plan>{};
      for (auto l : sites) {
        auto gen = std::mt19937{static_cast<uint32_t>(g())};
        plans.push_back(plan_site_history_refresh(parallel, l, sampler, gen));
      }
      apply_site_history_refreshes(parallel, plans);
    }
    record(serial, serial_n, serial_site);
    record(parallel, parallel_n, parallel_site);
  }
  // The total in ten bins at the deciles of the pooled sample
  auto pooled = serial_n;
  pooled.insert(pooled.end(), parallel_n.begin(), parallel_n.end());
  std::ranges::sort(pooled);
  auto edges = std::vector<int>{};
  for (auto k = 1; k != 10; ++k) { edges.push_back(pooled[k * std::ssize(pooled) / 10]); }
  auto bin = [&](const std::vector<int>& ns) {
    auto out = std::map<std::string, int>{};
    for (auto n : ns) { ++out[absl::StrCat(std::ranges::upper_bound(edges, n) - edges.begin())]; }
    return out;
  };
  std::cerr << absl::StreamFormat("C3 serial vs parallel: mean total mutations %.2f vs %.2f\n",
                                  std::accumulate(serial_n.begin(), serial_n.end(), 0.0) / std::ssize(serial_n),
                                  std::accumulate(parallel_n.begin(), parallel_n.end(), 0.0) / std::ssize(parallel_n));
  auto [chi2, df] = two_sample_chi2(bin(serial_n), bin(parallel_n));
  std::cerr << absl::StreamFormat("C3 serial vs parallel: total mutations chi2 %.1f (df %d, gate %.1f)\n", chi2, df,
                                  chi2_gate(df));
  EXPECT_LT(chi2, chi2_gate(df));
  for (auto l = 0; l != 5; ++l) {
    auto [c2, d] = two_sample_chi2(serial_site[l], parallel_site[l]);
    std::cerr << absl::StreamFormat("  site %d: chi2 %.1f (df %d)\n", l, c2, d);
    if (d > 0) { EXPECT_LT(c2, chi2_gate(d)) << "site " << l; }
  }
}

// The variable sites, against the tip states read one by one, leaving out tips at which the site is missing
TEST(History_operator_parallel_refresh, the_variable_sites_are_those_where_the_tips_differ) {
  auto pool = ctpl::thread_pool{1};
  auto run = history_test_run(pool, 64);
  const auto& tree = std::as_const(*run).tree();
  auto want = std::vector<Site_index>{};
  for (auto l = Site_index{0}; l != tree.num_sites(); ++l) {
    auto states = std::set<Real_seq_letter>{};
    for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
      if (not tree.at(node).is_tip() || is_site_missing_at(tree, node, l)) { continue; }
      states.insert(calc_site_state_at(tree, tree.node_loc(node), l));
    }
    if (std::ssize(states) >= 2) { want.push_back(l); }
  }
  EXPECT_EQ(run->alignment_variable_sites(), want);
  EXPECT_GT(std::ssize(want), 20);
  EXPECT_LT(std::ssize(want), tree.num_sites());
  EXPECT_THROW(run->set_site_history_refresh_weights(Run::Site_refresh_weights::alignment_variable, 0.0),
               std::invalid_argument);
  EXPECT_THROW(run->set_site_history_refresh_weights(Run::Site_refresh_weights::alignment_variable, 1.5),
               std::invalid_argument);
  // The mixture: with a uniform fraction of 0.25, about 75% of the draws (plus the variable share of the uniform
  // draws) are variable sites
  run->set_site_history_refreshes_per_global_move(20000);
  run->set_site_history_refresh_weights(Run::Site_refresh_weights::alignment_variable, 0.25);
  auto draws = run->draw_site_history_refresh_sites();
  auto variable = 0;
  for (auto l : draws) { if (std::ranges::binary_search(want, l)) { ++variable; } }
  auto p = 0.75 + 0.25 * static_cast<double>(std::ssize(want)) / tree.num_sites();
  EXPECT_NEAR(static_cast<double>(variable) / std::ssize(draws), p, 5.0 * std::sqrt(p * (1 - p) / std::ssize(draws)));
}

// The mutation-flux diagnostics: the net changes add up to the change in the number of mutations, the moves that keep
// every branch's mutation count never change it (not the branch reform: at a child of the root it calls the SPR core
// and redraws the histories next to the root), and turning the diagnostics on does not change the chain
TEST(History_operator_parallel_refresh, the_mutation_flux_adds_up_and_changes_nothing) {
  auto states = std::vector<std::string>{};
  for (auto flux : {false, true}) {
    auto pool = ctpl::thread_pool{3};
    auto run = history_test_run(pool, 65, 1e-4);
    run->set_history_gibbs_weight(15.0);
    run->set_site_history_refreshes_per_global_move(8);
    run->set_ratio_move_weight(7.5);
    run->set_mutation_flux_enabled(flux);
    run->do_mcmc_steps(0);
    auto before = run->calc_cur_num_muts();
    run->do_mcmc_steps(30 * 100);
    states.push_back(state_string(*run));
    if (not flux) { continue; }
    auto net = run->global_mutation_flux().site_refresh_net_delta;
    for (const auto& counts : run->move_counts()) { net += counts.num_muts_net_delta; }
    EXPECT_EQ(net, run->calc_cur_num_muts() - before);
    EXPECT_EQ(run->global_mutation_flux().other_abs_delta, 0);
    for (auto kind : {Move_kind::inner_node_displace, Move_kind::tip_displace, Move_kind::ratio}) {
      EXPECT_EQ(run->move_counts()[static_cast<int>(kind)].num_muts_abs_delta, 0) << static_cast<int>(kind);
    }
    for (auto kind : {Move_kind::inner_node_displace, Move_kind::ratio}) {  // the tips here have fixed dates
      EXPECT_GT(run->move_counts()[static_cast<int>(kind)].accepted, 0) << static_cast<int>(kind);
    }
    EXPECT_GT(run->global_mutation_flux().site_refresh_steps_changed, 0);
  }
  EXPECT_EQ(states[0], states[1]);
}

TEST(Node_hmc_stationarity, trajectories_alone_one_date_exponential) {
  check_scale_stationarity("node HMC alone, one date", {.tips = one_date_tips(), .scale_move = false,
                                                         .node_hmc_only = true}, 435);
}

TEST(Node_hmc_stationarity, trajectories_alone_dated_with_calibrations) {
  check_scale_stationarity("node HMC alone, dated, calibrated", {.tips = dated_tips(), .cals = scale_cals(),
                                                                  .scale_move = false, .node_hmc_only = true}, 436);
}

TEST(Node_hmc_stationarity, trajectories_alone_dated_log_linear_skygrid) {
  check_scale_stationarity("node HMC alone, dated, log-linear",
                           {.tips = dated_tips(), .skygrid_x = staircase_knots(), .type = Type::k_log_linear,
                            .scale_move = false, .node_hmc_only = true}, 437);
}

// Prior recovery (6.2 c): without mutations and with a negligible clock rate the posterior is the Kingman prior.
// Chains start from exact draws and take only node-age HMC trajectories; the final root age is compared with exact
// draws (two-sample Kolmogorov-Smirnov) and the last coalescent interval with its exponential law (one-sample).
namespace {
auto kolmogorov_p(double d, double effective_n) -> double {
  auto sqrt_n = std::sqrt(effective_n);
  auto lambda = (sqrt_n + 0.12 + 0.11 / sqrt_n) * d;
  auto p = 0.0;
  for (auto k = 1; k != 200; ++k) { p += 2.0 * ((k % 2) ? 1.0 : -1.0) * std::exp(-2.0 * k * k * lambda * lambda); }
  return std::clamp(p, 0.0, 1.0);
}

auto check_node_hmc_prior_recovery(int num_tips, uint64_t seed) -> void {
  auto chains = estd::is_debug_enabled ? 100 : 1500;
  auto pop = std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 0.0);
  auto c = Chain_config{.pop = pop, .t_step = 0.05 * k_n0};
  auto pool = ctpl::thread_pool{1};
  auto g = std::mt19937_64{seed};
  auto uniform = std::uniform_real_distribution<double>{0.0, 1.0};
  auto root_ages = std::vector<double>{}, last_intervals = std::vector<double>{};
  auto proposed = 0, accepted = 0;
  for (auto chain = 0; chain != chains; ++chain) {
    auto tree = ref_kingman_tree(std::vector<double>(num_tips, 0.0), *pop, g);
    auto run = make_run(pool, tree, static_cast<uint32_t>(g()), c);
    for (auto k = 0; k != 30; ++k) {
      auto dt = std::exponential_distribution<double>{100.0 / (2.0 * std::numbers::pi)}(g);
      auto momenta = std::vector<double>(std::ssize(run->tree()) + 4);
      for (auto& p : momenta) { p = std::normal_distribution<double>{}(g); }
      ++proposed;
      accepted += run->node_hmc_move_with(dt, momenta, uniform(g)).accepted ? 1 : 0;
    }
    auto ages = std::vector<double>{};
    for (const auto& node : index_order_traversal(run->tree())) {
      if (not run->tree().at(node).is_tip()) { ages.push_back(-run->tree().at(node).t); }
    }
    std::ranges::sort(ages);
    root_ages.push_back(ages.back());
    last_intervals.push_back(ages.back() - ages[ages.size() - 2]);
  }

  auto reference = std::vector<double>{};
  for (auto i = 0; i != 100000; ++i) {
    auto age = 0.0;
    for (auto k = 2; k <= num_tips; ++k) { age += std::exponential_distribution<double>{k * (k - 1) / (2.0 * k_n0)}(g); }
    reference.push_back(age);
  }
  std::ranges::sort(root_ages);
  std::ranges::sort(reference);
  auto d_root = 0.0;
  for (auto i = size_t{0}, j = size_t{0}; i != root_ages.size() || j != reference.size();) {
    if (j == reference.size() || (i != root_ages.size() && root_ages[i] <= reference[j])) { ++i; } else { ++j; }
    d_root = std::max(d_root, std::abs(static_cast<double>(i) / std::ssize(root_ages)
                                       - static_cast<double>(j) / std::ssize(reference)));
  }
  auto p_root = kolmogorov_p(d_root, 1.0 / (1.0 / root_ages.size() + 1.0 / reference.size()));

  std::ranges::sort(last_intervals);
  auto d_last = 0.0;
  for (auto i = size_t{0}; i != last_intervals.size(); ++i) {
    auto cdf = 1.0 - std::exp(-last_intervals[i] / k_n0);
    d_last = std::max({d_last, std::abs(cdf - static_cast<double>(i) / last_intervals.size()),
                       std::abs(cdf - static_cast<double>(i + 1) / last_intervals.size())});
  }
  auto p_last = kolmogorov_p(d_last, static_cast<double>(last_intervals.size()));
  std::cerr << absl::StreamFormat("PRIOR %d tips: root age KS p %.4f, last interval KS p %.4f, HMC acceptance %.3f\n",
                                  num_tips, p_root, p_last, static_cast<double>(accepted) / proposed);
  EXPECT_GT(p_root, 1e-3);
  EXPECT_GT(p_last, 1e-3);
  EXPECT_GT(accepted, proposed / 10);
}
}  // namespace

TEST(Node_hmc_prior_recovery, ten_tips) { check_node_hmc_prior_recovery(10, 441); }

TEST(Node_hmc_prior_recovery, fifty_tips) { check_node_hmc_prior_recovery(50, 442); }

TEST(Ratio_root_move_stationarity, a_missing_root_term_of_the_jacobian_is_detected) {
  auto wrong = run_scale_stationarity(scale_chains(), 40, {.tips = dated_tips(), .anchors = k_ratio}, 412,
                                      Scale_error::ratio_without_the_root_term);
  print("control: ratio move without the Jacobian term of eta", wrong);
  if (not estd::is_debug_enabled) { EXPECT_GT(wrong.max_abs_z(), 5.0); }
}

TEST(Global_scale_move_stationarity, a_wrong_jacobian_is_detected) {
  // The bias of leaving mu out of the Jacobian is small: with the chains of the stationarity tests
  // the largest |z| is about 6 with libstdc++ and between 3.5 and 5 with libc++ and Emscripten, whose
  // random distributions draw differently.  Six times as many chains make it about 2.4 times larger.
  auto without_rate = run_scale_stationarity(6 * scale_chains(), 40, {.tips = dated_tips()}, 402,
                                             Scale_error::rate_not_in_the_jacobian);
  print("control: mu left out of the Jacobian", without_rate);
  auto uniform_mutations = run_scale_stationarity(scale_chains(), 40, {.tips = dated_tips()}, 402,
                                                  Scale_error::one_factor_per_mutation);
  print("control: s per mutation although samples have dates", uniform_mutations);
  if (not estd::is_debug_enabled) {
    EXPECT_GT(without_rate.max_abs_z(), 5.0);
    EXPECT_GT(uniform_mutations.max_abs_z(), 5.0);
  }
}

}  // namespace delphy
