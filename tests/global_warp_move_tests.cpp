#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <vector>

#include <Eigen/Dense>
#include "ctpl_stl.h"

#include "api.h"
#include "calibration.h"
#include "phylo_tree.h"
#include "phylo_tree_calc.h"
#include "pop_model.h"
#include "run.h"

namespace delphy {

namespace {

constexpr auto k_n0 = 1000.0;  // days
constexpr auto k_sites = 120;
constexpr auto k_mu = 2e-4;    // per site per day

// Kingman tree, all tips at t = 0, Jukes-Cantor mutations along the branches
auto make_tree_with_mutations(int num_tips, uint64_t seed) -> Phylo_tree {
  auto g = std::mt19937_64{seed};
  auto tree = Phylo_tree{2 * num_tips - 1};
  tree.ref_sequence = Real_sequence(k_sites, Real_seq_letter::A);
  auto active = std::vector<Node_index>{};
  for (auto i = 0; i != num_tips; ++i) {
    tree.at(i).t = tree.at(i).t_min = tree.at(i).t_max = 0.0;
    tree.at(i).name = "S" + std::to_string(i);
    active.push_back(i);
  }
  auto age = 0.0;
  auto next = num_tips;
  while (std::ssize(active) > 1) {
    auto k = static_cast<double>(std::ssize(active));
    age += std::exponential_distribution<double>{k * (k - 1) / 2.0 / k_n0}(g);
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
        tree.at(c).mutations.push_back(Mutation{static_cast<Real_seq_letter>(st[site]), site, static_cast<Real_seq_letter>(to), tm});
        st[site] = to;
      }
      stack.push_back({c, std::move(st)});
    }
  }
  return tree;
}

// Staircase knots inside the span of the tree (the root lies beyond the oldest knot)
auto skygrid_for(const Phylo_tree& tree, bool constant) -> std::shared_ptr<Skygrid_pop_model> {
  auto root_age = -tree.at(tree.root).t;
  auto x = std::vector<double>{};
  auto gamma = std::vector<double>{};
  const auto M = 6;
  for (auto k = 0; k <= M; ++k) {
    x.push_back(-0.7 * root_age * (M - k) / M);
    gamma.push_back(constant ? std::log(k_n0) : std::log(k_n0) + 0.6 * std::sin(1.3 * k));
  }
  return std::make_shared<Skygrid_pop_model>(x, gamma, Skygrid_pop_model::Type::k_staircase);
}

auto calibration_config(const Phylo_tree& tree) -> std::string {
  auto cfg = std::ostringstream{};
  cfg.precision(17);
  auto age_years = -tree.at(tree.root).t / 365.0;
  cfg << "version 1\n\ncalibration root\n  taxa all\n  age_units years_bp\n  age_reference_year 2020\n"
      << "  distribution normal\n  mean " << age_years * 1.05 << "\n  stddev " << age_years * 0.2 << "\nend\n";
  return cfg.str();
}

// A run the move supports: one sample date, staircase Skygrid, sampled rate, exact correction on a pinned grid
auto make_run(ctpl::thread_pool& pool, const Phylo_tree& tree, uint32_t seed, bool constant_pop = false,
              bool calibrated = true, const Phylo_tree* calibrated_on = nullptr) -> std::unique_ptr<Run> {
  auto t_step = k_n0 / 20.0;
  auto run = std::make_unique<Run>(pool, std::mt19937{seed}, seed, tree, t_step);
  run->set_pop_model(skygrid_for(tree, constant_pop));
  run->set_mu(k_mu);
  run->set_hky_kappa(1.0);
  run->set_hky_pi({0.25, 0.25, 0.25, 0.25});
  run->set_mu_prior_alpha(20.0);
  run->set_mu_prior_beta(20.0 / k_mu);
  run->set_alpha_move_enabled(false);
  run->set_local_moves_per_global_move(200);
  run->set_topology_moves_enabled(false);
  run->set_coal_prior_fixed_t_step(t_step);
  run->set_exact_coalescent_correction(true);
  if (calibrated) {
    auto is = std::istringstream{calibration_config(calibrated_on != nullptr ? *calibrated_on : tree)};
    run->set_calibrations(read_calibration_config(is));
  }
  return run;
}

// A fresh run built from another run's tree, rate and population curve, with the calibration of `calibrated_on`
auto rebuilt(ctpl::thread_pool& pool, const Run& source, uint32_t seed, const Phylo_tree& calibrated_on)
    -> std::unique_ptr<Run> {
  auto run = make_run(pool, source.tree(), seed, false, true, &calibrated_on);
  run->set_mu(source.mu());
  run->set_pop_model(std::make_shared<Skygrid_pop_model>(static_cast<const Skygrid_pop_model&>(source.pop_model())));
  return run;
}

auto tree_length(const Phylo_tree& tree) -> double {
  auto T = 0.0;
  for (auto v = 0; v != std::ssize(tree); ++v) { if (v != tree.root) { T += tree.at(v).t - tree.at_parent_of(v).t; } }
  return T;
}

auto normalized(ctpl::thread_pool& pool, const Phylo_tree& tree, uint32_t seed, bool constant_pop = false)
    -> std::unique_ptr<Run> {
  auto run = make_run(pool, tree, seed, constant_pop);
  run->global_warp_move_with(0.0, 0.0);  // folds any mutation above the root into the reference; changes nothing else
  return run;
}

}  // namespace

TEST(Global_warp_move, off_by_default_draws_nothing_and_changes_nothing) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree_with_mutations(10, 3);
  auto a = make_run(pool, tree, 5);
  auto b = make_run(pool, tree, 5);
  EXPECT_FALSE(a->global_warp_move_enabled());
  b->set_global_warp_move_enabled(true);
  b->set_global_warp_move_enabled(false);
  for (auto i = 0; i != 10; ++i) {
    a->do_mcmc_steps(200);
    b->do_mcmc_steps(200);
    ASSERT_EQ(a->log_posterior(), b->log_posterior()) << i;
    ASSERT_EQ(a->mu(), b->mu()) << i;
  }
  EXPECT_EQ(b->global_warp_moves_proposed(), 0);
}

// The map keeps the intensity accumulated before every node, keeps mu T, and its ratio equals the posterior difference
// of freshly built runs plus a Jacobian reconstructed here from the model's own functions
TEST(Global_warp_move, ratio_equals_an_independent_reconstruction) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree_with_mutations(16, 11);
  for (auto u : {-0.3, -0.05, -0.002, 0.002, 0.05, 0.3}) {
    auto run = normalized(pool, tree, 7);
    const auto old_tree = run->tree();
    const auto old_mu = run->mu();
    const auto old_pop = Skygrid_pop_model{static_cast<const Skygrid_pop_model&>(run->pop_model())};
    const auto old_post = rebuilt(pool, *run, 1, tree)->log_posterior();
    auto result = run->global_warp_move_with(u, 0.0);
    ASSERT_TRUE(result.accepted) << u;
    const auto& new_tree = run->tree();
    const auto t_ref = calc_max_tip_time(old_tree);
    auto log_jac = 0.0;
    auto crossings = 0;
    for (auto v = 0; v != std::ssize(old_tree); ++v) {
      if (old_tree.at(v).is_tip()) { ASSERT_EQ(new_tree.at(v).t, old_tree.at(v).t); continue; }
      auto t0 = old_tree.at(v).t, t1 = new_tree.at(v).t;
      EXPECT_NEAR(old_pop.intensity_integral(t1, t_ref), std::exp(u) * old_pop.intensity_integral(t0, t_ref),
                  1e-10 * old_pop.intensity_integral(t1, t_ref)) << u << " " << v;
      log_jac += u + old_pop.log_N(t1) - old_pop.log_N(t0);
      if (old_pop.log_N(t1) != old_pop.log_N(t0)) { ++crossings; }
    }
    auto T0 = tree_length(old_tree), T1 = tree_length(new_tree);
    EXPECT_NEAR(run->mu() * T1, old_mu * T0, 1e-12 * old_mu * T0);
    EXPECT_NEAR(result.delta_log_T, std::log(T1 / T0), 1e-12);
    log_jac += std::log(T0 / T1);
    for (auto v = 0; v != std::ssize(old_tree); ++v) {
      if (v == old_tree.root) { continue; }
      auto L0 = old_tree.at(v).t - old_tree.at_parent_of(v).t;
      auto L1 = new_tree.at(v).t - new_tree.at_parent_of(v).t;
      log_jac += std::ssize(old_tree.at(v).mutations) * std::log(L1 / L0);
      for (auto k = 0; k != std::ssize(old_tree.at(v).mutations); ++k) {
        auto f0 = (old_tree.at(v).t - old_tree.at(v).mutations[k].t) / L0;
        auto f1 = (new_tree.at(v).t - new_tree.at(v).mutations[k].t) / L1;
        EXPECT_NEAR(f0, f1, 1e-9) << "relative position of a mutation";
      }
    }
    auto new_post = rebuilt(pool, *run, 2, tree)->log_posterior();
    EXPECT_NEAR(result.log_jacobian, log_jac, 1e-9 * (1 + std::abs(log_jac))) << u;
    EXPECT_NEAR(result.log_alpha, new_post - old_post + log_jac, 1e-7 * (1 + std::abs(new_post))) << u;
    if (std::abs(u) >= 0.3) { EXPECT_GT(crossings, 0) << u; }
  }
}

// The reverse proposal from the new state restores the old one, and the two ratios add to zero
TEST(Global_warp_move, the_reverse_proposal_restores_the_state) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree_with_mutations(14, 17);
  for (auto u : {-0.2, 0.01, 0.2}) {
    auto run = normalized(pool, tree, 9);
    const auto before = run->tree();
    const auto mu0 = run->mu();
    const auto gamma0 = static_cast<const Skygrid_pop_model&>(run->pop_model()).gamma();
    auto fwd = run->global_warp_move_with(u, 0.0);
    auto bwd = run->global_warp_move_with(-u, 0.0);
    ASSERT_TRUE(fwd.accepted && bwd.accepted);
    EXPECT_NEAR(fwd.log_alpha + bwd.log_alpha, 0.0, 1e-8) << u;
    EXPECT_NEAR(run->mu(), mu0, 1e-12 * mu0);
    const auto& gamma1 = static_cast<const Skygrid_pop_model&>(run->pop_model()).gamma();
    for (auto k = 0; k != std::ssize(gamma0); ++k) { EXPECT_NEAR(gamma1[k], gamma0[k], 1e-12); }
    for (auto v = 0; v != std::ssize(before); ++v) {
      EXPECT_NEAR(run->tree().at(v).t, before.at(v).t, 1e-8 * (1 + std::abs(before.at(v).t)));
      for (auto k = 0; k != std::ssize(before.at(v).mutations); ++k) {
        EXPECT_NEAR(run->tree().at(v).mutations[k].t, before.at(v).mutations[k].t, 1e-8 * (1 + std::abs(before.at(v).t)));
      }
    }
  }
}

// log |J| against a finite-difference determinant of the full map (inner ages, rate, mutation times)
TEST(Global_warp_move, jacobian_matches_a_numerical_determinant_of_the_map) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree_with_mutations(7, 23);
  auto base = normalized(pool, tree, 3);
  const auto u = 0.09;
  auto coords = [](const delphy::Run& r) {
    auto c = std::vector<double>{};
    for (auto v = 0; v != std::ssize(r.tree()); ++v) { if (not r.tree().at(v).is_tip()) { c.push_back(r.tree().at(v).t); } }
    c.push_back(r.mu());
    for (auto v = 0; v != std::ssize(r.tree()); ++v) { for (const auto& m : r.tree().at(v).mutations) { c.push_back(m.t); } }
    return c;
  };
  auto mapped = [&](const std::vector<double>& c) {
    auto t = base->tree();
    auto i = std::size_t{0};
    for (auto v = 0; v != std::ssize(t); ++v) { if (not t.at(v).is_tip()) { t.at(v).t = c[i++]; } }
    auto mu = c[i++];
    for (auto v = 0; v != std::ssize(t); ++v) { for (auto& m : t.at(v).mutations) { m.t = c[i++]; } }
    auto r = make_run(pool, t, 1);
    r->set_mu(mu);
    r->set_pop_model(std::make_shared<Skygrid_pop_model>(static_cast<const Skygrid_pop_model&>(base->pop_model())));
    auto res = r->global_warp_move_with(u, 0.0);
    EXPECT_TRUE(res.accepted);
    return std::pair{coords(*r), res.log_jacobian};
  };
  auto c0 = coords(*base);
  const auto n = std::ssize(c0);
  auto J = Eigen::MatrixXd(n, n);
  for (auto k = 0; k != n; ++k) {
    auto step = 1e-6 * std::max(1.0, std::abs(c0[k]));
    if (c0[k] == base->mu()) { step = 1e-6 * base->mu(); }
    auto cp = c0, cm = c0;
    cp[k] += step;
    cm[k] -= step;
    auto fp = mapped(cp).first, fm = mapped(cm).first;
    for (auto i = 0; i != n; ++i) { J(i, k) = (fp[i] - fm[i]) / (2 * step); }
  }
  auto analytic = mapped(c0).second;
  EXPECT_NEAR(std::log(std::abs(J.determinant())), analytic, 1e-5) << n << " coordinates";
}

// With a constant population the map is the uniform scaling of the joint time-scale move
TEST(Global_warp_move, a_constant_population_reduces_it_to_the_joint_scale_move) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree_with_mutations(12, 29);
  for (auto u : {-0.15, -0.01, 0.01, 0.15}) {
    auto a = normalized(pool, tree, 4, true);
    auto b = normalized(pool, tree, 4, true);
    auto ra = a->global_warp_move_with(u, 0.0);
    auto rb = b->global_scale_move_with(u, 0.0);
    ASSERT_TRUE(ra.accepted && rb.accepted);
    EXPECT_NEAR(ra.log_alpha, rb.log_alpha, 1e-7) << u;
    EXPECT_NEAR(a->mu(), b->mu(), 1e-12 * b->mu());
    for (auto v = 0; v != std::ssize(a->tree()); ++v) {
      EXPECT_NEAR(a->tree().at(v).t, b->tree().at(v).t, 1e-7 * (1 + std::abs(b->tree().at(v).t)));
    }
  }
}

// A rejected proposal leaves the state exactly as it was
TEST(Global_warp_move, rejection_restores_the_state_exactly) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree_with_mutations(12, 31);
  auto run = normalized(pool, tree, 6);
  const auto before = run->tree();
  const auto post = run->log_posterior();
  const auto mu = run->mu();
  auto result = run->global_warp_move_with(0.3, 1.0);  // accepted only if the ratio is at least 1
  if (result.accepted) { GTEST_SKIP() << "the proposal happened to be accepted"; }
  EXPECT_EQ(run->log_posterior(), post);
  EXPECT_EQ(run->mu(), mu);
  for (auto v = 0; v != std::ssize(before); ++v) {
    ASSERT_EQ(run->tree().at(v).t, before.at(v).t);
    ASSERT_EQ(run->tree().at(v).mutations, before.at(v).mutations);
  }
}

TEST(Global_warp_move, unsupported_configurations_are_refused) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree_with_mutations(8, 37);
  {
    auto run = make_run(pool, tree, 1);
    run->set_exact_coalescent_correction(false);
    EXPECT_THROW(run->set_global_warp_move_enabled(true), std::invalid_argument);
  }
  {
    auto run = make_run(pool, tree, 1);
    run->set_mu_move_enabled(false);
    EXPECT_THROW(run->set_global_warp_move_enabled(true), std::invalid_argument);
  }
  {
    auto run = make_run(pool, tree, 1, false, false);
    run->set_pop_model(std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 0.0));
    EXPECT_THROW(run->set_global_warp_move_enabled(true), std::invalid_argument);
  }
  {
    auto run = make_run(pool, tree, 1);
    const auto& sg = static_cast<const Skygrid_pop_model&>(run->pop_model());
    run->set_pop_model(std::make_shared<Skygrid_pop_model>(sg.x(), sg.gamma(), Skygrid_pop_model::Type::k_log_linear));
    EXPECT_THROW(run->set_global_warp_move_enabled(true), std::invalid_argument);
  }
  {
    auto dated = tree;
    dated.at(0).t = dated.at(0).t_min = dated.at(0).t_max = -1.0;
    auto run = make_run(pool, dated, 1, false, false);
    EXPECT_THROW(run->set_global_warp_move_enabled(true), std::invalid_argument);
  }
  {
    auto run = make_run(pool, tree, 1);
    EXPECT_NO_THROW(run->set_global_warp_move_enabled(true));
    EXPECT_THROW(run->set_global_warp_move_window(0.0), std::invalid_argument);
    EXPECT_THROW(run->global_warp_move_with(std::numeric_limits<double>::infinity(), 0.5), std::invalid_argument);
  }
}

// Scheduled once per global step with the run's own generator; the state stays consistent; not saved in .dphy params
TEST(Global_warp_move, scheduled_moves_keep_a_consistent_state_and_are_not_saved) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree_with_mutations(12, 41);
  auto run = make_run(pool, tree, 8);
  run->set_global_warp_move_window(0.05);
  run->set_global_warp_move_enabled(true);
  for (auto i = 0; i != 30; ++i) { run->do_mcmc_steps(200); }
  EXPECT_EQ(run->global_warp_moves_proposed(), 30);
  EXPECT_GT(run->global_warp_moves_accepted(), 0);
  // Every global parameter, not only the ones the move changes, comes from the saved parameters
  auto params = run_to_api_params(*run);
  auto fresh = make_run(pool, run->tree(), 3, false, true, &tree);
  apply_api_params_to_run(params.data(), *fresh);
  EXPECT_NEAR(fresh->log_posterior(), run->log_posterior(), 1e-8 * (1 + std::abs(run->log_posterior())));
  auto restored = make_run(pool, run->tree(), 9);
  restored->set_global_warp_move_enabled(true);
  apply_api_params_to_run(params.data(), *restored);
  EXPECT_FALSE(restored->global_warp_move_enabled());
}

TEST(Coalescent_grid_trim, cells_left_by_a_deep_rejected_proposal_are_dropped_without_changing_the_state) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree_with_mutations(12, 31);
  auto run = normalized(pool, tree, 6);
  const auto cells = std::ssize(run->coalescent_prior().k_bars());
  const auto post = run->log_posterior();
  const auto before = run->tree();

  // A grid that only covers the genealogy is left alone, bit for bit
  EXPECT_FALSE(run->trim_coal_prior_grid());
  EXPECT_EQ(std::ssize(run->coalescent_prior().k_bars()), cells);
  EXPECT_EQ(run->log_posterior(), post);

  // A proposal 300 times deeper is evaluated on a grid grown to cover it, then rejected
  auto result = run->global_scale_move_with(std::log(300.0), 1.0);
  ASSERT_FALSE(result.accepted);
  ASSERT_GT(std::ssize(run->coalescent_prior().k_bars()), 100 * cells);
  EXPECT_NEAR(run->log_posterior(), post, 1e-9 * std::abs(post));

  EXPECT_TRUE(run->trim_coal_prior_grid());
  EXPECT_LE(std::ssize(run->coalescent_prior().k_bars()), cells + 1);
  EXPECT_NEAR(run->log_posterior(), post, 1e-9 * std::abs(post));
  EXPECT_NEAR(run->log_coalescent_prior(), run->calc_cur_log_coalescent_target(), 1e-9 * std::abs(post));
  for (auto v = 0; v != std::ssize(before); ++v) {
    ASSERT_EQ(run->tree().at(v).t, before.at(v).t);
    ASSERT_EQ(run->tree().at(v).mutations, before.at(v).mutations);
  }
  EXPECT_FALSE(run->trim_coal_prior_grid());

  // The chain goes on from the rebuilt grid
  run->do_mcmc_steps(2000);
  EXPECT_TRUE(std::isfinite(run->log_posterior()));
  EXPECT_NEAR(run->log_coalescent_prior(), run->calc_cur_log_coalescent_target(),
              1e-9 * std::abs(run->log_posterior()));
}

TEST(Coalescent_grid_trim, a_grid_that_is_not_pinned_is_never_trimmed) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree_with_mutations(12, 31);
  auto run = make_run(pool, tree, 6, false, false);
  run->set_exact_coalescent_correction(false);
  run->set_coal_prior_fixed_t_step(0.0);
  EXPECT_FALSE(run->trim_coal_prior_grid());
}

}  // namespace delphy
