// The relaxed clock inside a Run: the strict-clock limit, the sampling kernel against numerical integration, the
// incremental bookkeeping against a full recomputation, the branch rate in the history updates, the combination
// with site rates and partitions, saved runs, and the combinations that are refused.
//
// The kernels themselves (the priors, the exposure identity, the effective-time map, the random walks on log rho
// and log s against Gauss-Legendre integration) are checked in branch_rates_tests.cpp; what is checked here is
// the wiring: the exposures and mutation counts a Run feeds the kernel, the incremental updates of log G, the
// exposure statistics and the priors, and the paths that read the multipliers during a chain.

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

#include "ctpl_stl.h"

#include "absl/strings/str_format.h"

#include "api.h"
#include "branch_rates.h"
#include "history_gibbs.h"
#include "phylo_tree_calc.h"
#include "pop_model.h"
#include "run.h"
#include "site_partition.h"

namespace delphy {

namespace {

constexpr auto k_mu = 2e-4;    // per site per day
constexpr auto k_n0 = 1000.0;  // days

auto draw_poisson(double mean, std::mt19937_64& g) -> int {
  if (mean == 0.0) { return 0; }
  return std::poisson_distribution<int>{mean}(g);
}

// A Kingman tree over `num_tips` tips at one date, with mutations simulated at `rate(l)` times the clock rate
auto make_tree(int num_tips, Site_index num_sites, uint64_t seed,
               const std::function<double(Site_index)>& rate) -> Phylo_tree {
  auto g = std::mt19937_64{seed};
  auto tree = Phylo_tree{2 * num_tips - 1};
  tree.ref_sequence = Real_sequence(num_sites, Real_seq_letter::A);
  for (auto l = Site_index{0}; l != num_sites; ++l) {
    tree.ref_sequence[l] = real_seq_letter_from_index(l % 4);
  }
  auto active = std::vector<Node_index>{};
  for (auto i = 0; i != num_tips; ++i) {
    tree.at(i).t = tree.at(i).t_min = tree.at(i).t_max = 0.0;
    tree.at(i).name = absl::StrFormat("tip%d", i);
    active.push_back(i);
  }
  auto t = 0.0;
  auto next = num_tips;
  while (std::ssize(active) > 1) {
    auto k = std::ssize(active);
    t -= std::exponential_distribution<double>{k * (k - 1) / (2 * k_n0)}(g);
    auto pick = std::uniform_int_distribution<int>{0, static_cast<int>(k) - 1};
    auto i = pick(g);
    auto j = i;
    while (j == i) { j = pick(g); }
    auto left = active[i];
    auto right = active[j];
    auto node = next++;
    tree.at(node).t = t;
    tree.at(node).children = {left, right};
    tree.at(left).parent = node;
    tree.at(right).parent = node;
    active.erase(active.begin() + std::max(i, j));
    active.erase(active.begin() + std::min(i, j));
    active.push_back(node);
  }
  tree.root = active.front();
  tree.at(tree.root).parent = k_no_node;
  for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
    if (tree.at(node).is_inner_node()) {
      tree.at(node).t_min = -std::numeric_limits<float>::max();
      tree.at(node).t_max = +std::numeric_limits<float>::max();
    }
  }
  auto uniform = std::uniform_real_distribution<double>{0.0, 1.0};
  auto stack = std::vector<std::pair<Node_index, Real_sequence>>{{tree.root, tree.ref_sequence}};
  while (not stack.empty()) {
    auto [p, state] = std::move(stack.back());
    stack.pop_back();
    for (auto c : tree.at(p).children) {
      auto st = state;
      auto branch = tree.at(c).t - tree.at(p).t;
      auto times = std::vector<std::pair<double, Site_index>>{};
      for (auto site = Site_index{0}; site != num_sites; ++site) {
        auto events = draw_poisson(k_mu * rate(site) * branch, g);
        for (auto e = 0; e != events; ++e) { times.push_back({tree.at(p).t + uniform(g) * branch, site}); }
      }
      std::ranges::sort(times);
      for (auto [tm, site] : times) {
        auto from = st[site];
        auto to = from;
        while (to == from) { to = real_seq_letter_from_index(std::uniform_int_distribution<int>{0, 3}(g)); }
        tree.at(c).mutations.push_back(Mutation{from, site, to, tm});
        st[site] = to;
      }
      stack.push_back({c, std::move(st)});
    }
  }
  return tree;
}

auto one_rate(Site_index) -> double { return 1.0; }

auto make_run(ctpl::thread_pool& pool, const Phylo_tree& tree, uint32_t seed) -> std::shared_ptr<Run> {
  auto run = std::make_shared<Run>(pool, std::mt19937{seed}, seed, tree);
  run->set_topology_moves_enabled(false);
  run->set_mu(k_mu);
  run->set_mu_prior_alpha(1.0);
  run->set_mu_prior_beta(0.0);
  run->set_local_moves_per_global_move(200);
  run->set_pop_model(std::make_shared<Const_pop_model>(k_n0));
  run->set_final_pop_size_move_enabled(false);
  run->set_pop_growth_rate_move_enabled(false);
  run->set_history_gibbs_weight(15.0);
  return run;
}

// Gauss-Legendre nodes and weights on [-1, 1] by Newton's method on the Legendre polynomial
auto gauss_legendre(int n) -> std::pair<std::vector<double>, std::vector<double>> {
  auto x = std::vector<double>(n);
  auto w = std::vector<double>(n);
  for (auto i = 0; i != n; ++i) {
    auto z = std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5));
    auto pp = 0.0;
    for (auto it = 0; it != 100; ++it) {
      auto p0 = 1.0;
      auto p1 = 0.0;
      for (auto j = 0; j != n; ++j) {
        auto p2 = p1;
        p1 = p0;
        p0 = ((2.0 * j + 1.0) * z * p1 - j * p2) / (j + 1);
      }
      pp = n * (z * p0 - p1) / (z * z - 1.0);
      auto dz = p0 / pp;
      z -= dz;
      if (std::abs(dz) < 1e-15) { break; }
    }
    x[i] = z;
    w[i] = 2.0 / ((1.0 - z * z) * pp * pp);
  }
  return {x, w};
}

auto log_lognormal_mean_one(double rho, double s) -> double {
  auto z = (std::log(rho) + 0.5 * s * s) / s;
  return -std::log(rho) - std::log(s) - 0.5 * std::log(2.0 * std::numbers::pi) - 0.5 * z * z;
}

// Mean and sd of the density proportional to rho^M exp(-rho E) LogNormal(rho; mean one, s), over log rho
auto integrate_rho_conditional(double M, double E, double s, int n = 512) -> std::pair<double, double> {
  auto [x, w] = gauss_legendre(n);
  auto lo = -0.5 * s * s - 14.0 * s;
  auto hi = -0.5 * s * s + 14.0 * s;
  auto half = 0.5 * (hi - lo);
  auto mid = 0.5 * (hi + lo);
  auto logs = std::vector<double>(n);
  auto vals = std::vector<double>(n);
  auto max_log = -std::numeric_limits<double>::infinity();
  for (auto i = 0; i != n; ++i) {
    auto lr = mid + half * x[i];
    auto rho = std::exp(lr);
    vals[i] = rho;
    logs[i] = M * std::log(rho) - rho * E + log_lognormal_mean_one(rho, s) + lr + std::log(w[i] * half);
    max_log = std::max(max_log, logs[i]);
  }
  auto z = 0.0;
  auto s1 = 0.0;
  auto s2 = 0.0;
  for (auto i = 0; i != n; ++i) {
    auto p = std::exp(logs[i] - max_log);
    z += p;
    s1 += p * vals[i];
    s2 += p * vals[i] * vals[i];
  }
  auto mean = s1 / z;
  return {mean, std::sqrt(std::max(0.0, s2 / z - mean * mean))};
}

}  // namespace

//
// 1. The strict clock is what rho = 1 gives
//

TEST(Relaxed_clock_run_test, multipliers_of_one_reproduce_the_strict_clock) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(12, 300, 20260101, one_rate);
  auto strict = make_run(pool, tree, 3);
  auto strict_log_G = strict->log_G();
  auto strict_Ttwiddle = strict->Ttwiddle_beta_a();
  auto strict_other = strict->log_other_priors();

  auto relaxed = make_run(pool, tree, 3);
  relaxed->set_relaxed_clock(Relaxed_clock_model{.s = 0.4, .s_prior_mean = 0.3});
  ASSERT_EQ(std::ssize(relaxed->branch_rates()), std::ssize(tree));
  for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
    EXPECT_EQ(relaxed->branch_rates()[node], 1.0) << "node " << node;
  }
  EXPECT_NEAR(relaxed->log_G(), strict_log_G, 1e-9 * std::abs(strict_log_G));
  for (auto beta = Partition_index{0}; beta != std::ssize(strict_Ttwiddle); ++beta) {
    for (auto a : k_all_real_seq_letters) {
      EXPECT_NEAR(relaxed->Ttwiddle_beta_a()[beta][a], strict_Ttwiddle[beta][a],
                  1e-9 * std::max(1.0, std::abs(strict_Ttwiddle[beta][a])));
    }
  }
  // The priors differ by exactly the two new terms
  auto expected = strict_other
      + calc_log_branch_rate_prior(relaxed->branch_rates(), tree.root, 0.4)
      + calc_log_dispersion_prior(0.4, 0.3);
  EXPECT_NEAR(relaxed->log_other_priors(), expected, 1e-9 * std::max(1.0, std::abs(expected)));

  // Switching the clock back off restores the strict-clock quantities bit for bit
  relaxed->set_relaxed_clock(std::nullopt);
  EXPECT_TRUE(relaxed->branch_rates().empty());
  EXPECT_EQ(relaxed->log_G(), strict_log_G);
  EXPECT_EQ(relaxed->log_other_priors(), strict_other);
}

TEST(Relaxed_clock_run_test, a_common_multiplier_is_the_same_as_scaling_the_clock_rate) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(10, 200, 20260102, one_rate);
  constexpr auto k_kappa = 1.75;
  auto scaled = make_run(pool, tree, 5);
  scaled->set_mu(k_mu * k_kappa);
  auto relaxed = make_run(pool, tree, 5);
  relaxed->set_relaxed_clock(Relaxed_clock_model{.s = 0.5, .s_prior_mean = 0.5});
  auto rho = relaxed->branch_rates();
  for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
    if (node != tree.root) { rho[node] = k_kappa; }
  }
  relaxed->set_branch_rates(rho);
  EXPECT_NEAR(relaxed->log_G(), scaled->log_G(), 1e-9 * std::abs(scaled->log_G()));
  for (auto beta = Partition_index{0}; beta != std::ssize(scaled->Ttwiddle_beta_a()); ++beta) {
    for (auto a : k_all_real_seq_letters) {
      // Ttwiddle is the rho-weighted exposure, so it scales by kappa rather than matching mu's version
      EXPECT_NEAR(relaxed->Ttwiddle_beta_a()[beta][a], k_kappa * scaled->Ttwiddle_beta_a()[beta][a] / 1.0,
                  1e-9 * std::max(1.0, std::abs(scaled->Ttwiddle_beta_a()[beta][a])) * k_kappa)
          << "partition " << beta;
    }
  }
}

//
// 2. The kernel inside a Run reproduces the conditional density of the multipliers
//

TEST(Relaxed_clock_run_test, the_branch_rate_kernel_reproduces_the_conditional_density) {
  // Two tips: the two branches are conditionally independent given everything else, and their conditional
  // densities are rho^M exp(-rho E) LogNormal(rho; s), which numerical integration gives exactly.
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(2, 400, 20260103, one_rate);
  auto run = make_run(pool, tree, 11);
  constexpr auto k_s = 0.4;
  run->set_relaxed_clock(Relaxed_clock_model{.s = k_s, .s_prior_mean = 0.4});
  run->set_relaxed_clock_dispersion_move_enabled(false);  // s fixed: the conditional of each rho is then exact
  run->set_mu_move_enabled(false);
  run->set_subst_exchangeability_move_enabled(false);
  run->set_subst_frequencies_move_enabled(false);

  auto lambda_i = calc_lambda_i(run->tree(), run->evo(), calc_cum_Q_l_for_sequence(run->tree().ref_sequence,
                                                                                  run->evo()));
  auto exposures = calc_branch_exposures(run->tree(), lambda_i, run->evo());

  constexpr auto k_sweeps = 200000;
  auto sum = Node_vector<double>(std::ssize(tree), 0.0);
  auto sum_sq = Node_vector<double>(std::ssize(tree), 0.0);
  auto kept = 0;
  for (auto it = 0; it != k_sweeps; ++it) {
    run->relaxed_clock_moves();
    if (it >= k_sweeps / 10) {
      ++kept;
      for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
        sum[node] += run->branch_rates()[node];
        sum_sq[node] += run->branch_rates()[node] * run->branch_rates()[node];
      }
    }
  }
  auto checked = 0;
  for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
    if (node == tree.root) { continue; }
    ++checked;
    auto M = static_cast<double>(std::ssize(run->tree().at(node).mutations));
    auto [want_mean, want_sd] = integrate_rho_conditional(M, exposures[node], k_s);
    auto mean = sum[node] / kept;
    auto sd = std::sqrt(std::max(0.0, sum_sq[node] / kept - mean * mean));
    EXPECT_NEAR(mean, want_mean, 0.01 * std::max(1.0, want_mean))
        << absl::StrFormat("node %d, M %g, E %g", node, M, exposures[node]);
    EXPECT_NEAR(sd, want_sd, 0.02 * std::max(1.0, want_sd))
        << absl::StrFormat("node %d, M %g, E %g", node, M, exposures[node]);
  }
  EXPECT_EQ(checked, 2);
  EXPECT_GT(run->relaxed_clock_move_counts().rho_accepted, 0);
  EXPECT_EQ(run->relaxed_clock_move_counts().s_proposed, 0);  // the dispersion move is off
}

//
// 3. The incremental bookkeeping matches a full recomputation, on accept and on reject
//

TEST(Relaxed_clock_run_test, the_incremental_updates_match_a_full_recomputation) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(12, 300, 20260104, one_rate);
  for (auto s : {0.5, 1e-6}) {  // a dispersion that accepts freely, and one that rejects nearly everything
    auto run = make_run(pool, tree, 23);
    run->set_relaxed_clock(Relaxed_clock_model{.s = s, .s_prior_mean = 0.3});
    for (auto it = 0; it != 500; ++it) { run->relaxed_clock_moves(); }
    auto rho = std::span<const double>{run->branch_rates()};
    EXPECT_NEAR(run->log_G(), run->calc_cur_log_G(), 1e-9 * std::abs(run->log_G())) << "s = " << s;
    EXPECT_NEAR(run->log_other_priors(), run->calc_cur_log_other_priors(),
                1e-9 * std::max(1.0, std::abs(run->log_other_priors()))) << "s = " << s;
    auto expected = calc_Ttwiddle_beta_a(run->tree(), run->evo(), rho);
    for (auto beta = Partition_index{0}; beta != std::ssize(expected); ++beta) {
      for (auto a : k_all_real_seq_letters) {
        EXPECT_NEAR(run->Ttwiddle_beta_a()[beta][a], expected[beta][a],
                    1e-9 * std::max(1.0, std::abs(expected[beta][a]))) << "s = " << s;
      }
    }
    EXPECT_NO_THROW(validate_branch_rates(rho, run->tree().root));
    auto counts = run->relaxed_clock_move_counts();
    EXPECT_EQ(counts.rho_proposed, 500 * (std::ssize(tree) - 1));
    EXPECT_EQ(counts.s_proposed, 500);
    if (s > 0.1) {
      EXPECT_GT(counts.rho_accepted, 0);
    }
  }
}

TEST(Relaxed_clock_run_test, a_chain_of_local_moves_keeps_log_G_consistent) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(12, 300, 20260105, one_rate);
  auto run = make_run(pool, tree, 31);
  run->set_relaxed_clock(Relaxed_clock_model{.s = 0.4, .s_prior_mean = 0.4});
  run->do_mcmc_steps(20000);
  EXPECT_NEAR(run->log_G(), run->calc_cur_log_G(), 1e-7 * std::abs(run->log_G()));
  EXPECT_NEAR(run->log_other_priors(), run->calc_cur_log_other_priors(),
              1e-8 * std::max(1.0, std::abs(run->log_other_priors())));
  auto summary = summarize_branch_rates(run->branch_rates(), run->tree().root);
  EXPECT_GT(summary.coefficient_of_variation, 0.0);  // the multipliers have moved apart
}

//
// 4. The branch multiplier in the single-site history updates
//

TEST(Relaxed_clock_run_test, the_site_branch_density_takes_the_branch_multiplier) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(6, 60, 20260106, one_rate);
  auto run = make_run(pool, tree, 41);
  const auto& evo = run->evo();
  auto scaled_run = make_run(pool, tree, 41);
  constexpr auto k_kappa = 2.5;
  scaled_run->set_mu(k_mu * k_kappa);
  const auto& scaled_evo = scaled_run->evo();

  auto checked = 0;
  for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
    if (node == tree.root) { continue; }
    auto t_P = tree.at_parent_of(node).t;
    auto t_X = tree.at(node).t;
    for (auto l = Site_index{0}; l != 5; ++l) {
      auto site_muts = std::vector<Mutation>{};
      for (const auto& m : tree.at(node).mutations) { if (m.site == l) { site_muts.push_back(m); } }
      auto start = site_muts.empty() ? tree.ref_sequence[l] : site_muts.front().from;
      auto with_rho = calc_site_branch_log_G(t_P, t_X, start, evo, l, site_muts, k_kappa);
      auto with_mu = calc_site_branch_log_G(t_P, t_X, start, scaled_evo, l, site_muts, 1.0);
      EXPECT_NEAR(with_rho, with_mu, 1e-12 * std::max(1.0, std::abs(with_mu)))
          << "node " << node << ", site " << l;
      ++checked;
    }
  }
  EXPECT_GT(checked, 0);
}

//
// 5. The multipliers combine with site rates and partition rates, each entering once
//

TEST(Relaxed_clock_run_test, the_branch_site_and_partition_rates_each_multiply_once) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(4, 40, 20260107, one_rate);
  auto run = make_run(pool, tree, 51);
  auto nu = std::vector<double>(tree.num_sites(), 3.0);
  run->set_nu(nu);
  run->set_relaxed_clock(Relaxed_clock_model{.s = 0.3, .s_prior_mean = 0.3});
  auto rho = run->branch_rates();
  for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
    if (node != tree.root) { rho[node] = 2.0; }
  }
  run->set_branch_rates(rho);

  // The exposure of a branch is linear in every one of the three factors, so it is exactly 2 x 3 = 6 times the
  // exposure with site rates one and multipliers one (the partition rate of the single partition is one).
  auto plain = make_run(pool, tree, 51);
  auto plain_lambda = calc_lambda_i(plain->tree(), plain->evo(),
                                    calc_cum_Q_l_for_sequence(plain->tree().ref_sequence, plain->evo()));
  auto plain_exposures = calc_branch_exposures(plain->tree(), plain_lambda, plain->evo());
  auto lambda = calc_lambda_i(run->tree(), run->evo(),
                              calc_cum_Q_l_for_sequence(run->tree().ref_sequence, run->evo()));
  auto exposures = calc_branch_exposures(run->tree(), lambda, run->evo());
  for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
    if (node == tree.root) { continue; }
    // calc_branch_exposure is the strict-clock exposure, so it carries nu but not rho
    EXPECT_NEAR(exposures[node], 3.0 * plain_exposures[node], 1e-9 * 3.0 * plain_exposures[node]) << node;
    auto branch = calc_branch_log_G(tree.at_parent_of(node).t, tree.at(node).t, lambda[node], run->evo(),
                                    tree.at(node).mutations, 2.0);
    auto M = static_cast<double>(std::ssize(tree.at(node).mutations));
    auto rebuilt = -2.0 * exposures[node] + M * std::log(2.0);
    for (const auto& m : tree.at(node).mutations) {
      rebuilt += std::log(run->evo().mu_l(m.site) * run->evo().nu_l[m.site]
                          * run->evo().q_l_ab(m.site, m.from, m.to));
    }
    EXPECT_NEAR(branch, rebuilt, 1e-9 * std::max(1.0, std::abs(rebuilt))) << node;
  }
}

//
// 6. Saved runs
//

TEST(Relaxed_clock_run_test, saved_runs_restore_the_clock_and_old_files_mean_strict) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(8, 100, 20260108, one_rate);
  auto run = make_run(pool, tree, 61);
  run->set_pop_model(std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 1.0));  // saved runs keep exponential models
  run->set_relaxed_clock(Relaxed_clock_model{.s = 0.37, .s_prior_mean = 0.21});
  for (auto it = 0; it != 20; ++it) { run->relaxed_clock_moves(); }
  auto params = run_to_api_params(*run);

  auto restored = make_run(pool, tree, 62);
  restored->set_pop_model(std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 1.0));
  apply_api_params_to_run(params.data(), *restored);
  ASSERT_TRUE(restored->relaxed_clock().has_value());
  EXPECT_EQ(restored->relaxed_clock()->s, run->relaxed_clock()->s);
  EXPECT_EQ(restored->relaxed_clock()->s_prior_mean, run->relaxed_clock()->s_prior_mean);
  EXPECT_EQ(restored->branch_rates(), run->branch_rates());
  EXPECT_NEAR(restored->log_other_priors(), run->log_other_priors(), 1e-9);
  EXPECT_NEAR(restored->log_G(), run->log_G(), 1e-9 * std::abs(run->log_G()));

  // A file written without the relaxed clock, as every file before these fields existed, restores a strict clock
  auto plain = make_run(pool, tree, 61);
  plain->set_pop_model(std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 1.0));
  auto plain_params = run_to_api_params(*plain);
  apply_api_params_to_run(plain_params.data(), *restored);
  EXPECT_FALSE(restored->relaxed_clock().has_value());
  EXPECT_TRUE(restored->branch_rates().empty());
  EXPECT_NEAR(restored->log_G(), plain->log_G(), 1e-9 * std::abs(plain->log_G()));
}

//
// 7. Refused combinations
//

TEST(Relaxed_clock_run_test, unsupported_combinations_are_refused) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(8, 100, 20260109, one_rate);

  // A non-positive dispersion or prior mean
  {
    auto run = make_run(pool, tree, 71);
    EXPECT_THROW(run->set_relaxed_clock(Relaxed_clock_model{.s = 0.0, .s_prior_mean = 0.3}), std::invalid_argument);
    EXPECT_THROW(run->set_relaxed_clock(Relaxed_clock_model{.s = 0.3, .s_prior_mean = -1.0}),
                 std::invalid_argument);
    EXPECT_FALSE(run->relaxed_clock().has_value());
  }

  // Multipliers that do not describe this tree
  {
    auto run = make_run(pool, tree, 72);
    run->set_relaxed_clock(Relaxed_clock_model{.s = 0.3, .s_prior_mean = 0.3});
    auto short_rho = Node_vector<double>(std::ssize(tree) - 1, 1.0);
    EXPECT_THROW(run->set_branch_rates(short_rho), std::invalid_argument);
    auto bad = run->branch_rates();
    bad[0] = -1.0;
    EXPECT_THROW(run->set_branch_rates(bad), std::invalid_argument);
    auto at_root = run->branch_rates();
    at_root[run->tree().root] = 2.0;
    EXPECT_THROW(run->set_branch_rates(at_root), std::invalid_argument);
  }

  // A free topology
  {
    auto run = make_run(pool, tree, 73);
    run->set_relaxed_clock(Relaxed_clock_model{.s = 0.3, .s_prior_mean = 0.3});
    run->set_topology_moves_enabled(true);
    EXPECT_THROW(run->check_relaxed_clock_supported(), std::invalid_argument);
    run->set_topology_moves_enabled(false);
    EXPECT_NO_THROW(run->check_relaxed_clock_supported());
  }

  // The node-age HMC, the global time moves and the mpox hack
  {
    auto run = make_run(pool, tree, 74);
    run->set_relaxed_clock(Relaxed_clock_model{.s = 0.3, .s_prior_mean = 0.3});
    run->set_node_hmc_trajectories(1);
    EXPECT_THROW(run->check_relaxed_clock_supported(), std::invalid_argument);
    run->set_node_hmc_trajectories(0);
    EXPECT_NO_THROW(run->check_relaxed_clock_supported());
  }

  // Without the history Gibbs updates the branch above the root would never be redrawn
  {
    auto run = make_run(pool, tree, 75);
    run->set_relaxed_clock(Relaxed_clock_model{.s = 0.3, .s_prior_mean = 0.3});
    run->set_history_gibbs_weight(0.0);
    EXPECT_THROW(run->check_relaxed_clock_supported(), std::invalid_argument);
  }
}

}  // namespace delphy
