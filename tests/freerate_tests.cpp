#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "ctpl_stl.h"

#include "absl/strings/str_format.h"

#include "api.h"
#include "evo_subst_model.h"
#include "freerate.h"
#include "independent_seq_density.h"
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

auto make_run(ctpl::thread_pool& pool, const Phylo_tree& tree, uint32_t seed, bool fixed_topology)
    -> std::shared_ptr<Run> {
  auto run = std::make_shared<Run>(pool, std::mt19937{seed}, seed, tree);
  run->set_topology_moves_enabled(not fixed_topology);
  run->set_mu(k_mu);
  run->set_mu_prior_alpha(1.0);
  run->set_mu_prior_beta(0.0);
  run->set_local_moves_per_global_move(200);
  run->set_pop_model(std::make_shared<Const_pop_model>(k_n0));
  run->set_final_pop_size_move_enabled(false);
  run->set_pop_growth_rate_move_enabled(false);
  return run;
}

auto two_class_rate(Site_index l) -> double { return (l % 3 == 0) ? 3.0 : 0.25; }

// Direct evaluation of one site's factor without logarithms (moderate arguments only)
auto direct_site_factor(int M, double E, const std::vector<double>& w, const std::vector<double>& r) -> double {
  auto sum = 0.0;
  for (auto k = 0; k != std::ssize(w); ++k) { sum += w[k] * std::pow(r[k], M) * std::exp(-r[k] * E); }
  return sum;
}

auto log_dirichlet_density(const std::vector<double>& p, double a) -> double {
  auto result = std::lgamma(std::ssize(p) * a) - std::ssize(p) * std::lgamma(a);
  for (auto pk : p) { result += (a - 1) * std::log(pk); }
  return result;
}

}  // namespace

//
// 1. Model definition, densities and the site factor
//

TEST(Freerate_test, invalid_parameters_are_rejected) {
  auto good = Freerate_model{.w = {0.6, 0.4}, .r = {0.25, 2.125}};
  EXPECT_NO_THROW(validate_freerate(good));
  auto bad = good;
  bad.w = {0.6, 0.5};
  EXPECT_THROW(validate_freerate(bad), std::invalid_argument);  // weights do not sum to 1
  bad = good;
  bad.r = {0.5, 1.5};
  EXPECT_THROW(validate_freerate(bad), std::invalid_argument);  // mean rate 0.9
  bad = good;
  bad.w = {0.4, 0.6};
  bad.r = {1.5, 0.4 / 0.6};
  EXPECT_THROW(validate_freerate(bad), std::invalid_argument);  // not increasing
  bad = good;
  bad.w = {1.0, 0.0};
  bad.r = {1.0, 2.0};
  EXPECT_THROW(validate_freerate(bad), std::invalid_argument);  // zero weight
  bad = good;
  bad.r = {0.25};
  EXPECT_THROW(validate_freerate(bad), std::invalid_argument);  // sizes differ
  bad = good;
  bad.weight_prior_concentration = 0.0;
  EXPECT_THROW(validate_freerate(bad), std::invalid_argument);
  bad = good;
  bad.share_prior_concentration = -1.0;
  EXPECT_THROW(validate_freerate(bad), std::invalid_argument);
  EXPECT_THROW(make_initial_freerate(0), std::invalid_argument);
}

TEST(Freerate_test, initial_models_have_unit_mean_rate) {
  for (auto K = 1; K <= 8; ++K) {
    auto model = make_initial_freerate(K);
    EXPECT_EQ(model.num_categories(), K);
    auto sum_w = std::accumulate(model.w.begin(), model.w.end(), 0.0);
    auto sum_x = 0.0;
    for (auto k = 0; k != K; ++k) { sum_x += model.x(k); }
    EXPECT_NEAR(sum_w, 1.0, 1e-15);
    EXPECT_NEAR(sum_x, 1.0, 1e-15);
    EXPECT_NO_THROW(validate_freerate(model));
  }
}

TEST(Freerate_test, the_site_factor_matches_the_direct_sum) {
  auto w = std::vector<double>{0.4, 0.3, 0.2, 0.1};
  auto r = std::vector<double>{0.1 / 1.15, 0.5 / 1.15, 1.5 / 1.15, 4.0 / 1.15};
  for (auto M : {0, 1, 2, 5, 12}) {
    for (auto E : {0.0, 0.01, 0.3, 1.0, 4.0}) {
      EXPECT_NEAR(calc_log_freerate_site_factor(M, E, w, r), std::log(direct_site_factor(M, E, w, r)), 1e-12)
          << M << " " << E;
    }
  }
  // Huge exposures underflow the direct sum, not the log-sum-exp
  auto value = calc_log_freerate_site_factor(3, 5e5, w, r);
  EXPECT_TRUE(std::isfinite(value));
  EXPECT_NEAR(value, std::log(w[0]) + 3 * std::log(r[0]) - r[0] * 5e5, 1e-9 * std::abs(value));
}

TEST(Freerate_test, one_category_and_equal_rates_reduce_to_no_heterogeneity) {
  for (auto M : {0, 1, 4}) {
    for (auto E : {0.0, 0.2, 3.0}) {
      // K = 1: the factor is exp(-E), the density of a site with rate one
      EXPECT_NEAR(calc_log_freerate_site_factor(M, E, {1.0}, {1.0}), -E, 1e-15);
      // Equal rates in every category: the weights drop out
      EXPECT_NEAR(calc_log_freerate_site_factor(M, E, {0.2, 0.5, 0.3}, {1.0, 1.0, 1.0}), -E, 1e-14);
    }
  }
  auto probs = calc_freerate_category_probs(3, 0.7, {0.2, 0.5, 0.3}, {1.0, 1.0, 1.0});
  EXPECT_NEAR(probs[0], 0.2, 1e-14);
  EXPECT_NEAR(probs[1], 0.5, 1e-14);
  EXPECT_NEAR(probs[2], 0.3, 1e-14);
  EXPECT_EQ(calc_log_freerate_prior({1.0}, {1.0}, 1.0, 1.0), 0.0);
}

TEST(Freerate_test, relabelling_the_categories_changes_only_the_ordering_constraint) {
  auto w = std::vector<double>{0.5, 0.3, 0.2};
  auto r = std::vector<double>{0.2, 1.0, 3.0};
  auto s = 0.0;
  for (auto k = 0; k != 3; ++k) { s += w[k] * r[k]; }
  for (auto& rk : r) { rk /= s; }
  auto perm_w = std::vector<double>{w[2], w[0], w[1]};
  auto perm_r = std::vector<double>{r[2], r[0], r[1]};
  auto groups = std::vector<Freerate_site_group>{{0, 0.4, 100}, {1, 0.4, 7}, {3, 1.2, 2}, {0, 2.0, 30}};
  EXPECT_NEAR(calc_log_freerate_marginal(groups, w, r), calc_log_freerate_marginal(groups, perm_w, perm_r), 1e-11);
  auto probs = calc_freerate_category_probs(3, 1.2, w, r);
  auto perm_probs = calc_freerate_category_probs(3, 1.2, perm_w, perm_r);
  EXPECT_NEAR(probs[2], perm_probs[0], 1e-14);
  EXPECT_NEAR(probs[0], perm_probs[1], 1e-14);

  auto x = std::vector<double>{w[0] * r[0], w[1] * r[1], w[2] * r[2]};
  auto perm_x = std::vector<double>{x[2], x[0], x[1]};
  EXPECT_TRUE(std::isfinite(calc_log_freerate_prior(w, x, 1.5, 0.7)));
  EXPECT_EQ(calc_log_freerate_prior(perm_w, perm_x, 1.5, 0.7), -std::numeric_limits<double>::infinity());
  // The ordered density is K! times the product of the Dirichlet densities
  EXPECT_NEAR(calc_log_freerate_prior(w, x, 1.5, 0.7),
              std::log(6.0) + log_dirichlet_density(w, 1.5) + log_dirichlet_density(x, 0.7), 1e-12);
}

TEST(Freerate_test, tiny_weights_stay_finite_and_normalized) {
  auto w = std::vector<double>{1e-12, 1.0 - 2e-12, 1e-12};
  auto r = std::vector<double>{1e-6, 1.0, 0.0};
  r[2] = (1.0 - w[0] * r[0] - w[1] * r[1]) / w[2];  // a rare very fast category
  auto model = Freerate_model{.w = w, .r = r};
  EXPECT_NO_THROW(validate_freerate(model));
  for (auto M : {0, 1, 50}) {
    auto probs = calc_freerate_category_probs(M, 0.5, w, r);
    EXPECT_NEAR(probs[0] + probs[1] + probs[2], 1.0, 1e-12);
    for (auto p : probs) { EXPECT_TRUE(std::isfinite(p)); }
    EXPECT_TRUE(std::isfinite(calc_log_freerate_site_factor(M, 0.5, w, r)));
  }
  EXPECT_TRUE(std::isfinite(calc_log_freerate_prior(model)));
}

TEST(Freerate_test, grouped_sites_give_the_sum_over_sites) {
  // Many restored constant sites share (M = 0, E) per state; the grouped density counts them
  auto M_l = std::vector<int>{};
  auto E_l = std::vector<double>{};
  for (auto rep = 0; rep != 1000; ++rep) {
    for (auto state = 0; state != 4; ++state) { M_l.push_back(0); E_l.push_back(0.1 * (state + 1)); }
  }
  for (auto l = 0; l != 37; ++l) { M_l.push_back(1 + l % 5); E_l.push_back(0.05 * l); }
  auto grouped = group_freerate_sites(M_l, E_l);
  auto total_count = int64_t{0};
  for (const auto& g : grouped.groups) { total_count += g.count; }
  EXPECT_EQ(total_count, std::ssize(M_l));
  EXPECT_LE(std::ssize(grouped.groups), 4 + 37);
  for (auto state = 0; state != 4; ++state) {
    EXPECT_EQ(grouped.groups[state].count, 1000);
    EXPECT_EQ(grouped.groups[state].num_muts, 0);
  }
  auto w = std::vector<double>{0.7, 0.3};
  auto r = std::vector<double>{0.5, 1.0 / 0.3 * (1.0 - 0.35)};
  auto per_site = 0.0;
  for (auto l = 0; l != std::ssize(M_l); ++l) {
    per_site += std::log(direct_site_factor(M_l[l], E_l[l], w, r));
    EXPECT_EQ(grouped.groups[grouped.group_of_site[l]].num_muts, M_l[l]);
    EXPECT_EQ(grouped.groups[grouped.group_of_site[l]].exposure, E_l[l]);
  }
  EXPECT_NEAR(calc_log_freerate_marginal(grouped.groups, w, r), per_site, 1e-9);
}

//
// 2. The collapsed kernel on (w, x)
//

TEST(Freerate_test, the_collapsed_moves_keep_the_constraints) {
  auto groups = std::vector<Freerate_site_group>{{0, 0.3, 500}, {1, 0.3, 40}, {2, 0.6, 20}, {6, 0.6, 5}};
  for (auto K : {2, 4, 6}) {
    auto model = make_initial_freerate(K);
    auto bitgen = std::mt19937_64{static_cast<uint64_t>(K)};
    auto counts = Freerate_move_counts{};
    for (auto sweep = 0; sweep != 2000; ++sweep) {
      freerate_collapsed_moves(model, groups, bitgen, 10, counts);
      auto sum_w = 0.0;
      auto sum_x = 0.0;
      for (auto k = 0; k != K; ++k) {
        sum_w += model.w[k];
        sum_x += model.w[k] * model.r[k];
        ASSERT_GT(model.w[k], 0.0);
        if (k > 0) { ASSERT_LT(model.r[k - 1], model.r[k]); }
      }
      ASSERT_NEAR(sum_w, 1.0, 1e-12) << K;
      ASSERT_NEAR(sum_x, 1.0, 1e-12) << K;
    }
    EXPECT_EQ(counts.weight_proposed, 20000);
    EXPECT_GT(counts.weight_accepted, 0);
    EXPECT_GT(counts.share_accepted, 0);
  }
  // K = 1: nothing to do
  auto one = make_initial_freerate(1);
  auto bitgen = std::mt19937_64{1};
  auto counts = Freerate_move_counts{};
  freerate_collapsed_moves(one, groups, bitgen, 10, counts);
  EXPECT_EQ(counts.weight_proposed, 0);
}

TEST(Freerate_test, the_collapsed_kernel_samples_the_exact_two_category_posterior) {
  // K = 2: the target on (w1, x1) in the ordered region x1 < w1 is integrated on a fine grid, sharing nothing with
  // the kernel but the site factor, which is checked against the direct sum above.
  auto groups = std::vector<Freerate_site_group>{{0, 0.8, 60}, {1, 0.8, 15}, {3, 0.8, 8}, {7, 1.6, 4}, {0, 1.6, 20}};
  auto a = 1.3;
  auto b = 0.8;
  auto log_target = [&](double w1, double x1) {
    auto w = std::vector<double>{w1, 1.0 - w1};
    auto r = std::vector<double>{x1 / w1, (1.0 - x1) / (1.0 - w1)};
    auto t = std::log(2.0) + log_dirichlet_density(w, a) + log_dirichlet_density({x1, 1.0 - x1}, b);
    for (const auto& g : groups) { t += g.count * std::log(direct_site_factor(g.num_muts, g.exposure, w, r)); }
    return t;
  };
  constexpr auto n = 600;
  auto max_log = -std::numeric_limits<double>::infinity();
  auto cells = std::vector<std::array<double, 3>>{};
  for (auto i = 0; i != n; ++i) {
    for (auto j = 0; j != n; ++j) {
      auto w1 = (i + 0.5) / n;
      auto x1 = (j + 0.5) / n;
      if (not (x1 < w1)) { continue; }
      auto lt = log_target(w1, x1);
      cells.push_back({w1, x1, lt});
      max_log = std::max(max_log, lt);
    }
  }
  auto z = 0.0;
  auto mean_w1 = 0.0;
  auto mean_r1 = 0.0;
  auto mean_r2 = 0.0;
  for (const auto& [w1, x1, lt] : cells) {
    auto p = std::exp(lt - max_log);
    z += p;
    mean_w1 += p * w1;
    mean_r1 += p * x1 / w1;
    mean_r2 += p * (1.0 - x1) / (1.0 - w1);
  }
  mean_w1 /= z;
  mean_r1 /= z;
  mean_r2 /= z;

  auto model = Freerate_model{.w = {0.5, 0.5}, .r = {0.5, 1.5}, .weight_prior_concentration = a,
                              .share_prior_concentration = b};
  auto bitgen = std::mt19937_64{2024};
  auto counts = Freerate_move_counts{};
  auto sum_w1 = 0.0;
  auto sum_r1 = 0.0;
  auto sum_r2 = 0.0;
  constexpr auto k_sweeps = 400000;
  for (auto sweep = 0; sweep != k_sweeps; ++sweep) {
    freerate_collapsed_moves(model, groups, bitgen, 1, counts);
    sum_w1 += model.w[0];
    sum_r1 += model.r[0];
    sum_r2 += model.r[1];
  }
  EXPECT_NEAR(sum_w1 / k_sweeps, mean_w1, 0.01) << mean_w1;
  EXPECT_NEAR(sum_r1 / k_sweeps, mean_r1, 0.01) << mean_r1;
  EXPECT_NEAR(sum_r2 / k_sweeps, mean_r2, 0.03) << mean_r2;
}

TEST(Freerate_test, the_collapsed_kernel_samples_the_exact_four_category_posterior) {
  // K = 4: a grid is out of reach in six dimensions, so the target is integrated by importance sampling with
  // Dirichlet(1) draws on each of (w, x) restricted to the ordered region.  The estimate shares nothing with the
  // kernel but the site factor, which the direct-sum test above checks.  This is the K >= 3 counterpart of the
  // two-category grid test: the pairwise moves are symmetric for any K, and this measures whether the sampled means
  // really are the posterior means once more than one pair exists.
  //
  // The comparison is made on (w, x), both of which live on the simplex.  The rates r_k = x_k / w_k are NOT used:
  // with a Dirichlet prior the posterior of the fastest rate has a heavy tail (w_K -> 0 with r_K -> infinity leaves
  // sum w r = 1 feasible and costs little likelihood), so its posterior mean is dominated by that tail and is a poor
  // statistic to compare two samplers on.  The site counts are deliberately small, so that the posterior is broad
  // enough for the proposal to cover it.
  auto groups = std::vector<Freerate_site_group>{{0, 1.2, 40}, {1, 1.2, 9}, {2, 1.2, 3}, {4, 1.2, 1},
                                                {0, 2.4, 15}, {2, 2.4, 4}};
  constexpr auto k_K = 4;
  auto a = 1.0;
  auto b = 1.0;  // the prior and the proposal coincide, so the importance weight is the likelihood alone

  auto g = std::mt19937_64{20261225};
  auto draw_uniform_simplex = [&](std::vector<double>& v) {
    auto sum = 0.0;
    for (auto k = 0; k != k_K; ++k) {
      v[k] = std::exponential_distribution<double>{1.0}(g);  // Dirichlet(1) by normalized exponentials
      sum += v[k];
    }
    for (auto& x : v) { x /= sum; }
  };
  constexpr auto k_draws = 6000000;
  auto w = std::vector<double>(k_K);
  auto x = std::vector<double>(k_K);
  auto r = std::vector<double>(k_K);
  auto logs = std::vector<double>{};
  auto kept_w = std::vector<std::array<double, k_K>>{};
  auto kept_x = std::vector<std::array<double, k_K>>{};
  auto max_log = -std::numeric_limits<double>::infinity();
  for (auto d = 0; d != k_draws; ++d) {
    draw_uniform_simplex(w);
    draw_uniform_simplex(x);
    auto ordered = true;
    for (auto k = 0; k != k_K; ++k) {
      r[k] = x[k] / w[k];
      if (k > 0 && not (r[k - 1] < r[k])) { ordered = false; break; }
    }
    if (not ordered) { continue; }
    auto lw = 0.0;
    for (const auto& grp : groups) {
      lw += grp.count * calc_log_freerate_site_factor(grp.num_muts, grp.exposure, w, r);
    }
    logs.push_back(lw);
    auto aw = std::array<double, k_K>{};
    auto ax = std::array<double, k_K>{};
    for (auto k = 0; k != k_K; ++k) {
      aw[k] = w[k];
      ax[k] = x[k];
    }
    kept_w.push_back(aw);
    kept_x.push_back(ax);
    max_log = std::max(max_log, lw);
  }
  ASSERT_GT(std::ssize(logs), 10000);
  auto z = 0.0;
  auto z_sq = 0.0;
  auto mean_w = std::array<double, k_K>{};
  auto mean_x = std::array<double, k_K>{};
  for (auto i = 0; i != std::ssize(logs); ++i) {
    auto p = std::exp(logs[i] - max_log);
    z += p;
    z_sq += p * p;
    for (auto k = 0; k != k_K; ++k) {
      mean_w[k] += p * kept_w[i][k];
      mean_x[k] += p * kept_x[i][k];
    }
  }
  auto ess = z * z / z_sq;
  ASSERT_GT(ess, 500.0) << "importance sampling did not cover the posterior (ESS " << ess << ")";
  for (auto k = 0; k != k_K; ++k) {
    mean_w[k] /= z;
    mean_x[k] /= z;
  }

  auto model = make_initial_freerate(k_K, a, b);
  auto bitgen = std::mt19937_64{777};
  auto counts = Freerate_move_counts{};
  auto sum_w = std::array<double, k_K>{};
  auto sum_x = std::array<double, k_K>{};
  constexpr auto k_sweeps = 400000;
  for (auto sweep = 0; sweep != k_sweeps; ++sweep) {
    freerate_collapsed_moves(model, groups, bitgen, 1, counts);
    for (auto k = 0; k != k_K; ++k) {
      sum_w[k] += model.w[k];
      sum_x[k] += model.x(k);
    }
  }
  for (auto k = 0; k != k_K; ++k) {
    EXPECT_NEAR(sum_w[k] / k_sweeps, mean_w[k], 0.02)
        << absl::StrFormat("weight %d: kernel %.4f, importance sampling %.4f (ESS %.0f)",
                           k + 1, sum_w[k] / k_sweeps, mean_w[k], ess);
    EXPECT_NEAR(sum_x[k] / k_sweeps, mean_x[k], 0.02)
        << absl::StrFormat("rate share %d: kernel %.4f, importance sampling %.4f (ESS %.0f)",
                           k + 1, sum_x[k] / k_sweeps, mean_x[k], ess);
  }
}

//
// 3. FreeRate inside a run
//

TEST(Freerate_test, the_run_density_has_the_rates_of_the_categories_and_the_freerate_prior) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(10, 300, 97, two_class_rate);
  auto run = make_run(pool, tree, 5, true);
  auto model = Freerate_model{.w = {0.6, 0.4}, .r = {0.5, 1.75}, .weight_prior_concentration = 2.0,
                              .share_prior_concentration = 1.5};
  run->set_freerate(model);
  for (auto sweep = 0; sweep != 3; ++sweep) { run->gibbs_sample_freerate_categories(); }

  // log G with nu_l = r_{c_l}, evaluated independently
  auto evo = run->evo();
  for (auto l = Site_index{0}; l != run->tree().num_sites(); ++l) {
    ASSERT_EQ(run->nu()[l], model.r[run->freerate_categories()[l]]);
    evo.nu_l[l] = model.r[run->freerate_categories()[l]];
  }
  EXPECT_NEAR(run->log_G(), independent_log_G(run->tree(), evo), 1e-7 * std::abs(run->log_G()));
  EXPECT_NEAR(run->log_G(), run->calc_cur_log_G(), 1e-7 * std::abs(run->log_G()));

  // The FreeRate part of the other priors: pi(w, x) + sum_l log w_{c_l}, and no Gamma terms
  auto n1 = std::ranges::count(run->freerate_categories(), 1);
  auto n0 = run->tree().num_sites() - n1;
  auto expected_freerate = std::log(2.0) + log_dirichlet_density(model.w, 2.0)
      + log_dirichlet_density({model.w[0] * model.r[0], model.w[1] * model.r[1]}, 1.5)
      + n0 * std::log(0.6) + n1 * std::log(0.4);
  auto without = make_run(pool, tree, 5, true);
  // Same run without site rates: the difference of the other priors is the FreeRate part minus the constant terms
  // of the (disabled) Gamma prior at nu = 1
  auto alpha = without->alpha();
  auto L = static_cast<double>(without->tree().num_sites());
  auto gamma_terms_at_nu_one = -alpha + L * (alpha * std::log(alpha) - std::lgamma(alpha)) - alpha * L;
  EXPECT_NEAR(run->log_other_priors() - without->log_other_priors(), expected_freerate - gamma_terms_at_nu_one,
              1e-8);
  EXPECT_NEAR(run->log_other_priors(), run->calc_cur_log_other_priors(), 1e-9);
}

TEST(Freerate_test, the_category_draw_matches_its_exact_conditional) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(10, 40, 1357, two_class_rate);
  auto run = make_run(pool, tree, 13, true);
  auto model = Freerate_model{.w = {0.5, 0.3, 0.2}, .r = {0.2, 1.0, 0.0}};
  model.r[2] = (1.0 - 0.5 * 0.2 - 0.3 * 1.0) / 0.2;
  run->set_freerate(model);

  auto Ttwiddle_l = calc_Ttwiddle_l(run->tree(), run->evo());
  auto M_l = calc_num_muts_l(run->tree());
  constexpr auto k_draws = 6000;
  auto counts = std::vector<std::array<int, 3>>(run->tree().num_sites(), {0, 0, 0});
  for (auto draw = 0; draw != k_draws; ++draw) {
    run->gibbs_sample_freerate_categories();
    for (auto l = Site_index{0}; l != run->tree().num_sites(); ++l) { ++counts[l][run->freerate_categories()[l]]; }
  }
  auto failures = 0;
  for (auto l = Site_index{0}; l != run->tree().num_sites(); ++l) {
    // Independent conditional: w_k r_k^M exp(-r_k mu Ttwiddle), normalized here
    auto p = std::array<double, 3>{};
    auto total = 0.0;
    for (auto k = 0; k != 3; ++k) {
      p[k] = model.w[k] * std::pow(model.r[k], M_l[l]) * std::exp(-model.r[k] * run->evo().mu_l(l) * Ttwiddle_l[l]);
      total += p[k];
    }
    auto chi2 = 0.0;
    auto df = 0;
    for (auto k = 0; k != 3; ++k) {
      auto expected = k_draws * p[k] / total;
      if (expected < 5.0) { continue; }
      chi2 += (counts[l][k] - expected) * (counts[l][k] - expected) / expected;
      ++df;
    }
    if (df >= 2 && chi2 > 13.8) { ++failures; }  // 0.1% critical value for 2 degrees of freedom
  }
  EXPECT_LE(failures, 1);
}

TEST(Freerate_test, gamma_and_freerate_are_mutually_exclusive) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(6, 50, 3, two_class_rate);
  auto run = make_run(pool, tree, 1, true);
  run->set_alpha_move_enabled(true);
  EXPECT_THROW(run->set_freerate(make_initial_freerate(2)), std::invalid_argument);
  run->set_alpha_move_enabled(false);
  run->set_freerate(make_initial_freerate(2));
  EXPECT_THROW(run->set_alpha_move_enabled(true), std::invalid_argument);
  auto bad = make_initial_freerate(2);
  bad.r = {1.0, 1.0};
  EXPECT_THROW(run->set_freerate(bad), std::invalid_argument);
  run->set_freerate(std::nullopt);
  EXPECT_FALSE(run->freerate().has_value());
  EXPECT_TRUE(std::ranges::all_of(run->nu(), [](double nu) { return nu == 1.0; }));
}

TEST(Freerate_test, the_local_block_update_rejects_freerate) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(6, 50, 3, two_class_rate);
  auto run = make_run(pool, tree, 1, false);
  run->set_freerate(make_initial_freerate(2));
  auto lb = Run::Local_block_settings{};
  lb.every = 1;
  EXPECT_THROW(run->set_local_block_settings(lb), std::invalid_argument);
}

class Freerate_run_test : public testing::TestWithParam<std::tuple<bool, int>> {};

TEST_P(Freerate_run_test, incremental_and_fresh_posteriors_agree_over_long_runs) {
  auto [fixed_topology, K] = GetParam();
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(12, 400, 3333, two_class_rate);
  auto run = make_run(pool, tree, 31, fixed_topology);
  auto model = parse_subst_model("GTR");
  model.mu = k_mu;
  model.pi_a = Seq_vector<double>{0.31, 0.19, 0.17, 0.33};
  run->set_subst_model(model);
  run->set_freerate(make_initial_freerate(K));
  for (auto batch = 0; batch != 5; ++batch) {
    run->do_mcmc_steps(4000);
    auto fresh = run->calc_cur_log_G();
    EXPECT_NEAR(run->log_G(), fresh, 1e-6 * std::max(1.0, std::abs(fresh))) << "batch " << batch;
    auto priors = run->calc_cur_log_other_priors();
    EXPECT_NEAR(run->log_other_priors(), priors, 1e-6 * std::max(1.0, std::abs(priors))) << "batch " << batch;
    const auto& fr = *run->freerate();
    auto sum_w = 0.0;
    auto sum_x = 0.0;
    for (auto k = 0; k != K; ++k) { sum_w += fr.w[k]; sum_x += fr.w[k] * fr.r[k]; }
    EXPECT_NEAR(sum_w, 1.0, 1e-12);
    EXPECT_NEAR(sum_x, 1.0, 1e-12);
    for (auto l = Site_index{0}; l != run->tree().num_sites(); ++l) {
      ASSERT_EQ(run->nu()[l], fr.r[run->freerate_categories()[l]]);
    }
  }
  EXPECT_GT(run->freerate_move_counts().weight_proposed, 0);
}

INSTANTIATE_TEST_SUITE_P(Topology_and_categories, Freerate_run_test,
                         testing::Combine(testing::Bool(), testing::Values(2, 4)),
                         [](const testing::TestParamInfo<std::tuple<bool, int>>& info) {
                           return absl::StrFormat("%s_K%d", std::get<0>(info.param) ? "fixed" : "free",
                                                  std::get<1>(info.param)); });

TEST(Freerate_test, the_site_rate_multiplies_the_partition_rate_once) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(8, 120, 77, two_class_rate);
  auto run = make_run(pool, tree, 3, true);
  auto config_text = std::string{"version 1\npartition first\n  sites 1-60\nend\npartition second\n  sites 61-120\nend\n"};
  auto is = std::istringstream{config_text};
  run->set_site_partition(read_site_partition_config(is));
  run->set_site_partition_rates({0.5, 1.5});
  run->set_freerate(Freerate_model{.w = {0.5, 0.5}, .r = {0.4, 1.6}});
  run->gibbs_sample_freerate_categories();
  auto evo = run->evo();
  for (auto l = Site_index{0}; l != run->tree().num_sites(); ++l) {
    // the total rate of a site is mu x partition rate x category rate
    auto partition_rate = l < 60 ? 0.5 : 1.5;
    EXPECT_NEAR(evo.mu_l(l), run->mu() * partition_rate, 1e-15 * run->mu());
    EXPECT_EQ(evo.nu_l[l], run->freerate()->r[run->freerate_categories()[l]]);
  }
  EXPECT_NEAR(run->log_G(), independent_log_G(run->tree(), evo), 1e-7 * std::abs(run->log_G()));
}

TEST(Freerate_test, saved_runs_restore_freerate_and_old_files_mean_none) {
  auto pool = ctpl::thread_pool{1};
  auto tree = make_tree(8, 100, 11, two_class_rate);
  auto run = make_run(pool, tree, 7, true);
  run->set_pop_model(std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 1.0));  // saved runs keep exponential models
  run->set_freerate(Freerate_model{.w = {0.3, 0.7}, .r = {0.2, (1.0 - 0.3 * 0.2) / 0.7},
                                   .weight_prior_concentration = 1.5, .share_prior_concentration = 0.5});
  run->gibbs_sample_freerate_categories();
  auto params = run_to_api_params(*run);

  auto restored = make_run(pool, tree, 99, true);
  restored->set_pop_model(std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 1.0));
  apply_api_params_to_run(params.data(), *restored);
  ASSERT_TRUE(restored->freerate().has_value());
  EXPECT_EQ(restored->freerate()->w, run->freerate()->w);
  EXPECT_EQ(restored->freerate()->r, run->freerate()->r);
  EXPECT_EQ(restored->freerate()->weight_prior_concentration, 1.5);
  EXPECT_EQ(restored->freerate()->share_prior_concentration, 0.5);
  EXPECT_EQ(restored->freerate_categories(), run->freerate_categories());
  EXPECT_EQ(restored->nu(), run->nu());
  EXPECT_NEAR(restored->log_other_priors(), run->log_other_priors(), 1e-9);

  // A file written without FreeRate (as every file before these fields) restores to no FreeRate
  auto plain = make_run(pool, tree, 7, true);
  plain->set_pop_model(std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 1.0));
  auto plain_params = run_to_api_params(*plain);
  apply_api_params_to_run(plain_params.data(), *restored);
  EXPECT_FALSE(restored->freerate().has_value());
  EXPECT_TRUE(restored->freerate_categories().empty());
  EXPECT_TRUE(std::ranges::all_of(restored->nu(), [](double nu) { return nu == 1.0; }));
}

}  // namespace delphy
