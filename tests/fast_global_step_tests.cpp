#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "ctpl_stl.h"

#include "coalescent_grid.h"
#include "pop_model.h"
#include "run.h"

namespace delphy {

namespace {

// Kingman genealogy under a constant population of `n0` days; the first `num_ancient` tips are sampled
// `ancient_span` days before the others (spread evenly), so that the tree is heterochronous when it is non-zero.
auto random_genealogy(int num_tips, int num_ancient, double ancient_span, double n0, uint64_t seed) -> Phylo_tree {
  auto rng = std::mt19937_64{seed};
  auto tree = Phylo_tree{2 * num_tips - 1};
  tree.ref_sequence = Real_sequence(1, Real_seq_letter::A);
  auto pending = std::vector<std::pair<double, Node_index>>{};  // (age, tip)
  for (auto i = 0; i != num_tips; ++i) {
    auto age = i < num_ancient ? ancient_span * (i + 1) / num_ancient : 0.0;
    tree.at(i).t = tree.at(i).t_min = tree.at(i).t_max = -age;
    tree.at(i).name = "S" + std::to_string(i);
    pending.emplace_back(age, i);
  }
  std::ranges::sort(pending);
  auto active = std::vector<Node_index>{};
  auto next_tip = 0;
  auto age = 0.0;
  auto next = Node_index{num_tips};
  while (next_tip < num_tips || std::ssize(active) > 1) {
    while (next_tip < num_tips && pending[next_tip].first <= age) { active.push_back(pending[next_tip++].second); }
    auto k = static_cast<double>(std::ssize(active));
    auto wait = k >= 2 ? std::exponential_distribution<double>{k * (k - 1) / 2.0 / n0}(rng)
                       : std::numeric_limits<double>::infinity();
    if (next_tip < num_tips && age + wait > pending[next_tip].first) {
      age = pending[next_tip].first;
      continue;
    }
    age += wait;
    auto i = rng() % active.size(); auto x = active[i]; active[i] = active.back(); active.pop_back();
    auto j = rng() % active.size(); auto y = active[j]; active[j] = active.back(); active.pop_back();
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
  return tree;
}

}  // namespace

// The sufficient statistics reproduce the exact Kingman density of the general evaluation, for one and several
// sampling dates, constant and growing or shrinking populations and several reference times t0.
TEST(Fast_global_step_test, the_sufficient_statistics_give_the_exact_density) {
  auto rng = std::mt19937_64{20261204};
  auto worst = 0.0;
  for (auto num_tips : {2, 10, 100, 500}) {
    for (auto num_ancient : {0, num_tips / 5}) {
      auto n0_true = 3.0e4 * 365.0;
      auto tree = random_genealogy(num_tips, num_ancient, 0.5 * n0_true, n0_true, rng());
      auto events = coalescent_event_times_of(tree);
      auto t_root = tree.at(tree.root).t;
      for (auto t0 : {0.0, -1.0e4, t_root, 3.0e5}) {
        auto stats = calc_exp_coalescent_stats(events, t0);
        EXPECT_EQ(stats.n_coal, num_tips - 1);
        for (auto g : {0.0, 1e-7, -1e-7, 2e-6, -2e-6, 1e-4}) {
          for (auto n0 : {1.0e3, 1.0e6, 5.0e7}) {
            auto model = Exp_pop_model{t0, n0, g, 0.0};
            auto expected = calc_exact_coalescent_log_prior(events, model);
            auto S = exp_coalescent_intensity_sum(stats, g);
            auto actual = exp_coalescent_log_prior(stats, n0, g, S);
            if (not std::isfinite(expected)) { continue; }
            auto rel = std::abs(actual - expected) / std::max(1.0, std::abs(expected));
            worst = std::max(worst, rel);
            EXPECT_LT(rel, 1e-12) << num_tips << " tips, " << num_ancient << " ancient, t0 " << t0
                                  << ", g " << g << ", n0 " << n0 << ": " << actual << " vs " << expected;
          }
        }
      }
    }
  }
  std::cerr << "largest relative difference " << worst << "\n";
}

// With a population floor that the curve never reaches in the span of the genealogy the floored model is the
// unfloored one there; where it is reached the statistics are not used
TEST(Fast_global_step_test, the_floor_check_matches_the_floored_model) {
  auto tree = random_genealogy(50, 10, 1.0e6, 1.0e7, 7);
  auto events = coalescent_event_times_of(tree);
  auto stats = calc_exp_coalescent_stats(events, 0.0);
  for (auto g : {0.0, 1e-6, -1e-6}) {
    for (auto min_pop : {1.0, 1.0e5, 1.0e6, 1.0e8}) {
      auto n0 = 1.0e7;
      auto floored = Exp_pop_model{0.0, n0, g, min_pop};
      auto exact = calc_exact_coalescent_log_prior(events, floored);
      auto inactive = exp_coalescent_floor_inactive(stats, n0, g, min_pop);
      auto oldest = floored.pop_at_time(stats.t_min) == n0 * std::exp(g * stats.t_min);
      auto youngest = floored.pop_at_time(stats.t_max) == n0 * std::exp(g * stats.t_max);
      EXPECT_EQ(inactive, oldest && youngest) << g << " " << min_pop;
      if (inactive) {
        auto S = exp_coalescent_intensity_sum(stats, g);
        EXPECT_NEAR(exp_coalescent_log_prior(stats, n0, g, S), exact, 1e-12 * std::abs(exact));
      }
    }
  }
}

namespace {

auto make_run(ctpl::thread_pool& pool, const Phylo_tree& tree, uint32_t seed, bool exact, bool fast, bool sample_g)
    -> std::unique_ptr<Run> {
  constexpr auto t_step = 500.0 * 365.0;
  auto run = std::make_unique<Run>(pool, std::mt19937{seed}, seed, tree, t_step);
  run->set_topology_moves_enabled(false);
  run->set_coal_prior_fixed_t_step(t_step);
  run->set_local_moves_per_global_move(40);
  run->set_mu(1e-14);
  run->set_mu_move_enabled(false);
  run->set_alpha_move_enabled(false);
  run->set_pop_model(std::make_shared<Exp_pop_model>(0.0, 2.0e7, 0.0, 365.0));
  run->set_pop_inv_n0_prior_alpha(3.0);
  run->set_pop_inv_n0_prior_beta(4.0e7);
  run->set_pop_growth_rate_move_enabled(sample_g);
  run->set_pop_g_prior_mu(0.0);
  run->set_pop_g_prior_scale(1e-6);
  run->set_pop_g_move_window(1e-6);
  if (exact) { run->set_exact_coalescent_correction(true); }
  run->set_fast_global_step(fast);
  return run;
}

}  // namespace

// Without the exact correction the option changes nothing: the population moves are the historical ones
TEST(Fast_global_step_test, without_the_exact_correction_the_chain_is_unchanged) {
  auto pool = ctpl::thread_pool{1};
  auto tree = random_genealogy(16, 4, 2.0e6, 2.0e7, 3);
  auto plain = make_run(pool, tree, 5, false, false, true);
  auto fast = make_run(pool, tree, 5, false, true, true);
  for (auto i = 0; i != 50; ++i) {
    plain->do_mcmc_steps(40);
    fast->do_mcmc_steps(40);
    ASSERT_EQ(plain->log_posterior(), fast->log_posterior()) << i;
  }
  const auto& a = static_cast<const Exp_pop_model&>(plain->pop_model());
  const auto& b = static_cast<const Exp_pop_model&>(fast->pop_model());
  EXPECT_EQ(a.pop_at_t0(), b.pop_at_t0());
  EXPECT_EQ(a.growth_rate(), b.growth_rate());
}

// After every global step the maintained coalescent term of the target equals the exact density recomputed from
// scratch (Debug builds also compare the cell prior with its recomputation in `check_derived_quantities`)
TEST(Fast_global_step_test, the_maintained_coalescent_terms_equal_a_fresh_recomputation) {
  auto pool = ctpl::thread_pool{2};
  for (auto sample_g : {false, true}) {
    auto tree = random_genealogy(30, 6, 3.0e6, 2.0e7, 11);
    auto run = make_run(pool, tree, 9, true, true, sample_g);
    for (auto i = 0; i != 100; ++i) {
      run->do_mcmc_steps(40);
      auto exact = calc_exact_coalescent_log_prior(coalescent_event_times_of(run->tree()), run->pop_model());
      ASSERT_NEAR(run->log_coalescent_prior(), exact, 1e-9 * std::abs(exact)) << i;
    }
    EXPECT_GT(run->pop_size_moves_accepted(), 0);
    if (sample_g) { EXPECT_GT(run->pop_growth_rate_moves_accepted(), 0); }
  }
}

}  // namespace delphy
