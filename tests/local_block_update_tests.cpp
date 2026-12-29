// Tests for the opt-in local block update of Run: settings validation, the supported model, that it changes nothing
// when off, that runs with it on stay valid and reproducible alone, with the long-range regraft and with more
// threads, and its schedule.  All numbers are test inputs.  The statistical checks against an independent reference
// are in lr_verify/block_verify.cpp.

#include "gtest/gtest.h"

#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/strings/str_format.h"
#include "ctpl_stl.h"

#include "phylo_tree.h"
#include "pop_model.h"
#include "run.h"
#include "site_partition.h"

namespace delphy {

namespace {

constexpr auto k_sites = 400;
constexpr auto k_tips = 14;

auto make_tips(uint64_t seed, bool hetero) -> std::vector<Tip_desc> {
  auto g = std::mt19937_64{seed};
  auto tips = std::vector<Tip_desc>{};
  for (auto i = 0; i != k_tips; ++i) {
    auto td = Tip_desc{};
    td.name = absl::StrFormat("T%02d", i);
    td.t_min = td.t_max = hetero ? -static_cast<float>(37 * (i % 4)) : 0.0f;
    for (auto s = 0; s != k_sites - 40; ++s) {
      if (g() % 40 == 0 || (s % 7 == 0 && i % 3 == 0)) {
        td.seq_deltas.push_back(Seq_delta{s, Real_seq_letter::A, Real_seq_letter::G});
      }
    }
    tips.push_back(std::move(td));
  }
  return tips;
}

auto make_run(ctpl::thread_pool& pool, uint32_t seed, bool hetero = false) -> std::unique_ptr<Run> {
  auto bitgen = std::mt19937{seed};
  auto tree = build_usher_like_tree(Real_sequence(k_sites, Real_seq_letter::A), make_tips(seed, hetero), bitgen);
  auto run = std::make_unique<Run>(pool, std::mt19937{seed}, seed, tree, 20.0);
  run->set_pop_model(std::make_shared<Skygrid_pop_model>(
      std::vector<double>{-8000.0, -4000.0, -2000.0, 0.0}, std::vector<double>{7.0, 6.5, 6.0, 6.0},
      Skygrid_pop_model::Type::k_staircase));
  run->set_mu(2e-5);
  run->set_alpha_move_enabled(false);
  run->set_num_parts(1);
  run->set_topology_moves_enabled(true);
  run->set_coal_prior_fixed_t_step(20.0);
  run->set_exact_coalescent_correction(true);
  run->set_local_moves_per_global_move(40);
  return run;
}

auto state_text(const Run& run) -> std::string {
  auto os = std::ostringstream{};
  os << std::hexfloat << run.log_posterior() << ' ' << run.step() << '\n';
  const auto& t = run.tree();
  for (auto v = 0; v != std::ssize(t); ++v) {
    os << v << ' ' << t.at(v).parent << ' ' << t.at(v).t;
    for (const auto& m : t.at(v).mutations) { os << ' ' << m.site << ':' << m.t; }
    os << '\n';
  }
  return os.str();
}

auto block_on(uint64_t seed, int every = 1, int count = 1) -> Run::Local_block_settings {
  auto s = Run::Local_block_settings{};
  s.every = every;
  s.count = count;
  s.seed = seed;
  s.grouped_constant_sites = {{40, 0, 0, 0}};
  return s;
}

auto lr_on(uint64_t seed, int count) -> Run::Long_range_regraft_settings {
  auto s = Run::Long_range_regraft_settings{};
  s.every = 1;
  s.count = count;
  s.seed = seed;
  s.grouped_constant_sites = {{40, 0, 0, 0}};
  return s;
}

auto expect_consistent(Run& run) -> void {
  assert_phylo_tree_integrity(run.tree());
  auto p = run.log_posterior();
  run.invalidate_derived_quantities();
  EXPECT_NEAR(run.log_posterior(), p, 1e-6 * std::abs(p));
}

}  // namespace

TEST(Local_block_update_test, rejects_invalid_settings) {
  auto pool = ctpl::thread_pool{1};
  auto run = make_run(pool, 1);
  auto s = block_on(5);
  s.every = -2;
  EXPECT_THROW(run->set_local_block_settings(s), std::invalid_argument);
  s = block_on(5);
  s.count = 0;
  EXPECT_THROW(run->set_local_block_settings(s), std::invalid_argument);
  s = block_on(5);
  s.grouped_constant_sites = {{-1, 0, 0, 0}};
  EXPECT_THROW(run->set_local_block_settings(s), std::invalid_argument);
  s = block_on(5);
  s.grouped_constant_sites = {{k_sites, 1, 0, 0}};
  EXPECT_THROW(run->set_local_block_settings(s), std::invalid_argument);
  EXPECT_NO_THROW(run->set_local_block_settings(block_on(5)));
  EXPECT_NO_THROW(run->set_local_block_settings(Run::Local_block_settings{}));
}

TEST(Local_block_update_test, rejects_unsupported_models) {
  auto pool = ctpl::thread_pool{2};
  auto refused = [&](auto&& change) {
    auto run = make_run(pool, 1);
    change(*run);
    EXPECT_THROW(run->set_local_block_settings(block_on(5)), std::invalid_argument);
  };
  refused([](delphy::Run& r) { r.set_exact_coalescent_correction(false); });
  refused([](delphy::Run& r) { r.set_num_parts(2); });
  refused([](delphy::Run& r) { r.set_topology_moves_enabled(false); });
  refused([](delphy::Run& r) { r.set_mpox_hack_enabled(true); });
  {
    auto run = make_run(pool, 1);
    run->set_num_parts(2);
    run->set_threshold_partitioning(true);
    EXPECT_NO_THROW(run->set_local_block_settings(block_on(5)));
  }
  {
    auto run = make_run(pool, 1);
    run->set_exact_coalescent_correction(false);
    EXPECT_NO_THROW(run->set_local_block_settings(Run::Local_block_settings{}));
  }
}

TEST(Local_block_update_test, off_changes_nothing) {
  auto pool = ctpl::thread_pool{1};
  auto plain = make_run(pool, 3);
  auto off = make_run(pool, 3);
  off->set_local_block_settings(Run::Local_block_settings{});
  for (auto i = 0; i != 30; ++i) {
    plain->do_mcmc_steps(40);
    off->do_mcmc_steps(40);
  }
  EXPECT_EQ(state_text(*plain), state_text(*off));
  EXPECT_EQ(off->local_block_counts().proposed, 0);
}

TEST(Local_block_update_test, on_runs_valid_and_reproducible) {
  for (auto hetero : {false, true}) {
    auto pool = ctpl::thread_pool{1};
    auto a = make_run(pool, 4, hetero);
    auto b = make_run(pool, 4, hetero);
    auto c = make_run(pool, 4, hetero);
    a->set_local_block_settings(block_on(77, 1, 2));
    b->set_local_block_settings(block_on(77, 1, 2));
    c->set_local_block_settings(block_on(78, 1, 2));
    constexpr auto k_batches = 60;
    for (auto i = 0; i != k_batches; ++i) {
      a->do_mcmc_steps(40);
      b->do_mcmc_steps(40);
      c->do_mcmc_steps(40);
      assert_phylo_tree_integrity(a->tree());
    }
    const auto& n = a->local_block_counts();
    EXPECT_EQ(n.proposed, 2 * k_batches);
    EXPECT_GT(n.accepted, 0);
    EXPECT_GT(n.resolution_changed, 0);
    EXPECT_LE(n.accepted, n.stops[0]);
    EXPECT_EQ(state_text(*a), state_text(*b));
    EXPECT_NE(state_text(*a), state_text(*c));
    expect_consistent(*a);
  }
}

TEST(Local_block_update_test, historical_schedule_with_long_range_regraft) {
  // Two long-range regrafts at every boundary, one local block update every third boundary, after them
  auto pool = ctpl::thread_pool{1};
  auto run = make_run(pool, 6);
  run->set_long_range_regraft_settings(lr_on(9, 2));
  run->set_local_block_settings(block_on(10, 3, 1));
  for (auto i = 0; i != 30; ++i) { run->do_mcmc_steps(40); }
  EXPECT_EQ(run->long_range_regraft_counts().proposed, 60);
  EXPECT_EQ(run->local_block_counts().scheduled, 10);
  EXPECT_EQ(run->local_block_counts().proposed, 10);
  expect_consistent(*run);
  // Calls spanning several boundaries see each one once
  auto other = make_run(pool, 6);
  other->set_long_range_regraft_settings(lr_on(9, 2));
  other->set_local_block_settings(block_on(10, 3, 1));
  for (auto i = 0; i != 10; ++i) { other->do_mcmc_steps(120); }
  EXPECT_EQ(other->local_block_counts().scheduled, 10);
}

TEST(Local_block_update_test, threshold_partition_threads_and_site_partitions) {
  for (auto threads : {2, 4}) {
    auto pool = ctpl::thread_pool{threads};
    auto make = [&] {
      auto run = make_run(pool, 8);
      auto text = absl::StrFormat("version 1\n\npartition first\n  sites 1-%d\nend\n\n"
                                  "partition second\n  sites %d-%d\nend\n", k_sites / 2, k_sites / 2 + 1, k_sites);
      auto is = std::istringstream{text};
      run->set_site_partition(read_site_partition_config(is));
      run->set_site_partition_rates({0.5, 1.5});
      run->set_num_parts(threads);
      run->set_threshold_partitioning(true);
      run->set_long_range_regraft_settings(lr_on(31, 2));
      run->set_local_block_settings(block_on(32, 1, 1));
      return run;
    };
    auto a = make(), b = make();
    for (auto i = 0; i != 60; ++i) {
      a->do_mcmc_steps(40);
      b->do_mcmc_steps(40);
    }
    EXPECT_EQ(a->local_block_counts().proposed, 60);
    EXPECT_GT(a->local_block_counts().accepted, 0);
    EXPECT_EQ(state_text(*a), state_text(*b));
    expect_consistent(*a);
  }
}

// Continuous per-site rate multipliers: with alpha moves on, the multipliers change during the run and the block
// update uses each site's own; one and two threads, reproducible, consistent after every batch
TEST(Local_block_update_test, site_rate_heterogeneity) {
  for (auto threads : {1, 2}) {
    SCOPED_TRACE(threads);
    auto pool = ctpl::thread_pool{threads};
    auto make = [&] {
      auto run = make_run(pool, 14, true);
      run->set_alpha(0.4);
      auto nu = std::vector<double>(k_sites);
      for (auto l = 0; l != k_sites; ++l) { nu[l] = 0.2 + 0.3 * (l % 9); }
      run->set_nu(nu);
      run->set_alpha_move_enabled(true);
      run->set_num_parts(threads);
      run->set_threshold_partitioning(threads > 1);
      run->set_long_range_regraft_settings(lr_on(41, 1));
      run->set_local_block_settings(block_on(42, 1, 2));
      return run;
    };
    auto a = make(), b = make();
    for (auto i = 0; i != 50; ++i) {
      a->do_mcmc_steps(40);
      b->do_mcmc_steps(40);
      expect_consistent(*a);
    }
    EXPECT_NE(a->alpha(), 0.4);
    EXPECT_GT(a->local_block_counts().accepted, 0);
    EXPECT_GT(a->local_block_counts().resolution_changed, 0);
    EXPECT_EQ(state_text(*a), state_text(*b));
  }
}

TEST(Local_block_update_test, population_models) {
  auto pool = ctpl::thread_pool{1};
  auto models = std::vector<std::shared_ptr<Pop_model>>{
      std::make_shared<Const_pop_model>(800.0), std::make_shared<Exp_pop_model>(0.0, 800.0, 1e-4, 1.0),
      std::make_shared<Skygrid_pop_model>(std::vector<double>{-8000.0, -4000.0, -2000.0, 0.0},
                                          std::vector<double>{7.0, 6.5, 6.0, 6.0},
                                          Skygrid_pop_model::Type::k_log_linear)};
  for (const auto& pop : models) {
    auto run = make_run(pool, 12, true);
    run->set_pop_model(pop);
    run->set_local_block_settings(block_on(13, 1, 2));
    for (auto i = 0; i != 40; ++i) { run->do_mcmc_steps(40); }
    EXPECT_GT(run->local_block_counts().accepted, 0);
    expect_consistent(*run);
  }
}

}  // namespace delphy
