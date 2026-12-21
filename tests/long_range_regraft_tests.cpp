// Tests for the opt-in long-range regraft of Run: settings validation, the supported model, that it changes
// nothing when off, and that runs with it on stay valid and reproducible.  All numbers are test inputs.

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

namespace delphy {

namespace {

constexpr auto k_sites = 400;
constexpr auto k_tips = 12;

// Tips at time 0 with sequences that differ from an all-A reference at a few sites; the last 40 sites are
// constant at every tip.
auto make_tips(uint64_t seed) -> std::vector<Tip_desc> {
  auto g = std::mt19937_64{seed};
  auto tips = std::vector<Tip_desc>{};
  for (auto i = 0; i != k_tips; ++i) {
    auto td = Tip_desc{};
    td.name = absl::StrFormat("T%02d", i);
    td.t_min = td.t_max = 0.0f;
    for (auto s = 0; s != k_sites - 40; ++s) {
      if (g() % 40 == 0 || (s % 7 == 0 && i % 3 == 0)) {
        td.seq_deltas.push_back(Seq_delta{s, Real_seq_letter::A, Real_seq_letter::G});
      }
    }
    tips.push_back(std::move(td));
  }
  return tips;
}

auto make_run(ctpl::thread_pool& pool, uint32_t seed) -> std::unique_ptr<Run> {
  auto bitgen = std::mt19937{seed};
  auto tree = build_usher_like_tree(Real_sequence(k_sites, Real_seq_letter::A), make_tips(seed), bitgen);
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

auto lr_on(uint64_t seed, int count = 1) -> Run::Long_range_regraft_settings {
  auto s = Run::Long_range_regraft_settings{};
  s.every = 1;
  s.count = count;
  s.seed = seed;
  s.grouped_constant_sites = {40, 0, 0, 0};
  return s;
}

}  // namespace

TEST(Long_range_regraft_test, rejects_invalid_settings) {
  auto pool = ctpl::thread_pool{1};
  auto run = make_run(pool, 1);
  auto s = lr_on(5);
  s.every = -1;
  EXPECT_THROW(run->set_long_range_regraft_settings(s), std::invalid_argument);
  s = lr_on(5);
  s.count = 0;
  EXPECT_THROW(run->set_long_range_regraft_settings(s), std::invalid_argument);
  s = lr_on(5);
  s.grouped_constant_sites = {-1, 0, 0, 0};
  EXPECT_THROW(run->set_long_range_regraft_settings(s), std::invalid_argument);
  s = lr_on(5);
  s.grouped_constant_sites = {k_sites, 1, 0, 0};
  EXPECT_THROW(run->set_long_range_regraft_settings(s), std::invalid_argument);
  EXPECT_NO_THROW(run->set_long_range_regraft_settings(lr_on(5)));
  EXPECT_NO_THROW(run->set_long_range_regraft_settings(Run::Long_range_regraft_settings{}));
}

TEST(Long_range_regraft_test, rejects_unsupported_models) {
  auto pool = ctpl::thread_pool{2};
  {
    auto run = make_run(pool, 1);
    run->set_exact_coalescent_correction(false);
    EXPECT_THROW(run->set_long_range_regraft_settings(lr_on(5)), std::invalid_argument);
  }
  {
    auto run = make_run(pool, 1);
    run->set_num_parts(2);
    EXPECT_THROW(run->set_long_range_regraft_settings(lr_on(5)), std::invalid_argument);
  }
  {
    auto run = make_run(pool, 1);
    run->set_topology_moves_enabled(false);
    EXPECT_THROW(run->set_long_range_regraft_settings(lr_on(5)), std::invalid_argument);
  }
  {
    auto run = make_run(pool, 1);
    run->set_alpha_move_enabled(true);
    EXPECT_THROW(run->set_long_range_regraft_settings(lr_on(5)), std::invalid_argument);
  }
  {
    auto run = make_run(pool, 1);
    run->set_pop_model(std::make_shared<Skygrid_pop_model>(
        std::vector<double>{-8000.0, -4000.0, -2000.0, 0.0}, std::vector<double>{7.0, 6.5, 6.0, 6.0},
        Skygrid_pop_model::Type::k_log_linear));
    EXPECT_THROW(run->set_long_range_regraft_settings(lr_on(5)), std::invalid_argument);
  }
  {
    // Turning it off needs no supported model
    auto run = make_run(pool, 1);
    run->set_exact_coalescent_correction(false);
    EXPECT_NO_THROW(run->set_long_range_regraft_settings(Run::Long_range_regraft_settings{}));
  }
}

TEST(Long_range_regraft_test, off_changes_nothing) {
  auto pool = ctpl::thread_pool{1};
  auto plain = make_run(pool, 3);
  auto off = make_run(pool, 3);
  off->set_long_range_regraft_settings(Run::Long_range_regraft_settings{});
  for (auto i = 0; i != 30; ++i) {
    plain->do_mcmc_steps(40);
    off->do_mcmc_steps(40);
  }
  EXPECT_EQ(state_text(*plain), state_text(*off));
  EXPECT_EQ(off->long_range_regraft_counts().proposed, 0);
}

TEST(Long_range_regraft_test, on_runs_valid_and_reproducible) {
  auto pool = ctpl::thread_pool{1};
  auto a = make_run(pool, 4);
  auto b = make_run(pool, 4);
  auto c = make_run(pool, 4);
  a->set_long_range_regraft_settings(lr_on(77, 2));
  b->set_long_range_regraft_settings(lr_on(77, 2));
  c->set_long_range_regraft_settings(lr_on(78, 2));
  constexpr auto k_batches = 60;
  for (auto i = 0; i != k_batches; ++i) {
    a->do_mcmc_steps(40);
    b->do_mcmc_steps(40);
    c->do_mcmc_steps(40);
    assert_phylo_tree_integrity(a->tree());
  }
  const auto& n = a->long_range_regraft_counts();
  EXPECT_EQ(n.proposed, 2 * k_batches);
  EXPECT_GT(n.accepted, 0);
  EXPECT_LE(n.accepted + n.stopped, n.proposed);
  EXPECT_EQ(state_text(*a), state_text(*b));
  EXPECT_NE(state_text(*a), state_text(*c));
}

TEST(Long_range_regraft_test, every_counts_batches) {
  auto pool = ctpl::thread_pool{1};
  auto run = make_run(pool, 6);
  auto s = lr_on(9);
  s.every = 3;
  run->set_long_range_regraft_settings(s);
  for (auto i = 0; i != 30; ++i) { run->do_mcmc_steps(40); }
  EXPECT_EQ(run->long_range_regraft_counts().proposed, 10);
}

}  // namespace delphy
