// Tests of the schedule of the opt-in moves made at batch boundaries (the long-range regraft and the local block
// update): their order when both are due, that a chain does not depend on how its steps are split into calls, and that
// a run restored from saved parameters continues exactly like the uninterrupted one.  All numbers are test inputs.

#include "gtest/gtest.h"

#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/strings/str_format.h"
#include "ctpl_stl.h"

#include "api.h"
#include "calibration.h"
#include "phylo_tree.h"
#include "pop_model.h"
#include "run.h"

namespace delphy {

namespace {

constexpr auto k_sites = 400;
constexpr auto k_tips = 14;
constexpr auto k_batch = 40;

auto make_tips(uint64_t seed) -> std::vector<Tip_desc> {
  auto g = std::mt19937_64{seed};
  auto tips = std::vector<Tip_desc>{};
  for (auto i = 0; i != k_tips; ++i) {
    auto td = Tip_desc{};
    td.name = absl::StrFormat("T%02d", i);
    td.t_min = td.t_max = -static_cast<float>(29 * (i % 3));
    for (auto s = 0; s != k_sites - 40; ++s) {
      if (g() % 40 == 0 || (s % 7 == 0 && i % 3 == 0)) {
        td.seq_deltas.push_back(Seq_delta{s, Real_seq_letter::A, Real_seq_letter::G});
      }
    }
    tips.push_back(std::move(td));
  }
  return tips;
}

struct Config {
  bool lr = false;
  bool block = false;
  int threads = 1;
  Run::Boundary_move_order order = Run::Boundary_move_order::lr_first;
};

auto describe(const Config& c) -> std::string {
  return absl::StrFormat("LR %s, block %s, %d thread(s), %s", c.lr ? "on" : "off", c.block ? "on" : "off", c.threads,
                         c.order == Run::Boundary_move_order::lr_first ? "lr-first" : "block-first");
}

auto all_configs() -> std::vector<Config> {
  auto out = std::vector<Config>{};
  for (auto lr : {false, true}) {
    for (auto block : {false, true}) {
      for (auto threads : {1, 2}) {
        for (auto order : {Run::Boundary_move_order::lr_first, Run::Boundary_move_order::block_first}) {
          out.push_back({lr, block, threads, order});
        }
      }
    }
  }
  return out;
}

auto lr_settings(int every, int count, uint64_t seed) -> Run::Long_range_regraft_settings {
  auto s = Run::Long_range_regraft_settings{};
  s.every = every;
  s.count = count;
  s.seed = seed;
  s.grouped_constant_sites = {{40, 0, 0, 0}};
  return s;
}

auto block_settings(int every, int count, uint64_t seed) -> Run::Local_block_settings {
  auto s = Run::Local_block_settings{};
  s.every = every;
  s.count = count;
  s.seed = seed;
  s.grouped_constant_sites = {{40, 0, 0, 0}};
  return s;
}

auto make_tree(uint32_t seed) -> Phylo_tree {
  auto bitgen = std::mt19937{seed};
  return build_usher_like_tree(Real_sequence(k_sites, Real_seq_letter::A), make_tips(seed), bitgen);
}

// Everything but the opt-in boundary moves, as a fresh run (or a restored one before its parameters are applied)
auto make_bare_run(ctpl::thread_pool& pool, const Phylo_tree& tree, uint32_t seed, int threads) -> std::unique_ptr<Run> {
  auto run = std::make_unique<Run>(pool, std::mt19937{seed}, seed, tree, 20.0);
  run->set_pop_model(std::make_shared<Skygrid_pop_model>(
      std::vector<double>{-8000.0, -4000.0, -2000.0, 0.0}, std::vector<double>{7.0, 6.5, 6.0, 6.0},
      Skygrid_pop_model::Type::k_staircase));
  run->set_mu(2e-5);
  run->set_alpha_move_enabled(false);
  run->set_num_parts(threads);
  run->set_threshold_partitioning(threads > 1);
  run->set_topology_moves_enabled(true);
  run->set_coal_prior_fixed_t_step(20.0);
  run->set_exact_coalescent_correction(true);
  run->set_local_moves_per_global_move(k_batch);
  return run;
}

// The historical schedule: two long-range regrafts after every batch, one local block update after every third
auto make_run(ctpl::thread_pool& pool, const Config& c, uint32_t seed = 6) -> std::unique_ptr<Run> {
  auto run = make_bare_run(pool, make_tree(seed), seed, c.threads);
  if (c.lr) { run->set_long_range_regraft_settings(lr_settings(1, 2, 9)); }
  if (c.block) { run->set_local_block_settings(block_settings(3, 1, 10)); }
  run->set_boundary_move_order(c.order);
  return run;
}

// The whole chain state, bit for bit: tree, parameters, step and every random number stream
auto state_text(const Run& run) -> std::string {
  auto os = std::ostringstream{};
  os << std::hexfloat << run.log_posterior() << ' ' << run.step() << ' ' << run.mu() << '\n';
  for (auto g : static_cast<const Skygrid_pop_model&>(run.pop_model()).gamma()) { os << g << ' '; }
  os << '\n';
  const auto& t = run.tree();
  for (auto v = 0; v != std::ssize(t); ++v) {
    os << v << ' ' << t.at(v).parent << ' ' << t.at(v).t;
    for (const auto& m : t.at(v).mutations) { os << ' ' << m.site << ':' << m.t; }
    os << '\n';
  }
  auto resume = run.resume_state();
  os << resume.prng << '\n';
  for (const auto& s : resume.sub_prngs) { os << s << '\n'; }
  os << run.long_range_regraft_stream_state() << '\n';
  for (const auto& s : run.local_block_stream_states()) { os << s << '\n'; }
  return os.str();
}

auto expect_consistent(Run& run) -> void {
  assert_phylo_tree_integrity(run.tree());
  auto p = run.log_posterior();
  run.invalidate_derived_quantities();
  EXPECT_NEAR(run.log_posterior(), p, 1e-6 * std::abs(p));
}

}  // namespace

// The default order is the order of the built-in moves since they were added: a run left at the default and one set
// to lr-first are the same chain; block-first runs the same number of each move
TEST(Boundary_schedule_test, the_default_order_is_lr_first) {
  auto pool = ctpl::thread_pool{1};
  auto c = Config{.lr = true, .block = true};
  auto plain = make_bare_run(pool, make_tree(6), 6, 1);
  plain->set_long_range_regraft_settings(lr_settings(1, 2, 9));
  plain->set_local_block_settings(block_settings(3, 1, 10));
  EXPECT_EQ(plain->boundary_move_order(), Run::Boundary_move_order::lr_first);
  auto lr_first = make_run(pool, c);
  c.order = Run::Boundary_move_order::block_first;
  auto block_first = make_run(pool, c);
  for (auto i = 0; i != 30; ++i) {
    plain->do_mcmc_steps(k_batch);
    lr_first->do_mcmc_steps(k_batch);
    block_first->do_mcmc_steps(k_batch);
  }
  EXPECT_EQ(state_text(*plain), state_text(*lr_first));
  for (const auto* run : {lr_first.get(), block_first.get()}) {
    EXPECT_EQ(run->long_range_regraft_counts().scheduled, 30);
    EXPECT_EQ(run->long_range_regraft_counts().proposed, 60);
    EXPECT_EQ(run->local_block_counts().scheduled, 10);
  }
  EXPECT_GT(block_first->long_range_regraft_counts().accepted, 0);
  EXPECT_GT(block_first->local_block_counts().accepted, 0);
  expect_consistent(*block_first);
}

// Neither move runs at step 0, nor after a partial batch; each runs once at every due boundary, whether that
// boundary is reached inside a call or at its end
TEST(Boundary_schedule_test, cycle_zero_and_partial_batches_make_no_proposals) {
  for (auto order : {Run::Boundary_move_order::lr_first, Run::Boundary_move_order::block_first}) {
    auto pool = ctpl::thread_pool{1};
    auto run = make_run(pool, {.lr = true, .block = true, .order = order});
    run->do_mcmc_steps(0);
    EXPECT_EQ(run->long_range_regraft_counts().scheduled, 0);
    EXPECT_EQ(run->local_block_counts().scheduled, 0);
    run->do_mcmc_steps(k_batch - 1);
    EXPECT_EQ(run->long_range_regraft_counts().scheduled, 0);
    run->do_mcmc_steps(1);
    EXPECT_EQ(run->long_range_regraft_counts().scheduled, 1);
    EXPECT_EQ(run->local_block_counts().scheduled, 0);
    run->do_mcmc_steps(2 * k_batch + 7);
    EXPECT_EQ(run->long_range_regraft_counts().scheduled, 3);
    EXPECT_EQ(run->local_block_counts().scheduled, 1);
    run->do_mcmc_steps(0);  // at no boundary: nothing more
    EXPECT_EQ(run->long_range_regraft_counts().scheduled, 3);
  }
}

// R6: for every combination of the two moves, one thread or threshold partitioning with two, and either order, a chain
// run in calls of one batch, in calls of several batches and in one long call is the same chain bit for bit.  A call
// starts by redrawing the tree partition unless a redraw is due anyway at its first step, which is the case at a batch
// boundary with threshold partitioning or with `skip_redundant_repartition`; the one-thread runs here use the latter.
// (Without it, every call draws an extra partition, a state-independent auxiliary variable: a valid chain, but another
// one.)  Calls that end inside a batch split it into two corrected batches and redraw the partition, so they give
// another valid chain; for those only the schedule of the boundary moves and the bookkeeping are checked.
TEST(Boundary_schedule_test, the_chain_does_not_depend_on_how_steps_are_split_into_calls) {
  constexpr auto k_batches = 24;
  const auto batch_splits = std::vector<int>{1, 3, 2, 5, 1, 4, 8};                 // 24 batches
  const auto uneven_splits = std::vector<int>{13, 67, 40, 1, 119, 80, 3, 37, 200, 400};  // 960 steps = 24 batches
  for (const auto& c : all_configs()) {
    SCOPED_TRACE(describe(c));
    auto pool = ctpl::thread_pool{c.threads};
    auto make = [&] {
      auto run = make_run(pool, c);
      run->set_skip_redundant_repartition(true);
      return run;
    };
    auto by_batch = make(), by_batches = make(), whole = make(), uneven = make();
    for (auto i = 0; i != k_batches; ++i) { by_batch->do_mcmc_steps(k_batch); }
    for (auto n : batch_splits) { by_batches->do_mcmc_steps(n * k_batch); }
    whole->do_mcmc_steps(k_batches * k_batch);
    for (auto n : uneven_splits) { uneven->do_mcmc_steps(n); }
    auto reference = state_text(*by_batch);
    EXPECT_TRUE(state_text(*by_batches) == reference) << "calls of several batches give another chain";
    EXPECT_TRUE(state_text(*whole) == reference) << "one long call gives another chain";
    for (auto* run : {by_batch.get(), uneven.get()}) {
      ASSERT_EQ(run->step(), k_batches * k_batch);
      if (c.lr) {
        EXPECT_EQ(run->long_range_regraft_counts().scheduled, k_batches);
        EXPECT_EQ(run->long_range_regraft_counts().proposed, 2 * k_batches);
      }
      if (c.block) { EXPECT_EQ(run->local_block_counts().scheduled, k_batches / 3); }
      expect_consistent(*run);
    }
  }
}

// R6: the parameters saved at a batch boundary (run_to_api_params), applied to a new run built on the same tree,
// continue the chain exactly like the uninterrupted run: the settings, order and random number streams of the boundary
// moves are part of what is saved
TEST(Boundary_schedule_test, a_restored_run_continues_like_the_uninterrupted_one) {
  for (const auto& c : all_configs()) {
    SCOPED_TRACE(describe(c));
    auto pool = ctpl::thread_pool{c.threads};
    auto source = make_run(pool, c);
    for (auto i = 0; i != 10; ++i) { source->do_mcmc_steps(k_batch); }  // a boundary where the block is not due

    auto params = run_to_api_params(*source);
    auto restored = make_bare_run(pool, source->tree(), 99, c.threads);  // other seed: the streams come from the file
    apply_api_params_to_run(params.data(), *restored);
    EXPECT_EQ(restored->long_range_regraft_settings().every, source->long_range_regraft_settings().every);
    EXPECT_EQ(restored->long_range_regraft_settings().count, source->long_range_regraft_settings().count);
    EXPECT_EQ(restored->long_range_regraft_settings().grouped_constant_sites,
              source->long_range_regraft_settings().grouped_constant_sites);
    EXPECT_EQ(restored->local_block_settings().every, source->local_block_settings().every);
    EXPECT_EQ(restored->local_block_settings().grouped_constant_sites,
              source->local_block_settings().grouped_constant_sites);
    EXPECT_EQ(restored->boundary_move_order(), c.order);
    EXPECT_TRUE(state_text(*restored) == state_text(*source)) << "the restored run differs";

    for (auto n : {k_batch, 2 * k_batch + 5, k_batch - 5, 3 * k_batch}) {
      source->do_mcmc_steps(n);
      restored->do_mcmc_steps(n);
    }
    EXPECT_TRUE(state_text(*restored) == state_text(*source)) << "the restored run differs";
    expect_consistent(*restored);
  }
}

// Through the saved tree (stored in single precision) the restored chain is not the same bit for bit; it must have the
// same target up to that rounding, the same settings and streams, and continue with both moves running
TEST(Boundary_schedule_test, a_run_restored_from_the_saved_tree_continues) {
  for (const auto& c : all_configs()) {
    if (not c.lr || not c.block) { continue; }
    SCOPED_TRACE(describe(c));
    auto pool = ctpl::thread_pool{c.threads};
    auto source = make_run(pool, c);
    for (auto i = 0; i != 10; ++i) { source->do_mcmc_steps(k_batch); }

    auto tree_fb = phylo_tree_to_api_tree(source->tree());
    auto info_fb = phylo_tree_to_api_tree_info(source->tree());
    auto params = run_to_api_params(*source);
    auto tree = api_tree_and_tree_info_to_phylo_tree(tree_fb.data(), info_fb.data());
    auto restored = make_bare_run(pool, tree, 99, c.threads);
    apply_api_params_to_run(params.data(), *restored);
    EXPECT_EQ(restored->step(), source->step());
    EXPECT_EQ(restored->boundary_move_order(), c.order);
    EXPECT_EQ(restored->long_range_regraft_stream_state(), source->long_range_regraft_stream_state());
    EXPECT_EQ(restored->local_block_stream_states(), source->local_block_stream_states());
    EXPECT_NEAR(restored->log_posterior(), source->log_posterior(), 1e-4 * std::abs(source->log_posterior()));

    auto lr_before = restored->long_range_regraft_counts().proposed;
    auto block_before = restored->local_block_counts().scheduled;
    for (auto i = 0; i != 6; ++i) { restored->do_mcmc_steps(k_batch); }
    EXPECT_EQ(restored->long_range_regraft_counts().proposed - lr_before, 12);
    EXPECT_EQ(restored->local_block_counts().scheduled - block_before, 2);
    expect_consistent(*restored);
  }
}

// The full-support share of the long-range regraft target (item 08): validated, saved and restored with the stream, and
// a restored run continues bit for bit; at 0 it is the shortlist rule and the same chain
TEST(Boundary_schedule_test, the_long_range_full_support_is_validated_saved_and_restored) {
  auto pool = ctpl::thread_pool{2};
  {
    auto run = make_run(pool, {});
    auto bad = lr_settings(1, 2, 9);
    bad.full_support = 1.0;
    EXPECT_THROW(run->set_long_range_regraft_settings(bad), std::invalid_argument);
    bad.full_support = -0.1;
    EXPECT_THROW(run->set_long_range_regraft_settings(bad), std::invalid_argument);
    bad.full_support = 0.3;
    bad.full_temperature = 0.0;
    EXPECT_THROW(run->set_long_range_regraft_settings(bad), std::invalid_argument);
  }
  {
    auto a = make_run(pool, {.lr = true});
    auto b = make_run(pool, {.lr = true});
    auto zero = lr_settings(1, 2, 9);
    zero.full_support = 0.0;
    zero.full_temperature = 5.0;  // unused at 0
    b->set_long_range_regraft_settings(zero);
    for (auto i = 0; i != 8; ++i) { a->do_mcmc_steps(k_batch); b->do_mcmc_steps(k_batch); }
    EXPECT_TRUE(state_text(*a) == state_text(*b)) << "a zero full-support share changed the chain";
  }
  for (auto threads : {1, 2}) {
    SCOPED_TRACE(threads);
    auto source = make_run(pool, {.lr = true, .threads = threads});
    auto full = lr_settings(1, 3, 9);
    full.full_support = 0.4;
    full.full_temperature = 12.0;
    source->set_long_range_regraft_settings(full);
    for (auto i = 0; i != 10; ++i) { source->do_mcmc_steps(k_batch); }
    auto params = run_to_api_params(*source);
    auto restored = make_bare_run(pool, source->tree(), 99, threads);
    apply_api_params_to_run(params.data(), *restored);
    EXPECT_EQ(restored->long_range_regraft_settings().full_support, 0.4);
    EXPECT_EQ(restored->long_range_regraft_settings().full_temperature, 12.0);
    EXPECT_TRUE(state_text(*restored) == state_text(*source)) << "the restored run differs";
    for (auto i = 0; i != 10; ++i) { source->do_mcmc_steps(k_batch); restored->do_mcmc_steps(k_batch); }
    EXPECT_TRUE(state_text(*restored) == state_text(*source)) << "the restored run differs";
    EXPECT_GT(source->long_range_regraft_counts().decided, 0);
    expect_consistent(*restored);
  }
}

// Long-range regrafts across the root: the root changes, the chain stays consistent, and the setting is saved and
// restored with the stream (bit for bit afterwards)
TEST(Boundary_schedule_test, the_long_range_cross_root_changes_the_root_and_is_saved_and_restored) {
  auto pool = ctpl::thread_pool{2};
  for (auto threads : {1, 2}) {
    SCOPED_TRACE(threads);
    auto source = make_run(pool, {.lr = true, .threads = threads});
    auto lr = lr_settings(1, 4, 9);
    lr.cross_root = true;
    source->set_long_range_regraft_settings(lr);
    for (auto i = 0; i != 40; ++i) {
      source->do_mcmc_steps(k_batch);
      expect_consistent(*source);
    }
    const auto& counts = source->long_range_regraft_counts();
    EXPECT_GT(counts.accepted, 0);
    EXPECT_GT(counts.root_removed + counts.above_root, 0);
    auto params = run_to_api_params(*source);
    auto restored = make_bare_run(pool, source->tree(), 99, threads);
    apply_api_params_to_run(params.data(), *restored);
    EXPECT_TRUE(restored->long_range_regraft_settings().cross_root);
    for (auto i = 0; i != 10; ++i) { source->do_mcmc_steps(k_batch); restored->do_mcmc_steps(k_batch); }
    EXPECT_TRUE(state_text(*restored) == state_text(*source)) << "the restored run differs";
    expect_consistent(*restored);
  }
}

// Long-range regrafts that move missing-data boundaries, on tips with missing blocks (whole subtrees missing at some
// sites, single observed tips at others): consistency after every batch, accepted boundary changes, restore
TEST(Boundary_schedule_test, the_long_range_moves_missing_boundaries_and_is_saved_and_restored) {
  auto pool = ctpl::thread_pool{2};
  auto tips = make_tips(11);
  for (auto i = 0; i != std::ssize(tips); ++i) {
    auto start = 10 + 25 * (i % 4);
    if (i % 5 != 0) { tips[i].missations.intervals.insert({start, start + 40}); }  // most tips miss a block
    std::erase_if(tips[i].seq_deltas, [&](const Seq_delta& d) { return tips[i].missations.contains(d.site); });
  }
  auto bitgen = std::mt19937{11};
  auto tree = build_usher_like_tree(Real_sequence(k_sites, Real_seq_letter::A), tips, bitgen);
  for (auto threads : {1, 2}) {
    SCOPED_TRACE(threads);
    auto source = make_bare_run(pool, tree, 11, threads);
    auto lr = lr_settings(1, 4, 9);
    lr.move_missing_boundaries = true;
    lr.cross_root = true;
    source->set_long_range_regraft_settings(lr);
    for (auto i = 0; i != 40; ++i) {
      source->do_mcmc_steps(k_batch);
      expect_consistent(*source);
    }
    const auto& counts = source->long_range_regraft_counts();
    EXPECT_GT(counts.accepted, 0);
    EXPECT_GT(counts.moved_boundaries, 0);
    EXPECT_EQ(counts.stops[2], 0);
    auto params = run_to_api_params(*source);
    auto restored = make_bare_run(pool, source->tree(), 99, threads);
    apply_api_params_to_run(params.data(), *restored);
    EXPECT_TRUE(restored->long_range_regraft_settings().move_missing_boundaries);
    for (auto i = 0; i != 10; ++i) { source->do_mcmc_steps(k_batch); restored->do_mcmc_steps(k_batch); }
    EXPECT_TRUE(state_text(*restored) == state_text(*source)) << "the restored run differs";
    expect_consistent(*restored);
  }
}

// Long-range regrafts that remap calibration targets: a root calibration and a calibration on the MRCA of two tips
// (monophyly not required), so that root changes and new MRCA nodes are proposed.  Without remapping these moves stop;
// with it they are proposed and accepted, the run stays consistent after every batch, and a restore continues the
// same chain
TEST(Boundary_schedule_test, the_long_range_remaps_calibrations_and_is_saved_and_restored) {
  auto pool = ctpl::thread_pool{2};
  auto tree = make_tree(12);
  auto text = std::string{"version 1\n"
      "calibration root\n  taxa all\n  age_units years_bp\n  age_reference_year 2020\n  distribution normal\n"
      "  mean 1\n  stddev 4\nend\n"
      "calibration loose\n  taxa T00 T07\n  monophyly not_required\n  age_units years_bp\n"
      "  age_reference_year 2020\n  distribution normal\n  mean 0.5\n  stddev 3\nend\n"};
  auto is = std::istringstream{text};
  auto set = read_calibration_config(is);
  for (auto remap : {false, true}) {
    for (auto threads : {1, 2}) {
      SCOPED_TRACE(absl::StrFormat("remap %d threads %d", remap, threads));
      auto source = make_bare_run(pool, tree, 12, threads);
      source->set_calibrations(set);
      auto lr = lr_settings(1, 4, 13);
      lr.cross_root = true;
      lr.remap_calibrations = remap;
      source->set_long_range_regraft_settings(lr);
      for (auto i = 0; i != 40; ++i) {
        source->do_mcmc_steps(k_batch);
        expect_consistent(*source);
      }
      const auto& counts = source->long_range_regraft_counts();
      EXPECT_GT(counts.accepted, 0);
      if (remap) {
        EXPECT_GT(counts.remapped, 0);
        EXPECT_EQ(counts.stops[3], 0);
      } else {
        EXPECT_EQ(counts.remapped, 0);
        EXPECT_GT(counts.stops[3], 0);
      }
      auto params = run_to_api_params(*source);
      auto restored = make_bare_run(pool, source->tree(), 99, threads);
      restored->set_calibrations(set);
      apply_api_params_to_run(params.data(), *restored);
      EXPECT_EQ(restored->long_range_regraft_settings().remap_calibrations, remap);
      for (auto i = 0; i != 10; ++i) { source->do_mcmc_steps(k_batch); restored->do_mcmc_steps(k_batch); }
      EXPECT_TRUE(state_text(*restored) == state_text(*source)) << "the restored run differs";
      expect_consistent(*restored);
    }
  }
}

// Warm-up tuning: off (warm-up 0) changes nothing; counts kept during the warm-up, then set by the rule at the first
// boundary at or after it at which the move runs and frozen; independent of how steps are split into calls; saved and
// restored before and after freezing; invalid states refused
TEST(Boundary_schedule_test, warm_up_tuning_freezes_by_the_rule_and_is_saved_and_restored) {
  constexpr auto k_warmup = 10 * k_batch + 5;  // inside the 11th batch: LR freezes at batch 11, the block at batch 12
  auto rule = [](const Run::Auto_tune& a, int initial) {
    if (a.decided == 0) { return initial; }
    return std::clamp(static_cast<int>(std::lround(Run::k_auto_tune_scale * static_cast<double>(a.accepted) /
                                                   static_cast<double>(a.decided))),
                      1, Run::k_auto_tune_max_count);
  };
  for (auto threads : {1, 2}) {
    SCOPED_TRACE(threads);
    auto pool = ctpl::thread_pool{threads};
    auto make = [&](int64_t warmup) {
      auto run = make_run(pool, {.lr = true, .block = true, .threads = threads});
      run->set_skip_redundant_repartition(true);
      auto lr = run->long_range_regraft_settings();
      lr.auto_tune.warmup_steps = warmup;
      run->set_long_range_regraft_settings(lr);
      auto lb = run->local_block_settings();
      lb.auto_tune.warmup_steps = warmup;
      run->set_local_block_settings(lb);
      return run;
    };
    {
      auto off = make(0), plain = make_run(pool, {.lr = true, .block = true, .threads = threads});
      plain->set_skip_redundant_repartition(true);
      for (auto i = 0; i != 20; ++i) { off->do_mcmc_steps(k_batch); plain->do_mcmc_steps(k_batch); }
      EXPECT_TRUE(state_text(*off) == state_text(*plain)) << "warm-up 0 changes the chain";
      EXPECT_EQ(off->long_range_regraft_settings().auto_tune.decided, 0);
      EXPECT_FALSE(off->long_range_regraft_settings().auto_tune.frozen);
    }
    auto by_batch = make(k_warmup), whole = make(k_warmup), split = make(k_warmup);
    for (auto i = 0; i != 10; ++i) { by_batch->do_mcmc_steps(k_batch); }
    EXPECT_FALSE(by_batch->long_range_regraft_settings().auto_tune.frozen);
    EXPECT_EQ(by_batch->long_range_regraft_settings().count, 2);
    EXPECT_EQ(by_batch->long_range_regraft_settings().auto_tune.decided,
              by_batch->long_range_regraft_counts().decided);
    EXPECT_EQ(by_batch->long_range_regraft_settings().auto_tune.accepted,
              by_batch->long_range_regraft_counts().accepted);
    auto lr_before = by_batch->long_range_regraft_settings().auto_tune;
    by_batch->do_mcmc_steps(k_batch);  // batch 11: the LR boundary after the warm-up
    const auto& lr = by_batch->long_range_regraft_settings();
    EXPECT_TRUE(lr.auto_tune.frozen);
    EXPECT_FALSE(by_batch->local_block_settings().auto_tune.frozen);
    EXPECT_GT(lr.auto_tune.decided, lr_before.decided);  // the moves of the freezing boundary count
    EXPECT_EQ(lr.count, rule(lr.auto_tune, 2));
    by_batch->do_mcmc_steps(k_batch);  // batch 12: the block's boundary
    const auto& lb = by_batch->local_block_settings();
    EXPECT_TRUE(lb.auto_tune.frozen);
    EXPECT_EQ(lb.count, rule(lb.auto_tune, 1));
    auto frozen_lr = lr.auto_tune;
    for (auto i = 0; i != 12; ++i) { by_batch->do_mcmc_steps(k_batch); }
    EXPECT_EQ(by_batch->long_range_regraft_settings().auto_tune.decided, frozen_lr.decided);
    EXPECT_EQ(by_batch->long_range_regraft_settings().count, rule(frozen_lr, 2));
    EXPECT_EQ(by_batch->long_range_regraft_counts().proposed,
              2 * 11 + 13 * by_batch->long_range_regraft_settings().count);
    whole->do_mcmc_steps(24 * k_batch);
    for (auto n : {1, 3, 2, 5, 1, 4, 8}) { split->do_mcmc_steps(n * k_batch); }
    EXPECT_TRUE(state_text(*whole) == state_text(*by_batch)) << "one long call gives another chain";
    EXPECT_TRUE(state_text(*split) == state_text(*by_batch)) << "calls of several batches give another chain";
    EXPECT_EQ(whole->local_block_settings().count, by_batch->local_block_settings().count);
    expect_consistent(*by_batch);

    for (auto save_at : {6, 14}) {
      SCOPED_TRACE(save_at);
      auto source = make(k_warmup);
      for (auto i = 0; i != save_at; ++i) { source->do_mcmc_steps(k_batch); }
      auto params = run_to_api_params(*source);
      auto restored = make_bare_run(pool, source->tree(), 99, threads);
      restored->set_skip_redundant_repartition(true);
      apply_api_params_to_run(params.data(), *restored);
      const auto& a = source->long_range_regraft_settings().auto_tune;
      const auto& b = restored->long_range_regraft_settings().auto_tune;
      EXPECT_EQ(b.warmup_steps, a.warmup_steps);
      EXPECT_EQ(b.frozen, a.frozen);
      EXPECT_EQ(b.decided, a.decided);
      EXPECT_EQ(b.accepted, a.accepted);
      EXPECT_EQ(restored->local_block_settings().auto_tune.frozen, source->local_block_settings().auto_tune.frozen);
      for (auto i = save_at; i != 24; ++i) { source->do_mcmc_steps(k_batch); restored->do_mcmc_steps(k_batch); }
      EXPECT_TRUE(state_text(*restored) == state_text(*by_batch)) << "the restored run differs";
      EXPECT_EQ(restored->long_range_regraft_settings().count, by_batch->long_range_regraft_settings().count);
      EXPECT_EQ(restored->local_block_settings().count, by_batch->local_block_settings().count);
    }
  }
  auto pool = ctpl::thread_pool{1};
  auto run = make_run(pool, {.lr = true, .block = true});
  auto lr = run->long_range_regraft_settings();
  lr.auto_tune = {.warmup_steps = -1};
  EXPECT_THROW(run->set_long_range_regraft_settings(lr), std::invalid_argument);
  lr.auto_tune = {.warmup_steps = 10, .decided = 2, .accepted = 3};
  EXPECT_THROW(run->set_long_range_regraft_settings(lr), std::invalid_argument);
  auto lb = run->local_block_settings();
  lb.auto_tune = {.warmup_steps = 10, .decided = -1};
  EXPECT_THROW(run->set_local_block_settings(lb), std::invalid_argument);
}

// Files without the boundary-move fields (every file written before they existed, and every file of a run without
// these moves) leave them off and the order at lr-first; files with them refuse a configuration that cannot run them
TEST(Boundary_schedule_test, files_without_the_fields_mean_off_and_unsupported_restores_are_refused) {
  auto pool = ctpl::thread_pool{2};
  {
    auto plain = make_run(pool, {});
    plain->do_mcmc_steps(k_batch);
    auto params = run_to_api_params(*plain);
    const auto* api_params = flatbuffers::GetRoot<api::Params>(params.data());
    EXPECT_EQ(api_params->long_range_regraft(), nullptr);
    EXPECT_EQ(api_params->local_block(), nullptr);
    EXPECT_EQ(api_params->boundary_move_order(), 0);
    auto restored = make_bare_run(pool, plain->tree(), 6, 1);
    restored->set_boundary_move_order(Run::Boundary_move_order::block_first);
    apply_api_params_to_run(params.data(), *restored);
    EXPECT_EQ(restored->long_range_regraft_settings().every, 0);
    EXPECT_EQ(restored->local_block_settings().every, 0);
    EXPECT_EQ(restored->boundary_move_order(), Run::Boundary_move_order::lr_first);
  }
  {
    // Saved with two threads and threshold partitioning; restored without threshold partitioning: refused
    auto source = make_run(pool, {.lr = true, .block = true, .threads = 2});
    source->do_mcmc_steps(k_batch);
    auto params = run_to_api_params(*source);
    auto restored = make_bare_run(pool, source->tree(), 6, 2);
    restored->set_threshold_partitioning(false);
    EXPECT_THROW(apply_api_params_to_run(params.data(), *restored), std::invalid_argument);
  }
}

}  // namespace delphy
