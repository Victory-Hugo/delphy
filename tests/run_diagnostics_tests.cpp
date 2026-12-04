#include "gtest/gtest.h"

#include <cmath>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "absl/strings/str_split.h"
#include "ctpl_stl.h"

#include "beasty_output.h"
#include "calibration.h"
#include "coalescent_grid.h"
#include "dates.h"
#include "phylo_tree.h"
#include "pop_model.h"
#include "run.h"

namespace delphy {

namespace {

constexpr auto k_n0 = 1000.0;  // days

// Kingman tree with every tip at t = 0, no mutations (one invariant site).
auto make_kingman_tree(int num_tips, std::mt19937_64& g) -> Phylo_tree {
  auto tree = Phylo_tree{2 * num_tips - 1};
  tree.ref_sequence = Real_sequence(1, Real_seq_letter::A);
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
  return tree;
}

auto make_run(ctpl::thread_pool& pool, const Phylo_tree& tree, uint32_t seed, double t_step, bool topology_moves,
              int parts, int batch) -> std::unique_ptr<Run> {
  auto run = std::make_unique<Run>(pool, std::mt19937{seed}, seed, tree, t_step);
  run->set_pop_model(std::make_shared<Exp_pop_model>(0.0, k_n0, 0.0, 0.0));
  // Without data and without a proper prior on the population, a sampled population size collapses to zero
  run->set_final_pop_size_move_enabled(false);
  run->set_pop_growth_rate_move_enabled(false);
  run->set_mu(1e-13);
  run->set_mu_move_enabled(false);
  run->set_alpha_move_enabled(false);
  run->set_num_parts(parts);
  run->set_local_moves_per_global_move(batch);
  run->set_topology_moves_enabled(topology_moves);
  run->set_coal_prior_fixed_t_step(t_step);
  return run;
}

// The root and the clade below the root's left child, lognormal around their true ages with wide hard bounds
auto calibration_config_for(const Phylo_tree& tree) -> std::string {
  auto clade = tree.at(tree.root).left_child();
  if (tree.at(clade).is_tip()) { clade = tree.at(tree.root).right_child(); }
  auto taxa = std::string{};
  auto stack = std::vector<Node_index>{clade};
  while (not stack.empty()) {
    auto v = stack.back(); stack.pop_back();
    if (tree.at(v).is_tip()) { taxa += tree.at(v).name + " "; continue; }
    for (auto c : tree.at(v).children) { stack.push_back(c); }
  }
  auto os = std::ostringstream{};
  auto block = [&](const std::string& name, const std::string& set, double age_days) {
    auto age_years = age_days / 365.0;
    os << "calibration " << name << "\n  taxa " << set << "\n  age_units years_bp\n  age_reference_year 2020\n"
       << "  distribution lognormal\n  median " << age_years << "\n  sigma 0.3\n"
       << "  oldest " << 5.0 * age_years << "\n  youngest " << 0.2 * age_years << "\nend\n";
  };
  os << "version 1\n\n";
  block("root", "all", -tree.at(tree.root).t);
  block("clade", taxa, -tree.at(clade).t);
  return os.str();
}

auto set_calibrations_from(Run& run, const std::string& config) -> void {
  auto is = std::istringstream{config};
  run.set_calibrations(read_calibration_config(is));
}

auto expect_same_state(const Run& a, const Run& b) -> void {
  ASSERT_EQ(a.step(), b.step());
  ASSERT_EQ(a.tree().root, b.tree().root);
  for (auto v = 0; v != std::ssize(a.tree()); ++v) {
    ASSERT_EQ(a.tree().at(v).t, b.tree().at(v).t) << "node " << v;
    ASSERT_EQ(a.tree().at(v).parent, b.tree().at(v).parent) << "node " << v;
  }
  ASSERT_EQ(a.log_posterior(), b.log_posterior());
}

}  // namespace

TEST(Run_diagnostics_test, the_exact_delta_is_the_exact_density_minus_the_cell_prior_with_or_without_the_correction) {
  auto pool = ctpl::thread_pool{2};
  auto g = std::mt19937_64{3};
  auto tree = make_kingman_tree(30, g);
  for (auto corrected : {false, true}) {
    for (auto parts : {1, 2}) {
      auto run = make_run(pool, tree, 9, 0.5 * k_n0, false, parts, 60);
      run->set_exact_coalescent_correction(corrected);
      for (auto i = 0; i != 20; ++i) {
        run->do_mcmc_steps(60);
        auto exact = calc_exact_coalescent_log_prior(coalescent_event_times_of(run->tree()), run->pop_model());
        auto cell = run->calc_cur_log_coalescent_prior();
        ASSERT_NEAR(run->log_coal_exact_delta(), exact - cell, 1e-9) << corrected << " " << parts << " " << i;
        // With the correction on, the reported coalescent term is the exact density
        if (corrected) { ASSERT_NEAR(run->log_coalescent_prior(), cell + run->log_coal_exact_delta(), 1e-9); }
      }
      // A coarse grid on 30 same-date tips overstates the density: the excess of the cell prior is positive
      EXPECT_LT(run->log_coal_exact_delta(), 0.0);
    }
  }
}

// The diagnostics read the state and the clock only: with them on, the chain is the same bit for bit
TEST(Run_diagnostics_test, the_diagnostics_change_no_sampled_value) {
  auto pool = ctpl::thread_pool{3};
  auto g = std::mt19937_64{5};
  auto tree = make_kingman_tree(24, g);
  auto config = calibration_config_for(tree);
  struct Case { bool topology_moves; int parts; bool calibrations; bool corrected; };
  for (auto c : {Case{true, 1, true, true}, Case{true, 3, false, false}, Case{false, 3, true, true}}) {
    auto plain = make_run(pool, tree, 21, 0.25 * k_n0, c.topology_moves, c.parts, 48);
    auto watched = make_run(pool, tree, 21, 0.25 * k_n0, c.topology_moves, c.parts, 48);
    for (auto* run : {plain.get(), watched.get()}) {
      if (c.calibrations) { set_calibrations_from(*run, config); }
      run->set_exact_coalescent_correction(c.corrected);
    }
    watched->set_timing_enabled(true);
    auto os = std::ostringstream{};
    auto log = Beasty_log_output{&os, "X-10.5.0"};
    log.set_log_coal_exact_delta(true);
    log.output_headers(*watched);
    for (auto i = 0; i != 40; ++i) {
      plain->do_mcmc_steps(96);
      watched->do_mcmc_steps(96);
      log.output_log(*watched);
      ASSERT_TRUE(std::isfinite(watched->log_coal_exact_delta()));
      expect_same_state(*plain, *watched);
    }
    const auto& t = watched->timing();
    EXPECT_GT(t.batches, 0);
    EXPECT_GT(t.local_moves_nanos, 0);
    EXPECT_GT(t.repartition_calls, 0);
    EXPECT_GT(t.moves.move_nanos[static_cast<int>(Move_kind::inner_node_displace)], 0);
    if (c.topology_moves && c.calibrations) {
      EXPECT_GT(t.moves.calibration_target_calls, 0);
    } else {
      EXPECT_EQ(t.moves.calibration_target_calls, 0);
    }
    EXPECT_EQ(plain->timing().batches, 0);
    EXPECT_GT(t.global_validate_nanos, 0);
    EXPECT_LE(t.global_validate_nanos + t.global_mu_nanos + t.global_subst_nanos + t.global_retarget_nanos
              + t.global_pop_nanos + t.global_site_refresh_nanos + t.global_node_hmc_nanos + t.global_scale_nanos + t.global_rest_nanos, t.global_moves_nanos);
  }
}

// The column is appended after every standard column, and nothing else in the log changes
TEST(Run_diagnostics_test, the_delta_column_is_appended_and_the_rest_of_the_log_is_unchanged) {
  auto pool = ctpl::thread_pool{1};
  auto g = std::mt19937_64{8};
  auto tree = make_kingman_tree(12, g);
  auto config = calibration_config_for(tree);
  for (const auto* version : {"2.7.7", "X-10.5.0"}) {
    auto run = make_run(pool, tree, 4, 0.5 * k_n0, false, 1, 20);
    set_calibrations_from(*run, config);
    auto off_os = std::ostringstream{};
    auto on_os = std::ostringstream{};
    auto off = Beasty_log_output{&off_os, version};
    auto on = Beasty_log_output{&on_os, version};
    on.set_log_coal_exact_delta(true);
    off.output_headers(*run);
    on.output_headers(*run);
    for (auto i = 0; i != 5; ++i) {
      run->do_mcmc_steps(20);
      off.output_log(*run);
      on.output_log(*run);
    }
    auto off_lines = std::vector<std::string>(absl::StrSplit(off_os.str(), '\n'));
    auto on_lines = std::vector<std::string>(absl::StrSplit(on_os.str(), '\n'));
    ASSERT_EQ(off_lines.size(), on_lines.size());
    auto header_seen = false;
    auto rows = 0;
    for (auto i = 0; i != std::ssize(off_lines); ++i) {
      const auto& a = off_lines[i];
      const auto& b = on_lines[i];
      if (a.empty() || a[0] == '#') { ASSERT_EQ(a, b); continue; }
      ASSERT_EQ(b.substr(0, a.size()), a) << version << " line " << i;
      auto extra = b.substr(a.size());
      ASSERT_FALSE(extra.empty());
      ASSERT_EQ(extra.back(), '\t');
      if (not header_seen) {
        EXPECT_EQ(extra, "coalExactDelta\t");
        header_seen = true;
      } else {
        auto value = std::stod(extra.substr(0, extra.size() - 1));
        EXPECT_TRUE(std::isfinite(value));
        ++rows;
      }
    }
    EXPECT_EQ(rows, 5) << version;
  }
}

// The LTT ages against a hand-built tree with two sampling dates: tips at 0 (four) and at -100 (one)
TEST(Run_diagnostics_test, ltt_quantile_ages_of_a_tree_with_two_sampling_dates) {
  // Root 8 at -1000 has children 7 (-500) and 5 (-50); 7 has children 6 (-200) and tip 4 (sampled at -100);
  // 6 has tips 0 and 1, 5 has tips 2 and 3, all four at 0.
  auto tree = Phylo_tree{9};
  tree.ref_sequence = Real_sequence(1, Real_seq_letter::A);
  auto link = [&](Node_index p, Node_index a, Node_index b) {
    tree.at(p).children = {a, b};
    tree.at(a).parent = p;
    tree.at(b).parent = p;
  };
  for (auto i = 0; i != 4; ++i) { tree.at(i).t = 0.0; }
  tree.at(4).t = -100.0;
  tree.at(5).t = -50.0;
  tree.at(6).t = -200.0;
  tree.at(7).t = -500.0;
  tree.at(8).t = -1000.0;
  link(5, 2, 3);
  link(6, 0, 1);
  link(7, 6, 4);
  link(8, 7, 5);
  tree.root = 8;
  tree.at(8).parent = k_no_node;
  auto ages = calc_ltt_quantile_ages(tree);
  ASSERT_EQ(std::ssize(ages), std::ssize(k_ltt_quantile_counts));
  // Backwards: 4 lineages; 5 at 50 days -> 3; tip 4 at 100 -> 4; 6 at 200 -> 3; 7 at 500 -> 2; 8 at 1000 -> 1.
  auto years = [](double days_back) { return to_linear_year(0.0) - to_linear_year(-days_back); };
  EXPECT_NEAR(ages[0], years(500.0), 1e-9);  // k = 2
  EXPECT_NEAR(ages[1], years(50.0), 1e-9);   // k = 3: first reached at the first coalescence
  EXPECT_NEAR(ages[2], years(50.0), 1e-9);   // k = 4: not smaller than 5 samples, already at most 4 after it
  for (auto i = 3; i != std::ssize(ages); ++i) { EXPECT_TRUE(std::isnan(ages[i])) << k_ltt_quantile_counts[i]; }
}

}  // namespace delphy
