#include <algorithm>
#include <chrono>
#include <numeric>
#include <iostream>

#include <boost/program_options.hpp>
#include <absl/log/initialize.h>
#include <absl/strings/str_cat.h>

#include "beasty_output.h"
#include "delphy_output.h"
#include "dates.h"
#include "cmdline.h"
#include "run.h"
#include "phylo_tree_calc.h"

namespace po = boost::program_options;

namespace delphy {

struct Timestamp {
  int64_t step;
  std::chrono::time_point<std::chrono::high_resolution_clock> time;
};
static std::deque<Timestamp> timestamps;
inline constexpr size_t k_max_timestamps = 10;

static auto print_stats_line(const Run& run) -> void {
  using enum Real_seq_letter;

  const auto& tree = run.tree();
  
  auto M_ts = [&M_ab = run.num_muts_ab()]() {
    return M_ab[A][G] + M_ab[G][A] + M_ab[C][T] + M_ab[T][C];
  }();

  auto sum_nu = 0.0;
  auto sum_nu2 = 0.0;
  for (const auto& nu : run.nu()) {
    sum_nu += nu;
    sum_nu2 += nu * nu;
  }
  auto mean_nu = sum_nu / tree.num_sites();
  auto mean_nu2 = sum_nu2 / tree.num_sites();
  auto sigma_nu = std::sqrt(mean_nu2 - mean_nu*mean_nu);

  auto steps_per_s = 0.0;
  if (timestamps.size() > 1) {
    const auto& earliest_timestamp = timestamps.front();
    const auto& latest_timestamp = timestamps.back();
    steps_per_s = static_cast<double>(latest_timestamp.step - earliest_timestamp.step)
        / (1e-9 * static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            latest_timestamp.time - earliest_timestamp.time).count()));
  }

  auto log_G = run.log_G();
  auto log_coalescent_prior = run.log_coalescent_prior();
  auto log_other_priors = run.calc_cur_log_other_priors();
  auto log_posterior = log_G + log_coalescent_prior + log_other_priors;

  auto state_frequencies_at_root = run.state_frequencies_of_ref_sequence();
  for (const auto& m : tree.at_root().mutations) {
    --state_frequencies_at_root[m.from];
    ++state_frequencies_at_root[m.to];
  }
  for (const auto& [mi_site, mi_from] : tree.at_root().missations.slow_elements(tree.ref_sequence)) {
    --state_frequencies_at_root[mi_from];
  }
  
  std::cerr << absl::StreamFormat("%.1f M steps/s, ", steps_per_s / 1e6)
            << absl::StreamFormat("Step %d, ", run.step())
            << absl::StreamFormat("log_posterior = %.2f, ", log_posterior)
            << absl::StreamFormat("log_G = %.2f, ", run.log_G())
            << absl::StreamFormat("log_coal = %.2f, ", run.log_coalescent_prior())
            << absl::StreamFormat("log_other_priors = %.2f, ", log_other_priors)
            << absl::StreamFormat("num_muts = %d, ", run.num_muts())
            << absl::StreamFormat("T = %.2f, ", calc_T(tree))
            << absl::StreamFormat("t_MRCA = %s, ", to_iso_date(tree.at_root().t));
  const auto& pop_model = run.pop_model();
  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(run.pop_model());
    std::cerr << absl::StreamFormat("n0 = %.4g yr, ", exp_pop_model.pop_at_t0() / 365.0)
              << absl::StreamFormat("g = %.4f e-fold/yr, ", exp_pop_model.growth_rate() * 365.0)
              << absl::StreamFormat("min_pop = %.4g yr, ", exp_pop_model.min_pop() / 365.0);
  } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
    const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(run.pop_model());
    std::cerr << absl::StreamFormat("N_bar = %.4g yr, ", skygrid_pop_model.N_bar() / 365.0);
  }
  
  if (not run.mpox_hack_enabled()) {
    std::cerr << absl::StreamFormat("mu = %.2g * 10^-3 subst / site / year, ", run.mu() * 365 * 1000)
              << absl::StreamFormat("M_ts = %d, M_tv = %d, ", M_ts, run.num_muts() - M_ts)
              << subst_model_summary(run.subst_model())
              << absl::StreamFormat("pi = [%.2g, %.2g, %.2g, %.2g], ",
                                    run.hky_pi()[A],
                                    run.hky_pi()[C],
                                    run.hky_pi()[G],
                                    run.hky_pi()[T]);
  } else {
    std::cerr << absl::StreamFormat("mpox_mu = %.2g * 10^-6 subst / site / year, ", run.mpox_mu()*365*1e6)
              << absl::StreamFormat("mpox_mu* = %.2g * 10^-4 subst / site / year, ", run.mpox_mu_star()*365*1e4);
  }

  std::cerr << (run.alpha_move_enabled()
                ? absl::StreamFormat("alpha = %.3g, ", run.alpha())
                : absl::StreamFormat("alpha OFF, "))
            << (run.alpha_move_enabled()
                ? absl::StreamFormat("nu ~ %.3g +/- %.3g, ", mean_nu, sigma_nu)
                : absl::StreamFormat("nu = 1.000, "))
            << absl::StreamFormat("Root Seq counts: [%d, %d, %d, %d], ",
                                  state_frequencies_at_root[A],
                                  state_frequencies_at_root[C],
                                  state_frequencies_at_root[G],
                                  state_frequencies_at_root[T])
            << absl::StreamFormat("num_muts_ab counts: [%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d]",
                                  run.num_muts_ab()[A][C],
                                  run.num_muts_ab()[A][G],
                                  run.num_muts_ab()[A][T],
                                  run.num_muts_ab()[C][A],
                                  run.num_muts_ab()[C][G],
                                  run.num_muts_ab()[C][T],
                                  run.num_muts_ab()[G][A],
                                  run.num_muts_ab()[G][C],
                                  run.num_muts_ab()[G][T],
                                  run.num_muts_ab()[T][A],
                                  run.num_muts_ab()[T][C],
                                  run.num_muts_ab()[T][G])
            << std::endl;
}

// Where the wall time of the MCMC loop went.  Shares of the local moves are of the time summed over the parts
// (CPU time with several parts); the other stages are wall time and shares of the whole loop.
static auto print_timing_report(const Run& run, int64_t total_nanos, const char* const* move_names) -> void {
  const auto& t = run.timing();
  auto secs = [](int64_t nanos) { return 1e-9 * static_cast<double>(nanos); };
  auto pct = [](int64_t part, int64_t whole) { return whole > 0 ? 100.0 * part / whole : 0.0; };
  auto per_batch_ms = [&](int64_t nanos) { return t.batches > 0 ? 1e3 * secs(nanos) / t.batches : 0.0; };
  std::cerr << absl::StreamFormat("\nTiming diagnostics (MCMC loop %.3f s, %d local batches, %d global steps):\n",
                                  secs(total_nanos), t.batches, t.global_steps);
  std::cerr << absl::StreamFormat("  %-28s %12.3f s (%6.2f%% of loop), %10.3f ms per batch\n",
                                  "local batches (wall)", secs(t.local_moves_nanos),
                                  pct(t.local_moves_nanos, total_nanos), per_batch_ms(t.local_moves_nanos));
  std::cerr << absl::StreamFormat("  %-28s %12.3f s (%6.2f%% of loop), %10.3f ms per batch\n",
                                  "reassemble", secs(t.reassemble_nanos),
                                  pct(t.reassemble_nanos, total_nanos), per_batch_ms(t.reassemble_nanos));
  std::cerr << absl::StreamFormat("  %-28s %12.3f s (%6.2f%% of loop), %10.3f ms per batch, %d calls\n",
                                  "repartition", secs(t.repartition_nanos),
                                  pct(t.repartition_nanos, total_nanos), per_batch_ms(t.repartition_nanos),
                                  t.repartition_calls);
  std::cerr << absl::StreamFormat("  %-28s %12.3f s (%6.2f%% of loop), %10.3f ms per batch\n",
                                  "push global params", secs(t.push_global_params_nanos),
                                  pct(t.push_global_params_nanos, total_nanos), per_batch_ms(t.push_global_params_nanos));
  std::cerr << absl::StreamFormat("  %-28s %12.3f s (%6.2f%% of loop), %10.3f ms per batch\n",
                                  "global moves", secs(t.global_moves_nanos),
                                  pct(t.global_moves_nanos, total_nanos), per_batch_ms(t.global_moves_nanos));
  auto stage = [&](const char* name, int64_t nanos) {
    std::cerr << absl::StreamFormat("    %-26s %12.3f s (%6.2f%% of loop), %10.3f ms per global step\n",
                                    name, secs(nanos), pct(nanos, total_nanos),
                                    t.global_steps > 0 ? 1e3 * secs(nanos) / t.global_steps : 0.0);
  };
  stage("recompute at step start", t.global_validate_nanos);
  stage("mu", t.global_mu_nanos);
  stage("substitution model, alpha", t.global_subst_nanos);
  stage("grid retarget", t.global_retarget_nanos);
  stage("population moves", t.global_pop_nanos);
  if (t.global_pop_moves > 0) {
    std::cerr << absl::StreamFormat("    %-26s %12.3f us per population move, %d moves\n", "",
                                    1e6 * secs(t.global_pop_nanos) / t.global_pop_moves, t.global_pop_moves);
  }
  stage("whole-site history refresh", t.global_site_refresh_nanos);
  stage("node-age HMC", t.global_node_hmc_nanos);
  stage("joint time-scale move", t.global_scale_nanos);
  stage("rest of the global step", t.global_rest_nanos);
  if (run.global_scale_move_enabled() && run.global_scale_moves_proposed() > 0) {
    auto accepted = run.global_scale_moves_accepted();
    std::cerr << absl::StreamFormat(
        "  joint time-scale move: %d proposed, %d accepted (%.4f), mean accepted |log s| %.5f, "
        "sum of accepted |log s| %.3f (%.3f per hour of loop)\n",
        run.global_scale_moves_proposed(), accepted,
        static_cast<double>(accepted) / run.global_scale_moves_proposed(),
        accepted > 0 ? run.global_scale_abs_log_scale_accepted() / accepted : 0.0,
        run.global_scale_abs_log_scale_accepted(),
        total_nanos > 0 ? run.global_scale_abs_log_scale_accepted() / (secs(total_nanos) / 3600.0) : 0.0);
  }
  const auto& lr = run.long_range_regraft_counts();
  if (lr.proposed > 0) {
    auto lr_stage = [&](const char* name, int64_t nanos) {
      std::cerr << absl::StreamFormat("    %-26s %12.3f s (%6.2f%% of loop), %10.3f ms per proposal\n", name,
                                      secs(nanos), pct(nanos, total_nanos), 1e3 * secs(nanos) / lr.proposed);
    };
    std::cerr << absl::StreamFormat("  %-28s %12.3f s (%6.2f%% of loop), %10.3f ms per proposal\n",
                                    "long-range regraft", secs(lr.nanos), pct(lr.nanos, total_nanos),
                                    1e3 * secs(lr.nanos) / lr.proposed);
    lr_stage("model setup", lr.model_nanos);
    lr_stage("columns and distances", lr.stage_nanos[0]);
    lr_stage("targets and time", lr.stage_nanos[1]);
    lr_stage("Z and densities", lr.stage_nanos[2]);
    lr_stage("candidate", lr.stage_nanos[3]);
    lr_stage("calibrations, reverse X", lr.stage_nanos[4]);
    lr_stage("commit: integrity check", lr.check_nanos);
    lr_stage("commit: recompute", lr.recompute_nanos);
  }
  std::cerr << absl::StreamFormat("  %-28s %12.3f s (%6.2f%% of loop), %d calls (overlaps the rows above)\n",
                                  "recompute derived quantities", secs(t.recalc_derived_nanos),
                                  pct(t.recalc_derived_nanos, total_nanos), t.recalc_derived_calls);
  auto move_total = int64_t{0};
  for (auto k = 0; k != k_num_move_kinds; ++k) { move_total += t.moves.move_nanos[k]; }
  std::cerr << absl::StreamFormat("  local moves, summed over parts: %.3f s\n", secs(move_total));
  for (auto k = 0; k != k_num_move_kinds; ++k) {
    if (t.moves.move_nanos[k] == 0) { continue; }
    std::cerr << absl::StreamFormat("    %-26s %12.3f s (%6.2f%% of local move time)\n",
                                    move_names[k], secs(t.moves.move_nanos[k]), pct(t.moves.move_nanos[k], move_total));
  }
  std::cerr << absl::StreamFormat(
      "    %-26s %12.3f s (%6.2f%% of local move time), %d calls, %.3f us per call\n",
      "calibration target search", secs(t.moves.calibration_target_nanos),
      pct(t.moves.calibration_target_nanos, move_total), t.moves.calibration_target_calls,
      t.moves.calibration_target_calls > 0
          ? 1e6 * secs(t.moves.calibration_target_nanos) / t.moves.calibration_target_calls : 0.0);

  auto ratio = [](double num, double den) -> std::string {
    return den > 0 ? absl::StrFormat("%.6g", num / den) : std::string{"NA"};
  };
  std::cerr << absl::StreamFormat("  %-28s %12.3f s (%6.2f%% of loop), %d calls, mean (d log mu)^2 %s\n",
                                  "mu Gibbs move", secs(t.mu_move_nanos), pct(t.mu_move_nanos, total_nanos),
                                  t.mu_move_calls, ratio(t.mu_move_sum_sq_delta_log_mu, t.mu_move_calls));
  auto num_muts_intervals = std::max(t.mu_move_calls - 1, int64_t{0});
  std::cerr << absl::StreamFormat("  %-28s changed in %d of %d global steps, mean |dM| %s\n",
                                  "mutation count kept", t.mu_move_num_muts_changed, num_muts_intervals,
                                  ratio(static_cast<double>(t.mu_move_sum_abs_delta_num_muts), num_muts_intervals));
  std::cerr << absl::StreamFormat("  %-28s %12.3f s (%6.2f%% of loop), %d calls\n",
                                  "Skygrid gamma HMC", secs(t.skygrid_hmc_nanos), pct(t.skygrid_hmc_nanos, total_nanos),
                                  t.skygrid_hmc_calls);

  if (run.global_warp_move_enabled()) {
    auto wp = run.global_warp_moves_proposed();
    auto wa = run.global_warp_moves_accepted();
    std::cerr << absl::StreamFormat(
        "  %-28s %12.3f s (%6.2f%% of loop), proposed %d, accepted %d (%s), sum |dlog T| accepted %.6g, "
        "sum dlog T^2 accepted %.6g\n",
        "intensity-preserving move", secs(t.warp_nanos), pct(t.warp_nanos, total_nanos), wp, wa,
        ratio(static_cast<double>(wa), static_cast<double>(wp)), run.global_warp_abs_delta_log_T_accepted(),
        run.global_warp_sq_delta_log_T_accepted());
  }

  const auto& sc = t.scale;
  if (not run.global_scale_move_enabled() || run.global_scale_moves_proposed() == 0) {
    std::cerr << absl::StreamFormat("  %-28s %s\n", "joint time-scale move",
                                    run.global_scale_move_enabled() ? "0 proposals" : "off");
    return;
  }
  // The details below are gathered only by the proposals made one at a time with the uniform scaling
  if (sc.nanos == 0) { return; }
  auto proposed = run.global_scale_moves_proposed();
  auto accepted = run.global_scale_moves_accepted();
  auto sum_sq = 0.0;
  for (auto b = 0; b != Global_scale_move_stats::k_num_bins; ++b) { sum_sq += sc.sum_sq_u_accepted[b]; }
  std::cerr << absl::StreamFormat(
      "  %-28s %12.3f s (%6.2f%% of loop), proposed %d, accepted %d (%s), sum |u| accepted %.6g, "
      "sum u^2 accepted %.6g, per MCMC-loop second %s\n",
      "joint time-scale move", secs(sc.nanos), pct(sc.nanos, total_nanos), proposed, accepted,
      ratio(static_cast<double>(accepted), static_cast<double>(proposed)), run.global_scale_abs_log_scale_accepted(),
      sum_sq, ratio(sum_sq, secs(total_nanos)));
  std::cerr << absl::StreamFormat(
      "    early exits: population parameters %d, grid span %d, node order %d, mutation order %d, non-finite %d; "
      "max |sum of groups - log_alpha| %.3g\n",
      sc.exit_pop_params, sc.exit_grid_span, sc.exit_node_order, sc.exit_mutation_order, sc.exit_non_finite,
      sc.max_abs_decomposition_error);
  std::cerr << "    |u|/w bin   proposed   valid  accepted  sum u^2 acc   mean log-ratio groups of accepted | rejected "
               "(history, coalescent, calibration, other)\n";
  for (auto b = 0; b != Global_scale_move_stats::k_num_bins; ++b) {
    auto rejected = sc.valid[b] - sc.accepted[b];
    auto groups = [&](const double (&sums)[Global_scale_move_stats::k_num_groups], int64_t n) {
      auto out = std::string{};
      for (auto k = 0; k != Global_scale_move_stats::k_num_groups; ++k) {
        absl::StrAppend(&out, k == 0 ? "" : " ", ratio(sums[k], static_cast<double>(n)));
      }
      return out;
    };
    std::cerr << absl::StreamFormat("    [%.2f,%.2f) %10d %7d %9d %12.6g   %s | %s\n",
                                    0.25 * b, 0.25 * (b + 1), sc.proposed[b], sc.valid[b], sc.accepted[b],
                                    sc.sum_sq_u_accepted[b], groups(sc.sum_groups_accepted[b], sc.accepted[b]),
                                    groups(sc.sum_groups_rejected[b], rejected));
  }
}

static auto print_long_cost(const Run& run) -> void {
  const auto& x = run.long_cost();
  std::cerr << "Long cost step=" << run.step() << " split=" << run.split_model() << " count=" << run.count_rates()
            << " layout_elements=" << x.layout_elements
            << " rate_elements=" << x.rate_elements
            << " model_ns=" << x.model_ns
            << " temporary=" << x.temporary
            << " shared_fill=" << x.shared_fill
            << " fill_elements=" << x.fill_elements
            << " fill_ns=" << x.fill_ns
            << " repeat_fill=" << x.repeat_fill
            << " table_hits=" << x.table_hits
            << " cold=" << x.cold
            << " ref_miss=" << x.ref_miss
            << " layout_miss=" << x.layout_miss
            << " rate_miss=" << x.rate_miss
            << " model_miss=" << x.model_miss
            << " ref_scan=" << x.ref_scan
            << " weighted_scan=" << x.weighted_scan
            << " ref_copy=" << x.ref_copy
            << " lr_scan=" << x.lr_scan
            << " lr_reuse=" << x.lr_reuse
            << " indexed=" << x.indexed
            << " fallback=" << x.fallback
            << " head_scan=" << x.head_scan
            << " tail_scan=" << x.tail_scan
            << " index_ns=" << x.index_ns
            << " stats_ns=" << x.stats_ns
            << " lr_scan_ns=" << x.lr_scan_ns
            << "\n";
}

auto cli_main_loop(Processed_cmd_line& c) -> int {

  auto parallelism = c.thread_pool->size();
  std::cerr << "# Parallelism: " << parallelism << "\n";
  c.run->set_num_parts(parallelism);

  auto beasty_log_output = std::unique_ptr<Beasty_log_output>{};
  if (c.log_filename.has_value()) {
    auto os_ptr = std::make_unique<std::ofstream>(c.log_filename.value());
    if (not *os_ptr) {
      throw std::runtime_error(absl::StrFormat("Could not open log file '%s' for writing", c.log_filename.value()));
    }
    beasty_log_output = std::make_unique<Beasty_log_output>(os_ptr.get(), c.beast_version, true);
    os_ptr.release();
    beasty_log_output->set_log_coal_exact_delta(c.log_coal_exact_delta);
    beasty_log_output->set_log_ltt_quantiles(c.log_ltt_quantiles);
    beasty_log_output->output_headers(*c.run);
  }
  auto beasty_trees_output = std::unique_ptr<Beasty_trees_output>{};
  if (c.trees_filename.has_value()) {
    auto os_ptr = std::make_unique<std::ofstream>(c.trees_filename.value());
    if (not *os_ptr) {
      throw std::runtime_error(absl::StrFormat("Could not open trees file '%s' for writing", c.trees_filename.value()));
    }
    beasty_trees_output = std::make_unique<Beasty_trees_output>(os_ptr.get(), c.beast_version, true);
    os_ptr.release();
    beasty_trees_output->set_significant_digits(c.trees_significant_digits);
    beasty_trees_output->output_headers(*c.run);
  }
  auto delphy_output = std::unique_ptr<Delphy_output>{};
  if (c.delphy_output_filename.has_value()) {
    auto os_ptr = std::make_unique<std::ofstream>(c.delphy_output_filename.value(), std::ios::binary);
    if (not *os_ptr) {
      throw std::runtime_error(absl::StrFormat("Could not open output file '%s' for writing",
                                               c.delphy_output_filename.value()));
    }
    delphy_output = std::make_unique<Delphy_output>(os_ptr.get(), true);
    os_ptr.release();
    if (c.delphy_output_metadata.has_value()) {
      delphy_output->set_dphy_metadata_blob(c.delphy_output_metadata.value());
    }
    delphy_output->output_preamble(*c.run, c.delphy_snapshot_every);
  }

  auto output_ns = int64_t{0};
  auto profile = c.run->history_profile() != History_profile::off;
  auto mcmc_start = std::chrono::steady_clock::now();
  auto step_granularity = std::gcd(std::gcd(std::gcd(c.steps, c.log_every), c.tree_every), c.delphy_snapshot_every);
  // With batch-aligned output, the chain advances one whole batch at a time and each output is written at the first
  // batch boundary at or after a multiple of its interval
  auto batch_length = int64_t{c.run->local_moves_per_global_move()};
  if (c.batch_aligned_output) {
    step_granularity = batch_length;
  } else if (step_granularity < std::min(batch_length, int64_t{std::ssize(c.run->tree())})) {
    // Fewer local moves per sub-batch than tree nodes: the repartition and reassembly of every sub-batch dominate
    std::cerr << absl::StreamFormat(
        "# NOTE: the chain advances %d steps at a time (the greatest common divisor of --v0-steps and the log, tree "
        "and .dphy snapshot intervals), so each batch of %d local moves is cut into %d sub-batches.  Choose intervals "
        "that are multiples of %d, or add --v0-batch-aligned-output, to keep whole batches.\n",
        step_granularity, batch_length, (batch_length + step_granularity - 1) / step_granularity, batch_length);
  }
  auto due = [&](int64_t every, int64_t& next) {
    auto step = c.run->step();
    if (not c.batch_aligned_output) { return (step % every) == 0; }
    if (step < next) { return false; }
    next = (step / every + 1) * every;
    return true;
  };
  auto next_log = c.run->step();
  auto next_tree = c.run->step();
  auto next_snapshot = c.run->step();
  while (true) {
    auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto log_now = due(c.log_every, next_log);
    if (log_now) {
      print_stats_line(*c.run);
      if (beasty_log_output) {
        beasty_log_output->output_log(*c.run);
        beasty_log_output->flush();
      }
    }

    auto tree_now = due(c.tree_every, next_tree);
    if (tree_now) {
      if (beasty_trees_output) {
        beasty_trees_output->output_tree(*c.run);
        beasty_trees_output->flush();
      }
    }

    auto delphy_output_now = due(c.delphy_snapshot_every, next_snapshot);
    if (delphy_output_now) {
      if (delphy_output) {
        delphy_output->output_state(*c.run);
        delphy_output->flush();
      }
    }

    if (profile) { output_ns += nanos_since(start); }
    if (c.run->step() >= c.steps) {
      break;
    } else {
      c.run->do_mcmc_steps(step_granularity);
      if (c.run->history_profile() != History_profile::off && c.batch_aligned_output) {
        const auto& h = c.run->history_cost();
        const auto& t = c.run->timing();
        print_long_cost(*c.run);
        std::cerr << "History cost step=" << c.run->step()
                  << " pushes=" << h.pushes
                  << " parts=" << h.parts
                  << " snapshots=" << h.snapshots
                  << " overwrites=" << h.overwrites
                  << " releases=" << h.releases
                  << " calls=" << h.calls
                  << " builds=" << h.builds
                  << " copies=" << h.copies
                  << " scans=" << h.scans
                  << " elements=" << h.elements
                  << " reused=" << h.reused
                  << " build_ns=" << h.build_ns
                  << " scan_ns=" << h.scan_ns
                  << " global_scans=" << h.global_scans
                  << " global_elements=" << h.global_elements
                  << " global_scan_ns=" << h.global_scan_ns
                  << " push_ns=" << t.push_global_params_nanos << " local_ns=" << t.local_moves_nanos
                  << " repartition_ns=" << t.repartition_nanos << " global_ns=" << t.global_moves_nanos;
        for (auto j : {0, 1, 2}) {
          std::cerr << " first" << j << "=" << h.first[j] << " first_ns" << j << "=" << h.first_ns[j];
        }
        std::cerr << "\n";
      }
      if (c.run->history_mode() != History_mode::off && c.run->timing_enabled() && c.batch_aligned_output) {
        for (auto i : {0, 1}) {
          const auto& s = c.run->sparse_stats()[i];
          std::cerr << "Cumulative step=" << c.run->step() << " C" << i + 1 << " blocks=" << s.blocks
                    << " coverage=" << s.coverage << " visits=" << s.visits << " rewrites=" << s.paths + s.time_only
                    << " retained=" << s.retained << "\n";
        }
      }
      
      timestamps.push_back(Timestamp{c.run->step(), std::chrono::high_resolution_clock::now()});
      if (timestamps.size() > k_max_timestamps) {
        timestamps.pop_front();
      }
    }
  }

  if (profile) {
    std::cerr << "History loop_ns=" << nanos_since(mcmc_start) << " output_ns=" << output_ns << "\n";
  }
  {
    static constexpr const char* k_move_names[k_num_move_kinds] = {
        "inner_node_displace", "tip_displace", "branch_reform", "subtree_slide", "spr1",
        "branch_history_gibbs", "node_state_gibbs", "node_time_marginal", "ratio"};
    std::cerr << "\nLocal move diagnostics (" << (c.run->topology_moves_enabled() ? "topology moves enabled"
                                                                                : "topology fixed") << "):\n";
    for (auto k = 0; k != k_num_move_kinds; ++k) {
      const auto& counts = c.run->move_counts()[k];
      std::cerr << absl::StreamFormat(
          "  %-20s selected %12d, accepted %12d (%.2f%%), blocked by fixed topology %12d\n",
          k_move_names[k], counts.proposed, counts.accepted,
          counts.proposed > 0 ? 100.0 * counts.accepted / counts.proposed : 0.0,
          counts.blocked_by_fixed_topology);
    }

    if (c.run->mutation_flux_enabled()) {
      std::cerr << "\nMutation flux (changes in the number of mutations):\n";
      for (auto k = 0; k != k_num_move_kinds; ++k) {
        const auto& counts = c.run->move_counts()[k];
        if (counts.proposed == 0) { continue; }
        std::cerr << absl::StreamFormat("  %-20s moves changing it %12d, sum |change| %12d, net change %12d\n",
                                        k_move_names[k], counts.num_muts_changed, counts.num_muts_abs_delta,
                                        counts.num_muts_net_delta);
      }
      const auto& f = c.run->global_mutation_flux();
      std::cerr << absl::StreamFormat("  %-20s steps changing it %12d, sum |change| %12d, net change %12d\n",
                                      "site_refresh (C3)", f.site_refresh_steps_changed, f.site_refresh_abs_delta,
                                      f.site_refresh_net_delta);
      std::cerr << absl::StreamFormat("  %-20s sum |change| %12d\n", "other global moves", f.other_abs_delta);
    }

    if (c.run->node_hmc_stats().proposed > 0) {
      const auto& h = c.run->node_hmc_stats();
      auto reached = h.proposed - h.outside;
      std::cerr << absl::StreamFormat(
          "\nNode-age HMC: %d trajectories, accepted %d (%.4f), abandoned at a support boundary %d (%.4f), "
          "mean |dH| %.4g, %.3f ms per trajectory\n",
          h.proposed, h.accepted, static_cast<double>(h.accepted) / h.proposed, h.outside,
          static_cast<double>(h.outside) / h.proposed, reached > 0 ? h.sum_abs_delta_H / reached : 0.0,
          1e-6 * static_cast<double>(h.nanos) / h.proposed);
      if (h.outside > 0) {
        static constexpr const char* k_reasons[] = {"none", "not finite", "root beyond the grid", "calibration bound",
                                                    "growth-rate bound", "population floor", "Skygrid range"};
        std::cerr << "  abandoned:";
        for (auto k = 1; k != 7; ++k) {
          if (h.outside_by_reason[k] > 0) { std::cerr << absl::StreamFormat(" %s %d;", k_reasons[k], h.outside_by_reason[k]); }
        }
        std::cerr << "\n";
      }
    }

    if (c.run->pop_size_moves_proposed() > 0 || c.run->pop_growth_rate_moves_proposed() > 0) {
      std::cerr << "\nPopulation move diagnostics:\n";
      std::cerr << absl::StreamFormat(
          "  final pop size      proposed %12d, accepted %12d (%.4f%%)\n",
          c.run->pop_size_moves_proposed(), c.run->pop_size_moves_accepted(),
          c.run->pop_size_moves_proposed() > 0
              ? 100.0 * c.run->pop_size_moves_accepted() / c.run->pop_size_moves_proposed() : 0.0);
      std::cerr << absl::StreamFormat(
          "  growth rate         proposed %12d, accepted %12d (%.4f%%), outside bounds %12d\n",
          c.run->pop_growth_rate_moves_proposed(), c.run->pop_growth_rate_moves_accepted(),
          c.run->pop_growth_rate_moves_proposed() > 0
              ? 100.0 * c.run->pop_growth_rate_moves_accepted() / c.run->pop_growth_rate_moves_proposed() : 0.0,
          c.run->pop_growth_rate_moves_out_of_bounds());
    }

    // A Gibbs update has no acceptance rate; what matters is how much history it moved.
    if (c.run->history_mode() != History_mode::off) {
      for (auto i : {0, 1}) {
        const auto& s = c.run->sparse_stats()[i];
        std::cerr << "Sparse C" << i + 1
                  << " calls=" << s.calls
                  << " blocks=" << s.blocks
                  << " coverage=" << s.coverage
                  << " candidates=" << s.candidates
                  << " fast=" << s.fast
                  << " occupied=" << s.occupied
                  << " incomplete=" << s.incomplete
                  << " unequal=" << s.unequal
                  << " root=" << s.root
                  << " model=" << s.model
                  << " scale=" << s.scale
                  << " visits=" << s.visits
                  << " time_only=" << s.time_only
                  << " paths=" << s.paths
                  << " centers=" << s.centers
                  << " retained=" << s.retained
                  << "\n";
      }
    }
    const auto& g = c.run->history_gibbs_stats();
    if (g.branch_updates_proposed > 0 || g.node_updates_proposed > 0 || g.site_refreshes > 0) {
      std::cerr << "\nSingle-site history Gibbs diagnostics:\n";
      std::cerr << absl::StreamFormat(
          "  branch-history updates  %12d, of which the site was present %12d (%.2f%%)\n",
          g.branch_updates_proposed, g.branch_updates_performed,
          g.branch_updates_proposed > 0
              ? 100.0 * g.branch_updates_performed / g.branch_updates_proposed : 0.0);
      std::cerr << absl::StreamFormat(
          "  node-state updates      %12d, of which the site was present %12d (%.2f%%), state changed %12d (%.2f%%)\n",
          g.node_updates_proposed, g.node_updates_performed,
          g.node_updates_proposed > 0 ? 100.0 * g.node_updates_performed / g.node_updates_proposed : 0.0,
          g.node_states_changed,
          g.node_updates_performed > 0 ? 100.0 * g.node_states_changed / g.node_updates_performed : 0.0);
      std::cerr << absl::StreamFormat("  whole-site refreshes    %12d\n", g.site_refreshes);
      std::cerr << absl::StreamFormat(
          "  substitution events removed %12d, created %12d, net %+12d\n",
          g.events_removed, g.events_created, g.events_created - g.events_removed);
    }

    if (c.run->threshold_partitioning() && c.run->threshold_partitions_drawn() > 0) {
      auto drawn = c.run->threshold_partitions_drawn();
      std::cerr << absl::StreamFormat(
          "\nThreshold partitioning: partitions drawn %12d, single-part draws %12d (%.2f%%), mean parts %.2f\n",
          drawn, c.run->threshold_partitions_single_part(),
          100.0 * c.run->threshold_partitions_single_part() / drawn,
          static_cast<double>(c.run->threshold_partition_parts_drawn()) / drawn);
      for (auto k = 0; k != k_num_move_kinds; ++k) {
        const auto& counts = c.run->move_counts()[k];
        if (counts.blocked_by_partition == 0) { continue; }
        std::cerr << absl::StreamFormat("  %-20s blocked by the partition %12d (%.2f%% of selections)\n",
                                        k_move_names[k], counts.blocked_by_partition,
                                        100.0 * counts.blocked_by_partition / counts.proposed);
      }
    }

    if (c.run->timing_enabled()) {
      print_timing_report(*c.run, nanos_since(mcmc_start), k_move_names);
    }

    // With the exact coalescent correction on, a whole batch of local moves is accepted or rolled
    // back as one, so the batch acceptance bounds how much of any local move survives.
    auto batches = c.run->exact_coalescent_batches_proposed();
    if (batches > 0) {
      std::cerr << absl::StreamFormat(
          "\nExact coalescent correction: batches proposed %12d, accepted %12d (%.2f%%)\n",
          batches, c.run->exact_coalescent_batches_accepted(),
          100.0 * c.run->exact_coalescent_batches_accepted() / batches);
    }
    const auto& lr = c.run->long_range_regraft_counts();
    if (lr.proposed > 0) {
      std::cerr << absl::StreamFormat(
          "Long-range regraft: proposed %12d, accepted %12d (%.2f%%), stopped without a candidate %d\n",
          lr.proposed, lr.accepted, 100.0 * lr.accepted / lr.proposed, lr.stopped);
      std::cerr << absl::StreamFormat(
          "Long-range regraft: boundaries %d, decided %d, accepted across partition parts %d, %.3f s; "
          "stops by reason (no target, missing pattern, calibration, age boundary, reverse shortlist, "
          "unrepresentable, invalid, reverse unsupported) %d %d %d %d %d %d %d %d\n",
          lr.scheduled, lr.decided, lr.cross_part, 1e-9 * static_cast<double>(lr.nanos),
          lr.stops[1], lr.stops[2], lr.stops[3], lr.stops[4], lr.stops[5], lr.stops[6], lr.stops[7], lr.stops[8]);
      if (c.run->long_range_regraft_settings().cross_root) {
        std::cerr << absl::StreamFormat(
            "Long-range regraft across the root: accepted moves of a child of the root %d, above the root %d\n",
            lr.root_removed, lr.above_root);
      }
      if (c.run->long_range_regraft_settings().move_missing_boundaries) {
        std::cerr << absl::StreamFormat(
            "Long-range regraft moving missing-data boundaries: accepted moves that changed them %d\n",
            lr.moved_boundaries);
      }
      if (c.run->long_range_regraft_settings().remap_calibrations) {
        std::cerr << absl::StreamFormat(
            "Long-range regraft remapping calibrations: accepted moves that changed a calibrated node or its age %d, "
            "stops for zero calibration density %d\n",
            lr.remapped, lr.stops[9]);
      }
    }
    const auto& lb = c.run->local_block_counts();
    if (lb.proposed > 0) {
      auto decided = lb.stops[0];
      std::cerr << absl::StreamFormat(
          "Local block update: proposed %12d, decided %12d, accepted %12d (%.2f%% of decided), topology changed %d, "
          "boundaries %d, %.3f s; stops by reason (no edge, root child, calibration node, calibration change) "
          "%d %d %d %d\n",
          lb.proposed, decided, lb.accepted, decided > 0 ? 100.0 * lb.accepted / decided : 0.0,
          lb.resolution_changed, lb.scheduled, 1e-9 * static_cast<double>(lb.nanos),
          lb.stops[1], lb.stops[2], lb.stops[3], lb.stops[4]);
    }
    auto report_tuning = [](const char* name, const delphy::Run::Auto_tune& a, int count) {
      if (a.warmup_steps <= 0) { return; }
      std::cerr << absl::StreamFormat(
          "Warm-up tuning of the %s: %s, count %d (warm-up decisions %d, acceptances %d)\n",
          name, a.frozen ? "frozen" : "not yet frozen", count, a.decided, a.accepted);
    };
    const auto& lrs = c.run->long_range_regraft_settings();
    if (lrs.every > 0) { report_tuning("long-range regraft", lrs.auto_tune, lrs.count); }
    const auto& lbs = c.run->local_block_settings();
    if (lbs.every > 0) { report_tuning("local block update", lbs.auto_tune, lbs.count); }
  }

  if (beasty_log_output) {
    beasty_log_output->output_footers(*c.run);
  }
  if (beasty_trees_output) {
    beasty_trees_output->output_footers(*c.run);
  }
  if (delphy_output) {
    delphy_output->output_epilog();
  }

  return 0;
}

}  // namespace delphy

auto main(int argc, char** argv) -> int {
  using namespace delphy;

  absl::InitializeLog();

  auto scope = Local_arena_scope{};

  auto begin = std::chrono::steady_clock::now();
  auto c = process_args(argc, argv);
  if (c.run->history_profile() != History_profile::off) {
    print_long_cost(*c.run);
    std::cerr << "History init_ns=" << nanos_since(begin) << "\n";
  }

  return cli_main_loop(c);
}
