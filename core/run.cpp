#include "run.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <future>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <utility>

#include "distributions.h"
#include "local_block_update.h"
#include "long_range_regraft.h"
#include "tree_partitioning.h"
#include "phylo_tree_calc.h"
#include "dates.h"
#include "skygrid_refit.h"
#include "spr_trace.h"

#include "safe_gamma_math.h"

#include <numbers>

namespace delphy {

Run::Run(ctpl::thread_pool& thread_pool, std::mt19937 bitgen, uint32_t prng_seed, Phylo_tree tree,
         double init_coal_prior_t_step)
    : thread_pool_{&thread_pool},
      bitgen_{bitgen},
      prng_seed_{prng_seed},
      tree_{std::move(tree)},
      num_parts_{1},
      target_coal_prior_cells_{400},
      coal_prior_grid_max_cells_{4'000'000},
      coal_prior_grid_tolerance_{0.0},  // Default: no tolerance, keep the span/cells rule
      pop_model_{std::make_shared<Exp_pop_model>(calc_max_tip_time(tree_), 1000.0, 0.0, 1.0)},
      pop_inv_n0_prior_alpha_{0.0},  // Default: Jeffreys 1/x prior on n0
      pop_inv_n0_prior_beta_{0.0},
      pop_g_prior_mu_{0.001 / 365.0},       // BEAUti2 2.6.2 default, in e-foldings / day
      pop_g_prior_scale_{30.701135 / 365.0}, // BEAUti2 2.6.2 default, in e-foldings / day
      pop_g_min_{-std::numeric_limits<double>::infinity()},  // No lower bound by default
      pop_g_max_{+std::numeric_limits<double>::infinity()},   // No upper bound by default
      skygrid_tau_{1.0},  // Prior mean, Gill et al 2012 Eq. 15
      skygrid_tau_prior_alpha_{0.001},  // Prior, Gill et al 2012 discussion below Eq. 16
      skygrid_tau_prior_beta_{0.001},
      skygrid_low_gamma_barrier_loc_{std::log(1.0)},  // Pop sizes below 1 day are penalized
      skygrid_low_gamma_barrier_scale_{-std::log(0.70)},  // by 1 nat for every 30% drop
      skygrid_inv_nbar_prior_alpha_{0.0},  // Default: uniform prior on gamma_bar (= Jeffreys 1/N_bar)
      skygrid_inv_nbar_prior_beta_{0.0},
      alpha_{10.0},
      nu_(tree_.num_sites(), 1.0),
      mu_prior_alpha_{1.0},   // Default: uniform prior on mu
      mu_prior_beta_{0.0},
      evo_{make_single_partition_global_evo_model(tree_.num_sites())},
      coalescent_prior_{pop_model_, tree_.size(), calc_max_tip_time(tree_), init_coal_prior_t_step} {

  CHECK_GT(init_coal_prior_t_step, 0.0);

  // In Debug builds, record input tip sequences so that we can check that MCMC moves don't result
  // in incompatible real tip sequences
  save_original_sequences();
  
  // MCMC control
  step_ = 0;
  set_local_moves_per_global_move(-1);  // use default
  next_global_move_step_ = -1;
  next_partition_stencil_refresh_step_ = -1;
  
  // Initialize coalescent prior
  for (const auto& node : index_order_traversal(tree_)) {
    if (tree_.at(node).is_tip()) {
      coalescent_prior_.mark_as_tip(node);
    } else {
      coalescent_prior_.mark_as_coalescence(node);
    }
  }

  // One site partition covering every site, which is what every run without a configuration uses.
  site_partition_ = make_single_site_partition(observed_sites_of_tree(tree_));
  site_partition_rates_ = {1.0};

  // Pick a reasonable starting point for stationary frequencies of HKY model
  auto state_frequencies_of_ref_sequence = calc_cur_state_frequencies_of_ref_sequence();
  auto total_present_sites = static_cast<double>(estd::ranges::sum(state_frequencies_of_ref_sequence));
  auto est_pi = Seq_vector<double>{};
  for (auto a : k_all_real_seq_letters) {
    est_pi[a] = state_frequencies_of_ref_sequence[a] / total_present_sites;
  }
  auto crazy = false;
  for (auto a : k_all_real_seq_letters) {
    if (est_pi[a] < 0.01 || est_pi[a] > 0.99) {
      crazy = true;
    }
  }
  if (crazy) {
    // Just start with something uniform
    std::ranges::fill(est_pi, 0.25);
  }
  subst_model_ = parse_subst_model("HKY85");
  subst_model_.mu = 1e-3 / 365.0;
  subst_model_.pi_a = est_pi;

  repartition();

  invalidate_derived_quantities();
}

auto Run::refresh_partition_stencils() -> void {
  // Make 10 partition stencils very occasionally; during the run, we switch between these stencils randomly.
  // It's important for correctness that all partitions are equally likely to be chosen during a run.
  // If we change the set of partitions over which this choice takes place *slowly* (~ less than once
  // per effective sample), then it doesn't matter *how* those partitions are chosen.  But if we do it
  // more quickly, the sampling becomes biased.

  if (partition_stencils_valid_ && step_ < next_partition_stencil_refresh_step_) {
    return;
  }

  //std::cerr << "\n\n*****\nREFRESHING PARTITION STENCILS\n*****\n\n";

  partition_stencils_.clear();
  for (auto i = 0; i != 10; ++i) {
    partition_stencils_.push_back(generate_random_partition_stencil(tree_, num_parts_, bitgen_));
  }

  partition_stencils_valid_ = true;
  next_partition_stencil_refresh_step_ = step_ + 200 * local_moves_per_global_move_;
  force_repartition_ = true;
}

auto Run::set_threshold_partitioning(bool enabled) -> void {
  threshold_partitioning_ = enabled;
  force_repartition_ = true;
}

auto Run::set_threshold_partition_params(
    double min_fraction, double max_fraction, int min_ratio, double single_part_probability) -> void {
  if (not (min_fraction > 0.0 && min_fraction <= max_fraction && std::isfinite(max_fraction))) {
    throw std::invalid_argument(absl::StrFormat(
        "The threshold partition fractions must satisfy 0 < min <= max (got %g and %g)", min_fraction, max_fraction));
  }
  if (min_ratio < 1) {
    throw std::invalid_argument(absl::StrFormat(
        "The threshold partition size ratio must be at least 1 (got %d)", min_ratio));
  }
  if (not (single_part_probability >= 0.0 && single_part_probability <= 1.0)) {
    throw std::invalid_argument(absl::StrFormat(
        "The single-part probability must lie in [0, 1] (got %g)", single_part_probability));
  }
  threshold_partition_min_fraction_ = min_fraction;
  threshold_partition_max_fraction_ = max_fraction;
  threshold_partition_min_ratio_ = min_ratio;
  threshold_partition_single_part_probability_ = single_part_probability;
  force_repartition_ = true;
}

// The draw uses `bitgen_` only, never the state, so q(m | x) = q(m) and the auxiliary variable drops out of every
// acceptance ratio.
auto Run::draw_threshold_partition_stencil() -> std::vector<Partition_part_info> {
  ++threshold_partitions_drawn_;
  threshold_max_cut_tips_ = 0;
  threshold_min_cut_tips_ = 0;
  if (absl::Bernoulli(bitgen_, threshold_partition_single_part_probability_)) {
    ++threshold_partitions_single_part_;
    return {};
  }
  auto tips_per_part = static_cast<double>((std::ssize(tree_) + 1) / 2) / num_parts_;
  auto lo = std::max(2, static_cast<int>(std::ceil(threshold_partition_min_fraction_ * tips_per_part)));
  auto hi = std::max(lo, static_cast<int>(std::floor(threshold_partition_max_fraction_ * tips_per_part)));
  auto m = absl::Uniform(absl::IntervalClosed, bitgen_, lo, hi);
  threshold_max_cut_tips_ = m;
  threshold_min_cut_tips_ = std::max(2, (m + threshold_partition_min_ratio_ - 1) / threshold_partition_min_ratio_);
  return threshold_partition_stencil(tree_, threshold_max_cut_tips_, threshold_min_cut_tips_);
}

// Even when no node is a cut point, the root part must keep it that way: the partition is a function of m and the
// topology, and the batch kernel has to see the same one at both ends.
auto Run::constrain_threshold_root_part() -> void {
  if (threshold_max_cut_tips_ == 0) { return; }
  auto tips = calc_clade_tip_counts(tree_);
  const auto& root_part = tree_partition_.parts()[tree_partition_.root_part_index()];
  auto constraint = Threshold_partition_constraint{
    .max_cut_tips = threshold_max_cut_tips_,
    .min_cut_tips = threshold_min_cut_tips_,
    .tip_weights = Node_vector<int>(std::ssize(root_part), 0)};
  for (auto node : index_order_traversal(root_part)) {
    if (root_part.at(node).is_tip()) { constraint.tip_weights[node] = tips[root_part.at(node).orig_tree_index()]; }
  }
  subruns_[tree_partition_.root_part_index()].set_threshold_partition_constraint(std::move(constraint));
}

// Recomputes the threshold partition of the reassembled tree and compares it with the one the batch used.
auto Run::check_threshold_partition_kept() const -> void {
  if (not threshold_partitioning_active() || threshold_max_cut_tips_ == 0) { return; }
  auto expected = threshold_partition_stencil(tree_, threshold_max_cut_tips_, threshold_min_cut_tips_);
  auto expected_cuts = std::vector<Node_index>{};
  for (const auto& info : expected) { expected_cuts.push_back(info.cut_point); }
  auto actual_cuts = std::vector<Node_index>{};
  for (auto i = 0; i != std::ssize(tree_partition_.parts()); ++i) {
    if (i != tree_partition_.root_part_index()) { actual_cuts.push_back(tree_partition_.parts()[i].info().cut_point); }
  }
  std::ranges::sort(expected_cuts);
  std::ranges::sort(actual_cuts);
  CHECK(expected_cuts == actual_cuts) << "A local batch changed the threshold partition";
}

auto Run::repartition() -> void {
  auto start = timing_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (threshold_partitioning_active()) {
    tree_partition_ = partition_tree(tree_, draw_threshold_partition_stencil());
    threshold_partition_parts_drawn_ += std::ssize(tree_partition_.parts());
    while (std::ssize(subbitgens_) < std::ssize(tree_partition_.parts())) {
      subbitgens_.emplace_back(bitgen_());
    }
  } else {
    // Ensure we have enough bitgens around
    while (std::ssize(subbitgens_) < num_parts_) {
      subbitgens_.emplace_back(bitgen_());
    }

    // Ensure partition stencils are in up to date
    refresh_partition_stencils();

    //std::cerr << "*** REPARTITION ***" << std::endl;
    auto partition_stencils_index =
        std::uniform_int_distribution<int>{0, int(std::ssize(partition_stencils_)-1)}(bitgen_);
    auto& partition_stencil = partition_stencils_.at(partition_stencils_index);
    tree_partition_ = partition_tree(tree_, partition_stencil);
  }
  check_free_topology_calibrations();

  // Before we propagate the reference sequence to subruns, normalize
  CHECK(tree_.at_root().missations.from_states.empty());
  normalize_root();

  assert_phylo_tree_integrity(tree_, paranoid_);
  
  // Make subruns
  if (history_profile_ != History_profile::off) {
    for (const auto& part : subruns_) { history_cost_.releases += part.has_history_sampler(); }
  }
  subruns_.clear();
  for (auto& partition_part : tree_partition_.parts()) {
    auto subroot = partition_part.info().cut_point;
    auto subroot_seq_view = view_of_sequence_at(tree_, subroot);
    const auto& ref_seq = tree_.ref_sequence;

    auto subtree = Phylo_tree{partition_part.size()};
    if (history_profile_ != History_profile::off) { long_cost_.ref_copy += std::ssize(ref_seq); }
    subtree.ref_sequence = ref_seq;
    copy_topology(partition_part, subtree);

    // Missations in above subroot logically come before mutations above subroot,
    // so all their from_states match the reference sequence
    auto root_missation_map = Missation_map<>{};
    root_missation_map.intervals = reconstruct_missing_sites_at(tree_, subroot);
    root_missation_map.from_states.clear();
    
    auto root_mutations = Mutation_list<>{};
    for (const auto& [l, b] : subroot_seq_view.deltas()) {
      if (not root_missation_map.contains(l)) {
        root_mutations.push_back(Mutation{ref_seq[l], l, b, -std::numeric_limits<double>::max()});
      }
    }
    sort_mutations(root_mutations);

    const auto empty_mutation_list = Mutation_list<>{};
    auto original_sequences = Node_vector<Sequence_overlay>{};
    auto original_missing_sites_all = Node_vector<Interval_set<>>{};
    for (const auto& partition_node : index_order_traversal(partition_part)) {
      auto node = partition_part.at(partition_node).orig_tree_index();
      auto subtree_node = partition_node;
      const auto& mutation_list = (node == subroot) ? root_mutations : tree_.at(node).mutations;
      const auto& missation_map = (node == subroot) ? root_missation_map : tree_.at(node).missations;
      subtree.at(subtree_node).name = tree_.at(node).name;
      subtree.at(subtree_node).t = tree_.at(node).t;
      if (subtree.at(subtree_node).is_tip() && not tree_.at(node).is_tip()) {
        // "tip" in subtree is really just a frozen inner node, which we shouldn't move
        subtree.at(subtree_node).t_min = tree_.at(node).t;
        subtree.at(subtree_node).t_max = tree_.at(node).t;
      } else {
        subtree.at(subtree_node).t_min = tree_.at(node).t_min;
        subtree.at(subtree_node).t_max = tree_.at(node).t_max;
      }
      subtree.at(subtree_node).mutations = mutation_list;
      subtree.at(subtree_node).missations = missation_map;
      if (estd::is_debug_enabled) {
        original_sequences.push_back(original_sequences_[node]);
        original_missing_sites_all.push_back(original_missing_sites_all_[node]);
      }
    }

    assert_phylo_tree_integrity(subtree, paranoid_);
    auto& subrun = subruns_.emplace_back(
        absl::BitGenRef{subbitgens_[subruns_.size()]}, std::move(subtree), subroot == tree_.root, cur_shared_evo());
    if (estd::is_debug_enabled) {
      subrun.set_original_sequences(std::move(original_sequences), std::move(original_missing_sites_all));
    }
    subrun.set_incremental_calibration_targets(incremental_calibration_targets_);
  }
  push_branch_rates_to_subruns();

  if (threshold_partitioning_active()) { constrain_threshold_root_part(); }

  // Start very_scalable_coalescent_prior from scratch
  reset_very_scalable_coalescent_parts();

  assign_calibrations_to_subruns();

  force_repartition_ = false;
  if (timing_enabled_) {
    ++timing_.repartition_calls;
    timing_.repartition_nanos += nanos_since(start);
  }
}

// exp(gamma) overflows above gamma ~ 710 and underflows to zero below gamma ~ -745, and a cell or an
// event interval whose population is infinite or zero breaks both the cell prior and the exact
// density.  The bound leaves a decade of margin, so an interval of any width down to 1e-6 time units
// keeps a strictly positive, finite integral.  Moves that would leave this range abandon the
// proposal instead, which restricts the target to representable population curves exactly as the
// low-population barrier restricts it from below; see
// doc/human_uniparental/49_skygrid_acceptance_task31.md (development record, not in this repository), section 2.1.
constexpr auto k_max_representable_gamma = 700.0;

auto skygrid_gammas_are_representable(std::span<const double> gamma) -> bool {
  for (auto g : gamma) {
    if (not std::isfinite(g) || std::abs(g) > k_max_representable_gamma) { return false; }
  }
  return true;
}

auto pop_model_supports_exact_correction(const Pop_model& pop_model) -> bool {
  return typeid(pop_model) == typeid(Exp_pop_model)
      || typeid(pop_model) == typeid(Skygrid_pop_model)
      || typeid(pop_model) == typeid(Const_pop_model);
}

auto pop_model_is_skygrid(const Pop_model& pop_model) -> bool {
  return typeid(pop_model) == typeid(Skygrid_pop_model);
}

auto Run::set_coal_prior_cell_growth(double cell_growth) -> void {
  if (not (cell_growth >= 1.0 && std::isfinite(cell_growth))) {
    throw std::invalid_argument(absl::StrFormat(
        "The coalescent grid's cell growth ratio must be finite and at least 1, not %g", cell_growth));
  }
  if (cell_growth != 1.0) {
    if (not (coal_prior_fixed_t_step_ > 0.0)) {
      throw std::invalid_argument("A geometric coalescent grid needs the grid pinned (a fixed width for its youngest cell)");
    }
    if (pop_model_is_skygrid(*pop_model_)) {
      throw std::invalid_argument("A geometric coalescent grid is not supported with the Skygrid population model");
    }
    if (coal_prior_grid_tolerance_ > 0.0) {
      throw std::invalid_argument("A geometric coalescent grid cannot be combined with a grid tolerance");
    }
  }
  if (cell_growth == coalescent_prior_.cell_growth()) { return; }
  coalescent_prior_.reset(coalescent_prior_.t_step(), cell_growth);
  log_coalescent_prior_ = calc_cur_log_coalescent_prior();
  invalidate_derived_quantities();
}

auto Run::set_exact_coalescent_correction(bool enabled) -> void {
  if (enabled) {
    auto refuse = [](const std::string& why) {
      throw std::invalid_argument("The exact coalescent correction is not supported here: " + why);
    };
    if (topology_moves_enabled_) {
      if (auto why = free_topology_exact_correction_problem(); not why.empty()) { refuse(why); }
    }
    const Pop_model& raw_pop_model = *pop_model_;
    if (not pop_model_supports_exact_correction(raw_pop_model)) {
      refuse("only the exponential, Skygrid and constant population models are supported");
    }
    if (not (coal_prior_fixed_t_step_ > 0.0)) {
      refuse("the coalescent prior grid must be pinned (--v0-coal-prior-fixed-t-step)");
    }
    if (mpox_hack_enabled_) { refuse("the mpox hack is not validated with the correction"); }
    // Sampling dates may differ between tips -- the exact Kingman density of a heterochronous
    // genealogy is the same formula with the tips as lineage-count changes, and the normalization
    // argument behind the correction does not use a shared date.  What is still refused is date
    // *uncertainty*: an uncertain date makes the tip time a sampled variable with its own proposal
    // and prior, which the whole-batch correction has not been validated against.
    for (const auto& node : index_order_traversal(tree_)) {
      if (tree_.at(node).is_tip() && tree_.at(node).t_min != tree_.at(node).t_max) {
        refuse("every sample must have an exact date, without date uncertainty");
      }
    }
  }
  exact_coalescent_correction_ = enabled;
  exact_batches_proposed_ = 0;
  exact_batches_accepted_ = 0;
  invalidate_derived_quantities();
}

// With a single tree partition part the stencil has no effect on the batch kernel, which is then reversible with
// respect to the cell-prior target whatever the topology.  Age calibrations are part of that target (their term
// enters every local MH ratio) and not of the correction, which depends on node times only; see
// doc/extended/exact_free_topology.md.
auto Run::free_topology_exact_correction_problem() const -> std::string {
  if (num_parts_ != 1 && not threshold_partitioning_) {
    return absl::StrFormat("a free topology needs a single tree partition part or threshold partitioning (got %d "
                           "parts; run with --v0-threads 1 or --v0-threshold-partition)", num_parts_);
  }
  return {};
}

auto Run::set_topology_moves_enabled(bool topology_moves_enabled) -> void {
  if (topology_moves_enabled && exact_coalescent_correction_) {
    if (auto why = free_topology_exact_correction_problem(); not why.empty()) {
      throw std::invalid_argument(
          "Topology-changing moves cannot be enabled while the exact coalescent correction is on: " + why);
    }
  }
  topology_moves_enabled_ = topology_moves_enabled;
  // The subruns' calibrations carry the sample sets only while topology moves are enabled
  if (topology_moves_enabled && not calibrations_.empty()) { force_repartition_ = true; }
}

// With topology moves enabled, a calibration's target is re-identified from its sample set after every topology
// proposal, the sample set is constrained to stay monophyletic unless the calibration opts out (MRCA-age semantics),
// and the calibration term enters the MH ratio of every local move; see assign_free_topology_calibrations_to_subruns.
auto Run::set_calibrations(Calibration_set calibrations) -> void {
  auto nodes = calibrations.empty()
      ? std::vector<Node_index>{}
      : bind_calibrations(calibrations, tree_);
  calibrations_ = std::move(calibrations);
  calibration_nodes_ = std::move(nodes);
  assign_calibrations_to_subruns();
  invalidate_derived_quantities();
}

// The check uses the configured number of parts, not the number the current stencil happened to cut, so that an
// unsupported configuration is refused at the first repartition whatever the tree shape and the random stencils.
auto Run::check_free_topology_calibrations() const -> void {
  if (topology_moves_enabled_ && exact_coalescent_correction_ && num_parts_ != 1
      && not threshold_partitioning_active()) {
    throw std::invalid_argument(absl::StrFormat(
        "The exact coalescent correction with a free topology is only supported with a single tree partition part "
        "(got %d; run with --v0-threads 1).  With several parts the partition stencils depend on the sampled "
        "topology, which the correction does not cover.",
        num_parts_));
  }
}

// With a fixed topology, gives every calibrated node to the one part that can move it, and sums the contribution of the
// calibrated nodes that no part can move during a local batch.  See doc/extended/calibration.md, section 6, for why
// this is exact.
auto Run::assign_calibrations_to_subruns() -> void {
  if (calibrations_.empty()) {
    frozen_calibration_log_prior_ = 0.0;
    for (auto& subrun : subruns_) { subrun.set_calibrations({}); }
    return;
  }

  // Re-resolve the taxon sets against the current tree: the binding is defined by sample names, and a
  // silent drift of the target node must never pass unnoticed.
  calibration_nodes_ = bind_calibrations_ignoring_times(calibrations_, tree_);

  if (topology_moves_enabled_) {
    assign_free_topology_calibrations_to_subruns();
    return;
  }

  auto num_parts = std::ssize(tree_partition_.parts());
  auto local = std::vector<std::vector<Local_calibration>>(num_parts);
  auto assigned = std::vector<bool>(std::ssize(calibrations_.calibrations), false);

  for (auto p = 0; p != num_parts; ++p) {
    const auto& partition_part = tree_partition_.parts()[p];
    const auto& subtree = subruns_[p].tree();
    auto global_to_local = absl::flat_hash_map<Node_index, Node_index>{};
    for (const auto& subnode : index_order_traversal(subtree)) {
      global_to_local.emplace(partition_part.at(subnode).orig_tree_index(), subnode);
    }
    for (auto i = 0; i != std::ssize(calibration_nodes_); ++i) {
      auto it = global_to_local.find(calibration_nodes_[i]);
      if (it == global_to_local.end()) { continue; }
      auto local_node = it->second;
      // Movable in this part: an inner node that is either not the part's subroot, or is the run root.
      auto movable = subtree.at(local_node).is_inner_node()
          && (local_node != subtree.root || subruns_[p].includes_run_root());
      if (not movable) { continue; }
      CHECK(not assigned[i]) << "Calibration '" << calibrations_.calibrations[i].name
                             << "' is movable in more than one partition part";
      assigned[i] = true;
      const auto& c = calibrations_.calibrations[i];
      auto lc = Local_calibration{local_node, c.reference_t, c.prior};
      lc.all_tips = c.all_tips;
      lc.require_monophyly = c.require_monophyly;
      local[p].push_back(std::move(lc));
    }
  }

  frozen_calibration_log_prior_ = 0.0;
  for (auto i = 0; i != std::ssize(calibration_nodes_); ++i) {
    if (assigned[i]) { continue; }
    frozen_calibration_log_prior_ +=
        calibrations_.calibrations[i].log_density_at(tree_.at(calibration_nodes_[i]).t);
  }

  for (auto p = 0; p != num_parts; ++p) {
    subruns_[p].set_calibrations(std::move(local[p]));
  }
}

// With a free topology every calibration goes to the part that holds the MRCA of its sample set as one of its own
// nodes (an inner node, or the part's subroot), not as a leaf.  Each part sees the leaves it shares with other parts
// as weighted samples: for every leaf, the samples of the whole tree below it and the calibrated samples among them.
// During a batch these counts are constant, because no part can move a node below one of its leaves, and so the
// part that holds the MRCA at the start of the batch holds it at the end, whatever the other parts do: the
// calibration term of the tree is the sum of the terms that each part sees.  See
// doc/extended/calibration_free_topology.md, section 3.
auto Run::assign_free_topology_calibrations_to_subruns() -> void {
  const auto& cals = calibrations_.calibrations;
  auto num_cals = std::ssize(cals);
  auto n = std::ssize(tree_);

  auto samples_below = Node_vector<int>(n, 0);
  auto calibrated_below = std::vector<Node_vector<int>>(num_cals);
  auto tip_of_name = absl::flat_hash_map<std::string, Node_index>{};
  for (const auto& node : index_order_traversal(tree_)) {
    if (tree_.at(node).is_tip()) { tip_of_name.emplace(tree_.at(node).name, node); }
  }
  for (auto i = 0; i != num_cals; ++i) {
    if (cals[i].all_tips) { continue; }
    calibrated_below[i].assign(n, 0);
    for (const auto& name : cals[i].taxa) {
      auto it = tip_of_name.find(name);
      CHECK(it != tip_of_name.end()) << "Calibration '" << cals[i].name << "' names unknown sample " << name;
      calibrated_below[i][it->second] = 1;
    }
  }
  for (auto node : post_order_traversal(tree_)) {
    if (tree_.at(node).is_tip()) { samples_below[node] = 1; continue; }
    auto l = tree_.at(node).left_child();
    auto r = tree_.at(node).right_child();
    samples_below[node] = samples_below[l] + samples_below[r];
    for (auto& below : calibrated_below) {
      if (not below.empty()) { below[node] = below[l] + below[r]; }
    }
  }

  auto num_parts = std::ssize(tree_partition_.parts());
  auto assigned = std::vector<bool>(num_cals, false);
  for (auto p = 0; p != num_parts; ++p) {
    const auto& partition_part = tree_partition_.parts()[p];
    const auto& subtree = subruns_[p].tree();
    auto global_to_local = absl::flat_hash_map<Node_index, Node_index>{};
    for (const auto& subnode : index_order_traversal(subtree)) {
      global_to_local.emplace(partition_part.at(subnode).orig_tree_index(), subnode);
    }
    auto local = std::vector<Local_calibration>{};
    for (auto i = 0; i != num_cals; ++i) {
      auto it = global_to_local.find(calibration_nodes_[i]);
      if (it == global_to_local.end() || not subtree.at(it->second).is_inner_node()) { continue; }
      CHECK(not assigned[i]) << "Calibration '" << cals[i].name << "' has its MRCA in more than one partition part";
      assigned[i] = true;
      const auto& c = cals[i];
      auto lc = Local_calibration{it->second, c.reference_t, c.prior};
      lc.all_tips = c.all_tips;
      lc.require_monophyly = c.require_monophyly;
      if (not c.all_tips) {
        auto weighted = false;
        for (const auto& subnode : index_order_traversal(subtree)) {
          if (not subtree.at(subnode).is_tip()) { continue; }
          auto count = calibrated_below[i][partition_part.at(subnode).orig_tree_index()];
          if (count == 0) { continue; }
          lc.tips.push_back(subnode);
          lc.tip_weights.push_back(count);
          weighted = weighted || count != 1;
        }
        if (not weighted) { lc.tip_weights.clear(); }
        CHECK_EQ(lc.set_size(), std::ssize(c.taxa));
      }
      local.push_back(std::move(lc));
    }
    auto leaf_sample_counts = Node_vector<int>{};
    if (num_parts != 1 && not local.empty()) {
      leaf_sample_counts.assign(std::ssize(subtree), 0);
      for (const auto& subnode : index_order_traversal(subtree)) {
        if (subtree.at(subnode).is_tip()) {
          leaf_sample_counts[subnode] = samples_below[partition_part.at(subnode).orig_tree_index()];
        }
      }
    }
    subruns_[p].set_calibrations(std::move(local), std::move(leaf_sample_counts));
  }
  for (auto i = 0; i != num_cals; ++i) {
    CHECK(assigned[i]) << "Calibration '" << cals[i].name << "' has its MRCA in no partition part";
  }
  frozen_calibration_log_prior_ = 0.0;
}

auto Run::reassemble() -> void {
  auto start = timing_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  CHECK_EQ(subruns_.size(), tree_partition_.parts().size());
  auto num_partitions = std::ssize(tree_partition_.parts());

  for (auto i = 0; i != num_partitions; ++i) {
    const auto& partition_part = tree_partition_.parts()[i];
    auto& subrun = subruns_[i];

    for (auto k = 0; k != k_num_move_kinds; ++k) {
      move_counts_[k].proposed += subrun.move_counts()[k].proposed;
      move_counts_[k].accepted += subrun.move_counts()[k].accepted;
      move_counts_[k].blocked_by_fixed_topology += subrun.move_counts()[k].blocked_by_fixed_topology;
      move_counts_[k].blocked_by_partition += subrun.move_counts()[k].blocked_by_partition;
      move_counts_[k].num_muts_changed += subrun.move_counts()[k].num_muts_changed;
      move_counts_[k].num_muts_abs_delta += subrun.move_counts()[k].num_muts_abs_delta;
      move_counts_[k].num_muts_net_delta += subrun.move_counts()[k].num_muts_net_delta;
    }
    subrun.reset_move_counts();
    timing_.moves += subrun.timing();
    subrun.reset_timing();
    if (history_profile_ != History_profile::off && subrun.has_history_sampler()) {
      auto& cost = history_cost_;
      auto kind = subrun.history_first();
      auto index = kind == Move_kind::branch_history_gibbs ? 0 : kind == Move_kind::node_state_gibbs ? 1 : 2;
      ++cost.first[index];
      cost.first_ns[index] += subrun.history_first_nanos();
      ++cost.builds;
      cost.copies += subrun.history_model_copied();
      cost.calls += subrun.history_calls();
      cost.build_ns += subrun.history_build_nanos();
      auto scan = subrun.history_scan();
      cost.scans += scan.elements != 0;
      cost.elements += scan.elements;
      cost.scan_ns += scan.nanos;
      cost.reused += scan.reused;
    }
    history_gibbs_stats_ += subrun.history_gibbs_stats();
    for (auto j : {0, 1}) { sparse_stats_[j] += subrun.sparse_stats()[j]; }
    subrun.reset_history_gibbs_stats();

    assert_phylo_tree_integrity(subrun.tree());
    CHECK(subrun.tree().at_root().missations.from_states.empty());

    // Transpose all the data in the subrun onto the main tree
    const auto& subtree = subrun.tree();
    for (const auto& subnode : post_order_traversal(subtree)) {
      auto node = partition_part.at(subnode).orig_tree_index();
      tree_.at(node).t = subtree.at(subnode).t;
      if (tree_.at(node).is_inner_node()) {
        coalescent_prior_.displace_coalescence(node, tree_.at(node).t);
      } else {
        coalescent_prior_.displace_tip(node, tree_.at(node).t);
      }
      if (subnode != subtree.root) {
        tree_.at(node).mutations = subtree.at(subnode).mutations;
        tree_.at(node).missations = subtree.at(subnode).missations;
      }

      // Transpose topology
      // Note: the test is not `tree_.at(node).is_inner_node()` to only handle cut points that are subroots, not subtips
      if (subtree.at(subnode).is_inner_node()) {
        auto subleft = subtree.at(subnode).left_child();
        auto subright = subtree.at(subnode).right_child();
        auto left = partition_part.at(subleft).orig_tree_index();
        auto right = partition_part.at(subright).orig_tree_index();
        tree_.at(node).children = {left, right};
        tree_.at(left).parent = node;
        tree_.at(right).parent = node;

        if (estd::is_debug_enabled) {
          CHECK_LE(tree_.at(node).t, tree_.at(left).t);
          CHECK_LE(tree_.at(node).t, tree_.at(right).t);
        }
      }
    }

    // If the subrun includes the root node, transpose the root index & deltas from ref sequence back
    if (subrun.includes_run_root()) {
      const auto& subtree = subrun.tree();
      auto subroot = subtree.root;
      auto subroot_in_main = partition_part.at(subroot).orig_tree_index();
      tree_.root = subroot_in_main;
      tree_.at_root().parent = k_no_node;
      tree_.at_root().mutations = subtree.at(subroot).mutations;
      tree_.at_root().missations = subtree.at(subroot).missations;
      DCHECK(tree_.ref_sequence == subtree.ref_sequence);  // subrun ref sequence unchanged
    }
  }

  assert_phylo_tree_integrity(tree_);

  // The local moves may have changed which nodes are the calibrated MRCAs.  Re-resolving the sample sets also
  // re-checks that every one of them is still monophyletic.
  if (topology_moves_enabled_ && not calibrations_.empty()) {
    calibration_nodes_ = bind_calibrations_ignoring_times(calibrations_, tree_);
  }

  invalidate_derived_quantities_same_reference();  // the parts never write the reference sequence of `tree_`
  check_threshold_partition_kept();
  check_global_and_local_totals_match();
  if (timing_enabled_) { timing_.reassemble_nanos += nanos_since(start); }
}

auto Run::normalize_root() -> void {
  // Merge any mutations above the root into the reference sequence
  if (tree_.at_root().mutations.empty()) { return; }  // the reference sequence is already the root sequence
  // The cached per-partition state counts of the reference sequence follow the rewrite exactly
  auto& c = ref_site_stats_;
  auto counts_follow = ref_site_stats_inputs_unchanged();
  auto update_index = reference_counts_ && counts_version_ == ref_version_;
  auto changed = std::vector<Site_index>{};
  for (const auto& m : tree_.at_root().mutations) {
    if (update_index) { changed.push_back(m.site); }
    --state_frequencies_of_ref_sequence_[m.from];
    ++state_frequencies_of_ref_sequence_[m.to];
    if (counts_follow) {
      auto beta = evo_.partition_for_site[m.site];
      --c.state_frequencies[beta][m.from];
      ++c.state_frequencies[beta][m.to];
    }
  }
  rereference_to_root_sequence(tree_);
  ++ref_version_;
  if (update_index) { refresh_counts(std::move(changed)); }
  if (counts_follow) {
    c.ref_version = ref_version_;
    c.ntwiddle_valid = false;
  }
}

// The relaxed-clock multipliers of every part, by the part's own node indices.  The branch above a part's root is
// not in that part, so its entry stays at one.  Called whenever the parts are rebuilt and before every local
// batch: the multipliers move in a global step, between batches.
auto Run::push_branch_rates_to_subruns() -> void {
  if (not relaxed_clock_) { return; }
  CHECK_EQ(std::ssize(subruns_), std::ssize(tree_partition_.parts()));
  for (auto i = 0; i != std::ssize(subruns_); ++i) {
    const auto& partition_part = tree_partition_.parts()[i];
    auto subroot = partition_part.info().cut_point;
    auto part_rho = Node_vector<double>(partition_part.size(), 1.0);
    for (const auto& partition_node : index_order_traversal(partition_part)) {
      auto node = partition_part.at(partition_node).orig_tree_index();
      if (node != subroot) { part_rho[partition_node] = rho_[node]; }
    }
    subruns_[i].set_branch_rates(std::move(part_rho));
  }
}

auto Run::push_global_params_to_subruns() -> void {
  auto start = timing_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (history_profile_ != History_profile::off) {
    ++history_cost_.pushes;
    history_cost_.parts += std::ssize(subruns_);
  }
  // Drop the parts' references first, so that a changed model or table can be rewritten in place instead of copied
  if (history_profile_ != History_profile::off) {
    for (const auto& part : subruns_) { history_cost_.releases += part.has_history_sampler(); }
  }
  for (auto& subrun : subruns_) { subrun.set_evo(std::shared_ptr<const Global_evo_model>{}); }
  auto shared_evo = cur_shared_evo();
  auto ref_cum_Q_l = cur_ref_cum_Q_l();
  const auto& state_frequencies = cur_ref_site_stats().state_frequencies;
  // Only this thread may populate the rate-version cache. Bind the answer
  // to this exact snapshot and still rebuild all Q-dependent quantities.
  auto unit_rates = std::optional<bool>{};
  if (history_storage_ == History_storage::cached && history_gibbs_weight_ > 0.
      && history_mode_ != History_mode::off && not relaxed_clock_
      && shared_evo->num_partitions() == 1 && not shared_evo->nu_l.empty()) {
    unit_rates = evo_nu_l_all_ones();
  }
  for (auto& subrun : subruns_) {
    subrun.set_t_max_tip(t_max_tip_);
    subrun.set_history_storage(history_storage_);
    subrun.set_history_profile(history_profile_);
    subrun.set_history_mode(history_mode_);
    subrun.set_history_gibbs_weight(history_gibbs_weight_);
    subrun.set_history_gibbs_sites_per_move(history_gibbs_sites_per_move_);
    subrun.set_marginal_node_time_weight(marginal_node_time_weight_);
    subrun.set_marginal_node_time_window(marginal_node_time_window_);
    subrun.set_ratio_move_weight(ratio_move_weight_);
    subrun.set_ratio_move_window(ratio_move_window_);
    subrun.set_ratio_move_anchor_calibrated(ratio_move_anchor_calibrated_);
    subrun.set_evo(shared_evo);
    subrun.unit_rates_ = unit_rates;
    DCHECK(subrun.tree().ref_sequence == tree_.ref_sequence);  // the tables below describe this reference
    subrun.set_ref_site_tables(ref_cum_Q_l, state_frequencies);
    subrun.set_only_displacing_inner_nodes(only_displacing_inner_nodes_);
    subrun.set_topology_moves_enabled(topology_moves_enabled_);
    subrun.set_skip_fixed_tip_moves(skip_fixed_tip_moves_);
    subrun.set_local_move_mix(local_move_mix_);
    subrun.set_root_displace_scale_factor(root_displace_scale_factor_);
    subrun.set_timing_enabled(timing_enabled_);
    subrun.set_mutation_flux_enabled(mutation_flux_enabled_);
  }
  push_branch_rates_to_subruns();
  reset_very_scalable_coalescent_parts();  // TODO: Should only push kbars and k(t)?
  if (timing_enabled_) { timing_.push_global_params_nanos += nanos_since(start); }
}

auto Run::reset_very_scalable_coalescent_parts() -> void {
  // Make very scalable coalescent
  auto phylo_subtrees = std::vector<const Phylo_tree*>{};
  for (const auto& subrun : subruns_) {
    phylo_subtrees.push_back(&subrun.tree());
  }
  coalescent_prior_parts_ = make_very_scalable_coalescent_prior_parts(
      phylo_subtrees,
      tree_partition_.root_part_index(),
      pop_model_,
      subbitgens_,
      coalescent_prior_.t_step(),  // NOTE: This picks up any changes to t_step midway
      coalescent_prior_.cell_growth()
  );
  for (auto i = 0; i != std::ssize(phylo_subtrees); ++i) {
    subruns_[i].set_coalescent_prior_part(&coalescent_prior_parts_[i]);
  }
}

auto Run::set_coalescent_prior_t_step(double t_step) -> void {
  //std::cerr << absl::StreamFormat("\n\n*****\n\nResetting coalescent prior resolution to %g days\n\n*******\n\n", t_step);
  auto old_t_step = coalescent_prior_.t_step();
  auto log_before = coal_prior_trace_retargets_ ? calc_cur_log_coalescent_prior() : 0.0;
  coalescent_prior_.reset(t_step);
  log_coalescent_prior_ = calc_cur_log_coalescent_prior();
  if (exact_coalescent_correction_) { invalidate_derived_quantities(); }
  if (coal_prior_trace_retargets_) {
    std::cerr << absl::StreamFormat(
        "RETARGET step=%d t_step_years %.6g -> %.6g span_years=%.6g log_coalescent_prior %.6f -> %.6f delta=%+.6f\n",
        step_, old_t_step / 365.0, t_step / 365.0, (t_max_tip() - tree_.at_root().t) / 365.0,
        log_before, log_coalescent_prior_, log_coalescent_prior_ - log_before);
  }
  // Very scalable coalescent should pick up new t_step in reset_very_scalable_coalescent_parts()
}

auto Run::trim_coal_prior_grid() -> bool {
  if (not (coal_prior_fixed_t_step_ > 0.0) || coalescent_prior_.k_bars().empty()) { return false; }
  auto root_t = tree_.at_root().t;
  auto span = t_max_tip() - root_t;
  auto t_step = coalescent_prior_.t_step();
  auto excess = root_t - coalescent_prior_.cell_lbound(0);
  if (not (excess > 4.0 * span + 64.0 * t_step)) { return false; }
  set_coalescent_prior_t_step(t_step);
  return true;
}

auto Run::calc_coal_prior_grid_excess() const -> Coalescent_grid_excess {
  return calc_coalescent_grid_excess(
      coalescent_event_times_of(tree_), *pop_model_, t_max_tip(), coalescent_prior_.t_step(),
      coalescent_prior_.cell_growth());
}

auto Run::retarget_coal_prior_grid() -> Coalescent_grid_excess {
  if (exact_coalescent_correction_) {
    throw std::invalid_argument(
        "The coalescent grid cannot be retargeted from the sampled state while the exact coalescent correction is on; "
        "the grid must stay pinned");
  }
  if (coalescent_prior_.cell_growth() != 1.0) {
    throw std::invalid_argument("A geometric coalescent grid cannot be retargeted from the sampled state");
  }
  auto events = coalescent_event_times_of(tree_);
  auto t_ref = t_max_tip();
  auto span = t_ref - tree_.at_root().t;
  // A tree that has collapsed to a point has no time axis to discretize; leave the grid alone
  // rather than divide by zero.
  if (not (span > 0.0)) { return calc_coal_prior_grid_excess(); }

  auto chosen = coal_prior_grid_tolerance_ > 0.0
      ? choose_coalescent_grid_t_step(events, *pop_model_, t_ref, coal_prior_grid_tolerance_,
                                      target_coal_prior_cells_, coal_prior_grid_max_cells_)
      : calc_coalescent_grid_excess(events, *pop_model_, t_ref, span / target_coal_prior_cells_);

  set_coalescent_prior_t_step(chosen.t_step);
  return chosen;
}

auto Run::recalc_derived_quantities() const -> void {
  auto start = timing_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  // Derived quantities.  The statistics of the reference sequence that need a pass over every site come from
  // `ref_site_stats_`, which recomputes them only when one of their inputs has changed (see run.h).
  derive_evo();
  auto state_frequencies_per_partition = cur_ref_site_stats().state_frequencies;
  if (ref_cum_Q_l_is_current()) {
    if (history_profile_ != History_profile::off) { ++long_cost_.table_hits; }
    log_G_ = calc_log_G_with(state_frequencies_per_partition, *ref_cum_Q_l_);
  } else if (use_reference_counts()) {
    log_G_ = calc_log_G_with(state_frequencies_per_partition, *cur_ref_cum_Q_l());
  } else {
    log_G_ = calc_log_G_with(state_frequencies_per_partition, temporary_rates());
  }
  Ttwiddle_beta_a_ = calc_cur_Ttwiddle_beta_a();
  num_muts_ = calc_cur_num_muts();
  num_muts_ab_ = calc_cur_num_muts_ab();
  log_coalescent_prior_ = calc_cur_log_coalescent_prior();
  log_coal_exact_correction_ = exact_coalescent_correction_
      ? calc_cur_log_coalescent_exact() - log_coalescent_prior_
      : 0.0;
  log_other_priors_ = calc_cur_log_other_priors();
  log_calibration_prior_ = calc_cur_log_calibration_prior();
  state_frequencies_of_ref_sequence_ = sum_over_partitions(state_frequencies_per_partition);
  t_max_tip_ = calc_max_tip_time(tree_);
  last_revalidation_step_ = step_;
  if (timing_enabled_) {
    ++timing_.recalc_derived_calls;
    timing_.recalc_derived_nanos += nanos_since(start);
  }
}

auto Run::check_derived_quantities() const -> void {
  if (estd::is_debug_enabled) {
    // We maintain these incrementally except when we force a recalculation
    { auto expected = calc_cur_log_G();
      CHECK(std::abs(log_G_ - expected) < 1e-6)
          << log_G_ << " != " << expected; }
    { auto expected = calc_Ttwiddle_beta_a(tree_, evo_, rho_);  // from scratch, not from `ref_site_stats_`
      CHECK((taxicab_distance(Ttwiddle_beta_a_, expected)
             / static_cast<double>(tree_.num_sites())) < 1e-8)
          << absl::StrJoin(Ttwiddle_beta_a_, ",", absl::StreamFormatter())
          << " != "
          << absl::StrJoin(expected, ",", absl::StreamFormatter()); }
    CHECK_EQ(num_muts_, calc_cur_num_muts());
    CHECK_EQ(num_muts_ab_, calc_cur_num_muts_ab());
    // A cached statistic of the reference sequence must equal its recomputation from scratch, bit for bit
    if (ref_site_stats_inputs_unchanged()) {
      CHECK(ref_site_stats_.state_frequencies
            == calc_state_frequencies_per_partition_of(tree_.ref_sequence, evo_));
      if (ref_site_stats_.ntwiddle_valid && ref_site_stats_.evo_nu_l_version == evo_nu_l_version_) {
        CHECK(ref_site_stats_.ntwiddle_beta_a == calc_ref_ntwiddle_beta_a(tree_.ref_sequence, evo_));
      }
    }
    if (evo_nu_l_version_ == nu_version_) { CHECK(evo_.nu_l == nu_); }
    if (nu_sums_version_ == nu_version_) {
      auto sum_nu = 0.0;
      auto sum_log_nu = 0.0;
      for (auto nu_l : nu_) { sum_nu += nu_l; sum_log_nu += std::log(nu_l); }
      CHECK(sum_nu == nu_sum_ && sum_log_nu == nu_sum_log_);
    }
    { auto expected = calc_cur_log_coalescent_prior();
      CHECK(std::abs(log_coalescent_prior_ - expected) < 1e-8)
          << log_coalescent_prior_ << " != " << expected; }
    if (exact_coalescent_correction_) {
      auto expected = calc_cur_log_coalescent_exact() - calc_cur_log_coalescent_prior();
      CHECK(std::abs(log_coal_exact_correction_ - expected) < 1e-6)
          << log_coal_exact_correction_ << " != " << expected;
    }
    { auto expected = calc_cur_log_other_priors();
      CHECK(std::abs(log_other_priors_ - expected) < 1e-8)
          << log_other_priors_ << " != " << expected; }
    { auto expected = calc_cur_log_calibration_prior();
      CHECK(std::abs(log_calibration_prior_ - expected) < 1e-8)
          << log_calibration_prior_ << " != " << expected; }
    CHECK_EQ(state_frequencies_of_ref_sequence_, calc_cur_state_frequencies_of_ref_sequence());
  }
}

auto Run::check_global_and_local_totals_match() const -> void {
  if (estd::is_debug_enabled) {
    const auto& subrun_with_root = subruns_[tree_partition_.root_part_index()];
    auto sub_log_G = 0.0;
    auto sub_log_augmented_coalescent_prior = 0.0;
    auto sub_log_calibration_prior = frozen_calibration_log_prior_;
    for (const auto& subrun : subruns_) {
      sub_log_G += subrun.log_G();
      sub_log_augmented_coalescent_prior += subrun.log_augmented_coalescent_prior();
      sub_log_calibration_prior += subrun.log_calibration_prior();
    }
    CHECK(std::abs(log_calibration_prior() - sub_log_calibration_prior) < 1e-8)
        << log_calibration_prior() << " != " << sub_log_calibration_prior;
    CHECK(std::abs(log_G() - sub_log_G) < 1e-6)
        << log_G() << " != " << sub_log_G;
    auto log_augmented_coalescent_prior = calc_cur_log_augmented_coalescent_prior();
    CHECK(std::abs(log_augmented_coalescent_prior - sub_log_augmented_coalescent_prior) < 1e-6)
        << log_augmented_coalescent_prior << " != " << sub_log_augmented_coalescent_prior;
    { auto sub_counts = Seq_vector<int>{0};
      for (const auto& counts : subrun_with_root.state_frequencies_of_ref_sequence_per_partition()) {
        for (auto a : k_all_real_seq_letters) { sub_counts[a] += counts[a]; }
      }
      CHECK_EQ(state_frequencies_of_ref_sequence(), sub_counts); }
  }
}

auto Run::set_mpox_hack_enabled(bool mpox_hack_enabled) -> void {
  if (mpox_hack_enabled == mpox_hack_enabled_) { return; }

  mpox_hack_enabled_ = mpox_hack_enabled;
  if (mpox_hack_enabled) {
    // Set up two partitions as described in run.h
    auto first_tip = 0;
    CHECK(tree_.at(first_tip).is_tip());
    auto seq = view_of_sequence_at(tree_, first_tip);

    auto count_apobec_context = 0;
    for (auto l = Site_index{0}; l != tree_.num_sites(); ++l) {
      auto apobec_context =
          ((l != 0) &&
           (seq[l-1] == Real_seq_letter::T) &&
           ((seq[l] == Real_seq_letter::C) ||      // not yet mutated
            (seq[l] == Real_seq_letter::T))) ||    // already mutated
          ((l+1 != tree_.num_sites()) &&
           (seq[l+1] == Real_seq_letter::A) &&
           ((seq[l] == Real_seq_letter::G) ||      // not yet mutated
            (seq[l] == Real_seq_letter::A)));      // already mutated
      if (apobec_context) { ++count_apobec_context; }
      evo_.partition_for_site[l] = apobec_context ? 1 : 0;
    }
    ++site_layout_version_;
    std::cerr << count_apobec_context << " of " << tree_.num_sites() << " sites have APOBEC context\n";
    
    evo_.partition_evo_model = Partition_vector<Site_evo_model>(2, Site_evo_model{});

    mpox_mu_ = subst_model_.mu;
    mpox_mu_star_ = 0.0;
  } else {
    // Set up single partition
    for (auto l = Site_index{0}; l != tree_.num_sites(); ++l) {
      evo_.partition_for_site[l] = 0;
    }
    ++site_layout_version_;
    evo_.partition_evo_model = Partition_vector<Site_evo_model>(1, Site_evo_model{});
    subst_model_.mu = mpox_mu_;
  }
  invalidate_derived_quantities();
}

auto Run::derive_evo() const -> void {
  if (not mpox_hack_enabled_) {
    CHECK_EQ(evo_.num_partitions(), std::ssize(site_partition_rates_));
    // Every partition shares kappa and the state frequencies; its substitution rate is mu * r_p.
    auto site_evo = subst_model_.derive_site_evo_model();
    for (auto beta = Partition_index{0}; beta != evo_.num_partitions(); ++beta) {
      evo_.partition_evo_model[beta] = site_evo;
      evo_.partition_evo_model[beta].mu = subst_model_.mu * site_partition_rates_[beta];
    }
  } else {
    CHECK_EQ(evo_.num_partitions(), 2);

    // Partition 0 = Sites without APOBEC context
    auto& site_evo_0 = evo_.partition_evo_model[0];
    site_evo_0.mu = mpox_mu_;
    site_evo_0.pi_a = {0.25, 0.25, 0.25, 0.25};
    for (auto a : k_all_real_seq_letters) {
      for (auto b : k_all_real_seq_letters) {
        // Only polymerase-driven errors, following a simple Jukes-Cantor model
        site_evo_0.q_ab[a][b] = ((a == b) ? -1.0 : 1./3.);
      }
    }

    // Partition 1 = Sites with APOBEC context
    auto& site_evo_1 = evo_.partition_evo_model[1];

    // Polymerase-driven mutations are still there
    site_evo_1 = site_evo_0;
    site_evo_1.mu = mpox_mu_;
    auto rho = mpox_mu_star_ / mpox_mu_;
    
    // APOBEC-driven TC -> TT mutation
    site_evo_1.q_ab[Real_seq_letter::C][Real_seq_letter::T] += 2*rho;
    site_evo_1.q_ab[Real_seq_letter::C][Real_seq_letter::C] -= 2*rho;
    
    // APOBEC-driven GA -> AA mutation (== TC -> TT on the complementary strand)
    site_evo_1.q_ab[Real_seq_letter::G][Real_seq_letter::A] += 2*rho;
    site_evo_1.q_ab[Real_seq_letter::G][Real_seq_letter::G] -= 2*rho;
  }
  if (evo_nu_l_version_ != nu_version_) {
    evo_.nu_l = nu_;
    evo_nu_l_version_ = nu_version_;
  }
}

auto Run::calc_cur_log_G() const -> double {
  // From scratch, not from `ref_site_stats_`: this is the reference the incremental and cached values are checked against
  return calc_log_G_with(calc_state_frequencies_per_partition_of(tree_.ref_sequence, evo_),
                         calc_cum_Q_l_for_sequence(tree_.ref_sequence, evo_));
}

auto Run::calc_log_G_with(
    const Partition_vector<Seq_vector<int>>& state_frequencies_per_partition,
    Rate_view ref_cum_Q_l) const
    -> double {
  auto lambda_i = calc_lambda_i(tree_, evo_, ref_cum_Q_l);
  auto result = 0.0;
  result += calc_log_root_prior(tree_, evo_, state_frequencies_per_partition);
  result += calc_log_G_below_root(tree_, evo_, lambda_i, state_frequencies_per_partition, rho_);
  return result;
}

auto Run::calc_cur_Ttwiddle_beta_a() const -> Partition_vector<Seq_vector<double>> {
  return calc_Ttwiddle_beta_a(tree_, evo_, cur_ref_site_stats().ntwiddle_beta_a, rho_);
}

auto Run::ref_site_stats_inputs_unchanged() const -> bool {
  const auto& c = ref_site_stats_;
  return c.valid
      && c.ref_version == ref_version_
      && c.site_layout_version == site_layout_version_;
}

auto Run::cur_ref_site_stats() const -> const Ref_site_stats& {
  auto& c = ref_site_stats_;
  if (not ref_site_stats_inputs_unchanged()) {
    c.ref_version = ref_version_;
    c.site_layout_version = site_layout_version_;
    auto timed = history_profile_ == History_profile::full;
    auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    c.state_frequencies = calc_state_frequencies_per_partition_of(tree_.ref_sequence, evo_);
    if (history_profile_ != History_profile::off) { long_cost_.ref_scan += tree_.num_sites(); }
    if (timed) { long_cost_.stats_ns += nanos_since(start); }
    c.ntwiddle_valid = false;
    c.valid = true;
  }
  if (not (c.ntwiddle_valid && c.evo_nu_l_version == evo_nu_l_version_)) {
    c.evo_nu_l_version = evo_nu_l_version_;
    if (evo_nu_l_all_ones()) {
      // Each nu-weighted count is then a sum of ones, which is exact in double precision below 2^53, so it equals the
      // count itself bit for bit
      c.ntwiddle_beta_a = Partition_vector<Seq_vector<double>>(evo_.num_partitions(), Seq_vector<double>{0.0});
      for (auto beta = Partition_index{0}; beta != evo_.num_partitions(); ++beta) {
        for (auto a : k_all_real_seq_letters) { c.ntwiddle_beta_a[beta][a] = c.state_frequencies[beta][a]; }
      }
    } else {
      if (history_profile_ != History_profile::off) { long_cost_.weighted_scan += tree_.num_sites(); }
      c.ntwiddle_beta_a = calc_ref_ntwiddle_beta_a(tree_.ref_sequence, evo_);
    }
    c.ntwiddle_valid = true;
  }
  return c;
}

auto Run::evo_nu_l_all_ones() const -> bool {
  if (nu_l_all_ones_version_ != evo_nu_l_version_) {
    auto scan = History_scan{};
    nu_l_all_ones_ = check_unit_rates(evo_.nu_l, scan, history_profile_ == History_profile::full);
    if (history_profile_ != History_profile::off) {
      ++history_cost_.global_scans;
      history_cost_.global_elements += scan.elements;
      history_cost_.global_scan_ns += scan.nanos;
    }
    nu_l_all_ones_version_ = evo_nu_l_version_;
  }
  return nu_l_all_ones_;
}

static auto same_site_evo_models(const Partition_vector<Site_evo_model>& a, const Partition_vector<Site_evo_model>& b)
    -> bool {
  if (std::ssize(a) != std::ssize(b)) { return false; }
  for (auto beta = 0; beta != std::ssize(a); ++beta) {
    if (not (a[beta].mu == b[beta].mu && a[beta].pi_a == b[beta].pi_a && a[beta].q_ab == b[beta].q_ab)) {
      return false;
    }
  }
  return true;
}

auto Run::cur_shared_evo() const -> std::shared_ptr<const Global_evo_model> {
  auto layout_matches = shared_evo_ && shared_evo_site_layout_version_ == site_layout_version_
      && std::ssize(shared_evo_->partition_for_site) == std::ssize(evo_.partition_for_site);
  auto rates_match = shared_evo_ && shared_evo_nu_l_version_ == evo_nu_l_version_
      && std::ssize(shared_evo_->nu_l) == std::ssize(evo_.nu_l);
  if (not (layout_matches && rates_match
           && same_site_evo_models(shared_evo_->partition_evo_model, evo_.partition_evo_model))) {
    auto timed = history_profile_ == History_profile::full;
    auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto update = shared_evo_ && shared_evo_.use_count() == 1;
    auto copy_layout = not (split_model_ && layout_matches);
    auto copy_rates = not (split_model_ && rates_match);
    if (history_profile_ != History_profile::off) {
      if (copy_layout) { long_cost_.layout_elements += std::ssize(evo_.partition_for_site); }
      if (copy_rates) { long_cost_.rate_elements += std::ssize(evo_.nu_l); }
      ++(update ? history_cost_.overwrites : history_cost_.snapshots);
    }
    if (copy_layout && copy_rates) {
      if (update) { *shared_evo_ = evo_; }
      else { shared_evo_ = std::make_shared<Global_evo_model>(evo_); }
    } else {
      auto next = update ? shared_evo_ : std::make_shared<Global_evo_model>(
          Site_vector<Partition_index>{}, Site_vector<double>{}, Partition_vector<Site_evo_model>{});
      if (copy_layout) { next->partition_for_site = evo_.partition_for_site; }
      else if (not update) { next->partition_for_site.share_from(shared_evo_->partition_for_site); }
      if (copy_rates) { next->nu_l = evo_.nu_l; }
      else if (not update) { next->nu_l.share_from(shared_evo_->nu_l); }
      next->partition_evo_model = evo_.partition_evo_model;
      shared_evo_ = std::move(next);
    }
    if (timed) { long_cost_.model_ns += nanos_since(start); }
    shared_evo_site_layout_version_ = site_layout_version_;
    shared_evo_nu_l_version_ = evo_nu_l_version_;
  }
  if (estd::is_debug_enabled) {
    CHECK(shared_evo_->partition_for_site == evo_.partition_for_site);
    CHECK(shared_evo_->nu_l == evo_.nu_l);
  }
  return shared_evo_;
}

auto Run::set_count_rates(bool enabled, std::optional<Tail_counts> tail) -> void {
  count_rates_ = enabled;
  reference_tail_ = tail;
  ref_cum_Q_l_.reset();
  reference_counts_.reset();
  counts_version_ = -1;
  invalidate_derived_quantities_same_reference();
}

auto Run::refresh_counts(std::vector<Site_index> changed) const -> void {
  auto timed = history_profile_ == History_profile::full;
  auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (not changed.empty()) {
    reference_counts_ = std::make_shared<const Reference_counts>(
        tree_.ref_sequence, *reference_counts_, std::move(changed));
  } else {
    auto head = tree_.num_sites();
    for (auto n : *reference_tail_) {
      if (n < 0 || n > head) { throw std::invalid_argument("Invalid audited constant-site counts"); }
      head -= n;
    }
    tail_callable_ = true;
    for (auto x : index_order_traversal(tree_)) {
      for (const auto& interval : tree_.at(x).missations.intervals) {
        if (interval.second > head) { tail_callable_ = false; }
      }
    }
    reference_counts_.reset();
    if (tail_callable_) {
      reference_counts_ = std::make_shared<const Reference_counts>(tree_.ref_sequence, *reference_tail_);
      if (history_profile_ != History_profile::off) { long_cost_.tail_scan += tree_.num_sites() - head; }
    }
  }
  counts_version_ = ref_version_;
  if (history_profile_ != History_profile::off && reference_counts_) {
    long_cost_.head_scan += reference_counts_->head();
  }
  if (timed) { long_cost_.index_ns += nanos_since(start); }
}

auto Run::use_reference_counts() const -> bool {
  if (not count_rates_ || not reference_tail_ || relaxed_clock_ || evo_.num_partitions() != 1
      || evo_.nu_l.empty() || not evo_nu_l_all_ones()) { return false; }
  if (counts_version_ != ref_version_) { refresh_counts({}); }
  return tail_callable_ && reference_counts_ && reference_counts_->length() == tree_.num_sites();
}

auto Run::fill_dense_rates(std::vector<double>& out, bool temporary) const -> void {
  if (history_profile_ != History_profile::off) {
    auto& cost = long_cost_;
    cost.fallback += count_rates_;
    ++(temporary ? cost.temporary : cost.shared_fill);
    cost.fill_elements += tree_.num_sites();
    cost.repeat_fill += last_fill_ref_ == ref_version_ && last_fill_layout_ == site_layout_version_
        && last_fill_rate_ == evo_nu_l_version_ && same_site_evo_models(last_fill_models_, evo_.partition_evo_model);
    last_fill_ref_ = ref_version_;
    last_fill_layout_ = site_layout_version_;
    last_fill_rate_ = evo_nu_l_version_;
    last_fill_models_ = evo_.partition_evo_model;
    cost.cold += not ref_cum_Q_l_;
    cost.ref_miss += ref_cum_Q_l_ref_version_ != ref_version_;
    cost.layout_miss += ref_cum_Q_l_site_layout_version_ != site_layout_version_;
    cost.rate_miss += ref_cum_Q_l_nu_l_version_ != evo_nu_l_version_;
    cost.model_miss += not same_site_evo_models(ref_cum_Q_l_partition_models_, evo_.partition_evo_model);
  }
  auto timed = history_profile_ == History_profile::full;
  auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  fill_cum_Q_l_for_sequence(tree_.ref_sequence, evo_, out);
  if (timed) { long_cost_.fill_ns += nanos_since(start); }
}

auto Run::temporary_rates() const -> std::vector<double> {
  auto out = std::vector<double>{};
  fill_dense_rates(out, true);
  return out;
}

auto Run::ref_cum_Q_l_is_current() const -> bool {
  return ref_cum_Q_l_ != nullptr
      && ref_cum_Q_l_ref_version_ == ref_version_
      && ref_cum_Q_l_site_layout_version_ == site_layout_version_
      && ref_cum_Q_l_nu_l_version_ == evo_nu_l_version_
      && same_site_evo_models(ref_cum_Q_l_partition_models_, evo_.partition_evo_model);
}

auto Run::cur_ref_cum_Q_l() const -> std::shared_ptr<const Reference_rates> {
  if (not ref_cum_Q_l_is_current()) {
    if (use_reference_counts()) {
      ref_cum_Q_l_ = std::make_shared<Reference_rates>(reference_counts_, evo_.partition_evo_model.front());
      if (history_profile_ != History_profile::off) { ++long_cost_.indexed; }
    } else {
      if (not ref_cum_Q_l_ || ref_cum_Q_l_.use_count() > 1 || ref_cum_Q_l_->index) {
        ref_cum_Q_l_ = std::make_shared<Reference_rates>();
      }
      fill_dense_rates(ref_cum_Q_l_->dense, false);
    }
    ref_cum_Q_l_ref_version_ = ref_version_;
    ref_cum_Q_l_site_layout_version_ = site_layout_version_;
    ref_cum_Q_l_nu_l_version_ = evo_nu_l_version_;
    ref_cum_Q_l_partition_models_ = evo_.partition_evo_model;
  } else if (history_profile_ != History_profile::off) {
    ++long_cost_.table_hits;
  }
  return ref_cum_Q_l_;
}

auto Run::calc_cur_num_muts() const -> int {
  return calc_num_muts(tree_);
}

auto Run::calc_cur_num_muts_ab() const -> Seq_matrix<int> {
  return calc_num_muts_ab(tree_);
}

auto Run::calc_cur_log_coalescent_prior() const -> double {
  for (const auto& node : index_order_traversal(tree_)) {
    if (tree_.at(node).is_tip()) {
      coalescent_prior_.displace_tip(node, tree_.at(node).t);
    } else {
      coalescent_prior_.displace_coalescence(node, tree_.at(node).t);
    }
  }
  return coalescent_prior_.calc_log_prior();
}

auto Run::make_skygrid_exact_events() const -> Exact_coalescent_events {
  const Pop_model& raw_pop_model = *pop_model_;
  CHECK(typeid(raw_pop_model) == typeid(Skygrid_pop_model));
  const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(raw_pop_model);
  return Exact_coalescent_events{coalescent_event_times_of(tree_), skygrid_pop_model.x()};
}

auto Run::calc_cur_log_coalescent_exact() const -> double {
  return calc_exact_coalescent_log_prior(coalescent_event_times_of(tree_), *pop_model_);
}

auto Run::calc_cur_log_coalescent_target() const -> double {
  return exact_coalescent_correction_ ? calc_cur_log_coalescent_exact() : calc_cur_log_coalescent_prior();
}

auto Run::calc_cur_log_augmented_coalescent_prior() const -> double {
  auto result = 0.0;
  CHECK(not coalescent_prior_parts_.empty());
  for (const auto& part : coalescent_prior_parts_) {
    result += part.calc_partial_log_prior();
  }
  return result;
}

auto Run::calc_cur_state_frequencies_of_ref_sequence() const -> Seq_vector<int> {
  // Summed over the site partitions: the HKY state frequencies are shared, so the root prior only ever
  // needs the counts over all sites.  With one partition this is the historical value.
  return sum_over_partitions(calc_state_frequencies_per_partition_of(tree_.ref_sequence, evo_));
}

auto Run::sum_over_partitions(const Partition_vector<Seq_vector<int>>& per_partition) -> Seq_vector<int> {
  auto result = Seq_vector<int>{0};
  for (const auto& counts : per_partition) {
    for (auto a : k_all_real_seq_letters) { result[a] += counts[a]; }
  }
  return result;
}

auto Run::log_calibration_prior_from_parts() const -> double {
  auto result = frozen_calibration_log_prior_;
  for (const auto& subrun : subruns_) { result += subrun.log_calibration_prior(); }
  return result;
}

auto Run::calc_cur_log_calibration_prior() const -> double {
  if (calibrations_.empty()) { return 0.0; }
  return calc_log_calibration_prior(calibrations_, calibration_nodes_, tree_);
}

auto Run::calc_cur_log_other_priors() const -> double {
  auto log_prior = 0.0;

  // Site partitions: symmetric Dirichlet(c) prior on the length-weighted rate shares
  // x_p = L_p r_p / sum_j L_j.  With one partition x = (1) and the term is zero, so nothing changes for
  // runs without a partition configuration.
  if (site_partition_.num_partitions() > 1 && site_partition_rate_prior_concentration_ != 1.0) {
    auto total_weight = static_cast<double>(site_partition_.total_observed_sites());
    for (auto p = Partition_index{0}; p != site_partition_.num_partitions(); ++p) {
      auto x_p = site_partition_.num_observed_sites[p] * site_partition_rates_[p] / total_weight;
      log_prior += (site_partition_rate_prior_concentration_ - 1.0) * std::log(x_p);
    }
  }

  if (not mpox_hack_enabled_) {
    // Mu - Gamma(mu_prior_alpha_, mu_prior_beta_) prior
    log_prior += (mu_prior_alpha_ - 1) * std::log(mu()) - mu_prior_beta_ * mu();
  } else {
    // Mu - Gamma(mu_prior_alpha_, mu_prior_beta_) prior (mu* has a uniform prior)
    log_prior += (mu_prior_alpha_ - 1) * std::log(mpox_mu_) - mu_prior_beta_ * mpox_mu_;
  }

  if (relaxed_clock_) {
    // Relaxed clock: the multipliers are iid LogNormal with mean one, and their dispersion has an exponential
    // prior (protocol M20, doc/extended/relaxed_clock.md)
    log_prior += calc_log_branch_rate_prior(rho_, tree_.root, relaxed_clock_->s);
    log_prior += calc_log_dispersion_prior(relaxed_clock_->s, relaxed_clock_->s_prior_mean);
  }

  if (freerate_) {
    // FreeRate: pi(w, x) and the category of every site, prod_l w_{c_l}
    log_prior += calc_log_freerate_prior(*freerate_);
    for (auto k = 0; k != freerate_->num_categories(); ++k) {
      if (freerate_category_counts_[k] > 0) {
        log_prior += static_cast<double>(freerate_category_counts_[k]) * std::log(freerate_->w[k]);
      }
    }
  } else {
  // Alpha - Exponential prior with mean 1.0
  const auto mean_alpha = 1.0;
  log_prior += -alpha_ / mean_alpha - std::log(mean_alpha);
  
  // nu_l ~ Gamma(alpha, alpha) = (alpha^alpha / Gamma(alpha)) (\nu_l)^{\alpha - 1} exp(-\alpha nu_l)
  auto L = tree_.num_sites();
  log_prior += L * (alpha_ * std::log(alpha_) - std::lgamma(alpha_));
  if (nu_sums_version_ != nu_version_) {
    auto sum_nu = 0.0;
    auto sum_log_nu = 0.0;
    for (auto nu_l : nu_) {
      DCHECK_NE(nu_l, 0.0);
      sum_nu += nu_l;
      sum_log_nu += std::log(nu_l);
    }
    nu_sum_ = sum_nu;
    nu_sum_log_ = sum_log_nu;
    nu_sums_version_ = nu_version_;
  }
  log_prior += (alpha_ - 1) * nu_sum_log_ - alpha_ * nu_sum_;
  }

  if (not mpox_hack_enabled_) {
    // State frequencies - uniform prior on the simplex when they are estimated, nothing otherwise.

    // Every free relative exchangeability s_k / s_GT has a log-normal prior,
    //  pi(s) = exp(-(log(s) - m_k)^2 / (2 sigma^2)) / (s sqrt(2 pi sigma^2)),
    // with m_k = 1 for a class of transitions only and 0 otherwise, and sigma = 1.25.  For HKY85 and
    // K80 the only free class is the transition class, so this is exactly the historical prior on
    // kappa.
    auto sigma = subst_exchangeability_prior_sd_;
    for (auto k = 0; k != subst_model_.grouping.num_classes(); ++k) {
      if (k == subst_model_.grouping.reference_class()) { continue; }
      auto s = subst_model_.class_rate[k];
      auto m = subst_exchangeability_prior_log_mean_of(k);
      log_prior += -std::pow(std::log(s) - m, 2) / (2 * sigma * sigma)
          - 0.5 * std::log(2 * M_PI * sigma * sigma) - std::log(s);
    }
  }

  const Pop_model& raw_pop_model = *pop_model_;
  if (typeid(raw_pop_model) == typeid(Exp_pop_model)) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(raw_pop_model);
    
    // pop_n0 - Inverse-Gamma(pop_inv_n0_prior_alpha_, pop_inv_n0_prior_beta_) prior
    log_prior += -(pop_inv_n0_prior_alpha_ + 1) * std::log(exp_pop_model.pop_at_t0())
                 - pop_inv_n0_prior_beta_ / exp_pop_model.pop_at_t0();
    
    // pop_g - Laplace(pop_g_prior_mu_, pop_g_prior_scale_) prior on g in [pop_g_min_, pop_g_max_]
    //   pi(g) ~ exp(-|g - mu| / scale) * I(g_min <= g <= g_max)
    log_prior += -std::abs(exp_pop_model.growth_rate() - pop_g_prior_mu_) / pop_g_prior_scale_
                 - std::log(2 * pop_g_prior_scale_);
    
  } else if (typeid(raw_pop_model) == typeid(Skygrid_pop_model)) {
    const auto tau = skygrid_tau_;
    const auto log_tau = std::log(tau);
    
    if (skygrid_tau_move_enabled_) {
      // tau - gamma prior (Gill et al 2012, Eq. 15)
      log_prior +=
          (skygrid_tau_prior_alpha_ - 1) * log_tau
          - skygrid_tau_prior_beta_ * tau;
    }
    
    log_prior += calc_cur_skygrid_gmrf_prior();
  }

  return log_prior;
}

auto Run::calc_cur_skygrid_gmrf_prior() const -> double {
  auto log_prior = 0.0;

  const Pop_model& raw_pop_model = *pop_model_;
  const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(raw_pop_model);

  const auto tau = skygrid_tau_;
  const auto log_tau = std::log(tau);
  const auto M = skygrid_pop_model.M();

  // InvGamma(alpha, beta) prior on N_bar = exp(gamma_bar)
  //   log pi(gamma_bar) = -alpha * gamma_bar - beta * exp(-gamma_bar) + const
  // Default alpha=0, beta=0: no contribution (uniform on gamma_bar).
  auto gamma_bar = skygrid_pop_model.gamma_bar();
  log_prior += -skygrid_inv_nbar_prior_alpha_ * gamma_bar
               - skygrid_inv_nbar_prior_beta_ * std::exp(-gamma_bar);

  // gamma - GMRF prior (Gill et al 2012, Eq. 13)
  //
  // Since time intervals are in principle not all the same, we really should
  // be using something like a diffusion law to condition how much consecutive
  // gamma's should vary, e.g., gamma_{i+1} - gamma_i ~ N(0, 2 D (x_{i+1} - x_i)).
  // We don't do that to not deviate from the standard Skygrid parametrization;
  // assuming equal time intervals of width dt = x_1 - x_0, we'd have
  //
  //    2 D dt = 1/tau => D = 1/(2 tau dt).

  const auto log_two_pi = std::log(2.0 * std::numbers::pi);
  for (auto k = 1; k <= M; ++k) {
    auto delta_gamma = skygrid_pop_model.gamma(k) - skygrid_pop_model.gamma(k-1);
    log_prior +=
          
        // Gaussian normalization: log(sqrt((tau/2) / pi)) = (1/2) (log(tau) - log(2 pi))
        0.5 * (log_tau - log_two_pi)

        // Gaussian exponent
        - 0.5 * std::pow(delta_gamma, 2) * tau;
  }

  if (skygrid_low_gamma_barrier_enabled_) {
    // Strong lower bound on gamma_k's
    //
    // Anything implying a coalescent timescale below N(t) = e^{skygrid_gamma_min} (with
    // default value of 1 day = the resolution of tip timestamps) is probably a numerical
    // instability.  These instabilities tend to drive the population curve to extremes that
    // our moveset finds it hard to recover from.  In realistic datasets, this prior should
    // almost always be exactly zero.
    //
    // The barrier on low gamma_k's is quadratic: for each gamma_k, dropping below
    // skygrid_gamma_min by skygrid_delta_gamma reduces the log-posterior by 1.
    //
    for (auto k = 0; k <= M; ++k) {
      if (skygrid_pop_model.gamma(k) < skygrid_low_gamma_barrier_loc_) {
        auto excess = skygrid_low_gamma_barrier_loc_ - skygrid_pop_model.gamma(k);
        log_prior -= std::pow(excess / skygrid_low_gamma_barrier_scale_, 2);
      }
    }
  }

  return log_prior;
}

static auto subrun_exec(
    int /*thread_id*/,
    Subrun& subrun,
    int64_t subrun_substeps)
    -> void {
  
  for (auto i = 0L; i != subrun_substeps; ++i) {
    subrun.mcmc_sub_iteration();
  }
}

// Do `substeps` local moves spread over the subruns, then one global move
auto Run::do_mcmc_steps(int substeps) -> void {
  if (relaxed_clock_) { check_relaxed_clock_supported(); }
  auto target_step = step_ + substeps;

  // Ensure that changes to tree, such as from normalize_root() at the end of the last mcmc_iterations call
  // or any unexpected outside manipulation, are propagated to subruns.  With threshold partitioning, a repartition
  // that is about to happen before any local move makes this one redundant; skipping it only leaves out one draw of
  // the state-independent auxiliary variable.
  auto repartition_due = step_ >= next_global_move_step_ && (force_repartition_ || repartitioning_enabled_);
  if (not ((threshold_partitioning_active() || skip_redundant_repartition_) && repartition_due)) { repartition(); }
  
  while (step_ < target_step) {
    
    // Correct for accumulating round-off errors.  When global moves are due, they start by recomputing every derived
    // quantity from scratch (nothing in between reads them or draws random numbers), so validating here as well would
    // only repeat the same computation.
    if (step_ >= (last_revalidation_step_ + 1'000'000)) { invalidate_derived_quantities_same_reference(); }
    if (step_ < next_global_move_step_) { validate_derived_quantities(); }
    
    if (step_ >= next_global_move_step_) {
      auto should_repartition = force_repartition_ || repartitioning_enabled_;
      if (should_repartition) { repartition(); }
      auto start = timing_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      run_global_moves();
      if (timing_enabled_) {
        ++timing_.global_steps;
        timing_.global_moves_nanos += nanos_since(start);
      }
      next_global_move_step_ = step_ + local_moves_per_global_move_;
    }

    CHECK_LT(step_, next_global_move_step_);
    auto steps_before_next_global_move = std::min(next_global_move_step_, target_step) - step_;
    if (steps_before_next_global_move > 0) {
      push_global_params_to_subruns();
      check_global_and_local_totals_match();
      if (exact_coalescent_correction_) {
        run_corrected_local_batch(steps_before_next_global_move);
      } else {
        run_local_moves(steps_before_next_global_move);
        reassemble();
      }
      step_ += steps_before_next_global_move;
      // A long-range regraft due at the end of this call runs after the final `normalize_root` below
      if (step_ < target_step && (long_range_regraft_due() || local_block_due())) {
        normalize_root();
        run_boundary_moves();
      }
    }
  }
  
  normalize_root();
  run_boundary_moves();
  
  assert_cur_tip_sequences_compatible_with_original_ones();
  assert_phylo_tree_integrity(tree_, paranoid_);
}

auto Run::set_step(int64_t step) -> void {
  if (step < 0) {
    throw std::invalid_argument(absl::StrFormat(
        "Step should not be negative (got %d)", step));
  }
  step_ = step;
  next_global_move_step_ = -1;
  next_partition_stencil_refresh_step_ = -1;
}

auto Run::set_local_moves_per_global_move(int local_moves_per_global_move) -> void {
  if (local_moves_per_global_move == -1) {
    local_moves_per_global_move = 50 * std::ssize(tree_);  // A good default
  }
  if (local_moves_per_global_move < 1) {
    throw std::invalid_argument(absl::StrFormat(
        "There must be at least 1 local move per global move (got %d)", local_moves_per_global_move));
  }
  local_moves_per_global_move_ = local_moves_per_global_move;
  next_global_move_step_ = -1;
  next_partition_stencil_refresh_step_ = -1;
}

// One batch of local moves followed by the Metropolis-Hastings step of the exact coalescent correction.  The batch kernel is
// reversible with respect to the cell-prior target at fixed auxiliary variables (random scan over move types, independent
// parts), so the acceptance ratio needs only the change of delta = log P_exact - log P_cell.  On rejection the genealogy
// (tree, mutation histories, missations) is restored from the snapshot, the derived quantities are recomputed and the
// subruns are rebuilt from the restored tree; the random number generators are not restored.
auto Run::run_corrected_local_batch(int count) -> void {
  if (spr_trace_) {
    CHECK_EQ(std::ssize(subruns_), 1);
    spr_trace_->begin(tree_, subruns_.front().tree(), step_);
    subruns_.front().set_spr_trace(spr_trace_.get());
  }
  validate_derived_quantities();
  auto retained = std::array{sparse_stats_[0].retained, sparse_stats_[1].retained};
  auto delta_before = log_coal_exact_correction_;
  // The batch never changes the reference sequence of `tree_` (see `reassemble`), so the snapshot leaves it out
  auto ref_sequence = std::move(tree_.ref_sequence);
  auto snapshot = tree_;
  tree_.ref_sequence = std::move(ref_sequence);

  run_local_moves(count);
  if (spr_trace_) { subruns_.front().set_spr_trace(nullptr); }
  reassemble();
  if (spr_trace_) { spr_trace_->reassembled(tree_); }
  validate_derived_quantities();  // recomputes the cell prior and delta of the proposed genealogy

  auto log_ratio = log_coal_exact_correction_ - delta_before;
  ++exact_batches_proposed_;
  if (log_ratio >= 0.0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_ratio)) {
    ++exact_batches_accepted_;
    if (spr_trace_) { spr_trace_->finish(tree_, step_ + count, true, log_ratio); }
    return;
  }

  for (auto j : {0, 1}) { sparse_stats_[j].retained = retained[j]; }
  snapshot.ref_sequence = std::move(tree_.ref_sequence);
  tree_ = std::move(snapshot);
  ++ref_version_;
  invalidate_derived_quantities();
  repartition();
  if (spr_trace_) { spr_trace_->finish(tree_, step_ + count, false, log_ratio); }
}

// The local moves of a batch are shared out in proportion to the part sizes, a function of the partition alone, so
// that every node is visited at the rate of a single-part run.  All parts go to the pool, largest first; the parts
// are independent and each has its own generator, so the schedule does not affect the result.
auto Run::run_threshold_partition_local_moves(int count) -> void {
  auto num_subruns = std::ssize(subruns_);
  auto total_nodes = int64_t{0};
  for (const auto& subrun : subruns_) { total_nodes += std::ssize(subrun.tree()); }
  auto substeps = std::vector<int64_t>(num_subruns, 0);
  auto assigned = int64_t{0};
  for (auto i = 0; i != num_subruns; ++i) {
    substeps[i] = int64_t{count} * std::ssize(subruns_[i].tree()) / total_nodes;
    assigned += substeps[i];
  }
  for (auto i = 0; assigned < count; i = (i + 1) % num_subruns) { ++substeps[i]; ++assigned; }

  auto order = std::vector<int>(num_subruns);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](int a, int b) { return substeps[a] > substeps[b]; });
  auto subrun_results = std::vector<std::future<void>>{};
  for (auto i : order) {
    if (substeps[i] == 0) { continue; }
    subrun_results.push_back(thread_pool_->push(subrun_exec, std::ref(subruns_[i]), substeps[i]));
  }
  for (auto& subrun_result : subrun_results) {
    subrun_result.get();
  }
}

auto Run::run_local_moves(int count) -> void {
  auto start = timing_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  run_local_moves_untimed(count);
  if (timing_enabled_) {
    ++timing_.batches;
    timing_.local_moves_nanos += nanos_since(start);
  }
}

auto Run::run_local_moves_untimed(int count) -> void {
  if (threshold_partitioning_active()) {
    run_threshold_partition_local_moves(count);
    return;
  }
  auto subcount = count / subruns_.size();
  auto subrun_count = std::ssize(subruns_);
  auto subrun_results = std::vector<std::future<void>>{};
  for (auto i = 1; i < subrun_count; ++i) {  // Note: start at 1
    subrun_results.push_back(thread_pool_->push(subrun_exec, std::ref(subruns_[i]), subcount));
  }
  subrun_exec(0, subruns_[0], count - (subrun_count-1) * subcount);  // Subrun 0 runs on this thread
  for (auto& subrun_result : subrun_results) {
    subrun_result.get();
  }
}

auto Run::skygrid_moves() -> void {
  // With HMC, each move likely samples each quantity quite well already
  if (skygrid_tau_move_enabled_) {
    skygrid_tau_move();
    check_derived_quantities();
  }
    
  skygrid_gammas_zero_mode_gibbs_move();
  check_derived_quantities();
    
  if (timing_enabled_) {
    auto start = std::chrono::steady_clock::now();
    skygrid_gammas_hmc_move();
    ++timing_.skygrid_hmc_calls;
    timing_.skygrid_hmc_nanos += nanos_since(start);
    timing_.global_pop_moves += 3;
  } else {
    skygrid_gammas_hmc_move();
  }
  check_derived_quantities();
}

auto Run::run_global_moves() -> void {
  auto evo_moves_due = num_global_steps_++ % evo_moves_every_ == 0;

  // Global moves.  The subruns are given the table of cumulative site rates again before the next batch; until then
  // nothing needs it kept, and some global moves allocate per-site arrays of their own.
  ref_cum_Q_l_.reset();
  // Stage timer for `--v0-report-timing`: adds the time since the last mark to `field`
  auto mark = timing_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto lap = [&](int64_t& field) {
    if (not timing_enabled_) { return; }
    auto now = std::chrono::steady_clock::now();
    field += std::chrono::duration_cast<std::chrono::nanoseconds>(now - mark).count();
    mark = now;
  };
  invalidate_derived_quantities_same_reference();
  validate_derived_quantities();
  lap(timing_.global_validate_nanos);
  auto flux_start = mutation_flux_enabled_ ? int64_t{calc_cur_num_muts()} : int64_t{0};

  // Each group of global moves below is fully independent of the others and is practically a Gibbs sampling
  // of one of the global parameters, so there's no point in doing lots of these moves

  if (not mpox_hack_enabled_) {
    // 1. Gibbs sampling of mu
    // Depends on Ttwiddle_a, {q_a} and num_muts
    if (mu_move_enabled_) {
      if (timing_enabled_) {
        timed_mu_move();
      } else {
        mu_move();
      }
      check_derived_quantities();
    }
    lap(timing_.global_mu_nanos);
    
    // 2. Pseudo-Gibbs sampling of evo model parameters
    // Depends only on num_muts_ab and counts of state in root sequence; after enough MCMC moves, the
    // resulting kappa & pi_a's are practically Gibbs sampled
    for (auto i = 0; i != 10 && evo_moves_due; ++i) {
      if (subst_frequencies_move_enabled_) {
        subst_frequencies_move();
        check_derived_quantities();
      }
      if (subst_exchangeability_move_enabled_) {
        subst_exchangeability_moves();
        check_derived_quantities();
      }
    }

    // 2b. Relative rates of the site partitions (nothing happens with a single partition)
    if (site_partition_rate_move_enabled_) {
      site_partition_rate_moves();
    }
  } else {
    // 1 & 2. Gibbs sampling of mu & mu_star
    mpox_hack_moves();
    check_derived_quantities();
    lap(timing_.global_mu_nanos);
  }

  // 3. Pseudo-Gibbs sampling of alpha
  // On integrating out the nu_l's, p(alpha) depends only on {M_l} and {TTwiddle_l}.  After lots of little alpha moves,
  // alpha is practically Gibbs sampled.  Then the nu_l's really are Gibbs sampled
  if (alpha_move_enabled_ && evo_moves_due) {
    alpha_moves();  // Gibbs samples all nu's as part of the alpha move
    check_derived_quantities();
  }
  if (freerate_ && evo_moves_due) {
    freerate_moves();  // (w, x) with the categories summed out, then every category
    check_derived_quantities();
  }
  if (relaxed_clock_ && evo_moves_due) {
    relaxed_clock_moves();  // one proposal per branch on log rho, then one on log s
    check_derived_quantities();
  }
  lap(timing_.global_subst_nanos);

  // 4-pre. Adjust resolution of staircases used in coalescent prior if they're really out of whack
  auto min_t = tree_.at_root().t;
  auto max_t = t_max_tip();
  auto cur_t_step = coalescent_prior_.t_step();
  auto span = max_t - min_t;
  if (coal_prior_fixed_t_step_ > 0.0) {
    // The grid is pinned by the user; see set_coal_prior_fixed_t_step().  Only cells beyond the root may be dropped.
    trim_coal_prior_grid();
  } else if (coal_prior_grid_tolerance_ > 0.0) {
    // With a tolerance in force, the resolution is set by the measured discretization excess rather
    // than by the span alone, so the trigger watches the span instead of the cell width: refine
    // again once the tree has grown or shrunk enough that the last measurement is stale.
    auto ratio = span / coal_prior_grid_span_at_retarget_;
    if (coal_prior_grid_span_at_retarget_ <= 0.0 || ratio < 2./3. || ratio > 4./3.) {
      retarget_coal_prior_grid();
      coal_prior_grid_span_at_retarget_ = span;
    }
  } else {
    auto target_t_step = span / target_coal_prior_cells_;
    auto min_t_step = (1.0) / target_coal_prior_cells_;  // Avoid degenerate cases when tree collapses
    auto ratio_cur_to_target = cur_t_step / target_t_step;
    auto retarget =  // Don't do this unless really needed
        (cur_t_step > min_t_step) &&
        (ratio_cur_to_target < 2./3. || ratio_cur_to_target > 4./3.);
    if (retarget) {
      auto new_t_step = std::max(min_t_step, 0.5 * (cur_t_step + target_t_step)); // Avoid jumping to an extreme
      set_coalescent_prior_t_step(new_t_step);
    }
  }

  lap(timing_.global_retarget_nanos);

  // 4. Pseudo-Gibbs sampling of population parameters
  // Depends only on tree topology; after enough MCMC moves, the
  // resulting population model parameters are practically Gibbs sampled
  const Pop_model& raw_pop_model = *pop_model_;
  
  if (typeid(raw_pop_model) == typeid(Exp_pop_model) && fast_global_step_ && exact_coalescent_correction_) {
    fast_exp_pop_moves();
    check_derived_quantities();
  } else if (typeid(raw_pop_model) == typeid(Exp_pop_model)) {
    for (auto i = 0; i != pop_moves_per_global_move_; ++i) {
      if (final_pop_size_move_enabled_) {
        pop_size_move();
        check_derived_quantities();
        if (timing_enabled_) { ++timing_.global_pop_moves; }
      }
      if (pop_growth_rate_move_enabled_) {
        pop_growth_rate_move();
        check_derived_quantities();
        if (timing_enabled_) { ++timing_.global_pop_moves; }
      }
    }
    
  } else if (typeid(raw_pop_model) == typeid(Skygrid_pop_model)) {
    skygrid_moves();
  }
  lap(timing_.global_pop_nanos);

  // 4a. Whole-site mutational-history refresh (opt-in).  It runs before the moves that carry the mutations along with
  // the node ages, so that those see freshly drawn histories (with no refreshes it does nothing and draws nothing).
  auto flux_before_refresh = mutation_flux_enabled_ ? int64_t{calc_cur_num_muts()} : int64_t{0};
  site_history_refresh_moves();
  lap(timing_.global_site_refresh_nanos);
  auto flux_after_refresh = mutation_flux_enabled_ ? int64_t{calc_cur_num_muts()} : int64_t{0};

  // 4b. Node-age HMC (opt-in)
  for (auto i = 0; i < node_hmc_trajectories_; ++i) {
    node_hmc_move();
    check_derived_quantities();
  }
  lap(timing_.global_node_hmc_nanos);

  // 5. Joint time-scale move (opt-in)
  if (global_scale_move_enabled_) {
    for (auto sweep = 0; sweep != scale_sweeps_per_global_move_; ++sweep) {
      if (sweep > 0) {
        const Pop_model& cur_pop_model = *pop_model_;
        if (typeid(cur_pop_model) == typeid(Skygrid_pop_model)) {
          validate_derived_quantities();
          skygrid_moves();
        }
      }
      if (can_batch_scale_moves()) {
        batched_scale_moves(global_scale_moves_per_global_move_);
      } else {
        for (auto i = 0; i != global_scale_moves_per_global_move_; ++i) { global_scale_move(); }
      }
    }
  }
  lap(timing_.global_scale_nanos);

  // 5b. Intensity-preserving joint time move (opt-in)
  if (global_warp_move_enabled_) { global_warp_move(); }

  if (mutation_flux_enabled_) {
    auto& f = global_mutation_flux_;
    auto refresh_delta = flux_after_refresh - flux_before_refresh;
    f.site_refresh_abs_delta += std::abs(refresh_delta);
    f.site_refresh_net_delta += refresh_delta;
    if (refresh_delta != 0) { ++f.site_refresh_steps_changed; }
    f.other_abs_delta += std::abs(flux_before_refresh - flux_start)
                         + std::abs(int64_t{calc_cur_num_muts()} - flux_after_refresh);
  }
  lap(timing_.global_rest_nanos);
}

auto Run::timed_mu_move() -> void {
  auto cur_num_muts = static_cast<int64_t>(num_muts_);
  if (timing_.mu_move_last_num_muts >= 0) {
    auto delta = cur_num_muts - timing_.mu_move_last_num_muts;
    if (delta != 0) { ++timing_.mu_move_num_muts_changed; }
    timing_.mu_move_sum_abs_delta_num_muts += std::abs(delta);
  }
  timing_.mu_move_last_num_muts = cur_num_muts;
  auto old_mu = subst_model_.mu;
  auto start = std::chrono::steady_clock::now();
  mu_move();
  timing_.mu_move_nanos += nanos_since(start);
  ++timing_.mu_move_calls;
  auto delta_log_mu = std::log(subst_model_.mu / old_mu);
  timing_.mu_move_sum_sq_delta_log_mu += delta_log_mu * delta_log_mu;
}


auto Run::resume_state() const -> Resume_state {
  auto state = Resume_state{};
  {
    auto oss = std::ostringstream{};
    oss << bitgen_;
    state.prng = oss.str();
  }
  for (const auto& gen : subbitgens_) {
    auto oss = std::ostringstream{};
    oss << gen;
    state.sub_prngs.push_back(oss.str());
  }
  if (partition_stencils_valid_) {
    for (const auto& stencil : partition_stencils_) {
      auto cut_points = std::vector<Node_index>{};
      for (const auto& info : stencil) { cut_points.push_back(info.cut_point); }
      state.stencils.push_back(std::move(cut_points));
    }
    state.stencil_refresh_step = next_partition_stencil_refresh_step_;
  }
  return state;
}

auto Run::restore_resume_state(const Resume_state& state) -> void {
  auto restore_gen = [](std::mt19937& gen, const std::string& text, const char* what) {
    auto iss = std::istringstream{text};
    auto restored = std::mt19937{};
    iss >> restored;
    if (iss.fail()) {
      throw std::invalid_argument(std::string{"The saved "} + what + " random number generator state cannot be read");
    }
    gen = restored;
  };
  if (state.prng.empty()) { return; }
  restore_gen(bitgen_, state.prng, "run");
  subbitgens_.clear();
  for (const auto& text : state.sub_prngs) {
    subbitgens_.emplace_back();
    restore_gen(subbitgens_.back(), text, "part");
  }
  if (not state.stencils.empty() && state.stencil_refresh_step >= 0) {
    auto stencils = std::vector<std::vector<Partition_part_info>>{};
    for (const auto& cut_points : state.stencils) {
      auto stencil = std::vector<Partition_part_info>{};
      for (auto cut_point : cut_points) {
        if (cut_point < 0 || cut_point >= std::ssize(tree_)) {
          throw std::invalid_argument(absl::StrFormat(
              "A saved partition stencil refers to node %d, but the tree has %d nodes", cut_point, std::ssize(tree_)));
        }
        stencil.push_back(Partition_part_info{cut_point});
      }
      stencils.push_back(std::move(stencil));
    }
    partition_stencils_ = std::move(stencils);
    partition_stencils_valid_ = true;
    next_partition_stencil_refresh_step_ = state.stencil_refresh_step;
  }
}

auto Run::set_global_scale_move_enabled(bool enabled) -> void {
  if (enabled) {
    global_scale_move_enabled_ = false;
    check_global_scale_move_supported();
  }
  global_scale_move_enabled_ = enabled;
}

auto Run::set_evo_moves_every(int count) -> void {
  if (count < 1) { throw std::invalid_argument("The substitution model should be updated every 1 or more global moves"); }
  evo_moves_every_ = count;
}

auto Run::set_scale_sweeps_per_global_move(int count) -> void {
  if (count < 1) { throw std::invalid_argument("The number of time-scale sweeps per global move should be at least 1"); }
  scale_sweeps_per_global_move_ = count;
}

auto Run::set_global_scale_move_window(double window) -> void {
  if (not (window > 0.0) || not std::isfinite(window)) {
    throw std::invalid_argument("The log-scale window of the joint time-scale move must be positive and finite");
  }
  global_scale_move_window_ = window;
}

auto Run::set_global_scale_moves_per_global_move(int count) -> void {
  if (count < 1) {
    throw std::invalid_argument("The joint time-scale move needs at least one proposal per global step");
  }
  global_scale_moves_per_global_move_ = count;
}

auto Run::check_global_scale_move_supported() const -> void {
  auto refuse = [](const std::string& why) {
    throw std::invalid_argument("The joint time-scale move is not supported here: " + why);
  };
  // Without the exact correction the target is the cell prior, which must then be one fixed density
  if (not (coal_prior_fixed_t_step_ > 0.0)) { refuse("it needs a pinned coalescent grid (a fixed t_step)"); }
  if (mpox_hack_enabled_) { refuse("the mpox hack is not supported"); }
  const Pop_model& raw_pop_model = *pop_model_;
  if (typeid(raw_pop_model) != typeid(Exp_pop_model) && typeid(raw_pop_model) != typeid(Skygrid_pop_model)) {
    refuse("only the exponential and Skygrid population models are supported");
  }
}

// ---------------------------------------------------------------------------------------------
// Node-age HMC (doc/extended/node_hmc.md)
// ---------------------------------------------------------------------------------------------

auto Run::set_node_hmc_trajectories(int count) -> void {
  if (count < 0) { throw std::invalid_argument("The number of node-age HMC trajectories cannot be negative"); }
  node_hmc_trajectories_ = count;
}

auto Run::set_node_hmc_dt_scale(double scale) -> void {
  if (not (scale > 0.0) || not std::isfinite(scale)) {
    throw std::invalid_argument("The step scale of the node-age HMC must be positive and finite");
  }
  node_hmc_dt_scale_ = scale;
}

auto Run::set_node_hmc_steps(int steps) -> void {
  if (steps < 1) { throw std::invalid_argument("A node-age HMC trajectory needs at least one step"); }
  node_hmc_steps_ = steps;
}

auto Run::check_node_hmc_supported() const -> void {
  auto refuse = [](const std::string& why) {
    throw std::invalid_argument("The node-age HMC is not supported here: " + why);
  };
  if (not exact_coalescent_correction_) { refuse("it needs the exact coalescent correction"); }
  if (not (coal_prior_fixed_t_step_ > 0.0)) { refuse("it needs a pinned coalescent grid (a fixed t_step)"); }
  if (mpox_hack_enabled_) { refuse("the mpox hack is not supported"); }
  if (not pop_model_supports_exact_correction(*pop_model_)) {
    refuse("only the exponential, constant and Skygrid population models are supported");
  }
}

auto Run::make_node_hmc() -> Node_hmc {
  validate_derived_quantities();
  const Pop_model& raw_pop_model = *pop_model_;
  const auto is_exp = typeid(raw_pop_model) == typeid(Exp_pop_model);
  auto params = Node_hmc_params{};
  params.mu = mu();
  params.sample_mu = mu_move_enabled_;
  params.mu_prior_alpha = mu_prior_alpha_;
  params.mu_prior_beta = mu_prior_beta_;
  params.pop_model = pop_model_;
  params.sample_n0 = is_exp && final_pop_size_move_enabled_;
  params.sample_g = is_exp && pop_growth_rate_move_enabled_;
  params.inv_n0_prior_alpha = pop_inv_n0_prior_alpha_;
  params.inv_n0_prior_beta = pop_inv_n0_prior_beta_;
  params.g_prior_mu = pop_g_prior_mu_;
  params.g_prior_scale = pop_g_prior_scale_;
  params.g_min = pop_g_min_;
  params.g_max = pop_g_max_;
  params.sample_skygrid_level = pop_model_is_skygrid(raw_pop_model);
  params.skygrid_inv_nbar_prior_alpha = skygrid_inv_nbar_prior_alpha_;
  params.skygrid_inv_nbar_prior_beta = skygrid_inv_nbar_prior_beta_;
  params.skygrid_barrier_enabled = skygrid_low_gamma_barrier_enabled_;
  params.skygrid_barrier_loc = skygrid_low_gamma_barrier_loc_;
  params.skygrid_barrier_scale = skygrid_low_gamma_barrier_scale_;
  params.max_abs_gamma = k_max_representable_gamma;
  if (not calibrations_.empty()) {
    params.calibrations = &calibrations_;
    params.calibration_nodes = calibration_nodes_;
  }
  params.max_root_age = coalescent_prior_.cell_growth() != 1.0
      ? geometric_cell_age_bound(coal_prior_grid_max_cells_, coal_prior_fixed_t_step_, coalescent_prior_.cell_growth())
      : coal_prior_fixed_t_step_ * static_cast<double>(coal_prior_grid_max_cells_);

  // The mass of eta is a constant of the run: 1 plus the precision, relative to the age, of every calibration
  if (std::isnan(node_hmc_eta_mass_)) {
    node_hmc_eta_mass_ = 1.0;
    for (const auto& c : calibrations_.calibrations) {
      const auto& prior = c.prior;
      auto width = 1.0;
      switch (prior.distribution) {
        case Calibration_distribution::lognormal: width = prior.sigma; break;
        case Calibration_distribution::normal: width = prior.stddev / std::max(prior.mean, prior.stddev); break;
        case Calibration_distribution::uniform:
          width = (prior.oldest_age - prior.youngest_age)
              / (std::sqrt(12.0) * std::max(0.5 * (prior.oldest_age + prior.youngest_age), 1e-300));
          break;
      }
      if (width > 0.0 && std::isfinite(width)) { node_hmc_eta_mass_ += 1.0 / (width * width); }
    }
  }

  auto lambda_i = calc_lambda_i(tree_, evo_, *cur_ref_cum_Q_l());
  return Node_hmc{tree_, evo_, lambda_i, std::move(params), node_hmc_eta_mass_};
}

auto Run::node_hmc_move() -> void {
  check_node_hmc_supported();
  // The mass matrix is built inside `node_hmc_move_with`; momenta are drawn in units of the masses there
  auto dt = absl::Exponential(bitgen_, 1.0 / (node_hmc_dt_scale_ * 2.0 * std::numbers::pi / 100.0));
  auto num_coordinates = 0;
  for (const auto& node : index_order_traversal(tree_)) { if (not tree_.at(node).is_tip()) { ++num_coordinates; } }
  num_coordinates += 4;  // at most psi, phi1, phi2 and phi0; unused entries are ignored
  auto momenta = std::vector<double>(num_coordinates);
  for (auto& p : momenta) { p = absl::Gaussian(bitgen_, 0.0, 1.0); }
  auto uniform_draw = absl::Uniform(bitgen_, 0.0, 1.0);
  node_hmc_move_with(dt, momenta, uniform_draw);
}

// `momenta` holds standard normal draws, one per coordinate in the order of `Node_hmc` (extra entries are ignored);
// they are scaled by the square roots of the masses here
auto Run::node_hmc_move_with(double dt, const std::vector<double>& momenta, double uniform_draw) -> Node_hmc_result {
  auto start = std::chrono::steady_clock::now();
  check_node_hmc_supported();
  if (not tree_.at_root().mutations.empty()) {
    normalize_root();
    invalidate_derived_quantities();
  }
  validate_derived_quantities();
  auto result = Node_hmc_result{};
  ++node_hmc_stats_.proposed;

  auto hmc = make_node_hmc();
  auto d = hmc.dimension();
  CHECK_GE(std::ssize(momenta), d);
  const auto& m = hmc.masses();
  auto q = hmc.initial_q();
  auto p = std::vector<double>(d);
  for (auto i = 0; i != d; ++i) { p[i] = momenta[i] * std::sqrt(m[i]); }
  auto kinetic = [&] {
    auto k = 0.0;
    for (auto i = 0; i != d; ++i) { k += 0.5 * p[i] * p[i] / m[i]; }
    return k;
  };

  const auto old_target = log_G_ + log_coalescent_prior_ + log_coal_exact_correction_ + log_other_priors_
      + log_calibration_prior_;
  const auto H_start = -(old_target + hmc.log_extra(q)) + kinetic();

  // Position Verlet: half drift, kick, half drift
  auto gradient = std::vector<double>{};
  auto inside = true;
  for (auto step = 0; step != node_hmc_steps_ && inside; ++step) {
    for (auto i = 0; i != d; ++i) { q[i] += 0.5 * dt * p[i] / m[i]; }
    auto why = Node_hmc_outside::none;
    if (not hmc.log_density(q, &gradient, &why)) { inside = false; result.why = why; break; }
    for (auto i = 0; i != d; ++i) { p[i] += dt * gradient[i]; }
    for (auto i = 0; i != d; ++i) { q[i] += 0.5 * dt * p[i] / m[i]; }
  }
  if (inside) {
    auto why = Node_hmc_outside::none;
    if (not hmc.log_density(q, nullptr, &why)) { inside = false; result.why = why; }
  }
  if (not inside) {
    result.outside = true;
    result.delta_H = std::numeric_limits<double>::quiet_NaN();
    result.log_alpha = -std::numeric_limits<double>::infinity();
    ++node_hmc_stats_.outside;
    ++node_hmc_stats_.outside_by_reason[static_cast<int>(result.why)];
    node_hmc_stats_.nanos += nanos_since(start);
    return result;
  }

  result.final_momenta.resize(d);
  for (auto i = 0; i != d; ++i) { result.final_momenta[i] = p[i] / std::sqrt(m[i]); }

  // The end point: the run's own target, recomputed from scratch
  auto snapshot = tree_;
  const auto old_mu = mu();
  const auto old_pop_model = pop_model_;
  auto applied = hmc.apply(q, tree_);
  if (not applied) {  // `log_density` checks the same condition at every point, so this is not expected
    tree_ = std::move(snapshot);
    result.outside = true;
    result.why = Node_hmc_outside::not_finite;
    result.delta_H = std::numeric_limits<double>::quiet_NaN();
    result.log_alpha = -std::numeric_limits<double>::infinity();
    ++node_hmc_stats_.outside;
    ++node_hmc_stats_.outside_by_reason[static_cast<int>(result.why)];
    node_hmc_stats_.nanos += nanos_since(start);
    return result;
  }
  const auto& values = *applied;
  ++ref_version_;
  if (mu_move_enabled_) { set_mu(values.mu); }
  pop_model_ = values.pop_model;
  coalescent_prior_.pop_model_changed(pop_model_);
  invalidate_derived_quantities();
  validate_derived_quantities();
  const auto new_target = log_G_ + log_coalescent_prior_ + log_coal_exact_correction_ + log_other_priors_
      + log_calibration_prior_;
  const auto H_end = -(new_target + hmc.log_extra(q)) + kinetic();
#ifndef NDEBUG
  // The q-space density and the recomputed target differ by the same constant at both ends
  {
    auto offset_start = *hmc.log_density(hmc.initial_q(), nullptr) - hmc.log_extra(hmc.initial_q()) - old_target;
    auto offset_end = *hmc.log_density(q, nullptr) - hmc.log_extra(q) - new_target;
    CHECK_LE(std::abs(offset_end - offset_start), 1e-9 * (1.0 + std::abs(old_target) + std::abs(new_target)));
  }
#endif
  result.delta_H = H_end - H_start;
  result.log_alpha = std::isfinite(new_target) ? -result.delta_H : -std::numeric_limits<double>::infinity();
  if (std::isfinite(result.delta_H)) { node_hmc_stats_.sum_abs_delta_H += std::abs(result.delta_H); }

  if (result.log_alpha >= 0.0 || uniform_draw < std::exp(result.log_alpha)) {
    result.accepted = true;
    ++node_hmc_stats_.accepted;
    repartition();
  } else {
    tree_ = std::move(snapshot);
    ++ref_version_;
    set_mu(old_mu);
    pop_model_ = old_pop_model;
    coalescent_prior_.pop_model_changed(pop_model_);
    invalidate_derived_quantities();
    validate_derived_quantities();
  }
  node_hmc_stats_.nanos += nanos_since(start);
  return result;
}

auto Run::global_scale_move() -> void {
  auto u = absl::Uniform(bitgen_, -global_scale_move_window_, +global_scale_move_window_);
  auto accept_draw = absl::Uniform(bitgen_, 0.0, 1.0);
  if (global_scale_anchors_ != Global_scale_anchors::youngest_sample) {
    ratio_root_move_with(u, accept_draw);
    return;
  }
  if (not timing_enabled_) {
    global_scale_move_with(u, accept_draw);
    return;
  }
  auto start = std::chrono::steady_clock::now();
  auto result = global_scale_move_with(u, accept_draw);
  auto& st = timing_.scale;
  st.nanos += nanos_since(start);

  using Exit = Global_scale_move_result::Exit;
  switch (result.exit) {
    case Exit::none: break;
    case Exit::pop_params: ++st.exit_pop_params; break;
    case Exit::grid_span: ++st.exit_grid_span; break;
    case Exit::node_order: ++st.exit_node_order; break;
    case Exit::mutation_order: ++st.exit_mutation_order; break;
    case Exit::non_finite: ++st.exit_non_finite; break;
  }
  auto bin = std::clamp(static_cast<int>(Global_scale_move_stats::k_num_bins * std::abs(u) / global_scale_move_window_),
                        0, Global_scale_move_stats::k_num_bins - 1);
  ++st.proposed[bin];
  if (result.exit != Exit::none) { return; }

  // Every tree here is binary, so the inner nodes are known from the node count
  const auto n_internal = static_cast<double>((std::ssize(tree_) - 1) / 2);
  const Pop_model& raw_pop_model = *pop_model_;
  const auto is_exp = typeid(raw_pop_model) == typeid(Exp_pop_model);
  const auto p = (is_exp && final_pop_size_move_enabled_ ? 1 : 0) - (mu_move_enabled_ ? 1 : 0)
                 - (is_exp && pop_growth_rate_move_enabled_ ? 1 : 0);
  const double groups[Global_scale_move_stats::k_num_groups] = {
      result.delta_log_G + result.log_jacobian - (n_internal + p) * u,
      result.delta_log_coalescent + n_internal * u,
      result.delta_log_calibration,
      result.delta_log_other_priors + p * u};
  auto sum = 0.0;
  for (auto g : groups) { sum += g; }
  st.max_abs_decomposition_error = std::max(st.max_abs_decomposition_error, std::abs(sum - result.log_alpha));
  ++st.valid[bin];
  auto& sums = result.accepted ? st.sum_groups_accepted[bin] : st.sum_groups_rejected[bin];
  for (auto k = 0; k != Global_scale_move_stats::k_num_groups; ++k) { sums[k] += groups[k]; }
  if (result.accepted) {
    ++st.accepted[bin];
    st.sum_sq_u_accepted[bin] += u * u;
  }
}

// The ages of the inner nodes, measured back from the youngest sample, are multiplied by s = exp(u); the samples stay
// where they are and every mutation keeps its relative position on its branch.  Of the global parameters only those the
// run samples are transformed with the ages: mu -> mu / s; exponential model: n0 -> s n0, g -> g / s; Skygrid: every
// gamma_k -> gamma_k + u.  With all samples at one time the map of every mutation age is the same multiplication as
// that of the node ages.  See doc/extended/global_scale_move.md.
// Can a run of joint time-scale moves be carried out on the event times alone?
auto Run::can_batch_scale_moves() const -> bool {
  const Pop_model& raw_pop_model = *pop_model_;
  if (not (global_scale_batched_ && global_scale_anchors_ == Global_scale_anchors::youngest_sample
           && exact_coalescent_correction_ && mu_move_enabled_ && not mpox_hack_enabled_
           && typeid(raw_pop_model) == typeid(Skygrid_pop_model))) {
    return false;
  }
  auto t_ref = calc_max_tip_time(tree_);
  for (const auto& node : index_order_traversal(tree_)) {
    if (tree_.at(node).is_tip() && tree_.at(node).t != t_ref) { return false; }
  }
  return true;
}

// The same transitions as `count` calls of `global_scale_move`, when every sample has the same time, under the exact
// coalescent density and a Skygrid model.  Then the scaling leaves the waiting-time terms of the branch log G alone (they
// are products mu x t), and its -M u from the M mutation rates cancels the M u of the Jacobian of the mutation times.
// What is left of the posterior depends only on the coalescence times, the calibrated ages, mu and the curve, so the
// moves need not touch the tree: only the product of the accepted ones is applied, once, at the end.
auto Run::batched_scale_moves(int count) -> void {
  check_global_scale_move_supported();
  if (not tree_.at_root().mutations.empty()) {
    normalize_root();
    invalidate_derived_quantities();
  }
  validate_derived_quantities();

  const auto original_pop_model = std::static_pointer_cast<const Skygrid_pop_model>(pop_model_);
  const auto refit = global_scale_refits_skygrid_ && original_pop_model->type() == Skygrid_pop_model::Type::k_staircase;
  const auto original_mu = mu();
  const auto t_ref = calc_max_tip_time(tree_);
  const auto original_events = coalescent_event_times_of(tree_);
  const auto n_internal = std::ssize(original_events.coalescence_times);
  const auto max_span = coalescent_prior_.cell_growth() != 1.0
      ? geometric_cell_age_bound(coal_prior_grid_max_cells_, coal_prior_fixed_t_step_, coalescent_prior_.cell_growth())
      : coal_prior_fixed_t_step_ * static_cast<double>(coal_prior_grid_max_cells_);

  struct State {
    double log_scale;  // relative to the tree as it is
    std::shared_ptr<const Skygrid_pop_model> pop_model;
    Coalescent_event_times events;
    double log_target;  // up to a constant; includes the Jacobian of the scaling, but not that of the curve
    std::optional<Skygrid_refit> fit;
  };
  auto scaled = [&](double t, double s) { return t_ref - s * (t_ref - t); };
  auto make_state = [&](double log_scale, std::shared_ptr<const Skygrid_pop_model> pop_model,
                        Coalescent_event_times events, std::optional<Skygrid_refit> fit) -> State {
    auto s = std::exp(log_scale);
    auto log_target = calc_exact_coalescent_log_prior(events, *pop_model);
    for (auto i = 0; i != std::ssize(calibrations_.calibrations); ++i) {
      const auto& node = tree_.at(calibration_nodes_[i]);
      log_target += calibrations_.calibrations[i].log_density_at(node.is_tip() ? node.t : scaled(node.t, s));
    }
    log_target += -(mu_prior_alpha_ - 1) * log_scale - mu_prior_beta_ * original_mu / s;
    log_target += static_cast<double>(n_internal - 1) * log_scale;
    auto saved = std::exchange(pop_model_, pop_model);
    log_target += calc_cur_skygrid_gmrf_prior();
    pop_model_ = std::move(saved);
    return State{log_scale, std::move(pop_model), std::move(events), log_target, std::move(fit)};
  };
  auto make_events = [&](double log_scale) {
    auto events = original_events;
    auto s = std::exp(log_scale);
    for (auto& t : events.coalescence_times) { t = scaled(t, s); }
    return events;
  };
  auto make_fit = [&](const Coalescent_event_times& events) -> std::optional<Skygrid_refit> {
    if (not refit) { return std::nullopt; }
    return Skygrid_refit{events, *original_pop_model, skygrid_tau_};
  };

  auto cur = make_state(0.0, original_pop_model, original_events, make_fit(original_events));
  auto accepted = 0;
  for (auto i = 0; i != count; ++i) {
    auto u = absl::Uniform(bitgen_, -global_scale_move_window_, +global_scale_move_window_);
    auto accept_draw = absl::Uniform(bitgen_, 0.0, 1.0);
    ++global_scale_proposed_;

    auto log_scale = cur.log_scale + u;
    if (not (std::exp(log_scale) * (t_ref - tree_.at_root().t) <= max_span)) { continue; }
    auto events = make_events(log_scale);
    auto fit = make_fit(events);
    auto gamma = cur.pop_model->gamma();
    auto log_jacobian = 0.0;
    if (refit) {
      if (not (cur.fit->valid() && fit->valid())) { continue; }
      gamma = fit->restore(cur.fit->standardize(gamma));
      log_jacobian = cur.fit->log_det_l() - fit->log_det_l();
    } else {
      for (auto& value : gamma) { value += u; }
    }
    if (not skygrid_gammas_are_representable(gamma)) { continue; }

    auto next = make_state(
        log_scale,
        std::make_shared<const Skygrid_pop_model>(original_pop_model->x(), std::move(gamma), original_pop_model->type()),
        std::move(events), std::move(fit));
    auto log_alpha = next.log_target - cur.log_target + log_jacobian;
    if (log_alpha >= 0.0 || accept_draw < std::exp(log_alpha)) {
      cur = std::move(next);
      ++accepted;
      global_scale_abs_u_accepted_ += std::abs(u);
    }
  }
  if (accepted == 0) { return; }

  // Scaling is monotonic, so only rounding can put times out of order.  In that case the batch is abandoned.
  auto s = std::exp(cur.log_scale);
  for (const auto& node : index_order_traversal(tree_)) {
    const auto& n = tree_.at(node);
    if (n.parent == k_no_node) { continue; }
    auto t_parent = scaled(tree_.at(n.parent).t, s);
    auto t_child = n.is_tip() ? n.t : scaled(n.t, s);
    auto ok = t_parent < t_child;
    for (const auto& m : n.mutations) {
      auto t_mut = scaled(m.t, s);
      ok = ok && t_parent <= t_mut && t_mut <= t_child;
    }
    if (not ok) { return; }
  }
  for (const auto& node : index_order_traversal(tree_)) {
    auto& n = tree_.at(node);
    if (not n.is_tip()) { n.t = scaled(n.t, s); }
    for (auto& m : n.mutations) { m.t = scaled(m.t, s); }
  }
  global_scale_accepted_ += accepted;
  set_mu(original_mu / s);
  pop_model_ = cur.pop_model;
  coalescent_prior_.pop_model_changed(pop_model_);
  invalidate_derived_quantities();
  validate_derived_quantities();
  repartition();
}

auto Run::global_scale_move_with(double u, double accept_draw) -> Global_scale_move_result {
  if (not std::isfinite(u)) {
    throw std::invalid_argument("The log scale of the joint time-scale move must be finite");
  }
  check_global_scale_move_supported();
  if (not tree_.at_root().mutations.empty()) {
    normalize_root();  // mutations above the root have no age; fold them into the reference sequence
    invalidate_derived_quantities();
  }
  validate_derived_quantities();
  auto result = Global_scale_move_result{};
  result.log_scale = u;

  const auto old_log_G = log_G_;
  const auto old_log_coal = log_coalescent_prior_ + log_coal_exact_correction_;
  const auto old_log_other = log_other_priors_;
  const auto old_log_calib = log_calibration_prior_;
  const auto old_target = old_log_G + old_log_coal + old_log_other + old_log_calib;

  const auto old_pop_model = pop_model_;
  const Pop_model& raw_pop_model = *old_pop_model;
  const auto is_exp = typeid(raw_pop_model) == typeid(Exp_pop_model);
  const auto scale_mu = mu_move_enabled_;
  const auto scale_n0 = is_exp && final_pop_size_move_enabled_;
  const auto scale_g = is_exp && pop_growth_rate_move_enabled_;

  const auto s = std::exp(u);
  const auto t_ref = calc_max_tip_time(tree_);
  auto scaled = [&](double t) { return t_ref - s * (t_ref - t); };
  auto one_sample_time = true;
  auto n_internal = int64_t{0};
  auto n_mutations = int64_t{0};
  for (const auto& node : index_order_traversal(tree_)) {
    if (tree_.at(node).is_tip()) {
      one_sample_time = one_sample_time && tree_.at(node).t == t_ref;
    } else {
      ++n_internal;
    }
    n_mutations += std::ssize(tree_.at(node).mutations);
  }
  auto new_t = [&](Node_index node) { return tree_.at(node).is_tip() ? tree_.at(node).t : scaled(tree_.at(node).t); };

  auto new_g = 0.0;
  if (is_exp) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(raw_pop_model);
    new_g = scale_g ? exp_pop_model.growth_rate() / s : exp_pop_model.growth_rate();
  }
  auto log_jacobian_gamma = 0.0;
  auto new_gamma = std::vector<double>{};
  if (not is_exp) {
    new_gamma = static_cast<const Skygrid_pop_model&>(raw_pop_model).gamma();
    const auto& skygrid = static_cast<const Skygrid_pop_model&>(raw_pop_model);
    if (global_scale_refits_skygrid_ && skygrid.type() == Skygrid_pop_model::Type::k_staircase) {
      auto events = coalescent_event_times_of(tree_);
      auto old_fit = Skygrid_refit{events, skygrid, skygrid_tau_};
      for (auto& t : events.coalescence_times) { t = scaled(t); }
      auto new_fit = Skygrid_refit{events, skygrid, skygrid_tau_};
      if (not (old_fit.valid() && new_fit.valid())) {
        ++global_scale_proposed_;
        result.log_alpha = -std::numeric_limits<double>::infinity();
        result.exit = Global_scale_move_result::Exit::pop_params;
        return result;
      }
      new_gamma = new_fit.restore(old_fit.standardize(new_gamma));
      log_jacobian_gamma = old_fit.log_det_l() - new_fit.log_det_l();
    } else {
      for (auto& value : new_gamma) { value += u; }
    }
  }
  ++global_scale_proposed_;
  // A Skygrid curve outside the representable range is outside the support of the Skygrid moves
  if ((scale_g && (new_g < pop_g_min_ || new_g > pop_g_max_))
      || (not is_exp && not skygrid_gammas_are_representable(new_gamma))) {
    result.log_alpha = -std::numeric_limits<double>::infinity();
    result.exit = Global_scale_move_result::Exit::pop_params;
    return result;
  }

  // The scaled genealogy must stay ordered (an inner node may not pass below a sample under it: outside the support)
  // and representable, and its span must fit the pinned coalescent grid (at most `coal_prior_grid_max_cells_` cells, as
  // for the retargeting rules; a numerical limit far outside any state a data set supports).  A proposal outside this
  // range is rejected before anything is changed.
  auto valid = std::isfinite(s) && s > 0.0
      && s * (t_ref - tree_.at_root().t)
             <= (coalescent_prior_.cell_growth() != 1.0
                 ? geometric_cell_age_bound(coal_prior_grid_max_cells_, coal_prior_fixed_t_step_,
                                            coalescent_prior_.cell_growth())
                 : coal_prior_fixed_t_step_ * static_cast<double>(coal_prior_grid_max_cells_));
  auto exit = valid ? Global_scale_move_result::Exit::node_order : Global_scale_move_result::Exit::grid_span;
  auto sum_log_branch_ratios = 0.0;
  for (const auto& node : index_order_traversal(tree_)) {
    if (not valid) { break; }
    const auto& n = tree_.at(node);
    if (n.parent == k_no_node) { continue; }
    auto t_parent = new_t(n.parent);
    auto t_child = new_t(node);
    if (not (std::isfinite(t_parent) && std::isfinite(t_child) && t_parent < t_child)) { valid = false; break; }
    if (n.mutations.empty()) { continue; }
    if (one_sample_time) {
      for (const auto& m : n.mutations) {
        auto t_mut = scaled(m.t);
        if (not (std::isfinite(t_mut) && t_mut >= t_parent && t_mut <= t_child)) {
          valid = false;
          exit = Global_scale_move_result::Exit::mutation_order;
          break;
        }
      }
    } else {
      auto old_length = n.t - tree_.at(n.parent).t;
      if (not (old_length > 0.0)) { valid = false; break; }
      sum_log_branch_ratios += std::ssize(n.mutations) * std::log((t_child - t_parent) / old_length);
    }
  }
  if (not valid) {
    result.log_alpha = -std::numeric_limits<double>::infinity();
    result.exit = exit;
    return result;
  }

  // Jacobian: s per inner-node age, s for n0, 1/s for mu and for g, and per mutation the ratio of the new to the old
  // length of its branch (s when all samples share one time); the shift of the Skygrid gammas has Jacobian 1
  const auto powers_of_s = n_internal + (scale_n0 ? 1 : 0) - (scale_mu ? 1 : 0) - (scale_g ? 1 : 0);
  result.log_jacobian = one_sample_time
      ? static_cast<double>(powers_of_s + n_mutations) * u
      : static_cast<double>(powers_of_s) * u + sum_log_branch_ratios;
  result.log_jacobian += log_jacobian_gamma;

  auto snapshot = tree_;
  for (const auto& node : index_order_traversal(tree_)) {
    auto& n = tree_.at(node);
    if (n.parent == k_no_node || one_sample_time || n.mutations.empty()) { continue; }
    // The parent's time may already be the new one (index order is arbitrary), so both ends come from the snapshot
    const auto& old_parent = snapshot.at(n.parent);
    const auto& old_node = snapshot.at(node);
    auto t_parent = old_parent.is_tip() ? old_parent.t : scaled(old_parent.t);
    auto t_child = old_node.is_tip() ? old_node.t : scaled(old_node.t);
    auto ratio = (t_child - t_parent) / (old_node.t - old_parent.t);
    for (auto& m : n.mutations) { m.t = std::clamp(t_child - (old_node.t - m.t) * ratio, t_parent, t_child); }
  }
  for (const auto& node : index_order_traversal(tree_)) {
    auto& n = tree_.at(node);
    if (not n.is_tip()) { n.t = scaled(n.t); }
    if (one_sample_time) {
      for (auto& m : n.mutations) { m.t = scaled(m.t); }
    }
  }

  const auto old_mu = mu();
  if (scale_mu) { set_mu(old_mu / s); }
  if (is_exp) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(raw_pop_model);
    pop_model_ = std::make_shared<Exp_pop_model>(
        exp_pop_model.t0(), scale_n0 ? s * exp_pop_model.pop_at_t0() : exp_pop_model.pop_at_t0(), new_g,
        exp_pop_model.min_pop());
  } else {
    const auto& skygrid = static_cast<const Skygrid_pop_model&>(raw_pop_model);
    pop_model_ = std::make_shared<Skygrid_pop_model>(skygrid.x(), std::move(new_gamma), skygrid.type());
  }
  coalescent_prior_.pop_model_changed(pop_model_);
  invalidate_derived_quantities();
  validate_derived_quantities();

  const auto new_log_coal = log_coalescent_prior_ + log_coal_exact_correction_;
  const auto new_target = log_G_ + new_log_coal + log_other_priors_ + log_calibration_prior_;
  result.delta_log_G = log_G_ - old_log_G;
  result.delta_log_coalescent = new_log_coal - old_log_coal;
  result.delta_log_other_priors = log_other_priors_ - old_log_other;
  result.delta_log_calibration = log_calibration_prior_ - old_log_calib;
  // With one sample time, the exact density and an unfloored exponential model, the three scale-carrying terms add to -u
  if (one_sample_time && exact_coalescent_correction_ && scale_mu && scale_n0 && scale_g && is_exp
      && static_cast<const Exp_pop_model&>(raw_pop_model).min_pop() == 0.0
      && static_cast<const Exp_pop_model&>(raw_pop_model).t0() == t_ref && std::isfinite(new_target)) {
    result.scale_free_residual = (result.delta_log_G + result.delta_log_coalescent + result.log_jacobian) + u;
    global_scale_max_abs_residual_ = std::max(global_scale_max_abs_residual_, std::abs(result.scale_free_residual));
  }
  result.log_alpha = std::isfinite(new_target)
      ? (new_target - old_target) + result.log_jacobian
      : -std::numeric_limits<double>::infinity();
  if (not std::isfinite(result.log_alpha)) { result.exit = Global_scale_move_result::Exit::non_finite; }

  if (result.log_alpha >= 0.0 || accept_draw < std::exp(result.log_alpha)) {
    result.accepted = true;
    ++global_scale_accepted_;
    global_scale_abs_u_accepted_ += std::abs(u);
    repartition();
    return result;
  }

  tree_ = std::move(snapshot);
  ++ref_version_;
  set_mu(old_mu);
  pop_model_ = old_pop_model;
  coalescent_prior_.pop_model_changed(pop_model_);
  invalidate_derived_quantities();
  validate_derived_quantities();
  return result;
}

auto Run::set_global_warp_move_enabled(bool enabled) -> void {
  if (enabled) {
    global_warp_move_enabled_ = false;
    check_global_warp_move_supported();
  }
  global_warp_move_enabled_ = enabled;
}

auto Run::set_global_warp_move_window(double window) -> void {
  if (not (window > 0.0) || not std::isfinite(window)) {
    throw std::invalid_argument("The log-scale window of the intensity-preserving time move must be positive and finite");
  }
  global_warp_move_window_ = window;
}

auto Run::check_global_warp_move_supported() const -> void {
  auto refuse = [](const std::string& why) {
    throw std::invalid_argument("The intensity-preserving time move is not supported here: " + why);
  };
  if (not (coal_prior_fixed_t_step_ > 0.0)) { refuse("it needs a pinned coalescent grid (a fixed t_step)"); }
  if (not exact_coalescent_correction_) { refuse("it needs the exact coalescent correction"); }
  if (mpox_hack_enabled_) { refuse("the mpox hack is not supported"); }
  if (not mu_move_enabled_) { refuse("it needs a sampled mutation rate"); }
  const Pop_model& raw_pop_model = *pop_model_;
  if (typeid(raw_pop_model) != typeid(Skygrid_pop_model)
      || static_cast<const Skygrid_pop_model&>(raw_pop_model).type() != Skygrid_pop_model::Type::k_staircase) {
    refuse("only the staircase Skygrid population model is supported");
  }
  auto t_ref = calc_max_tip_time(tree_);
  for (const auto& node : index_order_traversal(tree_)) {
    const auto& n = tree_.at(node);
    if (n.is_tip() && (n.t != t_ref || n.t_min != n.t_max)) { refuse("every sample must have the same, certain date"); }
  }
}

auto Run::global_warp_move() -> void {
  auto u = absl::Uniform(bitgen_, -global_warp_move_window_, +global_warp_move_window_);
  auto accept_draw = absl::Uniform(bitgen_, 0.0, 1.0);
  if (not timing_enabled_) {
    global_warp_move_with(u, accept_draw);
    return;
  }
  auto start = std::chrono::steady_clock::now();
  global_warp_move_with(u, accept_draw);
  timing_.warp_nanos += nanos_since(start);
}

// See run.h.  The staircase curve in the age coordinate a = t_ref - t is piecewise constant: interval k of the model,
// x_{k-1} < t <= x_k, is the age segment [t_ref - x_k, t_ref - x_{k-1}), closed at its young end.
auto Run::global_warp_move_with(double u, double accept_draw) -> Global_warp_move_result {
  if (not std::isfinite(u)) {
    throw std::invalid_argument("The log scale of the intensity-preserving time move must be finite");
  }
  check_global_warp_move_supported();
  if (not tree_.at_root().mutations.empty()) {
    normalize_root();  // mutations above the root have no age; fold them into the reference sequence
    invalidate_derived_quantities();
  }
  validate_derived_quantities();
  auto result = Global_warp_move_result{};
  result.log_scale = u;

  const auto old_target = log_G_ + log_coalescent_prior_ + log_coal_exact_correction_ + log_other_priors_
                          + log_calibration_prior_;
  const auto old_pop_model = pop_model_;
  const auto& skygrid = static_cast<const Skygrid_pop_model&>(*old_pop_model);
  const auto t_ref = calc_max_tip_time(tree_);

  // Age segments [B_j, B_{j+1}) with log N = V_j (the last one unbounded) and F_j = int_0^{B_j} exp(-gamma)
  auto B = std::vector<double>{};
  auto V = std::vector<double>{};
  auto add_segment = [&](double start, double value) {
    start = std::max(start, 0.0);
    if (not B.empty() && start <= B.back()) {
      if (start == B.back()) { V.back() = value; }
      return;
    }
    B.push_back(start);
    V.push_back(value);
  };
  const auto M = skygrid.M();
  add_segment(0.0, skygrid.gamma(M));
  for (auto k = M; k >= 1; --k) { add_segment(t_ref - skygrid.x(k), skygrid.gamma(k)); }
  add_segment(t_ref - skygrid.x(0), skygrid.gamma(0));
  auto F = std::vector<double>(B.size(), 0.0);
  for (auto j = std::size_t{1}; j < B.size(); ++j) { F[j] = F[j - 1] + (B[j] - B[j - 1]) * std::exp(-V[j - 1]); }
  auto segment_of = [](const std::vector<double>& edges, double x) {
    return static_cast<std::size_t>(std::upper_bound(edges.begin(), edges.end(), x) - edges.begin()) - 1;
  };

  auto new_gamma = skygrid.gamma();
  for (auto& value : new_gamma) { value += u; }
  ++global_warp_proposed_;
  if (not skygrid_gammas_are_representable(new_gamma)) {
    result.log_alpha = -std::numeric_limits<double>::infinity();
    return result;
  }

  // New ages; the map is strictly increasing, so the order of the nodes is kept up to rounding, checked below
  const auto s = std::exp(u);
  auto new_t = std::vector<double>(std::ssize(tree_));
  auto valid = std::isfinite(s);
  for (const auto& node : index_order_traversal(tree_)) {
    const auto& n = tree_.at(node);
    if (n.is_tip()) { new_t[node] = n.t; continue; }
    auto h = t_ref - n.t;
    auto j = segment_of(B, h);
    auto y = s * (F[j] + (h - B[j]) * std::exp(-V[j]));
    auto k = segment_of(F, y);
    auto h_new = B[k] + (y - F[k]) * std::exp(V[k]);
    new_t[node] = t_ref - h_new;
    valid = valid && std::isfinite(h_new) && h_new > 0.0;
    result.log_jacobian_ages += u + skygrid.log_N(new_t[node]) - skygrid.log_N(n.t);
    if (k != j) { ++result.num_crossings; }
  }
  valid = valid && (t_ref - new_t[tree_.root])
                       <= (coalescent_prior_.cell_growth() != 1.0
                               ? geometric_cell_age_bound(coal_prior_grid_max_cells_, coal_prior_fixed_t_step_,
                                                          coalescent_prior_.cell_growth())
                               : coal_prior_fixed_t_step_ * static_cast<double>(coal_prior_grid_max_cells_));
  auto T_old = 0.0, T_new = 0.0, sum_log_branch_ratios = 0.0;
  for (const auto& node : index_order_traversal(tree_)) {
    if (not valid) { break; }
    const auto& n = tree_.at(node);
    if (n.parent == k_no_node) { continue; }
    auto old_length = n.t - tree_.at(n.parent).t;
    auto new_length = new_t[node] - new_t[n.parent];
    if (not (old_length > 0.0 && new_length > 0.0 && std::isfinite(new_length))) { valid = false; break; }
    T_old += old_length;
    T_new += new_length;
    if (not n.mutations.empty()) {
      auto ratio = new_length / old_length;
      for (const auto& m : n.mutations) {
        auto t_mut = new_t[node] - (n.t - m.t) * ratio;
        if (not (std::isfinite(t_mut) && t_mut >= new_t[n.parent] && t_mut <= new_t[node])) { valid = false; break; }
      }
      sum_log_branch_ratios += std::ssize(n.mutations) * std::log(ratio);
    }
  }
  if (not valid || not (T_new > 0.0)) {
    result.log_alpha = -std::numeric_limits<double>::infinity();
    return result;
  }
  const auto rho = T_old / T_new;
  result.delta_log_T = std::log(T_new / T_old);
  result.log_jacobian = result.log_jacobian_ages + std::log(rho) + sum_log_branch_ratios;

  auto snapshot = tree_;
  for (const auto& node : index_order_traversal(tree_)) {
    auto& n = tree_.at(node);
    if (n.parent == k_no_node || n.mutations.empty()) { continue; }
    const auto& old_parent = snapshot.at(n.parent);
    const auto& old_node = snapshot.at(node);
    auto ratio = (new_t[node] - new_t[n.parent]) / (old_node.t - old_parent.t);
    for (auto& m : n.mutations) {
      m.t = std::clamp(new_t[node] - (old_node.t - m.t) * ratio, new_t[n.parent], new_t[node]);
    }
  }
  for (const auto& node : index_order_traversal(tree_)) { tree_.at(node).t = new_t[node]; }

  const auto old_mu = mu();
  set_mu(old_mu * rho);
  pop_model_ = std::make_shared<Skygrid_pop_model>(skygrid.x(), std::move(new_gamma), skygrid.type());
  coalescent_prior_.pop_model_changed(pop_model_);
  invalidate_derived_quantities();
  validate_derived_quantities();

  const auto new_target = log_G_ + log_coalescent_prior_ + log_coal_exact_correction_ + log_other_priors_
                          + log_calibration_prior_;
  result.delta_log_target = new_target - old_target;
  result.log_alpha = std::isfinite(new_target)
      ? result.delta_log_target + result.log_jacobian
      : -std::numeric_limits<double>::infinity();

  if (result.log_alpha >= 0.0 || accept_draw < std::exp(result.log_alpha)) {
    result.accepted = true;
    ++global_warp_accepted_;
    global_warp_abs_dlogT_accepted_ += std::abs(result.delta_log_T);
    global_warp_sq_dlogT_accepted_ += result.delta_log_T * result.delta_log_T;
    repartition();
    return result;
  }

  tree_ = std::move(snapshot);
  ++ref_version_;
  set_mu(old_mu);
  pop_model_ = old_pop_model;
  coalescent_prior_.pop_model_changed(pop_model_);
  invalidate_derived_quantities();
  validate_derived_quantities();
  return result;
}

// The ratio form of the joint time-scale move (see run.h and doc/extended/ratio_moves.md).  Ages a = t_ref - t are
// measured back from the latest sample.  Frozen nodes keep their ages: the samples and, with
// `ratio_with_calibrations`, the calibrated inner nodes other than the root, together with everything below them.  For
// every other inner node m_v is the age of the oldest frozen node below it.  The root moves to
// m_R + exp(u) (a_R - m_R); every other moved node keeps r_v = (a_v - m_v) / (a_p - m_v), so that
// a'_v = m_v + lambda_v (a_v - m_v) with lambda_v = (a'_p - m_v) / (a_p - m_v), the factor that also enters the
// Jacobian.  When m_v = m_p, lambda_v = lambda_p exactly; the factor is then copied rather than recomputed, and the
// Jacobian terms equal to u are counted and multiplied once, so that with one sampling date (every m_v = 0) the
// arithmetic is that of `global_scale_move_with` and the two moves agree bit for bit.
auto Run::ratio_root_move_with(double u, double accept_draw) -> Global_scale_move_result {
  if (not std::isfinite(u)) {
    throw std::invalid_argument("The log scale of the ratio time-scale move must be finite");
  }
  check_global_scale_move_supported();
  if (not tree_.at_root().mutations.empty()) {
    normalize_root();  // mutations above the root have no age; fold them into the reference sequence
    invalidate_derived_quantities();
  }
  validate_derived_quantities();
  auto result = Global_scale_move_result{};
  result.log_scale = u;

  const auto old_log_G = log_G_;
  const auto old_log_coal = log_coalescent_prior_ + log_coal_exact_correction_;
  const auto old_log_other = log_other_priors_;
  const auto old_log_calib = log_calibration_prior_;
  const auto old_target = old_log_G + old_log_coal + old_log_other + old_log_calib;

  const auto old_pop_model = pop_model_;
  const Pop_model& raw_pop_model = *old_pop_model;
  const auto is_exp = typeid(raw_pop_model) == typeid(Exp_pop_model);
  const auto scale_mu = mu_move_enabled_;
  const auto scale_n0 = is_exp && final_pop_size_move_enabled_;
  const auto scale_g = is_exp && pop_growth_rate_move_enabled_;

  const auto s = std::exp(u);
  const auto t_ref = calc_max_tip_time(tree_);
  const auto root = tree_.root;

  auto new_g = 0.0;
  if (is_exp) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(raw_pop_model);
    new_g = scale_g ? exp_pop_model.growth_rate() / s : exp_pop_model.growth_rate();
  }
  auto new_gamma = std::vector<double>{};
  if (not is_exp) {
    new_gamma = static_cast<const Skygrid_pop_model&>(raw_pop_model).gamma();
    for (auto& value : new_gamma) { value += u; }
  }
  ++global_scale_proposed_;
  if ((scale_g && (new_g < pop_g_min_ || new_g > pop_g_max_))
      || (not is_exp && not skygrid_gammas_are_representable(new_gamma))) {
    result.log_alpha = -std::numeric_limits<double>::infinity();
    return result;
  }

  // Anchors
  auto frozen = Node_vector<bool>(tree_.size(), false);
  for (const auto& node : index_order_traversal(tree_)) { frozen[node] = tree_.at(node).is_tip(); }
  if (global_scale_anchors_ == Global_scale_anchors::ratio_with_calibrations) {
    for (auto node : calibration_nodes_) {
      if (node != k_no_node && node != root) { frozen[node] = true; }
    }
  }
  auto age = Node_vector<double>(tree_.size(), 0.0);
  for (const auto& node : index_order_traversal(tree_)) { age[node] = t_ref - tree_.at(node).t; }
  auto anchor = Node_vector<double>(tree_.size(), 0.0);
  for (const auto& node : post_order_traversal(tree_)) {
    if (tree_.at(node).is_tip()) { continue; }
    auto m = -std::numeric_limits<double>::infinity();
    for (auto child : tree_.at(node).children) { m = std::max(m, frozen[child] ? age[child] : anchor[child]); }
    anchor[node] = m;
  }

  // New ages of the moved nodes, in pre-order
  auto moved = Node_vector<bool>(tree_.size(), false);
  auto new_age = age;
  auto lambda = Node_vector<double>(tree_.size(), 1.0);
  auto log_lambda = Node_vector<double>(tree_.size(), 0.0);
  auto lambda_is_s = Node_vector<bool>(tree_.size(), false);
  auto count_u = int64_t{0};     // Jacobian terms equal to u
  auto other_jacobian = 0.0;     // the rest
  auto valid = std::isfinite(s) && s > 0.0;
  for (const auto& node : pre_order_traversal(tree_)) {
    if (not valid) { break; }
    if (frozen[node] || tree_.at(node).is_tip()) { continue; }
    auto m = anchor[node];
    if (node == root) {
      moved[node] = true;
      lambda[node] = s;
      log_lambda[node] = u;
      lambda_is_s[node] = true;
      ++count_u;
    } else {
      auto p = tree_.at(node).parent;
      if (not moved[p]) { continue; }
      moved[node] = true;
      if (m == anchor[p]) {
        lambda[node] = lambda[p];
        log_lambda[node] = log_lambda[p];
        lambda_is_s[node] = lambda_is_s[p];
      } else {
        lambda[node] = (new_age[p] - m) / (age[p] - m);
        log_lambda[node] = std::log(lambda[node]);
      }
      if (lambda_is_s[node]) { ++count_u; } else { other_jacobian += log_lambda[node]; }
    }
    if (not (age[node] - m > 0.0)) { valid = false; break; }
    new_age[node] = m + lambda[node] * (age[node] - m);
  }
  // The new root must fit the pinned grid, as for `global_scale_move_with`
  valid = valid && new_age[root]
      <= (coalescent_prior_.cell_growth() != 1.0
          ? geometric_cell_age_bound(coal_prior_grid_max_cells_, coal_prior_fixed_t_step_,
                                     coalescent_prior_.cell_growth())
          : coal_prior_fixed_t_step_ * static_cast<double>(coal_prior_grid_max_cells_));

  // Branches below moved nodes: order, and the mutations' relative positions
  for (const auto& node : index_order_traversal(tree_)) {
    if (not valid) { break; }
    const auto& n = tree_.at(node);
    if (n.parent == k_no_node || not moved[n.parent]) { continue; }
    auto p = n.parent;
    // In time coordinates, as in `global_scale_move_with`
    auto t_parent = t_ref - new_age[p];
    auto t_child = moved[node] ? t_ref - new_age[node] : n.t;
    if (not (std::isfinite(t_parent) && std::isfinite(t_child) && t_parent < t_child)) {
      valid = false;
      break;
    }
    if (n.mutations.empty()) { continue; }
    auto same_scale = moved[node] ? anchor[node] == anchor[p] : age[node] == anchor[p];
    auto num_muts = std::ssize(n.mutations);
    if (same_scale) {
      if (lambda_is_s[p]) { count_u += num_muts; } else { other_jacobian += num_muts * log_lambda[p]; }
      for (const auto& m : n.mutations) {
        auto t_mut = t_ref - (anchor[p] + lambda[p] * ((t_ref - m.t) - anchor[p]));
        if (not (std::isfinite(t_mut) && t_mut >= t_parent && t_mut <= t_child)) { valid = false; break; }
      }
    } else {
      auto old_length = age[p] - age[node];
      if (not (old_length > 0.0)) { valid = false; break; }
      other_jacobian += num_muts * std::log((new_age[p] - new_age[node]) / old_length);
    }
  }
  if (not valid) {
    result.log_alpha = -std::numeric_limits<double>::infinity();
    return result;
  }

  const auto powers = (scale_n0 ? 1 : 0) - (scale_mu ? 1 : 0) - (scale_g ? 1 : 0);
  result.log_jacobian = static_cast<double>(count_u + powers) * u + other_jacobian;

  auto snapshot = tree_;
  for (const auto& node : index_order_traversal(tree_)) {
    auto& n = tree_.at(node);
    if (n.parent == k_no_node || not moved[n.parent] || n.mutations.empty()) { continue; }
    auto p = n.parent;
    auto same_scale = moved[node] ? anchor[node] == anchor[p] : age[node] == anchor[p];
    if (same_scale) {
      for (auto& m : n.mutations) { m.t = t_ref - (anchor[p] + lambda[p] * ((t_ref - m.t) - anchor[p])); }
    } else {
      auto t_parent = t_ref - new_age[p];
      auto t_child = t_ref - new_age[node];
      auto ratio = (new_age[p] - new_age[node]) / (age[p] - age[node]);
      for (auto& m : n.mutations) {
        m.t = std::clamp(t_child - ((t_ref - age[node]) - m.t) * ratio, t_parent, t_child);
      }
    }
  }
  for (const auto& node : index_order_traversal(tree_)) {
    if (moved[node]) { tree_.at(node).t = t_ref - new_age[node]; }
  }

  const auto old_mu = mu();
  if (scale_mu) { set_mu(old_mu / s); }
  if (is_exp) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(raw_pop_model);
    pop_model_ = std::make_shared<Exp_pop_model>(
        exp_pop_model.t0(), scale_n0 ? s * exp_pop_model.pop_at_t0() : exp_pop_model.pop_at_t0(), new_g,
        exp_pop_model.min_pop());
  } else {
    const auto& skygrid = static_cast<const Skygrid_pop_model&>(raw_pop_model);
    pop_model_ = std::make_shared<Skygrid_pop_model>(skygrid.x(), std::move(new_gamma), skygrid.type());
  }
  coalescent_prior_.pop_model_changed(pop_model_);
  invalidate_derived_quantities();
  validate_derived_quantities();

  const auto new_log_coal = log_coalescent_prior_ + log_coal_exact_correction_;
  const auto new_target = log_G_ + new_log_coal + log_other_priors_ + log_calibration_prior_;
  result.delta_log_G = log_G_ - old_log_G;
  result.delta_log_coalescent = new_log_coal - old_log_coal;
  result.delta_log_other_priors = log_other_priors_ - old_log_other;
  result.delta_log_calibration = log_calibration_prior_ - old_log_calib;
  result.log_alpha = std::isfinite(new_target)
      ? (new_target - old_target) + result.log_jacobian
      : -std::numeric_limits<double>::infinity();

  if (result.log_alpha >= 0.0 || accept_draw < std::exp(result.log_alpha)) {
    result.accepted = true;
    ++global_scale_accepted_;
    global_scale_abs_u_accepted_ += std::abs(u);
    repartition();
    return result;
  }

  tree_ = std::move(snapshot);
  ++ref_version_;
  set_mu(old_mu);
  pop_model_ = old_pop_model;
  coalescent_prior_.pop_model_changed(pop_model_);
  invalidate_derived_quantities();
  validate_derived_quantities();
  return result;
}

auto Run::set_history_gibbs_weight(double weight) -> void {
  if (not(weight >= 0.0) || not std::isfinite(weight)) {
    throw std::invalid_argument(absl::StrFormat(
        "The weight of the history Gibbs updates must be a finite non-negative number (got %g)", weight));
  }
  // The parts pick this up at the start of the next batch of local moves, exactly as they pick up
  // the other local-move settings; pushing it here would reset the coalescent parts mid-run.
  history_gibbs_weight_ = weight;
}

auto Run::set_history_gibbs_sites_per_move(int count) -> void {
  if (count < 1) {
    throw std::invalid_argument(absl::StrFormat(
        "A history Gibbs update must visit at least one site (got %d)", count));
  }
  history_gibbs_sites_per_move_ = count;
}

auto Run::set_marginal_node_time_weight(double weight) -> void {
  if (not(weight >= 0.0) || not std::isfinite(weight)) {
    throw std::invalid_argument(absl::StrFormat(
        "The weight of the marginal node-time move must be a finite non-negative number (got %g)",
        weight));
  }
  marginal_node_time_weight_ = weight;
}

auto Run::set_local_move_mix(const Local_move_mix& val) -> void {
  for (auto weight : {val.inner_node_displace, val.tip_displace, val.branch_reform, val.subtree_slide, val.spr1}) {
    if (not (std::isfinite(weight) && weight > 0.0)) {
      throw std::invalid_argument("The weights of the local moves should be positive");
    }
  }
  if (not (val.spr1_wide_fraction >= 0.0 && val.spr1_wide_fraction <= 1.0)) {
    throw std::invalid_argument("The fraction of wide SPR moves should be between 0 and 1");
  }
  for (auto f : {val.spr1_narrow_annealing, val.spr1_wide_annealing}) {
    if (not (std::isfinite(f) && f > 0.0 && f <= 1.0)) {
      throw std::invalid_argument("SPR study annealing exponents should be in (0, 1]");
    }
  }
  if (val.spr1_narrow_max_muts < 1) {
    throw std::invalid_argument("The reach of narrow SPR moves should be at least 1 mutation");
  }
  if (val.spr1_wide_max_muts < 1) {
    throw std::invalid_argument("The reach of wide SPR moves should be at least 1 mutation");
  }
  local_move_mix_ = val;
}

auto Run::check_long_range_regraft_supported() const -> void {
  if (num_parts_ != 1 && not threshold_partitioning_) {
    throw std::invalid_argument(
        "The long-range regraft with more than one thread needs threshold partitioning (--v0-threshold-partition)");
  }
  if (not exact_coalescent_correction_) {
    throw std::invalid_argument("The long-range regraft needs the exact coalescent correction");
  }
  if (not topology_moves_enabled_) {
    throw std::invalid_argument("The long-range regraft changes the topology and cannot be used with a fixed topology");
  }
  if (mpox_hack_enabled_) {
    throw std::invalid_argument("The long-range regraft does not support the mpox hack");
  }
  for (const auto& node : index_order_traversal(tree_)) {
    if (tree_.at(node).is_tip() && tree_.at(node).t_min != tree_.at(node).t_max) {
      throw std::invalid_argument(absl::StrFormat(
          "The long-range regraft needs deterministic tip dates, but tip %s has a date range",
          tree_.at(node).name));
    }
  }
  const auto& pop = *pop_model_;
  if (typeid(pop) != typeid(Const_pop_model) && typeid(pop) != typeid(Exp_pop_model) &&
      typeid(pop) != typeid(Skygrid_pop_model)) {
    throw std::invalid_argument("The long-range regraft does not support this population model");
  }
}

auto Run::set_long_range_regraft_settings(const Long_range_regraft_settings& val) -> void {
  if (val.every < 0) {
    throw std::invalid_argument(absl::StrFormat(
        "The long-range regraft interval should be 0 (off) or a positive number of batches (got %d)", val.every));
  }
  if (val.every > 0 && val.count < 1) {
    throw std::invalid_argument(absl::StrFormat(
        "The number of long-range regraft proposals should be at least 1 (got %d)", val.count));
  }
  if (val.auto_tune.warmup_steps < 0 || val.auto_tune.decided < 0 || val.auto_tune.accepted < 0 ||
      val.auto_tune.accepted > val.auto_tune.decided) {
    throw std::invalid_argument("Invalid warm-up tuning state of the long-range regraft");
  }
  if (not (val.full_support >= 0.0 && val.full_support < 1.0)) {
    throw std::invalid_argument(absl::StrFormat(
        "The full-support share of the long-range regraft should be in [0, 1) (got %g)", val.full_support));
  }
  if (not (val.full_temperature > 0.0 && std::isfinite(val.full_temperature))) {
    throw std::invalid_argument(absl::StrFormat(
        "The full-support temperature of the long-range regraft should be positive and finite (got %g)",
        val.full_temperature));
  }
  auto grouped = int64_t{0};
  for (const auto& block : val.grouped_constant_sites) {
    for (auto n : block) {
      if (n < 0) { throw std::invalid_argument("Grouped constant site counts should not be negative"); }
      grouped += n;
    }
  }
  if (grouped > tree_.num_sites()) {
    throw std::invalid_argument(absl::StrFormat(
        "%d grouped constant sites declared for the long-range regraft, but the alignment has only %d sites",
        grouped, tree_.num_sites()));
  }
  if (grouped > 0) {
    // Every run of grouped sites (one block and base) must lie inside one site partition
    const auto& partition_for_site = evo_.partition_for_site;
    auto start = tree_.num_sites() - grouped;
    for (const auto& block : val.grouped_constant_sites) {
      for (auto n : block) {
        for (auto l = start; l < start + n; ++l) {
          if (partition_for_site[l] != partition_for_site[start]) {
            throw std::invalid_argument(absl::StrFormat(
                "Grouped constant sites %d and %d of one block and state belong to different site partitions",
                start, l));
          }
        }
        start += n;
      }
    }
  }
  if (val.every > 0) { check_long_range_regraft_supported(); }
  long_range_regraft_ = val;
  // The stream of a chain started at step 0 depends on the seed alone; a resumed chain gets a stream of its own.
  auto mix = [](uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  };
  auto s = mix(val.seed + 3);
  if (step_ > 0) { s = mix(s ^ static_cast<uint64_t>(step_)); }
  long_range_regraft_bitgen_.seed(s);
  long_range_regraft_ref_mismatches_.reset();
  long_range_regraft_ref_version_ = -1;
  long_range_regraft_tail_stats_.reset();
  long_range_regraft_tail_nu_version_ = -1;
  long_range_regraft_last_step_ = -1;
}

// Proposals are due at a batch boundary whose batch index is a multiple of `every`, once per boundary.
auto Run::long_range_regraft_due() const -> bool {
  return long_range_regraft_.every > 0 && step_ > 0 && step_ == next_global_move_step_ &&
      step_ != long_range_regraft_last_step_ &&
      (step_ / local_moves_per_global_move_) % long_range_regraft_.every == 0;
}

auto Run::fill_long_range_regraft_model(lr::Model& m) -> void {
  derive_evo();
  m = lr::Model{};
  for (const auto& block : long_range_regraft_.grouped_constant_sites) {
    m.tail.push_back({static_cast<std::size_t>(block[0]), static_cast<std::size_t>(block[1]),
                      static_cast<std::size_t>(block[2]), static_cast<std::size_t>(block[3])});
  }
  if (evo_.num_partitions() == 1) {
    const auto& site_model = evo_.partition_evo_model.at(0);
    for (auto a : k_all_real_seq_letters) {
      for (auto b : k_all_real_seq_letters) { m.q[index_of(a)][index_of(b)] = site_model.mu * site_model.q_ab[a][b]; }
    }
  } else {
    // Q_l = mu_l nu_l Q_partition(l), where mu_l already includes the partition's relative rate (`derive_evo`)
    for (const auto& site_model : evo_.partition_evo_model) {
      auto q = lr::Matrix{};
      for (auto a : k_all_real_seq_letters) {
        for (auto b : k_all_real_seq_letters) { q[index_of(a)][index_of(b)] = site_model.mu * site_model.q_ab[a][b]; }
      }
      m.partition_q.push_back(q);
    }
    m.partition_for_site = &evo_.partition_for_site.read();
  }
  if (not evo_nu_l_all_ones()) {
    m.nu = &evo_.nu_l.read();
    if (not long_range_regraft_tail_stats_ || long_range_regraft_tail_nu_version_ != evo_nu_l_version_) {
      long_range_regraft_tail_stats_ =
          std::make_shared<const lr::Tail_stats>(lr::make_tail_stats(tree_.num_sites(), m.tail, evo_.nu_l.read()));
      long_range_regraft_tail_nu_version_ = evo_nu_l_version_;
    }
    m.tail_stats = long_range_regraft_tail_stats_;
  }
  const auto* sky = dynamic_cast<const Skygrid_pop_model*>(pop_model_.get());
  if (sky != nullptr && sky->type() == Skygrid_pop_model::Type::k_staircase) {
    m.knots = sky->x();
    m.gamma = sky->gamma();
  } else {
    m.pop = pop_model_.get();
  }
  m.calibrations = &calibrations_;
  m.anchors = calibration_nodes_;
  if (not long_range_regraft_ref_mismatches_ || long_range_regraft_ref_version_ != ref_version_) {
    if (std::ssize(long_range_regraft_.grouped_constant_sites) == 1
        && reference_tail_ == long_range_regraft_.grouped_constant_sites.front() && use_reference_counts()) {
      // Columns still merges and deduplicates all tree event sites on every proposal.
      long_range_regraft_ref_mismatches_ = std::shared_ptr<const std::vector<int>>{
          reference_counts_, &reference_counts_->mismatches()};
      if (history_profile_ != History_profile::off) { ++long_cost_.lr_reuse; }
    } else {
      auto timed = history_profile_ == History_profile::full;
      auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (history_profile_ != History_profile::off) {
        for (const auto& block : m.tail) {
          for (auto n : block) { long_cost_.lr_scan += n; }
        }
      }
      long_range_regraft_ref_mismatches_ =
          std::make_shared<const std::vector<int>>(lr::tail_ref_mismatches(tree_, m.tail));
      if (timed) { long_cost_.lr_scan_ns += nanos_since(start); }
    }
    long_range_regraft_ref_version_ = ref_version_;
  }
  m.ref_mismatch = long_range_regraft_ref_mismatches_;
  m.verify_every_candidate = false;
}

auto Run::run_long_range_regrafts() -> void {
  check_long_range_regraft_supported();
  auto start = std::chrono::steady_clock::now();
  long_range_regraft_last_step_ = step_;
  ++long_range_regraft_counts_.scheduled;
  validate_derived_quantities();
  // Part of every node in the last partition, to count accepted proposals that cross parts
  auto part_of = tree_partition_.tree_index_to_partition_index();
  for (auto k = 0; k != long_range_regraft_.count; ++k) {
    auto m = lr::Model{};
    auto model_start = std::chrono::steady_clock::now();
    fill_long_range_regraft_model(m);
    long_range_regraft_counts_.model_nanos += nanos_since(model_start);
    ++long_range_regraft_counts_.proposed;
    auto cfg = lr::Config{};
    cfg.full_support = long_range_regraft_.full_support;
    cfg.full_temperature = long_range_regraft_.full_temperature;
    cfg.cross_root = long_range_regraft_.cross_root;
    cfg.move_missing_boundaries = long_range_regraft_.move_missing_boundaries;
    cfg.remap_calibrations = long_range_regraft_.remap_calibrations;
    auto p = lr::propose(tree_, m, cfg, long_range_regraft_bitgen_);
    {
      auto prev = 0.0;
      for (auto i = 0; i != std::ssize(p.stage); ++i) {
        if (p.stage[i] <= 0) { continue; }
        long_range_regraft_counts_.stage_nanos[i] += static_cast<int64_t>(1e9 * (p.stage[i] - prev));
        prev = p.stage[i];
      }
    }
    long_range_regraft_counts_.series_groups += p.series.groups;
    long_range_regraft_counts_.series_fallbacks += p.series.fallback_groups;
    long_range_regraft_counts_.single_columns += p.series.single_columns;
    if (p.stop != lr::k_none) {
      ++long_range_regraft_counts_.stopped;
      ++long_range_regraft_counts_.stops.at(p.stop);
      continue;
    }
    ++long_range_regraft_counts_.decided;
    auto& tune = long_range_regraft_.auto_tune;
    if (tune.active()) { ++tune.decided; }
    if (not lr::accept(p, long_range_regraft_bitgen_)) { continue; }
    ++long_range_regraft_counts_.accepted;
    if (tune.active()) { ++tune.accepted; }
    if (p.X < std::ssize(part_of) && p.S2 < std::ssize(part_of) && part_of[p.X] != part_of[p.S2]) {
      ++long_range_regraft_counts_.cross_part;
    }
    if (p.G == k_no_node) { ++long_range_regraft_counts_.root_removed; }
    if (p.G2 == k_no_node) { ++long_range_regraft_counts_.above_root; }
    if (p.anchored_old > 0 || p.anchored_new > 0) { ++long_range_regraft_counts_.moved_boundaries; }
    if (p.remapped) { ++long_range_regraft_counts_.remapped; }

    // Commit in place.  No random number is drawn here: the next batch starts from a fresh partition of the new
    // tree, drawn from the run's own stream at that point.
    auto check_start = std::chrono::steady_clock::now();
    assert_phylo_tree_integrity(*p.candidate, true);
    long_range_regraft_counts_.check_nanos += nanos_since(check_start);
    auto recompute_start = std::chrono::steady_clock::now();
    if (not ref_cum_Q_l_is_current()) { (void)cur_ref_cum_Q_l(); }
    if (not ref_site_stats_inputs_unchanged()) { (void)cur_ref_site_stats(); }
    CHECK(ref_cum_Q_l_is_current() && ref_site_stats_inputs_unchanged());
    tree_ = std::move(*p.candidate);
    invalidate_derived_quantities_same_reference();
    calibration_nodes_ = std::move(p.anchors);
    force_repartition_ = true;
    validate_derived_quantities();
    long_range_regraft_counts_.recompute_nanos += nanos_since(recompute_start);
  }
  freeze_auto_tune_if_due(long_range_regraft_.auto_tune, long_range_regraft_.count);
  long_range_regraft_counts_.nanos += nanos_since(start);
}

// Boundary moves after a batch of local moves: long-range regrafts and local block updates, in the order of
// `boundary_move_order_`.  Whether each is due depends on the step alone, not on the other.  Nothing happens (and no
// random number is drawn) when neither is due.
auto Run::run_boundary_moves() -> void {
  if (boundary_move_order_ == Boundary_move_order::block_first) {
    if (local_block_due()) { run_local_blocks(); }
    if (long_range_regraft_due()) { run_long_range_regrafts(); }
  } else {
    if (long_range_regraft_due()) { run_long_range_regrafts(); }
    if (local_block_due()) { run_local_blocks(); }
  }
}

// At the end of the first boundary at or after the warm-up at which the move ran: the tuned count, frozen from then on
auto Run::freeze_auto_tune_if_due(Auto_tune& a, int& count) -> void {
  if (not a.active() || step_ < a.warmup_steps) { return; }
  if (a.decided > 0) {
    auto rate = static_cast<double>(a.accepted) / static_cast<double>(a.decided);
    count = std::clamp(static_cast<int>(std::lround(k_auto_tune_scale * rate)), 1, k_auto_tune_max_count);
  }
  a.frozen = true;
}

auto Run::long_range_regraft_stream_state() const -> std::string {
  auto os = std::ostringstream{};
  os << long_range_regraft_bitgen_;
  return os.str();
}

auto Run::set_long_range_regraft_stream_state(const std::string& state) -> void {
  auto is = std::istringstream{state};
  auto gen = std::mt19937_64{};
  is >> gen;
  if (not is) { throw std::invalid_argument("Invalid state of the long-range regraft's random number stream"); }
  long_range_regraft_bitgen_ = gen;
}

auto Run::local_block_stream_states() const -> std::vector<std::string> {
  auto out = std::vector<std::string>{};
  for (const auto* gen : {&local_block_choice_bitgen_, &local_block_accept_bitgen_, &local_block_paths_bitgen_}) {
    auto os = std::ostringstream{};
    os << *gen;
    out.push_back(os.str());
  }
  return out;
}

auto Run::set_local_block_stream_states(const std::vector<std::string>& states) -> void {
  if (std::ssize(states) != 3) {
    throw std::invalid_argument(absl::StrFormat(
        "The local block update has 3 random number streams, not %d", std::ssize(states)));
  }
  auto gens = std::array<std::mt19937_64, 3>{};
  for (auto k = 0; k != 3; ++k) {
    auto is = std::istringstream{states[k]};
    is >> gens[k];
    if (not is) { throw std::invalid_argument("Invalid state of a local block update random number stream"); }
  }
  local_block_choice_bitgen_ = gens[0];
  local_block_accept_bitgen_ = gens[1];
  local_block_paths_bitgen_ = gens[2];
}

auto Run::check_local_block_supported() const -> void {
  if (num_parts_ != 1 && not threshold_partitioning_) {
    throw std::invalid_argument(
        "The local block update with more than one thread needs threshold partitioning (--v0-threshold-partition)");
  }
  if (not exact_coalescent_correction_) {
    throw std::invalid_argument("The local block update needs the exact coalescent correction");
  }
  if (not topology_moves_enabled_) {
    throw std::invalid_argument(
        "The local block update changes the topology and cannot be used with a fixed topology");
  }
  if (mpox_hack_enabled_) {
    throw std::invalid_argument("The local block update does not support the mpox hack");
  }
  const auto& pop = *pop_model_;
  if (typeid(pop) != typeid(Const_pop_model) && typeid(pop) != typeid(Exp_pop_model) &&
      typeid(pop) != typeid(Skygrid_pop_model)) {
    throw std::invalid_argument("The local block update does not support this population model");
  }
}

auto Run::set_local_block_settings(const Local_block_settings& val) -> void {
  if (val.every < 0) {
    throw std::invalid_argument(absl::StrFormat(
        "The local block interval should be 0 (off) or a positive number of batches (got %d)", val.every));
  }
  if (val.every > 0 && val.count < 1) {
    throw std::invalid_argument(absl::StrFormat(
        "The number of local block proposals should be at least 1 (got %d)", val.count));
  }
  if (val.auto_tune.warmup_steps < 0 || val.auto_tune.decided < 0 || val.auto_tune.accepted < 0 ||
      val.auto_tune.accepted > val.auto_tune.decided) {
    throw std::invalid_argument("Invalid warm-up tuning state of the local block update");
  }
  auto grouped = int64_t{0};
  for (const auto& block : val.grouped_constant_sites) {
    for (auto n : block) {
      if (n < 0) { throw std::invalid_argument("Grouped constant site counts should not be negative"); }
      grouped += n;
    }
  }
  if (grouped > tree_.num_sites()) {
    throw std::invalid_argument(absl::StrFormat(
        "%d grouped constant sites declared for the local block update, but the alignment has only %d sites",
        grouped, tree_.num_sites()));
  }
  if (grouped > 0) {
    const auto& partition_for_site = evo_.partition_for_site;
    auto start = tree_.num_sites() - grouped;
    for (const auto& block : val.grouped_constant_sites) {
      for (auto n : block) {
        for (auto l = start; l < start + n; ++l) {
          if (partition_for_site[l] != partition_for_site[start]) {
            throw std::invalid_argument(absl::StrFormat(
                "Grouped constant sites %d and %d of one block and state belong to different site partitions",
                start, l));
          }
        }
        start += n;
      }
    }
  }
  if (val.every > 0) { check_local_block_supported(); }
  local_block_ = val;
  auto mix = [](uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  };
  auto s = mix(val.seed + 11);
  if (step_ > 0) { s = mix(s ^ static_cast<uint64_t>(step_)); }
  local_block_choice_bitgen_.seed(mix(s + 1));
  local_block_accept_bitgen_.seed(mix(s + 2));
  local_block_paths_bitgen_.seed(mix(s + 3));
  local_block_ref_mismatches_.reset();
  local_block_ref_version_ = -1;
  local_block_tail_stats_.reset();
  local_block_tail_nu_version_ = -1;
  local_block_last_step_ = -1;
}

// Proposals are due at a batch boundary whose batch index is a multiple of `every`, once per boundary.
auto Run::local_block_due() const -> bool {
  return local_block_.every > 0 && step_ > 0 && step_ == next_global_move_step_ &&
      step_ != local_block_last_step_ &&
      (step_ / local_moves_per_global_move_) % local_block_.every == 0;
}

auto Run::run_local_blocks() -> void {
  check_local_block_supported();
  auto start = std::chrono::steady_clock::now();
  local_block_last_step_ = step_;
  ++local_block_counts_.scheduled;
  validate_derived_quantities();
  auto streams = lblock::Streams{local_block_choice_bitgen_, local_block_accept_bitgen_, local_block_paths_bitgen_};
  for (auto k = 0; k != local_block_.count; ++k) {
    derive_evo();
    auto m = lblock::Model{};
    for (const auto& block : local_block_.grouped_constant_sites) {
      m.tail.push_back({static_cast<std::size_t>(block[0]), static_cast<std::size_t>(block[1]),
                        static_cast<std::size_t>(block[2]), static_cast<std::size_t>(block[3])});
    }
    // Q_p = mu_p Q_p, where mu_p already includes the partition's relative rate (`derive_evo`)
    for (const auto& site_model : evo_.partition_evo_model) {
      auto q = lr::Matrix{};
      for (auto a : k_all_real_seq_letters) {
        for (auto b : k_all_real_seq_letters) { q[index_of(a)][index_of(b)] = site_model.mu * site_model.q_ab[a][b]; }
      }
      m.q.push_back(q);
    }
    if (evo_.num_partitions() > 1) { m.partition_for_site = &evo_.partition_for_site.read(); }
    m.pop = pop_model_.get();
    if (const auto* sky = dynamic_cast<const Skygrid_pop_model*>(pop_model_.get()); sky != nullptr) {
      m.knots = sky->x();
    }
    m.calibrations = &calibrations_;
    m.anchors = calibration_nodes_;
    if (not local_block_ref_mismatches_ || local_block_ref_version_ != ref_version_) {
      local_block_ref_mismatches_ = std::make_shared<const std::vector<int>>(lr::tail_ref_mismatches(tree_, m.tail));
      local_block_ref_version_ = ref_version_;
    }
    m.ref_mismatch = local_block_ref_mismatches_;
    if (not evo_nu_l_all_ones()) {
      m.nu = &evo_.nu_l.read();
      if (not local_block_tail_stats_ || local_block_tail_nu_version_ != evo_nu_l_version_) {
        local_block_tail_stats_ =
            std::make_shared<const lr::Tail_stats>(lr::make_tail_stats(tree_.num_sites(), m.tail, evo_.nu_l.read()));
        local_block_tail_nu_version_ = evo_nu_l_version_;
      }
      m.tail_stats = local_block_tail_stats_;
    }

    ++local_block_counts_.proposed;
    auto p = lblock::propose(tree_, m, lblock::Config{}, streams);
    ++local_block_counts_.stops.at(p.stop);
    auto& tune = local_block_.auto_tune;
    if (tune.active() && p.stop == lblock::k_none) { ++tune.decided; }
    if (p.stop != lblock::k_none || not p.accepted) { continue; }
    ++local_block_counts_.accepted;
    if (tune.active()) { ++tune.accepted; }
    if (p.r_new != p.r_old) { ++local_block_counts_.resolution_changed; }

    // Commit in place, drawing no random number from the run's own stream (as for the long-range regraft)
    assert_phylo_tree_integrity(*p.candidate, true);
    if (not ref_cum_Q_l_is_current()) { (void)cur_ref_cum_Q_l(); }
    if (not ref_site_stats_inputs_unchanged()) { (void)cur_ref_site_stats(); }
    CHECK(ref_cum_Q_l_is_current() && ref_site_stats_inputs_unchanged());
    tree_ = std::move(*p.candidate);
    invalidate_derived_quantities_same_reference();
    force_repartition_ = true;
    validate_derived_quantities();
  }
  local_block_choice_bitgen_ = streams.choice;
  local_block_accept_bitgen_ = streams.accept;
  local_block_paths_bitgen_ = streams.paths;
  freeze_auto_tune_if_due(local_block_.auto_tune, local_block_.count);
  local_block_counts_.nanos += nanos_since(start);
}

auto Run::set_ratio_move_weight(double weight) -> void {
  if (not(weight >= 0.0) || not std::isfinite(weight)) {
    throw std::invalid_argument(absl::StrFormat(
        "The weight of the local ratio move must be a finite non-negative number (got %g)", weight));
  }
  ratio_move_weight_ = weight;
}

auto Run::set_ratio_move_window(double window) -> void {
  // The window bounds the factor by which one proposal can stretch the root's height above its anchor (e^window),
  // and so the grid the coalescent prior must cover
  if (not(window > 0.0) || not(window <= 3.0)) {
    throw std::invalid_argument(absl::StrFormat(
        "The window of the local ratio move must be in (0, 3] (got %g)", window));
  }
  ratio_move_window_ = window;
}

auto Run::set_marginal_node_time_window(double window) -> void {
  if (not(window > 0.0) || not std::isfinite(window)) {
    throw std::invalid_argument(absl::StrFormat(
        "The window of the marginal node-time move must be a finite positive number (got %g)",
        window));
  }
  // A window at or above this bound lets one proposal change the root's depth by more than
  // `marginal_node_time_max_depth_factor`, where the move's grid guard would reject it.  That
  // rejection is asymmetric -- the reverse move from the rejected state is not rejected -- so such a
  // window would leave the kernel without detailed balance.  Refuse it rather than sample from the
  // wrong distribution.
  if (window >= max_marginal_node_time_window()) {
    throw std::invalid_argument(absl::StrFormat(
        "The window of the marginal node-time move must be smaller than %g, so that one proposal "
        "cannot change the root's depth by more than a factor of %g; a larger window would make the "
        "move's grid guard reject asymmetrically and break detailed balance (got %g)",
        max_marginal_node_time_window(), marginal_node_time_max_depth_factor, window));
  }
  marginal_node_time_window_ = window;
}

auto Run::set_site_history_refreshes_per_global_move(int count) -> void {
  if (count < 0) {
    throw std::invalid_argument(absl::StrFormat(
        "The number of whole-site history refreshes cannot be negative (got %d)", count));
  }
  site_history_refreshes_per_global_move_ = count;
}

auto Run::set_site_history_refresh_weights(Site_refresh_weights weights, double uniform_fraction) -> void {
  if (weights == Site_refresh_weights::uniform) {
    uniform_fraction = 1.0;
  } else if (not (uniform_fraction > 0.0 && uniform_fraction <= 1.0)) {
    throw std::invalid_argument(absl::StrFormat(
        "The uniform fraction of the whole-site history refresh weights must be in (0, 1] (got %g): without a "
        "uniform part the sites that do not vary in the alignment would never be refreshed", uniform_fraction));
  }
  site_history_refresh_weights_ = weights;
  site_history_refresh_uniform_fraction_ = uniform_fraction;
}

// The tips' states are data and never change, so this is computed once from the current tree
auto Run::alignment_variable_sites() const -> const std::vector<Site_index>& {
  if (alignment_variable_sites_known_) { return alignment_variable_sites_; }
  auto L = tree_.num_sites();
  auto cur = std::vector<Real_seq_letter>(tree_.ref_sequence.begin(), tree_.ref_sequence.end());
  for (const auto& m : tree_.at_root().mutations) { cur[m.site] = m.to; }
  auto seen = std::vector<uint8_t>(L, 0);
  // Iterative depth-first walk: (node, entered)
  auto stack = std::vector<std::pair<Node_index, bool>>{{tree_.root, false}};
  while (not stack.empty()) {
    auto [node, entered] = stack.back();
    stack.pop_back();
    const auto& muts = tree_.at(node).mutations;
    if (entered) {
      if (node != tree_.root) { for (auto it = muts.rbegin(); it != muts.rend(); ++it) { cur[it->site] = it->from; } }
      continue;
    }
    if (node != tree_.root) { for (const auto& m : muts) { cur[m.site] = m.to; } }
    if (tree_.at(node).is_tip()) {
      auto missing = reconstruct_missing_sites_at(tree_, node);
      auto l = Site_index{0};
      for (const auto& [start, end] : missing) {
        for (; l < start; ++l) { seen[l] |= uint8_t(1u << static_cast<int>(cur[l])); }
        l = std::max(l, end);
      }
      for (; l < L; ++l) { seen[l] |= uint8_t(1u << static_cast<int>(cur[l])); }
    }
    stack.emplace_back(node, true);
    for (auto C : tree_.at(node).children) { stack.emplace_back(C, false); }
  }
  alignment_variable_sites_.clear();
  for (auto l = Site_index{0}; l != L; ++l) {
    if (std::popcount(static_cast<unsigned>(seen[l])) >= 2) { alignment_variable_sites_.push_back(l); }
  }
  alignment_variable_sites_known_ = true;
  return alignment_variable_sites_;
}

auto Run::draw_site_history_refresh_sites() -> std::vector<Site_index> {
  auto L = tree_.num_sites();
  auto sites = std::vector<Site_index>{};
  sites.reserve(site_history_refreshes_per_global_move_);
  if (site_history_refresh_weights_ == Site_refresh_weights::uniform) {
    for (auto i = 0; i != site_history_refreshes_per_global_move_; ++i) {
      sites.push_back(absl::Uniform<Site_index>(absl::IntervalClosedOpen, bitgen_, 0, L));
    }
    return sites;
  }
  const auto& variable = alignment_variable_sites();
  for (auto i = 0; i != site_history_refreshes_per_global_move_; ++i) {
    auto uniform = variable.empty() || absl::Uniform(bitgen_, 0.0, 1.0) < site_history_refresh_uniform_fraction_;
    if (uniform) {
      sites.push_back(absl::Uniform<Site_index>(absl::IntervalClosedOpen, bitgen_, 0, L));
    } else {
      sites.push_back(variable[absl::Uniform<size_t>(absl::IntervalClosedOpen, bitgen_, 0, variable.size())]);
    }
  }
  return sites;
}

// C3.  Redraws the whole history of a few sites over the whole tree: Felsenstein pruning for the one
// site, then the root state from the root prior times the root partial likelihood, then every
// internal state from the root down, then an exact conditional bridge on every branch.  Each refresh
// is a Gibbs step on the history of one site, and the sites are chosen with weights that do not depend on the state.
auto Run::site_history_refresh_moves() -> void {
  if (site_history_refreshes_per_global_move_ <= 0) { return; }
  auto L = tree_.num_sites();
  if (L == 0) { return; }

  auto count = [this](int old_events, int new_events, int states_changed) {
    ++history_gibbs_stats_.site_refreshes;
    history_gibbs_stats_.events_removed += old_events;
    history_gibbs_stats_.events_created += new_events;
    history_gibbs_stats_.node_states_changed += states_changed;
  };

  if (not site_history_refresh_parallel_) {
    auto sampler = Site_history_sampler{evo_};
    if (site_history_refresh_weights_ == Site_refresh_weights::uniform) {
      // The original interleaving of site draws and refreshes on one stream
      for (auto i = 0; i != site_history_refreshes_per_global_move_; ++i) {
        auto l = absl::Uniform<Site_index>(absl::IntervalClosedOpen, bitgen_, 0, L);
        auto result = gibbs_refresh_site_history(tree_, l, sampler, bitgen_, rho_);
        count(result.num_old_events, result.num_new_events, result.num_states_changed);
      }
    } else {
      for (auto l : draw_site_history_refresh_sites()) {
        auto result = gibbs_refresh_site_history(tree_, l, sampler, bitgen_, rho_);
        count(result.num_old_events, result.num_new_events, result.num_states_changed);
      }
    }
  } else {
    // A refresh of a set of distinct sites, chosen independently of the state, is a Gibbs step on their joint
    // history; the sites' conditionals are independent, so they are drawn concurrently and written back together.
    auto sites = draw_site_history_refresh_sites();
    std::ranges::sort(sites);
    auto unique_end = std::ranges::unique(sites);
    sites.erase(unique_end.begin(), unique_end.end());
    auto plans = std::vector<Site_refresh_plan>(sites.size());
    auto num_chunks = std::min<int64_t>(std::ssize(sites), std::max(1, thread_pool_->size()));
    auto step = static_cast<uint64_t>(step_);
    auto plan_chunk = [&](int /*thread_id*/, int64_t chunk) {
      auto sampler = Site_history_sampler{evo_};
      for (auto i = chunk; i < std::ssize(sites); i += num_chunks) {
        auto l = sites[i];
        // One stream per (seed, step, site): the draws do not depend on the thread or on the other sites
        auto seq = std::seed_seq{prng_seed_, static_cast<uint32_t>(step), static_cast<uint32_t>(step >> 32),
                                 static_cast<uint32_t>(l), 0x43335245u};
        auto gen = std::mt19937{seq};
        plans[i] = plan_site_history_refresh(tree_, l, sampler, gen, rho_);
      }
    };
    auto futures = std::vector<std::future<void>>{};
    for (auto c = int64_t{1}; c < num_chunks; ++c) { futures.push_back(thread_pool_->push(plan_chunk, c)); }
    if (num_chunks > 0) { plan_chunk(0, 0); }
    for (auto& f : futures) { f.get(); }
    apply_site_history_refreshes(tree_, plans);
    for (const auto& plan : plans) {
      count(plan.counts.num_old_events, plan.counts.num_new_events, plan.counts.num_states_changed);
    }
  }

  // The tree changed outside the parts, so the parts and every derived quantity are stale.
  invalidate_derived_quantities();
  repartition();
}

auto Run::set_site_partition(Site_partition_config config) -> void {
  if (mpox_hack_enabled_) {
    throw std::invalid_argument(
        "Site partitions cannot be combined with the mpox hack, which assigns its own two partitions from "
        "the sequence context of every site");
  }
  auto partition = resolve_site_partition(config, tree_.num_sites() - config.total_constant_sites(),
                                          observed_sites_of_tree(tree_));
  site_partition_config_ = std::move(config);
  site_partition_ = std::move(partition);
  site_partition_rates_.assign(site_partition_.num_partitions(), 1.0);
  evo_.partition_for_site = site_partition_.partition_for_site;
  ++site_layout_version_;
  evo_.partition_evo_model =
      Partition_vector<Site_evo_model>(site_partition_.num_partitions(), Site_evo_model{});
  invalidate_derived_quantities();
  validate_derived_quantities();  // the new partitions must be in `evo_` before anything reads it
}

auto Run::set_site_partition_rates(std::vector<double> rates) -> void {
  site_partition_rates_ = normalize_site_partition_rates(site_partition_, std::move(rates));
  invalidate_derived_quantities();
  validate_derived_quantities();
}

auto Run::set_site_partition_rate_prior_concentration(double concentration) -> void {
  if (not (std::isfinite(concentration) && concentration > 0.0)) {
    throw std::invalid_argument("The Dirichlet concentration of the site-partition rates must be finite "
                                "and positive");
  }
  site_partition_rate_prior_concentration_ = concentration;
  invalidate_derived_quantities();
}

auto Run::calc_cur_num_muts_per_partition() const -> std::vector<int> {
  auto result = std::vector<int>(evo_.num_partitions(), 0);
  for (const auto& node : index_order_traversal(tree_)) {
    if (node == tree_.root) { continue; }  // "mutations" above the root are deltas from the reference
    for (const auto& m : tree_.at(node).mutations) { ++result[evo_.partition_for_site[m.site]]; }
  }
  return result;
}

// One delta-exchange proposal on the length-weighted rate shares x_p = L_p r_p / sum_j L_j: x_p -> x_p + d,
// x_q -> x_q - d.  The shares live on the simplex, so the move has the P-1 free dimensions of the model and
// needs no Jacobian: it is a translation inside the simplex, and the proposal is symmetric because the pair
// and the sign are drawn uniformly.  Only the rates of p and q change --- the normalization is built into
// the parameterization rather than applied after the fact.
auto Run::site_partition_rate_move_with(
    Partition_index p, Partition_index q, double delta_x, double accept_draw)
    -> Site_partition_rate_move_result {
  validate_derived_quantities();
  auto num_muts_per_partition = calc_cur_num_muts_per_partition();

  auto result = Site_partition_rate_move_result{};
  result.p = p;
  result.q = q;
  result.delta_x = delta_x;
  result.log_alpha = -std::numeric_limits<double>::infinity();
  ++site_partition_rate_moves_proposed_;

  auto P = site_partition_.num_partitions();
  CHECK_GE(p, 0); CHECK_LT(p, P);
  CHECK_GE(q, 0); CHECK_LT(q, P);
  CHECK_NE(p, q);

  auto total_weight = static_cast<double>(site_partition_.total_observed_sites());
  auto weight = [&](Partition_index beta) {
    return static_cast<double>(site_partition_.num_observed_sites[beta]);
  };
  auto x_of = [&](Partition_index beta) {
    return weight(beta) * site_partition_rates_[beta] / total_weight;
  };

  auto old_x_p = x_of(p);
  auto old_x_q = x_of(q);
  auto new_x_p = old_x_p + delta_x;
  auto new_x_q = old_x_q - delta_x;
  if (not (new_x_p > 0.0 && new_x_p < 1.0 && new_x_q > 0.0 && new_x_q < 1.0)) { return result; }

  auto new_r_p = new_x_p * total_weight / weight(p);
  auto new_r_q = new_x_q * total_weight / weight(q);

  // log_G depends on the rate of partition beta through
  //   -mu r_beta * sum_a q_a Ttwiddle^beta_a + M_beta log(mu r_beta).
  auto mu = subst_model_.mu;
  auto exposure = [&](Partition_index beta) {
    auto total = 0.0;
    for (auto a : k_all_real_seq_letters) {
      total += evo_.partition_evo_model[beta].q_a(a) * Ttwiddle_beta_a_[beta][a];
    }
    return total;
  };
  auto delta_log_G = 0.0;
  for (auto [beta, old_r, new_r] : {std::tuple{p, site_partition_rates_[p], new_r_p},
                                    std::tuple{q, site_partition_rates_[q], new_r_q}}) {
    delta_log_G += -mu * (new_r - old_r) * exposure(beta)
        + num_muts_per_partition[beta] * std::log(new_r / old_r);
  }
  auto c = site_partition_rate_prior_concentration_;
  auto delta_log_other_priors = (c - 1.0) * (std::log(new_x_p / old_x_p) + std::log(new_x_q / old_x_q));

  result.delta_log_G = delta_log_G;
  result.delta_log_other_priors = delta_log_other_priors;
  result.log_alpha = delta_log_G + delta_log_other_priors;
  if (not std::isfinite(result.log_alpha)) { return result; }

  if (result.log_alpha >= 0.0 || accept_draw < std::exp(result.log_alpha)) {
    result.accepted = true;
    ++site_partition_rate_moves_accepted_;
    site_partition_rates_[p] = new_r_p;
    site_partition_rates_[q] = new_r_q;
    for (auto beta : {p, q}) {
      evo_.partition_evo_model[beta].mu = mu * site_partition_rates_[beta];
    }
    log_G_ += delta_log_G;
    log_other_priors_ += delta_log_other_priors;
  }
  return result;
}

auto Run::site_partition_rate_move() -> Site_partition_rate_move_result {
  auto P = site_partition_.num_partitions();
  CHECK_GE(P, 2);
  auto p = absl::Uniform(absl::IntervalClosedOpen, bitgen_, 0, P);
  auto q = p;
  while (q == p) { q = absl::Uniform(absl::IntervalClosedOpen, bitgen_, 0, P); }
  // A ladder of fixed step sizes, chosen uniformly: the shares of very unequal partitions differ by orders
  // of magnitude, and a single step size would be either always rejected or never moving.  The ladder does
  // not depend on the state, so the proposal stays symmetric.
  static constexpr double k_steps[] = {0.3, 0.1, 0.03, 0.01, 0.003, 0.001};
  auto step = k_steps[absl::Uniform(absl::IntervalClosedOpen, bitgen_, 0,
                                    static_cast<int>(std::size(k_steps)))];
  auto delta_x = absl::Uniform(bitgen_, 0.0, step);
  auto accept_draw = absl::Uniform(bitgen_, 0.0, 1.0);
  return site_partition_rate_move_with(p, q, delta_x, accept_draw);
}

auto Run::site_partition_rate_moves() -> void {
  if (site_partition_.num_partitions() < 2) { return; }
  for (auto i = 0; i != 10; ++i) {
    site_partition_rate_move();
    check_derived_quantities();
  }
}

auto Run::mu_move() -> void {
  // We use a Gamma(mu_prior_alpha_, mu_prior_beta_) prior for mu.
  // The defaults alpha=1, beta=0 give the uniform prior used in LeMieux et al (2021).
  // For concreteness, we assume the mutation rates across all partitions are linked,
  // though the infrastructure is already here to allow for unlinked rates.
  //
  // We can Gibbs sample a new value of mu using a Gamma with
  // shape = M + mu_prior_alpha_ and rate = Ttwiddle + mu_prior_beta_,
  // where M = num_muts() and Ttwiddle = sum_{beta,a} q^[beta]_a * Ttwiddle^beta_a

  CHECK_GE(evo_.num_partitions(), 1);
  CHECK_EQ(evo_.num_partitions(), std::ssize(site_partition_rates_));
  for (auto beta = 0; beta != evo_.num_partitions(); ++beta) {
    CHECK_EQ(evo_.partition_evo_model[beta].mu, subst_model_.mu * site_partition_rates_[beta])
        << "The rate of a site partition must be mu times its relative rate";
  }

  // With the rate of partition beta equal to mu * r_beta, log_G depends on mu through
  //   -mu * sum_beta r_beta * sum_a q_a Ttwiddle^beta_a + M log(mu),
  // so mu is still Gibbs sampled, with the relative rates weighting the exposure.
  auto Ttwiddle = 0.0;
  for (auto beta = 0; beta != evo_.num_partitions(); ++beta) {
    const auto& evo_beta = evo_.partition_evo_model[beta];
    auto Ttwiddle_beta = 0.0;
    for (auto a : k_all_real_seq_letters) {
      Ttwiddle_beta += evo_beta.q_a(a) * Ttwiddle_beta_a_[beta][a];
    }
    Ttwiddle += site_partition_rates_[beta] * Ttwiddle_beta;
  }

  // WARNING: C++ calls "beta" the *scale* of the distribution, i.e., the reciprocal of the rate
  auto mu_dist = std::gamma_distribution<double>{
      num_muts_ + mu_prior_alpha_,
      1.0 / (Ttwiddle + mu_prior_beta_)};

  auto old_mu = subst_model_.mu;
  auto new_mu = mu_dist(bitgen_);
  subst_model_.mu = new_mu;
  for (auto beta = 0; beta != evo_.num_partitions(); ++beta) {
    evo_.partition_evo_model[beta] = subst_model_.derive_site_evo_model();
    evo_.partition_evo_model[beta].mu = new_mu * site_partition_rates_[beta];
  }
  log_G_ += -(new_mu - old_mu) * Ttwiddle + num_muts_ * std::log(new_mu / old_mu);
  log_other_priors_ += (mu_prior_alpha_ - 1) * std::log(new_mu / old_mu)
                       - mu_prior_beta_ * (new_mu - old_mu);
}

auto Run::mpox_hack_moves() -> void {
  // We use a Gamma(mu_prior_alpha_, mu_prior_beta_) prior for mu and a uniform prior for mu*.
  // The dependence of the posterior on mu and mu* conditional on everything else being fixed is thus:
  //
  // P ~ mu^{alpha-1} exp{-beta mu}
  //     * exp{-mu Ttwiddle + 2 mu* TTwiddle*} * (mu / 3)^(M-M*) * (mu / 3 + 2 mu*)^M*,
  //
  // where
  // - alpha = mu_prior_alpha_          // Shape parameter of Gamma prior on mu
  // - beta = mu_prior_beta_            // Rate parameter of Gamma prior on mu
  // - M^beta_ab = num_muts_beta_ab(),  // Number of a->b mutations in partition beta
  // - M = sum_{beta,a,b} M^beta_ab     // Total number of mutations
  // - M* = M^1_CT + M^1_GA             // APOBEC-like mutations in sites with APOBEC context
  // - Ttwiddle^beta_a = sum_{l in beta} nu^(l) T^(l)_a
  //                                    // Site-rate adjusted time spent by sites in partition beta in state a
  // - Ttwiddle = sum_{beta,a} Ttwiddle^beta_a  // Site-rate adjusted total branch length over all (N-pruned) site trees
  // - TTwiddle* = TTwiddle^1_C + Ttwiddle^1_G  // Site-rate adjusted time spent by APOBEC-context sites in C/G states
  //
  // Change variables to mu = mu and rho = mu* / mu.  The Jacobian |d(mu,rho)/d(mu,mu*)| is 1/mu, so
  //
  //  P(mu,rho) ~ e^{-(beta + Ttwiddle + 2 rho TTwiddle*) mu}
  //              * (mu / 3)^{M+alpha-1-1} * (1 + 6 rho)^M*.  // second -1 from Jacobian
  //
  //  It follows that
  //
  //         mu|rho ~ Gamma[M + alpha - 1, beta + Ttwiddle + 2 rho Ttwiddle*], and
  // (1 + 6 rho)|mu ~ Gamma[M* + 1, (mu / 3) * Ttwiddle*]  (subject to rho >= 0)
  //
  // Hence, we can Gibbs sample both mu and rho.

  // TODO: Always calculate this instead of M_ab
  auto M_beta_ab = calc_num_muts_beta_ab(tree_, evo_);
  auto M_ab = Seq_matrix<int>{0};
  for (auto beta = Partition_index{0}; beta != evo_.num_partitions(); ++beta) {
    for (auto a : k_all_real_seq_letters) {
      for (auto b : k_all_real_seq_letters) {
        M_ab[a][b] += M_beta_ab[beta][a][b];
      }
    }
  }
  auto M = num_muts_;  // == sum_{a,b} M_ab
  auto M_star =
      M_beta_ab[1][Real_seq_letter::C][Real_seq_letter::T] +
      M_beta_ab[1][Real_seq_letter::G][Real_seq_letter::A];

  static auto next_step_output = int64_t{-1};
  if (step_ >= next_step_output) {
    next_step_output = step_ + 1'000'000;
    
    std::cerr << "Mutations by type: \n";
    std::cerr << absl::StreamFormat(
        "- C>T = %d (of which %d = %g%% in APOBEC context)\n",
        M_ab[Real_seq_letter::C][Real_seq_letter::T],
        M_beta_ab[1][Real_seq_letter::C][Real_seq_letter::T],
        M_beta_ab[1][Real_seq_letter::C][Real_seq_letter::T] /
        double(M_ab[Real_seq_letter::C][Real_seq_letter::T]) * 100.0);
    std::cerr << absl::StreamFormat(
        "- G>A = %d (of which %d = %g%% in APOBEC context)\n",
        M_ab[Real_seq_letter::G][Real_seq_letter::A],
        M_beta_ab[1][Real_seq_letter::G][Real_seq_letter::A],
        M_beta_ab[1][Real_seq_letter::G][Real_seq_letter::A] /
        double(M_ab[Real_seq_letter::G][Real_seq_letter::A]) * 100.0);
    std::cerr << absl::StreamFormat("- A>C = %d\n", M_ab[Real_seq_letter::A][Real_seq_letter::C]);
    std::cerr << absl::StreamFormat("- A>G = %d\n", M_ab[Real_seq_letter::A][Real_seq_letter::G]);
    std::cerr << absl::StreamFormat("- A>T = %d\n", M_ab[Real_seq_letter::A][Real_seq_letter::T]);
    std::cerr << absl::StreamFormat("- C>A = %d\n", M_ab[Real_seq_letter::C][Real_seq_letter::A]);
    std::cerr << absl::StreamFormat("- C>G = %d\n", M_ab[Real_seq_letter::C][Real_seq_letter::G]);
    std::cerr << absl::StreamFormat("- G>C = %d\n", M_ab[Real_seq_letter::G][Real_seq_letter::C]);
    std::cerr << absl::StreamFormat("- G>T = %d\n", M_ab[Real_seq_letter::G][Real_seq_letter::T]);
    std::cerr << absl::StreamFormat("- T>A = %d\n", M_ab[Real_seq_letter::T][Real_seq_letter::A]);
    std::cerr << absl::StreamFormat("- T>C = %d\n", M_ab[Real_seq_letter::T][Real_seq_letter::C]);
    std::cerr << absl::StreamFormat("- T>G = %d\n", M_ab[Real_seq_letter::T][Real_seq_letter::G]);
  }
  
  auto Ttwiddle = 0.0;
  for (auto beta = Partition_index{0}; beta != evo_.num_partitions(); ++beta) {
    for (auto a : k_all_real_seq_letters) {
      Ttwiddle += Ttwiddle_beta_a_[beta][a];
    }
  }
  auto Ttwiddle_star =
      Ttwiddle_beta_a_[1][Real_seq_letter::C] +
      Ttwiddle_beta_a_[1][Real_seq_letter::G];

  // Do the above for 10 rounds to pseudo-Gibbs sample the tuple (mu, rho)
  for (auto i = 0; i != 10; ++i) {
    // WARNING: C++ calls "beta" the *scale* of the distribution, i.e., the reciprocal of the rate
    
    auto rho = mpox_mu_star_ / mpox_mu_;
    auto Ttwiddle_eff = Ttwiddle + 2 * rho * Ttwiddle_star;

    // mu
    if (mu_move_enabled_) {
      auto mu_dist = std::gamma_distribution<double>{
          M + mu_prior_alpha_ - 1.0,
          1.0 / (Ttwiddle_eff + mu_prior_beta_)};

      auto old_mu = mpox_mu_;
      auto new_mu = mu_dist(bitgen_);
      mpox_mu_ = new_mu;

      log_G_ += -(new_mu - old_mu) * Ttwiddle_eff + num_muts_ * std::log(new_mu / old_mu);
      log_other_priors_ += (mu_prior_alpha_ - 1) * std::log(new_mu / old_mu)
                           - mu_prior_beta_ * (new_mu - old_mu);
    }
      
    // rho
    if (Ttwiddle_star > 0.0) {
      // Use inverse transform sampling on k := 1 + 6 rho:
      //
      // p(k) ~ e^{-(mu Ttwiddle*/3) k} * k^M*, k >= 1
      // This is Gamma(M_star+1, mpox_mu_*Ttwiddle_star/3) truncated to [1, inf).
      auto k = safe_sample_truncated_gamma(
          M_star + 1, mpox_mu_*Ttwiddle_star/3, 1.0, std::numeric_limits<double>::infinity(),
          bitgen_);
      
      auto old_rho = rho;
      auto new_rho = (k - 1) / 6.0;
      mpox_mu_star_ = mpox_mu_ * new_rho;
      
      log_G_ += -2 * mpox_mu_ * (new_rho - old_rho) * Ttwiddle_star
          + M_star * std::log((1 + 6*new_rho) / (1 + 6*old_rho));
      log_other_priors_ += 0.0;
    }
  }

  // Update transition rate matrices
  derive_evo();
}

auto Run::set_subst_model(Subst_model model) -> void {
  model.mu = subst_model_.mu;
  model.validate();
  subst_model_ = std::move(model);
  invalidate_model();
}

auto Run::hky_kappa() const -> double {
  CHECK(is_hky()) << "kappa is the transition rate of the HKY85 grouping 010010; the model is "
                  << subst_model_.grouping.code();
  return subst_model_.class_rate[subst_model_.grouping.class_of(1)];  // the class of A-G
}

auto Run::set_hky_kappa(double hky_kappa) -> void {
  CHECK(is_hky()) << "kappa is the transition rate of the HKY85 grouping 010010; the model is "
                  << subst_model_.grouping.code();
  subst_model_.class_rate[subst_model_.grouping.class_of(1)] = hky_kappa;
  invalidate_derived_quantities();
}

auto Run::set_subst_exchangeability_prior(
    double log_mean_transition, double log_mean_other, double sd) -> void {
  if (not (sd > 0.0) || not std::isfinite(sd)) {
    throw std::invalid_argument(absl::StrFormat(
        "The standard deviation of the log of the exchangeability prior is %g; it must be a finite "
        "positive number", sd));
  }
  if (not std::isfinite(log_mean_transition) || not std::isfinite(log_mean_other)) {
    throw std::invalid_argument("The mean of the log of the exchangeability prior must be finite");
  }
  subst_exchangeability_prior_log_mean_transition_ = log_mean_transition;
  subst_exchangeability_prior_log_mean_other_ = log_mean_other;
  subst_exchangeability_prior_sd_ = sd;
  invalidate_derived_quantities();
}

auto Run::subst_exchangeability_prior_log_mean_of(int k) const -> double {
  // A class of transitions only (A-G and C-T are exchangeabilities 1 and 4) carries the prior that
  // HKY85's kappa has always had; every other class is centered on the rate of G-T.
  auto all_transitions = true;
  for (auto index : subst_model_.grouping.members_of(k)) {
    if (index != 1 && index != 4) { all_transitions = false; }
  }
  return all_transitions ? subst_exchangeability_prior_log_mean_transition_
                         : subst_exchangeability_prior_log_mean_other_;
}

auto Run::subst_frequencies_move() -> void {
  // Adapting priors & moves from Gire et al 2014 BEAST file
  // - frequencies have a uniform prior
  // - frequencies moved by "delta-exchange", i.e., pick two frequencies, add d to one and -d to the other,
  //   where d is uniformly picked in [0, 0.01] (rejecting proposals of frequencies outside [0,1]).
  //
  // The delta exchange is a translation inside the simplex, so the proposal is symmetric and needs
  // neither a Hastings term nor a Jacobian.  Every site partition shares the frequencies, which is
  // why the mutation-type counts `num_muts_ab_` summed over the partitions are the right statistic.
  if (subst_model_.frequency_mode != Frequency_mode::estimated) { return; }
  validate_derived_quantities();

  // Make a frequency delta exchange
  auto freq_delta = 0.01;
  auto d = absl::Uniform(bitgen_, 0, freq_delta);
  auto ia = absl::Uniform(absl::IntervalClosedOpen, bitgen_, 0, std::ssize(k_all_real_seq_letters));
  auto ib = ia;
  while (ib == ia) {
    ib = absl::Uniform(absl::IntervalClosedOpen, bitgen_, 0, std::ssize(k_all_real_seq_letters));
  }
  auto move_a = *(k_all_real_seq_letters.begin() + ia);
  auto move_b = *(k_all_real_seq_letters.begin() + ib);

  auto old_model = subst_model_;
  auto new_model = old_model;
  new_model.pi_a[move_a] += d;
  if (new_model.pi_a[move_a] <= 0.0 || new_model.pi_a[move_a] >= 1.0) { return; }
  new_model.pi_a[move_b] -= d;
  if (new_model.pi_a[move_b] <= 0.0 || new_model.pi_a[move_b] >= 1.0) { return; }

  auto old_site_evo = old_model.derive_site_evo_model();  // == evo_.partition_evo_model[0];
  auto new_site_evo = new_model.derive_site_evo_model();

  auto delta_log_G = calc_delta_log_G_of_subst_model(old_site_evo, new_site_evo);
  if (not std::isfinite(delta_log_G)) { return; }

  auto log_p_acc = delta_log_G;
  if (log_p_acc > 0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_p_acc)) {
    // Accept
    apply_subst_model(std::move(new_model), new_site_evo);
    log_G_ += delta_log_G;
    log_other_priors_ += 0.0;
  } else {
    // Reject
  }
}

auto Run::subst_exchangeability_move(int free_class) -> void {
  // Adapting priors & moves from Gire et al 2014 BEAST file
  // - every free relative exchangeability has a log-normal prior; see
  //   subst_exchangeability_prior_log_mean_of
  // - the rate is scaled by a uniform factor from 0.75 to 1/0.75
  //    alpha(o -> n) = 1 / (o/0.75 - o*0.75)
  //    alpha(n -> o) = 1 / (n/0.75 - n*0.75)
  //    => alpha(n->o) / alpha(o->n) = o / n
  //
  // With the grouping 010010 and its single free class this is exactly the historical kappa move.
  DCHECK_NE(free_class, subst_model_.grouping.reference_class());
  validate_derived_quantities();

  auto scale_factor = 0.75;
  auto scale = absl::Uniform(bitgen_, scale_factor, 1.0 / scale_factor);

  auto old_model = subst_model_;
  auto new_model = old_model;
  new_model.class_rate[free_class] *= scale;

  auto old_site_evo = old_model.derive_site_evo_model();  // == evo_.partition_evo_model[0];
  auto new_site_evo = new_model.derive_site_evo_model();

  // log-normal prior:
  //  pi(s) ~ exp(-(log(s) - m)^2 / (2 sigma^2)) / s
  auto m = subst_exchangeability_prior_log_mean_of(free_class);
  auto sigma = subst_exchangeability_prior_sd_;
  auto old_s = old_model.class_rate[free_class];
  auto new_s = new_model.class_rate[free_class];
  auto alpha_n_to_o_over_o_to_n = old_s / new_s;
  auto prior_new_over_prior_old = std::exp(
      (-std::pow(std::log(new_s) - m, 2) - (-std::pow(std::log(old_s) - m, 2))) / (2 * sigma * sigma)
  ) * old_s / new_s;

  auto delta_log_G = calc_delta_log_G_of_subst_model(old_site_evo, new_site_evo);
  if (not std::isfinite(delta_log_G)) { return; }

  auto delta_log_other_priors = std::log(prior_new_over_prior_old);
  auto log_p_acc = delta_log_G + delta_log_other_priors + std::log(alpha_n_to_o_over_o_to_n);
  if (log_p_acc > 0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_p_acc)) {
    // Accept
    apply_subst_model(std::move(new_model), new_site_evo);
    log_G_ += delta_log_G;
    log_other_priors_ += delta_log_other_priors;
  } else {
    // Reject
  }
}

auto Run::subst_exchangeability_moves() -> void {
  // One proposal per free class, in class order.  With the grouping 010010 there is one free class,
  // so this is one historical kappa move and the stream of random numbers is unchanged.
  for (auto k = 0; k != subst_model_.grouping.num_classes(); ++k) {
    if (k == subst_model_.grouping.reference_class()) { continue; }
    subst_exchangeability_move(k);
  }
}

auto Run::calc_delta_log_G_of_subst_model(
    const Site_evo_model& old_site_evo,
    const Site_evo_model& new_site_evo) const -> double {

  // log_G depends on the rate matrix only through
  //   - the exposure  -sum_beta mu_beta sum_a q^beta_a Ttwiddle^beta_a,
  //   - the root state counts  sum_a n_a log pi_a, and
  //   - the mutation counts  sum_{a != b} M_ab log(mu_l nu_l q_ab),
  // so the whole difference is computed from the maintained statistics.  The factors of mu_l and
  // nu_l in the mutation term cancel because neither changes here.  A proposal that would put a
  // positive count on a zero rate has density zero and returns -infinity.
  auto delta_log_G = 0.0;

  // Branch lengths.  Every partition shares the matrix but has its own rate mu * r_beta.
  for (auto beta = 0; beta != evo_.num_partitions(); ++beta) {
    for (auto a : k_all_real_seq_letters) {
      delta_log_G -= new_site_evo.mu * site_partition_rates_[beta]
          * (new_site_evo.q_a(a) - old_site_evo.q_a(a)) * Ttwiddle_beta_a_[beta][a];
    }
  }

  // Root priors
  auto state_frequencies_at_root = state_frequencies_of_ref_sequence_;
  for (const auto& m : tree_.at_root().mutations) {
    --state_frequencies_at_root[m.from];
    ++state_frequencies_at_root[m.to];
  }
  // TODO: Treat gaps in one go
  for (const auto& [mi_site, mi_from] : tree_.at_root().missations.slow_elements(tree_.ref_sequence)) {
    --state_frequencies_at_root[mi_from];
  }
  for (auto a : k_all_real_seq_letters) {
    if (state_frequencies_at_root[a] > 0) {
      if (new_site_evo.pi_a[a] == 0) { return -std::numeric_limits<double>::infinity(); }
      delta_log_G += state_frequencies_at_root[a] * std::log(new_site_evo.pi_a[a] / old_site_evo.pi_a[a]);
    }
  }

  // Mutations
  for (auto a : k_all_real_seq_letters) {
    for (auto b : k_all_real_seq_letters) {
      if (a != b && num_muts_ab_[a][b] > 0) {
        if (new_site_evo.q_ab[a][b] == 0) { return -std::numeric_limits<double>::infinity(); }
        delta_log_G += num_muts_ab_[a][b] * std::log(new_site_evo.q_ab[a][b] / old_site_evo.q_ab[a][b]);
      }
    }
  }

  return delta_log_G;
}

auto Run::apply_subst_model(Subst_model model, const Site_evo_model& site_evo) -> void {
  subst_model_ = std::move(model);
  for (auto beta = 0; beta != evo_.num_partitions(); ++beta) {
    evo_.partition_evo_model[beta] = site_evo;
    evo_.partition_evo_model[beta].mu = site_evo.mu * site_partition_rates_[beta];
  }
}

auto Run::gibbs_sample_all_nus() -> void {
  validate_derived_quantities();
  // We can Gibbs sample a new value of nu_l using a Gamma with
  // shape alpha = M^(l) + alpha and rate beta = mu^(l) * TTwiddle^(l) + alpha

  auto Ttwiddle_l = calc_Ttwiddle_l(tree_, evo_, rho_);
  auto M_l = calc_num_muts_l(tree_);
  auto old_sum_nu = 0.0;
  auto new_sum_nu = 0.0;

  for (auto l = Site_index{0}; l != tree_.num_sites(); ++l) {
    // WARNING: C++ calls "beta" the *scale* of the distribution, i.e., the reciprocal of the rate
    auto nu_l_dist = std::gamma_distribution<double>{
      M_l[l] + alpha_,
      1.0 / (evo_.mu_l(l) * Ttwiddle_l[l] + alpha_)};
    
    auto old_nu_l = nu_[l];

    // CAREFUL! When M_l[l] == 0 and alpha is very low, nu_l_dist is very concentrated
    // very close to zero, to the point where random samples can come out as *exactly*
    // zero owing to roundoff.  Those zeros then appear in logs (e.g., below), which
    // wreaks havoc.  If nu_[l] is very close to zero, site l is effectively invariant,
    // and no mutation will be ascribed to it.  Hence, the contribution to log_G is
    // essentially zero, and it doesn't matter what the exact value is.  So we cop out
    // here and put a crazy but nonzero lower bound `eps` on nu_[l].  Technically, we
    // should then adjust the nu prior to distinguish between definite values above `eps`
    // and "anything below `eps`".  Since the distinction has no effect on the sampled
    // trees and remaining parameters, just on the reporting of the posterior values, we
    // purposely keep things simple and don't make the above correction.
    //
    // A more consistent approach would be to allow for some sites to be honest-to-god
    // invariant and *then* demand that the noninvariant sites have a relative site rate
    // above eps.  One day, one day...
    //
    // Thanks to David Pascall at the Cambridge Infectious Diseases centre for
    // reporting and helping debug this issue.
    auto new_nu_l = std::max(1e-50, nu_l_dist(bitgen_));  // eps = 1e-50
    nu_[l] = new_nu_l;
    
    auto log_new_over_old_nu_l = std::log(new_nu_l / old_nu_l);
    log_G_ += -evo_.mu_l(l) * (new_nu_l - old_nu_l) * Ttwiddle_l[l] + M_l[l] * log_new_over_old_nu_l;

    old_sum_nu += old_nu_l;
    new_sum_nu += new_nu_l;
    log_other_priors_ += (alpha_ - 1) * log_new_over_old_nu_l;
  }

  log_other_priors_ += -alpha_ * (new_sum_nu - old_sum_nu);
  ++nu_version_;

  evo_.nu_l = nu_;  // TODO: No need to store this twice & copy here
  evo_nu_l_version_ = nu_version_;
  Ttwiddle_beta_a_ = calc_cur_Ttwiddle_beta_a();
}

static auto calc_log_p_alpha(
    const Global_evo_model& evo,
    double alpha,
    const Node_vector<double>& Ttwiddle_l,
    const Node_vector<int>& M_l)
    -> double {
  
  // Excluding the prior pi(alpha), we have,
  //
  //  log p(alpha) = \sum_{l=0}^L (loggamma(M^(l) + alpha) - (M^(l) + alpha) log(mu^(l) Ttwiddle^(l) + alpha))
  //                          - L (loggamma(        alpha) -          alpha  log(                      alpha))

  auto L = std::ssize(M_l);
  auto result = 0.0;
  auto num_sites_with_muts = 0;
  for (auto l = Site_index{0}; l != L; ++l) {
    if (M_l[l] > 0) {
      ++num_sites_with_muts;
      result += std::lgamma(M_l[l] + alpha);
    }
    result -= (M_l[l] + alpha) * std::log(evo.mu_l(l) * Ttwiddle_l[l] + alpha);
  }
  result -= num_sites_with_muts * std::lgamma(alpha) - L * alpha * std::log(alpha);
  return result;
}

auto Run::calc_cur_log_p_alpha(double alpha) const -> double {
  validate_derived_quantities();
  auto Ttwiddle_l = calc_Ttwiddle_l(tree_, evo_, rho_);
  auto M_l = calc_num_muts_l(tree_);
  return calc_log_p_alpha(evo_, alpha, Ttwiddle_l, M_l);
}

auto Run::alpha_moves() -> void {
  validate_derived_quantities();
  auto Ttwiddle_l = calc_Ttwiddle_l(tree_, evo_, rho_);
  auto M_l = calc_num_muts_l(tree_);

  // exponential prior for alpha:
  //  pi(alpha) ~ exp(-alpha / mean_alpha)
  auto mean_alpha = 1.0;
  
  auto alpha_before_moves = alpha_;
  auto cur_log_p_alpha = calc_log_p_alpha(evo_, alpha_, Ttwiddle_l, M_l);
  for (auto sub_move = 0; sub_move != 10; ++sub_move) {
    // We follow LeMieux et al 2021 in using an exponential prior with mean 1.0
    // and scaling moves with scale factor 0.90 (see hky_move kappa moves for a detailed description)
    
    auto scale_factor = 0.90;
    auto old_alpha = alpha_;
    auto scale = absl::Uniform(bitgen_, scale_factor, 1 / scale_factor);
    auto new_alpha = scale * old_alpha;
    auto alpha_n_to_o_over_o_to_n = old_alpha / new_alpha;
    
    auto log_prior_new_over_prior_old = -(new_alpha - old_alpha) / mean_alpha;
    
    // Calculate change in `log p(alpha)` and acceptance probability
    auto new_log_p_alpha = calc_log_p_alpha(evo_, new_alpha, Ttwiddle_l, M_l);
    
    auto delta_log_posterior = log_prior_new_over_prior_old + new_log_p_alpha - cur_log_p_alpha;
    auto log_metropolis = delta_log_posterior + std::log(alpha_n_to_o_over_o_to_n);
    if (log_metropolis > 0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_metropolis)) {
      // Accept (no change to log_G)
      alpha_ = new_alpha;
      cur_log_p_alpha = new_log_p_alpha;
    }
  }
  
  // See calc_cur_log_other_priors() for discussion on alpha & nu_l priors
  auto L = tree_.num_sites();
  auto sum_nu = 0.0;
  auto sum_log_nu = 0.0;
  for (auto nu_l : nu_) {
    DCHECK_NE(nu_l, 0.0);
    sum_nu += nu_l;
    sum_log_nu += std::log(nu_l);
  }
  log_other_priors_ += 0.0
      + -(alpha_ - alpha_before_moves) / mean_alpha
      + L * (alpha_ * std::log(alpha_) - alpha_before_moves * std::log(alpha_before_moves))
      - L * (std::lgamma(alpha_) - std::lgamma(alpha_before_moves))
      + (alpha_ - alpha_before_moves) * sum_log_nu
      - (alpha_ - alpha_before_moves) * sum_nu;
  
  // IMPORTANT: Since alpha has changed, all the values of nu_l need to be Gibbs sampled!
  gibbs_sample_all_nus();
}

auto Run::set_freerate(std::optional<Freerate_model> model) -> void {
  if (not model) {
    if (freerate_) {
      freerate_.reset();
      freerate_category_.clear();
      freerate_category_counts_.clear();
      set_nu(std::vector<double>(tree_.num_sites(), 1.0));
    }
    return;
  }
  validate_freerate(*model);
  if (alpha_move_enabled_) {
    throw std::invalid_argument("FreeRate site rates cannot be combined with continuous Gamma site rates");
  }
  if (mpox_hack_enabled_) {
    throw std::invalid_argument("FreeRate site rates are not supported with the mpox hack");
  }
  auto K = model->num_categories();
  auto L = tree_.num_sites();

  // A restored run: every nu_l is one of the rates
  auto categories = std::vector<uint8_t>(L);
  auto restored = true;
  for (auto l = Site_index{0}; l != L && restored; ++l) {
    auto it = std::ranges::find(model->r, nu_[l]);
    if (it == model->r.end()) {
      restored = false;
    } else {
      categories[l] = static_cast<uint8_t>(it - model->r.begin());
    }
  }
  if (not restored) {
    auto nearest = 0;
    for (auto k = 1; k != K; ++k) {
      if (std::abs(model->r[k] - 1.0) < std::abs(model->r[nearest] - 1.0)) { nearest = k; }
    }
    std::ranges::fill(categories, static_cast<uint8_t>(nearest));
  }

  freerate_ = std::move(model);
  freerate_category_ = std::move(categories);
  freerate_category_counts_.assign(K, 0);
  auto new_nu = std::vector<double>(L);
  for (auto l = Site_index{0}; l != L; ++l) {
    ++freerate_category_counts_[freerate_category_[l]];
    new_nu[l] = freerate_->r[freerate_category_[l]];
  }
  set_nu(new_nu);
}

auto Run::freerate_moves() -> void {
  CHECK(freerate_.has_value());
  validate_derived_quantities();
  auto Ttwiddle_l = calc_Ttwiddle_l(tree_, evo_, rho_);
  auto M_l = calc_num_muts_l(tree_);
  auto exposure_l = std::vector<double>(tree_.num_sites());
  for (auto l = Site_index{0}; l != tree_.num_sites(); ++l) { exposure_l[l] = evo_.mu_l(l) * Ttwiddle_l[l]; }
  auto grouped = group_freerate_sites(M_l, exposure_l);
  freerate_collapsed_moves(*freerate_, grouped.groups, bitgen_, 10, freerate_move_counts_);
  draw_freerate_categories(grouped, M_l, exposure_l);
}

auto Run::gibbs_sample_freerate_categories() -> void {
  CHECK(freerate_.has_value());
  validate_derived_quantities();
  auto Ttwiddle_l = calc_Ttwiddle_l(tree_, evo_, rho_);
  auto M_l = calc_num_muts_l(tree_);
  auto exposure_l = std::vector<double>(tree_.num_sites());
  for (auto l = Site_index{0}; l != tree_.num_sites(); ++l) { exposure_l[l] = evo_.mu_l(l) * Ttwiddle_l[l]; }
  draw_freerate_categories(group_freerate_sites(M_l, exposure_l), M_l, exposure_l);
}

auto Run::draw_freerate_categories(
    const Freerate_site_groups& grouped,
    const std::vector<int>& M_l,
    const std::vector<double>& exposure_l)
    -> void {
  // Every site draws its category given (w, x) and takes the rate of that category
  auto K = freerate_->num_categories();
  auto cum_probs = std::vector<double>(std::ssize(grouped.groups) * K);
  for (auto g = 0; g != std::ssize(grouped.groups); ++g) {
    auto probs = calc_freerate_category_probs(grouped.groups[g].num_muts, grouped.groups[g].exposure,
                                              freerate_->w, freerate_->r);
    auto acc = 0.0;
    for (auto k = 0; k != K; ++k) {
      acc += probs[k];
      cum_probs[g * K + k] = acc;
    }
  }
  std::ranges::fill(freerate_category_counts_, 0);
  auto delta_log_G = 0.0;
  for (auto l = Site_index{0}; l != tree_.num_sites(); ++l) {
    const auto* cum = &cum_probs[grouped.group_of_site[l] * K];
    auto u = absl::Uniform(bitgen_, 0.0, cum[K - 1]);
    auto k = 0;
    while (k != K - 1 && cum[k] <= u) { ++k; }
    freerate_category_[l] = static_cast<uint8_t>(k);
    ++freerate_category_counts_[k];
    auto old_nu_l = nu_[l];
    auto new_nu_l = freerate_->r[k];
    if (new_nu_l != old_nu_l) {
      delta_log_G += -exposure_l[l] * (new_nu_l - old_nu_l) + M_l[l] * std::log(new_nu_l / old_nu_l);
      nu_[l] = new_nu_l;
    }
  }
  log_G_ += delta_log_G;
  ++nu_version_;
  evo_.nu_l = nu_;
  evo_nu_l_version_ = nu_version_;
  Ttwiddle_beta_a_ = calc_cur_Ttwiddle_beta_a();
  log_other_priors_ = calc_cur_log_other_priors();
}

// Relaxed clock (protocol M20, doc/extended/relaxed_clock.md)
// ==========================================================

auto Run::set_relaxed_clock(std::optional<Relaxed_clock_model> model) -> void {
  if (model.has_value()) {
    validate_relaxed_clock(*model);
    if (rho_.empty()) { rho_ = Node_vector<double>(std::ssize(tree_), 1.0); }
  } else {
    rho_.clear();
  }
  relaxed_clock_ = std::move(model);
  invalidate_derived_quantities();
}

auto Run::set_branch_rates(Node_vector<double> rho) -> void {
  if (not relaxed_clock_) {
    throw std::invalid_argument("Branch rate multipliers need a relaxed clock (see --v0-relaxed-clock)");
  }
  if (std::ssize(rho) != std::ssize(tree_)) {
    throw std::invalid_argument(absl::StrFormat(
        "The tree has %d nodes, but %d branch rate multipliers were given", std::ssize(tree_), std::ssize(rho)));
  }
  validate_branch_rates(rho, tree_.root);
  rho_ = std::move(rho);
  invalidate_derived_quantities();
}

auto Run::check_relaxed_clock_supported() const -> void {
  if (not relaxed_clock_) { return; }
  auto refuse = [](const std::string& why) {
    throw std::invalid_argument("--v0-relaxed-clock is not supported here: " + why
                                + ".  See doc/extended/relaxed_clock.md");
  };
  if (topology_moves_enabled_) {
    refuse("it needs a fixed topology (--v0-fix-topology): a topology proposal hands a swept stretch of time from"
           " one branch to another, which under a relaxed clock changes the density of every site");
  }
  if (long_range_regraft_.every > 0) { refuse("--v0-long-range-regraft-every is not supported"); }
  if (local_block_.every > 0) { refuse("--v0-local-block-every is not supported"); }
  if (global_scale_move_enabled_) { refuse("--v0-global-scale-move and --v0-ratio-root-move are not supported"); }
  if (global_warp_move_enabled_) { refuse("--v0-global-warp-move is not supported"); }
  if (node_hmc_trajectories_ > 0) {
    refuse("--v0-node-hmc-trajectories is not supported: the q-space target of the node-age HMC carries no branch"
           " rate multipliers");
  }
  if (mpox_hack_enabled_) { refuse("--v0-mpox-hack is not supported"); }
  if (not (history_gibbs_weight_ > 0.0)) {
    refuse("it needs --v0-history-gibbs: the history of the branch above the root is otherwise redrawn by the SPR"
           " machinery, which is refused here");
  }
}

// One Metropolis-Hastings proposal per branch on log rho_b, then one on log s.  Conditional on the tree, the
// mutation histories and every other parameter, the density of the multiplier of branch b is
// rho^{M_b} exp(-rho E_b) LogNormal(rho; mean one, s), with E_b the strict-clock exposure of that branch, and the
// multipliers of different branches are independent: one sweep of single-branch proposals therefore leaves the
// joint conditional invariant.  The walks are symmetric in the log coordinate, so the only Hastings term is the
// Jacobian log(rho'/rho) (and log(s'/s)).  A rejected proposal changes nothing: the sweep touches no part of the
// genealogy, so there is no rollback to make.
auto Run::relaxed_clock_moves() -> void {
  CHECK(relaxed_clock_.has_value());
  check_relaxed_clock_supported();
  validate_derived_quantities();

  // Fixed step sizes, drawn independently of the state, as in the FreeRate kernel: nothing here adapts
  static constexpr auto k_sigmas = std::array{0.5, 0.2, 0.08, 0.03};
  auto draw_sigma = [this] {
    return k_sigmas[absl::Uniform<int>(absl::IntervalClosedOpen, bitgen_, 0, std::ssize(k_sigmas))];
  };

  // E_b and M_b are constants of the sweep
  auto lambda_i = calc_lambda_i(tree_, evo_, *cur_ref_cum_Q_l());
  auto exposures = calc_branch_exposures(tree_, lambda_i, evo_);

  auto delta_log_G = 0.0;
  auto delta_log_prior = 0.0;
  auto any_accepted = false;
  for (const auto& node : index_order_traversal(tree_)) {
    if (node == tree_.root) { continue; }
    ++relaxed_clock_move_counts_.rho_proposed;
    auto sigma = draw_sigma();
    auto old_rho = rho_[node];
    auto new_rho = old_rho * std::exp(absl::Gaussian(bitgen_, 0.0, sigma));
    auto log_uniform = std::log(absl::Uniform(bitgen_, 0.0, 1.0));
    if (not (std::isfinite(new_rho) && new_rho > 0.0)) { continue; }
    auto M = static_cast<double>(std::ssize(tree_.at(node).mutations));
    auto d_log_G = M * std::log(new_rho / old_rho) - (new_rho - old_rho) * exposures[node];
    auto d_prior = calc_log_branch_rate_prior_term(new_rho, relaxed_clock_->s)
        - calc_log_branch_rate_prior_term(old_rho, relaxed_clock_->s);
    auto log_alpha = d_log_G + d_prior + std::log(new_rho / old_rho);
    if (log_alpha >= 0.0 || log_uniform < log_alpha) {
      rho_[node] = new_rho;
      delta_log_G += d_log_G;
      delta_log_prior += d_prior;
      any_accepted = true;
      ++relaxed_clock_move_counts_.rho_accepted;
    }
  }

  if (relaxed_clock_dispersion_move_enabled_) {
    ++relaxed_clock_move_counts_.s_proposed;
    auto sigma = draw_sigma();
    auto old_s = relaxed_clock_->s;
    auto new_s = old_s * std::exp(absl::Gaussian(bitgen_, 0.0, sigma));
    auto log_uniform = std::log(absl::Uniform(bitgen_, 0.0, 1.0));
    if (std::isfinite(new_s) && new_s > 0.0) {
      auto mean = relaxed_clock_->s_prior_mean;
      auto d_prior = (calc_log_branch_rate_prior(rho_, tree_.root, new_s) + calc_log_dispersion_prior(new_s, mean))
          - (calc_log_branch_rate_prior(rho_, tree_.root, old_s) + calc_log_dispersion_prior(old_s, mean));
      auto log_alpha = d_prior + std::log(new_s / old_s);
      if (log_alpha >= 0.0 || log_uniform < log_alpha) {
        relaxed_clock_->s = new_s;
        delta_log_prior += d_prior;
        ++relaxed_clock_move_counts_.s_accepted;
      }
    }
  }

  log_G_ += delta_log_G;
  log_other_priors_ += delta_log_prior;
  if (any_accepted) {
    // The exposure statistics are rho-weighted; they are recomputed in full rather than updated branch by branch
    Ttwiddle_beta_a_ = calc_cur_Ttwiddle_beta_a();
  }
}

auto Run::pop_size_move() -> void {
  const Pop_model& raw_pop_model = *pop_model_;
  CHECK(typeid(raw_pop_model) == typeid(Exp_pop_model));
  auto exp_pop_model = std::static_pointer_cast<const Exp_pop_model>(pop_model_);
    
  // We use an Inverse-Gamma(alpha, beta) prior on n0:
  //   pi(n0) ~ n0^{-(alpha+1)} * exp(-beta / n0)
  // The default alpha=0, beta=0 gives the 1/x prior used in LeMieux et al (2021).
  // A scale operator with scale factor [0.75, 1/0.75] proposes new_n0 = scale * old_n0.
  //
  //   log pi(new) - log pi(old) = -(alpha + 1) * log(scale) - beta * (1/new_n0 - 1/old_n0)

  ++pop_size_proposed_;
  auto scale_factor = 0.75;
  auto old_n0 = exp_pop_model->pop_at_t0();
  auto scale = absl::Uniform(bitgen_, scale_factor, 1 / scale_factor);
  auto new_n0 = scale * old_n0;
  auto alpha_n_to_o_over_o_to_n = old_n0 / new_n0;

  auto log_prior_new_over_prior_old =
      -(pop_inv_n0_prior_alpha_ + 1) * std::log(scale)
      - pop_inv_n0_prior_beta_ * (1.0 / new_n0 - 1.0 / old_n0);
    
  auto old_log_coal = log_coalescent_prior_ + log_coal_exact_correction_;  // the target's coalescent term
  auto old_pop_model = exp_pop_model;
  pop_model_ = std::make_shared<Exp_pop_model>(old_pop_model->t0(), new_n0, old_pop_model->growth_rate(), old_pop_model->min_pop());
  coalescent_prior_.pop_model_changed(pop_model_);
  auto new_log_coal = calc_cur_log_coalescent_prior();
  auto new_correction = exact_coalescent_correction_ ? calc_cur_log_coalescent_exact() - new_log_coal : 0.0;
    
  auto log_metropolis =
      ((new_log_coal + new_correction) - old_log_coal) + log_prior_new_over_prior_old + std::log(alpha_n_to_o_over_o_to_n);
  if (log_metropolis > 0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_metropolis)) {
    // Accept
    ++pop_size_accepted_;
    log_coalescent_prior_ = new_log_coal;
    log_coal_exact_correction_ = new_correction;
    log_other_priors_ += log_prior_new_over_prior_old;
  } else {
    // Reject
    pop_model_ = old_pop_model;
    coalescent_prior_.pop_model_changed(pop_model_);
  }
}

auto Run::pop_growth_rate_move() -> void {
  const Pop_model& raw_pop_model = *pop_model_;
  CHECK(typeid(raw_pop_model) == typeid(Exp_pop_model));
  auto exp_pop_model = std::static_pointer_cast<const Exp_pop_model>(pop_model_);
    
  // Truncated Laplace prior on g with optional bounds [pop_g_min_, pop_g_max_]:
  //   pi(g) ~ exp(-|g - mu| / scale) * I(g_min <= g <= g_max)
  // By default (following LeMieux et al (2021)), mu = 0.001/365, scale = 30.701135/365,
  // and no bounds.
  // Random walk operator: uniform perturbation in [-delta, +delta], delta = 1.0 / 365.0.

  ++pop_growth_proposed_;
  auto window_size = pop_g_move_window_;
  auto old_g = exp_pop_model->growth_rate();
  CHECK(old_g >= pop_g_min_ && old_g <= pop_g_max_)
      << "Growth rate " << old_g << " outside bounds [" << pop_g_min_ << ", " << pop_g_max_ << "]";

  auto delta = absl::Uniform(bitgen_, -window_size, +window_size);
  auto new_g = old_g + delta;

  // Reject if outside bounds
  if (new_g < pop_g_min_ || new_g > pop_g_max_) { ++pop_growth_out_of_bounds_; return; }

  auto log_prior_new_over_prior_old =
      (std::abs(old_g - pop_g_prior_mu_) - std::abs(new_g - pop_g_prior_mu_)) / pop_g_prior_scale_;
    
  auto old_log_coal = log_coalescent_prior_ + log_coal_exact_correction_;  // the target's coalescent term
  auto old_pop_model = exp_pop_model;
  pop_model_ = std::make_shared<Exp_pop_model>(old_pop_model->t0(), old_pop_model->pop_at_t0(), new_g, old_pop_model->min_pop());
  coalescent_prior_.pop_model_changed(pop_model_);
  auto new_log_coal = calc_cur_log_coalescent_prior();
  auto new_correction = exact_coalescent_correction_ ? calc_cur_log_coalescent_exact() - new_log_coal : 0.0;
    
  auto log_metropolis = ((new_log_coal + new_correction) - old_log_coal) + log_prior_new_over_prior_old;
  if (log_metropolis > 0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_metropolis)) {
    // Accept
    ++pop_growth_accepted_;
    log_coalescent_prior_ = new_log_coal;
    log_coal_exact_correction_ = new_correction;
    log_other_priors_ += log_prior_new_over_prior_old;
  } else {
    // Reject
    pop_model_ = old_pop_model;
    coalescent_prior_.pop_model_changed(pop_model_);
  }
}

// The population moves of the exponential model when the target's coalescent term is the exact Kingman density.
// The genealogy is fixed during these moves, so its event intervals are sorted once and the density is read off the
// sufficient statistics of `Exp_coalescent_stats`: a change of n0 costs O(1), a change of g O(n).  Where the
// population floor would be active somewhere in the span of the genealogy, the density is evaluated in full instead.
//
// n0 is proposed from q(n0) = InvGamma(alpha + n_coal, beta + S(g)), independently of its current value.  With the
// InvGamma(alpha, beta) prior and an inactive floor, q is the full conditional of n0, so the move is a Gibbs step
// and its acceptance ratio is exactly 1; otherwise the Metropolis-Hastings ratio of the independence proposal,
//
//   log alpha = [log pi(n0') - log pi(n0)] - [log q(n0') - log q(n0)],
//
// keeps the target invariant.  g keeps the random-walk proposal of `pop_growth_rate_move`.  With g not sampled, one
// draw of n0 replaces the `pop_moves_per_global_move_` scale proposals.  The cell prior, which the exact target does
// not contain but the whole-batch correction measures against, is recomputed once at the end.
auto Run::fast_exp_pop_moves() -> void {
  CHECK(exact_coalescent_correction_);
  auto model = std::static_pointer_cast<const Exp_pop_model>(pop_model_);
  const auto t0 = model->t0();
  const auto min_pop = model->min_pop();
  auto n0 = model->pop_at_t0();
  auto g = model->growth_rate();
  const auto events = coalescent_event_times_of(tree_);
  const auto stats = calc_exp_coalescent_stats(events, t0);
  auto S = exp_coalescent_intensity_sum(stats, g);
  auto exact_of = [&](double n0, double g, double S) -> double {
    if (exp_coalescent_floor_inactive(stats, n0, g, min_pop)) { return exp_coalescent_log_prior(stats, n0, g, S); }
    return calc_exact_coalescent_log_prior(events, Exp_pop_model{t0, n0, g, min_pop});
  };
  auto cur_exact = exact_of(n0, g, S);
  const auto alpha = pop_inv_n0_prior_alpha_;
  const auto beta = pop_inv_n0_prior_beta_;

  auto iterations = pop_growth_rate_move_enabled_ ? pop_moves_per_global_move_ : 1;
  for (auto i = 0; i != iterations; ++i) {
    if (final_pop_size_move_enabled_) {
      ++pop_size_proposed_;
      const auto q_shape = alpha + stats.n_coal;
      const auto q_scale = beta + S;
      auto new_n0 = q_scale / std::gamma_distribution<double>{q_shape, 1.0}(bitgen_);
      if (std::isfinite(new_n0) && new_n0 > 0.0) {
        auto log_prior_new_over_old = -(alpha + 1) * std::log(new_n0 / n0) - beta * (1.0 / new_n0 - 1.0 / n0);
        auto new_exact = exact_of(new_n0, g, S);
        auto gibbs = exp_coalescent_floor_inactive(stats, n0, g, min_pop)
            && exp_coalescent_floor_inactive(stats, new_n0, g, min_pop);
        auto log_q = [&](double x) { return -(q_shape + 1) * std::log(x) - q_scale / x; };
        auto log_alpha = gibbs ? 0.0 : (new_exact - cur_exact) + log_prior_new_over_old - (log_q(new_n0) - log_q(n0));
        if (log_alpha >= 0.0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_alpha)) {
          ++pop_size_accepted_;
          n0 = new_n0;
          cur_exact = new_exact;
          log_other_priors_ += log_prior_new_over_old;
        }
      }
    }
    if (pop_growth_rate_move_enabled_) {
      ++pop_growth_proposed_;
      auto delta = absl::Uniform(bitgen_, -pop_g_move_window_, +pop_g_move_window_);
      auto new_g = g + delta;
      if (new_g < pop_g_min_ || new_g > pop_g_max_) { ++pop_growth_out_of_bounds_; continue; }
      auto log_prior_new_over_old = (std::abs(g - pop_g_prior_mu_) - std::abs(new_g - pop_g_prior_mu_)) / pop_g_prior_scale_;
      auto new_S = exp_coalescent_intensity_sum(stats, new_g);
      auto new_exact = exact_of(n0, new_g, new_S);
      auto log_metropolis = (new_exact - cur_exact) + log_prior_new_over_old;
      if (log_metropolis > 0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_metropolis)) {
        ++pop_growth_accepted_;
        g = new_g;
        S = new_S;
        cur_exact = new_exact;
        log_other_priors_ += log_prior_new_over_old;
      }
    }
  }

  if (n0 != model->pop_at_t0() || g != model->growth_rate()) {
    pop_model_ = std::make_shared<Exp_pop_model>(t0, n0, g, min_pop);
    coalescent_prior_.pop_model_changed(pop_model_);
    log_coalescent_prior_ = calc_cur_log_coalescent_prior();
  }
  log_coal_exact_correction_ = cur_exact - log_coalescent_prior_;
}

auto Run::skygrid_tau_move() -> void {
  const Pop_model& raw_pop_model = *pop_model_;
  CHECK(typeid(raw_pop_model) == typeid(Skygrid_pop_model));
  auto skygrid_pop_model = std::static_pointer_cast<const Skygrid_pop_model>(pop_model_);

  // If all other parameters are fixed, tau follows a Gamma distribution:
  //
  // P(tau) \propto tau^(alpha-1) exp(-beta tau)
  //                * tau^(M/2) exp(-tau sum_squared_delta_gammas/2)
  //
  // => tau ~ Gamma(alpha + M/2, beta + sum_squared_delta_gammas/2)
  //
  // We can Gibbs sample that directly

  auto M = skygrid_pop_model->M();
  
  auto sum_squared_delta_gammas = 0.0;
  for (auto k = 1; k <= M; ++k) {
    auto delta_gamma = skygrid_pop_model->gamma(k) - skygrid_pop_model->gamma(k-1);
    sum_squared_delta_gammas += std::pow(delta_gamma, 2);
  }

  auto post_alpha = skygrid_tau_prior_alpha_ + 0.5 * M;
  auto post_beta = skygrid_tau_prior_beta_ + 0.5 * sum_squared_delta_gammas;

  // WARNING: C++ calls "beta" the *scale* of the distribution, i.e., the reciprocal of the rate
  auto tau_dist = std::gamma_distribution<double>{
      post_alpha,
      1.0 / post_beta};
  
  auto old_tau = skygrid_tau_;
  auto new_tau = tau_dist(bitgen_);
  skygrid_tau_ = new_tau;
  
  log_other_priors_ +=
      (post_alpha - 1) * std::log(new_tau/old_tau)
      - post_beta * (new_tau - old_tau);
}

auto Run::skygrid_gammas_hmc_move() -> void {
  // This move uses Hamiltonian Monte Carlo (HMC) to perform effective collective moves of the
  // Skygrid population curve.  The curve is specified by a set of values gamma_k (0<=k<=M),
  // so that N(x_k) = exp(gamma_k) at predefined "knot" times x_k. At intermediate times, the
  // population curve is interpolated in some reasonable way; and before the first knot and
  // after the last knot, the curve is likewise extrapolated (see pop_model.h for exact
  // details).
  //
  // The dependence of the log-posterior on the {gamma_k} is complicated but tractable:
  //
  //   log P = const                              <-- terms independent of {gamma_k}
  //   
  //           - \sum_{c=0}^{C-1} (1/2) Delta k_c (k_c-1) / N_c       \              |
  //                                                                  +---  -U_coal  |
  //           - \sum_{i inner node} log(N(t_i))                      /              |
  //                                                                                 |
  //           - (tau/2) \sum_{k=1}^M (gamma_k - gamma_{k-1})^2       \              |
  //                                                                  |              |
  //           - \sum_{k=0}^M [[ gamma_k < gamma_min ]]               +---  -U_prior |
  //                 ((gamma_k - gamma_min) / Delta_gamma)^2          |              |
  //                                                                  |              |
  //           - alpha * gamma_bar - beta * exp(-gamma_bar)          /               |
  //
  // Here, c ranges over the C cells of width Delta in the scalable coalescent,
  //       k_c is the average number of active lineages in cell c,
  //       N_c is the average of N(t) over cell c,
  //       gamma_min is a minimum reasonable value for gamma_k,
  //       Delta_gamma is the scale at which deviations of gamma_k below gamma_min
  //          reduce log P by 1 in log P,
  //       gamma_bar = (1/(M+1)) sum_{k=0}^M gamma_k is the mean of the gamma_k's,
  //       alpha and beta are the parameters of the InvGamma prior on N_bar = exp(gamma_bar)
  //
  // A straightforward implementation of HMC (e.g., similar to Baele et al 2020
  // doi:10.12688/wellcomeopenres.15770.1, used in BEAST X for Skygrid with HMC) regards the
  // {gamma_k}'s as the "positions" of particles in a dynamical system, augments them with
  // momenta variable {p_k} of some arbitrary mass, then sets up a Hamiltonian and derives
  // equations of motion for those variables.  If every gamma_k gets assigned an equal mass,
  // the free system (U_coal = 0) looks like a vibrating string-of-beads with free ends whose
  // normal modes oscillate at very different frequencies: long modes (which are interesting
  // for N(t)!) are slow, while short modes (which are essentially noise on top of N(t)) are
  // much faster.  This is unfortunate because the HMC time step then needs to be small enough
  // to be a fraction of the period of the fastest mode.  That results in a lot of calculation
  // effort being spent on tracking noisy and irrelevant short-wavelength wiggles on top of
  // N(t).
  //
  // An alternative implementation that first Fourier-transforms the {gamma_k}'s into
  // normal mode amplitudes {A_s} and sets up a dynamical system in _those_ coordinates
  // can be configured with different per-mode "masses" such that all the normal modes
  // of the free system oscillate at the same frequency.  That would allow much larger
  // timesteps in the _free_ system: because the irrelevant short-wavelength vibrations
  // are slowed down while the important long-wavelength vibrations are sped up,
  // computational effort is focused where it matter most.  The details and code for such
  // an HMC setup are in the commit history.
  //
  // Sadly, while the above alternative frequency-space HMC seems ideal in the _free_ system
  // (U_coal = 0), it performs poorly once the effects of the actual coalescent prior are
  // included.  After lots of experimentation, the intuition is that while motion of the
  // {gamma_k}'s is dominated by U_prior in time intervals where there is little information,
  // it is dominated by the effects of U_coal in time intervals where there are lots of
  // coalescences and/or active branches.
  //
  // The above experiments suggested a very effective compromise: a real-space HMC, but with
  // different masses for different gamma_k's.  To get an intuition for what those masses
  // should be in the case of the (standard) staircase Skygrid population curve.  Following
  // the notation from Gill et al 2012, we rewrite log P as follows:
  //
  //   log P = const
  //
  //           - \sum_{k=0}^M SS_k exp(-gamma_k)                 <-- Note k=0 lower bound
  //
  //           - \sum_{k=0}^M c_k gamma_k                        <-- Note k=0 lower bound
  //
  //           - \sum_{k=1}^M (tau/2) (gamma_k - gamma_{k-1})^2. <-- Note k=1 lower bound
  //
  //           (--- terms from low-gamma_k guard and InvGamma prior on N_bar omitted ---)
  //
  // Here,
  //
  //   SS_k = int_{y_{k-1}}^{y_k} dt (1/2) k_c(t) (k_c(t) - 1), and
  //    c_k = \sum_{i inner} [[ y_{k-1} < t_i <= y_k ]],
  //
  // while
  //
  //          /   -infinity,         k < 0;      |  y_{k-1} < t <= y_k spans what is
  //    y_k = |   x_k,          0 <= k < M;      |  called "Interval k" in pop_model.h,
  //          \   +infinity,    M <  k.          |  but Interval M is extended to +infinity.
  //
  // Roughly speaking, c_k counts the number of coalescence event in interval k, while SS_k
  // counts something like an ``effective'' elapsed time in interval k.  So we expect the
  // average coalescence timescale (~ N(t)) in interval k to be something like SS_k / c_k
  // (and, in the absence of a GMRF prior, it would be exactly that).  We will see this
  // expectation realized below.
  //
  // Ideally, we'd then maximize `log P` with respect to {gamma_k}, calculate the Hessian at
  // that minimum, and apply a Gaussian approximation to identify the natural normal modes and
  // frequencies of the full system, and then implement HMC in terms of _those_ normal mode
  // amplitudes (indeed, this closely tracks what the ``block update'' move in the original
  // Gill et al 2012 paper does).  Actually realizing this idea is challenging and expensive.
  // Moreover, it would only work exactly for the staircase population curve.  So instead, we
  // recover most of the intuition yielded by the above approach with a much simpler
  // approximation that maintains a diagonal mass matrix.
  //
  // To proceed, consider just the dependence of log P on a particular gamma_k, we get
  //
  //   log P = const
  //           - SS_k exp(-gamma_k)
  //           - c_k gamma_k
  //           - (tau/2) (gamma_k - gamma_{k-1})^2 [[ k > 0 ]]
  //           - (tau/2) (gamma_k - gamma_{k+1})^2 [[ k < M ]].
  //           (--- terms from low-gamma_k guard and InvGamma prior on N_bar omitted ---)
  //
  // In the limit of large M, we can suppose that gamma_{k-1} =~ gamma_k =~ gamma_{k+1}, but
  // their small oscillations around these equal values will matter.  In that case, ignoring
  // the low-gamma_k guard and focusing again on a specific k,
  //
  //   log P =~ const
  //           - SS_k exp(-gamma_k)
  //           - c_k gamma_k
  //
  //  while
  //
  //   del(log P)/del gamma_k =~
  //           + SS_k exp(-gamma_k)
  //           - c_k
  //           - tau (gamma_k - gamma_{k-1}) [[ k > 0 ]]  \  these terms are terms
  //           - tau (gamma_k - gamma_{k+1}) [[ k < M ]]  /  are essentially zero
  //
  // and
  //
  //   del^2(log P)/del gamma_k^2 =~
  //           - SS_k exp(-gamma_k)
  //           - tau [[ k > 0 ]]                          \  independent of
  //           - tau [[ k < M ]]                          /  {gamma_k} !
  //
  // Neglecting the last two terms in del(log P)/del gamma_k places the maximum of log P at
  // a value gammahat_k satisfying:
  //
  //   exp(-gammahat_k) =~ c_k / SS_k
  //    =>  gammahat_k  =~ -log(c_k / SS_k).
  //
  // (Note: in the staircase model,
  //
  //   N(t in interval k) = exp(gamma_k) =~ SS_k/c_k,
  //
  // as alluded to above).
  //
  // Hence, we have our key result:
  //
  //   del^2(log P)/del gamma_k^2 =~ -(tau [[ k > 0 ]] + tau [[ k < M ]] + c_k).
  //
  // Compare this to a Gaussian distribution:
  //
  //   log P_G(gamma_k) = -(gamma_k - gammahat_k)^2 / (2 sigma^2),
  //   => del^2(log P_G)/del gamma_k^2 = -1 / sigma^2.
  //
  // Hence, the typical width of the posterior along the gamma_k direction near its
  // minimum is something like 1/sqrt(tau [[ k > 0 ]] + tau [[ k < M ]] + c_k).  This
  // isn't strictly true owing to the coupling between the neighbouring gamma_k's, and
  // it's very possible that the width of the posterior along other directions is much
  // larger, but this gives us a reasonable starting point with a physically pleasing
  // interpretation:
  //
  //   "In intervals where there is little data (c_k << tau), oscillations of the
  //    population curve are driven by the GMRF prior.  In intervals where there is
  //    a lot of data (c_k >> tau), oscillations of the population curve are driven
  //    by the coalescent prior."
  //
  // As we will see below, setting the mass m_k associated with variable gamma_k to
  //
  //    m_k = tau [[ k > 0 ]] + tau [[ k < M ]] + c_k
  //
  // results in all oscillations of the dynamical system having very similar angular
  // frequencies close to 1, which permits picking a natural time step and trajectory length.
  // Empirically, the above choice of m_k makes the population curve move slowly in intervals
  // with lots of data while allowing much larger and faster oscillations in intervals with
  // little data.  This behaviour makes the HMC moves quite effective at exploring the
  // posterior distribution of {gamma_k}.
  //
  // -------
  //
  // Now for the nitty-gritty.  We first introduce the (reduced) potential
  // energy U:
  //
  //    U := U_coal + U_prior.
  //
  // We augment this system with momentum variables {p_k} having kinetic energy K:
  //
  //    K := sum_{k=0}^M p_k^2 / (2 m_k),
  //
  // At equilibrium, we have:
  //
  //    p_k ~ N(0, m_k).
  //
  // With these energies in place, we obtain the following Hamiltonian H({gamma_k}, {p_k})
  // and associated equations of motion:
  //
  //    H = U + K,
  //    d gamma_k/dt = + del H / del p_k     = p_k / m_k,
  //    d p_k    /dt = - del H / del gamma_k = - del U / del gamma_k =: f_k;
  //
  // i.e.,
  //
  //    d^2 gamma_k/dt^2 = -(f_k / m_k).
  //
  // We integrate these equations of motion using a slightly nonstandard position Verlet
  // integrator over S steps of size dt:
  //
  //    gamma_k(t + dt/2) = gamma_k(t)        + (dt/2) (p_k(   t    ) / m_k),
  //        p_k(t + dt)   =     p_k(t)        +   dt    f_k(t + dt/2)
  //    gamma_k(t + dt)   = gamma_k(t + dt/2) + (dt/2) (p_k( t + dt ) / m_k).
  //
  // (Baele et al 2020 [and almost everyone else, for that matter] use a standard velocity
  // Verlet integrator, as follows:
  //
  //        p_k(t + dt/2) =     p_k(t)        + (dt/2) f_k(t);
  //    gamma_k(t + dt)   = gamma_k(t)        +   dt  (p_k(t + dt/2) / m_k);
  //        p_k(t + dt)   =     p_k(t + dt/2) + (dt/2) f_k(t + dt).
  //
  // The advantage of using the position Verlet integrator above is there is one fewer force
  // evaluation overall, which is a little bit helpful in the typically short HMC trajectories
  // we use.  Otherwise, velocity and position Verlet are both reversible and have very
  // similar energy conservation properties, with position Verlet possibly a little better
  // for large timestemp [see Tuckerman, Berne and Martyna 1992, doi: 10.1063/1.463137]).
  //
  // The two gaps remaining are:
  // (a) how to calculate f_k?
  // (b) how to choose m_k, dt and S?
  //
  // The second question is easier to answer given the above discussion.  As noted above,
  // near the maximum of log P at {gammahat_k}, for 0 < k < M, we'll have something like
  //
  //   d^2 (gamma_k - gammahat_k) / dt^2 = - (gamma_k - gammahat_k) * (2 tau + c_k) / m_k.
  //                                       \                                       /
  //                                        +-------------- ~ f_k ----------------+
  //
  // Hence, setting
  //
  //   m_k = tau [[ k > 0 ]] + tau [[ k < M ]] + c_k
  //
  // makes gamma_k behave as a harmonic oscillator about gammahat_k, with angular frequency 1.
  // This is not exactly what happens, but it's close enough to be a useful guide to tuning
  // masses and timesteps.
  //
  // For stability and to compensate for the approximate nature of the above argument, we'd
  // like the position Verlet integrator to trace out a full period in about 100 steps,
  // which suggests using:
  //
  //    dt =? 2 pi / 100.
  //
  // If we ran the position Verlet integrator for exactly one period = 100 steps, then to a
  // first approximation, all {gamma_k}'s would end at the same place where they started,
  // regardless of the starting momenta!  Moreover, while the above estimate for dt should
  // work reasonably well in most cases, we risk getting stuck in a region of parameter space
  // where forces are very high and the timestep needs to be substantially lower to improve
  // integration accuracy.
  //
  // We kill two birds with one stone by implementing the so-called Randomized HMC rule of
  // making the total integration time random with an exponential distribution (Bou-Rabee and
  // Maria Sanz-Serna 2017, doi:10.1214/16-AAP1255).  Concretely, instead of picking dt
  // deterministically, we draw a sample from an exponential distribution.  Then we sample for
  // exactly 25 steps; this is exactly 1/4 of a period if dt assumes its mean value and the
  // approximations above are accurate, where we expect the variables to differ most from
  // their initial values:
  //
  //    dt ~ Expo(100 / 2 pi),
  //     S = 25.
  //
  // Note that because this choice is symmetric between the forward and reverse moves, it does
  // not induce any correction terms in the acceptance probabilities below.
  //
  // Incidentally, note that setting the actual value of the angular frequencies to 1 is
  // irrelevant.  Had we chosen a different value for it and scaled {m_k} and dt accordingly,
  // the generated {gamma_k} trajectories would be unchanged.
  //
  // Now for forces.  We have
  //
  //   f_k := -(del U / del gamma_k),
  //
  // where
  //
  //  U = + \sum_{c=0}^{C-1} (1/2) Delta k_c (k_c-1) / N_c
  //      + \sum_{i inner node} log(N(t_i))
  //      + (tau/2) \sum_{k=1}^M (gamma_k - gamma_{k-1})^2
  //      + \sum_{k=0}^M [[ gamma_k < gamma_min ]] ((gamma_k - gamma_min) / Delta_gamma)^2
  //      + alpha * gamma_bar + beta * exp(-gamma_bar).
  //
  // Hence,
  //
  //   f_k = + \sum_{c=0}^{C-1} (1/2) Delta (k_c (k_c-1) / N_c^2) (del N_c / del gamma_k)
  //           - \sum_{i inner node} [del log(N(t)) / del gamma_k]_{t = t_i}
  //           - tau (  (gamma_k - gamma_{k-1}) [[ k > 0 ]]
  //                  + (gamma_k - gamma_{k+1}) [[ k < M ]] )
  //           - \sum_{k=0}^M [[ gamma_k < gamma_min ]] 2 (gamma_k - gamma_min)/Delta_gamma^2
  //           + (-alpha + beta * exp(-gamma_bar)) / (M+1).
  //
  //       = + \sum_{c=0}^{C-1} (1/2) Delta (k_c (k_c-1) / N_c) (del log(N_c) / del gamma_k)
  //           - \sum_{i inner node} [del log(N(t)) / del gamma_k]_{t = t_i}.
  //           - tau (  (gamma_k - gamma_{k-1}) [[ k > 0 ]]
  //                  + (gamma_k - gamma_{k+1}) [[ k < M ]] )
  //           - \sum_{k=0}^M [[ gamma_k < gamma_min ]] 2 (gamma_k - gamma_min)/Delta_gamma^2
  //           + (-alpha + beta * exp(-gamma_bar)) / (M+1).
  //
  // In the first sum, only a few terms are non-zero for a given k: these are the cells
  // that overlap with Pop_model::support_of_d_log_N_d_gamma.  The key factors
  // are then given by Pop_model::d_log_int_N_d_gamma
  // and Pop_model::d_log_N_d_gamma, respectively.

  // TODO: The code below could be significantly optimized:
  // - mutating population models in-place to remove allocations
  // - replacing `sum_{i inner} 1/N(t_i)` in the coalescent prior by `sum_c (1/N_c)^{n_c},
  //   where n_c is the number of tips in interval `k`.
  // - merging the position half-steps of consecutive steps
  // - identifying k_min = the largest k where x_k < t_root,
  //   evolving the pop curve just for k_min <= k <= M, then extending the pop curve down
  //   to k = 0 by Gibbs sampling.
 
  const Pop_model& raw_pop_model = *pop_model_;
  CHECK(typeid(raw_pop_model) == typeid(Skygrid_pop_model));
  auto old_pop_model = std::static_pointer_cast<const Skygrid_pop_model>(pop_model_);
  auto new_pop_model = old_pop_model;

  auto M = old_pop_model->M();

  auto Delta = coalescent_prior_.t_step();
  const auto& k_c = coalescent_prior_.k_bars();
  const auto& N_c = coalescent_prior_.popsize_bars();
  auto C = static_cast<int>(std::ssize(k_c));
  auto tau = skygrid_tau_;

  // With the exact Kingman correction on, U_coal is the exact density rather than the cell prior.
  // The genealogy does not change inside this move, so its event intervals are built once and the
  // whole trajectory -- values, forces and the final acceptance -- reads the exact density off them.
  // The cost of one evaluation is then linear in the number of nodes plus knots and does not depend
  // on the cell count of the coalescent grid at all, so the grid is refreshed only once, at the end.
  auto exact_events = std::optional<Exact_coalescent_events>{};
  if (exact_coalescent_correction_) { exact_events = make_skygrid_exact_events(); }

  // real-space "positions" and "momenta"
  auto gamma_k = std::vector<double>(M+1, 0.0);
  auto p_k = std::vector<double>(M+1, 0.0);

  // Count number of coalescences in each Skygrid interval
  // (intervals with more coalescences get assigned a higher mass, which slows them down)
  auto c_k = std::vector<double>(M+1, 0.0);
  for (const auto& node : index_order_traversal(tree_)) {
    if (not tree_.at(node).is_tip()) {
      auto t = tree_.at(node).t;
      auto node_k = std::clamp(old_pop_model->interval_containing_t(t), 0, M);
      c_k[node_k] += 1.0;  // Should be accurate up to 2^52 coalescences...
    }
  }

  // masses of each gamma_k that roughly equalize angular frequencies normal modes to "1"
  auto m_k = std::vector<double>(M+1, 0.0);
  auto inv_m_k = std::vector<double>(M+1, 0.0);       // inverse masses
  for (auto k = 0; k <= M; ++k) {
    m_k[k] = (k > 0 ? tau : 0.0) + (k < M ? tau : 0.0) + c_k[k];
    inv_m_k[k] = 1.0 / m_k[k];
  }

  // components of forces
  auto f_k = std::vector<double>(M+1, 0.0);
  
  // Helper functions to calculate intermediate quantitites
  auto calc_K = [&]() -> double {
    auto K = 0.0;
    for (auto k = 0; k <= M; ++k) {
      K += 0.5 * std::pow(p_k[k], 2) * inv_m_k[k];
    }
    return K;
  };
  auto calc_U_prior_from_gamma_k_s = [&]() -> double {
    auto U_prior = 0.0;
    for (auto k = 1; k <= M; ++k) {  // Note: k == 0 excluded!
      U_prior += std::pow(gamma_k[k] - gamma_k[k-1], 2);
    }
    U_prior *= 0.5 * tau;

    if (skygrid_low_gamma_barrier_enabled_) {
      // Strong lower bound on gamma_k's: See comments in calc_cur_log_other_priors().
      for (auto k = 0; k <= M; ++k) {
        if (gamma_k[k] < skygrid_low_gamma_barrier_loc_) {
          auto excess = skygrid_low_gamma_barrier_loc_ - gamma_k[k];
          U_prior += std::pow(excess / skygrid_low_gamma_barrier_scale_, 2);
        }
      }
    }

    // InvGamma(alpha, beta) prior on N_bar = exp(gamma_bar)
    //   U_invgamma = alpha * gamma_bar + beta * exp(-gamma_bar)
    {
      auto gamma_bar = 0.0;
      for (auto k = 0; k <= M; ++k) {
        gamma_bar += gamma_k[k];
      }
      gamma_bar /= (M + 1);
      U_prior += skygrid_inv_nbar_prior_alpha_ * gamma_bar
                 + skygrid_inv_nbar_prior_beta_ * std::exp(-gamma_bar);
    }

    return U_prior;
  };

  auto update_new_pop_model_from_gamma_k_s = [&]() -> void {
    new_pop_model = std::make_shared<Skygrid_pop_model>(
        old_pop_model->x(), gamma_k, old_pop_model->type());
  };

  // The coalescent grid's cell populations only have to be refreshed when the cell prior is the
  // target.  `grid_touched` records whether they were, so that an abandoned trajectory restores
  // them if and only if they changed.
  auto grid_touched = false;
  auto refresh_grid_for_new_pop_model = [&]() -> void {
    coalescent_prior_.pop_model_changed(new_pop_model);
    grid_touched = true;
  };

  // U_coal of the target: the exact Kingman density with the correction on, the cell prior without
  // it.  The cell prior reads the grid, so it needs `refresh_grid_for_new_pop_model` first; the
  // exact density reads the event intervals and does not touch the grid.
  auto calc_U_coal_from_new_pop_model = [&]() -> double {
    if (exact_events) { return -exact_events->calc_log_prior(*new_pop_model); }
    return -calc_cur_log_coalescent_prior();
  };

  // Calculate which tips and `k`s have non-zero d_log_N_d_gamma(t_tip, k); the exact path does not use them
  auto k_2_relevant_tips = std::vector<std::vector<Node_index>>{};
  for (auto k = 0; k <= M && not exact_events; ++k) {
    auto relevant_tips = std::vector<Node_index>{};
    auto [t_min, t_max] = new_pop_model->support_of_d_log_N_d_gamma(k);
    for (const auto& node : index_order_traversal(tree_)) {
      if (not tree_.at(node).is_tip()) {
        if (t_min <= tree_.at(node).t && tree_.at(node).t <= t_max) {
          relevant_tips.push_back(node);
        }
      }
    }
    k_2_relevant_tips.push_back(std::move(relevant_tips));
  }

  auto calc_f_k_s_from_gamma_k_s = [&]() -> void {

    auto t_min_coal = coalescent_prior_.cell_lbound(0);
    auto t_max_coal = coalescent_prior_.cell_ubound(C-1);

    if (exact_events) {
      // U_coal = -log P_exact, so the coalescent part of f_k = -del U / del gamma_k is exactly
      // + d(log P_exact) / d gamma_k, which covers both the rate integrals and the sum over the
      // coalescences of log N(t_i).  The two cell-based loops below replace it when the correction
      // is off; they are the same two terms evaluated on the grid instead of on the events.
      std::ranges::fill(f_k, 0.0);
      exact_events->add_d_log_prior_d_gamma(*new_pop_model, f_k);
    }

    for (auto k = 0; k <= M; ++k) {
      if (not exact_events) {
        f_k[k] = 0.0;

        // Careful: support can go down to -inf for k = 0, and up to +inf for k = M
        // (for staircase model, t_min = y_{k-1} and t_max = y_k, defined in the comment above)
        auto [t_min, t_max] = new_pop_model->support_of_d_log_N_d_gamma(k);

        // And careful: support can be fully outside range of coalescent prior cells
        auto c_min = (t_min < t_min_coal) ? 0   : std::clamp(coalescent_prior_.cell_for(t_min), 0, C-1);
        auto c_max = (t_max > t_max_coal) ? C-1 : std::clamp(coalescent_prior_.cell_for(t_max), 0, C-1);

        for (auto c = c_min; c <= c_max; ++c) {
          auto a = coalescent_prior_.cell_lbound(c);
          auto b = coalescent_prior_.cell_ubound(c);
          f_k[k] +=
              0.5 * Delta * k_c[c] * (k_c[c] - 1.0) / N_c[c]
              * new_pop_model->d_log_int_N_d_gamma(a, b, k);
        }

        // The loop below has the same effect as this one that's commented out,
        // but, across all knots k, executes in O(N) time instead of O(N*M) time.
        //
        // for (const auto& node : index_order_traversal(tree_)) {
        //   if (not tree_.at(node).is_tip()) {
        //     f_k[k] -= new_pop_model->d_log_N_d_gamma(tree_.at(node).t, k);
        //   }
        // }
        //
        for (const auto& node : k_2_relevant_tips[k]) {
          f_k[k] -= new_pop_model->d_log_N_d_gamma(tree_.at(node).t, k);
        }
      }

      if (k > 0) {
        f_k[k] -= tau * (gamma_k[k] - gamma_k[k-1]);
      }
      if (k < M) {
        f_k[k] -= tau * (gamma_k[k] - gamma_k[k+1]);
      }

      if (skygrid_low_gamma_barrier_enabled_) {
        // Strong lower bound on gamma_k's: See comments in calc_cur_log_other_priors().
        if (gamma_k[k] < skygrid_low_gamma_barrier_loc_) {
          auto excess = skygrid_low_gamma_barrier_loc_ - gamma_k[k];
          f_k[k] += 2 * excess / std::pow(skygrid_low_gamma_barrier_scale_, 2);
        }
      }
    }

    // InvGamma(alpha, beta) prior on N_bar = exp(gamma_bar): force on each gamma_k
    //   f_k_invgamma = (-alpha + beta * exp(-gamma_bar)) / (M+1)
    {
      auto gamma_bar = 0.0;
      for (auto k = 0; k <= M; ++k) {
        gamma_bar += gamma_k[k];
      }
      gamma_bar /= (M + 1);
      auto f_invgamma = (-skygrid_inv_nbar_prior_alpha_
                         + skygrid_inv_nbar_prior_beta_ * std::exp(-gamma_bar))
                        / (M + 1);
      for (auto k = 0; k <= M; ++k) {
        f_k[k] += f_invgamma;
      }
    }
  };

  
  // Start of Leapfrog integrator
  constexpr auto debug_hmc = false;

  // Initial "positions" and "momenta"
  for (auto k = 0; k <= M; ++k) {
    gamma_k[k] = old_pop_model->gamma(k);
    p_k[k] = absl::Gaussian(bitgen_, 0.0, std::sqrt(m_k[k]));
  }
  
  auto old_K = calc_K();
  auto old_U_prior = calc_U_prior_from_gamma_k_s();
  auto old_U_coal = -(log_coalescent_prior_ + log_coal_exact_correction_);  // the target's coalescent term
  auto old_H = old_K + old_U_prior + old_U_coal;

  if (debug_hmc) {
    // Debugging
    std::cerr << absl::StrFormat(
        "Initial:       K = %10.1f, U_prior = %10.1f, U_coal = %10.1f, H = %10.1f\n",
        old_K, old_U_prior, old_U_coal, old_H);
  }

  // Abandon the trajectory and leave the state as it was.  Used by the guards below; like them, it
  // is applied symmetrically between the forward and the reverse trajectory, so no trajectory that
  // completes can have passed through a guarded state and the acceptance region stays symmetric.
  auto abandon_trajectory = [&](const char* why) -> void {
    if (debug_hmc) {
      std::cerr << "Rejecting Skygrid HMC because " << why << "\n";
    }
    pop_model_ = old_pop_model;
    if (grid_touched) { coalescent_prior_.pop_model_changed(old_pop_model); }
  };

  // A knot value outside the representable range has to be caught before it reaches the population
  // model, which would otherwise fail a check and abort the process.  Such values are reachable: when
  // `tau` is small the GMRF prior itself admits excursions of order 1/sqrt(tau) in gamma_k.  The guards
  // are written so that a NaN fails them, which `x > bound` would not do.
  //
  // exp(gamma_k) overflows above gamma_k ~ 710 and underflows to zero below gamma_k ~ -745, and a cell
  // whose population is infinite or zero breaks the partitioned sampler: the auxiliary lineage counts
  // of `Very_scalable_coalescent_prior_part` are drawn with a standard deviation of
  // sqrt(N_c / (parts * t_step)) (`core/very_scalable_coalescent.cpp:205`), and that path -- unlike
  // `Scalable_coalescent_prior::pop_model_changed` -- has no floor for a vanishing population, so its
  // partial coalescent prior becomes a NaN.  Trajectories through such a curve are abandoned, on the
  // same symmetry argument as the kinetic-energy guard: no trajectory that completes has passed
  // through one, so the chain explores the posterior restricted to representable population curves,
  // exactly as the low-population barrier restricts it from below.  The bound leaves a decade of
  // margin, so a cell of any width down to 1e-6 time units keeps a strictly positive, finite integral.
  auto gammas_are_representable = [&]() -> bool { return skygrid_gammas_are_representable(gamma_k); };

  // Reject outright if initial momenta are outrageously high (see comments in analogous check mid-loop below)
  if (not (calc_K() <= (100.0 * (M+1)))) {
    abandon_trajectory("its initial K is too high or not finite");
    return;
  }

  // Position Verlet algorithm:
  //
  //    gamma_k(t + dt/2) = gamma_k(t)        + (dt/2) (p_k(   t    ) / m_k),
  //        p_k(t + dt)   =     p_k(t)        +   dt    f_k(t + dt/2)
  //    gamma_k(t + dt)   = gamma_k(t + dt/2) + (dt/2) (p_k( t + dt ) / m_k).
  //
  // For clarity, we don't try to merge the second position update of one step with
  // the first position update of the next step; this isn't the speed bottleneck
  const auto dt = absl::Exponential(bitgen_, 1.0 / (2 * std::numbers::pi / 100.0));

  // RHMC, mean 25 steps
  const auto num_steps = 25;

  for (auto step = 0; step != num_steps; ++step) {

    // "Position" half-step
    for (auto k = 0; k <= M; ++k) {
      gamma_k[k] += 0.5 * dt * p_k[k] * inv_m_k[k];
    }
    if (not gammas_are_representable()) {
      abandon_trajectory("a knot value left the representable range");
      return;
    }
    update_new_pop_model_from_gamma_k_s();
    if (not exact_events) { refresh_grid_for_new_pop_model(); }  // Updates N_c

    // Force calculation
    calc_f_k_s_from_gamma_k_s();

    if (skygrid_hmc_force_check_enabled_) {
      // Check the analytic forces against a central finite difference of the same potential.
      auto d_gamma = skygrid_hmc_force_check_step_;
      for (auto k = 0; k <= M; ++k) {
        auto old_gamma_k = gamma_k[k];

        gamma_k[k] = old_gamma_k + d_gamma;
        update_new_pop_model_from_gamma_k_s();
        if (not exact_events) { refresh_grid_for_new_pop_model(); }
        auto U_plus = calc_U_coal_from_new_pop_model() + calc_U_prior_from_gamma_k_s();

        gamma_k[k] = old_gamma_k - d_gamma;
        update_new_pop_model_from_gamma_k_s();
        if (not exact_events) { refresh_grid_for_new_pop_model(); }
        auto U_minus = calc_U_coal_from_new_pop_model() + calc_U_prior_from_gamma_k_s();

        auto slow_f_k = -(U_plus - U_minus) / (2 * d_gamma);
        if (std::isfinite(slow_f_k) && std::isfinite(f_k[k])) {
          auto scale = std::max({1.0, std::abs(f_k[k]), std::abs(slow_f_k)});
          auto discrepancy = std::abs(slow_f_k - f_k[k]) / scale;

          // The resolution of this comparison: a relative 1e-4 of the force's own scale, or the
          // round-off floor of the central difference, whichever is larger.  See the comment on
          // `skygrid_hmc_max_force_discrepancy_over_resolution`.
          auto fd_floor = std::numeric_limits<double>::epsilon()
              * std::max(std::abs(U_plus), std::abs(U_minus)) / d_gamma;
          auto resolution = std::max(1e-4 * scale, fd_floor);
          skygrid_hmc_max_force_over_resolution_ = std::max(
              skygrid_hmc_max_force_over_resolution_,
              std::abs(slow_f_k - f_k[k]) / resolution);

          if (discrepancy > skygrid_hmc_max_force_discrepancy_) {
            skygrid_hmc_max_force_discrepancy_ = discrepancy;
            skygrid_hmc_worst_force_analytic_ = f_k[k];
            skygrid_hmc_worst_force_numeric_ = slow_f_k;
            skygrid_hmc_worst_force_gamma_ = old_gamma_k;
            skygrid_hmc_worst_force_min_gamma_ = *std::ranges::min_element(gamma_k);
          }
          ++skygrid_hmc_force_checks_;
        }

        gamma_k[k] = old_gamma_k;
      }

      // Return to original gamma_k's
      update_new_pop_model_from_gamma_k_s();
      if (not exact_events) { refresh_grid_for_new_pop_model(); }
    }

    // "Momentum" full-step
    for (auto k = 0; k <= M; ++k) {
      p_k[k] += dt * f_k[k];
    }

    // Sanity check: if kinetic energy starts exploding, reject move prematurely
    // (numerics say this is simply going to crash).
    // At equilibrium, K =~ (M+1) / 2.
    // To ensure detailed balance, we also apply this rejection criteria at the very beginning;
    // thus, we _never_ propose trajectories where K > 10 (M+1) at any point.
    if (not (calc_K() <= (100.0 * (M+1)))) {
      abandon_trajectory("it is blowing up: K is too high or not finite");
      return;
    }

    // "Position" half-step
    for (auto k = 0; k <= M; ++k) {
      gamma_k[k] += 0.5 * dt * p_k[k] * inv_m_k[k];
    }

    if (not gammas_are_representable()) {
      abandon_trajectory("a knot value left the representable range");
      return;
    }

    if (debug_hmc) {
      // Debugging (all of the below can go away if debug trace is not needed)
      update_new_pop_model_from_gamma_k_s();
      if (not exact_events) { refresh_grid_for_new_pop_model(); }

      auto cur_K = calc_K();
      auto cur_U_prior = calc_U_prior_from_gamma_k_s();
      auto cur_U_coal = calc_U_coal_from_new_pop_model();
      auto cur_H = cur_K + cur_U_prior + cur_U_coal;
      
      std::cerr << absl::StrFormat(
          "Post step %3d: K = %10.1f, U_prior = %10.1f, U_coal = %10.1f, H = %10.1f\n",
          step, cur_K, cur_U_prior, cur_U_coal, cur_H);
    }
  }

  update_new_pop_model_from_gamma_k_s();
  refresh_grid_for_new_pop_model();

  auto new_K = calc_K();
  auto new_U_prior = calc_U_prior_from_gamma_k_s();
  auto new_log_coalescent_cells = calc_cur_log_coalescent_prior();
  auto new_U_coal = exact_events ? -exact_events->calc_log_prior(*new_pop_model)
                                 : -new_log_coalescent_cells;
  auto new_H = new_K + new_U_prior + new_U_coal;

  auto log_metropolis = old_H - new_H;  // HMC => this should be close to 0.0

  // Defend against horrible NaN's and overflow errors
  auto something_blew_up = false;
  for (auto k = 0; k <= M; ++k) {
    if (std::isnan(gamma_k[k])) {
      something_blew_up = true;
    }
  }
  if (std::isnan(log_metropolis) || not std::isfinite(new_U_coal)) {
    something_blew_up = true;
  }
  if (something_blew_up && debug_hmc) {
    std::cerr << "About to reject because a NaN appeared somewhere\n";
  }
  
  if (not something_blew_up && (log_metropolis > 0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_metropolis))) {
    // Accept
    if (debug_hmc) {
      std::cerr << "Accept!\n";
      for (auto k = 0; k <= M; ++k) {
        std::cerr << absl::StreamFormat("* gamma_k[%2d] = %10.5f  ( at x_k[%2d] = %s)\n",
                                        k, gamma_k[k], k, to_iso_date(new_pop_model->x(k)));
      }
    }
    pop_model_ = new_pop_model;
    log_coalescent_prior_ = new_log_coalescent_cells;
    if (exact_events) { log_coal_exact_correction_ = -new_U_coal - new_log_coalescent_cells; }
    log_other_priors_ += (-new_U_prior) - (-old_U_prior);
  } else {
    // Reject
    if (debug_hmc) {
      std::cerr << "Reject!\n";
    }
    pop_model_ = old_pop_model;
    coalescent_prior_.pop_model_changed(pop_model_);
  }
}

auto Run::skygrid_gammas_zero_mode_gibbs_move() -> void {
  //
  // Amazingly, the overall size of the population is something that can be Gibbs-sampled in
  // the Skygrid model.  First, we decompose {gamma_k} into a baseline `gamma_bar` plus
  // offsets {gamma'_k} which add up to 0:
  //
  //   gamma_bar := 1/(M+1) sum_{k=0}^M gamma_k,  and
  //   gamma'_k  := gamma_k - gamma_bar
  //
  // yields
  //
  //   gamma_k = gamma_bar + gamma'_k   and   sum_{k=0}^M gamma'_k = 0.
  //
  // The GMRF and low-gamma barrier terms in U_prior do not constrain `gamma_bar` at all.
  // (The optional InvGamma(alpha, beta) prior on N_bar = exp(gamma_bar) does constrain
  // gamma_bar, but it is conjugate with the coalescent likelihood, so Gibbs sampling is
  // preserved; see below.)  U_coal's dependence on `gamma_bar` is particularly simple.
  // This is best seen with a change of coordinates:
  //
  //    {gamma_k}  ->  {I_bar, gamma'_k | k < M}  (gamma'_M excluded as it's not independent).
  //
  // Here
  //
  //   I_bar := exp(-gamma_bar).
  //
  // We first factor out I_bar from N(t) and N_c, respectively:
  //
  //   Ntwiddle(t) := N(t) I_bar,
  //   Ntwiddle_c  := N_c  I_bar.
  //
  // Note that this makes Ntwiddle(t) and Ntwiddle_c a function purely of {gamma'_k | k < M},
  // and so they are both independent of I_bar.  Conversely, I_bar is by construction
  // independent of {gamma'_k | k < M}.
  //
  // We then write U_coal in terms of I_bar and {gamma'_k | k < M}:
  //
  //                     +---------------------- B ------------------------+
  //                    /                                                   \ |
  //   U_coal = + I_bar \sum_{c=0}^{C-1} (1/2) Delta k_c (k_c-1) / Ntwiddle_c
  //            - N_inner log(I_bar) + \sum_{i inner node} log(Ntwiddle(t_i)).
  //
  // Hence, the dependence of the posterior (~ exp(-U)) on I_bar is almost a straightforward
  // Gamma distribution!  Explicitly,
  //
  //   exp[-U_coal] = I_bar^{N_inner} exp[- B I_bar] * (factors independent of I_bar)
  //
  // That means that I_bar is amenable to Gibbs sampling.  The caveat is that there are
  // Jacobian factors that modify the base result, but not by much.  First, note that an
  // intermediate change from {gamma_k} to gamma_bar & {gamma'_k | k < M} has a constant
  // Jacobian, so that
  //
  //   P({gamma_k}) d{gamma_k} =
  //       (const.) * P({gamma_bar, gamma'_k | k < M}) d{gamma_bar, gamma'_k | k < M}.
  //
  // Hence, the only difficulty comes from switching from gamma_bar to I_bar.  We have
  //
  //           I_bar = exp[ -gamma_bar ]
  //   =>     dI_bar = - exp[ -gamma_bar ] dgamma_bar
  //   => dgamma_bar = - dI_bar / I_bar
  //
  // Thus, when switching from gamma_bar to I_bar, apart from a constant factor, we gain
  // an extra factor of 1/I_bar in the posterior.
  //
  // Additionally, an InvGamma(alpha, beta) prior on N_bar = exp(gamma_bar) contributes
  // (in I_bar coordinates) a factor I_bar^alpha * exp(-beta * I_bar), which is conjugate.
  //
  // Combining coalescent likelihood, Jacobian, and InvGamma prior:
  //
  //   P(I_bar) dI_bar = (const.) * I_bar^{N_inner + alpha - 1} exp[-(B + beta) I_bar] dI_bar.
  //
  // Hence, we can Gibbs sample I_bar from Gamma(shape = N_inner + alpha, rate = B + beta).
  // With the default alpha=0, beta=0, this reduces to Gamma(N_inner, B).
  
  const Pop_model& raw_pop_model = *pop_model_;
  CHECK(typeid(raw_pop_model) == typeid(Skygrid_pop_model));
  auto old_pop_model = std::static_pointer_cast<const Skygrid_pop_model>(pop_model_);

  auto M = old_pop_model->M();

  auto Delta = coalescent_prior_.t_step();
  const auto& k_c = coalescent_prior_.k_bars();
  const auto& N_c = coalescent_prior_.popsize_bars();
  auto C = std::ssize(k_c);
  
  auto gamma_bar = 0.0;
  for (auto k = 0; k <= M; ++k) {
    gamma_bar += old_pop_model->gamma(k);
  }
  gamma_bar /= (M+1);
  auto I_bar = std::exp(-gamma_bar);
  
  auto N_inner = (tree_.size() - 1) / 2;

  // B is the coefficient of I_bar in U_coal, which is the coalescent term's whole dependence on the
  // zero mode.  The derivation above holds term by term for the exact Kingman density as well as for
  // the cell prior, because a uniform shift of the curve rescales every rate integral by the same
  // factor and adds the same constant to every log N(t_i):
  //
  //   A := sum_j C(k_j, 2) int_{a_j}^{b_j} dt / N(t) = I_bar sum_j C(k_j, 2) int dt / Ntwiddle(t),
  //
  // so B = A / I_bar with A read off whichever coalescent term the target uses.  With the exact
  // correction on, the move is then a Gibbs step of the exact posterior's conditional, not of the
  // cell prior's.
  auto B = 0.0;
  if (exact_coalescent_correction_) {
    B = make_skygrid_exact_events().calc_intensity_term(*old_pop_model);
  } else {
    for (auto c = 0; c < C; ++c) {
      B += 0.5 * Delta * k_c[c] * (k_c[c] - 1.0) / N_c[c];
    }
  }
  B /= I_bar;

  // WARNING: C++ calls "beta" the *scale* of the distribution, i.e., 1/rate
  auto I_bar_dist = std::gamma_distribution<double>{
    static_cast<double>(N_inner) + skygrid_inv_nbar_prior_alpha_,
    1.0 / (B + skygrid_inv_nbar_prior_beta_)};
  
  auto old_I_bar = I_bar;
  auto new_I_bar = I_bar_dist(bitgen_);
  auto delta_gamma_bar = std::log(old_I_bar / new_I_bar); // -log(new_I_bar)-(-log(old_I_bar))

  auto new_gamma_k = std::vector<double>(M+1, 0.0);
  for (auto k = 0; k <= M; ++k) {
    new_gamma_k[k] = old_pop_model->gamma(k) + delta_gamma_bar;
  }
  
  // Strong lower bound on gamma_k's: See comments in calc_cur_log_other_priors().
  auto old_log_prior_bound = 0.0;
  auto new_log_prior_bound = 0.0;

  if (skygrid_low_gamma_barrier_enabled_) {
    for (auto k = 0; k <= M; ++k) {
      if (old_pop_model->gamma(k) < skygrid_low_gamma_barrier_loc_) {
        auto excess = skygrid_low_gamma_barrier_loc_ - old_pop_model->gamma(k);
        old_log_prior_bound -= std::pow(excess / skygrid_low_gamma_barrier_scale_, 2);
      }
      if (new_gamma_k[k] < skygrid_low_gamma_barrier_loc_) {
        auto excess = skygrid_low_gamma_barrier_loc_ - new_gamma_k[k];
        new_log_prior_bound -= std::pow(excess / skygrid_low_gamma_barrier_scale_, 2);
      }
    }
  }

  auto delta_log_posterior = new_log_prior_bound - old_log_prior_bound;  // Otherwise, this is a Gibbs move

  // Reject if anything becomes a NaN, or if the proposed curve is outside the representable range.
  // An extremely small draw of I_bar sends every knot above the overflow bound of exp, where neither
  // the cell prior nor the exact density can be evaluated; the shape parameter of the draw is
  // N_inner + alpha, so this has negligible probability, but it was the one path in the Skygrid
  // moveset without such a guard.  The restriction is the same one the HMC's guard imposes: the
  // chain explores the posterior restricted to representable curves.
  auto something_blew_up = not skygrid_gammas_are_representable(new_gamma_k);
  if (std::isnan(delta_log_posterior)) {
    something_blew_up = true;
  }
  if (something_blew_up) {
    if (false) {
      std::cerr << "Rejecting zero-mode Gibbs move because a NaN appeared somewhere\n";
    }
    return;
  }
  
  auto log_metropolis = delta_log_posterior;
  if (log_metropolis >= 0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_metropolis)) {
    // Accept
    pop_model_ = std::make_shared<Skygrid_pop_model>(old_pop_model->x(), new_gamma_k, old_pop_model->type());
    coalescent_prior_.pop_model_changed(pop_model_);
    
    log_coalescent_prior_ = calc_cur_log_coalescent_prior();
    if (exact_coalescent_correction_) {
      log_coal_exact_correction_ = calc_cur_log_coalescent_exact() - log_coalescent_prior_;
    }

    // InvGamma prior on N_bar: log pi = -alpha * gamma_bar - beta * exp(-gamma_bar)
    auto old_gamma_bar = 0.0;
    auto new_gamma_bar = 0.0;
    for (auto k = 0; k <= M; ++k) {
      old_gamma_bar += old_pop_model->gamma(k);
      new_gamma_bar += new_gamma_k[k];
    }
    old_gamma_bar /= (M + 1);
    new_gamma_bar /= (M + 1);
    auto old_inv_nbar_prior = -skygrid_inv_nbar_prior_alpha_ * old_gamma_bar
                              - skygrid_inv_nbar_prior_beta_ * std::exp(-old_gamma_bar);
    auto new_inv_nbar_prior = -skygrid_inv_nbar_prior_alpha_ * new_gamma_bar
                              - skygrid_inv_nbar_prior_beta_ * std::exp(-new_gamma_bar);

    log_other_priors_ += (new_inv_nbar_prior - old_inv_nbar_prior)
                       + (new_log_prior_bound - old_log_prior_bound);
  }
}

auto Run::save_original_sequences() -> void {
  if (estd::is_debug_enabled) {
    // Horribly inefficient, but this is only used for paranoid checks in Debug builds

    // Make a copy of the original ref sequence; all sequences are encoded as overlays atop this copy
    original_ref_sequence_ = tree_.ref_sequence;
    
    for (const auto& node : index_order_traversal(tree_)) {
      original_sequences_.push_back(view_of_sequence_at(tree_, node).rebase_to(original_ref_sequence_));
      auto missing_sites = Interval_set<>{};
      missing_sites = reconstruct_missing_sites_at(tree_, node);
      original_missing_sites_all_.push_back(std::move(missing_sites));
    }
  }
}

auto Run::assert_cur_tip_sequences_compatible_with_original_ones() -> void {
  assert_tip_sequences_compatible_with_original_ones(tree_, original_sequences_, original_missing_sites_all_);
}

}  // namespace delphy
