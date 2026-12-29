#ifndef DELPHY_SUBRUN_H_
#define DELPHY_SUBRUN_H_

#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/random/bit_gen_ref.h"

#include "calibration.h"
#include "estd.h"
#include "evo_model.h"
#include "history_gibbs.h"
#include "sparse_history.h"
#include "reference_rates.h"
#include "phylo_tree.h"
#include "very_scalable_coalescent.h"
#include "sequence_overlay.h"
#include "scratch_space.h"

namespace delphy {

class Spr_trace;

// Largest factor by which one proposal of the marginal node-time move may change the root's depth
// below its oldest child.  The move needs a bound because the coalescent prior is evaluated on a grid
// that has to cover the proposed range, and an absurd proposal would allocate an absurd grid; but a
// bound that a proposal can actually reach would reject asymmetrically and break the reversibility of
// the kernel, because the reverse move from the rejected state is not rejected.  The window is
// therefore restricted to `max_marginal_node_time_window()`, which makes the bound unreachable, and
// the bound stays as a safety net that never fires.  See doc/extended/history_gibbs.md,
// section 6b.
inline constexpr auto marginal_node_time_max_depth_factor = 1e3;

// Largest half width the uniform proposal of the log of the root's depth may be given.  At or above
// this value `marginal_node_time_max_depth_factor` becomes reachable.
inline auto max_marginal_node_time_window() -> double {
  return std::log(marginal_node_time_max_depth_factor);
}

// Local move types, for acceptance diagnostics
enum class Move_kind : int {
  inner_node_displace = 0,
  tip_displace,
  branch_reform,
  subtree_slide,
  spr1,
  branch_history_gibbs,
  node_state_gibbs,
  node_time_marginal,
  ratio,
  num_kinds
};
inline constexpr auto k_num_move_kinds = static_cast<int>(Move_kind::num_kinds);

// `proposed` counts every time the move was selected, including selections that ended before a
// Metropolis-Hastings decision (for example, because the proposal fell outside its support).
// `blocked_by_fixed_topology` counts proposals discarded because accepting them would change the topology.
// `blocked_by_partition` counts proposals discarded because they would change the threshold partition of the batch.
// The last three count changes in the number of mutations of the part and are only collected while
// `Subrun::set_mutation_flux_enabled(true)`: moves that changed it, the sum of |change| and the net change.
struct Move_counts {
  int64_t proposed = 0;
  int64_t accepted = 0;
  int64_t blocked_by_fixed_topology = 0;
  int64_t blocked_by_partition = 0;
  int64_t num_muts_changed = 0;
  int64_t num_muts_abs_delta = 0;
  int64_t num_muts_net_delta = 0;
};

// Wall time spent in each local move type, and in re-identifying the calibration targets of a proposed
// topology, collected only while timing is enabled (`Subrun::set_timing_enabled`).
struct Local_move_timing {
  std::array<int64_t, k_num_move_kinds> move_nanos{};
  int64_t calibration_target_calls = 0;
  int64_t calibration_target_nanos = 0;

  auto operator+=(const Local_move_timing& that) -> Local_move_timing& {
    for (auto k = 0; k != k_num_move_kinds; ++k) { move_nanos[k] += that.move_nanos[k]; }
    calibration_target_calls += that.calibration_target_calls;
    calibration_target_nanos += that.calibration_target_nanos;
    return *this;
  }
};

inline auto nanos_since(std::chrono::steady_clock::time_point start) -> int64_t {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
}

// Keeps a threshold partition (`threshold_partition_stencil` in tree_partitioning.h) unchanged across the topology moves
// of its root part.  After a proposal, every node of the part must still be a cut point exactly when it was one: a cut
// point (a tip of the part standing for a clade) keeps a parent with more than `max_cut_tips` tips, and no other node
// gets between `min_cut_tips` and `max_cut_tips` tips below a parent with more than `max_cut_tips`.  A proposal that
// breaks this has zero density in the restricted target of the part and is rejected.  `tip_weights` gives, for every
// tip of the part, the number of tips of the whole tree it stands for: 1 at a sample, the clade size (at least
// `min_cut_tips` >= 2) at a cut point.  Parts below a cut point need no constraint.
struct Threshold_partition_constraint {
  int max_cut_tips = 0;
  int min_cut_tips = 0;
  Node_vector<int> tip_weights{};
};

// One age calibration, as seen by a partition part: the local index of the calibrated node together with
// the prior, by value, so that it stays valid while `Run` rebuilds its own calibration set.
//
// With topology moves enabled, `node` is not an identity: it is re-derived from the sample set (`tips`, or the
// root when `all_tips` is set) after every topology proposal, and a proposal on which the set is not monophyletic
// has posterior density zero.  See doc/extended/calibration_free_topology.md.
struct Local_calibration {
  Node_index node = k_no_node;
  double reference_t = 0.0;
  Age_prior prior{};
  std::vector<Node_index> tips{};  // Local indices of the leaves with calibrated samples below; empty when `all_tips`
  // Calibrated samples below each entry of `tips`, parallel to it; empty means one each.  A leaf of a partition part
  // that is a cut point stands for the whole clade below it.
  std::vector<int> tip_weights{};
  bool all_tips = false;
  bool require_monophyly = true;

  auto tip_weight(int k) const -> int { return tip_weights.empty() ? 1 : tip_weights[k]; }
  auto set_size() const -> int {
    if (tip_weights.empty()) { return static_cast<int>(std::ssize(tips)); }
    auto n = 0;
    for (auto w : tip_weights) { n += w; }
    return n;
  }

  auto age_of(double t) const -> double { return (reference_t - t) / 365.0; }
  auto log_density_at(double t) const -> double { return prior.log_density(age_of(t)); }
};

// Outcome of one proposal of the local ratio move (`Subrun::ratio_move_with`)
struct Ratio_move_result {
  bool proposed = false;  // false: the proposal fell outside the support (or was degenerate) and nothing changed
  bool accepted = false;
  int moved_nodes = 0;
  double log_jacobian = 0.0;
  double delta_log_G = 0.0;
  double delta_log_coalescent_prior = 0.0;
  double delta_log_calibration_prior = 0.0;
  double log_alpha = 0.0;
};

// How often each local move is proposed.  None of these depend on the state of the chain, so any mix with positive
// weights leaves the target distribution unchanged.
struct Local_move_mix {
  double inner_node_displace = 7.5;
  double tip_displace = 7.5;
  double branch_reform = 15.0;
  double subtree_slide = 1.0;
  double spr1 = 1.0;

  // A fraction `spr1_wide_fraction` of the SPR moves studies every region within `spr1_wide_max_muts` mutations of
  // the old attachment point; the others study those within 1 mutation.
  double spr1_wide_fraction = 0.01;
  int spr1_wide_max_muts = std::numeric_limits<int>::max();
  // Reach of the other (narrow) SPR studies, in mutations crossed from the old attachment point.
  int spr1_narrow_max_muts = 1;
  // Exponents that flatten the study weights of the narrow and the wide SPR studies.
  double spr1_narrow_annealing = 0.8;
  double spr1_wide_annealing = 0.8;

  auto operator==(const Local_move_mix& that) const -> bool = default;
};

class Subrun {
 public:
  Subrun(absl::BitGenRef bitgen, Phylo_tree tree, bool includes_run_root, Global_evo_model evo);
  Subrun(absl::BitGenRef bitgen, Phylo_tree tree, bool includes_run_root, std::shared_ptr<const Global_evo_model> evo);

  auto mcmc_sub_iteration() -> void;
  auto set_spr_trace(Spr_trace* trace) -> void { spr_trace_ = trace; }

  auto tree() const -> const Phylo_tree& { return tree_; }
  auto includes_run_root() const -> bool { return includes_run_root_; }
  auto t_max_tip() const -> double { return t_max_tip_; }
  auto set_t_max_tip(double t_max_tip) -> void { t_max_tip_ = t_max_tip; }

  // Parameters
  auto evo() const -> const Global_evo_model& { return *evo_; }
  auto set_evo(const Global_evo_model& evo) -> void { set_evo(std::make_shared<const Global_evo_model>(evo)); }
  auto set_evo(std::shared_ptr<const Global_evo_model> evo) -> void {
    evo_ = std::move(evo), given_ref_cum_Q_l_.reset(), ref_cum_Q_l_.reset(), given_state_frequencies_.reset(),
    history_sampler_.reset(), invalidate_derived_quantities();
    unit_rates_.reset();
    history_calls_ = history_build_nanos_ = history_first_nanos_ = 0;
  }

  // Supplies the two statistics of the reference sequence that take a pass over every site, computed by the caller
  // from the same reference sequence and the current `evo()`.  `set_evo` retracts them.
  auto set_ref_site_tables(std::shared_ptr<const Reference_rates> ref_cum_Q_l,
                           Partition_vector<Seq_vector<int>> state_frequencies_per_partition) -> void {
    given_ref_cum_Q_l_ = std::move(ref_cum_Q_l), given_state_frequencies_ = std::move(state_frequencies_per_partition),
    invalidate_derived_quantities(); }
  auto coalescent_prior_part() -> Very_scalable_coalescent_prior_part& { return *coalescent_prior_part_; }
  auto set_coalescent_prior_part(Very_scalable_coalescent_prior_part* coalescent_prior_part) -> void {
    coalescent_prior_part_ = coalescent_prior_part, invalidate_derived_quantities();
  }

  // Move config
  auto only_displacing_inner_nodes() const -> bool { return only_displacing_inner_nodes_; }
  auto set_only_displacing_inner_nodes(bool val) -> void { only_displacing_inner_nodes_ = val; }
  // When set, `tip_displace` is left out of the move mix if no tip of this part can move in time
  // (every tip has t_min == t_max), because that move then returns before touching the state or the
  // random stream beyond the choice of the tip: it is the identity kernel.
  auto skip_fixed_tip_moves() const -> bool { return skip_fixed_tip_moves_; }
  auto set_skip_fixed_tip_moves(bool val) -> void { skip_fixed_tip_moves_ = val; }

  // Mix of the local moves; see Local_move_mix.
  auto local_move_mix() const -> const Local_move_mix& { return local_move_mix_; }
  auto set_local_move_mix(const Local_move_mix& val) -> void { local_move_mix_ = val; }
  // Multiplies the width of the Gaussian proposal for the time of the root of the whole tree.
  auto root_displace_scale_factor() const -> double { return root_displace_scale_factor_; }
  auto set_root_displace_scale_factor(double val) -> void { root_displace_scale_factor_ = val; }
  auto topology_moves_enabled() const -> bool { return topology_moves_enabled_; }
  auto set_topology_moves_enabled(bool val) -> void { topology_moves_enabled_ = val; }

  // Relaxed-clock rate multipliers of this part, indexed by the node at the lower end of the branch (the entry at
  // the part's own root belongs to a branch that is not in this part and is kept at one).  Empty, the default,
  // means a strict clock and leaves every calculation below bit for bit what it was.  `Run::repartition` writes
  // them; the local moves read them and never change them (the multipliers move only in a global step).
  auto branch_rates() const -> const Node_vector<double>& { return rho_; }
  auto set_branch_rates(Node_vector<double> rho) -> void {
    rho_ = std::move(rho);
    invalidate_derived_quantities();
  }
  auto relaxed_clock_enabled() const -> bool { return not rho_.empty(); }

  // Weight of each single-site history Gibbs update in the local move mix, relative to the existing
  // weights of 7.5 for the node-time moves, 15 for the branch reform and 1 each for the subtree slide
  // and the SPR.  Zero, the default, leaves the mix and the random number stream exactly as they were.
  auto set_history_storage(History_storage storage) -> void { history_storage_ = storage; }
  auto history_storage() const -> History_storage { return history_storage_; }
  auto set_history_profile(History_profile profile) -> void { history_profile_ = profile; }
  auto has_history_sampler() const -> bool { return history_sampler_.has_value(); }
  auto history_model_copied() const -> bool {
    return history_sampler_ && history_sampler_->evo().nu_l.data() != evo_->nu_l.data();
  }
  auto history_scan() const -> History_scan { return history_sampler_ ? history_sampler_->scan : History_scan{}; }
  auto history_calls() const -> int64_t { return history_calls_; }
  auto history_first() const -> Move_kind { return history_first_; }
  auto history_build_nanos() const -> int64_t { return history_build_nanos_; }
  auto history_first_nanos() const -> int64_t { return history_first_nanos_; }
  auto set_history_mode(History_mode mode) -> void { history_mode_ = mode; }
  auto history_mode() const -> History_mode { return history_mode_; }
  auto sparse_stats() const -> const std::array<Sparse_stats, 2>& { return sparse_stats_; }
  auto history_gibbs_weight() const -> double { return history_gibbs_weight_; }
  auto set_history_gibbs_weight(double val) -> void { history_gibbs_weight_ = val; }
  // How many sites one such update visits.  The sites are drawn uniformly and independently of the
  // current history, so the update stays a random-scan Gibbs step whatever this is.
  auto history_gibbs_sites_per_move() const -> int { return history_gibbs_sites_per_move_; }
  auto set_history_gibbs_sites_per_move(int val) -> void { history_gibbs_sites_per_move_ = val; }
  // Weight of the locally marginalized node-time move, which integrates the histories of the
  // branches incident on a node out, moves the node without reference to the mutation times that
  // otherwise bound it, and draws the histories back from their exact conditional.  Zero by default.
  auto marginal_node_time_weight() const -> double { return marginal_node_time_weight_; }
  auto set_marginal_node_time_weight(double val) -> void { marginal_node_time_weight_ = val; }
  // Half width of the uniform proposal of the log of the root's depth below its oldest child.
  auto marginal_node_time_window() const -> double { return marginal_node_time_window_; }
  auto set_marginal_node_time_window(double val) -> void { marginal_node_time_window_ = val; }
  // Weight of the local ratio move (doc/extended/ratio_moves.md, section 3) in the local move mix.  Zero, the
  // default, leaves the mix and the random number stream exactly as they were.
  auto ratio_move_weight() const -> double { return ratio_move_weight_; }
  auto set_ratio_move_weight(double val) -> void { ratio_move_weight_ = val; }
  // Half width of the uniform proposal of the moved node's coordinate (logit of its ratio, or log of the root's
  // height above its anchor).
  auto ratio_move_window() const -> double { return ratio_move_window_; }
  auto set_ratio_move_window(double val) -> void { ratio_move_window_ = val; }
  // Whether the calibrated nodes of this part other than the root of the whole tree are anchors of the ratio move
  auto ratio_move_anchor_calibrated() const -> bool { return ratio_move_anchor_calibrated_; }
  auto set_ratio_move_anchor_calibrated(bool val) -> void { ratio_move_anchor_calibrated_ = val; }
  // One proposal of the local ratio move at the inner node `v` (not an anchor) with step `u`, accepted when
  // log alpha >= `log_uniform`.  For tests; the move mix draws v, u and the uniform itself.
  auto ratio_move_with(Node_index v, double u, double log_uniform) -> Ratio_move_result;
  // Whether the ratio move keeps the age of `node` (and of everything below it) fixed
  auto is_ratio_anchor(Node_index node) const -> bool;

  // Age calibrations whose node can move inside this part.  Calibrated nodes that are cut points are
  // frozen for the whole local batch and are deliberately not listed here; `Run` keeps their constant
  // contribution.  See doc/extended/calibration.md, section 6.
  auto calibrations() const -> const std::vector<Local_calibration>& { return calibrations_; }
  // The calibration term depends only on node times, so it is kept up to date eagerly here and
  // incrementally inside the moves; it never needs the rest of the derived quantities.
  // `leaf_sample_counts` gives the samples of the whole tree below every leaf of this part (one for a sample, the
  // clade size for a cut point); empty means one per leaf.  It is only used to test monophyly.
  auto set_calibrations(std::vector<Local_calibration> calibrations, Node_vector<int> leaf_sample_counts = {}) -> void;

  // With topology moves, the targets are re-identified after every topology proposal.  Incrementally (the default),
  // per-node counts of calibrated samples are kept up to date along the two ancestor paths that a regraft changes,
  // and the MRCA is found by walking from the previous target, in O(depth) per calibration; otherwise by a full
  // post-order traversal, in O(nodes) per calibration.  Both give the same targets.
  auto incremental_calibration_targets() const -> bool { return incremental_calibration_targets_; }
  auto set_incremental_calibration_targets(bool incremental) -> void;

  // Set on the root part of a threshold partition, and only there; see `Threshold_partition_constraint`.
  auto set_threshold_partition_constraint(std::optional<Threshold_partition_constraint> constraint) -> void;
  auto has_threshold_partition_constraint() const -> bool { return threshold_constraint_.has_value(); }
  // Whether the current tree satisfies the constraint everywhere (true without one).  Checks every node.
  auto satisfies_threshold_partition_constraint() const -> bool;

  // Move diagnostics
  auto move_counts() const -> const std::array<Move_counts, k_num_move_kinds>& { return move_counts_; }
  auto reset_move_counts() -> void { move_counts_ = {}; }
  auto timing_enabled() const -> bool { return timing_enabled_; }
  auto set_timing_enabled(bool enabled) -> void { timing_enabled_ = enabled; }
  auto mutation_flux_enabled() const -> bool { return mutation_flux_enabled_; }
  auto set_mutation_flux_enabled(bool enabled) -> void { mutation_flux_enabled_ = enabled; }
  // Mutations on the branches of the part (the deltas above the part's root are not mutations of the part)
  auto count_part_mutations() const -> int64_t;
  auto timing() const -> const Local_move_timing& { return timing_; }
  auto reset_timing() -> void { timing_ = {}; }

  // Efficiency diagnostics of the history Gibbs updates: an acceptance rate says nothing about a
  // Gibbs step, so what is counted instead is how much history actually moved.
  auto history_gibbs_stats() const -> const History_gibbs_stats& { return history_gibbs_stats_; }
  auto reset_history_gibbs_stats() -> void { sparse_stats_ = {}; history_gibbs_stats_ = {}; }

  // Derived quantities
  auto log_G() const -> double {
    return validate_derived_quantities(), log_G_; }
  auto state_frequencies_of_ref_sequence_per_partition() const -> const Partition_vector<Seq_vector<int>>& {
    return validate_derived_quantities(), state_frequencies_of_ref_sequence_per_partition_; }
  auto lambda_i() const -> const Node_vector<double>& {
    return validate_derived_quantities(), lambda_i_; }
  auto ref_cum_Q_l() const -> Rate_view {
    return validate_derived_quantities(), *ref_cum_Q_l_;
  }
  auto num_sites_missing_at_every_node() const -> const Node_vector<int>& {
    return validate_derived_quantities(), num_sites_missing_at_every_node_; }
  auto log_augmented_coalescent_prior() const -> double {
    return validate_derived_quantities(), log_augmented_coalescent_prior_; }
  auto log_calibration_prior() const -> double { return log_calibration_prior_; }
  
  auto calc_cur_state_frequencies_of_ref_sequence_per_partition() const -> Partition_vector<Seq_vector<int>>;
  auto calc_cur_ref_cum_Q_l() const -> std::vector<double>;
  auto calc_cur_lambda_i(Rate_view ref_cum_Q_l) const -> Node_vector<double>;
  auto calc_cur_log_G(
      const Node_vector<double>& lambda_i,
      const Partition_vector<Seq_vector<int>>& state_frequencies_of_ref_sequence_per_partition) const
      -> double;
  auto calc_cur_num_sites_missing_at_every_node() const -> Node_vector<int>;
  auto calc_cur_log_augmented_coalescent_prior() const -> double;
  auto calc_cur_log_calibration_prior() const -> double;
  
  auto invalidate_derived_quantities() -> void { derived_quantities_valid_ = false; }
  auto validate_derived_quantities() const -> void {
    if (not derived_quantities_valid_) {
      recalc_derived_quantities();
      derived_quantities_valid_ = true;
    }
  }

  // Debug support
  auto set_original_sequences(
      Node_vector<Sequence_overlay> original_sequences,
      Node_vector<Interval_set<>> original_missing_sites_all)
      -> void {
    CHECK(estd::is_debug_enabled) << "We only track tip sequences in debug builds";
    original_sequences_ = std::move(original_sequences);
    original_missing_sites_all_ = std::move(original_missing_sites_all);
  }
  auto assert_cur_tip_sequences_compatible_with_original_ones() -> void;
  
 private:
  friend class Spr_trace;
  friend struct Kernel_test_peer;
  friend struct Spr_experiment;
  Spr_trace* spr_trace_ = nullptr;

  absl::BitGenRef bitgen_;
  Phylo_tree tree_;
  bool includes_run_root_;
  double t_max_tip_ = std::numeric_limits<double>::quiet_NaN();

  // Parameters
  std::shared_ptr<const Global_evo_model> evo_;
  std::shared_ptr<const Reference_rates> given_ref_cum_Q_l_;
  std::optional<Partition_vector<Seq_vector<int>>> given_state_frequencies_;
  Very_scalable_coalescent_prior_part* coalescent_prior_part_;

  // Move config
  bool only_displacing_inner_nodes_ = false;
  bool topology_moves_enabled_ = true;
  Node_vector<double> rho_{};
  bool skip_fixed_tip_moves_ = false;
  Local_move_mix local_move_mix_{};
  double root_displace_scale_factor_ = 1.0;
  friend class Run;
  std::optional<bool> unit_rates_;
  History_storage history_storage_ = History_storage::copy;
  History_profile history_profile_ = History_profile::off;
  Move_kind history_first_{};
  int64_t history_calls_{};
  int64_t history_build_nanos_{};
  int64_t history_first_nanos_{};
  History_mode history_mode_ = History_mode::off;
  std::array<Sparse_stats, 2> sparse_stats_{};
  double history_gibbs_weight_ = 0.0;
  int history_gibbs_sites_per_move_ = 1;
  double marginal_node_time_weight_ = 0.0;
  double marginal_node_time_window_ = 0.5;
  double ratio_move_weight_ = 0.0;
  double ratio_move_window_ = 0.5;
  bool ratio_move_anchor_calibrated_ = false;
  History_gibbs_stats history_gibbs_stats_{};
  std::optional<Site_history_sampler> history_sampler_;
  mutable int has_movable_tip_ = -1;  // -1 unknown, 0 no, 1 yes; tip bounds never change in a Subrun
  std::array<Move_counts, k_num_move_kinds> move_counts_{};
  bool timing_enabled_ = false;
  bool mutation_flux_enabled_ = false;
  Local_move_timing timing_{};
  std::vector<Local_calibration> calibrations_;
  Node_vector<int> leaf_sample_counts_;  // Empty means one sample per leaf
  bool incremental_calibration_targets_ = true;
  // With incremental targets and calibrations that follow the topology: the samples of the whole tree below every
  // node, and for every calibration the calibrated samples below every node.  Empty otherwise.
  Node_vector<int> samples_below_;
  std::vector<Node_vector<int>> calibrated_below_;
  std::optional<Threshold_partition_constraint> threshold_constraint_;
  Node_vector<int> clade_tips_;  // With a threshold constraint: tips of the whole tree below every node
  bool move_accepted_ = false;
  bool move_blocked_ = false;
  bool move_blocked_by_partition_ = false;

  // Derived quantities
  mutable bool derived_quantities_valid_{false};
  mutable double log_G_{std::numeric_limits<double>::quiet_NaN()};
  mutable Partition_vector<Seq_vector<int>> state_frequencies_of_ref_sequence_per_partition_{};
  mutable Node_vector<double> lambda_i_{};
  mutable std::shared_ptr<const Reference_rates> ref_cum_Q_l_{};
  mutable Node_vector<int> num_sites_missing_at_every_node_{};
  mutable double log_augmented_coalescent_prior_{std::numeric_limits<double>::quiet_NaN()};
  mutable double log_calibration_prior_{0.0};
  
  auto recalc_derived_quantities() const -> void;
  auto check_derived_quantities() const -> void;

  // Debug support
  Node_vector<Sequence_overlay> original_sequences_;  // Only nonempty in debug builds!
  Node_vector<Interval_set<>> original_missing_sites_all_; // Only nonempty in debug builds!

  // Calibration support
  // Sum of the calibration log densities at `node` for the given node time; 0 if `node` is not calibrated.
  auto calc_log_calibration_prior_at(Node_index node, double t) const -> double;
  // log density difference of moving `node` from `t_old` to `t_new`; -infinity if `t_new` is outside a
  // hard bound.  The current state is always inside every support, so this is never inf - inf.
  auto calc_delta_log_calibration_prior(Node_index node, double t_old, double t_new) const -> double;
  // Intersection of the hard supports of the calibrations at `node`, as node times in days.
  auto calibration_t_bounds(Node_index node) const -> std::pair<double, double>;
  // Whether calibration targets must be re-identified after a topology proposal.
  auto calibration_targets_follow_topology() const -> bool {
    return topology_moves_enabled_ && not calibrations_.empty(); }
  // The MRCA of every calibration's sample set in the current tree, parallel to `calibrations_`.  Returns false
  // if some sample set is not monophyletic.
  auto find_calibration_targets(std::vector<Node_index>& nodes) const -> bool;
  // Same, storing the targets in `calibrations_`; leaves them unchanged and returns false if a set is not monophyletic.
  auto rebind_calibrations() -> bool;
  // Full calibration log density of the current tree with freshly identified targets; -infinity if a sample set
  // is not monophyletic or a target lies outside its hard support.  Updates the bindings as a side effect.
  auto calc_rebound_log_calibration_prior() -> double;
  auto save_calibration_nodes() const -> std::vector<Node_index>;
  auto restore_calibration_nodes(const std::vector<Node_index>& nodes) -> void;
  auto leaf_samples(Node_index leaf) const -> int { return leaf_sample_counts_.empty() ? 1 : leaf_sample_counts_[leaf]; }
  // Incremental targets: (re)builds the counts from scratch, or clears them when they are not needed
  auto init_calibration_counts() -> void;
  auto calc_cur_calibration_counts(Node_vector<int>& samples_below, std::vector<Node_vector<int>>& calibrated_below) const
      -> void;
  // After the subtree above `X` has been regrafted, with `P` its (moved) parent and `S` the node P was taken away
  // from (or put back above): recomputes the counts on the ancestor paths of P and of S's parent
  auto refresh_calibration_counts_after_regraft(Node_index P, Node_index S) -> void;
  auto find_calibration_targets_incrementally(std::vector<Node_index>& nodes) const -> bool;

  // Threshold partition support.  After the subtree above `X` has been regrafted, with `P` its (moved) parent and
  // `S` the node P was taken away from (or put back above), `refresh_clade_tips_after_regraft` brings `clade_tips_` up
  // to date and `threshold_partition_holds_after_regraft` says whether the constraint still holds.  Both do nothing,
  // and the latter returns true, without a constraint.
  auto refresh_clade_tips_after_regraft(Node_index P, Node_index S) -> void;
  auto threshold_partition_holds_after_regraft(Node_index P, Node_index S) const -> bool;
  auto threshold_partition_holds_at(Node_index node) const -> bool;

  // Move support
  auto pick_random_node() -> Node_index;
  auto pick_random_inner_node() -> Node_index;
  auto pick_random_tip() -> Node_index;

  // Moves
  auto inner_node_displace_move() -> void;
  auto has_movable_tip() const -> bool;
  auto tip_displace_move() -> void;
  auto branch_reform_move() -> void;
  auto subtree_slide_move() -> void;
  auto branch_history_gibbs_move() -> void;
  auto node_state_gibbs_move() -> void;
  auto node_time_marginal_move() -> void;
  auto ratio_move() -> void;
  // The per-partition bridge samplers for the current `evo_`, built on first use.
  auto history_sampler(Move_kind kind) -> Site_history_sampler&;
  auto wilson_balding_move() -> void;

  struct Spr_terms {
    Node_index x = k_no_node;
    double forward = 0.0;
    double reverse = 0.0;
    double delta_g = 0.0;
  };
  auto spr1_move(Spr_terms* terms = nullptr) -> void;
  // Diagnostics only: when set, the next SPR moves use this X and the wide study.
  Node_index spr1_forced_x_ = k_no_node;
  Node_index spr1_last_new_s_ = k_no_node;
  int spr1_last_min_muts_ = -1, spr1_last_regions_ = -1, spr1_last_old_min_muts_ = -1;
  double spr1_last_t_ = 0.0;
  std::vector<std::tuple<double, Node_index, int, double, double>> spr1_last_top_;

  auto spr_move_core(
      Node_index X,
      Phylo_tree_loc new_nexus,
      double alpha_new_to_old_over_alpha_old_to_new,
      Spr_terms* terms = nullptr)
      -> void;
};

}  // namespace delphy

#endif // DELPHY_SUBRUN_H_
