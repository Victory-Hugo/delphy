#ifndef DELPHY_RUN_H_
#define DELPHY_RUN_H_

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <typeinfo>
#include <utility>
#include <vector>

#include "ctpl_stl.h"

#include "branch_rates.h"
#include "calibration.h"
#include "coalescent_grid.h"
#include "exact_coalescent.h"
#include "freerate.h"
#include "node_hmc.h"
#include "evo_hky.h"
#include "evo_subst_model.h"
#include "phylo_tree.h"
#include "scalable_coalescent.h"
#include "site_partition.h"
#include "sparse_history.h"
#include "reference_rates.h"
#include "tree_partitioning.h"
#include "subrun.h"
#include "very_scalable_coalescent.h"
#include "sequence_overlay.h"

namespace delphy {

namespace lr { struct Tail_stats; struct Model; }

// Population models the exact Kingman correction covers.  The correction's mathematics needs only an
// exact `pop_at_time` and `intensity_integral`, which every model has; what it also needs is a
// population move that targets the exact density rather than the cell prior, and those exist for the
// exponential model (`pop_size_move`, `pop_growth_rate_move`) and for the Skygrid model
// (`skygrid_tau_move`, `skygrid_gammas_zero_mode_gibbs_move`, `skygrid_gammas_hmc_move`).  A constant
// population has no free parameter, so it is covered too.
auto pop_model_supports_exact_correction(const Pop_model& pop_model) -> bool;
auto pop_model_is_skygrid(const Pop_model& pop_model) -> bool;

// Wall time of the stages of `Run::do_mcmc_steps`, collected only while `Run::set_timing_enabled(true)`.
// `local_moves` is the wall time of the (possibly parallel) local batches; `moves` sums the time every part
// spent in each move type, so with several parts it is CPU time rather than wall time.
// Fixed-size summary of the joint time-scale move.  Proposals are binned by |u| / window into
// k_num_bins equal intervals.  For a proposal with a finite ratio, log_alpha is split into four groups
// that add up to it: mutation history (delta_log_G + log_jacobian - (n_internal + p) u), coalescent
// (delta_log_coalescent + n_internal u), calibration, and the remaining priors (delta_log_other_priors
// + p u), where p u is the Jacobian of the transformed global parameters.
struct Global_scale_move_stats {
  static constexpr int k_num_bins = 4;
  static constexpr int k_num_groups = 4;
  int64_t nanos = 0;
  int64_t proposed[k_num_bins] = {};
  int64_t valid[k_num_bins] = {};
  int64_t accepted[k_num_bins] = {};
  double sum_sq_u_accepted[k_num_bins] = {};
  double sum_groups_accepted[k_num_bins][k_num_groups] = {};
  double sum_groups_rejected[k_num_bins][k_num_groups] = {};
  double max_abs_decomposition_error = 0.0;
  int64_t exit_pop_params = 0;      // growth rate or Skygrid curve outside its range
  int64_t exit_grid_span = 0;       // scaled genealogy does not fit the pinned coalescent grid
  int64_t exit_node_order = 0;      // an inner node would pass a node below it
  int64_t exit_mutation_order = 0;  // a mutation would leave its branch
  int64_t exit_non_finite = 0;      // the target of the scaled state is not finite
};

// Cumulative counters. Workers update only their own Subrun until reassembly.
struct History_cost {
  int64_t pushes{}, parts{}, snapshots{}, overwrites{}, releases{}, calls{}, copies{}, builds{};
  int64_t scans{}, elements{}, reused{}, build_ns{}, scan_ns{}, global_scans{}, global_elements{}, global_scan_ns{};
  std::array<int64_t, 3> first{}, first_ns{};
};

struct Long_cost {
  int64_t layout_elements{};
  int64_t rate_elements{};
  int64_t model_ns{};
  int64_t temporary{};
  int64_t shared_fill{};
  int64_t fill_elements{};
  int64_t fill_ns{};
  int64_t repeat_fill{};
  int64_t table_hits{};
  int64_t cold{};
  int64_t ref_miss{};
  int64_t layout_miss{};
  int64_t rate_miss{};
  int64_t model_miss{};
  int64_t ref_scan{};
  int64_t weighted_scan{};
  int64_t ref_copy{};
  int64_t lr_scan{};
  int64_t lr_reuse{};
  int64_t indexed{};
  int64_t fallback{};
  int64_t head_scan{};
  int64_t tail_scan{};
  int64_t index_ns{};
  int64_t stats_ns{};
  int64_t lr_scan_ns{};
};

struct Run_timing {
  int64_t batches = 0;
  int64_t local_moves_nanos = 0;
  int64_t reassemble_nanos = 0;
  int64_t repartition_calls = 0;
  int64_t repartition_nanos = 0;
  int64_t push_global_params_nanos = 0;
  int64_t global_steps = 0;
  int64_t global_moves_nanos = 0;
  int64_t recalc_derived_calls = 0;
  int64_t recalc_derived_nanos = 0;
  // Stages of `Run::run_global_moves`; together they make up `global_moves_nanos`
  int64_t global_validate_nanos = 0;     // recomputing every derived quantity at the start of the step
  int64_t global_mu_nanos = 0;           // mu (or the mpox moves)
  int64_t global_subst_nanos = 0;        // substitution model, site-partition rates, alpha
  int64_t global_retarget_nanos = 0;     // coalescent grid resolution
  int64_t global_pop_nanos = 0;          // population model moves
  int64_t global_pop_moves = 0;          // number of population model moves
  int64_t global_node_hmc_nanos = 0;     // node-age HMC
  int64_t global_scale_nanos = 0;        // joint time-scale move
  int64_t global_site_refresh_nanos = 0; // whole-site history refreshes (C3)
  int64_t global_rest_nanos = 0;         // everything after the joint time-scale move
  Local_move_timing moves{};
  int64_t mu_move_calls = 0;
  int64_t mu_move_nanos = 0;
  double mu_move_sum_sq_delta_log_mu = 0.0;
  // Change of the number of mutations between consecutive mu moves: what the local batches kept
  int64_t mu_move_num_muts_changed = 0;
  int64_t mu_move_sum_abs_delta_num_muts = 0;
  int64_t mu_move_last_num_muts = -1;
  int64_t skygrid_hmc_calls = 0;
  int64_t skygrid_hmc_nanos = 0;
  int64_t warp_nanos = 0;
  Global_scale_move_stats scale{};
};

class Run {
 public:
  // `init_coal_prior_t_step` is the cell width, in days, of the coalescent prior's first grid.  The
  // default of one day matches the resolution of pathogen tip dates and is what every existing
  // caller gets; it costs one cell per day of tree depth, which is tens of millions of cells on a
  // tree tens of thousands of years deep, allocated before the first MCMC step.  Deep-time callers
  // pass a width derived from the tree instead.
  Run(ctpl::thread_pool& thread_pool, std::mt19937 bitgen, uint32_t prng_seed, Phylo_tree tree,
      double init_coal_prior_t_step = 1.0);

  auto bitgen() -> absl::BitGenRef { return bitgen_; }
  // Non-const access may change the reference sequence, so it retires the cached statistics of the reference (see run.h)
  auto tree() -> Phylo_tree& { ++ref_version_; return tree_; }
  auto tree() const -> const Phylo_tree& { return tree_; }
  auto partition() const -> const Partition& { return tree_partition_; }

  auto step() const -> int64_t { return step_; }
  auto set_step(int64_t num_steps) -> void;
  auto local_moves_per_global_move() const -> int { return local_moves_per_global_move_; }
  auto set_local_moves_per_global_move(int local_moves_per_global_move) -> void;
  auto prng_seed() const -> uint32_t { return prng_seed_; }
  auto num_parts() const -> int { return num_parts_; }
  auto set_num_parts(int num_parts) -> void { num_parts_ = num_parts; partition_stencils_valid_ = false; }
  auto target_coal_prior_cells() const -> int { return target_coal_prior_cells_; }
  auto set_target_coal_prior_cells(int target_coal_prior_cells) -> void {
    target_coal_prior_cells_ = target_coal_prior_cells; partition_stencils_valid_ = false;
  }

  // Largest cell count the grid may be refined to when a tolerance is in force.  Ignored when
  // `coal_prior_grid_tolerance()` is zero.
  auto coal_prior_grid_max_cells() const -> int { return coal_prior_grid_max_cells_; }
  auto set_coal_prior_grid_max_cells(int max_cells) -> void { coal_prior_grid_max_cells_ = max_cells; }

  // When positive, the coalescent grid is retargeted to the coarsest cell width whose
  // discretization excess (see `coalescent_grid.h`) is at most this many nats, instead of simply
  // dividing the tree span into `target_coal_prior_cells()` cells.  Zero disables the tolerance and
  // restores the span/cells rule, which is the default everywhere.
  // Diagnostic: write one line to stderr at every change of the coalescent grid's cell width, giving the
  // change in the coalescent log prior that the change of grid imposes on the current state.  That change
  // is not part of any Metropolis-Hastings ratio, so its accumulated size measures how much the sampler
  // is moved by the grid itself rather than by its moves.  Off by default.
  auto coal_prior_trace_retargets() const -> bool { return coal_prior_trace_retargets_; }
  auto set_coal_prior_trace_retargets(bool trace) -> void { coal_prior_trace_retargets_ = trace; }

  // A positive fixed cell width, in days, pins the coalescent prior's grid for the whole run: the
  // grid is never retargeted from the sampled state, so the target density is one fixed function of
  // the genealogy and the population model.  Zero (the default) keeps the retargeting rules.
  // Opt-in efficiency settings of the local moves; the defaults reproduce the historical behaviour.
  auto skip_fixed_tip_moves() const -> bool { return skip_fixed_tip_moves_; }
  auto set_skip_fixed_tip_moves(bool val) -> void { skip_fixed_tip_moves_ = val; }

  // Mix of the local moves
  auto local_move_mix() const -> const Local_move_mix& { return local_move_mix_; }
  auto set_local_move_mix(const Local_move_mix& val) -> void;
  auto set_spr_trace(std::shared_ptr<Spr_trace> trace) -> void { spr_trace_ = std::move(trace); }

  // Opt-in long-range integrated regraft (see `long_range_regraft.h`): after every `every`-th batch of local moves,
  // `count` proposals that move a subtree anywhere in the tree with the histories of the affected branches integrated
  // out, each accepted or rejected by Metropolis-Hastings against the full posterior.  They run serially on the
  // whole tree, after the batch has been reassembled and its exact coalescent correction decided, so any number of
  // threshold-partition parts may precede them; an accepted proposal makes the next batch start from a fresh
  // partition.  Its random numbers come from a stream of their own, derived from `seed`, so that turning it on does
  // not change the other moves' streams.  `grouped_constant_sites` are the counts of the constant sites of state A,
  // C, G and T that were appended after the input sites, one block per site partition in partition order, or a
  // single block (see `--v0-human-snp-only-constant-sites` and the constant_sites of the site-partition file); they
  // only speed up the proposal.  It needs the exact coalescent correction, a free topology, deterministic tip dates,
  // threshold partitioning when there is more than one thread, and no mpox hack; site partitions, site rate
  // heterogeneity and every population model are supported.  `set_long_range_regraft_settings` and every use check
  // this.  `every == 0` (the default) turns it off and leaves the chain unchanged.
  // Warm-up tuning of the number of proposals per batch boundary of an opt-in boundary move (off while
  // `warmup_steps == 0`).  Until the first boundary at or after `warmup_steps`, its complete decisions and acceptances
  // are counted; at that boundary, after its moves, the count becomes
  // clamp(round(k_auto_tune_scale * accepted / decided), 1, k_auto_tune_max_count) (unchanged without decisions) and is
  // frozen.  No random number is drawn and the boundary depends on the step only.  Samples before it are warm-up.
  struct Auto_tune {
    int64_t warmup_steps = 0;
    int64_t decided = 0, accepted = 0;
    bool frozen = false;
    auto active() const -> bool { return warmup_steps > 0 && not frozen; }
  };
  static constexpr double k_auto_tune_scale = 20.0;  // an acceptance rate of 10% gives the manual default of 2
  static constexpr int k_auto_tune_max_count = 16;
  struct Long_range_regraft_settings {
    int every = 0;
    int count = 1;
    uint64_t seed = 0;
    std::vector<std::array<int64_t, 4>> grouped_constant_sites{};
    // Target branch drawn with probability `full_support` from every ranked branch (weight exp(-(score - best) /
    // full_temperature)) instead of the shortlist; 0 keeps the shortlist rule alone (see `lr::Config`)
    double full_support = 0.0;
    double full_temperature = 36.0;
    // Moves of the root's children and onto the branch above the root, which change the root (see `lr::Config`)
    bool cross_root = false;
    // Moves that change which ancestors are missing at a site (see `lr::Config::move_missing_boundaries`)
    bool move_missing_boundaries = false;
    // Calibration targets found again in every candidate, with the change of the calibration densities in the ratio
    // (see `lr::Config::remap_calibrations`)
    bool remap_calibrations = false;
    Auto_tune auto_tune{};
  };
  struct Long_range_regraft_counts {
    int64_t scheduled = 0;  // batch boundaries at which proposals were made
    int64_t proposed = 0;
    int64_t accepted = 0;
    int64_t stopped = 0;  // proposals without a valid candidate or reverse move, never committed
    std::array<int64_t, 10> stops{};  // by reason, `lr::Stop`
    int64_t decided = 0;      // complete Metropolis-Hastings decisions
    int64_t cross_part = 0;   // accepted proposals that joined X to a branch in another part of the last partition
    int64_t root_removed = 0, above_root = 0;  // accepted proposals that moved a child of the root, or joined above it
    int64_t moved_boundaries = 0;  // accepted proposals that changed which ancestors are missing somewhere
    int64_t remapped = 0;  // accepted proposals that changed a calibration target or its time
    int64_t series_groups = 0, series_fallbacks = 0, single_columns = 0;  // per-column rate sums (diagnostics)
    int64_t nanos = 0;
    // Where the time went: model setup, the stages of `lr::Proposal::stage`, the accept decision and commit
    // (integrity check, then recomputing derived quantities)
    int64_t model_nanos = 0;
    std::array<int64_t, 5> stage_nanos{};
    int64_t check_nanos = 0, recompute_nanos = 0;
  };
  auto long_range_regraft_settings() const -> const Long_range_regraft_settings& { return long_range_regraft_; }
  auto set_long_range_regraft_settings(const Long_range_regraft_settings& val) -> void;
  auto long_range_regraft_counts() const -> const Long_range_regraft_counts& { return long_range_regraft_counts_; }
  // Throws `std::invalid_argument` naming the first model setting the long-range regraft does not support
  auto check_long_range_regraft_supported() const -> void;
  // The model of the current state that the long-range regraft proposes from.  It points into this run and is
  // valid until the next change of the run's state.
  auto fill_long_range_regraft_model(lr::Model& m) -> void;

  // Opt-in local block update (see `local_block_update.h`): after every `every`-th batch of local moves (before or
  // after any long-range regraft due at the same boundary, see `boundary_move_order`), `count` proposals that jointly change the resolution of the three
  // subtrees around an internal node J and J's time, with the histories of the branches of the block integrated
  // out, each accepted or rejected by Metropolis-Hastings against the full posterior.  Random numbers come from
  // three streams of its own (selection and proposal, acceptance, paths) derived from `seed`.
  // `grouped_constant_sites` as in `Long_range_regraft_settings`.  It needs the exact coalescent correction, a free
  // topology, threshold partitioning when there is more than one thread, no mpox hack and no site rate
  // heterogeneity; site partitions, heterochronous tips and every population model are supported.  `every == 0`
  // (the default) turns it off and leaves the chain unchanged.
  struct Local_block_settings {
    int every = 0;
    int count = 1;
    uint64_t seed = 0;
    std::vector<std::array<int64_t, 4>> grouped_constant_sites{};
    Auto_tune auto_tune{};
  };
  struct Local_block_counts {
    int64_t scheduled = 0;  // batch boundaries at which proposals were made
    int64_t proposed = 0;
    int64_t accepted = 0;
    int64_t resolution_changed = 0;  // accepted proposals that changed the topology
    std::array<int64_t, 5> stops{};  // by reason, `lblock::Stop` (stops[0]: complete decisions)
    int64_t nanos = 0;
  };
  auto local_block_settings() const -> const Local_block_settings& { return local_block_; }
  auto set_local_block_settings(const Local_block_settings& val) -> void;
  auto local_block_counts() const -> const Local_block_counts& { return local_block_counts_; }
  // Throws `std::invalid_argument` naming the first model setting the local block update does not support
  auto check_local_block_supported() const -> void;
  // Order of the long-range regrafts and the local block updates when both are due at the same batch boundary.  Each
  // leaves the posterior invariant on its own, so either order does; `lr_first` (the default) is the order of the
  // built-in moves since they were added, `block_first` the order of the research driver.
  enum class Boundary_move_order { lr_first = 0, block_first = 1 };
  auto boundary_move_order() const -> Boundary_move_order { return boundary_move_order_; }
  auto set_boundary_move_order(Boundary_move_order val) -> void { boundary_move_order_ = val; }
  // State of the random number streams of the long-range regraft (one) and of the local block update (choice,
  // acceptance, paths), in the text form of `std::mt19937_64`; restoring them after the settings continues the streams
  // exactly
  auto long_range_regraft_stream_state() const -> std::string;
  auto set_long_range_regraft_stream_state(const std::string& state) -> void;
  auto local_block_stream_states() const -> std::vector<std::string>;
  auto set_local_block_stream_states(const std::vector<std::string>& states) -> void;
  // Number of (population size, growth rate) move pairs made in every global step of an exponential
  // population model; the historical value is 50.
  auto pop_moves_per_global_move() const -> int { return pop_moves_per_global_move_; }
  auto set_pop_moves_per_global_move(int val) -> void { pop_moves_per_global_move_ = val; }
  // Opt-in cheaper population moves of the exponential model under the exact coalescent correction (see
  // `fast_exp_pop_moves`): the exact density from sufficient statistics of the genealogy, n0 drawn from its
  // inverse-gamma full conditional, and the cell prior recomputed once per global step instead of per proposal.
  // It changes the random number stream, so it is off by default.
  auto fast_global_step() const -> bool { return fast_global_step_; }
  auto set_fast_global_step(bool val) -> void { fast_global_step_ = val; }
  auto root_displace_scale_factor() const -> double { return root_displace_scale_factor_; }
  auto set_root_displace_scale_factor(double val) -> void { root_displace_scale_factor_ = val; }

  auto coal_prior_fixed_t_step() const -> double { return coal_prior_fixed_t_step_; }
  auto set_coal_prior_fixed_t_step(double t_step) -> void {
    if (exact_coalescent_correction_ && not (t_step > 0.0)) {
      throw std::invalid_argument(
          "The exact coalescent correction requires a pinned coalescent prior grid; "
          "disable the correction before releasing the grid");
    }
    if (coal_prior_cell_growth() != 1.0 && not (t_step > 0.0)) {
      throw std::invalid_argument(
          "A geometric coalescent grid must stay pinned; set the cell growth ratio back to 1 before releasing the grid");
    }
    coal_prior_fixed_t_step_ = t_step;
    if (t_step > 0.0) { set_coalescent_prior_t_step(t_step); }
  }

  // Growth ratio of the coalescent grid's cells into the past (`geometric_cell_age_bound` in coalescent_grid.h): the
  // youngest cell, which ends at the latest tip time, is `coal_prior_fixed_t_step()` wide and every older cell this many
  // times wider than the next younger one.  1, the default, is the uniform grid.  A ratio above 1 needs the grid
  // pinned, and is refused with the Skygrid model, whose moves read the uniform cells directly.  The grid is a fixed
  // function of the tip times and these two numbers, so the target does not depend on the sampled state.
  auto coal_prior_cell_growth() const -> double { return coalescent_prior_.cell_growth(); }
  auto set_coal_prior_cell_growth(double cell_growth) -> void;

  // Exact Kingman coalescent prior through a whole-batch Metropolis-Hastings correction (experimental; off by default).
  // The partitioned sampler targets the cell prior P_cell on the coalescent grid.  With the correction on, every batch of
  // local moves between two global steps is accepted with probability min(1, exp(delta' - delta)), where
  // delta = log P_exact - log P_cell of the genealogy before (delta) and after (delta') the batch, and rolled back
  // otherwise; the population moves use the exact density.  The target is then the exact Kingman prior.
  // Supported configurations (anything else is refused with std::invalid_argument): fixed topology, tips with exact
  // dates (which may differ between tips), the exponential, Skygrid or constant population model, pinned grid; age
  // calibrations on the MRCAs of sample sets (root and non-root), with any number of partitions.
  // With a Skygrid curve the three population moves -- the smoothness Gibbs move, the zero-mode Gibbs move and the
  // HMC move on the knot values -- all target the exact density, which is evaluated on the genealogy's own event
  // intervals (`exact_coalescent.h`) rather than on the grid, so their cost does not grow with the cell count.
  // See doc/extended/exact_coalescent.md and
  // exact_skygrid.md.
  // Threshold partitioning (experimental; off by default).  When on and `num_parts()` > 1, every repartition draws an
  // auxiliary variable independently of the state: with probability `single_part_probability` the next batches use a
  // single part, and otherwise an integer m uniform on [min_fraction, max_fraction] x tips / num_parts (at least 2),
  // which cuts the tree into its threshold partition with bounds [ceil(m / min_ratio), m]
  // (`threshold_partition_stencil`).  The root part is constrained to keep that partition, and the parts below it
  // keep it whatever their moves, so the batch kernel uses the same partition at the start and at the end of every
  // batch.  This makes the exact coalescent correction valid with topology moves and several parts.  Local moves are
  // shared out in proportion to part sizes, and every part runs on the thread pool.
  // See doc/extended/threshold_partition.md.
  auto threshold_partitioning() const -> bool { return threshold_partitioning_; }
  auto set_threshold_partitioning(bool enabled) -> void;
  auto threshold_partition_min_fraction() const -> double { return threshold_partition_min_fraction_; }
  auto threshold_partition_max_fraction() const -> double { return threshold_partition_max_fraction_; }
  auto threshold_partition_min_ratio() const -> int { return threshold_partition_min_ratio_; }
  auto threshold_partition_single_part_probability() const -> double {
    return threshold_partition_single_part_probability_; }
  auto set_threshold_partition_params(
      double min_fraction, double max_fraction, int min_ratio, double single_part_probability) -> void;
  // Diagnostics (not serialized): partitions drawn, of which single-part draws, and the parts they had in total
  auto threshold_partitions_drawn() const -> int64_t { return threshold_partitions_drawn_; }
  auto threshold_partitions_single_part() const -> int64_t { return threshold_partitions_single_part_; }
  auto threshold_partition_parts_drawn() const -> int64_t { return threshold_partition_parts_drawn_; }

  auto exact_coalescent_correction() const -> bool { return exact_coalescent_correction_; }
  auto set_exact_coalescent_correction(bool enabled) -> void;
  auto exact_coalescent_batches_proposed() const -> int64_t { return exact_batches_proposed_; }
  auto exact_coalescent_batches_accepted() const -> int64_t { return exact_batches_accepted_; }
  // The coalescent term of the target posterior: the cell prior, or the exact density when the correction is on.
  auto calc_cur_log_coalescent_target() const -> double;

  // State that a checkpoint needs, beyond the genealogy and the parameters, to continue a run exactly as the uninterrupted run would:
  // the text forms of the standard Mersenne Twister state of the run and of every part, and the pool of partition stencils with the
  // step at which it is renewed.  A restored run draws the same numbers as the original from the same point.  `restore_resume_state`
  // must be called after set_step, set_num_parts and set_local_moves_per_global_move, which discard the stencil pool.
  struct Resume_state {
    std::string prng;
    std::vector<std::string> sub_prngs;
    std::vector<std::vector<Node_index>> stencils;  // cut points of each stencil
    int64_t stencil_refresh_step = -1;              // -1: not saved
  };
  auto resume_state() const -> Resume_state;
  auto restore_resume_state(const Resume_state& state) -> void;

  // Joint time-scale move (experimental; off by default).  The ages of all inner nodes, measured back from the youngest
  // sample, are multiplied by s = exp(u), u ~ Uniform(-window, +window); samples stay at their times and every mutation
  // keeps its relative position on its branch.  Of the global parameters, those the run samples are transformed too:
  // mu -> mu / s; exponential model: n0 -> s * n0, g -> g / s; Skygrid: gamma_k -> gamma_k + u.  The map is a
  // deterministic bijection with inverse u -> -u, and is accepted with probability min(1, exp(log_alpha)),
  //   log_alpha = log pi(new) - log pi(old) + log |Jacobian|,
  //   log |Jacobian| = (n_internal + [n0] - [mu] - [g]) u + sum_branches M_b log(L_b' / L_b),
  // [x] = 1 if x is transformed, M_b the mutations on a branch of old length L_b and new length L_b' (L_b' = s L_b
  // when all samples share one time).  pi is the full target: sequence likelihood, coalescent prior (exact Kingman with
  // the exact correction, the cell prior of the pinned grid without it), calibration priors and the priors on the
  // global parameters.  A proposal that moves an inner node below a sample under it is rejected.  It runs in the
  // global step, between batches of local moves.  Needs a pinned grid and the exponential or Skygrid population model;
  // anything else is refused with std::invalid_argument.  See doc/extended/global_scale_move.md.
  struct Global_scale_move_result {
    bool accepted = false;
    double log_scale = 0.0;
    double log_alpha = 0.0;            // log acceptance ratio including the Jacobian; -inf if rejected on support
    double delta_log_G = 0.0;
    double delta_log_coalescent = 0.0;  // coalescent prior of the target
    double delta_log_other_priors = 0.0;  // priors on mu, n0, g (and the unchanged rest)
    double delta_log_calibration = 0.0;
    double log_jacobian = 0.0;
    // (delta_log_G + delta_log_coalescent + log_jacobian) + log_scale; zero up to rounding when all samples share one
    // time, mu, n0 and g are all sampled, the exact correction is on and the exponential model has t0 at the sampling
    // time and no population floor (the three terms then add to -log s analytically).  NaN otherwise.
    double scale_free_residual = std::numeric_limits<double>::quiet_NaN();
    enum class Exit { none, pop_params, grid_span, node_order, mutation_order, non_finite };
    Exit exit = Exit::none;
  };
  // Anchors of the joint time-scale move.  `youngest_sample` is the move described above.  With `ratio`, every inner
  // node v is anchored at m_v, the age of the oldest sample below it (`ratio_with_calibrations`: or of the oldest
  // calibrated node below it, which then stays where it is with everything below it).  The move adds u to
  // eta = log(a_root - m_root) and keeps every ratio r_v = (a_v - m_v) / (a_parent(v) - m_v) and the relative position
  // of every mutation on its branch; the global parameters move as above.  Then
  //   log |Jacobian| = u + sum_{moved v != root} log((a'_p(v) - m_v) / (a_p(v) - m_v))
  //                    + sum_b M_b log(L_b' / L_b) + ([n0] - [mu] - [g]) u.
  // With one sampling date and no calibrated anchors every m_v is zero and the move is bit for bit the
  // `youngest_sample` move.  See doc/extended/ratio_moves.md.
  enum class Global_scale_anchors { youngest_sample, ratio, ratio_with_calibrations };
  auto global_scale_anchors() const -> Global_scale_anchors { return global_scale_anchors_; }
  auto set_global_scale_anchors(Global_scale_anchors anchors) -> void { global_scale_anchors_ = anchors; }
  auto ratio_root_move_with(double log_scale, double uniform_draw) -> Global_scale_move_result;

  auto global_scale_move_enabled() const -> bool { return global_scale_move_enabled_; }
  auto set_global_scale_move_enabled(bool enabled) -> void;
  // Opt-in: carry out the joint time-scale moves of a global step on the coalescence times alone, where possible, and
  // change the tree once at the end; see `batched_scale_moves`
  auto global_scale_batched() const -> bool { return global_scale_batched_; }
  auto set_global_scale_batched(bool enabled) -> void { global_scale_batched_ = enabled; }
  auto can_batch_scale_moves() const -> bool;
  auto batched_scale_moves(int count) -> void;
  // Opt-in: update the substitution model, alpha and nu in only one of every `count` global steps
  auto evo_moves_every() const -> int { return evo_moves_every_; }
  auto set_evo_moves_every(int count) -> void;
  // Opt-in: the joint time-scale move also refits a staircase Skygrid curve to the scaled genealogy
  auto global_scale_refits_skygrid() const -> bool { return global_scale_refits_skygrid_; }
  auto set_global_scale_refits_skygrid(bool enabled) -> void { global_scale_refits_skygrid_ = enabled; }
  // How many times a global step alternates the Skygrid moves with the joint time-scale moves
  auto scale_sweeps_per_global_move() const -> int { return scale_sweeps_per_global_move_; }
  auto set_scale_sweeps_per_global_move(int count) -> void;
  auto global_scale_move_window() const -> double { return global_scale_move_window_; }
  auto set_global_scale_move_window(double window) -> void;
  // Number of proposals made in each global step
  auto global_scale_moves_per_global_move() const -> int { return global_scale_moves_per_global_move_; }
  auto set_global_scale_moves_per_global_move(int count) -> void;
  // Acceptance counts of the exponential population moves; a growth-rate proposal outside the allowed
  // range of g counts as proposed and as out of bounds
  auto pop_size_moves_proposed() const -> int64_t { return pop_size_proposed_; }
  auto pop_size_moves_accepted() const -> int64_t { return pop_size_accepted_; }
  auto pop_growth_rate_moves_proposed() const -> int64_t { return pop_growth_proposed_; }
  auto pop_growth_rate_moves_accepted() const -> int64_t { return pop_growth_accepted_; }
  auto pop_growth_rate_moves_out_of_bounds() const -> int64_t { return pop_growth_out_of_bounds_; }
  auto global_scale_moves_proposed() const -> int64_t { return global_scale_proposed_; }
  auto global_scale_moves_accepted() const -> int64_t { return global_scale_accepted_; }
  // Sum of |u| over accepted proposals: the distance travelled along the joint scale coordinate
  auto global_scale_abs_log_scale_accepted() const -> double { return global_scale_abs_u_accepted_; }
  // Largest |scale_free_residual| over all proposals so far (a rounding diagnostic; only proposals with min_pop = 0 count)
  auto global_scale_max_abs_residual() const -> double { return global_scale_max_abs_residual_; }
  // One proposal with a given log scale and a given uniform draw for the accept test (for tests); the
  // scheduled move draws both from the run's generator.
  auto global_scale_move_with(double log_scale, double uniform_draw) -> Global_scale_move_result;

  // Intensity-preserving joint time move (opt-in, experimental).  With every sample at one time, a staircase Skygrid, a
  // sampled rate and the exact correction on a pinned grid, it maps, for u uniform in [-window, +window],
  //   gamma_k -> gamma_k + u,   h -> F^-1(e^u F(h)) for every inner-node age h,  F(h) = int_0^h exp(-gamma(a)) da,
  //   mu -> (T / T') mu (T the summed branch length), every mutation keeping its relative position on its branch,
  // so the coalescent intensity accumulated before every node is unchanged and the uniform scaling's cost at the fixed
  // Skygrid boundaries disappears.  Ages are measured back from the samples; knots stay where they are.
  //   log |Jacobian| = sum_inner [u + gamma(h') - gamma(h)] + log(T / T') + sum_branches M_b log(L_b' / L_b).
  // Accepted with the full Metropolis-Hastings ratio on the full target.  Not saved in .dphy files: a restored run has it
  // off.  See doc/extended/global_warp_move.md.
  struct Global_warp_move_result {
    bool accepted = false;
    double log_scale = 0.0;
    double log_alpha = 0.0;           // -inf if rejected on support
    double delta_log_T = 0.0;         // log(T' / T)
    double log_jacobian = 0.0;
    double log_jacobian_ages = 0.0;   // sum_inner [u + gamma(h') - gamma(h)]
    double delta_log_target = 0.0;
    int num_crossings = 0;            // inner nodes that end in another Skygrid interval
  };
  auto global_warp_move_enabled() const -> bool { return global_warp_move_enabled_; }
  auto set_global_warp_move_enabled(bool enabled) -> void;
  auto global_warp_move_window() const -> double { return global_warp_move_window_; }
  auto set_global_warp_move_window(double window) -> void;
  auto global_warp_moves_proposed() const -> int64_t { return global_warp_proposed_; }
  auto global_warp_moves_accepted() const -> int64_t { return global_warp_accepted_; }
  // Sums over accepted proposals of |log(T'/T)| and of log(T'/T)^2
  auto global_warp_abs_delta_log_T_accepted() const -> double { return global_warp_abs_dlogT_accepted_; }
  auto global_warp_sq_delta_log_T_accepted() const -> double { return global_warp_sq_dlogT_accepted_; }
  // One proposal with a given log scale and a given uniform draw for the accept test (for tests)
  auto global_warp_move_with(double log_scale, double uniform_draw) -> Global_warp_move_result;


  // Node-age HMC (doc/extended/node_hmc.md): `node_hmc_trajectories` randomized HMC trajectories in every global
  // step, after the population moves, over every inner-node age, mu and the population parameters in ratio
  // coordinates.  Zero (the default) turns it off.  Needs the exact coalescent correction, a pinned grid and the
  // exponential, constant or Skygrid population model; `check_node_hmc_supported` throws std::invalid_argument
  // otherwise.
  auto node_hmc_trajectories() const -> int { return node_hmc_trajectories_; }
  auto set_node_hmc_trajectories(int count) -> void;
  auto node_hmc_dt_scale() const -> double { return node_hmc_dt_scale_; }
  auto set_node_hmc_dt_scale(double scale) -> void;
  auto node_hmc_steps() const -> int { return node_hmc_steps_; }
  auto set_node_hmc_steps(int steps) -> void;
  auto check_node_hmc_supported() const -> void;
  // The coordinates and target of a trajectory started from the current state
  auto make_node_hmc() -> Node_hmc;
  struct Node_hmc_result {
    bool accepted = false;
    bool outside = false;          // abandoned: a point of the trajectory was outside the support
    Node_hmc_outside why = Node_hmc_outside::none;
    double delta_H = 0.0;          // H(end) - H(start); NaN when abandoned
    double log_alpha = 0.0;
    std::vector<double> final_momenta;  // at the end of the trajectory, in the units of `momenta` (p / sqrt(m))
  };
  // One trajectory with the given step size and initial momenta (for tests; the scheduled move draws both)
  auto node_hmc_move_with(double dt, const std::vector<double>& momenta, double uniform_draw) -> Node_hmc_result;
  struct Node_hmc_stats {
    int64_t proposed = 0;
    int64_t accepted = 0;
    int64_t outside = 0;
    std::array<int64_t, 7> outside_by_reason{};  // indexed by Node_hmc_outside
    double sum_abs_delta_H = 0.0;  // over trajectories that reached their end
    int64_t nanos = 0;
  };
  auto node_hmc_stats() const -> const Node_hmc_stats& { return node_hmc_stats_; }

  auto coal_prior_grid_tolerance() const -> double { return coal_prior_grid_tolerance_; }
  auto set_coal_prior_grid_tolerance(double tolerance) -> void { coal_prior_grid_tolerance_ = tolerance; }

  // Measured discretization excess of the current tree on the current grid, in nats.  This is the
  // amount by which the coalescent prior that the sampler actually uses exceeds the exact Kingman
  // density of the same genealogy; it is a diagnostic, not a correction.
  auto calc_coal_prior_grid_excess() const -> Coalescent_grid_excess;

  // Set the grid to the width the current tolerance (or, without one, `target_coal_prior_cells()`)
  // asks for, and return what was measured.  Safe to call before the first MCMC step: it is how a
  // deep-time run avoids ever materializing a grid at the default one-day resolution.
  auto retarget_coal_prior_grid() -> Coalescent_grid_excess;

  // With a pinned grid, rebuild it on the current genealogy (same width, same cell boundaries) when its oldest cell
  // lies far beyond the root, and return whether it did.  The grid grows on demand and never shrinks, so a rejected
  // proposal of a global move can leave millions of cells older than the root behind.  They hold one lineage and add
  // nothing to the cell prior, but every change of the population curve recomputes all of them.  The prior is the same
  // up to rounding and no random number is drawn.  Called at the start of every global step.
  auto trim_coal_prior_grid() -> bool;

  auto do_mcmc_steps(int steps) -> void;

  auto tree_modified() -> void { partition_stencils_valid_ = false; invalidate_derived_quantities(); }
  auto coalescent_prior() const -> const Scalable_coalescent_prior& { return coalescent_prior_; }
  auto coalescent_prior_t_step() const -> double { return coalescent_prior_.t_step(); }
  auto set_coalescent_prior_t_step(double t_step) -> void;
  auto mu() const -> double { return subst_model_.mu; }
  auto set_mu(double mu) -> void { subst_model_.mu = mpox_mu_ = mu, invalidate_model(); }
  auto mu_prior_alpha() const -> double { return mu_prior_alpha_; }
  auto set_mu_prior_alpha(double mu_prior_alpha) -> void { mu_prior_alpha_ = mu_prior_alpha, invalidate_derived_quantities(); }
  auto mu_prior_beta() const -> double { return mu_prior_beta_; }
  auto set_mu_prior_beta(double mu_prior_beta) -> void { mu_prior_beta_ = mu_prior_beta, invalidate_derived_quantities(); }
  auto alpha() const -> double { return alpha_; }
  auto set_alpha(double alpha) -> void { alpha_ = alpha, invalidate_derived_quantities(); }
  auto nu() const -> const std::vector<double>& { return nu_; }
  auto set_nu(const std::vector<double>& nu) -> void { nu_ = nu, ++nu_version_, invalidate_model(); }
  // The substitution model: one reversible CTMC shared by every site partition.  The default is
  // HKY85 with estimated frequencies, which is the model Delphy has always run.
  auto subst_model() const -> const Subst_model& { return subst_model_; }
  // Replaces the model, keeping mu.  Throws std::invalid_argument if the model is not valid.
  auto set_subst_model(Subst_model model) -> void;
  auto is_hky() const -> bool {
    return subst_model_.grouping == Exchangeability_grouping::from_code("010010"); }

  // kappa of the historical HKY parameterization: the relative rate of the transition class.  Only
  // meaningful while the grouping is 010010.
  auto hky_kappa() const -> double;
  auto set_hky_kappa(double hky_kappa) -> void;
  auto hky_pi() const -> Seq_vector<double> { return subst_model_.pi_a; }
  auto set_hky_pi(const Seq_vector<double>& hky_pi) -> void {
    subst_model_.pi_a = hky_pi, invalidate_model(); }

  // Log-normal prior on every free relative exchangeability s_k / s_GT.  The mean of the log is
  // `subst_exchangeability_prior_log_mean_transition()` for a class whose every member is a
  // transition (A-G or C-T) and `..._other()` otherwise, and the standard deviation of the log is
  // `subst_exchangeability_prior_sd()`.  The defaults 1, 0 and 1.25 reproduce the historical prior on
  // kappa exactly for HKY85 and K80, whose single free class is the transition class.
  auto subst_exchangeability_prior_log_mean_transition() const -> double {
    return subst_exchangeability_prior_log_mean_transition_; }
  auto subst_exchangeability_prior_log_mean_other() const -> double {
    return subst_exchangeability_prior_log_mean_other_; }
  auto subst_exchangeability_prior_sd() const -> double { return subst_exchangeability_prior_sd_; }
  auto set_subst_exchangeability_prior(double log_mean_transition, double log_mean_other, double sd)
      -> void;
  // The mean of the log of the prior on the free class `k` of the current grouping.
  auto subst_exchangeability_prior_log_mean_of(int k) const -> double;
  auto pop_model() const -> const Pop_model& { return *pop_model_; }
  auto set_pop_model(std::shared_ptr<const Pop_model> pop_model) -> void {
    if (exact_coalescent_correction_ && not pop_model_supports_exact_correction(*pop_model)) {
      throw std::invalid_argument(
          "The exact coalescent correction supports only the exponential and Skygrid population models");
    }
    if (coal_prior_cell_growth() != 1.0 && pop_model_is_skygrid(*pop_model)) {
      throw std::invalid_argument("A geometric coalescent grid is not supported with the Skygrid population model");
    }
    pop_model_ = std::move(pop_model);
    coalescent_prior_.pop_model_changed(pop_model_);
    invalidate_derived_quantities(); }
  auto pop_inv_n0_prior_alpha() const -> double { return pop_inv_n0_prior_alpha_; }
  auto set_pop_inv_n0_prior_alpha(double pop_inv_n0_prior_alpha) -> void {
    pop_inv_n0_prior_alpha_ = pop_inv_n0_prior_alpha, invalidate_derived_quantities(); }
  auto pop_inv_n0_prior_beta() const -> double { return pop_inv_n0_prior_beta_; }
  auto set_pop_inv_n0_prior_beta(double pop_inv_n0_prior_beta) -> void {
    pop_inv_n0_prior_beta_ = pop_inv_n0_prior_beta, invalidate_derived_quantities(); }
  auto pop_g_prior_mu() const -> double { return pop_g_prior_mu_; }
  auto set_pop_g_prior_mu(double pop_g_prior_mu) -> void {
    pop_g_prior_mu_ = pop_g_prior_mu, invalidate_derived_quantities(); }
  auto pop_g_prior_scale() const -> double { return pop_g_prior_scale_; }
  auto set_pop_g_prior_scale(double pop_g_prior_scale) -> void {
    pop_g_prior_scale_ = pop_g_prior_scale, invalidate_derived_quantities(); }
  // Half-width, in e-foldings per day, of the uniform random-walk proposal for the growth rate.  The
  // historical value of 1 per year suits pathogen growth rates of tens per year; a human-scale
  // growth rate lives within 1e-4 per year, where that window is accepted about once in 1e4 tries.
  auto pop_g_move_window() const -> double { return pop_g_move_window_; }
  auto set_pop_g_move_window(double window) -> void { pop_g_move_window_ = window; }
  auto pop_g_min() const -> double { return pop_g_min_; }
  auto set_pop_g_min(double pop_g_min) -> void {
    pop_g_min_ = pop_g_min, invalidate_derived_quantities(); }
  auto pop_g_max() const -> double { return pop_g_max_; }
  auto set_pop_g_max(double pop_g_max) -> void {
    pop_g_max_ = pop_g_max, invalidate_derived_quantities(); }
  auto skygrid_tau() const -> double { return skygrid_tau_; }
  auto set_skygrid_tau(double skygrid_tau) -> void { skygrid_tau_ = skygrid_tau, invalidate_derived_quantities(); }
  auto skygrid_tau_prior_alpha() const -> double { return skygrid_tau_prior_alpha_; }
  auto set_skygrid_tau_prior_alpha(double skygrid_tau_prior_alpha) -> void { skygrid_tau_prior_alpha_ = skygrid_tau_prior_alpha, invalidate_derived_quantities(); }
  auto skygrid_tau_prior_beta() const -> double { return skygrid_tau_prior_beta_; }
  auto set_skygrid_tau_prior_beta(double skygrid_tau_prior_beta) -> void { skygrid_tau_prior_beta_ = skygrid_tau_prior_beta, invalidate_derived_quantities(); }
  auto skygrid_low_gamma_barrier_loc() const -> double { return skygrid_low_gamma_barrier_loc_; }
  auto set_skygrid_low_gamma_barrier_loc(double skygrid_low_gamma_barrier_loc) -> void { skygrid_low_gamma_barrier_loc_ = skygrid_low_gamma_barrier_loc, invalidate_derived_quantities(); }
  auto skygrid_low_gamma_barrier_scale() const -> double { return skygrid_low_gamma_barrier_scale_; }
  auto set_skygrid_low_gamma_barrier_scale(double skygrid_low_gamma_barrier_scale) -> void { skygrid_low_gamma_barrier_scale_ = skygrid_low_gamma_barrier_scale, invalidate_derived_quantities(); }
  auto skygrid_inv_nbar_prior_alpha() const -> double { return skygrid_inv_nbar_prior_alpha_; }
  auto set_skygrid_inv_nbar_prior_alpha(double skygrid_inv_nbar_prior_alpha) -> void {
    skygrid_inv_nbar_prior_alpha_ = skygrid_inv_nbar_prior_alpha, invalidate_derived_quantities(); }
  auto skygrid_inv_nbar_prior_beta() const -> double { return skygrid_inv_nbar_prior_beta_; }
  auto set_skygrid_inv_nbar_prior_beta(double skygrid_inv_nbar_prior_beta) -> void {
    skygrid_inv_nbar_prior_beta_ = skygrid_inv_nbar_prior_beta, invalidate_derived_quantities(); }

  auto t_max_tip() const -> double {
    return validate_derived_quantities(), t_max_tip_; }
  auto evo() const -> const Global_evo_model& {
    return validate_derived_quantities(), evo_; }
  auto pi_a() const -> const Seq_vector<double>& {
    return validate_derived_quantities(), evo_.partition_evo_model[0].pi_a; }
  auto q_ab() const -> const Seq_matrix<double>& {
    return validate_derived_quantities(), evo_.partition_evo_model[0].q_ab; }
  auto log_posterior() const -> double {
    return validate_derived_quantities(),
        log_G_ + log_coalescent_prior_ + log_coal_exact_correction_ + log_other_priors_ + log_calibration_prior_; }
  auto log_G() const -> double {
    return validate_derived_quantities(), log_G_; }
  auto Ttwiddle_beta_a() const -> const Partition_vector<Seq_vector<double>>& {
    return validate_derived_quantities(), Ttwiddle_beta_a_; }
  auto num_muts() const -> int {
    return validate_derived_quantities(), num_muts_; }
  auto num_muts_ab() const -> const Seq_matrix<int>& {
    return validate_derived_quantities(), num_muts_ab_; }
  auto state_frequencies_of_ref_sequence() const -> const Seq_vector<int>& {
    return validate_derived_quantities(), state_frequencies_of_ref_sequence_; }
  auto log_coalescent_prior() const -> double {
    return validate_derived_quantities(), log_coalescent_prior_ + log_coal_exact_correction_; }
  auto log_other_priors() const -> double {
    return validate_derived_quantities(), log_other_priors_; }

  // Age calibrations on the MRCAs of named sample sets.  Empty by default, so nothing changes for
  // existing workflows.  See doc/extended/calibration.md.
  //
  // Calibrations are defined by taxon sets; `set_calibrations` resolves each one to the node index of
  // the MRCA of its taxon set in the current tree and throws Calibration_error if the configuration
  // cannot be satisfied.  With topology moves enabled, every calibrated sample set is constrained to stay
  // monophyletic, its target is re-identified after every topology proposal, and only a single tree
  // partition part is supported (`repartition` throws otherwise).  See
  // doc/extended/calibration_free_topology.md.
  auto set_calibrations(Calibration_set calibrations) -> void;
  auto calibrations() const -> const Calibration_set& { return calibrations_; }
  auto has_calibrations() const -> bool { return not calibrations_.empty(); }
  // Parallel to calibrations().calibrations: the node index of each calibration's target.
  auto calibration_nodes() const -> const std::vector<Node_index>& { return calibration_nodes_; }
  auto log_calibration_prior() const -> double {
    return validate_derived_quantities(), log_calibration_prior_; }
  // The same quantity as maintained incrementally by the partition parts, plus the contribution of the
  // calibrated nodes that the current partitioning freezes.  It equals log_calibration_prior() exactly
  // when the incremental bookkeeping inside the moves is correct, so tests compare the two after a
  // batch of local moves.  Only meaningful between a batch of local moves and the next repartitioning.
  auto log_calibration_prior_from_parts() const -> double;

  // Site partitions: named, non-overlapping sets of sites that share the timed tree, the HKY parameters
  // and the global clock rate, but have their own relative substitution rate (see site_partition.h and
  // doc/extended/site_partitions.md).  Every run without a configuration has exactly one
  // partition covering every site, which reproduces the historical behaviour.
  //
  // `set_site_partition` resolves the configuration against the current tree, which fixes the weights
  // L_p (sites observed in at least one sample) for the whole run, and starts every relative rate at 1.
  // It throws std::invalid_argument for configurations this sampler does not support (the mpox hack owns
  // the partitioning when it is on) and Site_partition_error for configurations the data reject.
  auto set_site_partition(Site_partition_config config) -> void;
  auto site_partition_config() const -> const Site_partition_config& { return site_partition_config_; }
  auto site_partition() const -> const Site_partition& { return site_partition_; }
  auto has_site_partitions() const -> bool { return site_partition_.num_partitions() > 1; }
  // Normalized relative rates, parallel to site_partition().names: sum_p L_p r_p / sum_p L_p == 1.
  auto site_partition_rates() const -> const std::vector<double>& { return site_partition_rates_; }
  auto set_site_partition_rates(std::vector<double> rates) -> void;
  auto site_partition_rate_move_enabled() const -> bool { return site_partition_rate_move_enabled_; }
  auto set_site_partition_rate_move_enabled(bool enabled) -> void {
    site_partition_rate_move_enabled_ = enabled; }
  // Concentration of the symmetric Dirichlet prior on the length-weighted rate shares
  // x_p = L_p r_p / sum_j L_j; 1 (the default) is the uniform prior on the simplex.
  auto site_partition_rate_prior_concentration() const -> double {
    return site_partition_rate_prior_concentration_; }
  auto set_site_partition_rate_prior_concentration(double concentration) -> void;
  auto site_partition_rate_moves_proposed() const -> int64_t { return site_partition_rate_moves_proposed_; }
  auto site_partition_rate_moves_accepted() const -> int64_t { return site_partition_rate_moves_accepted_; }
  // One delta-exchange proposal on a pair of rate shares, exposed for the tests.  Returns the log
  // acceptance ratio of the proposal that was made (-infinity when the proposal left the simplex).
  struct Site_partition_rate_move_result {
    bool accepted = false;
    Partition_index p = -1;
    Partition_index q = -1;
    double delta_x = 0.0;
    double log_alpha = 0.0;
    double delta_log_G = 0.0;
    double delta_log_other_priors = 0.0;
  };
  auto site_partition_rate_move() -> Site_partition_rate_move_result;
  // The site rates nu_l are independent draws from Gamma(alpha, alpha) in the shape-rate
  // parameterization, so their prior mean is one and `mu` keeps the whole rate scale.  Conditional on
  // the mutational history the posterior of nu_l is Gamma(M_l + alpha, mu_l Ttwiddle_l + alpha), which
  // `gibbs_sample_all_nus` draws, and `calc_cur_log_p_alpha` is the density of alpha with every nu_l
  // integrated out, up to a constant: the target of the alpha move.  Exposed for the tests.
  auto gibbs_sample_all_nus() -> void;
  auto calc_cur_log_p_alpha(double alpha) const -> double;
  auto alpha_moves() -> void;
  // FreeRate site rates (core/freerate.h, doc/extended/freerate.md): an alternative to the continuous Gamma rates of
  // `alpha_move_enabled`, never combined with them.  nullopt, the default, means no FreeRate.  `set_freerate` sets
  // nu_l = r_{c_l}: when every current nu_l equals one of the rates exactly (a restored run), c_l is that category,
  // otherwise every site starts in the category whose rate is closest to one.  `freerate_moves` makes the collapsed
  // Metropolis-Hastings proposals on (w, x) with every category summed out and then draws every category from its
  // conditional distribution, P(c_l = k) proportional to w_k r_k^{M_l} exp(-r_k mu_l Ttwiddle_l).
  auto freerate() const -> const std::optional<Freerate_model>& { return freerate_; }
  auto set_freerate(std::optional<Freerate_model> model) -> void;
  auto freerate_categories() const -> const std::vector<uint8_t>& { return freerate_category_; }
  auto freerate_move_counts() const -> const Freerate_move_counts& { return freerate_move_counts_; }
  auto freerate_moves() -> void;
  auto gibbs_sample_freerate_categories() -> void;

  // Uncorrelated lognormal relaxed clock (core/branch_rates.h, doc/extended/relaxed_clock.md): the branch that
  // ends at node b runs at `rho_b` times the clock, the site and the partition rate.  nullopt, the default, means
  // a strict clock, in which case no multiplier is allocated and every density is bit for bit what it was.
  // `set_relaxed_clock` starts every multiplier at one; `set_branch_rates` replaces them (the entry at the root
  // must stay one, every other one must be positive, and the length must be the size of the tree).
  // `relaxed_clock_moves` makes one Metropolis-Hastings proposal per branch on log rho and one on log s.
  // In this release the clock is only supported with a fixed topology; `check_relaxed_clock_supported` throws
  // with the option to change otherwise.
  struct Relaxed_clock_move_counts {
    int64_t rho_proposed = 0;
    int64_t rho_accepted = 0;
    int64_t s_proposed = 0;
    int64_t s_accepted = 0;
  };
  auto relaxed_clock() const -> const std::optional<Relaxed_clock_model>& { return relaxed_clock_; }
  auto set_relaxed_clock(std::optional<Relaxed_clock_model> model) -> void;
  auto branch_rates() const -> const Node_vector<double>& { return rho_; }
  auto set_branch_rates(Node_vector<double> rho) -> void;
  auto relaxed_clock_dispersion_move_enabled() const -> bool { return relaxed_clock_dispersion_move_enabled_; }
  auto set_relaxed_clock_dispersion_move_enabled(bool enabled) -> void {
    relaxed_clock_dispersion_move_enabled_ = enabled; }
  auto relaxed_clock_move_counts() const -> const Relaxed_clock_move_counts& { return relaxed_clock_move_counts_; }
  auto relaxed_clock_moves() -> void;
  auto check_relaxed_clock_supported() const -> void;
  // One scaling proposal on the free exchangeability class `free_class`, one delta exchange on the
  // frequencies, and one proposal per free class, exposed for the tests.
  auto subst_exchangeability_move(int free_class) -> void;
  auto subst_exchangeability_moves() -> void;
  auto subst_frequencies_move() -> void;
  // The difference in log_G between two rate matrices, from the maintained statistics alone.
  auto calc_delta_log_G_of_subst_model(
      const Site_evo_model& old_site_evo, const Site_evo_model& new_site_evo) const -> double;
  auto site_partition_rate_move_with(Partition_index p, Partition_index q, double delta_x, double accept_draw)
      -> Site_partition_rate_move_result;
  // Mutations per site partition, recomputed from the tree (as the mpox moves do with their own counts).
  auto calc_cur_num_muts_per_partition() const -> std::vector<int>;

  auto calc_cur_log_G() const -> double;
  auto calc_log_G_with(const Partition_vector<Seq_vector<int>>& state_frequencies_per_partition,
                       Rate_view ref_cum_Q_l) const -> double;
  static auto sum_over_partitions(const Partition_vector<Seq_vector<int>>& per_partition) -> Seq_vector<int>;
  auto calc_cur_Ttwiddle_beta_a() const -> Partition_vector<Seq_vector<double>>;
  auto calc_cur_log_coalescent_prior() const -> double;
  auto calc_cur_log_augmented_coalescent_prior() const -> double;
  auto calc_cur_num_muts() const -> int;
  auto calc_cur_num_muts_ab() const -> Seq_matrix<int>;
  auto calc_cur_state_frequencies_of_ref_sequence() const -> Seq_vector<int>;
  auto calc_cur_log_other_priors() const -> double;
  auto calc_cur_log_calibration_prior() const -> double;
  auto calc_cur_skygrid_gmrf_prior() const -> double;

  // Mpox hack.  TODO: We really need something much more generic for supporting different
  // forms of posteriors with different sets of parameters.
  //
  // When we turn on "mpox_hack", the evolution model `evo_` switches to 2 site partitions
  // with the following transition rate matrices:
  //
  //               A    C    G    T                           A    C    G    T
  //
  //           /  -1   1/3  1/3  1/3  \                   /   0    0    0    0  \  .
  //           |                      |                   |                     |  .
  //           |  1/3  -1   1/3  1/3  |                   |   0   -2    0    2  |  .
  //  Q_0 = mu |                      |,  Q_1 = Q_0 + mu* |                     |  .
  //           |  1/3  1/3  -1   1/3  |                   |   2    0   -2    0  |  .
  //           |                      |                   |                     |  .
  //           \  1/3  1/3  1/3  -1   /                   \   0    0    0    0  /  .
  //
  // The sites in partition 1 are those with "APOBEC context", i.e., C or T preceded by
  // a T and G or A followed by an A in the sequence of the first tip.  All other sites
  // are in partition 0.  The idea is to use a simple JC model (given how few mutations
  // we see, no point in trying something more sophisticated), and to approximate
  // the much faster (mu*) APOBEC-mediated mutation of 5'-TC-3' and 5'-GA-3' dimers to TT and AA.
  // To model this without introducing couplings between evolution at different sites,
  // we're assuming that mutations are so rare that we'll never see two mutations
  // in adjacent sites, so it's unlikely for a site to change between having or lacking
  // "APOBEC context".  Merging TC and GA into a single partition
  // keeps things simpler still; you could instead imagine 4 different partitions
  // according to whether a site is (1) preceded or not by a T and/or (2) followed or
  // not by an A.
  //
  // This idea is a slight adaptation of what Andrew Rambaut discussed on a Zoom call with us
  // on 23 May 2023, and which they have implemented in BEAST for their mpox analyses
  // (O'Toole et al, Science, Nov 2023).  We're targetting trees with tips only from after the
  // spillover into humans, so there's no attempt to identify a breakpoint along the tree
  // above which only Q_0 applies.
  //
  // The factors of 2 in Q_1 are chosen to match the convention used by O'Toole et al in
  // reporting APOBEC mutation rates (the effective rate at which APOBEC changes would
  // be observed if 50% of sites with APOBEC context were unmutated and 50% were mutated)
  //
  auto mpox_hack_enabled() const -> bool { return mpox_hack_enabled_; }
  auto set_mpox_hack_enabled(bool mpox_hack_enabled) -> void;
  auto mpox_mu() const -> double { return mpox_mu_; }
  auto set_mpox_mu(double mpox_mu) -> void { mpox_mu_ = mpox_mu, invalidate_derived_quantities(); }
  auto mpox_mu_star() const -> double { return mpox_mu_star_; }
  auto set_mpox_mu_star(double mpox_mu_star) -> void { mpox_mu_star_ = mpox_mu_star, invalidate_derived_quantities(); }
  
  auto invalidate_model() -> void {
    if (count_rates_) { invalidate_derived_quantities_same_reference(); }
    else { invalidate_derived_quantities(); }
  }
  auto invalidate_derived_quantities() -> void { derived_quantities_valid_ = false; ++ref_version_; }
  auto validate_derived_quantities() const -> void {
    if (not derived_quantities_valid_) {
      recalc_derived_quantities();
      derived_quantities_valid_ = true;
    }
  }

  // Selectively suppress some moves for demo purposes
  auto only_displacing_inner_nodes() const -> bool { return only_displacing_inner_nodes_; }
  auto set_only_displacing_inner_nodes(bool only_displacing_inner_nodes) -> void {
    only_displacing_inner_nodes_ = only_displacing_inner_nodes; }
  auto topology_moves_enabled() const -> bool { return topology_moves_enabled_; }
  auto set_topology_moves_enabled(bool topology_moves_enabled) -> void;
  // Cumulative local-move diagnostics since this Run object was created (not serialized)
  auto move_counts() const -> const std::array<Move_counts, k_num_move_kinds>& { return move_counts_; }
  // Wall-time diagnostics, collected only while enabled (off by default; not serialized).  Enabling them
  // draws no random numbers and changes no state that the chain depends on.
  auto timing_enabled() const -> bool { return timing_enabled_; }
  auto set_timing_enabled(bool enabled) -> void { timing_enabled_ = enabled; }
  // Diagnostics of how the number of mutations changes: per local move kind (`Move_counts`) and per global stage
  auto mutation_flux_enabled() const -> bool { return mutation_flux_enabled_; }
  auto set_mutation_flux_enabled(bool enabled) -> void { mutation_flux_enabled_ = enabled; }
  struct Global_mutation_flux {
    int64_t site_refresh_abs_delta = 0;  // per global step, |change| over the whole-site refreshes
    int64_t site_refresh_net_delta = 0;
    int64_t site_refresh_steps_changed = 0;
    int64_t other_abs_delta = 0;         // per global step, |change| over every other global move (expected 0)
  };
  auto global_mutation_flux() const -> const Global_mutation_flux& { return global_mutation_flux_; }
  auto timing() const -> const Run_timing& { return timing_; }

  // log P_exact - log P_cell of the current genealogy: the exact Kingman density minus the cell prior on the
  // current coalescent grid, whether or not the exact correction is on.  A diagnostic only; it changes no state
  // that the chain depends on.
  auto log_coal_exact_delta() const -> double {
    return validate_derived_quantities(), calc_cur_log_coalescent_exact() - log_coalescent_prior_; }

  // The single-site mutational-history Gibbs updates, for data divergent enough that the all-sites
  // history proposal has stopped being accepted.  All three are off by default and none of them
  // changes the default move mix, the default schedule or the random number stream.
  // See doc/extended/history_gibbs.md.
  //
  // Weight of the two local updates (C1 and C2, half each) in the local move mix.
  auto set_history_storage(History_storage storage) -> void { history_storage_ = storage; }
  auto history_storage() const -> History_storage { return history_storage_; }
  auto set_history_profile(History_profile profile) -> void { history_profile_ = profile; }
  auto history_profile() const -> History_profile { return history_profile_; }
  // The optional block comes from the input audit, independently of any topology operator.
  auto set_count_rates(bool enabled, std::optional<Tail_counts> tail) -> void;
  auto count_rates() const -> bool { return count_rates_; }
  auto set_split_model(bool enabled) -> void { split_model_ = enabled; }
  auto split_model() const -> bool { return split_model_; }
  auto long_cost() const -> const Long_cost& { return long_cost_; }
  auto history_cost() const -> const History_cost& { return history_cost_; }
  auto set_history_mode(History_mode mode) -> void { history_mode_ = mode; }
  auto history_mode() const -> History_mode { return history_mode_; }
  auto sparse_stats() const -> const std::array<Sparse_stats, 2>& { return sparse_stats_; }
  auto history_gibbs_weight() const -> double { return history_gibbs_weight_; }
  auto set_history_gibbs_weight(double weight) -> void;
  // Sites visited by one local update.
  auto history_gibbs_sites_per_move() const -> int { return history_gibbs_sites_per_move_; }
  auto set_history_gibbs_sites_per_move(int count) -> void;
  // Sites whose whole history is redrawn by Felsenstein pruning (C3) in every global step.
  auto site_history_refreshes_per_global_move() const -> int {
    return site_history_refreshes_per_global_move_; }
  auto set_site_history_refreshes_per_global_move(int count) -> void;
  // How C3 runs.  Serial (the default): N sites drawn uniformly with replacement from the run's stream and refreshed
  // one after another.  Parallel: the N draws are made the same way, repeated sites are refreshed once, and the
  // distinct sites are refreshed concurrently on the run's thread pool, each from its own stream derived from the
  // seed, the step and the site, so the chain does not depend on the number of threads.
  auto site_history_refresh_parallel() const -> bool { return site_history_refresh_parallel_; }
  auto set_site_history_refresh_parallel(bool parallel) -> void { site_history_refresh_parallel_ = parallel; }
  // Which sites C3 visits.  Uniform (the default), or a mixture of a uniform draw (with probability
  // `uniform_fraction`) and a uniform draw among the sites that vary in the alignment.  The weights depend only on the
  // data, never on the current state, so the update stays a random-scan Gibbs step (doc/extended/history_gibbs.md).
  enum class Site_refresh_weights { uniform, alignment_variable };
  auto site_history_refresh_weights() const -> Site_refresh_weights { return site_history_refresh_weights_; }
  auto set_site_history_refresh_weights(Site_refresh_weights weights, double uniform_fraction) -> void;
  auto site_history_refresh_uniform_fraction() const -> double { return site_history_refresh_uniform_fraction_; }
  // The sites at which the tips do not all have the same observed state (the variable sites of the alignment)
  auto alignment_variable_sites() const -> const std::vector<Site_index>&;
  // Draws the sites of one global step's C3 from the run's stream
  auto draw_site_history_refresh_sites() -> std::vector<Site_index>;
  // The locally marginalized node-time move of Phase F: it integrates the histories of the branches
  // incident on a node out, proposes the node time free of the mutation times that otherwise bound
  // it, and draws the histories back from their exact conditional.  Off by default.
  auto marginal_node_time_weight() const -> double { return marginal_node_time_weight_; }
  auto set_marginal_node_time_weight(double weight) -> void;
  auto marginal_node_time_window() const -> double { return marginal_node_time_window_; }
  auto set_marginal_node_time_window(double window) -> void;
  // The local ratio move (doc/extended/ratio_moves.md, section 3).  Off (weight zero) by default.
  auto ratio_move_weight() const -> double { return ratio_move_weight_; }
  auto set_ratio_move_weight(double weight) -> void;
  auto ratio_move_window() const -> double { return ratio_move_window_; }
  auto set_ratio_move_window(double window) -> void;
  auto ratio_move_anchor_calibrated() const -> bool { return ratio_move_anchor_calibrated_; }
  auto set_ratio_move_anchor_calibrated(bool val) -> void { ratio_move_anchor_calibrated_ = val; }
  // Cumulative diagnostics of all three updates (not serialized)
  auto history_gibbs_stats() const -> const History_gibbs_stats& { return history_gibbs_stats_; }

  // The parts of the current tree partition (for diagnostics and tests)
  auto subruns() const -> const std::vector<Subrun>& { return subruns_; }
  // For tests of single local proposals: a part changed through this is out of step with the run until the next
  // repartition
  auto subruns_for_testing() -> std::vector<Subrun>& { return subruns_; }
  // How the parts re-identify calibration targets after a topology proposal; see
  // `Subrun::set_incremental_calibration_targets`.  Both ways give the same targets, hence the same chain.
  auto incremental_calibration_targets() const -> bool { return incremental_calibration_targets_; }
  auto set_incremental_calibration_targets(bool incremental) -> void {
    incremental_calibration_targets_ = incremental;
    for (auto& subrun : subruns_) { subrun.set_incremental_calibration_targets(incremental); }
  }
  // Skip the repartition at the start of `do_mcmc_steps` when the global move step that follows repartitions
  // before any local move.  Off by default: the skipped repartition draws a stencil, so skipping it changes the
  // random number stream.
  auto skip_redundant_repartition() const -> bool { return skip_redundant_repartition_; }
  auto set_skip_redundant_repartition(bool skip) -> void { skip_redundant_repartition_ = skip; }
  auto repartitioning_enabled() const -> bool { return repartitioning_enabled_; }
  auto set_repartitioning_enabled(bool repartitioning_enabled) -> void {
    repartitioning_enabled_ = repartitioning_enabled; }

  // Other moves and features are enabled selectively depending on config
  auto alpha_move_enabled() const -> bool { return alpha_move_enabled_; }
  auto set_alpha_move_enabled(bool enabled) -> void {
    if (enabled && freerate_) {
      throw std::invalid_argument("Continuous Gamma site rates cannot be combined with FreeRate site rates");
    }
    alpha_move_enabled_ = enabled; }
  auto mu_move_enabled() const -> bool { return mu_move_enabled_; }
  auto set_mu_move_enabled(bool enabled) -> void {
    mu_move_enabled_ = enabled; }
  // Whether the exchangeabilities and the frequencies of the substitution model are sampled.  Both
  // default to on, which is what Delphy has always done with HKY85's kappa and frequencies; the
  // frequency move does nothing unless the frequency mode is `estimated`.
  auto subst_exchangeability_move_enabled() const -> bool {
    return subst_exchangeability_move_enabled_; }
  auto set_subst_exchangeability_move_enabled(bool enabled) -> void {
    subst_exchangeability_move_enabled_ = enabled; }
  auto subst_frequencies_move_enabled() const -> bool { return subst_frequencies_move_enabled_; }
  auto set_subst_frequencies_move_enabled(bool enabled) -> void {
    subst_frequencies_move_enabled_ = enabled; }
  auto final_pop_size_move_enabled() const -> bool { return final_pop_size_move_enabled_; }
  auto set_final_pop_size_move_enabled(bool enabled) -> void {
    final_pop_size_move_enabled_ = enabled; }
  auto pop_growth_rate_move_enabled() const -> bool { return pop_growth_rate_move_enabled_; }
  auto set_pop_growth_rate_move_enabled(bool enabled) -> void {
    pop_growth_rate_move_enabled_ = enabled; }
  auto skygrid_tau_move_enabled() const -> bool { return skygrid_tau_move_enabled_; }
  auto set_skygrid_tau_move_enabled(bool enabled) -> void {
    skygrid_tau_move_enabled_ = enabled; }
  auto skygrid_low_gamma_barrier_enabled() const -> bool { return skygrid_low_gamma_barrier_enabled_; }
  auto set_skygrid_low_gamma_barrier_enabled(bool enabled) -> void {
    skygrid_low_gamma_barrier_enabled_ = enabled;
  }

  // Diagnostic for validating the Skygrid HMC move.  When enabled, every trajectory step compares
  // its analytic forces against a central finite difference of the very potential the move
  // evaluates, and records the largest relative discrepancy seen since the last reset.  Off by
  // default; it draws no random numbers and leaves the state it inspects unchanged, so the chain is
  // identical with it on, but it costs O(M) extra posterior evaluations per step.
  auto skygrid_hmc_force_check_enabled() const -> bool { return skygrid_hmc_force_check_enabled_; }
  auto set_skygrid_hmc_force_check_enabled(bool enabled) -> void {
    skygrid_hmc_force_check_enabled_ = enabled; }
  auto skygrid_hmc_force_check_step() const -> double { return skygrid_hmc_force_check_step_; }
  auto set_skygrid_hmc_force_check_step(double d_gamma) -> void {
    skygrid_hmc_force_check_step_ = d_gamma; }
  // Largest |f_analytic - f_numeric| / max(1, |f_analytic|, |f_numeric|) over every knot and every
  // trajectory step since the last reset.  Zero if the check has never run.
  auto skygrid_hmc_max_force_discrepancy() const -> double { return skygrid_hmc_max_force_discrepancy_; }
  // The same discrepancy divided by what the comparison can resolve, which is the larger of 1e-4 of
  // the force's own scale and the round-off floor of the central difference itself,
  // `eps max(|U_plus|, |U_minus|) / d_gamma`.  A central difference of a potential of magnitude |U|
  // simply cannot resolve a derivative to better than that, and at deep-time spans |U| reaches 1e8,
  // where the floor is 1e-4 absolute and a fixed relative gate measures the floor rather than the
  // gradient.  A value below 1 means every check agreed to within its own resolution.
  auto skygrid_hmc_max_force_discrepancy_over_resolution() const -> double {
    return skygrid_hmc_max_force_over_resolution_; }
  auto reset_skygrid_hmc_force_check() -> void {
    skygrid_hmc_max_force_discrepancy_ = 0.0, skygrid_hmc_force_checks_ = 0,
    skygrid_hmc_max_force_over_resolution_ = 0.0,
    skygrid_hmc_worst_force_analytic_ = 0.0, skygrid_hmc_worst_force_numeric_ = 0.0,
    skygrid_hmc_worst_force_gamma_ = 0.0, skygrid_hmc_worst_force_min_gamma_ = 0.0; }
  auto skygrid_hmc_force_checks() const -> int64_t { return skygrid_hmc_force_checks_; }
  // The state at the worst discrepancy: the two force values, the knot value differentiated, and the
  // smallest knot value of the curve at that point (populations below exp(-745) underflow to zero).
  auto skygrid_hmc_worst_force_analytic() const -> double { return skygrid_hmc_worst_force_analytic_; }
  auto skygrid_hmc_worst_force_numeric() const -> double { return skygrid_hmc_worst_force_numeric_; }
  auto skygrid_hmc_worst_force_gamma() const -> double { return skygrid_hmc_worst_force_gamma_; }
  auto skygrid_hmc_worst_force_min_gamma() const -> double { return skygrid_hmc_worst_force_min_gamma_; }

  // When paranoid mode is on, force full tree integrity checks even in release builds.
  // Profiling showed these checks consume ~23% of runtime; they have not failed for many months
  // of intense use, so they are off by default in release builds (always on in debug builds).
  auto paranoid() const -> bool { return paranoid_; }
  auto set_paranoid(bool paranoid) -> void { paranoid_ = paranoid; }

 private:
  friend struct Kernel_test_peer;
  std::shared_ptr<Spr_trace> spr_trace_;

  ctpl::thread_pool* thread_pool_;
  std::mt19937 bitgen_;
  uint32_t prng_seed_;
  Phylo_tree tree_;

  int64_t step_;
  int local_moves_per_global_move_;
  int64_t next_global_move_step_;
  
  Partition tree_partition_;
  int num_parts_;
  int target_coal_prior_cells_;
  int coal_prior_grid_max_cells_;
  double coal_prior_grid_tolerance_;
  bool coal_prior_trace_retargets_ = false;
  double coal_prior_fixed_t_step_ = 0.0;
  bool skip_fixed_tip_moves_ = false;
  Local_move_mix local_move_mix_{};
  Long_range_regraft_settings long_range_regraft_{};
  Long_range_regraft_counts long_range_regraft_counts_{};
  std::mt19937_64 long_range_regraft_bitgen_{};
  // Grouped constant sites whose reference state differs from their group's state, for `long_range_regraft_ref_version_`
  std::shared_ptr<const std::vector<int>> long_range_regraft_ref_mismatches_;
  int64_t long_range_regraft_ref_version_ = -1;
  // Statistics of the rate multipliers of the grouped constant sites, for `long_range_regraft_tail_nu_version_`
  std::shared_ptr<const lr::Tail_stats> long_range_regraft_tail_stats_;
  int64_t long_range_regraft_tail_nu_version_ = -1;
  int64_t long_range_regraft_last_step_ = -1;  // batch boundary of the last proposals
  auto long_range_regraft_due() const -> bool;
  auto run_long_range_regrafts() -> void;
  Local_block_settings local_block_{};
  Local_block_counts local_block_counts_{};
  std::mt19937_64 local_block_choice_bitgen_{}, local_block_accept_bitgen_{}, local_block_paths_bitgen_{};
  std::shared_ptr<const std::vector<int>> local_block_ref_mismatches_;
  int64_t local_block_ref_version_ = -1;
  // Statistics of the rate multipliers of the local block's grouped constant sites, for `local_block_tail_nu_version_`
  std::shared_ptr<const lr::Tail_stats> local_block_tail_stats_;
  int64_t local_block_tail_nu_version_ = -1;
  int64_t local_block_last_step_ = -1;
  Boundary_move_order boundary_move_order_ = Boundary_move_order::lr_first;
  auto local_block_due() const -> bool;
  auto run_local_blocks() -> void;
  auto freeze_auto_tune_if_due(Auto_tune& a, int& count) -> void;
  auto run_boundary_moves() -> void;
  int pop_moves_per_global_move_ = 50;
  bool fast_global_step_ = false;
  double root_displace_scale_factor_ = 1.0;
  double coal_prior_grid_span_at_retarget_ = 0.0;
  std::vector<std::vector<Partition_part_info>> partition_stencils_;
  bool threshold_partitioning_ = false;
  double threshold_partition_min_fraction_ = 0.5;
  double threshold_partition_max_fraction_ = 1.0;
  int threshold_partition_min_ratio_ = 4;
  double threshold_partition_single_part_probability_ = 0.02;
  // Bounds of the threshold partition in use; 0 when the current draw is a single part without constraint
  int threshold_max_cut_tips_ = 0;
  int threshold_min_cut_tips_ = 0;
  int64_t threshold_partitions_drawn_ = 0;
  int64_t threshold_partitions_single_part_ = 0;
  int64_t threshold_partition_parts_drawn_ = 0;
  mutable bool partition_stencils_valid_ = false;
  mutable int64_t next_partition_stencil_refresh_step_;
  bool force_repartition_ = false;
  std::vector<std::mt19937> subbitgens_;
  std::vector<Subrun> subruns_;
  std::array<Move_counts, k_num_move_kinds> move_counts_{};

  // Calibrations, their target nodes in `tree_`, and the part of the calibration prior contributed by
  // calibrated nodes that no part can move during the current local batch (cut points).
  Calibration_set calibrations_;
  std::vector<Node_index> calibration_nodes_;
  double frozen_calibration_log_prior_ = 0.0;

  Real_sequence original_ref_sequence_;                    // Only nonempty in debug builds!
  Node_vector<Sequence_overlay> original_sequences_;       // Only nonempty in debug builds!
  Node_vector<Interval_set<>> original_missing_sites_all_; // Only nonempty in debug builds!
  auto save_original_sequences() -> void;
  auto assert_cur_tip_sequences_compatible_with_original_ones() -> void;

  bool paranoid_ = false;
  bool only_displacing_inner_nodes_ = false;
  bool topology_moves_enabled_ = true;
  bool repartitioning_enabled_ = true;
  bool skip_redundant_repartition_ = false;
  bool incremental_calibration_targets_ = true;
  bool alpha_move_enabled_ = false;
  std::optional<Relaxed_clock_model> relaxed_clock_{};
  Node_vector<double> rho_{};                        // one per node with a relaxed clock, empty otherwise
  bool relaxed_clock_dispersion_move_enabled_ = true;
  Relaxed_clock_move_counts relaxed_clock_move_counts_{};
  std::optional<Freerate_model> freerate_{};
  std::vector<uint8_t> freerate_category_{};         // one per site with FreeRate, empty otherwise
  std::vector<int64_t> freerate_category_counts_{};  // sites per category
  Freerate_move_counts freerate_move_counts_{};
  bool site_partition_rate_move_enabled_ = true;
  double site_partition_rate_prior_concentration_ = 1.0;
  int64_t site_partition_rate_moves_proposed_ = 0;
  int64_t site_partition_rate_moves_accepted_ = 0;
  Site_partition_config site_partition_config_{};  // empty unless the user gave one
  Site_partition site_partition_{};
  std::vector<double> site_partition_rates_{};
  bool mu_move_enabled_ = true;
  bool subst_exchangeability_move_enabled_ = true;
  bool subst_frequencies_move_enabled_ = true;
  bool final_pop_size_move_enabled_ = true;
  bool pop_growth_rate_move_enabled_ = true;
  bool skygrid_tau_move_enabled_ = false;  // tau can either be fixed, or inferred with a gamma prior (as in Gill et al 2012, Eq. 15)
  bool skygrid_low_gamma_barrier_enabled_ = true;
  bool skygrid_hmc_force_check_enabled_ = false;
  double skygrid_hmc_force_check_step_ = 1e-4;
  mutable double skygrid_hmc_max_force_discrepancy_ = 0.0;
  mutable double skygrid_hmc_max_force_over_resolution_ = 0.0;
  mutable int64_t skygrid_hmc_force_checks_ = 0;
  mutable double skygrid_hmc_worst_force_analytic_ = 0.0;
  mutable double skygrid_hmc_worst_force_numeric_ = 0.0;
  mutable double skygrid_hmc_worst_force_gamma_ = 0.0;
  mutable double skygrid_hmc_worst_force_min_gamma_ = 0.0;

  // Parameters
  std::shared_ptr<const Pop_model> pop_model_;
  double pop_inv_n0_prior_alpha_;
  double pop_inv_n0_prior_beta_;
  double pop_g_prior_mu_;
  double pop_g_prior_scale_;
  double pop_g_move_window_ = 1.0 / 365.0;
  double pop_g_min_;
  double pop_g_max_;
  double skygrid_tau_;
  double skygrid_tau_prior_alpha_;
  double skygrid_tau_prior_beta_;
  double skygrid_low_gamma_barrier_loc_;
  double skygrid_low_gamma_barrier_scale_;
  double skygrid_inv_nbar_prior_alpha_;
  double skygrid_inv_nbar_prior_beta_;
  double alpha_;
  Site_vector<double> nu_;
  Subst_model subst_model_;
  double subst_exchangeability_prior_log_mean_transition_ = 1.0;
  double subst_exchangeability_prior_log_mean_other_ = 0.0;
  double subst_exchangeability_prior_sd_ = 1.25;
  double mu_prior_alpha_;
  double mu_prior_beta_;

  bool mpox_hack_enabled_ = false;
  double mpox_mu_ = 0.0;
  double mpox_mu_star_ = 0.0;

  // Derived quantities
  mutable bool derived_quantities_valid_ = false;
  mutable int64_t last_revalidation_step_ = 0;
  mutable double t_max_tip_ = std::numeric_limits<double>::quiet_NaN();
  mutable Global_evo_model evo_;
  mutable double log_G_ = std::numeric_limits<double>::quiet_NaN();
  mutable Partition_vector<Seq_vector<double>> Ttwiddle_beta_a_ = {};
  mutable int num_muts_ = -1;
  mutable double log_coalescent_prior_ = std::numeric_limits<double>::quiet_NaN();
  // log P_exact - log P_cell of the current genealogy when the exact correction is on, exactly 0.0 otherwise
  mutable double log_coal_exact_correction_ = 0.0;
  bool exact_coalescent_correction_ = false;
  bool global_scale_move_enabled_ = false;
  Global_scale_anchors global_scale_anchors_ = Global_scale_anchors::youngest_sample;
  bool global_scale_batched_ = false;
  int evo_moves_every_ = 1;
  int64_t num_global_steps_ = 0;
  bool global_scale_refits_skygrid_ = false;
  int scale_sweeps_per_global_move_ = 1;
  double global_scale_move_window_ = 0.1;
  int global_scale_moves_per_global_move_ = 1;
  History_storage history_storage_ = History_storage::copy;
  History_profile history_profile_ = History_profile::off;
  mutable History_cost history_cost_{};
  bool count_rates_ = false;
  std::optional<Tail_counts> reference_tail_;
  mutable std::shared_ptr<const Reference_counts> reference_counts_;
  mutable int64_t counts_version_ = -1;
  mutable bool tail_callable_ = false;
  auto use_reference_counts() const -> bool;
  auto refresh_counts(std::vector<Site_index> changed) const -> void;
  bool split_model_ = false;
  mutable Long_cost long_cost_{};
  mutable int64_t last_fill_ref_ = -1, last_fill_layout_ = -1, last_fill_rate_ = -1;
  mutable Partition_vector<Site_evo_model> last_fill_models_;
  auto fill_dense_rates(std::vector<double>& out, bool temporary) const -> void;
  auto temporary_rates() const -> std::vector<double>;
  History_mode history_mode_ = History_mode::off;
  std::array<Sparse_stats, 2> sparse_stats_{};
  double history_gibbs_weight_ = 0.0;
  int history_gibbs_sites_per_move_ = 1;
  int site_history_refreshes_per_global_move_ = 0;
  bool site_history_refresh_parallel_ = false;
  bool mutation_flux_enabled_ = false;
  Global_mutation_flux global_mutation_flux_{};
  Site_refresh_weights site_history_refresh_weights_ = Site_refresh_weights::uniform;
  double site_history_refresh_uniform_fraction_ = 1.0;
  mutable std::vector<Site_index> alignment_variable_sites_;
  mutable bool alignment_variable_sites_known_ = false;
  double marginal_node_time_weight_ = 0.0;
  double marginal_node_time_window_ = 0.5;
  double ratio_move_weight_ = 0.0;
  double ratio_move_window_ = 0.5;
  bool ratio_move_anchor_calibrated_ = false;
  History_gibbs_stats history_gibbs_stats_{};
  int64_t pop_size_proposed_ = 0;
  int64_t pop_size_accepted_ = 0;
  int64_t pop_growth_proposed_ = 0;
  int64_t pop_growth_accepted_ = 0;
  int64_t pop_growth_out_of_bounds_ = 0;
  bool global_warp_move_enabled_ = false;
  double global_warp_move_window_ = 0.05;
  int64_t global_warp_proposed_ = 0;
  int64_t global_warp_accepted_ = 0;
  double global_warp_abs_dlogT_accepted_ = 0.0;
  double global_warp_sq_dlogT_accepted_ = 0.0;
  int64_t global_scale_proposed_ = 0;
  int64_t global_scale_accepted_ = 0;
  double global_scale_abs_u_accepted_ = 0.0;
  double global_scale_max_abs_residual_ = 0.0;
  int node_hmc_trajectories_ = 0;
  double node_hmc_dt_scale_ = 1.0;
  int node_hmc_steps_ = 25;
  double node_hmc_eta_mass_ = std::numeric_limits<double>::quiet_NaN();  // fixed at the first trajectory
  Node_hmc_stats node_hmc_stats_{};
  int64_t exact_batches_proposed_ = 0;
  int64_t exact_batches_accepted_ = 0;
  bool timing_enabled_ = false;
  mutable Run_timing timing_{};
  mutable double log_other_priors_ = std::numeric_limits<double>::quiet_NaN();
  mutable double log_calibration_prior_ = 0.0;
  mutable Seq_matrix<int> num_muts_ab_ = {};
  mutable Seq_vector<int> state_frequencies_of_ref_sequence_ = {};

  // Statistics of the reference sequence that take a pass over every site.  They depend only on the reference sequence, the
  // site partitions and the site rates nu_l.  On long references these passes dominate a recomputation of the derived
  // quantities, which happens several times per global step, so they are kept here and recomputed only when one of their
  // inputs has changed; a recomputation runs the same code on the same inputs, so the values are the same bit for bit.
  //
  // Every input carries a version counter.  `ref_version_` is bumped wherever the reference sequence of `tree_` can change:
  // `normalize_root`, every restoration of `tree_` from a snapshot, every non-const call of `tree()` and every call of the
  // public `invalidate_derived_quantities()` (so code outside Run that edits the tree and then invalidates, as it must
  // already, gets a full recomputation exactly as before).  Inside Run, the places that invalidate the derived
  // quantities without being able to change the reference sequence use `invalidate_derived_quantities_same_reference()`.
  struct Ref_site_stats {
    // `state_frequencies` depends on the reference sequence and the site partitions only; `ntwiddle_beta_a` on the site
    // rates too, so a new draw of the site rates recomputes only the latter.
    bool valid = false;
    int64_t ref_version = -1;
    int64_t site_layout_version = -1;
    Partition_vector<Seq_vector<int>> state_frequencies;
    bool ntwiddle_valid = false;
    int64_t evo_nu_l_version = -1;
    Partition_vector<Seq_vector<double>> ntwiddle_beta_a;
  };
  mutable Ref_site_stats ref_site_stats_;
  mutable int64_t ref_version_ = 0;   // bumped whenever the reference sequence of `tree_` may have changed
  int64_t nu_version_ = 0;            // bumped whenever `nu_` changes
  int64_t site_layout_version_ = 0;   // bumped whenever `evo_.partition_for_site` changes
  mutable int64_t evo_nu_l_version_ = -1;  // the `nu_version_` that `evo_.nu_l` was last copied from
  mutable int64_t nu_sums_version_ = -1;   // the `nu_version_` that the two sums below were computed for
  mutable double nu_sum_ = 0.0;
  mutable double nu_sum_log_ = 0.0;
  auto cur_ref_site_stats() const -> const Ref_site_stats&;
  auto ref_site_stats_inputs_unchanged() const -> bool;
  mutable int64_t nu_l_all_ones_version_ = -2;  // the `evo_nu_l_version_` that `nu_l_all_ones_` describes
  mutable bool nu_l_all_ones_ = false;
  auto evo_nu_l_all_ones() const -> bool;

  // The subruns read `evo_` through one immutable copy that they all share (`shared_evo_`), and the cumulative
  // per-site rates of the reference sequence through one shared table (`ref_cum_Q_l_`), instead of each holding and
  // recomputing its own.  Each is renewed only when one of its inputs differs from those it was made from: the
  // per-site arrays of `evo_` are keyed on `site_layout_version_` and `evo_nu_l_version_`, the per-partition models
  // are compared by value, and the table is also keyed on `ref_version_`.  Both are recomputed by the same code on
  // equal inputs, so their values are the same bit for bit as a recomputation.  The copy is only renewed when the
  // subruns are given their parameters, after they have released the old one, so that it can be rewritten in place.
  mutable std::shared_ptr<Global_evo_model> shared_evo_;
  mutable int64_t shared_evo_site_layout_version_ = -1;
  mutable int64_t shared_evo_nu_l_version_ = -1;
  mutable std::shared_ptr<Reference_rates> ref_cum_Q_l_;
  mutable int64_t ref_cum_Q_l_ref_version_ = -1;
  mutable int64_t ref_cum_Q_l_site_layout_version_ = -1;
  mutable int64_t ref_cum_Q_l_nu_l_version_ = -1;
  mutable Partition_vector<Site_evo_model> ref_cum_Q_l_partition_models_;
  auto cur_shared_evo() const -> std::shared_ptr<const Global_evo_model>;
  auto cur_ref_cum_Q_l() const -> std::shared_ptr<const Reference_rates>;
  auto ref_cum_Q_l_is_current() const -> bool;
  auto invalidate_derived_quantities_same_reference() -> void { derived_quantities_valid_ = false; }

  mutable Scalable_coalescent_prior coalescent_prior_;
  mutable std::vector<Very_scalable_coalescent_prior_part> coalescent_prior_parts_;

  auto refresh_partition_stencils() -> void;
  auto threshold_partitioning_active() const -> bool { return threshold_partitioning_ && num_parts_ > 1; }
  auto draw_threshold_partition_stencil() -> std::vector<Partition_part_info>;
  auto constrain_threshold_root_part() -> void;
  auto check_threshold_partition_kept() const -> void;
  auto run_threshold_partition_local_moves(int count) -> void;
  auto repartition() -> void;
  auto reassemble() -> void;
  auto normalize_root() -> void;
  auto push_tree_to_subruns() -> void;
  auto push_global_params_to_subruns() -> void;
  auto push_branch_rates_to_subruns() -> void;
  auto reset_very_scalable_coalescent_parts() -> void;
  auto assign_calibrations_to_subruns() -> void;
  auto assign_free_topology_calibrations_to_subruns() -> void;
  auto check_free_topology_calibrations() const -> void;
  // Empty if the exact coalescent correction supports topology moves in the current configuration, else why not
  auto free_topology_exact_correction_problem() const -> std::string;
  
  auto recalc_derived_quantities() const -> void;
  auto check_derived_quantities() const -> void;
  auto check_global_and_local_totals_match() const -> void;

  auto derive_evo() const -> void;

  auto run_local_moves(int count) -> void;
  auto run_local_moves_untimed(int count) -> void;
  auto run_corrected_local_batch(int count) -> void;
  auto calc_cur_log_coalescent_exact() const -> double;
  // The exact Kingman density's population moves need the genealogy reduced to its event intervals,
  // cut at the Skygrid knots.  Built once per move; the genealogy does not change inside one.
  auto make_skygrid_exact_events() const -> Exact_coalescent_events;
  auto run_global_moves() -> void;
  
  auto mu_move() -> void;
  auto mpox_hack_moves() -> void;
  auto draw_freerate_categories(const Freerate_site_groups& grouped, const std::vector<int>& M_l,
                                const std::vector<double>& exposure_l) -> void;
  auto apply_subst_model(Subst_model model, const Site_evo_model& site_evo) -> void;
  auto site_partition_rate_moves() -> void;
  auto pop_size_move() -> void;
  auto pop_growth_rate_move() -> void;
  auto fast_exp_pop_moves() -> void;
  auto global_scale_move() -> void;
  auto global_warp_move() -> void;
  auto check_global_warp_move_supported() const -> void;
  auto timed_mu_move() -> void;
  auto skygrid_moves() -> void;
  auto node_hmc_move() -> void;
  auto site_history_refresh_moves() -> void;
  auto check_global_scale_move_supported() const -> void;
  auto skygrid_tau_move() -> void;
  auto skygrid_gammas_hmc_move() -> void;
  auto skygrid_gammas_zero_mode_gibbs_move() -> void;
};

}  // namespace delphy

#endif // DELPHY_RUN_H_
