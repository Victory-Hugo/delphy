#ifndef DELPHY_BRANCH_RATES_H_
#define DELPHY_BRANCH_RATES_H_

#include <cmath>
#include <ranges>
#include <span>
#include <string>
#include <vector>

#include "absl/random/bit_gen_ref.h"

#include "evo_model.h"
#include "phylo_tree.h"

namespace delphy {

// Uncorrelated lognormal relaxed clock (Drummond et al 2006), as frozen in protocol M20.  The branch that ends at
// node b evolves at mu rho_b times the site and partition rates; the multipliers are independent draws from
// LogNormal(-s^2/2, s), whose mean is one, and the dispersion s has an exponential prior.  The root has no incoming
// branch and no multiplier.  The absolute time scale still comes only from the sample dates, the calibrations or the
// prior on mu: rho has mean one and adds no scale of its own.
//
// The multipliers live in a Node_vector<double> indexed by the node at the lower end of the branch ("the incoming
// branch follows its lower node"), which is what makes the SPR mapping of M20 section 4 a same-dimension bijection.
// The entry at the root is kept at one and never enters a density.
struct Relaxed_clock_model {
  double s = 0.3;             // dispersion of log rho
  double s_prior_mean = 0.3;  // mean of the exponential prior on s

  auto operator==(const Relaxed_clock_model& that) const -> bool = default;
};

// Throws std::invalid_argument unless s and s_prior_mean are positive and finite
auto validate_relaxed_clock(const Relaxed_clock_model& model) -> void;

// Throws std::invalid_argument unless every entry is positive and finite and the entry at `root` is exactly one
auto validate_branch_rates(std::span<const double> rho, Node_index root) -> void;

// log LogNormal(rho; mean one, dispersion s), the prior of one multiplier, normalization included; -inf outside
// the support
auto calc_log_branch_rate_prior_term(double rho, double s) -> double;

// sum over the branches of log LogNormal(rho_b; mean one, dispersion s), skipping `root`; -inf if s <= 0 or any
// multiplier is not positive
auto calc_log_branch_rate_prior(std::span<const double> rho, Node_index root, double s) -> double;

// log of the Exponential(mean) density of s; -inf for s <= 0
auto calc_log_dispersion_prior(double s, double mean) -> double;

// E_b = sum_l mu_l nu_l integral_b q_{s_l(t)} dt, the strict-clock exposure of the branch that ends at `b`: the
// quantity that `calc_branch_log_G` multiplies by the rate of the branch.  `lambda_b` must be `lambda_i[b]`, the
// mutation rate at the lower end of the branch.
auto calc_branch_exposure(
    const Phylo_tree& tree,
    Branch_index b,
    double lambda_b,
    const Global_evo_model& evo)
    -> double;

// The exposures of every branch of the tree, with the entry at the root left at zero
auto calc_branch_exposures(
    const Phylo_tree& tree,
    const Node_vector<double>& lambda_i,
    const Global_evo_model& evo)
    -> Node_vector<double>;

// A path across several branches runs at a rate that is constant on each branch.  The proposals that sample a
// mutational history along such a path (`sample_mutational_history`) assume one homogeneous rate, so the path is
// mapped to "effective time", in which every segment is stretched by the rate of its branch, the history is drawn
// there, and the event times are mapped back.  Forward and reverse proposal densities use the same map, so the
// Metropolis-Hastings ratio stays exact (M20 section 5).
//
// The segments are listed from the end of the path (`t_end`, effective time zero) backwards, each with the real
// duration it covers and the rate that applies over it.
class Rate_segments {
 public:
  Rate_segments() = default;

  // Appends a segment of real duration `duration` at rate `rate`, immediately before the segments already added
  auto push_back(double duration, double rate) -> void;

  auto num_segments() const -> int { return static_cast<int>(std::ssize(segments_)); }
  auto total_real_time() const -> double { return total_real_; }
  auto total_effective_time() const -> double { return total_effective_; }

  // Real time measured backwards from the end of the path -> effective time, and back.  Both are strictly
  // increasing and mutually inverse; outside [0, total] the ends are returned.
  auto to_effective(double real_before_end) const -> double;
  auto from_effective(double effective_before_end) const -> double;

  // True when every segment has rate one, in which case both maps are the identity
  auto is_identity() const -> bool;

  // The rate of the segment that holds `real_before_end`; the nearest segment's rate outside the path
  auto rate_at(double real_before_end) const -> double;

 private:
  struct Segment {
    double duration;
    double rate;
    double real_before_end;        // real time from the end of the path to the far end of this segment
    double effective_before_end;   // the same in effective time
  };
  std::vector<Segment> segments_;
  double total_real_ = 0.0;
  double total_effective_ = 0.0;
};

// The genetic prior of a path that crosses several branches, each at its own rate.  `calc_branch_log_G` treats such
// a path as one branch of duration `T_to_X` at one rate: correct under a strict clock, because for the sites in
// question the path really is one continuous chain whatever node boundaries it crosses.  Under a relaxed clock the
// chain is piecewise homogeneous, and the generalization is exactly the effective time of `Rate_segments`: in that
// coordinate the path is homogeneous again, so the exposure uses effective durations and each explicit mutation
// picks up a factor rho of its own segment.
//
// `muts` are the mutations on the path, in increasing time order, with `t` in real time; `t_end` is the real time
// at the end of the path (the lower end, which `segments` measures backwards from).  `lambda_at_end` is the
// mutation rate of the sites of this path at that end.
//
// The sum of log rho over the mutations is returned separately as `log_rho_of_muts`: it cancels against the same
// term in the proposal density (the Jacobian of the map from effective to real time), so a caller that needs the
// Metropolis-Hastings ratio alone can leave it out of both.
struct Relaxed_path_log_G {
  double log_G;             // includes log_rho_of_muts
  double log_rho_of_muts;
};
template<typename Mutation_range>
auto calc_relaxed_path_log_G(
    const Rate_segments& segments,
    double t_end,
    double lambda_at_end,
    const Global_evo_model& evo,
    const Mutation_range& muts)
    -> Relaxed_path_log_G {

  // In effective time the path runs from `U` before the end to the end, homogeneously
  auto U = segments.total_effective_time();
  auto result = -lambda_at_end * U;
  auto log_rho = 0.0;
  for (const auto& m : muts | std::views::reverse) {
    auto l = m.site;
    // The effective time between the mutation and the end of the path
    auto u_m = segments.to_effective(t_end - m.t);
    auto rho_m = segments.rate_at(t_end - m.t);
    // Move the exposure of the segment before the mutation from the state after it to the state before it
    result -= evo.mu_l(l) * evo.nu_l[l] * (evo.q_l_a(l, m.from) - evo.q_l_a(l, m.to)) * (U - u_m);
    result += std::log(evo.mu_l(l) * evo.nu_l[l] * evo.q_l_ab(l, m.from, m.to));
    result += std::log(rho_m);
    log_rho += std::log(rho_m);
  }
  return {.log_G = result, .log_rho_of_muts = log_rho};
}

auto branch_rates_to_string(std::span<const double> rho, Node_index root) -> std::string;

// Mean and coefficient of variation of the multipliers, skipping `root`; {1, 0} for a tree with no branch
struct Branch_rate_summary {
  double mean;
  double coefficient_of_variation;
};
auto summarize_branch_rates(std::span<const double> rho, Node_index root) -> Branch_rate_summary;

}  // namespace delphy

#endif
