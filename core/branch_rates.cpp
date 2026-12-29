#include "branch_rates.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include <absl/log/check.h>
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"

#include "phylo_tree_calc.h"

namespace delphy {

auto validate_relaxed_clock(const Relaxed_clock_model& model) -> void {
  if (not (std::isfinite(model.s) && model.s > 0.0)) {
    throw std::invalid_argument(absl::StrFormat(
        "The relaxed clock dispersion must be positive, not %g", model.s));
  }
  if (not (std::isfinite(model.s_prior_mean) && model.s_prior_mean > 0.0)) {
    throw std::invalid_argument(absl::StrFormat(
        "The mean of the prior on the relaxed clock dispersion must be positive, not %g", model.s_prior_mean));
  }
}

auto validate_branch_rates(std::span<const double> rho, Node_index root) -> void {
  for (auto i = 0; i != std::ssize(rho); ++i) {
    if (i == root) {
      if (rho[i] != 1.0) {
        throw std::invalid_argument(absl::StrFormat(
            "The root has no incoming branch, so its rate multiplier must be 1, not %g", rho[i]));
      }
      continue;
    }
    if (not (std::isfinite(rho[i]) && rho[i] > 0.0)) {
      throw std::invalid_argument(absl::StrFormat(
          "The rate multiplier of the branch above node %d must be positive, not %g", i, rho[i]));
    }
  }
}

auto calc_log_branch_rate_prior_term(double rho, double s) -> double {
  if (not (std::isfinite(s) && s > 0.0)) { return -std::numeric_limits<double>::infinity(); }
  if (not (std::isfinite(rho) && rho > 0.0)) { return -std::numeric_limits<double>::infinity(); }
  // log rho_b ~ Normal(-s^2/2, s), so that E[rho_b] = 1
  auto lr = std::log(rho);
  auto z = (lr + 0.5 * s * s) / s;
  return -std::log(s) - 0.5 * std::log(2.0 * std::numbers::pi) - lr - 0.5 * z * z;
}

auto calc_log_branch_rate_prior(std::span<const double> rho, Node_index root, double s) -> double {
  if (not (std::isfinite(s) && s > 0.0)) { return -std::numeric_limits<double>::infinity(); }
  auto result = 0.0;
  for (auto i = 0; i != std::ssize(rho); ++i) {
    if (i == root) { continue; }
    auto term = calc_log_branch_rate_prior_term(rho[i], s);
    if (not std::isfinite(term)) { return -std::numeric_limits<double>::infinity(); }
    result += term;
  }
  return result;
}

auto calc_log_dispersion_prior(double s, double mean) -> double {
  if (not (std::isfinite(s) && s > 0.0)) { return -std::numeric_limits<double>::infinity(); }
  CHECK_GT(mean, 0.0);
  return -std::log(mean) - s / mean;
}

auto calc_branch_exposure(
    const Phylo_tree& tree,
    Branch_index b,
    double lambda_b,
    const Global_evo_model& evo)
    -> double {

  CHECK_NE(b, tree.root);
  auto t_P = tree.at_parent_of(b).t;
  auto t_X = tree.at(b).t;
  // `calc_branch_log_G` accumulates -lambda_X (t_X - t_P) and then, for every mutation, moves the exposure of the
  // segment [t_P, m.t) from the state after the mutation to the state before it.  The exposure is the negative of
  // that sum of rate-times-time terms.
  auto result = lambda_b * (t_X - t_P);
  for (const auto& m : tree.at(b).mutations | std::views::reverse) {
    auto l = m.site;
    result += evo.mu_l(l) * evo.nu_l[l] * (evo.q_l_a(l, m.from) - evo.q_l_a(l, m.to)) * (m.t - t_P);
  }
  return result;
}

auto calc_branch_exposures(
    const Phylo_tree& tree,
    const Node_vector<double>& lambda_i,
    const Global_evo_model& evo)
    -> Node_vector<double> {

  auto result = Node_vector<double>(std::ssize(tree), 0.0);
  for (const auto& node : index_order_traversal(tree)) {
    if (node == tree.root) { continue; }
    result[node] = calc_branch_exposure(tree, node, lambda_i.at(node), evo);
  }
  return result;
}

auto Rate_segments::push_back(double duration, double rate) -> void {
  CHECK_GE(duration, 0.0);
  CHECK_GT(rate, 0.0);
  total_real_ += duration;
  total_effective_ += duration * rate;
  segments_.push_back({.duration = duration,
                       .rate = rate,
                       .real_before_end = total_real_,
                       .effective_before_end = total_effective_});
}

auto Rate_segments::to_effective(double real_before_end) const -> double {
  if (real_before_end <= 0.0) { return 0.0; }
  if (real_before_end >= total_real_) { return total_effective_; }
  // The first segment whose far end is at or beyond `real_before_end` holds the point
  auto it = std::ranges::lower_bound(segments_, real_before_end, {},
                                     [](const Segment& s) { return s.real_before_end; });
  CHECK(it != segments_.end());
  auto near_real = it->real_before_end - it->duration;
  auto near_effective = it->effective_before_end - it->duration * it->rate;
  return near_effective + (real_before_end - near_real) * it->rate;
}

auto Rate_segments::from_effective(double effective_before_end) const -> double {
  if (effective_before_end <= 0.0) { return 0.0; }
  if (effective_before_end >= total_effective_) { return total_real_; }
  auto it = std::ranges::lower_bound(segments_, effective_before_end, {},
                                     [](const Segment& s) { return s.effective_before_end; });
  CHECK(it != segments_.end());
  auto near_real = it->real_before_end - it->duration;
  auto near_effective = it->effective_before_end - it->duration * it->rate;
  return near_real + (effective_before_end - near_effective) / it->rate;
}

auto Rate_segments::rate_at(double real_before_end) const -> double {
  CHECK(not segments_.empty());
  if (real_before_end <= 0.0) { return segments_.front().rate; }
  if (real_before_end >= total_real_) { return segments_.back().rate; }
  auto it = std::ranges::lower_bound(segments_, real_before_end, {},
                                     [](const Segment& s) { return s.real_before_end; });
  CHECK(it != segments_.end());
  return it->rate;
}

auto Rate_segments::is_identity() const -> bool {
  return std::ranges::all_of(segments_, [](const Segment& s) { return s.rate == 1.0; });
}

auto branch_rates_to_string(std::span<const double> rho, Node_index root) -> std::string {
  auto [mean, cv] = summarize_branch_rates(rho, root);
  return absl::StrFormat("mean %.4f, coefficient of variation %.4f over %d branches",
                         mean, cv, std::max<int>(0, static_cast<int>(std::ssize(rho)) - 1));
}

auto summarize_branch_rates(std::span<const double> rho, Node_index root) -> Branch_rate_summary {
  auto n = 0;
  auto sum = 0.0;
  auto sum_sq = 0.0;
  for (auto i = 0; i != std::ssize(rho); ++i) {
    if (i == root) { continue; }
    ++n;
    sum += rho[i];
    sum_sq += rho[i] * rho[i];
  }
  if (n == 0) { return {.mean = 1.0, .coefficient_of_variation = 0.0}; }
  auto mean = sum / n;
  auto var = std::max(0.0, sum_sq / n - mean * mean);
  return {.mean = mean, .coefficient_of_variation = mean > 0.0 ? std::sqrt(var) / mean : 0.0};
}

}  // namespace delphy
