#include "skygrid_refit.h"

#include <algorithm>
#include <cmath>

#include "absl/log/check.h"

namespace delphy {

Skygrid_refit::Skygrid_refit(const Coalescent_event_times& events, const Skygrid_pop_model& model, double tau)
    : num_coalescences_(model.M() + 1, 0.0), exposure_(model.M() + 1, 0.0), tau_{tau} {

  CHECK(model.type() == Skygrid_pop_model::Type::k_staircase);
  auto M = model.M();

  auto num_lineages = 1;
  auto prev = 0.0;
  auto have_prev = false;
  auto k = 0;  // interval of `prev`
  for (const auto& change : merged_lineage_changes(events)) {
    if (not have_prev) { k = std::min(M, model.interval_containing_t(change.t)); }
    if (have_prev) {
      auto pairs = 0.5 * static_cast<double>(num_lineages) * (num_lineages - 1);
      while (k < M && model.x(k) < change.t) {
        if (model.x(k) > prev) {
          exposure_[k] += pairs * (model.x(k) - prev);
          prev = model.x(k);
        }
        ++k;
      }
      exposure_[k] += pairs * (change.t - prev);
    }
    prev = change.t;
    have_prev = true;
    num_lineages += change.delta_k;
    if (change.delta_k > 0) { num_coalescences_[std::clamp(model.interval_containing_t(change.t), 0, M)] += 1.0; }
  }

  auto total_n = 0.0;
  auto total_i = 0.0;
  for (k = 0; k <= M; ++k) {
    total_n += num_coalescences_[k];
    total_i += exposure_[k];
  }
  if (not (total_n > 0.0 && total_i > 0.0 && std::isfinite(total_i) && tau > 0.0 && std::isfinite(tau))) { return; }

  // Newton's method with step halving on the convex negative log density, from the best constant curve
  mode_.assign(M + 1, std::log(total_i / total_n));
  auto objective = [&](const std::vector<double>& gamma) {
    auto result = 0.0;
    for (auto j = 0; j <= M; ++j) {
      result += num_coalescences_[j] * gamma[j] + exposure_[j] * std::exp(-gamma[j]);
      if (j > 0) { result += 0.5 * tau_ * (gamma[j] - gamma[j-1]) * (gamma[j] - gamma[j-1]); }
    }
    return result;
  };
  auto step = std::vector<double>(M + 1);
  auto trial = std::vector<double>(M + 1);
  auto value = objective(mode_);
  for (auto iter = 0; iter != 200; ++iter) {
    if (not factorize()) { return; }
    auto largest = 0.0;
    for (auto j = 0; j <= M; ++j) {  // -gradient, then solve L L^T step = -gradient
      step[j] = -num_coalescences_[j] + exposure_[j] * std::exp(-mode_[j]);
      if (j > 0) { step[j] -= tau_ * (mode_[j] - mode_[j-1]); }
      if (j < M) { step[j] -= tau_ * (mode_[j] - mode_[j+1]); }
    }
    for (auto j = 0; j <= M; ++j) { step[j] = (step[j] - (j > 0 ? l_lower_[j-1] * step[j-1] : 0.0)) / l_diag_[j]; }
    for (auto j = M; j >= 0; --j) { step[j] = (step[j] - (j < M ? l_lower_[j] * step[j+1] : 0.0)) / l_diag_[j]; }
    for (auto j = 0; j <= M; ++j) { largest = std::max(largest, std::abs(step[j])); }
    if (not std::isfinite(largest)) { return; }

    if (largest < 1e-6) {  // quadratic convergence: after this last step the error is of the order of rounding
      for (auto j = 0; j <= M; ++j) { mode_[j] += step[j]; }
      if (not factorize()) { return; }
      for (auto j = 0; j <= M; ++j) { log_det_l_ += std::log(l_diag_[j]); }
      valid_ = std::isfinite(log_det_l_);
      return;
    }

    auto scale = std::min(1.0, 5.0 / largest);
    for (auto halving = 0; ; ++halving) {
      if (halving == 60) { return; }
      for (auto j = 0; j <= M; ++j) { trial[j] = mode_[j] + scale * step[j]; }
      auto trial_value = objective(trial);
      // Near the mode the decrease drowns in rounding, where the full step is safe
      if (trial_value <= value || (largest < 1e-3 && scale == 1.0)) {
        value = trial_value;
        break;
      }
      scale *= 0.5;
    }
    std::swap(mode_, trial);
  }
}

// The curvature at `mode_`, as L L^T
auto Skygrid_refit::factorize() -> bool {
  auto M = static_cast<int>(std::ssize(mode_)) - 1;
  l_diag_.resize(M + 1);
  l_lower_.assign(M + 1, 0.0);
  for (auto k = 0; k <= M; ++k) {
    auto h = exposure_[k] * std::exp(-mode_[k]) + (k > 0 ? tau_ : 0.0) + (k < M ? tau_ : 0.0);
    if (k > 0) { h -= l_lower_[k-1] * l_lower_[k-1]; }
    if (not (h > 0.0 && std::isfinite(h))) { return false; }
    l_diag_[k] = std::sqrt(h);
    if (k < M) { l_lower_[k] = -tau_ / l_diag_[k]; }
  }
  return true;
}

auto Skygrid_refit::standardize(const std::vector<double>& gamma) const -> std::vector<double> {
  CHECK(valid_);
  CHECK_EQ(std::ssize(gamma), std::ssize(mode_));
  auto n = std::ssize(mode_);
  auto z = std::vector<double>(n);
  for (auto k = 0; k != n; ++k) {
    z[k] = l_diag_[k] * (gamma[k] - mode_[k]);
    if (k + 1 < n) { z[k] += l_lower_[k] * (gamma[k+1] - mode_[k+1]); }
  }
  return z;
}

auto Skygrid_refit::restore(const std::vector<double>& z) const -> std::vector<double> {
  CHECK(valid_);
  CHECK_EQ(std::ssize(z), std::ssize(mode_));
  auto n = std::ssize(mode_);
  auto result = std::vector<double>(n);
  for (auto k = n - 1; k >= 0; --k) {
    auto rhs = z[k];
    if (k + 1 < n) { rhs -= l_lower_[k] * result[k+1]; }
    result[k] = rhs / l_diag_[k];
  }
  for (auto k = 0; k != n; ++k) { result[k] += mode_[k]; }
  return result;
}

}  // namespace delphy
