#include "freerate.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "absl/container/flat_hash_map.h"
#include "absl/random/distributions.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"

namespace delphy {

auto validate_freerate(const Freerate_model& model) -> void {
  auto K = model.num_categories();
  if (K < 1 || K > 255) {
    throw std::invalid_argument(absl::StrFormat("FreeRate needs between 1 and 255 categories, not %d", K));
  }
  if (std::ssize(model.r) != K) {
    throw std::invalid_argument(absl::StrFormat(
        "FreeRate has %d weights but %d rates", K, std::ssize(model.r)));
  }
  auto sum_w = 0.0;
  auto sum_x = 0.0;
  for (auto k = 0; k != K; ++k) {
    if (not (std::isfinite(model.w[k]) && model.w[k] > 0.0)) {
      throw std::invalid_argument(absl::StrFormat("FreeRate weight %d must be positive, not %g", k + 1, model.w[k]));
    }
    if (not (std::isfinite(model.r[k]) && model.r[k] > 0.0)) {
      throw std::invalid_argument(absl::StrFormat("FreeRate rate %d must be positive, not %g", k + 1, model.r[k]));
    }
    if (k > 0 && not (model.r[k - 1] < model.r[k])) {
      throw std::invalid_argument(absl::StrFormat(
          "FreeRate rates must be strictly increasing, but rate %d = %g is not below rate %d = %g",
          k, model.r[k - 1], k + 1, model.r[k]));
    }
    sum_w += model.w[k];
    sum_x += model.w[k] * model.r[k];
  }
  if (std::abs(sum_w - 1.0) > 1e-9) {
    throw std::invalid_argument(absl::StrFormat("FreeRate weights must sum to 1, not %.12g", sum_w));
  }
  if (std::abs(sum_x - 1.0) > 1e-9) {
    throw std::invalid_argument(absl::StrFormat(
        "The FreeRate mean relative rate sum_k w_k r_k must be 1, not %.12g", sum_x));
  }
  if (not (std::isfinite(model.weight_prior_concentration) && model.weight_prior_concentration > 0.0)) {
    throw std::invalid_argument("The concentration of the FreeRate weight prior must be positive");
  }
  if (not (std::isfinite(model.share_prior_concentration) && model.share_prior_concentration > 0.0)) {
    throw std::invalid_argument("The concentration of the FreeRate rate-share prior must be positive");
  }
}

auto make_initial_freerate(int num_categories, double weight_prior_concentration, double share_prior_concentration)
    -> Freerate_model {
  if (num_categories < 1) {
    throw std::invalid_argument(absl::StrFormat("FreeRate needs at least one category, not %d", num_categories));
  }
  auto K = num_categories;
  auto model = Freerate_model{};
  model.w.assign(K, 1.0 / K);
  model.r.resize(K);
  for (auto k = 0; k != K; ++k) { model.r[k] = 2.0 * (k + 1) / (K + 1); }
  model.weight_prior_concentration = weight_prior_concentration;
  model.share_prior_concentration = share_prior_concentration;
  validate_freerate(model);
  return model;
}

static auto log_dirichlet(const std::vector<double>& p, double a) -> double {
  auto K = std::ssize(p);
  auto result = std::lgamma(K * a) - K * std::lgamma(a);
  for (auto pk : p) { result += (a - 1.0) * std::log(pk); }
  return result;
}

auto calc_log_freerate_prior(const std::vector<double>& w, const std::vector<double>& x, double a, double b)
    -> double {
  auto K = std::ssize(w);
  if (K == 1) { return 0.0; }
  for (auto k = 0; k != K; ++k) {
    if (not (w[k] > 0.0) || not (x[k] > 0.0)) { return -std::numeric_limits<double>::infinity(); }
    if (k > 0 && not (x[k - 1] / w[k - 1] < x[k] / w[k])) { return -std::numeric_limits<double>::infinity(); }
  }
  return std::lgamma(K + 1.0) + log_dirichlet(w, a) + log_dirichlet(x, b);
}

auto calc_log_freerate_prior(const Freerate_model& model) -> double {
  auto x = std::vector<double>(model.num_categories());
  for (auto k = 0; k != model.num_categories(); ++k) { x[k] = model.x(k); }
  return calc_log_freerate_prior(model.w, x, model.weight_prior_concentration, model.share_prior_concentration);
}

auto group_freerate_sites(const std::vector<int>& num_muts_l, const std::vector<double>& exposure_l)
    -> Freerate_site_groups {
  if (std::ssize(num_muts_l) != std::ssize(exposure_l)) {
    throw std::invalid_argument("group_freerate_sites: inputs of different lengths");
  }
  auto result = Freerate_site_groups{};
  result.group_of_site.resize(num_muts_l.size());
  auto index = absl::flat_hash_map<std::pair<int, uint64_t>, int>{};
  for (auto l = 0; l != std::ssize(num_muts_l); ++l) {
    auto key = std::pair{num_muts_l[l], std::bit_cast<uint64_t>(exposure_l[l])};
    auto [it, inserted] = index.try_emplace(key, static_cast<int>(std::ssize(result.groups)));
    if (inserted) {
      result.groups.push_back({num_muts_l[l], exposure_l[l], 0});
    }
    ++result.groups[it->second].count;
    result.group_of_site[l] = it->second;
  }
  return result;
}

static auto log_terms(int num_muts, double exposure, const std::vector<double>& w, const std::vector<double>& r,
                      std::vector<double>& terms) -> double {
  auto K = std::ssize(w);
  terms.resize(K);
  auto max_term = -std::numeric_limits<double>::infinity();
  for (auto k = 0; k != K; ++k) {
    terms[k] = std::log(w[k]) + (num_muts == 0 ? 0.0 : num_muts * std::log(r[k])) - r[k] * exposure;
    max_term = std::max(max_term, terms[k]);
  }
  return max_term;
}

auto calc_log_freerate_site_factor(int num_muts, double exposure, const std::vector<double>& w,
                                   const std::vector<double>& r) -> double {
  auto terms = std::vector<double>{};
  auto max_term = log_terms(num_muts, exposure, w, r, terms);
  auto sum = 0.0;
  for (auto t : terms) { sum += std::exp(t - max_term); }
  return max_term + std::log(sum);
}

auto calc_log_freerate_marginal(const std::vector<Freerate_site_group>& groups, const std::vector<double>& w,
                                const std::vector<double>& r) -> double {
  auto total = 0.0;
  auto terms = std::vector<double>{};
  for (const auto& g : groups) {
    auto max_term = log_terms(g.num_muts, g.exposure, w, r, terms);
    auto sum = 0.0;
    for (auto t : terms) { sum += std::exp(t - max_term); }
    total += static_cast<double>(g.count) * (max_term + std::log(sum));
  }
  return total;
}

auto calc_freerate_category_probs(int num_muts, double exposure, const std::vector<double>& w,
                                  const std::vector<double>& r) -> std::vector<double> {
  auto terms = std::vector<double>{};
  auto max_term = log_terms(num_muts, exposure, w, r, terms);
  auto sum = 0.0;
  for (auto& t : terms) {
    t = std::exp(t - max_term);
    sum += t;
  }
  for (auto& t : terms) { t /= sum; }
  return terms;
}

auto freerate_collapsed_moves(Freerate_model& model, const std::vector<Freerate_site_group>& groups,
                              absl::BitGenRef bitgen, int rounds, Freerate_move_counts& counts) -> void {
  auto K = model.num_categories();
  if (K < 2) { return; }
  static constexpr double k_step_widths[] = {0.3, 0.1, 0.03, 0.01, 0.003};

  auto x = std::vector<double>(K);
  for (auto k = 0; k != K; ++k) { x[k] = model.x(k); }
  auto a = model.weight_prior_concentration;
  auto b = model.share_prior_concentration;
  auto cur_log_target = calc_log_freerate_prior(model.w, x, a, b) + calc_log_freerate_marginal(groups, model.w, model.r);

  auto new_w = model.w;
  auto new_x = x;
  auto new_r = model.r;
  for (auto round = 0; round != rounds; ++round) {
    for (auto on_shares : {false, true}) {
      auto i = absl::Uniform(bitgen, 0, K);
      auto j = absl::Uniform(bitgen, 0, K - 1);
      if (j >= i) { ++j; }
      auto eps = k_step_widths[absl::Uniform(bitgen, 0, static_cast<int>(std::size(k_step_widths)))];
      auto d = absl::Uniform(absl::IntervalClosedClosed, bitgen, -eps, eps);
      auto u = absl::Uniform(bitgen, 0.0, 1.0);

      new_w = model.w;
      new_x = x;
      auto& v = on_shares ? new_x : new_w;
      auto pair_sum = v[i] + v[j];
      v[i] += d;
      v[j] = pair_sum - v[i];
      (on_shares ? counts.share_proposed : counts.weight_proposed) += 1;
      if (not (v[i] > 0.0 && v[j] > 0.0)) { continue; }
      for (auto k = 0; k != K; ++k) { new_r[k] = new_x[k] / new_w[k]; }
      auto log_prior = calc_log_freerate_prior(new_w, new_x, a, b);
      if (not std::isfinite(log_prior)) { continue; }
      auto new_log_target = log_prior + calc_log_freerate_marginal(groups, new_w, new_r);
      auto log_ratio = new_log_target - cur_log_target;
      if (log_ratio >= 0.0 || u < std::exp(log_ratio)) {
        model.w = new_w;
        model.r = new_r;
        x = new_x;
        cur_log_target = new_log_target;
        (on_shares ? counts.share_accepted : counts.weight_accepted) += 1;
      }
    }
  }
}

auto freerate_to_string(const Freerate_model& model) -> std::string {
  auto fmt = [](std::string* out, double v) { absl::StrAppend(out, absl::StrFormat("%.10g", v)); };
  return absl::StrFormat("K=%d w=%s r=%s a=%.10g b=%.10g", model.num_categories(),
                         absl::StrJoin(model.w, ",", fmt), absl::StrJoin(model.r, ",", fmt),
                         model.weight_prior_concentration, model.share_prior_concentration);
}

}  // namespace delphy
