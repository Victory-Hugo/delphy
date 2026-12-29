#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "absl/strings/str_format.h"

#include "branch_rates.h"
#include "evo_hky.h"
#include "evo_model.h"
#include "phylo_tree_calc.h"

namespace delphy {

namespace {

constexpr auto k_mu = 2e-4;    // per site per day
constexpr auto k_n0 = 1000.0;  // days

auto draw_poisson(double mean, std::mt19937_64& g) -> int {
  if (mean == 0.0) { return 0; }
  return std::poisson_distribution<int>{mean}(g);
}

// A Kingman tree over `num_tips` tips at one date, with mutations simulated at `rate_of_branch(node)` times the
// clock rate on the branch that ends at `node`
auto make_tree(int num_tips, Site_index num_sites, uint64_t seed,
               const std::function<double(Node_index)>& rate_of_branch) -> Phylo_tree {
  auto g = std::mt19937_64{seed};
  auto tree = Phylo_tree{2 * num_tips - 1};
  tree.ref_sequence = Real_sequence(num_sites, Real_seq_letter::A);
  for (auto l = Site_index{0}; l != num_sites; ++l) {
    tree.ref_sequence[l] = real_seq_letter_from_index(l % 4);
  }
  auto active = std::vector<Node_index>{};
  for (auto i = 0; i != num_tips; ++i) {
    tree.at(i).t = tree.at(i).t_min = tree.at(i).t_max = 0.0;
    tree.at(i).name = absl::StrFormat("tip%d", i);
    active.push_back(i);
  }
  auto t = 0.0;
  auto next = num_tips;
  while (std::ssize(active) > 1) {
    auto k = std::ssize(active);
    t -= std::exponential_distribution<double>{k * (k - 1) / (2 * k_n0)}(g);
    auto pick = std::uniform_int_distribution<int>{0, static_cast<int>(k) - 1};
    auto i = pick(g);
    auto j = i;
    while (j == i) { j = pick(g); }
    auto left = active[i];
    auto right = active[j];
    auto node = next++;
    tree.at(node).t = t;
    tree.at(node).children = {left, right};
    tree.at(left).parent = node;
    tree.at(right).parent = node;
    active.erase(active.begin() + std::max(i, j));
    active.erase(active.begin() + std::min(i, j));
    active.push_back(node);
  }
  tree.root = active.front();
  tree.at(tree.root).parent = k_no_node;
  for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
    if (tree.at(node).is_inner_node()) {
      tree.at(node).t_min = -std::numeric_limits<float>::max();
      tree.at(node).t_max = +std::numeric_limits<float>::max();
    }
  }
  auto uniform = std::uniform_real_distribution<double>{0.0, 1.0};
  auto stack = std::vector<std::pair<Node_index, Real_sequence>>{{tree.root, tree.ref_sequence}};
  while (not stack.empty()) {
    auto [p, state] = std::move(stack.back());
    stack.pop_back();
    for (auto c : tree.at(p).children) {
      auto st = state;
      auto branch = tree.at(c).t - tree.at(p).t;
      auto times = std::vector<std::pair<double, Site_index>>{};
      for (auto site = Site_index{0}; site != num_sites; ++site) {
        auto events = draw_poisson(k_mu * rate_of_branch(c) * branch, g);
        for (auto e = 0; e != events; ++e) { times.push_back({tree.at(p).t + uniform(g) * branch, site}); }
      }
      std::ranges::sort(times);
      for (auto [tm, site] : times) {
        auto from = st[site];
        auto to = from;
        while (to == from) { to = real_seq_letter_from_index(std::uniform_int_distribution<int>{0, 3}(g)); }
        tree.at(c).mutations.push_back(Mutation{from, site, to, tm});
        st[site] = to;
      }
      stack.push_back({c, std::move(st)});
    }
  }
  return tree;
}

// The reference state that `make_tree` gives site l
auto evo_letter_at(Site_index l) -> Real_seq_letter { return real_seq_letter_from_index(l % 4); }

auto make_evo(Site_index num_sites, double mu) -> Global_evo_model {
  auto evo = make_single_partition_global_evo_model(num_sites);
  evo.partition_evo_model[0] = Hky_model{.mu = mu, .kappa = 2.5, .pi_a = {0.31, 0.19, 0.17, 0.33}}
                                   .derive_site_evo_model();
  evo.nu_l.assign(num_sites, 1.0);
  return evo;
}

// log density of one branch's explicit mutation history under the relaxed clock, written out from the model of
// M20 section 2 and independent of the production path
auto independent_branch_log_G(const Phylo_tree& tree, Branch_index b, double rho, const Global_evo_model& evo,
                              double exposure) -> double {
  auto result = std::ssize(tree.at(b).mutations) * std::log(rho) - rho * exposure;
  for (const auto& m : tree.at(b).mutations) {
    result += std::log(evo.mu_l(m.site) * evo.nu_l[m.site] * evo.q_l_ab(m.site, m.from, m.to));
  }
  return result;
}

auto log_lognormal_mean_one(double rho, double s) -> double {
  auto m = -0.5 * s * s;
  auto lr = std::log(rho);
  return -lr - std::log(s) - 0.5 * std::log(2.0 * std::numbers::pi) - (lr - m) * (lr - m) / (2.0 * s * s);
}

// 512-point Gauss-Legendre nodes and weights on [-1, 1], built by Newton iteration on the Legendre polynomial
auto gauss_legendre(int n) -> std::pair<std::vector<double>, std::vector<double>> {
  auto x = std::vector<double>(n);
  auto w = std::vector<double>(n);
  for (auto i = 0; i != n; ++i) {
    auto z = std::cos(std::numbers::pi * (i + 0.75) / (n + 0.5));
    auto pp = 0.0;
    for (auto it = 0; it != 100; ++it) {
      auto p0 = 1.0;
      auto p1 = 0.0;
      for (auto j = 0; j != n; ++j) {
        auto p2 = p1;
        p1 = p0;
        p0 = ((2.0 * j + 1.0) * z * p1 - j * p2) / (j + 1);
      }
      pp = n * (z * p0 - p1) / (z * z - 1.0);
      auto dz = p0 / pp;
      z -= dz;
      if (std::abs(dz) < 1e-15) { break; }
    }
    x[i] = z;
    w[i] = 2.0 / ((1.0 - z * z) * pp * pp);
  }
  return {x, w};
}

// Mean and sd of rho under the conditional density rho^M exp(-rho E) LogNormal(rho; s), by Gauss-Legendre over
// log rho on m +- 10 s
auto integrate_rho_conditional(int M, double E, double s, int n = 512) -> std::pair<double, double> {
  auto [x, w] = gauss_legendre(n);
  auto m = -0.5 * s * s;
  auto lo = m - 10.0 * s;
  auto hi = m + 10.0 * s;
  auto half = 0.5 * (hi - lo);
  auto mid = 0.5 * (hi + lo);
  auto logs = std::vector<double>(n);
  auto rhos = std::vector<double>(n);
  auto max_log = -std::numeric_limits<double>::infinity();
  for (auto i = 0; i != n; ++i) {
    auto lr = mid + half * x[i];
    auto rho = std::exp(lr);
    rhos[i] = rho;
    // density in log rho: the Jacobian rho cancels the 1/rho of the lognormal density
    logs[i] = M * lr - rho * E + log_lognormal_mean_one(rho, s) + lr + std::log(w[i] * half);
    max_log = std::max(max_log, logs[i]);
  }
  auto z = 0.0;
  auto s1 = 0.0;
  auto s2 = 0.0;
  for (auto i = 0; i != n; ++i) {
    auto p = std::exp(logs[i] - max_log);
    z += p;
    s1 += p * rhos[i];
    s2 += p * rhos[i] * rhos[i];
  }
  auto mean = s1 / z;
  return {mean, std::sqrt(std::max(0.0, s2 / z - mean * mean))};
}

}  // namespace

TEST(Branch_rates_test, invalid_models_and_multipliers_are_rejected) {
  EXPECT_NO_THROW(validate_relaxed_clock(Relaxed_clock_model{.s = 0.3, .s_prior_mean = 0.5}));
  EXPECT_THROW(validate_relaxed_clock(Relaxed_clock_model{.s = 0.0, .s_prior_mean = 0.5}), std::invalid_argument);
  EXPECT_THROW(validate_relaxed_clock(Relaxed_clock_model{.s = -1.0, .s_prior_mean = 0.5}), std::invalid_argument);
  EXPECT_THROW(validate_relaxed_clock(Relaxed_clock_model{
      .s = std::numeric_limits<double>::infinity(), .s_prior_mean = 0.5}), std::invalid_argument);
  EXPECT_THROW(validate_relaxed_clock(Relaxed_clock_model{.s = 0.3, .s_prior_mean = 0.0}), std::invalid_argument);

  auto rho = std::vector<double>{0.5, 2.0, 1.0};
  EXPECT_NO_THROW(validate_branch_rates(rho, 2));
  rho[2] = 1.5;
  EXPECT_THROW(validate_branch_rates(rho, 2), std::invalid_argument);  // the root must stay at one
  rho[2] = 1.0;
  rho[0] = 0.0;
  EXPECT_THROW(validate_branch_rates(rho, 2), std::invalid_argument);
  rho[0] = -0.5;
  EXPECT_THROW(validate_branch_rates(rho, 2), std::invalid_argument);
  rho[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(validate_branch_rates(rho, 2), std::invalid_argument);
}

TEST(Branch_rates_test, the_prior_is_normalized_and_has_mean_one) {
  // The density integrates to one and E[rho] = 1 for several dispersions, by Gauss-Legendre over log rho
  auto [x, w] = gauss_legendre(512);
  for (auto s : {0.05, 0.3, 1.0}) {
    auto m = -0.5 * s * s;
    auto lo = m - 12.0 * s;
    auto hi = m + 12.0 * s;
    auto half = 0.5 * (hi - lo);
    auto mid = 0.5 * (hi + lo);
    auto mass = 0.0;
    auto mean = 0.0;
    for (auto i = 0; i != 512; ++i) {
      auto lr = mid + half * x[i];
      auto rho = std::exp(lr);
      // the density in log rho is rho times the density in rho
      auto d = std::exp(log_lognormal_mean_one(rho, s) + lr) * w[i] * half;
      mass += d;
      mean += d * rho;
    }
    EXPECT_NEAR(mass, 1.0, 1e-9) << "s = " << s;
    EXPECT_NEAR(mean, 1.0, 1e-8) << "s = " << s;
  }

  // The production prior is the sum of the per-branch log densities, skipping the root
  auto rho = std::vector<double>{0.7, 1.4, 1.0, 0.9};
  auto s = 0.4;
  auto expected = log_lognormal_mean_one(0.7, s) + log_lognormal_mean_one(1.4, s) + log_lognormal_mean_one(0.9, s);
  EXPECT_NEAR(calc_log_branch_rate_prior(rho, 2, s), expected, 1e-12);

  // Out of support
  EXPECT_EQ(calc_log_branch_rate_prior(rho, 2, 0.0), -std::numeric_limits<double>::infinity());
  rho[0] = -1.0;
  EXPECT_EQ(calc_log_branch_rate_prior(rho, 2, s), -std::numeric_limits<double>::infinity());

  // The exponential prior on the dispersion
  EXPECT_NEAR(calc_log_dispersion_prior(0.25, 0.5), -std::log(0.5) - 0.5, 1e-12);
  EXPECT_EQ(calc_log_dispersion_prior(0.0, 0.5), -std::numeric_limits<double>::infinity());
  EXPECT_EQ(calc_log_dispersion_prior(-0.1, 0.5), -std::numeric_limits<double>::infinity());
}

TEST(Branch_rates_test, the_strict_clock_is_the_s_to_zero_limit_of_the_prior_shape) {
  // As s shrinks, all the mass of log rho concentrates at -s^2/2 -> 0: the probability that rho leaves
  // [1 - eps, 1 + eps] goes to zero for every fixed eps
  for (auto s : {0.2, 0.05, 0.01}) {
    auto outside = 2.0 * (1.0 - 0.5 * std::erfc(-(std::log(1.0 + 0.1) + 0.5 * s * s) / (s * std::numbers::sqrt2)));
    EXPECT_LT(outside, 1.0) << "s = " << s;
  }
  auto tiny = 1e-9;
  // With rho exactly one the prior is finite and the density is the normal density at its own mean, up to -s^2/2
  auto rho = std::vector<double>{1.0, 1.0, 1.0};
  auto lp = calc_log_branch_rate_prior(rho, 2, tiny);
  EXPECT_TRUE(std::isfinite(lp));
  EXPECT_NEAR(lp, 2.0 * (-std::log(tiny) - 0.5 * std::log(2.0 * std::numbers::pi) - 0.5 * tiny * tiny / 4.0), 1e-6);
}

TEST(Branch_rates_test, the_branch_exposure_reproduces_the_strict_clock_branch_density) {
  constexpr auto k_num_sites = Site_index{300};
  auto tree = make_tree(12, k_num_sites, 20240001, [](Node_index) { return 1.0; });
  auto evo = make_evo(k_num_sites, k_mu);
  auto ref_cum_Q_l = calc_cum_Q_l_for_sequence(tree.ref_sequence, evo);
  auto lambda_i = calc_lambda_i(tree, evo, ref_cum_Q_l);
  auto exposures = calc_branch_exposures(tree, lambda_i, evo);

  EXPECT_EQ(exposures[tree.root], 0.0);
  auto checked = 0;
  for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
    if (node == tree.root) { continue; }
    ++checked;
    EXPECT_GT(exposures[node], 0.0);
    // With rho = 1 the relaxed density must equal what the production code computes today
    auto production = calc_branch_log_G(tree.at_parent_of(node).t, tree.at(node).t, lambda_i.at(node), evo,
                                        tree.at(node).mutations);
    auto independent = independent_branch_log_G(tree, node, 1.0, evo, exposures[node]);
    EXPECT_NEAR(production, independent, 1e-9 * std::max(1.0, std::abs(production))) << "node " << node;
  }
  EXPECT_EQ(checked, std::ssize(tree) - 1);
}

TEST(Branch_rates_test, the_exposure_scales_the_density_exactly_as_the_model_says) {
  constexpr auto k_num_sites = Site_index{200};
  auto tree = make_tree(8, k_num_sites, 20240002, [](Node_index) { return 1.0; });
  auto evo = make_evo(k_num_sites, k_mu);
  auto ref_cum_Q_l = calc_cum_Q_l_for_sequence(tree.ref_sequence, evo);
  auto lambda_i = calc_lambda_i(tree, evo, ref_cum_Q_l);
  auto exposures = calc_branch_exposures(tree, lambda_i, evo);

  // Multiplying the clock rate by a constant is the same as giving every branch that multiplier: the exposure is
  // linear in mu and the mutation factors pick up one log rho each
  for (auto rho : {0.5, 1.0, 2.5}) {
    auto scaled = make_evo(k_num_sites, k_mu * rho);
    auto scaled_cum_Q_l = calc_cum_Q_l_for_sequence(tree.ref_sequence, scaled);
    auto scaled_lambda_i = calc_lambda_i(tree, scaled, scaled_cum_Q_l);
    for (auto node = Node_index{0}; node != std::ssize(tree); ++node) {
      if (node == tree.root) { continue; }
      auto with_scaled_mu = calc_branch_log_G(tree.at_parent_of(node).t, tree.at(node).t, scaled_lambda_i.at(node),
                                              scaled, tree.at(node).mutations);
      auto with_rho = independent_branch_log_G(tree, node, rho, evo, exposures[node]);
      EXPECT_NEAR(with_scaled_mu, with_rho, 1e-9 * std::max(1.0, std::abs(with_scaled_mu)))
          << "node " << node << ", rho " << rho;
    }
  }
}

TEST(Branch_rates_test, the_effective_time_map_is_monotone_and_invertible) {
  auto segs = Rate_segments{};
  segs.push_back(10.0, 2.0);   // nearest the end of the path
  segs.push_back(5.0, 0.5);
  segs.push_back(20.0, 1.25);
  EXPECT_EQ(segs.num_segments(), 3);
  EXPECT_NEAR(segs.total_real_time(), 35.0, 1e-12);
  EXPECT_NEAR(segs.total_effective_time(), 10.0 * 2.0 + 5.0 * 0.5 + 20.0 * 1.25, 1e-12);
  EXPECT_FALSE(segs.is_identity());

  // Monotone, with the ends pinned
  EXPECT_EQ(segs.to_effective(0.0), 0.0);
  EXPECT_EQ(segs.to_effective(-1.0), 0.0);
  EXPECT_NEAR(segs.to_effective(35.0), segs.total_effective_time(), 1e-12);
  EXPECT_NEAR(segs.to_effective(100.0), segs.total_effective_time(), 1e-12);
  auto prev = -1.0;
  for (auto i = 0; i != 351; ++i) {
    auto u = segs.to_effective(i * 0.1);
    EXPECT_GT(u, prev);
    prev = u;
    // Round trip both ways
    EXPECT_NEAR(segs.from_effective(u), i * 0.1, 1e-12 * std::max(1.0, i * 0.1));
  }
  for (auto i = 0; i != 101; ++i) {
    auto u = i * segs.total_effective_time() / 100.0;
    EXPECT_NEAR(segs.to_effective(segs.from_effective(u)), u, 1e-12 * std::max(1.0, u));
  }

  // A path whose branches all run at rate one is the identity, so the proposals are untouched
  auto strict = Rate_segments{};
  strict.push_back(3.0, 1.0);
  strict.push_back(7.0, 1.0);
  EXPECT_TRUE(strict.is_identity());
  EXPECT_EQ(strict.total_real_time(), strict.total_effective_time());
  for (auto i = 0; i != 11; ++i) {
    EXPECT_EQ(strict.to_effective(i), static_cast<double>(i));
    EXPECT_EQ(strict.from_effective(i), static_cast<double>(i));
  }
}

TEST(Branch_rates_test, a_random_walk_on_log_rho_reproduces_the_conditional_density) {
  // One branch, everything else fixed: the conditional density of rho is rho^M exp(-rho E) LogNormal(rho; s).
  // The kernel of M20 section 3.1 must reproduce the mean and sd that numerical integration gives.
  struct Case { int M; double E; double s; };
  for (auto [M, E, s] : {Case{5, 4.0, 0.3}, Case{0, 2.0, 0.5}, Case{30, 20.0, 0.2}}) {
    auto [want_mean, want_sd] = integrate_rho_conditional(M, E, s);
    auto g = std::mt19937_64{777};
    auto uniform = std::uniform_real_distribution<double>{0.0, 1.0};
    auto log_density = [&](double rho) {
      return M * std::log(rho) - rho * E + log_lognormal_mean_one(rho, s);
    };
    auto rho = 1.0;
    auto cur = log_density(rho);
    auto sum = 0.0;
    auto sum_sq = 0.0;
    auto kept = 0;
    constexpr auto k_sweeps = 200000;
    const auto sigmas = std::vector<double>{0.5, 0.2, 0.08, 0.03};
    for (auto it = 0; it != k_sweeps; ++it) {
      auto sigma = sigmas[std::uniform_int_distribution<int>{0, static_cast<int>(sigmas.size()) - 1}(g)];
      auto proposed = rho * std::exp(std::normal_distribution<double>{0.0, sigma}(g));
      auto next = log_density(proposed);
      // The Jacobian of the move in log coordinates is log(rho' / rho)
      auto log_mh = next - cur + std::log(proposed / rho);
      if (log_mh >= 0.0 || std::log(uniform(g)) < log_mh) {
        rho = proposed;
        cur = next;
      }
      if (it >= k_sweeps / 10) {
        ++kept;
        sum += rho;
        sum_sq += rho * rho;
      }
    }
    auto mean = sum / kept;
    auto sd = std::sqrt(std::max(0.0, sum_sq / kept - mean * mean));
    EXPECT_NEAR(mean, want_mean, 0.01 * std::max(1.0, want_mean)) << absl::StrFormat("M %d E %g s %g", M, E, s);
    EXPECT_NEAR(sd, want_sd, 0.02 * std::max(1.0, want_sd)) << absl::StrFormat("M %d E %g s %g", M, E, s);
  }
}

TEST(Branch_rates_test, a_random_walk_on_log_s_reproduces_the_dispersion_posterior) {
  // Given fixed multipliers, the conditional density of s is prod_b LogNormal(rho_b; s) Exponential(s; mean)
  auto g0 = std::mt19937_64{4242};
  auto rho = std::vector<double>{};
  constexpr auto k_true_s = 0.45;
  for (auto b = 0; b != 20; ++b) {
    rho.push_back(std::exp(std::normal_distribution<double>{-0.5 * k_true_s * k_true_s, k_true_s}(g0)));
  }
  rho.push_back(1.0);  // the root entry
  auto root = static_cast<Node_index>(std::ssize(rho) - 1);
  constexpr auto k_s_mean = 0.5;
  auto log_density = [&](double s) {
    return calc_log_branch_rate_prior(rho, root, s) + calc_log_dispersion_prior(s, k_s_mean);
  };

  // Numerical integration over log s
  auto [x, w] = gauss_legendre(512);
  auto lo = std::log(1e-3);
  auto hi = std::log(10.0);
  auto half = 0.5 * (hi - lo);
  auto mid = 0.5 * (hi + lo);
  auto logs = std::vector<double>(512);
  auto vals = std::vector<double>(512);
  auto max_log = -std::numeric_limits<double>::infinity();
  for (auto i = 0; i != 512; ++i) {
    auto ls = mid + half * x[i];
    vals[i] = std::exp(ls);
    logs[i] = log_density(vals[i]) + ls + std::log(w[i] * half);
    max_log = std::max(max_log, logs[i]);
  }
  auto z = 0.0;
  auto s1 = 0.0;
  auto s2 = 0.0;
  for (auto i = 0; i != 512; ++i) {
    auto p = std::exp(logs[i] - max_log);
    z += p;
    s1 += p * vals[i];
    s2 += p * vals[i] * vals[i];
  }
  auto want_mean = s1 / z;
  auto want_sd = std::sqrt(std::max(0.0, s2 / z - want_mean * want_mean));

  auto g = std::mt19937_64{99};
  auto uniform = std::uniform_real_distribution<double>{0.0, 1.0};
  auto s = 0.3;
  auto cur = log_density(s);
  auto sum = 0.0;
  auto sum_sq = 0.0;
  auto kept = 0;
  constexpr auto k_sweeps = 200000;
  const auto sigmas = std::vector<double>{0.5, 0.2, 0.08, 0.03};
  for (auto it = 0; it != k_sweeps; ++it) {
    auto sigma = sigmas[std::uniform_int_distribution<int>{0, static_cast<int>(sigmas.size()) - 1}(g)];
    auto proposed = s * std::exp(std::normal_distribution<double>{0.0, sigma}(g));
    auto next = log_density(proposed);
    auto log_mh = next - cur + std::log(proposed / s);
    if (log_mh >= 0.0 || std::log(uniform(g)) < log_mh) {
      s = proposed;
      cur = next;
    }
    if (it >= k_sweeps / 10) {
      ++kept;
      sum += s;
      sum_sq += s * s;
    }
  }
  auto mean = sum / kept;
  auto sd = std::sqrt(std::max(0.0, sum_sq / kept - mean * mean));
  EXPECT_NEAR(mean, want_mean, 0.01 * std::max(1.0, want_mean));
  EXPECT_NEAR(sd, want_sd, 0.02 * std::max(1.0, want_sd));
}

TEST(Branch_rates_test, the_path_density_matches_a_branch_by_branch_sum_and_detects_a_missing_multiplier) {
  // A path that crosses three branches at different rates.  The density computed in effective time must equal the
  // sum of the per-branch densities, each branch at its own rate, with the state carried across the boundaries.
  constexpr auto k_num_sites = Site_index{40};
  auto evo = make_evo(k_num_sites, k_mu);

  // Three branches, from the far end of the path to its end, with the path ending at t_end
  constexpr auto k_t_end = 0.0;
  auto durations = std::vector<double>{30.0, 50.0, 20.0};   // nearest the end first
  auto rates = std::vector<double>{1.7, 0.4, 2.3};
  auto segments = Rate_segments{};
  for (auto i = 0; i != 3; ++i) { segments.push_back(durations[i], rates[i]); }

  // Boundaries in real time before the end: 30, 80, 100
  auto boundary = std::vector<double>{0.0, 30.0, 80.0, 100.0};

  // A handful of mutations spread over the three branches, in increasing time order
  auto muts = std::vector<Mutation>{};
  auto offsets = std::vector<double>{95.0, 84.0, 61.0, 35.0, 22.0, 7.0};  // real time before the end
  for (auto i = 0; i != std::ssize(offsets); ++i) {
    auto l = static_cast<Site_index>(3 * i + 1);
    auto from = evo_letter_at(l);
    auto to = real_seq_letter_from_index((index_of(from) + 1 + (i % 3)) % k_num_real_seq_letters);
    muts.push_back(Mutation{from, l, to, k_t_end - offsets[i]});
  }
  std::ranges::sort(muts, {}, [](const Mutation& m) { return m.t; });

  auto lambda_at_end = 0.0;
  for (auto l = Site_index{0}; l != k_num_sites; ++l) {
    lambda_at_end += evo.mu_l(l) * evo.nu_l[l] * evo.q_l_a(l, evo_letter_at(l));
  }

  auto got = calc_relaxed_path_log_G(segments, k_t_end, lambda_at_end, evo, muts);

  // Independent route: walk the path branch by branch from its far end, each branch a strict-clock branch whose
  // rate is multiplied by its own rho, carrying the running lambda across the mutations
  auto want = 0.0;
  auto want_log_rho = 0.0;
  {
    // lambda at the far end of the path: undo every mutation
    auto lambda = lambda_at_end;
    for (const auto& m : muts) {
      lambda -= evo.mu_l(m.site) * evo.nu_l[m.site]
          * (evo.q_l_a(m.site, m.to) - evo.q_l_a(m.site, m.from));
    }
    for (auto b = 2; b >= 0; --b) {  // from the far branch to the near one
      auto lo = k_t_end - boundary[b + 1];   // earlier
      auto hi = k_t_end - boundary[b];       // later
      auto rho = rates[b];
      auto prev = lo;
      for (const auto& m : muts) {
        if (not (m.t > lo && m.t <= hi)) { continue; }
        want += -rho * lambda * (m.t - prev);
        want += std::log(rho * evo.mu_l(m.site) * evo.nu_l[m.site]
                         * evo.q_l_ab(m.site, m.from, m.to));
        want_log_rho += std::log(rho);
        lambda += evo.mu_l(m.site) * evo.nu_l[m.site]
            * (evo.q_l_a(m.site, m.to) - evo.q_l_a(m.site, m.from));
        prev = m.t;
      }
      want += -rho * lambda * (hi - prev);
    }
  }
  EXPECT_NEAR(got.log_G, want, 1e-9 * std::max(1.0, std::abs(want)));
  EXPECT_NEAR(got.log_rho_of_muts, want_log_rho, 1e-12);

  // Fault injection: dropping the multiplier of any one segment must change the answer well beyond the tolerance
  for (auto bad = 0; bad != 3; ++bad) {
    auto broken = Rate_segments{};
    for (auto i = 0; i != 3; ++i) { broken.push_back(durations[i], i == bad ? 1.0 : rates[i]); }
    auto wrong = calc_relaxed_path_log_G(broken, k_t_end, lambda_at_end, evo, muts);
    // The identity above holds to about 1e-7 in absolute terms, so anything above 1e-4 is a detected fault
    EXPECT_GT(std::abs(wrong.log_G - want), 1e-4)
        << "dropping the multiplier of segment " << bad << " went unnoticed";
  }
  // So must swapping two of them
  {
    auto swapped = Rate_segments{};
    swapped.push_back(durations[0], rates[2]);
    swapped.push_back(durations[1], rates[1]);
    swapped.push_back(durations[2], rates[0]);
    auto wrong = calc_relaxed_path_log_G(swapped, k_t_end, lambda_at_end, evo, muts);
    EXPECT_GT(std::abs(wrong.log_G - want), 1e-4);
  }

  // With every rate at one the path density is what `calc_branch_log_G` gives for a single branch of the same
  // total duration, bit for bit
  auto strict = Rate_segments{};
  for (auto i = 0; i != 3; ++i) { strict.push_back(durations[i], 1.0); }
  auto strict_path = calc_relaxed_path_log_G(strict, k_t_end, lambda_at_end, evo, muts);
  auto single_branch = calc_branch_log_G(k_t_end - 100.0, k_t_end, lambda_at_end, evo, muts);
  EXPECT_EQ(strict_path.log_G, single_branch);
  EXPECT_EQ(strict_path.log_rho_of_muts, 0.0);
}

TEST(Branch_rates_test, the_summary_reports_the_mean_and_the_coefficient_of_variation) {
  auto rho = std::vector<double>{1.0};
  EXPECT_EQ(summarize_branch_rates(rho, 0).mean, 1.0);
  EXPECT_EQ(summarize_branch_rates(rho, 0).coefficient_of_variation, 0.0);

  auto four = std::vector<double>{0.5, 1.5, 1.0, 1.0};  // node 2 is the root
  auto summary = summarize_branch_rates(four, 2);
  EXPECT_NEAR(summary.mean, (0.5 + 1.5 + 1.0) / 3.0, 1e-12);
  auto mean = 1.0;
  auto var = ((0.5 - mean) * (0.5 - mean) + (1.5 - mean) * (1.5 - mean)) / 3.0;
  EXPECT_NEAR(summary.coefficient_of_variation, std::sqrt(var) / mean, 1e-12);
  EXPECT_THAT(branch_rates_to_string(four, 2), ::testing::HasSubstr("3 branches"));
}

}  // namespace delphy
