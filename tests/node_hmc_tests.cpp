#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <sstream>

#include "absl/strings/str_format.h"
#include "ctpl_stl.h"

#include "calibration.h"
#include "node_hmc.h"
#include "phylo_tree.h"
#include "phylo_tree_calc.h"
#include "pop_model.h"
#include "run.h"
#include "site_partition.h"

namespace delphy {

namespace {

constexpr auto k_n0 = 1000.0;  // days
constexpr auto k_sites = 300;
constexpr auto k_mu = 2e-4;    // per site per day

// Kingman tree under a constant population, Jukes-Cantor mutations
auto make_tree(const std::vector<double>& tip_times, uint64_t seed) -> Phylo_tree {
  auto g = std::mt19937_64{seed};
  auto num_tips = static_cast<int>(tip_times.size());
  auto tree = Phylo_tree{2 * num_tips - 1};
  tree.ref_sequence = Real_sequence(k_sites, Real_seq_letter::A);
  auto pending = std::vector<std::pair<double, Node_index>>{};
  for (auto i = 0; i != num_tips; ++i) {
    tree.at(i).t = tree.at(i).t_min = tree.at(i).t_max = tip_times[i];
    tree.at(i).name = "S" + std::to_string(i);
    pending.emplace_back(-tip_times[i], i);
  }
  std::ranges::sort(pending);
  auto active = std::vector<Node_index>{};
  auto next_tip = 0;
  auto age = 0.0;
  auto next = Node_index{num_tips};
  while (next_tip < num_tips || std::ssize(active) > 1) {
    while (next_tip < num_tips && pending[next_tip].first <= age) { active.push_back(pending[next_tip++].second); }
    auto k = static_cast<double>(std::ssize(active));
    auto wait = k >= 2 ? std::exponential_distribution<double>{k * (k - 1) / 2.0 / k_n0}(g)
                       : std::numeric_limits<double>::infinity();
    if (next_tip < num_tips && age + wait > pending[next_tip].first) { age = pending[next_tip].first; continue; }
    age += wait;
    auto i = g() % active.size(); auto x = active[i]; active[i] = active.back(); active.pop_back();
    auto j = g() % active.size(); auto y = active[j]; active[j] = active.back(); active.pop_back();
    auto& node = tree.at(next);
    node.t = -age;
    node.t_min = -std::numeric_limits<float>::max();
    node.t_max = +std::numeric_limits<float>::max();
    node.children = {x, y};
    tree.at(x).parent = next;
    tree.at(y).parent = next;
    active.push_back(next++);
  }
  tree.root = next - 1;
  tree.at(tree.root).parent = k_no_node;

  auto stack = std::vector<std::pair<Node_index, std::vector<int>>>{{tree.root, std::vector<int>(k_sites, 0)}};
  while (not stack.empty()) {
    auto [p, state] = std::move(stack.back()); stack.pop_back();
    if (tree.at(p).is_tip()) { continue; }
    for (auto c : tree.at(p).children) {
      auto t0 = tree.at(p).t, t1 = tree.at(c).t;
      auto st = state;
      auto m = std::poisson_distribution<int>{k_sites * k_mu * (t1 - t0)}(g);
      auto times = std::vector<double>(m);
      for (auto& x : times) { x = t0 + (t1 - t0) * std::uniform_real_distribution<double>{0.0, 1.0}(g); }
      std::ranges::sort(times);
      for (auto tm : times) {
        auto site = static_cast<int>(g() % k_sites);
        auto to = (st[site] + 1 + static_cast<int>(g() % 3)) % 4;
        tree.at(c).mutations.push_back(
            Mutation{static_cast<Real_seq_letter>(st[site]), site, static_cast<Real_seq_letter>(to), tm});
        st[site] = to;
      }
      stack.push_back({c, std::move(st)});
    }
  }
  return tree;
}

auto tips_under(const Phylo_tree& tree, Node_index node) -> std::vector<std::string> {
  auto out = std::vector<std::string>{};
  auto stack = std::vector<Node_index>{node};
  while (not stack.empty()) {
    auto v = stack.back(); stack.pop_back();
    if (tree.at(v).is_tip()) { out.push_back(tree.at(v).name); continue; }
    for (auto c : tree.at(v).children) { stack.push_back(c); }
  }
  return out;
}

// The root and every inner node with 3 to 6 samples below, lognormal around their current ages
auto make_calibrations(const Phylo_tree& tree) -> Calibration_set {
  auto cfg = std::ostringstream{};
  cfg.precision(17);
  cfg << "version 1\n\n";
  auto count = 0;
  for (Node_index node = 0; node != std::ssize(tree); ++node) {
    if (tree.at(node).is_tip()) { continue; }
    auto tips = tips_under(tree, node);
    if (node != tree.root && (std::ssize(tips) < 3 || std::ssize(tips) > 6)) { continue; }
    auto age_years = -tree.at(node).t / 365.0;
    cfg << "calibration c" << count++ << "\n  taxa ";
    if (node == tree.root) { cfg << "all"; } else { for (const auto& s : tips) { cfg << s << " "; } }
    cfg << "\n  age_units years_bp\n  age_reference_year 2020\n  distribution lognormal\n  median " << age_years * 1.1
        << "\n  sigma 0.3\nend\n";
  }
  auto is = std::istringstream{cfg.str()};
  return read_calibration_config(is);
}

enum class Pop { constant, exponential, staircase, log_linear };

struct Case {
  int tips = 10;
  bool dated = false;
  Pop pop = Pop::exponential;
  bool calibrated = false;
  bool hky_and_partitions = false;
};

auto describe(const Case& c) -> std::string {
  static const char* names[] = {"constant", "exponential", "staircase", "log-linear"};
  return absl::StrFormat("%d tips%s, %s%s%s", c.tips, c.dated ? ", dated" : ", one date", names[static_cast<int>(c.pop)],
                         c.calibrated ? ", calibrated" : "", c.hky_and_partitions ? ", HKY + 2 partitions" : "");
}

auto spread_tip_times(int n, bool dated) -> std::vector<double> {
  auto out = std::vector<double>(n, 0.0);
  if (dated) { for (auto i = 0; i < n / 3; ++i) { out[i] = -900.0 * (i + 1) / (n / 3); } }
  return out;
}

auto make_pop(const Case& c, const Phylo_tree& tree) -> std::shared_ptr<Pop_model> {
  switch (c.pop) {
    case Pop::constant: return std::make_shared<Const_pop_model>(k_n0);
    case Pop::exponential: return std::make_shared<Exp_pop_model>(0.0, k_n0, 2e-4, 0.0);
    default: {
      auto depth = -tree.at_root().t;
      auto x = std::vector<double>{-1.2 * depth, -0.7 * depth, -0.3 * depth, 0.0};
      return std::make_shared<Skygrid_pop_model>(x, std::vector<double>{7.2, 6.5, 6.9, 6.6},
                                                 c.pop == Pop::staircase ? Skygrid_pop_model::Type::k_staircase
                                                                         : Skygrid_pop_model::Type::k_log_linear);
    }
  }
}

auto two_blocks(Site_index num_sites) -> Site_partition_config {
  auto text = absl::StrFormat("version 1\n\npartition first\n  sites 1-%d\nend\n\npartition second\n  sites %d-%d\nend\n",
                              num_sites / 2, num_sites / 2 + 1, num_sites);
  auto is = std::istringstream{text};
  return read_site_partition_config(is);
}

auto make_run(ctpl::thread_pool& pool, const Phylo_tree& tree, const Case& c, uint32_t seed = 8) -> std::unique_ptr<Run> {
  auto t_step = k_n0 / 20.0;
  auto run = std::make_unique<Run>(pool, std::mt19937{seed}, seed, tree, t_step);
  run->set_pop_model(make_pop(c, tree));
  run->set_mu(k_mu);
  if (c.hky_and_partitions) {
    run->set_hky_kappa(3.0);
    run->set_hky_pi({0.3, 0.2, 0.15, 0.35});
    run->set_site_partition(two_blocks(tree.num_sites()));
    run->set_site_partition_rates({0.6, 1.4});
  } else {
    run->set_hky_kappa(1.0);
    run->set_hky_pi({0.25, 0.25, 0.25, 0.25});
  }
  run->set_mu_prior_alpha(20.0);
  run->set_mu_prior_beta(20.0 / k_mu);
  run->set_pop_inv_n0_prior_alpha(3.0);
  run->set_pop_inv_n0_prior_beta(2.0 * k_n0);
  run->set_pop_g_prior_mu(0.0);
  run->set_pop_g_prior_scale(5e-4);
  run->set_pop_g_min(-2e-3);
  run->set_pop_g_max(2e-3);
  run->set_alpha_move_enabled(false);
  run->set_local_moves_per_global_move(100);
  run->set_topology_moves_enabled(true);
  run->set_coal_prior_fixed_t_step(t_step);
  run->set_mu_move_enabled(true);
  run->set_final_pop_size_move_enabled(c.pop == Pop::exponential);
  run->set_pop_growth_rate_move_enabled(c.pop == Pop::exponential);
  run->set_exact_coalescent_correction(true);
  if (c.calibrated) { run->set_calibrations(make_calibrations(tree)); }
  return run;
}

auto gradient_cases() -> std::vector<Case> {
  auto out = std::vector<Case>{};
  for (auto n : {10, 50, 200}) {
    for (auto dated : {false, true}) {
      for (auto pop : {Pop::constant, Pop::exponential, Pop::staircase, Pop::log_linear}) {
        for (auto calibrated : {false, true}) { out.push_back({.tips = n, .dated = dated, .pop = pop, .calibrated = calibrated}); }
      }
      out.push_back({.tips = n, .dated = dated, .pop = Pop::exponential, .calibrated = true, .hky_and_partitions = true});
    }
  }
  return out;
}

auto log_abs_determinant(std::vector<std::vector<double>> m) -> double {
  auto n = m.size();
  auto result = 0.0;
  for (auto k = size_t{0}; k != n; ++k) {
    auto pivot = k;
    for (auto i = k + 1; i != n; ++i) { if (std::abs(m[i][k]) > std::abs(m[pivot][k])) { pivot = i; } }
    std::swap(m[k], m[pivot]);
    result += std::log(std::abs(m[k][k]));
    for (auto i = k + 1; i != n; ++i) {
      auto f = m[i][k] / m[k][k];
      for (auto j = k; j != n; ++j) { m[i][j] -= f * m[k][j]; }
    }
  }
  return result;
}

}  // namespace

// (i) The gradient against a five-point central difference of the density
TEST(Node_hmc_numerics, the_gradient_matches_a_finite_difference) {
  auto pool = ctpl::thread_pool{1};
  auto worst = 0.0;
  auto checked = 0;
  for (const auto& c : gradient_cases()) {
    SCOPED_TRACE(describe(c));
    auto tree = make_tree(spread_tip_times(c.tips, c.dated), 41 + c.tips);
    auto run = make_run(pool, tree, c);
    auto hmc = run->make_node_hmc();
    // A generic point near the current state
    auto rng = std::mt19937_64{7};
    auto q = hmc.initial_q();
    for (auto& x : q) { x += 0.02 * std::normal_distribution<double>{}(rng); }
    auto gradient = std::vector<double>{};
    ASSERT_TRUE(hmc.log_density(q, &gradient).has_value());
    for (auto j = 0; j != hmc.dimension(); ++j) {
      // The exact Kingman density has kinks where two events swap order; on dense trees a step can cross one, so
      // the closest of three step sizes is used
      auto err = std::numeric_limits<double>::infinity();
      auto fd = 0.0;
      for (auto rel_h : {1e-4, 1e-5, 1e-6}) {
        auto h = rel_h * std::max(1.0, std::abs(q[j]));
        auto at = [&](double k) { auto y = q; y[j] += k * h; return *hmc.log_density(y, nullptr); };
        auto d = (8.0 * (at(1) - at(-1)) - (at(2) - at(-2))) / (12.0 * h);
        auto e = std::abs(gradient[j] - d) / std::max(1.0, std::abs(d));
        if (e < err) { err = e; fd = d; }
      }
      worst = std::max(worst, err);
      EXPECT_LT(err, 1e-6) << "coordinate " << j << ": " << gradient[j] << " vs " << fd;
      ++checked;
    }
  }
  std::cerr << checked << " coordinates, largest relative difference " << worst << "\n";
}

// (ii) log|J| (with the mutation term) against the numerical determinant of the map (q, mutation fractions) ->
// (inner-node times, mutation times, mu, n0, g or the Skygrid level), n = 8
TEST(Node_hmc_numerics, the_jacobian_matches_a_numerical_determinant) {
  auto pool = ctpl::thread_pool{1};
  auto worst = 0.0;
  for (auto pop : {Pop::constant, Pop::exponential, Pop::staircase}) {
    for (auto dated : {false, true}) {
      auto c = Case{.tips = 8, .dated = dated, .pop = pop, .calibrated = true};
      SCOPED_TRACE(describe(c));
      auto tree = make_tree(spread_tip_times(c.tips, c.dated), 5);
      auto run = make_run(pool, tree, c);
      auto hmc = run->make_node_hmc();
      const auto& base = run->tree();
      auto fractions = std::vector<double>{};
      for (Node_index v = 0; v != std::ssize(base); ++v) {
        if (v == base.root) { continue; }
        auto t_p = base.at(base.at(v).parent).t, t_c = base.at(v).t;
        for (const auto& m : base.at(v).mutations) { fractions.push_back((m.t - t_p) / (t_c - t_p)); }
      }
      auto q0 = hmc.initial_q();
      auto x0 = q0;
      x0.insert(x0.end(), fractions.begin(), fractions.end());
      auto map = [&](const std::vector<double>& x) {
        auto tree_copy = base;
        auto k = hmc.dimension();
        for (Node_index v = 0; v != std::ssize(tree_copy); ++v) {
          if (v == tree_copy.root) { continue; }
          auto t_p = base.at(base.at(v).parent).t, t_c = base.at(v).t;
          for (auto& m : tree_copy.at(v).mutations) { m.t = t_p + x[k++] * (t_c - t_p); }
        }
        auto values = *hmc.apply(std::vector<double>(x.begin(), x.begin() + hmc.dimension()), tree_copy);
        auto y = std::vector<double>{};
        for (Node_index v = 0; v != std::ssize(tree_copy); ++v) { if (not tree_copy.at(v).is_tip()) { y.push_back(tree_copy.at(v).t); } }
        for (Node_index v = 0; v != std::ssize(tree_copy); ++v) {
          if (v == tree_copy.root) { continue; }
          for (const auto& m : tree_copy.at(v).mutations) { y.push_back(m.t); }
        }
        y.push_back(values.mu);
        if (pop == Pop::exponential) {
          const auto& e = static_cast<const Exp_pop_model&>(*values.pop_model);
          y.push_back(e.pop_at_t0());
          y.push_back(e.growth_rate());
        } else if (pop != Pop::constant) {
          auto level = 0.0;
          for (auto g : static_cast<const Skygrid_pop_model&>(*values.pop_model).gamma()) { level += g; }
          y.push_back(level / 4.0);
        }
        return y;
      };
      auto n = x0.size();
      ASSERT_EQ(map(x0).size(), n);
      auto jac = std::vector<std::vector<double>>(n, std::vector<double>(n));
      for (auto j = size_t{0}; j != n; ++j) {
        auto h = 1e-5 * std::max(1.0, std::abs(x0[j]));
        auto at = [&](double k) { auto y = x0; y[j] += k * h; return map(y); };
        auto p1 = at(1), m1 = at(-1), p2 = at(2), m2 = at(-2);
        for (auto i = size_t{0}; i != n; ++i) { jac[i][j] = (8 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12 * h); }
      }
      auto expected = log_abs_determinant(jac);
      auto actual = hmc.log_extra(q0);
      worst = std::max(worst, std::abs(actual - expected));
      EXPECT_NEAR(actual, expected, 1e-8);
    }
  }
  std::cerr << "largest log-determinant difference " << worst << "\n";
}

// (iii) mu R_b L_b is the time-dependent part of `calc_branch_log_G`, branch by branch
TEST(Node_hmc_numerics, the_branch_rates_reproduce_the_branch_likelihood) {
  auto pool = ctpl::thread_pool{1};
  auto worst = 0.0;
  for (auto hky : {false, true}) {
    for (auto dated : {false, true}) {
      auto c = Case{.tips = 50, .dated = dated, .hky_and_partitions = hky};
      auto tree = make_tree(spread_tip_times(c.tips, c.dated), 9);
      auto run = make_run(pool, tree, c);
      auto hmc = run->make_node_hmc();
      const auto& t = run->tree();
      const auto& evo = run->evo();
      auto lambda_i = calc_lambda_i(t, evo, calc_cum_Q_l_for_sequence(t.ref_sequence, evo));
      for (Node_index v = 0; v != std::ssize(t); ++v) {
        if (v == t.root) { continue; }
        auto t_p = t.at(t.at(v).parent).t, t_c = t.at(v).t;
        auto log_G = calc_branch_log_G(t_p, t_c, lambda_i[v], evo, t.at(v).mutations);
        auto log_rates = 0.0;
        for (const auto& m : t.at(v).mutations) {
          log_rates += std::log(evo.mu_l(m.site) * evo.nu_l[m.site] * evo.q_l_ab(m.site, m.from, m.to));
        }
        auto expected = -(log_G - log_rates);
        auto actual = run->mu() * hmc.branch_rate(v) * (t_c - t_p);
        auto rel = std::abs(actual - expected) / std::max(1e-300, std::abs(expected));
        worst = std::max(worst, rel);
        EXPECT_LT(rel, 1e-12) << v;
      }
    }
  }
  std::cerr << "largest relative difference " << worst << "\n";
}

// The density of `Node_hmc` is the run's target plus `log_extra`, up to a constant: compared on freshly built runs
TEST(Node_hmc_numerics, the_density_is_the_run_target_plus_the_jacobian_terms) {
  auto pool = ctpl::thread_pool{1};
  for (auto pop : {Pop::constant, Pop::exponential, Pop::log_linear}) {
    auto c = Case{.tips = 20, .dated = true, .pop = pop, .calibrated = true, .hky_and_partitions = pop == Pop::exponential};
    SCOPED_TRACE(describe(c));
    auto tree = make_tree(spread_tip_times(c.tips, c.dated), 13);
    auto run = make_run(pool, tree, c);
    auto hmc = run->make_node_hmc();
    auto rng = std::mt19937_64{3};
    auto offsets = std::vector<double>{};
    for (auto k = 0; k != 4; ++k) {
      auto q = hmc.initial_q();
      if (k > 0) { for (auto& x : q) { x += 0.05 * std::normal_distribution<double>{}(rng); } }
      auto tree_copy = run->tree();
      auto values = *hmc.apply(q, tree_copy);
      auto fresh = make_run(pool, tree_copy, Case{c.tips, c.dated, c.pop, false, c.hky_and_partitions});
      fresh->set_calibrations(run->calibrations());  // the same priors, not ones rebuilt from the moved tree
      fresh->set_mu(values.mu);
      fresh->set_pop_model(std::const_pointer_cast<Pop_model>(values.pop_model));
      auto target = fresh->log_posterior();
      offsets.push_back(*hmc.log_density(q, nullptr) - hmc.log_extra(q) - target);
    }
    for (auto k = 1; k != 4; ++k) { EXPECT_NEAR(offsets[k], offsets[0], 1e-9 * std::max(1.0, std::abs(offsets[0]))); }
  }
}

// (a) A trajectory followed by the trajectory from its end with the momenta reversed returns to the start
TEST(Node_hmc_dynamics, a_reversed_trajectory_returns_to_the_start) {
  auto pool = ctpl::thread_pool{1};
  for (auto pop : {Pop::exponential, Pop::staircase}) {
    auto c = Case{.tips = 30, .dated = true, .pop = pop, .calibrated = true};
    SCOPED_TRACE(describe(c));
    auto tree = make_tree(spread_tip_times(c.tips, c.dated), 17);
    auto run = make_run(pool, tree, c);
    run->do_mcmc_steps(0);
    auto start = run->tree();
    auto start_mu = run->mu();
    auto rng = std::mt19937_64{11};
    auto momenta = std::vector<double>(std::ssize(start) + 4);
    for (auto& p : momenta) { p = std::normal_distribution<double>{}(rng); }
    auto forward = run->node_hmc_move_with(0.05, momenta, 0.0);
    ASSERT_FALSE(forward.outside);
    ASSERT_TRUE(forward.accepted);
    auto back_momenta = forward.final_momenta;
    for (auto& p : back_momenta) { p = -p; }
    back_momenta.resize(momenta.size(), 0.0);
    auto backward = run->node_hmc_move_with(0.05, back_momenta, 0.0);
    ASSERT_TRUE(backward.accepted);
    EXPECT_NEAR(backward.delta_H, -forward.delta_H, 1e-8 * (1.0 + std::abs(forward.delta_H)));
    auto worst = 0.0;
    for (Node_index v = 0; v != std::ssize(start); ++v) {
      worst = std::max(worst, std::abs(run->tree().at(v).t - start.at(v).t) / std::max(1.0, std::abs(start.at(v).t)));
      for (auto k = size_t{0}; k != start.at(v).mutations.size(); ++k) {
        worst = std::max(worst, std::abs(run->tree().at(v).mutations[k].t - start.at(v).mutations[k].t)
                                    / std::max(1.0, std::abs(start.at(v).mutations[k].t)));
      }
    }
    EXPECT_LT(worst, 1e-10);
    EXPECT_NEAR(run->mu() / start_mu, 1.0, 1e-10);
  }
}

// (b) Halving the step at the same integration time divides the energy error by about four (constant population)
TEST(Node_hmc_dynamics, halving_the_step_quarters_the_energy_error) {
  auto pool = ctpl::thread_pool{1};
  auto c = Case{.tips = 30, .dated = false, .pop = Pop::constant};
  auto tree = make_tree(spread_tip_times(c.tips, c.dated), 19);
  auto ratios = std::vector<double>{};
  for (auto trial = 0; trial != 6; ++trial) {
    auto rng = std::mt19937_64{static_cast<uint64_t>(100 + trial)};
    auto momenta = std::vector<double>(std::ssize(tree) + 4);
    for (auto& p : momenta) { p = std::normal_distribution<double>{}(rng); }
    auto dH = std::vector<double>{};
    for (auto halvings : {0, 1}) {
      auto run = make_run(pool, tree, c);
      run->set_node_hmc_steps(10 << halvings);
      auto result = run->node_hmc_move_with(0.04 / (1 << halvings), momenta, 1.0);
      ASSERT_FALSE(result.outside);
      dH.push_back(std::abs(result.delta_H));
    }
    ratios.push_back(dH[0] / dH[1]);
  }
  std::ranges::sort(ratios);
  auto median = 0.5 * (ratios[2] + ratios[3]);
  std::cerr << "median ratio of |dH| " << median << " (" << ratios.front() << " .. " << ratios.back() << ")\n";
  EXPECT_GT(median, 3.0);
  EXPECT_LT(median, 5.5);
}

// A diverging trajectory can drive n0 = exp(phi1 + eta) or mu = exp(psi - eta) to zero or infinity in double
// precision; such a point is outside the support rather than an exception (this aborted a run with a broken build)
TEST(Node_hmc_numerics, an_underflowing_parameter_is_outside_the_support) {
  auto pool = ctpl::thread_pool{1};
  auto c = Case{.tips = 10, .pop = Pop::exponential};
  auto tree = make_tree(spread_tip_times(c.tips, c.dated), 29);
  auto run = make_run(pool, tree, c);
  auto hmc = run->make_node_hmc();
  auto n = hmc.dimension();  // ..., psi, phi1, phi2 with mu, n0 and g sampled
  for (auto [j, value] : {std::pair{n - 2, -1000.0}, std::pair{n - 2, 1000.0}, std::pair{n - 3, -1000.0},
                          std::pair{n - 3, 1000.0}}) {
    SCOPED_TRACE(absl::StrFormat("coordinate %d = %g", j, value));
    auto q = hmc.initial_q();
    q[j] = value;
    auto why = Node_hmc_outside::none;
    auto gradient = std::vector<double>{};
    auto result = std::optional<double>{};
    ASSERT_NO_THROW(result = hmc.log_density(q, &gradient, &why));
    EXPECT_FALSE(result.has_value());
    EXPECT_EQ(why, Node_hmc_outside::not_finite);
  }
}

// A branch that is positive in age coordinates can be empty in time coordinates once t = t_ref - a is rounded: with
// the latest sample at t = 1000.25, an inner node 1e-15 days above its youngest sample has the same time as that sample.
// Such a point is outside the support, in `log_density` and in `apply`, as in the local ratio move.
TEST(Node_hmc_numerics, a_branch_empty_in_time_coordinates_is_outside_the_support) {
  auto pool = ctpl::thread_pool{1};
  auto c = Case{.tips = 12, .dated = false, .pop = Pop::constant};
  auto tree = make_tree(spread_tip_times(c.tips, c.dated), 31);
  for (Node_index v = 0; v != std::ssize(tree); ++v) {
    auto& node = tree.at(v);
    node.t += 1000.25;
    node.t_min += 1000.25;
    node.t_max += 1000.25;
    for (auto& m : node.mutations) { m.t += 1000.25; }
  }
  auto run = make_run(pool, tree, c);
  auto hmc = run->make_node_hmc();
  ASSERT_TRUE(hmc.log_density(hmc.initial_q(), nullptr).has_value());
  auto q = hmc.initial_q();
  q[1] = -40.0;  // the first inner node below the root sits at r = 4e-18 of the way up from its anchor (age 0)
  auto why = Node_hmc_outside::none;
  EXPECT_FALSE(hmc.log_density(q, nullptr, &why).has_value());
  EXPECT_EQ(why, Node_hmc_outside::not_finite);
  auto tree_copy = run->tree();
  EXPECT_FALSE(hmc.apply(q, tree_copy).has_value());
}

// (g) Without the option nothing changes; with it, the run refuses a target without the exact correction
TEST(Node_hmc_dynamics, the_move_needs_the_exact_correction) {
  auto pool = ctpl::thread_pool{1};
  auto c = Case{.tips = 10};
  auto tree = make_tree(spread_tip_times(c.tips, c.dated), 23);
  auto run = make_run(pool, tree, c);
  run->set_exact_coalescent_correction(false);
  EXPECT_THROW(run->check_node_hmc_supported(), std::invalid_argument);
  EXPECT_EQ(run->node_hmc_trajectories(), 0);
}

}  // namespace delphy
