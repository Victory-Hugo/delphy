#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/random/distributions.h"
#include "ctpl_stl.h"

#include "ctmc_bridge.h"
#include "distributions.h"
#include "history_gibbs.h"
#include "long_range_regraft.h"
#include "phylo_tree_calc.h"
#include "reference_rates.h"
#include "run.h"
#include "spr_move.h"
#include "spr_trace.h"

namespace delphy {

struct Kernel_test_peer {
  using Terms = Subrun::Spr_terms;

  static auto propose(Subrun& part, bool study, Node_index x, Phylo_tree_loc loc) -> Terms {
    part.validate_derived_quantities();
    part.move_accepted_ = false;
    auto result = Terms{};
    if (study) { part.spr1_move(&result); }
    else { part.spr_move_core(x, loc, 1.0, &result); }
    if (not part.move_accepted_) { result.x = k_no_node; }
    return result;
  }

  static auto reform(Subrun& part, bool reference) -> void {
    part.validate_derived_quantities();
    if (not reference) {
      part.branch_reform_move();
    } else {
      auto x = part.pick_random_node();
      const auto& tree = part.tree();
      if (x != tree.root) {
        part.spr_move_core(x, {tree.at_root().sibling_of(x), tree.at_root().t}, 1.0);
      }
    }
  }

  static auto history_move(Subrun& part, bool star) -> bool {
    part.validate_derived_quantities();
    part.move_accepted_ = false;
    if (star) { part.node_state_gibbs_move(); }
    else { part.branch_history_gibbs_move(); }
    return part.move_accepted_;
  }

  static auto table(Run& run) -> std::shared_ptr<const Reference_rates> {
    run.validate_derived_quantities();
    return run.cur_ref_cum_Q_l();
  }

  static auto lr_model(Run& run) -> lr::Model {
    auto m = lr::Model{};
    run.fill_long_range_regraft_model(m);
    return m;
  }

  static auto same_rng(const Run& a, const Run& b) -> bool {
    return a.bitgen_ == b.bitgen_ && a.subbitgens_ == b.subbitgens_
        && a.long_range_regraft_bitgen_ == b.long_range_regraft_bitgen_;
  }

  static auto bind(Run& run) -> Site_history_sampler& {
    run.validate_derived_quantities();
    if (run.subruns_.empty()) { run.repartition(); }
    run.push_global_params_to_subruns();
    return run.subruns_.front().history_sampler(Move_kind::branch_history_gibbs);
  }

  static auto sampler(Subrun& part) -> Site_history_sampler& {
    return part.history_sampler(Move_kind::branch_history_gibbs);
  }

  static auto start_batch(Run& run) -> void {
    run.repartition();
    run.run_global_moves();
    run.push_global_params_to_subruns();
    run.validate_derived_quantities();
  }

  static auto batch(Run& run, int count) -> void { run.run_corrected_local_batch(count); }

  static auto candidate(Run& twin, int count) -> double {
    twin.run_local_moves(count);
    twin.reassemble();
    twin.validate_derived_quantities();
    return absl::Uniform(twin.bitgen_, 0.0, 1.0);
  }

  static auto cuts(const Run& run) -> std::vector<int> {
    auto result = std::vector<int>{};
    for (const auto& p : run.tree_partition_.parts()) {
      if (&p != &run.tree_partition_.parts()[run.tree_partition_.root_part_index()]) { result.push_back(p.info().cut_point); }
    }
    std::ranges::sort(result);
    return result;
  }

  static auto single_spr_decision(Run& twin) -> int {
    auto& part = twin.subruns_.front();
    part.validate_derived_quantities();
    part.move_accepted_ = false;
    // Consume the random scan of mcmc_sub_iteration with unit weight on SPR.
    (void)absl::Uniform(part.bitgen_, 0.0, 1.0);
    auto terms = Terms{};
    part.spr1_move(&terms);
    if (terms.x == k_no_node) { return -1; }
    return part.move_accepted_ ? 1 : 0;
  }

  static auto weights(Ctmc_bridge_sampler& sampler, double t) -> std::vector<double> {
    auto total = sampler.build_jump_weights(Real_seq_letter::A, Real_seq_letter::A, t);
    auto result = sampler.weights_;
    for (auto& w : result) { w /= total; }
    return result;
  }
};

namespace {

constexpr auto A = Real_seq_letter::A;
constexpr auto C = Real_seq_letter::C;
constexpr auto G = Real_seq_letter::G;
constexpr auto T = Real_seq_letter::T;

auto model() -> Global_evo_model {
  auto evo = make_single_partition_global_evo_model(5);
  evo.nu_l = {1.0, 0.6, 0.9, 1.4, 0.8};
  auto& p = evo.partition_evo_model.front();
  p.pi_a = {0.12, 0.48, 0.25, 0.15};
  p.mu = 0.4;
  for (auto a : k_all_real_seq_letters) {
    p.q_ab[a][a] = 0.0;
    for (auto b : k_all_real_seq_letters) {
      if (a == b) { continue; }
      auto r = 1.0 + (index_of(a) + index_of(b)) * 0.2;
      p.q_ab[a][b] = r * p.pi_a[b];
      p.q_ab[a][a] -= p.q_ab[a][b];
    }
  }
  return evo;
}

auto example(int n = 4) -> Phylo_tree {
  auto t = Phylo_tree{2 * n - 1};
  t.root = 2 * n - 2;
  t.ref_sequence = {A, C, G, T, A};
  for (auto i = 0; i < n; ++i) {
    auto& tip = t.at(i);
    tip.t = tip.t_min = tip.t_max = 0;
    tip.name = "s" + std::to_string(i);
  }
  for (auto i = n; i <= t.root; ++i) {
    auto& p = t.at(i);
    p.t = -(i - n + 1.0);
    p.t_min = -std::numeric_limits<float>::max();
    p.t_max = std::numeric_limits<float>::max();
    auto left = 2 * (i - n);
    p.children = {left, left + 1};
    t.at(left).parent = t.at(left + 1).parent = i;
  }
  t.at_root().parent = k_no_node;
  t.at(0).mutations = {{A, 0, C, -0.8}, {C, 0, A, -0.3}};
  if (n > 2) {
    t.at_root().missations = {{Missation{4, A}}, t.ref_sequence};
    t.at(n).missations = {{Missation{2, G}}, t.ref_sequence};
    t.at(1).missations = {{Missation{1, C}}, t.ref_sequence};
    t.at(2).mutations = {{G, 2, C, -0.3}};
    t.at(n + 1).mutations = {{A, 0, G, -2.3}};
  }
  assert_phylo_tree_integrity(t, true);
  return t;
}

// Reconstruct each column by walking the complete tree. Never read cached rates or graft descriptors.
auto base(const Phylo_tree& t, Node_index v, int l) -> Real_seq_letter {
  while (v != k_no_node) {
    for (const auto& m : t.at(v).mutations | std::views::reverse) {
      if (m.site == l) { return m.to; }
    }
    v = t.at(v).parent;
  }
  return t.ref_sequence[l];
}

auto missing(const Phylo_tree& t, Node_index v, int l) -> bool {
  for (; v != k_no_node; v = t.at(v).parent) {
    if (t.at(v).missations.contains(l)) { return true; }
  }
  return false;
}

auto proposal_rate(const Phylo_tree& t, const Global_evo_model& e) -> double {
  auto sum = 0.0;
  auto n = 0;
  for (auto l = 0; l < t.num_sites(); ++l) {
    if (missing(t, t.root, l)) { continue; }
    ++n;
    auto a = base(t, t.root, l);
    for (auto b : k_all_real_seq_letters) {
      if (a != b) { sum += e.nu_l[l] * e.mu_l(l) * e.q_l_ab(l, a, b); }
    }
  }
  return sum / n;
}

auto history(const Phylo_tree& t, Node_index x, double rate) -> double {
  auto result = 0.0;
  auto p = t.at(x).parent;
  auto s = t.at(p).sibling_of(x);
  for (auto l = 0; l < t.num_sites(); ++l) {
    auto count = [&](Node_index v) {
      return std::ranges::count_if(t.at(v).mutations, [&](const auto& m) { return m.site == l; });
    };
    auto len = 0.0;
    auto events = 0;
    auto open = false;
    auto same = false;
    if (p == t.root) {
      if (missing(t, p, l)) { continue; }
      for (auto v : {x, s}) {
        if (missing(t, v, l)) { open = true; continue; }
        events += count(v);
        len += t.at(v).t - t.at(p).t;
      }
      same = base(t, x, l) == base(t, s, l);
    } else {
      if (missing(t, x, l)) { continue; }
      for (auto v = x; v != t.root; ) {
        auto a = t.at(v).parent;
        len += t.at(v).t - t.at(a).t;
        events += count(v);
        if (not missing(t, t.at(a).sibling_of(v), l)) {
          same = base(t, a, l) == base(t, x, l);
          break;
        }
        v = a;
        open = v == t.root;
      }
    }
    auto z = std::exp(-4.0 * rate * len / 3);
    result += events * std::log(rate / 3) - rate * len;
    if (not open) { result -= std::log((1.0 + (same ? 3 : -1) * z) / 4); }
  }
  return result;
}

auto compare_reverse(bool study) -> void {
  auto pool = ctpl::thread_pool{1};
  auto hits = std::array<int, 4>{};
  auto worst = std::array<double, 4>{};
  auto forward = 0.0;
  auto g_error = 0.0;
  for (auto seed = 1u; seed <= 800; ++seed) {
    auto scope = Local_arena_scope{};
    auto input = example();
    if (seed % 2 == 0) {
      // Site 3 is known only below tip 0. An inner move can then change the root too.
      input.at(1).missations = {{Missation{1, C}, Missation{3, T}}, input.ref_sequence};
      input.at(5).missations = {{Missation{3, T}}, input.ref_sequence};
    }
    auto run = delphy::Run{pool, std::mt19937{seed}, seed, input, 1.0};
    auto& part = run.subruns_for_testing().front();
    part.set_evo(model());
    part.set_t_max_tip(0);
    part.set_local_move_mix({.spr1_wide_fraction = 1});
    const auto old = part.tree();
    const auto& now = part.tree();
    auto left = old.at_root().left_child();
    auto right = old.at_root().right_child();
    auto x = seed % 3 == 0 ? left : old.at(left).left_child();
    auto loc = seed % 3 == 0 ? Phylo_tree_loc{right, old.at_root().t}
        : seed % 3 == 1 ? Phylo_tree_loc{old.root, -3.5}
        : Phylo_tree_loc{old.at(right).left_child(), -0.6};
    auto old_g = part.log_G();
    auto r = Kernel_test_peer::propose(part, study, x, loc);
    if (r.x == k_no_node) { continue; }
    auto mu = proposal_rate(old, part.evo());
    auto reverse = proposal_rate(now, part.evo());
    auto i = old.root != now.root ? 1 : old.at(r.x).parent == old.root ? 0 : 2;
    if (i != 2 && std::abs(mu - reverse) < 1e-8) { continue; }
    if (i == 2 && old.at(old.at(r.x).parent).sibling_of(r.x) ==
        now.at(now.at(r.x).parent).sibling_of(r.x)) { continue; }
    if (i == 2 && std::abs(mu - reverse) > 1e-8) { i = 3; }
    assert_phylo_tree_integrity(now, true);
    auto ref = history(old, r.x, reverse);
    worst[i] = std::max(worst[i], std::abs(ref - r.reverse));
    forward = std::max(forward, std::abs(history(now, r.x, mu) - r.forward));
    part.invalidate_derived_quantities();
    g_error = std::max(g_error, std::abs(part.log_G() - old_g - r.delta_g));
    if (++hits[i] == 1) {
      std::cout << "case=" << i << " seed=" << seed << " mu=" << mu << " reverse_mu=" << reverse
                << " scored=" << r.reverse << " reference=" << ref << '\n';
    }
  }
  for (auto i = 0; i < 4; ++i) {
    std::cout << "case=" << i << " n=" << hits[i] << " max_reverse_error=" << worst[i] << '\n';
    EXPECT_GT(hits[i], 0);
    EXPECT_LT(worst[i], 1e-10);
  }
  std::cout << "forward_error=" << forward << " log_G_error=" << g_error << '\n';
  EXPECT_LT(forward, 1e-10);
  EXPECT_LT(g_error, 1e-10);
}

TEST(Kernel_balance, spr1_reverse) { compare_reverse(true); }
TEST(Kernel_balance, spr_core_reverse) { compare_reverse(false); }

TEST(Kernel_balance, root_reform_is_one_joint_history_move) {
  auto pool = ctpl::thread_pool{1};
  auto different = 0;
  for (auto seed = 1u; seed <= 128; ++seed) {
    auto a = delphy::Run{pool, std::mt19937{seed}, seed, example(2), 1.0};
    auto b = delphy::Run{pool, std::mt19937{seed}, seed, example(2), 1.0};
    for (auto run : {&a, &b}) {
      auto& part = run->subruns_for_testing().front();
      part.set_evo(model());
      Kernel_test_peer::reform(part, run == &b);
    }
    const auto& ta = a.subruns().front().tree();
    const auto& tb = b.subruns().front().tree();
    for (auto i = 0; i < 3; ++i) {
      if (ta.at(i).mutations != tb.at(i).mutations) { ++different; break; }
    }
  }
  std::cout << "extra time updates=" << different << "/128\n";
  EXPECT_EQ(different, 0);
}

// Inverse-CDF probe. Vary just the first uniform, then hold the trajectory draws fixed.
struct First_uniform {
  using result_type = uint64_t;
  uint64_t first;
  std::mt19937_64 tail;
  int calls = 0;
  static constexpr auto min() -> result_type { return 0; }
  static constexpr auto max() -> result_type { return UINT64_MAX; }
  auto operator()() -> result_type { return ++calls == 1 ? first : tail(); }
};

// With mean 0.99, P(K > 10 | K >= 1) exceeds 1e-8. Force a
// tail trajectory without needing hundreds of millions of draws.
TEST(Kernel_balance, truncated_poisson_has_no_fixed_upper_cap) {
  struct Tail {
    using result_type = uint64_t;
    int draws = 0;
    bool upper = true;
    static constexpr auto min() -> result_type { return 0; }
    static constexpr auto max() -> result_type { return UINT64_MAX; }
    auto operator()() -> result_type {
      if (++draws <= 10) { return upper ? UINT64_MAX - (uint64_t{1} << 30) : (uint64_t{1} << 30); }
      return draws == 11 ? (uint64_t{1} << 63) : (uint64_t{1} << 60);
    }
  };
  auto rng = Tail{};
  auto dist = K_truncated_poisson_distribution{0.99, 1};
  auto lower = Tail{0, false};
  EXPECT_GT(std::max(dist(rng), dist(lower)), 10);
}

auto jc() -> Seq_matrix<double> {
  auto q = Seq_matrix<double>{};
  for (auto a : k_all_real_seq_letters) {
    for (auto b : k_all_real_seq_letters) { q[a][b] = a == b ? -1.0 : 1.0 / 3; }
  }
  return q;
}

TEST(Kernel_balance, integrated_jc_history_scores) {
  auto evo = make_single_partition_global_evo_model(1);
  evo.nu_l = {1.0};
  evo.partition_evo_model[0] = {.mu = 1.0, .pi_a = {0.25, 0.25, 0.25, 0.25}, .q_ab = jc()};
  for (auto u : {0.0, 5e-17, 1e-12, 1e-8, 8e-5, 0.0014142, 0.0014143, 0.002}) {
    auto tree = example(2);
    tree.ref_sequence = {A};
    tree.at_root().t = -0.5 * u;
    tree.at(0).mutations.clear();
    auto score = [&]() {
      auto cum = calc_cum_Q_l_for_sequence(tree.ref_sequence, evo);
      auto lambda = calc_lambda_i(tree, evo, cum);
      auto masks = calc_num_sites_missing_at_every_node(tree);
      auto spr = Spr_move{tree, 1.0, true, evo, lambda, cum, masks};
      return std::exp(spr.analyze_graft(0).log_alpha_mut);
    };
    auto p0 = std::exp(-u) / (1 + 0.75 * std::expm1(-4 * u / 3));
    auto empty = score();
    EXPECT_NEAR(empty, p0, 5e-16);
    if (u == 0) { continue; }
    tree.at(0).mutations = {{A, 0, C, -0.4 * u}, {C, 0, A, -0.2 * u}};
    // Three middle states and the ordered two-time simplex on the joined path.
    auto pair = score() * 3 * u * u / 2;
    auto p2 = p0 * u * u / 6;
    std::cout << "distance=" << u << " score0_error=" << empty-p0 << " score2_error=" << pair-p2 << '\n';
    EXPECT_NEAR(pair, p2, 2e-15 * p2);
  }
}

TEST(Kernel_balance, equal_endpoint_skip_law) {
  for (auto u : {1e-8, 8e-5, 0.0014142, 0.0014143, 0.002}) {
    auto draws = [&](uint64_t first, int seed) {
      auto rng = First_uniform{first, std::mt19937_64(seed)};
      auto ms = sample_mutational_history(1, u, 1.0, {}, rng);
      return std::pair{rng.calls, std::ssize(ms)};
    };
    auto low = uint64_t{0};
    auto high = uint64_t{1} << 63;
    while (high - low > 1) {
      auto mid = low + (high - low) / 2;
      (draws(mid, 42).first > 1 ? low : high) = mid;
    }
    auto ge2 = 0.0L;
    auto term = 1.0L;
    for (auto k = 1; k <= 20; ++k) {
      term *= static_cast<long double>(u) / k;
      if (k >= 2) { ge2 += term; }
    }
    auto stop = std::ldexp(static_cast<long double>(low), -64);
    auto expected = ge2 / (1 + ge2);
    auto paa = (1 + 3 * std::exp(-4.0L * u / 3)) / 4;
    auto p0 = std::exp(-static_cast<long double>(u)) / paa;
    auto p2 = p0 * u * u / 6;
    // Renewal after a failed return. Conditional on an attempt, return mass is
    // (exp(u) P_AA - 1) / ge2, evaluated by the embedded jump chain.
    auto ret = 0.0L;
    term = 1.0L;
    auto same = 1.0L;
    for (auto k = 1; k <= 20; ++k) {
      term *= static_cast<long double>(u) / k;
      same = (1 - same) / 3;
      ret += term * same;
    }
    auto den = (1 - stop) + stop * ret / ge2;
    auto actual0 = (1 - stop) / den;
    auto actual2 = stop * (u * u / 6) / ge2 / den;
    auto pairs = 0;
    for (auto i = 0; i < 64; ++i) { pairs += draws(1, i).second == 2; }
    std::cout << "muT=" << u << " p_attempt=" << stop << " ref=" << expected
              << " p0_error=" << actual0 - p0 << " p2=" << actual2 << " ref=" << p2
              << " forced_pairs=" << pairs << '\n';
    EXPECT_GT(pairs, 0);
    EXPECT_LT(std::abs(stop - expected), 1e-19L + expected * 1e-12L);
    EXPECT_LT(std::abs(actual2 - p2), 1e-19L + p2 * 1e-12L);
    // The reference is evaluated in long double, whose type and math functions are no more precise than
    // double on some platforms (macOS arm64, WebAssembly); scale the tolerance to the precision delivered.
    const auto e = 2.71828182845904523536028747135266249775724709369995L;
    auto math_eps = std::max(std::numeric_limits<long double>::epsilon(), std::abs(std::exp(1.0L) - e) / e);
    EXPECT_LT(std::abs(actual0 - p0), 2e-18L + 8 * math_eps);
  }
}

TEST(Kernel_balance, zero_duration) {
  auto rng = std::mt19937_64{11};
  EXPECT_TRUE(sample_mutational_history(1, 0.0, 1.0, {}, rng).empty());
  auto delta = Site_deltas{{0, {A, C}}};
  EXPECT_THROW(sample_mutational_history(1, 0.0, 1.0, delta, rng), std::domain_error);
  auto sampler = Ctmc_bridge_sampler{jc()};
  auto events = std::vector<Ctmc_bridge_event>{};
  sampler.sample(A, A, 0.0, 1.0, rng, events);
  EXPECT_TRUE(events.empty());
  EXPECT_THROW(sampler.sample(A, C, 0.0, 1.0, rng, events), std::domain_error);
}

TEST(Kernel_balance, short_uniformization) {
  auto sampler = Ctmc_bridge_sampler{jc()};
  for (auto u : {1e-12, 1e-8, 1e-7, 1e-6, 0.0014142, 0.0014143}) {
    auto w = Kernel_test_peer::weights(sampler, u);
    auto p0 = std::exp(-u) / (1 + 0.75 * std::expm1(-4 * u / 3));
    auto p2 = p0 * u * u / 6;
    auto actual = std::ssize(w) > 2 ? w[2] : 0.0;
    std::cout << "tau=" << u << " p0_error=" << w[0] - p0 << " p2=" << actual << " ref=" << p2 << '\n';
    EXPECT_NEAR(w[0], p0, 2e-13);
    EXPECT_NEAR(actual, p2, p2 * 2e-13);
    if (u >= 1e-8) {
      auto rng = First_uniform{static_cast<uint64_t>(std::ldexp(p2 * 0.5, 64)), std::mt19937_64{11}};
      auto events = std::vector<Ctmc_bridge_event>{};
      sampler.sample(A, A, u, 1.0, rng, events);
      EXPECT_EQ(std::ssize(events), 2);
    }
  }
  // A directed four-cycle needs three actual jumps from A to T.
  auto q = Seq_matrix<double>{};
  for (auto a : k_all_real_seq_letters) {
    q[a][a] = -1;
    q[a][real_seq_letter_from_index((index_of(a) + 1) % 4)] = 1;
  }
  auto cycle = Ctmc_bridge_sampler{q};
  auto u = 1e-9;
  auto ref = std::exp(-u) * u * u * u / 6;
  auto actual = cycle.calc_transition_prob(A, T, u);
  std::cout << "cycle=" << actual << " ref=" << ref << '\n';
  EXPECT_NEAR(actual, ref, 1e-12 * ref);
}


constexpr auto pop = 5.0;
constexpr auto width = 4.0;

auto batch_run(ctpl::thread_pool& pool, unsigned seed, bool multi, bool narrow = false) -> std::unique_ptr<Run> {
  auto tree = example(8);
  // Leave two singletons in the root part so a regraft can create a new cut.
  tree.at(11).children = {6, 10};
  tree.at(13).children = {7, 11};
  tree.at(7).parent = 13;
  tree.at(10).parent = 11;
  assert_phylo_tree_integrity(tree, true);
  auto run = std::make_unique<Run>(pool, std::mt19937{seed}, seed, tree, width);
  run->set_pop_model(std::make_shared<Exp_pop_model>(0, pop, 0, 1));
  run->set_final_pop_size_move_enabled(false);
  run->set_pop_growth_rate_move_enabled(false);
  run->set_mu(0.05);
  run->set_mu_move_enabled(false);
  run->set_alpha_move_enabled(false);
  run->set_coal_prior_fixed_t_step(width);
  run->set_site_history_refreshes_per_global_move(18);
  run->set_site_history_refresh_parallel(true);
  run->set_local_move_mix({.spr1 = 24.0, .spr1_wide_fraction = 1.0});
  run->set_topology_moves_enabled(true);
  if (multi) {
    run->set_num_parts(2);
    run->set_threshold_partition_params(0.5, 0.5, 4, 0);
    run->set_threshold_partitioning(true);
  }
  auto config = std::stringstream{};
  config << "version 1\ncalibration root\n taxa all\n age_units years_bp\n age_reference_year 2020\n"
         << " distribution uniform\n"
         << (narrow ? " youngest 0.01917808\n oldest 0.01917809\n" : " youngest 0\n oldest 2\n")
         << "end\ncalibration pair\n taxa s0 s1\n age_units years_bp\n age_reference_year 2020\n"
         << " distribution uniform\n youngest 0\n oldest 3\nend\n";
  run->set_calibrations(read_calibration_config(config));
  run->set_exact_coalescent_correction(true);
  return run;
}

// Integrate the Kingman hazard exactly over event gaps or over cells of the
// specified width using the independently integrated mean lineage count.
auto coal(const Phylo_tree& t, bool cells) -> double {
  auto ages = std::vector<double>{};
  for (const auto& v : index_order_traversal(t)) {
    if (t.at(v).is_inner_node()) { ages.push_back(-t.at(v).t); }
  }
  std::ranges::sort(ages);
  auto result = -std::ssize(ages) * std::log(pop);
  auto area = [&](double k, double h) { return h * k * (k - 1) / (2 * pop); };
  if (cells) {
    for (auto lo = 0.0; lo < ages.back(); lo += width) {
      auto k = 1.0;
      for (auto a : ages) { k += std::clamp((a - lo) / width, 0.0, 1.0); }
      result -= area(k, width);
    }
  } else {
    auto k = std::ssize(ages) + 1;
    auto last = 0.0;
    for (auto a : ages) {
      result -= area(k--, a - last);
      last = a;
    }
  }
  return result;
}

auto sequence_density(const Phylo_tree& t, const Global_evo_model& e) -> double {
  auto g = 0.0;
  for (auto l = 0; l < t.num_sites(); ++l) {
    auto rate = e.mu_l(l) * e.nu_l[l];
    if (missing(t, t.root, l)) { continue; }
    g += std::log(e.pi_l_a(l, base(t, t.root, l)));
    for (auto v : index_order_traversal(t)) {
      if (v == t.root || missing(t, v, l)) { continue; }
      auto parent = t.at(v).parent;
      auto a = base(t, parent, l);
      auto time = t.at(parent).t;
      for (const auto& m : t.at(v).mutations) {
        if (m.site != l) { continue; }
        EXPECT_EQ(a, m.from);
        g += (m.t - time) * rate * e.q_l_ab(l, a, a) + std::log(rate * e.q_l_ab(l, a, m.to));
        time = m.t;
        a = m.to;
      }
      g += (t.at(v).t - time) * rate * e.q_l_ab(l, a, a);
    }
  }
  return g;
}

auto compare_tree(const Phylo_tree& actual, const Phylo_tree& expected, int* sibling_swaps = nullptr) -> void {
  ASSERT_EQ(actual.root, expected.root);
  ASSERT_EQ(actual.ref_sequence, expected.ref_sequence);
  for (auto i : index_order_traversal(actual)) {
    const auto& a = actual.at(i);
    const auto& b = expected.at(i);
    EXPECT_EQ(a.parent, b.parent);
    if (sibling_swaps && a.is_inner_node() && b.is_inner_node() && a.left_child() == b.right_child()) {
      EXPECT_EQ(a.right_child(), b.left_child());
      ++*sibling_swaps;
    } else {
      EXPECT_EQ(a.children, b.children);
    }
    EXPECT_EQ(a.t, b.t);
    EXPECT_EQ(a.mutations, b.mutations);
    EXPECT_EQ(a.missations, b.missations);
    EXPECT_EQ(a.missations.from_states, b.missations.from_states);
    EXPECT_EQ(a.name, b.name);
  }
}

auto audit_state(Run& run, bool multi, bool narrow = false) -> double {
  const auto& t = run.tree();
  assert_phylo_tree_integrity(t, true);
  auto original = example(8);
  for (auto i = 0; i != 8; ++i) {
    for (auto l = 0; l != t.num_sites(); ++l) {
      EXPECT_EQ(missing(t, i, l), missing(original, i, l));
      if (not missing(t, i, l)) { EXPECT_EQ(base(t, i, l), base(original, i, l)); }
    }
  }
  EXPECT_EQ(t.at(0).parent, t.at(1).parent);
  EXPECT_EQ(run.calibration_nodes(), (std::vector<int>{t.root, t.at(0).parent}));
  auto prior = -std::log(narrow ? 0.01917809 - 0.01917808 : 2.0) - std::log(3.0);
  EXPECT_NEAR(run.log_calibration_prior(), prior, 1e-10);
  EXPECT_NEAR(run.log_calibration_prior_from_parts(), prior, 1e-10);
  auto cuts = std::vector<int>{};
  if (multi) {
    for (auto i : index_order_traversal(t)) {
      const auto& p = t.at(i);
      if (p.is_inner_node() && t.at(p.left_child()).is_tip() && t.at(p.right_child()).is_tip()) {
        cuts.push_back(i);
      }
    }
  }
  EXPECT_EQ(Kernel_test_peer::cuts(run), cuts);
  EXPECT_EQ(run.num_muts(), run.calc_cur_num_muts());
  EXPECT_EQ(run.num_muts_ab(), run.calc_cur_num_muts_ab());
  EXPECT_EQ(run.state_frequencies_of_ref_sequence(), run.calc_cur_state_frequencies_of_ref_sequence());
  auto g = sequence_density(t, run.evo());
  auto exact = coal(t, false);
  auto cell = coal(t, true);
  auto target = g + exact + prior + run.calc_cur_log_other_priors();
  EXPECT_NEAR(run.log_G(), g, 1e-9);
  EXPECT_NEAR(run.log_coalescent_prior(), exact, 1e-9);
  EXPECT_NEAR(run.calc_cur_log_coalescent_prior(), cell, 1e-9);
  EXPECT_NEAR(run.log_posterior(), target, 1e-9);
  for (const auto& part : run.subruns()) {
    auto lambda = part.calc_cur_lambda_i(part.calc_cur_ref_cum_Q_l());
    EXPECT_EQ(part.num_sites_missing_at_every_node(), part.calc_cur_num_sites_missing_at_every_node());
    for (auto i : index_order_traversal(part.tree())) { EXPECT_NEAR(lambda[i], part.lambda_i()[i], 1e-9); }
    EXPECT_NEAR(part.log_augmented_coalescent_prior(), part.calc_cur_log_augmented_coalescent_prior(), 1e-8);
  }
  return std::abs(run.log_posterior() - target);
}

TEST(Spr_trace_test, predicts_real_edits_including_root_and_missing_tips) {
  auto masks = [](const Phylo_tree& tree) {
    auto tips = std::array<uint64_t, 7>{};
    for (auto v : post_order_traversal(tree)) {
      const auto& n = tree.at(v);
      tips[v] = n.is_tip() ? uint64_t{1} << v : tips[n.left_child()] | tips[n.right_child()];
    }
    return tips;
  };
  for (auto [x, d, time] : std::vector<std::tuple<int, int, double>>{
           {0, 1, -0.75}, {0, 6, -4.0}, {0, 2, -0.6}, {4, 2, -1.5}, {2, 4, -1.5}}) {
    auto scope = Local_arena_scope{};
    auto tree = example();
    auto original = tree;
    auto before = masks(tree);
    auto backbone = before;
    auto p = tree.at(x).parent;
    for (auto& b : backbone) { b &= ~before[x]; }
    backbone[p] = 0;
    auto evo = model();
    auto cum = calc_cum_Q_l_for_sequence(tree.ref_sequence, evo);
    auto lambda = calc_lambda_i(tree, evo, cum);
    auto missing_at = calc_num_sites_missing_at_every_node(tree);
    auto move = Spr_move{tree, 0.25, true, evo, lambda, cum, missing_at};
    auto graft = move.analyze_graft(x);
    move.peel_graft(graft);
    move.move(x, d, time);
    auto actual = masks(tree);
    auto has = [](const auto& a, uint64_t c) { return c != 0 && std::ranges::find(a, c) != a.end(); };
    for (auto c = uint64_t{1}; c <= 15; ++c) {
      EXPECT_EQ(predict_spr_clade({c}, {before[x]}, {backbone[d]}, has(before, c),
                                  has(backbone, c), has(backbone, c ^ before[x])), has(actual, c));
    }
    for (auto tip = 0; tip < 4; ++tip) {
      for (auto l = 0; l < tree.num_sites(); ++l) {
        EXPECT_EQ(missing(tree, tip, l), missing(original, tip, l));
      }
    }
  }
}

TEST(Spr_trace_test, rejects_ambiguous_membership_and_existing_directory) {
  auto path = std::filesystem::temp_directory_path() / "spr-trace-invalid";
  ASSERT_TRUE(std::filesystem::create_directory(path));
  auto cfg = path / "sets";
  for (auto line : {"pair track 0 unknown", "pair track 0 s1 s1", "pair edge 1 s1 s2",
                    "pair track -1 s1", "a track 1 s0 s1\nb track 1 s1 s0", "a track 0 s1 s2"}) {
    std::ofstream{cfg} << line << '\n';
    EXPECT_THROW(Spr_trace(example(), cfg.string(), path.string()), std::invalid_argument);
  }
  std::filesystem::remove_all(path);
}

TEST(Spr_trace_test, validates_snapshot_plan_and_refuses_reuse) {
  auto scope = Local_arena_scope{};
  auto path = std::filesystem::temp_directory_path() / "spr-snapshot-plan";
  ASSERT_TRUE(std::filesystem::create_directory(path));
  auto cfg = path / "sets";
  auto plan = path / "plan";
  std::ofstream{cfg} << "pair track 1 s0 s1\n";
  auto pool = ctpl::thread_pool{1};
  auto run = batch_run(pool, 5u, false);
  auto i = 0;
  for (auto line : {"", "0 s1", "-3 s1", "2 unknown", "1 s1\n1 s0", "2 s0 extra"}) {
    auto dir = path / std::to_string(++i);
    auto trace = Spr_trace{run->tree(), cfg.string(), dir.string()};
    std::ofstream{plan} << line << '\n';
    EXPECT_THROW(trace.plan_snapshots(plan.string(), dir.string()), std::invalid_argument);
  }
  std::ofstream{plan} << "2 s0\n4 s1\n";
  for (auto reuse : {false, true}) {
    auto dir = path / std::to_string(++i);
    auto trace = Spr_trace{run->tree(), cfg.string(), dir.string()};
    if (reuse) {
      ASSERT_TRUE(std::filesystem::create_directory(dir / "snapshots"));
      EXPECT_THROW(trace.plan_snapshots(plan.string(), dir.string()), std::invalid_argument);
    } else {
      trace.plan_snapshots(plan.string(), dir.string());
      EXPECT_TRUE(std::filesystem::exists(dir / "snapshots" / "rates.tsv"));
    }
  }
  std::filesystem::remove_all(path);
}

TEST(Spr_trace_test, paired_search_preserves_calibrated_batches) {
  auto path = std::filesystem::temp_directory_path() / "spr-trace-calibrated";
  ASSERT_TRUE(std::filesystem::create_directory(path));
  auto cfg = path / "sets";
  std::ofstream{cfg} << "pair track 1 s0 s1\nother track 1 s1 s2\na edge 1 s0\nb edge 1 s2\nz edge 1 s7\n";
  auto pool = ctpl::thread_pool{1};
  auto yes = 0, no = 0;
  for (auto seed = 1u; seed <= 48; ++seed) {
    auto scope = Local_arena_scope{};
    auto a = batch_run(pool, seed, false);
    auto b = batch_run(pool, seed, false);
    auto dir = path / std::to_string(seed);
    b->set_spr_trace(std::make_shared<Spr_trace>(b->tree(), cfg.string(), dir.string()));
    for (auto* r : {a.get(), b.get()}) {
      r->set_local_move_mix({.spr1 = 24.0, .spr1_wide_fraction = 0.5});
      Kernel_test_peer::start_batch(*r);
      Kernel_test_peer::batch(*r, 100);
    }
    compare_tree(a->tree(), b->tree());
    EXPECT_EQ(a->log_posterior(), b->log_posterior());
    EXPECT_EQ(a->calibration_nodes(), b->calibration_nodes());
    EXPECT_EQ(a->exact_coalescent_batches_accepted(), b->exact_coalescent_batches_accepted());
    if (a->exact_coalescent_batches_accepted() > 0) { ++yes; } else { ++no; }
    auto input = std::ifstream{dir / "search.tsv"};
    auto header = std::string{}, first = std::string{};
    EXPECT_TRUE(std::getline(input, header) && std::getline(input, first));
    EXPECT_TRUE(std::filesystem::file_size(dir / "spr.bin") > 0);
    EXPECT_LT(audit_state(*b, false), 1e-8);
  }
  EXPECT_GT(yes, 0);
  EXPECT_GT(no, 0);
  std::filesystem::remove_all(path);
}

TEST(Kernel_balance, sampler_owns_snapshot_across_moves_and_rebinding) {
  auto scope = Local_arena_scope{};
  auto g = std::mt19937{103};
  auto e = model();
  e.nu_l.assign(5, 1.);
  auto source = std::make_shared<Global_evo_model>(e);
  auto parts = std::vector<Subrun>{};
  auto& part = parts.emplace_back(g, example(), true, source);
  part.set_history_storage(History_storage::shared);
  EXPECT_EQ(&Kernel_test_peer::sampler(part).evo(), source.get());
  auto weak = std::weak_ptr<const Global_evo_model>{source};
  source.reset();
  parts.emplace_back(g, example(), true, e);
  EXPECT_EQ(&Kernel_test_peer::sampler(parts.front()).evo(), weak.lock().get());
  auto snapshot = Site_history_sampler{e};
  auto temporary = Site_history_sampler{model()};
  e.partition_evo_model[0].mu *= 2.;
  EXPECT_EQ(snapshot.rate_scale_of_site(0), 0.4);
  EXPECT_EQ(temporary.rate_scale_of_site(0), 0.4);
  parts.front().set_evo(e);
  EXPECT_TRUE(weak.expired());
  auto& replaced = Kernel_test_peer::sampler(parts.front());
  EXPECT_EQ(replaced.rate_scale_of_site(0), 0.8);
  auto omega = replaced.sparse_omega();
  for (auto a : k_all_real_seq_letters) {
    for (auto b : k_all_real_seq_letters) { e.partition_evo_model[0].q_ab[a][b] *= 2.; }
  }
  parts.front().set_evo(e);
  EXPECT_EQ(Kernel_test_peer::sampler(parts.front()).sparse_omega(), 2. * omega);
  auto layout = make_global_evo_model({0, 1, 0, 1, 1});
  layout.partition_evo_model.assign(2, e.partition_evo_model.front());
  parts.front().set_evo(layout);
  EXPECT_EQ(Kernel_test_peer::sampler(parts.front()).sparse_omega(), 0.);
  auto shorter = make_single_partition_global_evo_model(2);
  shorter.partition_evo_model = e.partition_evo_model;
  EXPECT_EQ(Site_history_sampler{shorter}.sparse_omega(), 2. * omega);
  EXPECT_THROW((Site_history_sampler{std::shared_ptr<const Global_evo_model>{}}), std::invalid_argument);
}

TEST(Kernel_balance, rate_predicate_tracks_version_and_external_readers) {
  auto scope = Local_arena_scope{};
  auto pool = ctpl::thread_pool{1};
  auto run = batch_run(pool, 181, false);
  run->set_history_storage(History_storage::cached);
  run->set_history_profile(History_profile::full);
  run->set_history_gibbs_weight(1.);
  run->set_history_mode(History_mode::lazy);
  auto old = Kernel_test_peer::bind(*run);
  auto initial = old.rate_scale_of_site(0);
  run->set_mu(2. * initial);
  auto& next = Kernel_test_peer::bind(*run);
  EXPECT_NE(&next.evo(), &old.evo());
  EXPECT_EQ(old.rate_scale_of_site(0), initial);
  EXPECT_EQ(next.rate_scale_of_site(0), 2. * initial);
  auto address = &next.evo();
  auto scans = run->history_cost().global_scans;
  for (auto nu : {1., 0.5, 1.}) {
    auto rates = std::vector<double>(5, 1.);
    rates[2] = nu;
    run->set_nu(rates);
    auto& current = Kernel_test_peer::bind(*run);
    EXPECT_EQ(&current.evo(), address);
    auto control = Site_history_sampler{run->evo()};
    EXPECT_EQ(current.sparse_omega(), control.sparse_omega());
    EXPECT_EQ(current.sparse_omega() > 0., nu == 1.);
    EXPECT_TRUE(current.scan.reused);
    EXPECT_EQ(current.scan.elements, 0);
    EXPECT_EQ(control.scan.elements, nu == 1. ? 5 : 3);
    ++scans;
    EXPECT_EQ(run->history_cost().global_scans, scans);
    Kernel_test_peer::bind(*run);
    EXPECT_EQ(run->history_cost().global_scans, scans);
  }
  EXPECT_GT(run->history_cost().overwrites, 0);
}

TEST(Kernel_balance, history_storage_preserves_fixed_draws) {
  auto scope = Local_arena_scope{};
  for (auto mode : {History_mode::off, History_mode::lazy, History_mode::mix_c1, History_mode::mix_both}) {
    for (auto seed = 1; seed <= 512; ++seed) {
      auto e = model();
      if (seed % 5) { e.nu_l.assign(5, 1.); }
      e.partition_evo_model[0].mu = seed % 11 ? 0.09 : 1.;
      auto g = std::mt19937(seed);
      auto twin = g;
      auto a = Subrun{g, example(), seed % 3 != 0, e};
      auto b = Subrun{twin, example(), seed % 3 != 0, e};
      b.set_history_storage(History_storage::shared);
      for (auto* part : {&a, &b}) {
        part->set_history_mode(mode);
        part->set_history_gibbs_sites_per_move(10);
        if (seed % 7 == 0) { part->set_branch_rates(Node_vector<double>(7, 1.1)); }
      }
      auto star = seed % 2 == 0;
      EXPECT_EQ(Kernel_test_peer::history_move(a, star), Kernel_test_peer::history_move(b, star));
      EXPECT_EQ(g, twin);
      compare_tree(a.tree(), b.tree());
      EXPECT_EQ(a.log_G(), b.log_G());
      EXPECT_EQ(a.lambda_i(), b.lambda_i());
      const auto& x = a.sparse_stats()[star];
      const auto& y = b.sparse_stats()[star];
      EXPECT_EQ(x.model, y.model);
      EXPECT_EQ(x.root, y.root);
      EXPECT_EQ(x.scale, y.scale);
      EXPECT_EQ(x.incomplete, y.incomplete);
      EXPECT_EQ(x.candidates, y.candidates);
    }
  }
}

TEST(Kernel_balance, missing_history_draws_are_only_proposals) {
  auto scope = Local_arena_scope{};
  auto tree = example();
  auto evo = model();
  evo.nu_l.assign(5, 1.);
  evo.partition_evo_model[0].mu = 0.01;
  for (auto i : index_order_traversal(tree)) {
    tree.at(i).mutations.clear();
    tree.at(i).missations.clear();
  }
  tree.at_root().missations.intervals.insert(Site_interval{0, 5});
  for (auto star : {false, true}) {
    for (auto k : {1, 10}) {
      for (auto mode : {History_mode::off, History_mode::lazy}) {
        auto g = std::mt19937{7};
        auto part = Subrun{g, tree, false, evo};
        part.set_history_mode(mode);
        part.set_history_gibbs_sites_per_move(k);
        const auto& stats = part.history_gibbs_stats();
        for (auto i = 0; i < 100 && stats.branch_updates_proposed + stats.node_updates_proposed == 0; ++i) {
          EXPECT_FALSE(Kernel_test_peer::history_move(part, star));
        }
        EXPECT_EQ(stats.branch_updates_proposed + stats.node_updates_proposed, k);
        EXPECT_EQ(stats.branch_updates_performed + stats.node_updates_performed, 0);
        compare_tree(tree, part.tree());
      }
    }
  }
}

TEST(Kernel_balance, split_arrays_survive_held_readers_and_rate_changes) {
  auto pool = ctpl::thread_pool{1};
  auto scope = Local_arena_scope{};
  auto run = batch_run(pool, 55, false);
  run->set_history_profile(History_profile::full);
  run->set_history_storage(History_storage::cached);
  run->set_split_model(true);
  run->set_count_rates(true, Tail_counts{});
  auto old = Kernel_test_peer::bind(*run);
  auto rates = Kernel_test_peer::table(*run);
  ASSERT_TRUE(rates->index);
  auto before = run->long_cost();
  run->set_mu(0.1);
  auto next = Kernel_test_peer::bind(*run);
  auto after = Kernel_test_peer::table(*run);
  EXPECT_NE(&old.evo(), &next.evo());
  EXPECT_EQ(old.evo().nu_l.data(), next.evo().nu_l.data());
  EXPECT_EQ(old.evo().partition_for_site.data(), next.evo().partition_for_site.data());
  EXPECT_EQ(old.rate_scale_of_site(0), 0.05);
  EXPECT_EQ(next.rate_scale_of_site(0), 0.1);
  EXPECT_EQ(rates->index, after->index);
  EXPECT_EQ(Rate_view{*after}.total(), 2 * Rate_view{*rates}.total());
  EXPECT_EQ(run->long_cost().rate_elements, before.rate_elements);
  EXPECT_EQ(run->long_cost().layout_elements, before.layout_elements);
  EXPECT_EQ(run->long_cost().fill_elements, before.fill_elements);
  EXPECT_EQ(run->long_cost().head_scan, before.head_scan);
  run->set_nu({1., 1., 0.25, 1., 1.});
  auto mixed = Kernel_test_peer::bind(*run);
  EXPECT_NE(old.evo().nu_l.data(), mixed.evo().nu_l.data());
  EXPECT_EQ(old.evo().partition_for_site.data(), mixed.evo().partition_for_site.data());
  EXPECT_FALSE(Kernel_test_peer::table(*run)->index);
  EXPECT_EQ(mixed.evo().nu_l[2], 0.25);
  EXPECT_EQ(old.evo().nu_l[2], 1.);
  run->set_nu(std::vector<double>(5, 1.));
  ASSERT_TRUE(Kernel_test_peer::table(*run)->index);
  run->set_count_rates(true, Tail_counts{1, 0, 0, 0});
  EXPECT_FALSE(Kernel_test_peer::table(*run)->index);  // last column missing
  run->set_count_rates(true, std::nullopt);
  EXPECT_FALSE(Kernel_test_peer::table(*run)->index);
}

TEST(Kernel_balance, grouped_columns_keep_returns_and_reference_exceptions_separate) {
  auto scope = Local_arena_scope{};
  auto tree = example(2);
  auto sizes = lr::Tail{{1, 1, 1, 1}};
  auto counts = Reference_counts{tree.ref_sequence, {1, 1, 1, 1}};
  EXPECT_EQ(counts.mismatches(), lr::tail_ref_mismatches(tree, sizes));
  tree.ref_sequence = {A, A, C, G, T};
  auto current = Reference_counts{tree.ref_sequence, counts, {4, 3, 1, 2, 2}};
  EXPECT_TRUE(current.mismatches().empty());
  tree.at(0).mutations = {{A, 1, G, -0.8}, {G, 1, A, -0.3}};
  tree.at(1).mutations = {{A, 1, T, -0.5}};
  for (auto i : {0, 1}) {
    auto w = lr::Columns{tree, sizes, &current.mismatches()};
    EXPECT_EQ(w.extra, std::vector<int>{1});
    EXPECT_EQ(w.ordinary(0), 0u);
    EXPECT_EQ(w.label(w.rank(1)), 1);
    tree.at(i).mutations.clear();
  }
  auto w = lr::Columns{tree, sizes, &current.mismatches()};
  EXPECT_EQ(w.ordinary(0), 1u);
  EXPECT_EQ(current.total()[0], 2);
}

TEST(Kernel_balance, indexed_regraft_matches_expanded_reference) {
  auto pool = ctpl::thread_pool{1};
  auto scope = Local_arena_scope{};
  auto run = batch_run(pool, 7, false);
  run->set_count_rates(true, Tail_counts{});
  run->set_history_profile(History_profile::full);
  run->set_long_range_regraft_settings({.every = 1, .grouped_constant_sites = {Tail_counts{}}});
  run->log_G();
  auto model = Kernel_test_peer::lr_model(*run);
  auto control = model;
  control.ref_mismatch.reset();
  auto cfg = lr::Config{};
  cfg.move_missing_boundaries = cfg.remap_calibrations = true;
  auto decided = 0;
  const auto& tree = std::as_const(*run).tree();
  for (auto seed = 1; seed <= 64; ++seed) {
    auto g = lr::Engine(seed);
    auto twin = g;
    auto a = lr::propose(tree, model, cfg, g);
    auto b = lr::propose(tree, control, cfg, twin);
    EXPECT_EQ(a.stop, b.stop);
    EXPECT_EQ(a.q_fwd, b.q_fwd);
    EXPECT_EQ(a.q_rev, b.q_rev);
    EXPECT_EQ(a.log_r, b.log_r);
    EXPECT_EQ(a.dcal, b.dcal);
    EXPECT_EQ(g, twin);
    if (a.stop == lr::k_none) {
      ++decided;
      compare_tree(*a.candidate, *b.candidate);
    }
  }
  EXPECT_GT(decided, 0);
  EXPECT_GT(run->long_cost().lr_reuse, 0);
}

TEST(Kernel_balance, storage_only_preserves_batches_and_engines) {
  auto pool = ctpl::thread_pool{2};
  auto scope = Local_arena_scope{};
  for (auto indexed : {false, true}) {
    for (auto multi : {false, true}) {
      auto a = batch_run(pool, 77, multi);
      auto b = batch_run(pool, 77, multi);
      b->set_split_model(true);
      for (auto* r : {a.get(), b.get()}) {
        r->set_count_rates(indexed, Tail_counts{});
        r->set_history_storage(History_storage::cached);
        r->set_history_mode(History_mode::mix_both);
        r->set_history_gibbs_weight(15.);
        r->set_local_moves_per_global_move(100);
      }
      for (auto i = 0; i < 12; ++i) {
        a->do_mcmc_steps(100);
        b->do_mcmc_steps(100);
        compare_tree(std::as_const(*a).tree(), std::as_const(*b).tree());
        EXPECT_EQ(a->log_G(), b->log_G());
        EXPECT_TRUE(Kernel_test_peer::same_rng(*a, *b));
      }
    }
  }
}

auto check_sparse_after_regraft(History_storage storage, bool indexed = false) -> void {
  auto pool = ctpl::thread_pool{2};
  auto scope = Local_arena_scope{};
  auto run = batch_run(pool, 761, false);
  run->set_split_model(indexed);
  run->set_count_rates(indexed, Tail_counts{});
  run->set_history_storage(storage);
  run->set_history_mode(History_mode::mix_both);
  run->set_history_gibbs_weight(15.);
  run->set_local_moves_per_global_move(100);
  run->set_long_range_regraft_settings({.every = 1, .count = 2, .seed = 92913,
                                        .move_missing_boundaries = true, .remap_calibrations = true});
  run->do_mcmc_steps(4000);
  EXPECT_GT(run->long_range_regraft_counts().accepted, 0);
  auto before = run->sparse_stats();
  run->do_mcmc_steps(4000);
  for (auto i : {0, 1}) { EXPECT_GT(run->sparse_stats()[i].blocks, before[i].blocks); }
  EXPECT_LT(audit_state(*run, false), 1e-9);
}

TEST(Kernel_balance, sparse_after_regraft) { check_sparse_after_regraft(History_storage::copy); }
TEST(Kernel_balance, cached_sparse_after_regraft) { check_sparse_after_regraft(History_storage::cached); }

TEST(Kernel_balance, indexed_after_regraft) { check_sparse_after_regraft(History_storage::cached, true); }

auto check_sparse_corrected_batch(History_storage storage, bool indexed = false) -> void {
  auto pool = ctpl::thread_pool{2};
  for (auto multi : {false, true}) {
    auto rejected = 0, accepted = 0;
    auto worst = 0.;
    for (auto seed = 1u; seed <= 96; ++seed) {
      auto scope = Local_arena_scope{};
      auto run = batch_run(pool, seed, multi);
      run->set_count_rates(indexed, Tail_counts{});
      run->set_split_model(indexed);
      run->set_history_storage(storage);
      run->set_history_mode(History_mode::mix_both);
      run->set_history_gibbs_weight(30.);
      run->set_history_gibbs_sites_per_move(10);
      Kernel_test_peer::start_batch(*run);
      auto snapshot = run->tree();
      Kernel_test_peer::batch(*run, 100);
      const auto& stats = run->sparse_stats();
      auto changes = stats[0].paths + stats[1].paths + stats[0].time_only + stats[1].time_only;
      auto kept = stats[0].retained + stats[1].retained;
      if (run->exact_coalescent_batches_accepted()) {
        EXPECT_EQ(kept, changes);
        accepted += changes > 0;
      } else {
        EXPECT_EQ(kept, 0);
        compare_tree(run->tree(), snapshot);
        rejected += changes > 0;
      }
      worst = std::max(worst, audit_state(*run, multi));
    }
    std::cout << "multi=" << multi << " changed_accept=" << accepted << " changed_reject=" << rejected
              << " posterior_error=" << worst << '\n';
    EXPECT_GT(accepted, 0);
    EXPECT_GT(rejected, 0);
    EXPECT_LT(worst, 1e-9);
  }
}

TEST(Kernel_balance, indexed_corrected_batch) { check_sparse_corrected_batch(History_storage::cached, true); }
TEST(Kernel_balance, sparse_corrected_batch) { check_sparse_corrected_batch(History_storage::copy); }
TEST(Kernel_balance, cached_sparse_corrected_batch) { check_sparse_corrected_batch(History_storage::cached); }

TEST(Kernel_balance, corrected_batch) {
  auto pool = ctpl::thread_pool{2};
  for (auto multi : {false, true}) {
    auto accepted = 0, rejected = 0, blocked = 0, rollback_changes = 0;
    auto local_yes = 0, local_no = 0;
    auto worst = 0.0, ratio_error = 0.0;
    for (auto seed = 1u; seed <= 96; ++seed) {
      SCOPED_TRACE(seed);
      auto scope = Local_arena_scope{};
      auto run = batch_run(pool, seed, multi);
      auto twin = batch_run(pool, seed, multi);
      auto initial = run->tree();
      for (auto* r : {run.get(), twin.get()}) { Kernel_test_peer::start_batch(*r); }
      auto snapshot = run->tree();
      compare_tree(snapshot, twin->tree());
      auto changed = snapshot.ref_sequence != initial.ref_sequence;
      for (auto i : index_order_traversal(snapshot)) {
        changed |= snapshot.at(i).mutations != initial.at(i).mutations;
      }
      auto u = Kernel_test_peer::candidate(*twin, 60);
      const auto& proposed = twin->tree();
      auto d = coal(proposed, false) - coal(proposed, true) - coal(snapshot, false) + coal(snapshot, true);
      ratio_error = std::max(ratio_error, std::abs(d - twin->log_coal_exact_delta() + run->log_coal_exact_delta()));
      auto keep = std::log(u) < d;
      Kernel_test_peer::batch(*run, 60);
      ASSERT_EQ(run->exact_coalescent_batches_proposed(), 1);
      ASSERT_EQ(run->exact_coalescent_batches_accepted(), keep);
      compare_tree(run->tree(), keep ? proposed : snapshot);
      if (keep) { ++accepted; }
      else {
        ++rejected;
        if (changed && snapshot.at_root().t != proposed.at_root().t) { ++rollback_changes; }
      }
      for (const auto& c : run->move_counts()) {
        local_yes += c.accepted;
        local_no += c.proposed - c.accepted - c.blocked_by_partition;
        blocked += c.blocked_by_partition;
      }
      worst = std::max(worst, audit_state(*run, multi));
      if (HasFailure()) { return; }
    }
    std::cout << "multi=" << multi << " outer_yes=" << accepted << " outer_no=" << rejected
              << " retained_refresh_on_rejection=" << rollback_changes << " blocked=" << blocked
              << " local_yes=" << local_yes << " other_local_no=" << local_no
              << " posterior_error=" << worst << " ratio_error=" << ratio_error << '\n';
    EXPECT_GT(accepted, 0);
    EXPECT_GT(rejected, 0);
    EXPECT_GT(rollback_changes, 0);
    EXPECT_GT(local_yes, 0);
    EXPECT_GT(local_no, 0);
    EXPECT_LT(ratio_error, 1e-9);
    if (multi) { EXPECT_GT(blocked, 0); }
  }
}

TEST(Kernel_balance, local_metropolis_rejection_inside_batch) {
  auto pool = ctpl::thread_pool{1};
  auto rejected = 0, accepted = 0, sibling_swaps = 0;
  for (auto seed = 1u; seed <= 48; ++seed) {
    auto scope = Local_arena_scope{};
    auto run = batch_run(pool, seed, false);
    auto twin = batch_run(pool, seed, false);
    for (auto* r : {run.get(), twin.get()}) {
      r->set_calibrations({});
      Kernel_test_peer::start_batch(*r);
      r->subruns_for_testing().front().set_local_move_mix({0, 0, 0, 0, 1, 1});
    }
    auto decision = Kernel_test_peer::single_spr_decision(*twin);
    if (decision < 0) { continue; }
    auto snapshot = run->tree();
    auto target = run->log_posterior();
    Kernel_test_peer::batch(*run, 1);
    const auto& stats = run->move_counts()[static_cast<int>(Move_kind::spr1)];
    ASSERT_EQ(stats.proposed, 1);
    ASSERT_EQ(stats.accepted, decision);
    if (decision == 0) {
      ++rejected;
      EXPECT_EQ(run->exact_coalescent_batches_accepted(), 1);
      // Local SPR can exchange the two siblings when undoing a regraft.
      // Keep event order strict and count permutations of unordered children.
      compare_tree(run->tree(), snapshot, &sibling_swaps);
      EXPECT_NEAR(run->log_posterior(), target, 1e-9);
      assert_phylo_tree_integrity(run->tree(), true);
    } else {
      ++accepted;
    }
    if (HasFailure()) { return; }
  }
  std::cout << "local MH decisions: accepted=" << accepted << " rejected=" << rejected
            << " sibling_swaps=" << sibling_swaps << '\n';
  EXPECT_GT(rejected, 0);
  EXPECT_GT(accepted, 0);
}

TEST(Kernel_balance, hard_age_rejection) {
  auto pool = ctpl::thread_pool{1};
  auto forced = 0;
  for (auto seed = 1u; seed <= 128; ++seed) {
    auto scope = Local_arena_scope{};
    auto hard = batch_run(pool, seed, false, true);
    auto wide = batch_run(pool, seed, false);
    for (auto* r : {hard.get(), wide.get()}) {
      r->set_only_displacing_inner_nodes(true);
      Kernel_test_peer::start_batch(*r);
    }
    auto snapshot = hard->tree();
    compare_tree(snapshot, wide->tree());
    Kernel_test_peer::candidate(*wide, 1);
    auto age = -wide->tree().at_root().t / 365;
    if (0.01917808 <= age && age <= 0.01917809) { continue; }
    ++forced;
    Kernel_test_peer::batch(*hard, 1);
    EXPECT_EQ(hard->move_counts()[0].accepted, 0);
    EXPECT_EQ(hard->exact_coalescent_batches_accepted(), 1);
    compare_tree(hard->tree(), snapshot);
    audit_state(*hard, false, true);
    if (HasFailure()) { return; }
  }
  std::cout << "paired hard-age rejections=" << forced << '\n';
  EXPECT_GT(forced, 0);
}

// Track the ordered events on each branch separately. Reference differences
// are part of the shape, but are not substitutions on the observed genealogy.
struct Path_trace {
  std::vector<std::tuple<Node_index, Real_seq_letter, Real_seq_letter>> shape;
  std::vector<double> times;
};

auto trace_site(const Phylo_tree& tree, int l) -> Path_trace {
  auto result = Path_trace{};
  for (auto v : index_order_traversal(tree)) {
    for (const auto& m : tree.at(v).mutations) {
      if (m.site != l) { continue; }
      result.shape.emplace_back(v, m.from, m.to);
      if (v != tree.root) { result.times.push_back(m.t); }
    }
  }
  return result;
}

TEST(Kernel_balance, fixed_conditional_counts) {
  auto out = std::ofstream{};
  if (auto file = std::getenv("DELPHY_TEST_SITE_TRACE")) {
    ASSERT_FALSE(std::filesystem::exists(file));
    out.open(file);
    ASSERT_TRUE(out.is_open());
    out << "seed\tdraw\tnet\tsumAbs";
    for (auto l = 0; l < 6; ++l) { out << "\tn" << l << "\tdelta" << l << "\ttimeOnly" << l; }
    out << '\n';
  }
  auto evo = model();
  evo.nu_l[3] = 3.5;
  evo.nu_l.push_back(1e-6);
  evo.partition_for_site.push_back(0);
  auto sampler = Site_history_sampler{evo};
  auto sum = std::array<double, 6>{}, squares = sum;
  for (auto seed : {17, 37, 83}) {
    auto rng = std::mt19937_64(seed);
    auto t = example();
    t.ref_sequence.push_back(A);
    const auto start = t;
    for (auto draw = 0; draw != 10000; ++draw) {
      auto scope = Local_arena_scope{};
      auto old = std::array<Path_trace, 6>{};
      auto plans = std::vector<Site_refresh_plan>{};
      for (auto l = 0; l != 6; ++l) {
        old[l] = trace_site(t, l);
        plans.push_back(plan_site_history_refresh(t, l, sampler, rng));
        EXPECT_EQ(plans.back().performed, l != 4);
        EXPECT_EQ(plans.back().counts.num_old_events, std::ssize(old[l].times));
      }
      apply_site_history_refreshes(t, plans);
      auto n = std::array<int, 6>{}, delta = n, times_only = n;
      auto net = 0, absolute = 0;
      for (auto l = 0; l != 6; ++l) {
        auto current = trace_site(t, l);
        n[l] = std::ssize(current.times);
        ASSERT_EQ(n[l], plans[l].counts.num_new_events);
        delta[l] = n[l] - std::ssize(old[l].times);
        net += delta[l];
        absolute += std::abs(delta[l]);
        times_only[l] = current.shape == old[l].shape && current.times != old[l].times;
        sum[l] += n[l];
        squares[l] += n[l] * n[l];
      }
      if (out.is_open()) {
        out << seed << '\t' << draw << '\t' << net << '\t' << absolute;
        for (auto l = 0; l != 6; ++l) { out << '\t' << n[l] << '\t' << delta[l] << '\t' << times_only[l]; }
        out << '\n';
      }
      if (draw % 100 == 0) {
        assert_phylo_tree_integrity(t, true);
        for (auto v : index_order_traversal(t)) {
          EXPECT_EQ(t.at(v).t, start.at(v).t);
          EXPECT_EQ(t.at(v).parent, start.at(v).parent);
          if (not t.at(v).is_tip()) { continue; }
          for (auto l = 0; l < 6; ++l) {
            EXPECT_EQ(missing(t, v, l), missing(start, v, l));
            if (not missing(t, v, l)) { EXPECT_EQ(base(t, v, l), base(start, v, l)); }
          }
        }
      }
    }
  }
  // Independent block matrix exponential and pruning in tests/reference/conditional_counts.py.
  constexpr auto means = std::array{3.33397511237, 1.04959973312, 2.14009473334, 14.4821395566, 0.0, 5.70985e-13};
  constexpr auto vars = std::array{3.34888759040, 2.20630904449, 1.60642337284, 13.9814237511, 0.0, 1.14197e-12};
  constexpr auto m4 = std::array{38.8414644194, 19.6164924857, 10.6751250252, 599.98240398, 0.0, 4.56789e-12};
  constexpr auto n = 30000.0;
  for (auto l = 0; l != 6; ++l) {
    auto mean = sum[l] / n;
    auto var = (squares[l] - sum[l] * mean) / (n - 1);
    std::cout << "site=" << l << " mean=" << mean << " variance=" << var << '\n';
    EXPECT_NEAR(mean, means[l], 6 * std::sqrt(vars[l] / n));
    EXPECT_NEAR(var, vars[l], 6 * std::sqrt((m4[l] - (n - 3) / (n - 1) * vars[l] * vars[l]) / n));
  }
}

}  // namespace
}  // namespace delphy
