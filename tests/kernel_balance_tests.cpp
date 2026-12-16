#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <ranges>
#include <stdexcept>
#include <vector>

#include "ctpl_stl.h"

#include "ctmc_bridge.h"
#include "distributions.h"
#include "run.h"
#include "spr_move.h"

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
  auto hits = std::array<int, 3>{};
  auto worst = std::array<double, 3>{};
  auto forward = 0.0;
  auto g_error = 0.0;
  for (auto seed = 1u; seed <= 800; ++seed) {
    auto scope = Local_arena_scope{};
    auto run = delphy::Run{pool, std::mt19937{seed}, seed, example(), 1.0};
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
  for (auto i = 0; i < 3; ++i) {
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
    EXPECT_LT(std::abs(actual0 - p0), 2e-18L);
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

}  // namespace
}  // namespace delphy
