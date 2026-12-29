#include "sparse_history.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/random/distributions.h"

#include "phylo_tree_calc.h"
#include "sparse_bridge.h"

namespace delphy {

auto Sparse_stats::operator+=(const Sparse_stats& other) -> Sparse_stats& {
  calls += other.calls;
  blocks += other.blocks;
  coverage += other.coverage;
  candidates += other.candidates;
  fast += other.fast;
  occupied += other.occupied;
  incomplete += other.incomplete;
  unequal += other.unequal;
  root += other.root;
  model += other.model;
  scale += other.scale;
  visits += other.visits;
  time_only += other.time_only;
  paths += other.paths;
  centers += other.centers;
  retained += other.retained;
  return *this;
}

namespace {

using Base = Real_seq_letter;
using Branches = std::array<Node_index, 3>;

struct Neighborhood {
  Phylo_tree& tree;
  Site_history_sampler& sampler;
  Branches branches;
  int count;
  long double omega;
  long double bound;
  absl::BitGenRef bits;

  auto complete(Site_index l) const -> bool {
    if (count == 3 && (tree.at(branches[1]).missations.contains(l)
                       || tree.at(branches[2]).missations.contains(l))) { return false; }
    return not is_site_missing_at(tree, branches[0], l);
  }

  auto parent_state(Site_index l) const -> Base {
    return calc_site_state_at(tree, tree.node_loc(tree.at(branches[0]).parent), l);
  }
};

// Categories 1..7 are subsets of returning branches, 8..11 are center states
// (the unchanged center has zero weight in this second group).
struct Conditional {
  std::vector<Return_bridge> bridges;
  std::vector<long double> mass;
  long double probability{};

  Conditional(const Neighborhood& h, Site_index l, Base a) : mass(12) {
    auto duration = std::array<double, 3>{};
    auto scale = h.sampler.rate_scale_of_site(l);
    const auto& q = h.sampler.evo().partition_evo_model[0].q_ab;
    for (auto i = 0; i < h.count; ++i) {
      auto b = h.branches[i];
      duration[i] = h.tree.at(b).t - h.tree.at_parent_of(b).t;
      auto z = h.omega * scale * duration[i];
      bridges.emplace_back(q, h.omega, z, a);
      for (auto mask = 0; mask < (1 << i); ++mask) {
        auto prior = i == 0 ? 1.L : mass[mask];
        mass[mask | (1 << i)] = prior * bridges.back().nonempty;
        mass[mask] = prior * bridges.back().empty;
      }
    }
    if (h.count == 3) {
      auto p = h.sampler.calc_transition_probs(l, duration[0]);
      auto left = h.sampler.calc_transition_probs(l, duration[1]);
      auto right = h.sampler.calc_transition_probs(l, duration[2]);
      // Remove the common Poisson factor, as for the seven return categories.
      auto factor = std::exp(h.omega * scale * (duration[0] + duration[1] + duration[2]));
      for (auto x : k_all_real_seq_letters) {
        if (x != a) { mass[8 + index_of(x)] = factor * p[a][x] * left[x][a] * right[x][a]; }
      }
    }
    auto empty = mass[0];
    mass[0] = 0;
    auto sum = 0.L;
    for (auto w : mass) { sum += w; }
    probability = sum / (empty + sum);
    if (not (probability >= 0 && probability <= h.bound)) {
      throw std::domain_error("History probability outside thinning bound");
    }
  }
};

struct Endpoints {
  std::array<const Mutation*, 3> first{}, last{};
  bool replace{};

  auto center() const -> Base {
    if (last[0]) { return last[0]->to; }
    return first[1] ? first[1]->from : first[2]->from;
  }

  auto equal(int count) const -> bool {
    auto a = first[0] ? first[0]->from : center();
    if (count == 1) { return center() == a; }
    for (auto i : {1, 2}) {
      if ((last[i] ? last[i]->to : center()) != a) { return false; }
    }
    return true;
  }
};

struct Transaction {
  const Neighborhood& h;
  absl::flat_hash_map<Site_index, Endpoints> touched{};
  std::array<Mutation_list<>, 3> added{};
  double delta_lambda{};
  int centers{};
  int rewrites{};

  auto draw(Site_index l, Base a, Base old_center, bool occupied) -> void {
    auto dist = Conditional{h, l, a};
    auto hit = sparse_coin(occupied ? dist.probability : dist.probability / h.bound, h.bits);
    if (not hit && not occupied) { return; }
    ++rewrites;
    auto category = hit ? sparse_category(dist.mass, h.bits) : 0;
    auto center = category < 8 ? a : static_cast<Base>(category - 8);
    if (center != old_center) {
      ++centers;
      const auto& evo = h.sampler.evo();
      delta_lambda += h.sampler.rate_scale_of_site(l) * (evo.q_l_a(l, center) - evo.q_l_a(l, old_center));
    }
    auto events = std::vector<Ctmc_bridge_event>{};
    for (auto i = 0; i < h.count; ++i) {
      auto b = h.branches[i];
      auto start = h.tree.at_parent_of(b).t;
      auto finish = h.tree.at(b).t;
      auto state = i == 0 ? a : center;
      auto end = i == 0 ? center : a;
      events.clear();
      if (center != a) {
        h.sampler.sample_bridge(l, state, end, finish - start, h.bits, events);
      } else if (category & (1 << i)) {
        dist.bridges[i].sample(finish - start, h.bits, events);
      }
      auto prev = start;
      for (auto e : events) {
        auto time = start + e.t;
        if (not (prev < time && time < finish && state != e.to)) {
          throw std::domain_error("Unrepresentable sparse bridge event");
        }
        added[i].push_back({state, l, e.to, time});
        state = e.to;
        prev = time;
      }
      if (state != end) { throw std::logic_error("Wrong sparse bridge endpoint"); }
    }
  }

  auto commit(std::span<double> lambda, double& log_g, History_gibbs_stats& totals, Sparse_stats& stats) -> void {
    if (rewrites == 0) { return; }
    auto delta = 0.;
    auto removed = 0;
    auto created = 0;
    auto changed = absl::flat_hash_map<Site_index, bool>{};
    for (auto i = 0; i < h.count; ++i) {
      auto b = h.branches[i];
      auto& next = added[i];
      created += std::ssize(next);
      auto expected = absl::flat_hash_map<Site_index, Mutation_list<>>{};
      for (auto m : next) { expected[m.site].push_back(m); }
      const auto& old = h.tree.at(b).mutations;
      auto split = std::ssize(next);
      sort_mutations(next);
      for (auto it = old.rbegin(); it != old.rend(); ++it) {
        auto entry = touched.find(it->site);
        if (entry != touched.end() && entry->second.replace) {
          ++removed;
          auto& seq = expected[it->site];
          if (seq.empty() || seq.back().to != it->to || seq.back().from != it->from) {
            changed[it->site] = true;
          } else {
            seq.pop_back();
          }
        } else {
          next.push_back(*it);
        }
      }
      for (const auto& [l, seq] : expected) {
        if (not seq.empty()) { changed[l] = true; }
      }
      std::reverse(next.begin() + split, next.end());
      std::inplace_merge(next.begin(), next.begin() + split, next.end(), mutations_on_branch_less);
      auto score = [&](const auto& muts, double rate) {
        return calc_branch_log_G(h.tree.at_parent_of(b).t, h.tree.at(b).t, rate, h.sampler.evo(), muts);
      };
      delta += score(next, lambda[b] + (i == 0 ? delta_lambda : 0.)) - score(old, lambda[b]);
    }
    if (not std::isfinite(log_g + delta)) { throw std::domain_error("Invalid sparse history score"); }
    for (auto i = 0; i < h.count; ++i) { h.tree.at(h.branches[i]).mutations.swap(added[i]); }
    log_g += delta;
    lambda[h.branches[0]] += delta_lambda;
    totals.node_states_changed += centers;
    totals.events_removed += removed;
    totals.events_created += created;
    stats.centers += centers;
    stats.paths += std::ssize(changed);
    stats.time_only += rewrites - std::ssize(changed);
    stats.retained += rewrites;
  }
};

}  // namespace

auto check_unit_rates(std::span<const double> rates, History_scan& scan, bool timed) -> bool {
  using Clock = std::chrono::steady_clock;
  auto start = timed ? Clock::now() : Clock::time_point{};
  auto it = std::ranges::find_if_not(rates, [](double nu) { return nu == 1.; });
  scan.elements = it - rates.begin() + (it != rates.end());
  if (timed) { scan.nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count(); }
  return it == rates.end();
}

// Cache the eligibility check with the immutable copy used by the bridge sampler.
auto Site_history_sampler::sparse_omega() -> double {
  if (sparse_omega_) { return *sparse_omega_; }
  sparse_omega_ = 0.;
  if (evo_->num_partitions() != 1 || evo_->nu_l.empty()) { return 0.; }
  scan.reused = unit_rates_.has_value();
  if (not (unit_rates_ ? *unit_rates_ : check_unit_rates(evo_->nu_l, scan, time_scan))) { return 0.; }
  const auto& model = evo_->partition_evo_model.front();
  auto omega = 0.;
  for (auto a : k_all_real_seq_letters) { omega = std::max(omega, model.q_a(a)); }
  // Use the reference sampler for reducible or very poorly scaled models.
  for (auto a : k_all_real_seq_letters) {
    auto sum = 0.;
    for (auto b : k_all_real_seq_letters) {
      if (a != b && not (model.q_ab[a][b] > 1e-12 * omega)) { return 0.; }
      sum += model.q_ab[a][b];
    }
    if (std::abs(sum) > 1e-12 * omega) { return 0.; }
  }
  sparse_omega_ = omega;
  return omega;
}

auto sparse_history_move(
    Phylo_tree& tree, Node_index node, bool star, Site_history_sampler& sampler,
    std::span<double> lambda, std::span<const int> missing, absl::BitGenRef bits,
    int k, double block_probability, Sparse_stats& stats, History_gibbs_stats& totals, double& log_g) -> bool {
  ++stats.calls;
  if (node == tree.root) {
    ++stats.root;
    return false;
  }
  auto omega = sampler.sparse_omega();
  if (omega == 0) {
    ++stats.model;
    return false;
  }
  auto h = Neighborhood{tree, sampler, {node}, star ? 3 : 1, omega, 0, bits};
  if (star) {
    h.branches[1] = tree.at(node).children[0];
    h.branches[2] = tree.at(node).children[1];
  }
  auto z = 0.L;
  for (auto i = 0; i < h.count; ++i) {
    auto b = h.branches[i];
    auto t = tree.at(b).t - tree.at_parent_of(b).t;
    auto length = h.omega * sampler.rate_scale_of_site(0) * t;
    if (not (length >= 1e-75L && z + length <= 1)) {
      ++stats.scale;
      return false;
    }
    z += length;
  }
  // Round outwards after the products and sums for up to three branches.
  auto margin = 16 * std::numeric_limits<long double>::epsilon();
  h.bound = std::min(1.L, z * z * (1 + margin));
  auto L = tree.num_sites();
  if (sparse_coin(block_probability, bits)) {
    auto tx = Transaction{h};
    auto absent = missing[node];
    for (auto i = 0; i < h.count; ++i) {
      auto b = h.branches[i];
      if (i > 0) { absent += missing[b] - missing[node]; }
      for (const auto& m : tree.at(b).mutations) {
        auto& e = tx.touched[m.site];
        if (not e.first[i]) { e.first[i] = &m; }
        e.last[i] = &m;
      }
    }
    auto unequal = 0;
    for (auto& [l, e] : tx.touched) {
      // An event proves presence at the center. Only the child boundaries can exclude it.
      if (star && (tree.at(h.branches[1]).missations.contains(l)
                   || tree.at(h.branches[2]).missations.contains(l))) { continue; }
      if (not e.equal(h.count)) {
        ++unequal;
        continue;
      }
      e.replace = true;
      tx.draw(l, e.first[0] ? e.first[0]->from : e.center(), e.center(), true);
    }
    auto candidate = [&](Site_index l) {
      ++stats.candidates;
      if (tx.touched.contains(l) || not h.complete(l)) { return; }
      ++stats.visits;
      auto a = h.parent_state(l);
      tx.draw(l, a, a, false);
    };
    sparse_candidates(0, L, h.bound, bits, candidate);
    tx.commit(lambda, log_g, totals, stats);
    ++stats.blocks;
    stats.occupied += std::ssize(tx.touched);
    stats.visits += std::ssize(tx.touched);
    stats.incomplete += absent;
    stats.unequal += unequal;
    stats.coverage += L - absent - unequal;
    return true;
  }

  auto& proposed = star ? totals.node_updates_proposed : totals.branch_updates_proposed;
  auto& performed = star ? totals.node_updates_performed : totals.branch_updates_performed;
  for (auto i = 0; i < k; ++i) {
    auto l = absl::Uniform<Site_index>(absl::IntervalClosedOpen, bits, 0, L);
    ++proposed;
    ++stats.visits;
    auto complete = (missing[node] == 0 && (not star || (missing[h.branches[1]] == 0
                                                       && missing[h.branches[2]] == 0))) || h.complete(l);
    auto occupied = false;
    for (auto j = 0; j < h.count; ++j) {
      const auto& muts = tree.at(h.branches[j]).mutations;
      if (std::ranges::any_of(muts, [l](const Mutation& m) { return m.site == l; })) {
        occupied = true;
        break;
      }
    }
    if (complete && not occupied) {
      ++performed;
      if (not sparse_coin(h.bound, bits)) {
        ++stats.fast;
        continue;
      }
      ++stats.candidates;
      auto tx = Transaction{h};
      auto a = h.parent_state(l);
      tx.draw(l, a, a, false);
      tx.commit(lambda, log_g, totals, stats);
      continue;
    }
    stats.occupied += occupied;
    stats.incomplete += not complete;
    auto path = [&] {
      auto result = std::vector<std::array<int, 3>>{};
      for (auto j = 0; j < h.count; ++j) {
        for (auto m : tree.at(h.branches[j]).mutations) {
          if (m.site == l) { result.push_back({j, index_of(m.from), index_of(m.to)}); }
        }
      }
      return result;
    };
    auto before = path();
    auto a = h.parent_state(l);
    auto r = star ? gibbs_resample_node_site_state(tree, node, l, a, sampler, bits)
                  : gibbs_resample_branch_site_history(tree, node, l, a, sampler, bits);
    if (not r.performed) { continue; }
    ++performed;
    totals.events_removed += r.num_old_events;
    totals.events_created += r.num_new_events;
    totals.node_states_changed += r.state_changed;
    stats.centers += r.state_changed;
    if (r.num_old_events || r.num_new_events) {
      ++stats.retained;
      if (before == path()) { ++stats.time_only; } else { ++stats.paths; }
    }
    log_g += r.delta_log_G;
    lambda[node] += r.delta_lambda_at_node;
  }
  return true;
}

}  // namespace delphy
