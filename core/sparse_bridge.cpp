#include "sparse_bridge.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <vector>

#include "absl/random/distributions.h"

namespace delphy {

auto sparse_category(const std::vector<long double>& weights, absl::BitGenRef bits) -> int {
  auto total = 0.L;
  auto choice = -1;
  for (auto i = 0; i < std::ssize(weights); ++i) {
    auto w = weights[i];
    if (not (w >= 0 && std::isfinite(w))) { throw std::domain_error("Invalid bridge mass"); }
    if (w == 0) { continue; }
    auto previous = total;
    total += w;
    // Always flip the smaller probability, even when the larger rounds to one.
    if (choice < 0 || (w <= total / 2 ? sparse_coin(w / total, bits)
                                      : not sparse_coin(previous / total, bits))) {
      choice = i;
    }
  }
  if (choice < 0) { throw std::domain_error("No path with the requested endpoints"); }
  return choice;
}

Return_bridge::Return_bridge(const Seq_matrix<double>& q, long double omega, long double z, Real_seq_letter a)
    : end{a} {
  if (not (omega > 0 && z >= 0 && z <= 1)) { throw std::domain_error("Unsupported return bridge scale"); }
  for (auto s : k_all_real_seq_letters) {
    for (auto v : k_all_real_seq_letters) {
      transition[s][v] = (s == v ? 1.L : 0.L) + q[s][v] / omega;
      if (not (transition[s][v] >= 0 && transition[s][v] <= 1)) {
        throw std::domain_error("Invalid uniformized transition");
      }
    }
  }
  empty = std::exp(z * transition[a][a]);
  if (z == 0) { return; }
  messages.emplace_back().to_end[a] = 1;
  auto term = 1.L;
  for (auto n = 1; n <= 128; ++n) {
    const auto& prev = messages.back();
    auto next = Message{};
    for (auto s : k_all_real_seq_letters) {
      for (auto v : k_all_real_seq_letters) {
        next.to_end[s] += transition[s][v] * prev.to_end[v];
      }
      next.returns += transition[a][s] * (s == a ? prev.returns : prev.to_end[s]);
    }
    term *= z / n;
    next.weight = term * next.returns;
    nonempty += next.weight;
    messages.push_back(next);
    // A simple return cycle in four states has length at most four.
    if (n == 4 && nonempty == 0) {
      if (next.returns > 0 || messages[2].returns > 0 || messages[3].returns > 0) {
        throw std::underflow_error("Return mass underflow");
      }
      return;
    }
    auto tail = term * z / (n + 1) / (1 - z / (n + 2));
    if (nonempty > 0 && tail <= 1e-15L * nonempty) { return; }
  }
  throw std::domain_error("Return mass did not converge");
}

auto Return_bridge::sample(double duration, absl::BitGenRef bits, std::vector<Ctmc_bridge_event>& events) const
    -> void {
  auto weights = std::vector<long double>{};
  for (const auto& m : messages) { weights.push_back(m.weight); }
  auto n = sparse_category(weights, bits);
  auto times = std::vector<double>(n);
  for (auto& t : times) { t = absl::Uniform(absl::IntervalOpenOpen, bits, 0., duration); }
  std::ranges::sort(times);
  auto s = end;
  auto departed = false;
  for (auto i = 0; i < n; ++i) {
    const auto& m = messages[n - i - 1];
    weights.clear();
    for (auto v : k_all_real_seq_letters) {
      auto suffix = not departed && v == end ? m.returns : m.to_end[v];
      weights.push_back(transition[s][v] * suffix);
    }
    auto v = static_cast<Real_seq_letter>(sparse_category(weights, bits));
    if (v != s) {
      events.push_back({times[i], v});
      departed = true;
      s = v;
    }
  }
  if (not departed || s != end) { throw std::logic_error("Invalid nonempty return"); }
}

}  // namespace delphy
