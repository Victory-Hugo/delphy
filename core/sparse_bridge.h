#ifndef DELPHY_SPARSE_BRIDGE_H_
#define DELPHY_SPARSE_BRIDGE_H_

#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "absl/random/bit_gen_ref.h"

#include "ctmc_bridge.h"
#include "sequence.h"

namespace delphy {

// Compare successive base-2^32 digits, including for probabilities below 2^-64.
inline auto sparse_coin(long double p, absl::BitGenRef bits) -> bool {
  if (not (p >= 0 && p <= 1)) { throw std::domain_error("Invalid thinning probability"); }
  if (p == 1) { return true; }
  while (p > 0) {
    auto w = std::ldexp(p, 32);
    auto digit = static_cast<std::uint32_t>(w);
    auto r = std::uniform_int_distribution<std::uint32_t>{}(bits);
    if (r != digit) { return r < digit; }
    p = w - digit;
  }
  return false;
}

template<class Visit>
auto sparse_candidates(Site_index lo, Site_index n, long double u, absl::BitGenRef bits, Visit& visit,
                       bool known = false) -> void {
  if (n == 0 || u == 0) { return; }
  auto any = [u](Site_index m) { return u == 1 ? 1.L : -std::expm1(m * std::log1p(-u)); };
  auto total = any(n);
  if (not known && not sparse_coin(total, bits)) { return; }
  if (n == 1) {
    visit(lo);
    return;
  }
  auto left = n / 2;
  auto hit = sparse_coin(any(left) / total, bits);
  if (hit) { sparse_candidates(lo, left, u, bits, visit, true); }
  sparse_candidates(lo + left, n - left, u, bits, visit, not hit);
}

// Backward messages for a fixed number of uniformization steps to the endpoint.
// 'returns' requires a real departure when starting at the endpoint.
struct Return_bridge {
  struct Message {
    Seq_vector<long double> to_end{};
    long double returns{};
    long double weight{};
  };
  Seq_matrix<long double> transition{};
  Real_seq_letter end{};
  std::vector<Message> messages;
  long double empty{};
  long double nonempty{};

  Return_bridge(const Seq_matrix<double>& q, long double omega, long double z, Real_seq_letter a);
  auto probability() const -> long double { return nonempty / (empty + nonempty); }
  auto sample(double duration, absl::BitGenRef bits, std::vector<Ctmc_bridge_event>& events) const -> void;
};

auto sparse_category(const std::vector<long double>& weights, absl::BitGenRef bits) -> int;

}  // namespace delphy
#endif
