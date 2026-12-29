#ifndef DELPHY_REFERENCE_RATES_H_
#define DELPHY_REFERENCE_RATES_H_

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "evo_model.h"
#include "sequence.h"

namespace delphy {

using Tail_counts = std::array<int64_t, 4>;

// Counts follow the reference, independently of the events on the tree.
// The tail is a sequence of four runs in A,C,G,T order.
class Reference_counts {
 public:
  using Counts = std::array<int, 4>;

  Reference_counts(const Real_sequence& ref, Tail_counts tail);
  // The old and new references differ only at the supplied sites.
  Reference_counts(const Real_sequence& ref, const Reference_counts& old, std::vector<Site_index> changed);

  auto head() const -> Site_index { return cuts_[0]; }
  auto length() const -> Site_index { return cuts_[4]; }
  auto mismatches() const -> const std::vector<Site_index>& { return mismatches_; }
  auto prefix(Site_index end) const -> Counts;
  auto counts(Site_index lo, Site_index hi) const -> Counts;
  auto total() const -> const Counts& { return total_; }

 private:
  std::array<Site_index, 5> cuts_{};
  std::vector<Counts> prefix_;
  std::vector<Site_index> mismatches_;
  std::vector<Counts> corrections_;
  Counts total_{};

  auto build_head(const Real_sequence& ref) -> void;
  auto append_exception(const Real_sequence& ref, Site_index i) -> void;
};

// A published table owns either a dense prefix or a frozen index with four current rates.
struct Reference_rates {
  Reference_rates() = default;
  explicit Reference_rates(std::vector<double> values) : dense{std::move(values)} {}
  Reference_rates(std::shared_ptr<const Reference_counts> index, const Site_evo_model& model);

  std::vector<double> dense;
  std::shared_ptr<const Reference_counts> index;
  std::array<double, 4> rates{};
  double indexed_total{};

  auto dot(const Reference_counts::Counts& counts) const -> double;
};

// A borrowed view for calculations and edits within one model generation.
class Rate_view {
 public:
  Rate_view(const std::vector<double>& dense) : dense_{dense} {}
  Rate_view(const Reference_rates& rates) : dense_{rates.dense}, indexed_{rates.index ? &rates : nullptr} {}

  auto total() const -> double { return indexed_ ? indexed_->indexed_total : dense_.back(); }
  auto range(Site_index lo, Site_index hi) const -> double {
    if (not indexed_) { return dense_[hi] - dense_[lo]; }
    return indexed_->dot(indexed_->index->counts(lo, hi));
  }

 private:
  std::span<const double> dense_;
  const Reference_rates* indexed_{};
};

}  // namespace delphy

#endif  // DELPHY_REFERENCE_RATES_H_
