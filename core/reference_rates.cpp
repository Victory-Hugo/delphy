#include "reference_rates.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace delphy {

Reference_counts::Reference_counts(const Real_sequence& ref, Tail_counts tail) {
  cuts_[4] = std::ssize(ref);
  for (auto a = 3; a >= 0; --a) {
    if (tail[a] < 0 || tail[a] > cuts_[a+1]) { throw std::invalid_argument("Invalid reference tail length"); }
    cuts_[a] = cuts_[a+1] - tail[a];
  }
  build_head(ref);
  for (auto a = 0; a < 4; ++a) {
    for (auto i = cuts_[a]; i < cuts_[a+1]; ++i) {
      if (index_of(ref[i]) != a) { append_exception(ref, i); }
    }
  }
  total_ = prefix(length());
}

Reference_counts::Reference_counts(
    const Real_sequence& ref, const Reference_counts& old, std::vector<Site_index> changed)
    : cuts_{old.cuts_} {
  if (std::ssize(ref) != length()) { throw std::invalid_argument("Reference length changed"); }
  build_head(ref);
  changed.insert(changed.end(), old.mismatches_.begin(), old.mismatches_.end());
  std::ranges::sort(changed);
  auto unique = std::ranges::unique(changed);
  for (auto it = changed.begin(); it != unique.begin(); ++it) {
    if (*it >= head()) { append_exception(ref, *it); }
  }
  total_ = prefix(length());
}

auto Reference_counts::build_head(const Real_sequence& ref) -> void {
  prefix_.resize(head() + 1);
  for (auto i = 0; i < head(); ++i) {
    prefix_[i+1] = prefix_[i];
    ++prefix_[i+1][index_of(ref[i])];
  }
}

auto Reference_counts::append_exception(const Real_sequence& ref, Site_index i) -> void {
  auto original = std::upper_bound(cuts_.begin(), cuts_.end(), i) - cuts_.begin() - 1;
  auto current = index_of(ref.at(i));
  if (original == current) { return; }
  auto delta = corrections_.empty() ? Counts{} : corrections_.back();
  --delta[original];
  ++delta[current];
  mismatches_.push_back(i);
  corrections_.push_back(delta);
}

auto Reference_counts::prefix(Site_index end) const -> Counts {
  if (end < 0 || end > length()) { throw std::out_of_range("Invalid reference endpoint"); }
  if (end <= head()) { return prefix_[end]; }
  auto result = prefix_.back();
  auto n = std::lower_bound(mismatches_.begin(), mismatches_.end(), end) - mismatches_.begin();
  for (auto a = 0; a < 4; ++a) {
    result[a] += std::clamp(end, cuts_[a], cuts_[a+1]) - cuts_[a];
    if (n > 0) { result[a] += corrections_[n-1][a]; }
  }
  return result;
}

auto Reference_counts::counts(Site_index lo, Site_index hi) const -> Counts {
  if (lo > hi) { throw std::out_of_range("Reversed reference interval"); }
  auto result = prefix(hi);
  auto start = prefix(lo);
  for (auto a = 0; a < 4; ++a) { result[a] -= start[a]; }
  return result;
}

Reference_rates::Reference_rates(std::shared_ptr<const Reference_counts> counts, const Site_evo_model& model)
    : index{std::move(counts)} {
  if (not index) { throw std::invalid_argument("Missing reference counts"); }
  for (auto a : k_all_real_seq_letters) { rates[index_of(a)] = model.mu * model.q_a(a); }
  indexed_total = dot(index->total());
}

auto Reference_rates::dot(const Reference_counts::Counts& counts) const -> double {
  auto sum = 0.L;
  for (auto a = 0; a < 4; ++a) { sum += static_cast<long double>(counts[a]) * rates[a]; }
  return static_cast<double>(sum);
}

}  // namespace delphy
