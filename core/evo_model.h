#ifndef DELPHY_EVO_MODEL_H_
#define DELPHY_EVO_MODEL_H_

#include <cstddef>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include "sequence.h"

namespace delphy {

using Partition_index = int;
template<typename T>
using Partition_vector = std::vector<T>;

struct Site_evo_model {
  double mu{};
  Seq_vector<double> pi_a{};
  Seq_matrix<double> q_ab{};

  auto q_a(Real_seq_letter a) const -> double { return -q_ab[a][a]; }
};

// Ordinary model copies own their arrays. Only Run may share an already published
// array between generations. Detach before allowing any writes to such an array.
template<typename T>
class Model_array {
 public:
  explicit Model_array(Site_vector<T> values) : values_{std::make_shared<Site_vector<T>>(std::move(values))} {}
  Model_array(const Model_array& other) : Model_array{other.read()} {}
  Model_array(Model_array&&) noexcept = default;
  auto operator=(Model_array&&) noexcept -> Model_array& = default;
  auto operator=(const Model_array& other) -> Model_array& { return *this = other.read(); }
  auto operator=(const Site_vector<T>& values) -> Model_array& {
    if (values_.use_count() == 1) { *values_ = values; }
    else { values_ = std::make_shared<Site_vector<T>>(values); }
    return *this;
  }

  auto read() const -> const Site_vector<T>& { return *values_; }
  auto size() const -> std::size_t { return std::size(read()); }
  auto empty() const -> bool { return read().empty(); }
  auto data() const -> const T* { return read().data(); }
  auto begin() const { return read().begin(); }
  auto end() const { return read().end(); }
  auto operator[](Site_index i) const -> const T& { return read()[i]; }
  auto operator[](Site_index i) -> T& { return write()[i]; }
  auto at(Site_index i) const -> const T& { return read().at(i); }
  auto back() -> T& { return write().back(); }
  auto push_back(T x) -> void { write().push_back(x); }
  auto assign(std::size_t n, T x) -> void { write().assign(n, x); }
  auto operator==(const Model_array& other) const -> bool { return read() == other.read(); }
  auto operator==(const Site_vector<T>& other) const -> bool { return read() == other; }

 private:
  friend class Run;
  auto share_from(const Model_array& other) -> void { values_ = other.values_; }
  auto write() -> Site_vector<T>& {
    if (values_.use_count() != 1) { values_ = std::make_shared<Site_vector<T>>(read()); }
    return *values_;
  }
  std::shared_ptr<Site_vector<T>> values_;
};

struct Global_evo_model {
  Global_evo_model(Site_vector<Partition_index> partition_for_site,
                   std::vector<double> nu_l,
                   Partition_vector<Site_evo_model> partition_evo_model);
  
  Model_array<Partition_index> partition_for_site;
  Model_array<double> nu_l;
  Partition_vector<Site_evo_model> partition_evo_model;

  auto num_partitions() const -> Partition_index {
    return std::ssize(partition_evo_model);
  }
  
  auto mu_l(Site_index l) const -> double {
    return partition_evo_model[partition_for_site[l]].mu;
  }
  
  auto pi_l_a(Site_index l, Real_seq_letter a) const -> double {
    return partition_evo_model[partition_for_site[l]].pi_a[a];
  }

  auto q_l_a(Site_index l, Real_seq_letter a) const -> double {
    return partition_evo_model[partition_for_site[l]].q_a(a);
  }

  auto q_l_ab(Site_index l, Real_seq_letter a, Real_seq_letter b) const -> double {
    return partition_evo_model[partition_for_site[l]].q_ab[a][b];
  }
};

auto make_single_partition_global_evo_model(Site_index num_sites) -> Global_evo_model;
auto make_global_evo_model(Site_vector<Partition_index> partition_for_site) -> Global_evo_model;

}  // namespace delphy

#endif // DELPHY_EVO_MODEL_H_
