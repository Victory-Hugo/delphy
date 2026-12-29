#ifndef DELPHY_SPARSE_HISTORY_H_
#define DELPHY_SPARSE_HISTORY_H_

#include <array>
#include <cstdint>
#include <span>

#include "absl/random/bit_gen_ref.h"

#include "history_gibbs.h"
#include "phylo_tree.h"

namespace delphy {

enum class History_mode { off, lazy, mix_c1, mix_both };

struct Sparse_stats {
  int64_t calls{}, blocks{}, coverage{}, candidates{}, fast{}, occupied{}, incomplete{}, unequal{};
  int64_t root{}, model{}, scale{}, visits{}, time_only{}, paths{}, centers{}, retained{};

  auto operator+=(const Sparse_stats& other) -> Sparse_stats&;
};

// False requests the original random scan before any sites have been drawn.
auto sparse_history_move(
    Phylo_tree& tree, Node_index node, bool star, Site_history_sampler& sampler,
    std::span<double> lambda, std::span<const int> missing, absl::BitGenRef bits,
    int k, double block_probability, Sparse_stats& stats, History_gibbs_stats& totals, double& log_g) -> bool;

}  // namespace delphy
#endif
