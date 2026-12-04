#ifndef DELPHY_NODE_HMC_H_
#define DELPHY_NODE_HMC_H_

#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "calibration.h"
#include "evo_model.h"
#include "phylo_tree.h"
#include "pop_model.h"

namespace delphy {

// What the q-space target of the node-age HMC needs besides the genealogy and the substitution model.  See
// doc/extended/node_hmc.md.
struct Node_hmc_params {
  double mu = 0.0;
  bool sample_mu = false;
  double mu_prior_alpha = 1.0;  // Gamma(alpha, beta) prior on mu
  double mu_prior_beta = 0.0;

  // Exponential (or constant) or Skygrid population model
  std::shared_ptr<const Pop_model> pop_model;
  bool sample_n0 = false;               // exponential: InvGamma prior on n0
  bool sample_g = false;                // exponential: Laplace prior on g, restricted to [g_min, g_max]
  double inv_n0_prior_alpha = 0.0;
  double inv_n0_prior_beta = 0.0;
  double g_prior_mu = 0.0;
  double g_prior_scale = 1.0;
  double g_min = -std::numeric_limits<double>::infinity();
  double g_max = +std::numeric_limits<double>::infinity();
  bool sample_skygrid_level = false;    // Skygrid: the level of the curve moves, its shape does not
  double skygrid_inv_nbar_prior_alpha = 0.0;
  double skygrid_inv_nbar_prior_beta = 0.0;
  bool skygrid_barrier_enabled = false;
  double skygrid_barrier_loc = 0.0;
  double skygrid_barrier_scale = 1.0;
  double max_abs_gamma = 700.0;

  // Calibrations and the nodes they are on, parallel; may be empty
  const Calibration_set* calibrations = nullptr;
  std::vector<Node_index> calibration_nodes;

  // Root ages above this (in days back from the latest sample) are outside the range of the coalescent grid
  double max_root_age = std::numeric_limits<double>::infinity();
};

// Why a point of a trajectory is outside the support (doc/extended/node_hmc.md, section 4)
enum class Node_hmc_outside { none, not_finite, root_beyond_grid, calibration_bound, growth_rate_bound, population_floor,
                              skygrid_range };

// The coordinates, target and gradient of the node-age HMC for one trajectory: built from the current state, whose
// topology, mutation counts and relative positions, anchors and masses it freezes.
//
// q = (eta, x_v for the inner nodes other than the root in pre-order, then psi, phi1, phi2 and phi0 when present).
class Node_hmc {
 public:
  Node_hmc(const Phylo_tree& tree, const Global_evo_model& evo, const Node_vector<double>& lambda_i,
           Node_hmc_params params, double eta_mass);

  auto dimension() const -> int { return static_cast<int>(q0_.size()); }
  auto initial_q() const -> const std::vector<double>& { return q0_; }
  auto masses() const -> const std::vector<double>& { return masses_; }
  auto t_ref() const -> double { return t_ref_; }

  // log pi_q up to a constant, and its gradient if `gradient` is not null; nullopt outside the support (`why` says
  // where)
  auto log_density(const std::vector<double>& q, std::vector<double>* gradient,
                   Node_hmc_outside* why = nullptr) const -> std::optional<double>;

  // The part of log pi_q that the run's own target lacks: sum_b M_b log L_b + log |J(q)|
  auto log_extra(const std::vector<double>& q) const -> double;

  // Writes the node and mutation times of q into `tree` (a copy of the tree this was built from) and returns mu and
  // the population model at q
  struct Values {
    double mu;
    std::shared_ptr<const Pop_model> pop_model;
  };
  // nullopt if a node would not be strictly older than its children or a mutation would not stay strictly inside its
  // branch and in strict order (in time coordinates); `tree` is then left partly written and must be discarded
  auto apply(const std::vector<double>& q, Phylo_tree& tree) const -> std::optional<Values>;

  // R_b of the branch above `node` (doc section 2): log G_b = -mu R_b L_b + M_b log mu + const
  auto branch_rate(Node_index node) const -> double { return branch_rate_[node]; }

  // Index of each parameter in q, or -1
  auto psi_index() const -> int { return i_psi_; }
  auto phi1_index() const -> int { return i_phi1_; }
  auto phi2_index() const -> int { return i_phi2_; }
  auto phi0_index() const -> int { return i_phi0_; }

 private:
  enum class Pop_kind { exponential, constant, skygrid };

  const Phylo_tree* tree_;
  Node_hmc_params params_;
  Pop_kind pop_kind_;
  double t_ref_ = 0.0;
  int n_tips_ = 0;
  std::vector<Node_index> inner_;          // inner nodes in pre-order, root first
  std::vector<int> parent_pos_;            // position in `inner_` of each one's parent (-1 for the root)
  std::vector<std::vector<int>> inner_children_;  // positions in `inner_` of each one's inner children
  std::vector<double> anchor_;             // m_v: age of the oldest sample below
  std::vector<double> tip_ages_;
  Node_vector<int> pos_;                   // position in `inner_`, -1 for tips
  Node_vector<double> branch_rate_;        // R_b by child node
  Node_vector<int> branch_mutations_;      // M_b by child node
  int64_t total_mutations_ = 0;
  // Relative positions of the mutations on each branch, flattened in node order (`mutation_begin_` has n + 1
  // offsets), and whether each one is strictly after the previous mutation (or the top of the branch)
  std::vector<int64_t> mutation_begin_;
  std::vector<double> mutation_fraction_;
  std::vector<char> mutation_strictly_after_previous_;
  std::vector<int> calibration_pos_;       // position in `inner_` of each calibrated node
  std::vector<double> skygrid_shape_;      // delta_k
  int i_psi_ = -1, i_phi1_ = -1, i_phi2_ = -1, i_phi0_ = -1;
  std::vector<double> q0_;
  std::vector<double> masses_;

  auto ages_of(const std::vector<double>& q, std::vector<double>& ages, std::vector<double>& r) const -> void;
  // The ordering condition of `apply` for the ages `ages` and the relative mutation positions of the start state
  auto times_strictly_ordered(const std::vector<double>& ages) const -> bool;
  auto mu_of(const std::vector<double>& q) const -> double;
  auto pop_model_of(const std::vector<double>& q) const -> std::shared_ptr<const Pop_model>;
};

}  // namespace delphy

#endif // DELPHY_NODE_HMC_H_
