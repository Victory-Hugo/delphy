#ifndef DELPHY_FREERATE_H_
#define DELPHY_FREERATE_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/random/bit_gen_ref.h"

namespace delphy {

// FreeRate site-rate model (Yang 1995; Soubrier et al 2012): every site l belongs to one of K categories for the
// whole tree, P(c_l = k) = w_k, and evolves at the relative rate nu_l = r_{c_l}.  The weights sum to one and the
// mean relative rate is one, sum_k w_k r_k = 1, so that the clock rate stays identifiable.  The parameters are
// sampled in the coordinates (w, x) with x_k = w_k r_k, both on the simplex, under the prior
//
//   pi(w, x) = K! Dirichlet(w; a) Dirichlet(x; b) on the region r_1 < r_2 < ... < r_K,
//
// a density on the first K-1 coordinates of each simplex (see doc/extended/freerate.md).  The ordering removes the
// label symmetry; by the symmetry of the two Dirichlet factors every ordering has probability 1/K!.
struct Freerate_model {
  std::vector<double> w{1.0};  // category weights
  std::vector<double> r{1.0};  // category rates, strictly increasing
  double weight_prior_concentration = 1.0;  // a
  double share_prior_concentration = 1.0;   // b

  auto num_categories() const -> int { return static_cast<int>(std::ssize(w)); }
  auto x(int k) const -> double { return w[k] * r[k]; }
};

// Throws std::invalid_argument unless 1 <= K <= 255, w and r have K positive finite entries, sum w = 1 and
// sum w r = 1 within 1e-9, r is strictly increasing and both concentrations are positive
auto validate_freerate(const Freerate_model& model) -> void;

// K equal weights and rates proportional to 1, 2, ..., K (mean one); the starting point of a run
auto make_initial_freerate(int num_categories, double weight_prior_concentration = 1.0,
                           double share_prior_concentration = 1.0) -> Freerate_model;

// log pi(w, x) as above, including the normalizing constants; -inf outside the simplex or the ordered region
auto calc_log_freerate_prior(const std::vector<double>& w, const std::vector<double>& x, double a, double b)
    -> double;
auto calc_log_freerate_prior(const Freerate_model& model) -> double;

// The sites that share their number of mutations M and exposure E = mu_l Ttwiddle_l (the factor of nu_l in the
// sequence density) contribute identical factors; a group stands for `count` such sites.  Restored constant sites
// of one state form a single group.
struct Freerate_site_group {
  int num_muts;
  double exposure;
  int64_t count;
};
struct Freerate_site_groups {
  std::vector<Freerate_site_group> groups;
  std::vector<int> group_of_site;
};
auto group_freerate_sites(const std::vector<int>& num_muts_l, const std::vector<double>& exposure_l)
    -> Freerate_site_groups;

// log of the factor of one site with the category summed out: log sum_k w_k r_k^M exp(-r_k E)
auto calc_log_freerate_site_factor(int num_muts, double exposure, const std::vector<double>& w,
                                   const std::vector<double>& r) -> double;

// sum over groups of count * calc_log_freerate_site_factor
auto calc_log_freerate_marginal(const std::vector<Freerate_site_group>& groups, const std::vector<double>& w,
                                const std::vector<double>& r) -> double;

// P(c = k | M, E, w, r), normalized
auto calc_freerate_category_probs(int num_muts, double exposure, const std::vector<double>& w,
                                  const std::vector<double>& r) -> std::vector<double>;

struct Freerate_move_counts {
  int64_t weight_proposed = 0;
  int64_t weight_accepted = 0;
  int64_t share_proposed = 0;
  int64_t share_accepted = 0;
};

// One sweep of the collapsed Metropolis-Hastings kernel on (w, x) with every category summed out, whose target is
// pi(w, x) prod_groups (site factor)^count.  Each of `rounds` rounds makes one proposal on w with x held and one on x
// with w held: a uniformly chosen ordered pair i != j is shifted by +d and -d, with d ~ U(-eps, eps) and eps drawn
// from a fixed list independently of the state, so the proposal is symmetric in (w, x).  A proposal that leaves the
// simplex or the ordered region is rejected.  With K = 1 nothing happens.
auto freerate_collapsed_moves(Freerate_model& model, const std::vector<Freerate_site_group>& groups,
                              absl::BitGenRef bitgen, int rounds, Freerate_move_counts& counts) -> void;

// Text for logs and the run configuration: "K=2 w=0.6,0.4 r=0.25,2.125 a=1 b=1"
auto freerate_to_string(const Freerate_model& model) -> std::string;

}  // namespace delphy

#endif  // DELPHY_FREERATE_H_
