#ifndef DELPHY_SKYGRID_REFIT_H_
#define DELPHY_SKYGRID_REFIT_H_

#include <vector>

#include "coalescent_grid.h"
#include "pop_model.h"

namespace delphy {

// A Gaussian approximation to the conditional distribution of the knot values of a staircase Skygrid curve given the
// genealogy and the smoothness tau,
//
//   p(gamma | genealogy, tau) ~ exp[ -sum_k (n_k gamma_k + I_k exp(-gamma_k)) - tau/2 sum_k (gamma_k - gamma_{k-1})^2 ],
//
// where n_k is the number of coalescences in the k'th interval and I_k is the integral over it of k(t) (k(t) - 1) / 2.
// The mean m is the mode of this log-concave density and the precision H = L L^T (tridiagonal) is its curvature there.
// Both depend on nothing but the event times, the knot times and tau.
//
// The joint time-scale move uses it to carry a curve from one genealogy to another, keeping z = L^T (gamma - m):
//
//   gamma' = m' + (L')^{-T} L^T (gamma - m),    |d gamma' / d gamma| = det L / det L'.
//
// The map from B to A inverts the one from A to B whatever the quality of the approximation, so it affects only the
// acceptance of the move.
class Skygrid_refit {
 public:
  // Only the knot times of `model`, which should be a staircase, matter.  The genealogy needs a coalescence.
  Skygrid_refit(const Coalescent_event_times& events, const Skygrid_pop_model& model, double tau);

  auto valid() const -> bool { return valid_; }  // was the mode found?
  auto mode() const -> const std::vector<double>& { return mode_; }
  auto log_det_l() const -> double { return log_det_l_; }
  auto standardize(const std::vector<double>& gamma) const -> std::vector<double>;  // z = L^T (gamma - m)
  auto restore(const std::vector<double>& z) const -> std::vector<double>;          // m + L^{-T} z

 private:
  auto factorize() -> bool;

  std::vector<double> num_coalescences_;  // n_k
  std::vector<double> exposure_;          // I_k
  double tau_;
  std::vector<double> mode_;
  std::vector<double> l_diag_;   // L_kk
  std::vector<double> l_lower_;  // L_{k+1,k}
  double log_det_l_ = 0.0;
  bool valid_ = false;
};

}  // namespace delphy

#endif // DELPHY_SKYGRID_REFIT_H_
