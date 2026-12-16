#ifndef DELPHY_DISTRIBUTIONS_H_
#define DELPHY_DISTRIBUTIONS_H_

#include <algorithm>
#include <cmath>
#include <limits>

#include <absl/log/check.h>
#include <absl/random/distributions.h>

namespace delphy {

// x is distributed exponentially from a to b with the following pdf:
//
//         / c exp(lambda x),      a < x < b;
//  p(x) = |
//         \ 0,                    otherwise.
//
//  The CDF of this is
//
//         /  0,                                             x <= a;
//  P(x) = |  (c / lambda) [exp(lambda x) - exp(lambda a)],  a < x < b;
//         \  1,                                             b <= x.
//
// For normalization, c = lambda / [exp(lambda b) - exp(lambda a)].
//
// Hence, to sample from p(x), we draw a uniform value u in (0,1) and set
//
//  u = P(x) => x = a + (1/lambda) ln[1 + u * (e^{lambda (b - a)} - 1)].
//
// When |lambda (b-a)| >> 1, either because the ratio really is big or because
// one of the bounds is +/- infinity, we can use the following approximations instead:
//
//  x = b + (1/lambda) ln(u)   (if lambda > 0)
//
// or
//
//  x = a + (1/lambda) ln(u)   (if lambda < 0).
//
class Bounded_exponential_distribution {
 public:
  Bounded_exponential_distribution(double lambda, double a, double b)
      : lambda_{lambda}, a_{a}, b_{b} {
    CHECK(a_ <= b_) << a_ << " <=? " << b_;
    CHECK(not (std::isinf(a_) && std::isinf(b_)));
    CHECK(not (lambda > 0.0 && std::isinf(b_)));
    CHECK(not (lambda < 0.0 && std::isinf(a_)));
  }

  template <typename URBG>
  auto operator()(URBG& bitgen) -> double {
    auto u = absl::Uniform(absl::IntervalOpenOpen, bitgen, 0.0, 1.0);
    auto lambda_times_range = lambda_ * (b_ - a_);
    if (lambda_ == 0.0) {
      return bound(a_ + u * (b_ - a_));
    } else if (lambda_ > 0 && lambda_times_range > 100) {
      return bound(b_ + std::log(u) / lambda_);
    } else if (lambda_ < 0 && lambda_times_range < -100) {
      return bound(a_ + std::log(u) / lambda_);
    } else {
      return bound(a_ + std::log1p(u * (std::exp(lambda_times_range) - 1)) / lambda_);  // log1p(x) = log(1 + x)
    }
  }
  
 private:
  double lambda_;
  double a_;
  double b_;

  auto bound(double x) -> double { return std::ranges::clamp(x, a_, b_); }
};

// Keep resolution in the lower tail when an event is rarer than one
// 64-bit uniform bin. Only the all-zero bin needs another draw.
template <typename URBG>
inline auto lower_tail_uniform(URBG& bitgen) -> double {
  auto shift = 0;
  auto u = absl::Uniform(bitgen, 0.0, 1.0);
  while (u == 0 && shift > -1024) {
    shift -= 64;
    u = absl::Uniform(bitgen, 0.0, 1.0);
  }
  return std::max(std::ldexp(u, shift), std::numeric_limits<double>::denorm_min());
}

// k ~ Pois(lambda), with the restriction that k >= min_k, i.e.:
//
//         / c lambda^k / k!,      k >= min_k;
//  p(k) = |
//         \ 0,                    otherwise.
//
class K_truncated_poisson_distribution {
 private:
  double lambda_;
  int min_k_;

 public:
  K_truncated_poisson_distribution(double lambda, int min_k)
      : lambda_{lambda}, min_k_{min_k} {
    CHECK_GT(lambda, 0.0);
    CHECK_GE(min_k, 0);
  }

  template <typename URBG>
  auto operator()(URBG& bitgen) -> int {
    if (min_k_ <= lambda_) {
      while (true) {
        auto k = std::poisson_distribution<>{lambda_}(bitgen);
        if (k >= min_k_) { return k; }
      }
    }

    // Reach k with probability proportional to lambda^k/k! by continuing
    // from j with probability lambda/(j+1). Thin the stopping probability
    // to the same value at every k. No subtraction of small Poisson tails.
    auto stop = 1.0 - lambda_ / (min_k_ + 1.0);
    while (true) {
      auto k = min_k_;
      while (lower_tail_uniform(bitgen) < lambda_ / (k + 1.0)) { ++k; }
      if (k == min_k_ || absl::Uniform(bitgen, 0.0, 1.0) * (1.0 - lambda_ / (k + 1.0)) < stop) {
        return k;
      }
    }
  }
};

}  // namespace delphy

#endif // DELPHY_DISTRIBUTIONS_H_
