// safe_gamma_math.h

#ifndef DELPHY_SAFE_GAMMA_MATH_H_
#define DELPHY_SAFE_GAMMA_MATH_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>

#include "absl/log/check.h"
#include "absl/random/bit_gen_ref.h"
#include "absl/random/distributions.h"

#include <boost/math/policies/policy.hpp>
#include <boost/math/special_functions/gamma.hpp>

namespace delphy {

// On Emscripten/WASM, `long double` is declared as IEEE binary128 (128-bit, max
// exponent ~11356), but the underlying math functions (`expl`, `logl`, `powl`,
// etc.) are thin wrappers around the `double` versions, which overflow/underflow
// at ~710.  Boost's `gamma_q`/`gamma_q_inv` promote `double` arguments to
// `long double` by default, then rely on those math functions to handle the full
// range of the promoted type.  This causes intermediate calculations to overflow
// to `inf` or underflow to 0, resulting in `nan` (e.g., `inf * 0`).
//
// The `promote_double<false>` policy keeps the entire computation in `double`
// precision.  Boost's `double` code path uses `lanczos13m53` (53-bit precision) with
// overflow guards that handle all parameter ranges correctly, matching the actual
// capabilities of the math library on all platforms (x86-64, ARM64, WASM).
//
// This is a *loss of precision*, not correctness: the difference between
// `double` and `long double` results is < 1e-12 relative error.

namespace internal {

using gamma_policy = boost::math::policies::policy<
    boost::math::policies::promote_double<false>>;

}  // namespace internal

// Returns the regularized upper incomplete gamma function Q(a, x) = Γ(a, x) / Γ(a)
// with the `no-promote` policy to avoid Emscripten/WASM overflow issues.
// Q(a, x) = P(X > x) where X ~ Gamma(a, 1).
inline auto safe_gamma_q(double a, double x) -> double {
  auto result = boost::math::gamma_q(a, x, internal::gamma_policy{});
  CHECK(not std::isnan(result)) << "safe_gamma_q(" << a << ", " << x << ") returned nan";
  CHECK(not std::isinf(result)) << "safe_gamma_q(" << a << ", " << x << ") returned inf";
  return result;
}

// Returns the inverse regularized upper incomplete gamma function:
// x such that Q(a, x) = Q, with the `no-promote` policy.
// Note: gamma_q_inv(a, 0) = +inf is a valid boundary case.
// We handle Q=0 explicitly because Boost's gamma_q_inv throws an overflow error.
inline auto safe_gamma_q_inv(double a, double Q) -> double {
  CHECK_GE(Q, 0.0) << "safe_gamma_q_inv: Q must be >= 0, got " << Q;
  CHECK_LE(Q, 1.0) << "safe_gamma_q_inv: Q must be <= 1, got " << Q;

  // Handle Q=0 explicitly: gamma_q_inv(a, 0) = +inf.
  // Boost's gamma_q_inv throws on Q=0, so we short-circuit it.
  if (Q == 0.0) {
    return std::numeric_limits<double>::infinity();
  }

  double result;
  try {
    result = boost::math::gamma_q_inv(a, Q, internal::gamma_policy{});
  } catch (const std::exception& e) {
    std::cerr << "gamma_q_inv threw: " << e.what()
              << "\n  a=" << a << ", Q=" << Q << "\n";
    throw;
  }
  CHECK(not std::isnan(result)) << "safe_gamma_q_inv(" << a << ", " << Q << ") returned nan";
  CHECK(not std::isinf(result)) << "safe_gamma_q_inv(" << a << ", " << Q << ") returned inf";
  return result;
}

// Returns log(P(x_min < X < x_max)) where X ~ Gamma(shape=a, rate=1).
// This is log(Q(a, x_min) - Q(a, x_max)).
// Requires x_min < x_max (otherwise the result is -infinity or invalid).
//
// For x_max well below the bulk of the distribution, Q(a, x_min) and Q(a, x_max) are both
// close to 1 and their difference cancels catastrophically (even to exactly 0).  In that regime
// the difference is evaluated in log space from the lower-gamma series
//   P(a, x) = x^a e^{-x} / Gamma(a+1) * sum_{k>=0} x^k / ((a+1)...(a+k)),
// which converges for x < a + 1 and does not underflow for the integrals of interest.
namespace internal {

inline auto log_gamma_p_series(double a, double x) -> double {
  auto term = 1.0;
  auto sum = 1.0;
  for (auto k = 1; k < 10000; ++k) {
    term *= x / (a + k);
    sum += term;
    if (term < 1e-17 * sum) { break; }
  }
  return a * std::log(x) - x - std::lgamma(a + 1.0) + std::log(sum);
}

// log Q(a, x) for x > a + 1, from the continued fraction of Gamma(a, x) (modified Lentz), without underflow:
//   Gamma(a, x) = e^{-x} x^a / (x + 1 - a - 1 (1 - a) / (x + 3 - a - 2 (2 - a) / (x + 5 - a - ...)))
inline auto log_gamma_q_continued_fraction(double a, double x) -> double {
  CHECK_GT(x, a + 1.0) << "log_gamma_q_continued_fraction: needs x > a + 1, got a=" << a << ", x=" << x;
  constexpr auto tiny = 1e-300;
  auto b = x + 1.0 - a;
  auto c = 1.0 / tiny;
  auto d = 1.0 / b;
  auto h = d;
  for (auto i = 1; i < 10000; ++i) {
    auto an = -i * (i - a);
    b += 2.0;
    d = an * d + b;
    if (std::abs(d) < tiny) { d = tiny; }
    c = b + an / c;
    if (std::abs(c) < tiny) { c = tiny; }
    d = 1.0 / d;
    auto delta = d * c;
    h *= delta;
    if (std::abs(delta - 1.0) < 1e-16) { break; }
  }
  return -x + a * std::log(x) - std::lgamma(a) + std::log(h);
}

// Nodes and weights of the 10-point Gauss-Legendre rule, mapped from [-1, 1] to [0, 1].
inline constexpr auto k_gauss_legendre_nodes = std::array<double, 10>{
    0.01304673574141414,  0.067468316655507745, 0.1602952158504878,  0.2833023029353764,
    0.42556283050918439,  0.57443716949081561,  0.7166976970646236,  0.8397047841495122,
    0.93253168334449226,  0.98695326425858586};
inline constexpr auto k_gauss_legendre_weights = std::array<double, 10>{
    0.033335672154344069, 0.074725674575290297, 0.10954318125799102, 0.13463335965499818,
    0.14776211235737644,  0.14776211235737644,  0.13463335965499818, 0.10954318125799102,
    0.074725674575290297, 0.033335672154344069};

// log of the Gamma(a) mass on [x_min, x_max] from the log density g(x) = (a - 1) log x - x - lgamma(a), as
//   g(x_min) + log(int_{x_min}^{x_max} e^{g(x) - g(x_min)} dx),
// which never forms the difference of two nearly equal logs.  For x_min > a - 1, g decreases, so the integrand
// falls monotonically from 1 and the quadrature is well scaled.  The rule works in the offset u = x - x_min,
// which is exact for close bounds, and evaluates g(x) - g(x_min) as (a - 1) log1p(u / x_min) - u, which keeps
// its relative accuracy as u -> 0.
//
// Accuracy: the integrand is e^{-v(u)} with v increasing from 0 to D = g(x_min) - g(x_max), so the 10-point
// rule's error is governed by D alone.  Measured against a 100-digit reference it sits at the rounding floor of
// g itself for D <= 8 and only degrades past D ~ 10.  The caller below enters here only when
// log Q(a, x_min) - log Q(a, x_max) < 1, and D stays within 1.2 of that difference over a >= 0.001, so D <= 1.2
// here -- a factor of ~7 inside the accurate range.
inline auto log_gamma_integral_by_quadrature(double a, double x_min, double x_max) -> double {
  auto width = x_max - x_min;
  auto sum = 0.0;
  for (auto i = 0; i != std::ssize(k_gauss_legendre_nodes); ++i) {
    auto u = width * k_gauss_legendre_nodes[i];
    sum += k_gauss_legendre_weights[i] * std::exp((a - 1.0) * std::log1p(u / x_min) - u);
  }
  return (a - 1.0) * std::log(x_min) - x_min - std::lgamma(a) + std::log(width * sum);
}

}  // namespace internal

// Returns log(Q(a, x_min) - Q(a, x_max)) for x_min > a + 1 in log space, so that it stays finite where Q(a, x_min)
// underflows (where safe_log_gamma_integral returns -inf).
//
// Q(a, x_min) - Q(a, x_max) = Q(a, x_min) (1 - e^{-r}) with r = log Q(a, x_min) - log Q(a, x_max).  Each of those
// two logs is assembled from terms of magnitude up to max(x, a log x, lgamma(a)), so each carries an absolute
// error of a few eps times that magnitude: for a = 1123.4 and x = 2944.85 about 4e-12, which is 25 times one ulp
// of the log itself.  Close bounds leave r below that error, and the difference then has no correct digits: at
// x_max = nextafter(x_min) the true r is 2.8e-13, the two logs round to the same double, and the factor
// (1 - e^{-r}) comes out as zero, so the result is -inf for a mass whose log is -772.6.  Rounding the other way
// gives r < 0 and a nan.  No rearrangement of the difference recovers r, because r is already lost in the two
// rounded logs, so the difference is used only where no cancellation is left in it (r >= 1); below that the mass
// is integrated from the scaled density instead.  At r = 1 both expressions sit on the same rounding floor, so
// the two agree to a few ulps and the result is continuous across the switch.
inline auto log_gamma_integral_in_upper_tail(double a, double x_min, double x_max) -> double {
  CHECK_LT(x_min, x_max) << "log_gamma_integral_in_upper_tail: x_min must be < x_max, got "
                          << x_min << " >= " << x_max;
  auto log_q_hi = internal::log_gamma_q_continued_fraction(a, x_min);
  if (std::isinf(x_max)) { return log_q_hi; }
  auto log_q_lo = internal::log_gamma_q_continued_fraction(a, x_max);
  if (not (log_q_hi - log_q_lo >= 1.0)) {
    return internal::log_gamma_integral_by_quadrature(a, x_min, x_max);
  }
  return log_q_hi + std::log1p(-std::exp(log_q_lo - log_q_hi));
}

inline auto safe_log_gamma_integral(double a, double x_min, double x_max) -> double {
  CHECK_LT(x_min, x_max) << "safe_log_gamma_integral: x_min must be < x_max, got "
                          << x_min << " >= " << x_max;
  auto Q_hi = safe_gamma_q(a, x_min);
  auto Q_lo = safe_gamma_q(a, x_max);
  if (Q_hi - Q_lo < 1e-3 * Q_hi && x_max < a + 1.0) {
    auto log_p_hi = internal::log_gamma_p_series(a, x_max);
    if (x_min <= 0.0) { return log_p_hi; }
    auto log_p_lo = internal::log_gamma_p_series(a, x_min);
    return log_p_hi + std::log1p(-std::exp(log_p_lo - log_p_hi));
  }
  CHECK_GE(Q_hi, Q_lo) << "safe_log_gamma_integral: Q(a, x_min) >= Q(a, x_max) violated: "
                       << Q_hi << " < " << Q_lo;
  return std::log(Q_hi - Q_lo);
}

// Samples from Gamma(shape=alpha, rate=beta) truncated to [lo, hi].
// Uses inverse-CDF sampling via the upper incomplete gamma function.
//
// Algorithm:
//   Let Y ~ Gamma(alpha, 1) (unit-rate Gamma).
//   We want X = Y / beta in [lo, hi], i.e., Y in [beta*lo, beta*hi].
//   P(Y > y) = Q(alpha, y), so:
//     - The truncation interval for Y is [y_lo, y_hi] = [beta*lo, beta*hi]
//     - Q(y_lo) = P(Y > y_lo), Q(y_hi) = P(Y > y_hi)
//     - Since Q is decreasing, Q_hi := Q(y_lo) > Q_lo := Q(y_hi)
//     - Sample Q ~ Uniform(Q_lo, Q_hi)
//     - Then Y = Q^{-1}(alpha, Q) ~ Gamma(alpha, 1) truncated to [y_lo, y_hi]
//     - Return X = Y / beta
//
// We use `IntervalOpenClosed` for Q to avoid Q = Q_lo ≈ 0 (when hi is
// large or infinite), which would make `gamma_q_inv` return `inf`.  At
// the upper end, Q = Q_hi is safe since `gamma_q_inv(a, Q_hi)` returns
// y_lo, giving X = lo.
inline auto safe_sample_truncated_gamma(
    double alpha, double beta, double lo, double hi, absl::BitGenRef bitgen) -> double {
  CHECK_GT(alpha, 0.0) << "safe_sample_truncated_gamma: alpha must be > 0";
  CHECK_GT(beta, 0.0) << "safe_sample_truncated_gamma: beta must be > 0";
  CHECK_LT(lo, hi) << "safe_sample_truncated_gamma: lo must be < hi";

  // Transform to unit-rate Gamma(alpha, 1)
  auto y_lo = beta * lo;
  auto y_hi = beta * hi;

  // Q is decreasing, so Q_hi = Q(y_lo) > Q_lo = Q(y_hi)
  auto Q_hi = safe_gamma_q(alpha, y_lo);
  auto Q_lo = safe_gamma_q(alpha, y_hi);

  if (Q_hi - Q_lo < 1e-3 * Q_hi && y_hi < alpha + 1.0) {
    // Both Q values are close to 1, so inverting Q would lose all precision.  Invert the lower
    // incomplete gamma function in log space instead, by bisection.
    auto log_p_hi = internal::log_gamma_p_series(alpha, y_hi);
    auto log_p_lo = (y_lo > 0.0) ? internal::log_gamma_p_series(alpha, y_lo)
                                 : -std::numeric_limits<double>::infinity();
    auto u = absl::Uniform(absl::IntervalClosedClosed, bitgen, 0.0, 1.0);
    auto log_target = log_p_hi + std::log((1.0 - u) * std::exp(log_p_lo - log_p_hi) + u);
    auto a = y_lo;
    auto b = y_hi;
    for (auto i = 0; i < 200 && b - a > 1e-15 * b; ++i) {
      auto mid = 0.5 * (a + b);
      if (internal::log_gamma_p_series(alpha, mid) < log_target) { a = mid; } else { b = mid; }
    }
    return std::clamp(0.5 * (a + b) / beta, lo, hi);
  }

  if (not (Q_hi >= std::numeric_limits<double>::min()) && alpha >= 1.0 && y_lo > alpha + 1.0) {
    // Far in the upper tail Q(alpha, y_lo) underflows and cannot be inverted: once it is subnormal it has lost
    // most of its significant bits, and its inverse can fall short of y_lo by a relative 1e-4.  There the log density
    // g(y) = (alpha - 1) log y - y is concave and decreasing, so its tangent at y_lo bounds it from above: draw
    // y - y_lo from the exponential distribution of rate 1 - (alpha - 1) / y_lo truncated to [0, y_hi - y_lo] and
    // accept with probability exp(g(y) - g(y_lo) - g'(y_lo) (y - y_lo)).
    auto rate = 1.0 - (alpha - 1.0) / y_lo;
    auto width = y_hi - y_lo;
    auto mass = -std::expm1(-rate * width);  // 1 when y_hi is infinite
    while (true) {
      auto u = absl::Uniform(absl::IntervalOpenOpen, bitgen, 0.0, 1.0);
      auto y = y_lo - std::log1p(-u * mass) / rate;
      auto log_accept = (alpha - 1.0) * (std::log(y / y_lo) - (y - y_lo) / y_lo);
      auto v = absl::Uniform(absl::IntervalOpenOpen, bitgen, 0.0, 1.0);
      if (std::log(v) < log_accept) { return std::clamp(y / beta, lo, hi); }
    }
  }

  CHECK_LT(Q_lo, Q_hi) << "safe_sample_truncated_gamma: Q range is degenerate: "
                       << "Q_lo=" << Q_lo << " >= Q_hi=" << Q_hi;

  // Sample Q uniformly in (Q_lo, Q_hi]
  auto rand_Q = absl::Uniform(absl::IntervalOpenClosed, bitgen, Q_lo, Q_hi);

  // Invert: Y = Q^{-1}(alpha, rand_Q) ~ Gamma(alpha, 1) in [y_lo, y_hi]
  auto y = 0.0;
  constexpr auto k_lower_band = 1e-6;
  if (1.0 - rand_Q < k_lower_band) {
    // Within rounding of Q = 1 the inverse loses all precision and can land well below y_lo.  The draw fell in
    // the band Q in (1 - k_lower_band, Q_hi], i.e. P = 1 - Q in [P(y_lo), k_lower_band), so redraw it uniformly
    // there in P, which keeps its relative precision, and invert P instead.  Draws outside the band are unchanged.
    auto P_lo = boost::math::gamma_p(alpha, y_lo, internal::gamma_policy{});
    auto P_hi = std::min(k_lower_band, boost::math::gamma_p(alpha, y_hi, internal::gamma_policy{}));
    auto rand_P = absl::Uniform(absl::IntervalOpenClosed, bitgen, P_lo, std::max(P_hi, P_lo));
    y = (rand_P > 0.0) ? boost::math::gamma_p_inv(alpha, rand_P, internal::gamma_policy{}) : y_lo;
  } else {
    y = safe_gamma_q_inv(alpha, rand_Q);
  }

  // Transform back to Gamma(alpha, beta)
  auto x = y / beta;
  CHECK_GE(x, lo - 1e-6) << "safe_sample_truncated_gamma: sample x " << x << " < lo " << lo << std::setprecision(17)
                         << " (alpha=" << alpha << ", beta=" << beta << ", hi=" << hi << ", Q_lo=" << Q_lo
                         << ", Q_hi=" << Q_hi << ", rand_Q=" << rand_Q << ", y=" << y << ")";
  CHECK_LE(x, hi + 1e-6) << "safe_sample_truncated_gamma: sample x " << x << " > hi " << hi << std::setprecision(17)
                         << " (alpha=" << alpha << ", beta=" << beta << ", lo=" << lo << ", Q_lo=" << Q_lo
                         << ", Q_hi=" << Q_hi << ", rand_Q=" << rand_Q << ", y=" << y << ")";
  x = std::clamp(x, lo, hi);
  return x;
}

// The truncated power law p(x) = alpha x^{alpha - 1} / (hi^alpha - lo^alpha) on [lo, hi], which is the
// limit of a Gamma(alpha, beta) truncated to that interval as beta hi -> 0.  Both functions below are
// written in terms of
//
//   w = (lo / hi)^alpha,
//
// and they never form lo^alpha or hi^alpha on their own: those two powers overflow to infinity for
// perfectly ordinary arguments -- lo = 1e4, hi = 1e6 and alpha = 81 puts both of them past 1e308 -- and
// the inverse CDF then evaluates infinity - infinity and samples a nan.  The ratio stays representable
// wherever the distribution itself makes sense, because 0 <= w <= 1.
//
// `one_minus_power_ratio` returns 1 - w, computed so that it keeps its relative accuracy when the
// interval is narrow and w is within rounding of one: there log(1 - w) is what both functions need, and
// forming w first would round it to zero and send the density to infinity.  It returns exactly 1 when w
// underflows (the deep-tail case, including lo = 0) and exactly 0 for a zero-width interval.
inline auto one_minus_power_ratio(double lo, double hi, double alpha) -> double {
  CHECK_GE(lo, 0.0) << "one_minus_power_ratio: lo must be >= 0, got " << lo;
  CHECK_LE(lo, hi) << "one_minus_power_ratio: lo must be <= hi, got " << lo << " > " << hi;
  CHECK_GT(alpha, 0.0) << "one_minus_power_ratio: alpha must be > 0, got " << alpha;
  if (lo <= 0.0) { return 1.0; }
  if (lo == hi) { return 0.0; }
  // log(lo / hi) as log1p((lo - hi) / hi), which keeps its relative accuracy as lo -> hi
  return -std::expm1(alpha * std::log1p((lo - hi) / hi));
}

// Draws from that power law given `u` uniform on (0, 1), by the inverse CDF
//   x = (lo^alpha + u (hi^alpha - lo^alpha))^{1/alpha} = hi (u + (1 - u) w)^{1/alpha},
// with the second factor evaluated as 1 - (1 - u)(1 - w) so that a narrow interval keeps its precision.
// Where w has underflowed, (1 - u) (1 - w) would lose a small u against one, so u^{1/alpha} is used
// directly.  The result is in [lo, hi] for every u in (0, 1), and is exactly hi for a zero-width interval.
inline auto sample_truncated_power_law(double lo, double hi, double alpha, double u) -> double {
  CHECK_GT(u, 0.0) << "sample_truncated_power_law: u must be in (0, 1), got " << u;
  CHECK_LE(u, 1.0) << "sample_truncated_power_law: u must be in (0, 1], got " << u;
  auto one_minus_w = one_minus_power_ratio(lo, hi, alpha);
  auto log_factor = (one_minus_w >= 1.0) ? std::log(u) : std::log1p(-(1.0 - u) * one_minus_w);
  return std::clamp(hi * std::exp(log_factor / alpha), lo, hi);
}

// log p(x) of that same power law, so that the proposal density and the draw above agree by construction.
// Both the forward and the reverse proposal density go through here.  A zero-width interval has no density:
// there 1 - w is zero and the result is +infinity, as the degenerate limit requires.
inline auto log_truncated_power_law_density(double lo, double hi, double alpha, double x) -> double {
  return std::log(alpha)
      + (alpha - 1.0) * std::log(x)
      + -alpha * std::log(hi)
      + -std::log(one_minus_power_ratio(lo, hi, alpha));
}

}  // namespace delphy

#endif  // DELPHY_SAFE_GAMMA_MATH_H_
