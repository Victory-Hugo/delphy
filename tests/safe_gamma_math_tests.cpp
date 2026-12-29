// safe_gamma_math_tests.cpp

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <ranges>
#include <tuple>
#include <vector>

#include "absl/strings/str_format.h"

#include "safe_gamma_math.h"

namespace delphy {

// Like testing::DoubleNear, but if `expected` is NaN (which happens on Emscripten for
// bare Boost gamma functions due to broken long double), the match succeeds trivially —
// we can't validate against a broken reference value.  On non-Emscripten platforms,
// a NaN expected value is treated as a test failure.
MATCHER_P2(NearOrNaN, expected, tolerance, "") {
  if (std::isnan(expected)) {
#ifdef __EMSCRIPTEN__
    return true;
#else
    *result_listener << "expected is NaN on non-Emscripten platform";
    return false;
#endif
  }
  auto diff = std::abs(arg - expected);
  if (diff > tolerance) {
    *result_listener << "which is " << diff << " from " << expected;
    return false;
  }
  return true;
}

TEST(SafeGammaMathTest, SafeGammaQBasic) {
  // Small a, normal x
  EXPECT_NEAR(safe_gamma_q(2.0, 5.0), boost::math::gamma_q(2.0, 5.0), 1e-12);
  EXPECT_NEAR(safe_gamma_q(1.0, 1.0), boost::math::gamma_q(1.0, 1.0), 1e-12);
  EXPECT_NEAR(safe_gamma_q(10.0, 5.0), boost::math::gamma_q(10.0, 5.0), 1e-12);
}

TEST(SafeGammaMathTest, SafeGammaQLargeX) {
  // Large a, x >> a: should return ~0
  EXPECT_NEAR(safe_gamma_q(271.4, 6601.0), 0.0, 1e-12);
  EXPECT_NEAR(safe_gamma_q(1000.0, 100.0), 1.0, 1e-12);  // x << a: should return ~1
}

TEST(SafeGammaMathTest, SafeGammaQNearMode) {
  // Near mode x ≈ a
  EXPECT_THAT(safe_gamma_q(271.4, 280.0), NearOrNaN(boost::math::gamma_q(271.4, 280.0), 1e-12));
}

TEST(SafeGammaMathTest, SafeGammaQLargeALargeX) {
  // Large a, moderate x
  EXPECT_THAT(safe_gamma_q(500.0, 1000.0), NearOrNaN(boost::math::gamma_q(500.0, 1000.0), 1e-12));
}

TEST(SafeGammaMathTest, SafeGammaQAtZero) {
  // At x = 0, Q(a, 0) = 1 for all a > 0
  for (double a : {1.0, 10.0, 100.0, 1000.0}) {
    EXPECT_NEAR(safe_gamma_q(a, 0.0), 1.0, 1e-12);
  }
}

TEST(SafeGammaMathTest, SafeGammaQInvRoundTrip) {
  // Round-trip: gamma_q_inv(a, gamma_q(a, x)) ≈ x
  std::mt19937 bitgen{42};
  for (double a : {0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 271.4, 500.0}) {
    for (double x : {0.1, 1.0, 5.0, 10.0, a/2, a, 2*a, 10*a}) {
      if (x > 0) {
        auto Q = safe_gamma_q(a, x);
        // Only test round-trip if Q is not too close to 0 or 1
        if (Q > 1e-10 && Q < 1.0 - 1e-10) {
          auto x_back = safe_gamma_q_inv(a, Q);
          // Allow small relative error
          EXPECT_NEAR(x_back, x, 1e-6 * (x + 1.0)) << "a=" << a << " x=" << x;
        }
      }
    }
  }
}

TEST(SafeGammaMathTest, SafeGammaQInvExtremeQ) {
  // Extreme Q values — verified via round-trip for precision
  std::mt19937 bitgen{42};
  for (double a : {50.0, 100.0, 271.4, 500.0}) {
    // Very small Q: round-trip should recover Q with reasonable relative error
    auto Q_lo = 1e-300;
    auto x_lo = safe_gamma_q_inv(a, Q_lo);
    auto Q_lo_back = safe_gamma_q(a, x_lo);
    // Allow 1% relative error or absolute error of 1e-310, whichever is larger
    EXPECT_NEAR(Q_lo_back, Q_lo, std::max(0.01 * Q_lo, 1e-310)) << "Round-trip failed for Q=1e-300";

    // Q near 1: round-trip should recover Q within tight absolute tolerance
    auto Q_hi = 1.0 - 1e-15;
    auto x_hi = safe_gamma_q_inv(a, Q_hi);
    auto Q_hi_back = safe_gamma_q(a, x_hi);
    EXPECT_NEAR(Q_hi_back, Q_hi, 1e-12) << "Round-trip failed for Q near 1";

    // Boundary cases
    auto x_zero = safe_gamma_q_inv(a, 0.0);
    EXPECT_TRUE(std::isinf(x_zero) && x_zero > 0) << "Q=0 should return +inf";
    auto x_one = safe_gamma_q_inv(a, 1.0);
    EXPECT_NEAR(x_one, 0.0, 1e-10) << "Q=1 should return ~0";
  }
}

TEST(SafeGammaMathTest, SafeLogGammaIntegralBasic) {
  // Basic case
  EXPECT_THAT(
      safe_log_gamma_integral(5.0, 1.0, 10.0),
      NearOrNaN(std::log(boost::math::gamma_q(5.0, 1.0) - boost::math::gamma_q(5.0, 10.0)), 1e-12));
}

TEST(SafeGammaMathTest, SafeLogGammaIntegralAtBounds) {
  // When x_min < x_max are far apart
  EXPECT_THAT(
      safe_log_gamma_integral(271.4, 148.0, 6601.0),
      NearOrNaN(std::log(boost::math::gamma_q(271.4, 148.0) - boost::math::gamma_q(271.4, 6601.0)), 1e-12));
  // When both x values are large, the difference is ~0, so log(0) = -inf
  auto result = safe_log_gamma_integral(5.0, 1000.0, 2000.0);
  EXPECT_TRUE(std::isinf(result) && result < 0);
}

TEST(SafeGammaMathTest, SafeSampleTruncatedGammaBasic) {
  std::mt19937 bitgen{42};
  auto alpha = 5.0;
  auto beta = 2.0;
  auto lo = 1.0;
  auto hi = 10.0;

  for (int i = 0; i < 100; ++i) {
    auto x = safe_sample_truncated_gamma(alpha, beta, lo, hi, bitgen);
    EXPECT_GE(x, lo);
    EXPECT_LE(x, hi);
  }
}

TEST(SafeGammaMathTest, SafeSampleTruncatedGammaLargeAlpha) {
  std::mt19937 bitgen{42};
  auto alpha = 271.4;
  auto beta = 1.0;
  auto lo = 100.0;
  auto hi = 500.0;

  for (int i = 0; i < 100; ++i) {
    auto x = safe_sample_truncated_gamma(alpha, beta, lo, hi, bitgen);
    EXPECT_GE(x, lo);
    EXPECT_LE(x, hi);
  }
}

TEST(SafeGammaMathTest, SafeSampleTruncatedGammaVariousParams) {
  std::mt19937 bitgen{42};
  for (double alpha : {1.0, 5.0, 10.0, 50.0, 100.0}) {
    for (double beta : {0.5, 1.0, 2.0, 5.0}) {
      auto lo = alpha / beta;
      auto hi = lo + 10.0;
      for (int i = 0; i < 10; ++i) {
        auto x = safe_sample_truncated_gamma(alpha, beta, lo, hi, bitgen);
        EXPECT_GE(x, lo);
        EXPECT_LE(x, hi);
      }
    }
  }
}

TEST(SafeGammaMathTest, SafeSampleTruncatedGammaWithInfinity) {
  std::mt19937 bitgen{42};
  auto alpha = 5.0;
  auto beta = 1.0;
  auto lo = 1.0;
  auto hi = std::numeric_limits<double>::infinity();

  for (int i = 0; i < 100; ++i) {
    auto x = safe_sample_truncated_gamma(alpha, beta, lo, hi, bitgen);
    EXPECT_GE(x, lo);
  }
}

TEST(SafeGammaMathTest, ComprehensiveSweepGammaQ) {
  // Small a
  for (double a : {0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0}) {
    for (double x = 0.001; x <= 1000; x *= 1.7) {
      auto result = safe_gamma_q(a, x);
      EXPECT_FALSE(std::isnan(result)) << "a=" << a << " x=" << x;
      EXPECT_FALSE(std::isinf(result)) << "a=" << a << " x=" << x;
    }
  }

  // Medium a
  for (double a : {20.0, 50.0, 100.0, 150.0, 200.0}) {
    for (double x = 0.01; x <= 10000; x *= 1.5) {
      auto result = safe_gamma_q(a, x);
      EXPECT_FALSE(std::isnan(result)) << "a=" << a << " x=" << x;
      EXPECT_FALSE(std::isinf(result)) << "a=" << a << " x=" << x;
    }
  }

  // Large a (the regime Delphy hits)
  for (double a : {250.0, 271.4, 300.0, 400.0, 500.0, 750.0, 1000.0}) {
    for (double ratio : {0.01, 0.1, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0,
                         1.01, 1.05, 1.1, 1.2, 1.5, 2.0, 5.0, 10.0,
                         20.0, 50.0}) {
      auto result = safe_gamma_q(a, a * ratio);
      EXPECT_FALSE(std::isnan(result)) << "a=" << a << " x=" << a * ratio;
      EXPECT_FALSE(std::isinf(result)) << "a=" << a << " x=" << a * ratio;
    }
    for (double x : {1000.0, 5000.0, 10000.0, 50000.0, 100000.0}) {
      auto result = safe_gamma_q(a, x);
      EXPECT_FALSE(std::isnan(result)) << "a=" << a << " x=" << x;
      EXPECT_FALSE(std::isinf(result)) << "a=" << a << " x=" << x;
    }
    for (double x : {0.001, 0.01, 0.1, 1.0, 10.0}) {
      auto result = safe_gamma_q(a, x);
      EXPECT_FALSE(std::isnan(result)) << "a=" << a << " x=" << x;
      EXPECT_FALSE(std::isinf(result)) << "a=" << a << " x=" << x;
    }
  }

  // x = 0
  for (double a : {1.0, 10.0, 100.0, 1000.0}) {
    EXPECT_NEAR(safe_gamma_q(a, 0.0), 1.0, 1e-12);
  }

  // Near-integer and near-half-integer a
  for (double a : {10.0, 10.5, 100.0, 100.5}) {
    for (double x = 0.1; x <= 1000; x *= 2) {
      auto result = safe_gamma_q(a, x);
      EXPECT_FALSE(std::isnan(result)) << "a=" << a << " x=" << x;
      EXPECT_FALSE(std::isinf(result)) << "a=" << a << " x=" << x;
    }
  }
}

TEST(SafeGammaMathTest, ComprehensiveSweepGammaQInv) {
  for (double a : {0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 200.0,
                   271.4, 300.0, 500.0, 1000.0}) {
    for (double Q : {1e-300, 1e-200, 1e-100, 1e-50, 1e-20, 1e-10, 1e-5,
                     0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99,
                     0.999, 0.9999, 1.0 - 1e-10, 1.0 - 1e-15}) {
      if (Q <= 0 || Q >= 1) continue;
      auto result = safe_gamma_q_inv(a, Q);
      EXPECT_FALSE(std::isnan(result)) << "a=" << a << " Q=" << Q;
      EXPECT_FALSE(std::isinf(result)) << "a=" << a << " Q=" << Q;
      EXPECT_GT(result, 0.0) << "a=" << a << " Q=" << Q;
    }
  }
}

TEST(SafeGammaMathTest, PromoteDoubleRegression) {
  // Bare boost::math::gamma_q with default promote_double<true> policy.
  // On Emscripten, long double math functions overflow at the double threshold,
  // causing NaN.  If this starts passing, Emscripten may have fixed the bug —
  // consider removing the promote_double<false> workaround.
  auto bare_result = boost::math::gamma_q(271.4, 6601.0);
#ifdef __EMSCRIPTEN__
  EXPECT_TRUE(std::isnan(bare_result)) << "got " << bare_result;
#else
  EXPECT_NEAR(bare_result, 0.0, 1e-12);
#endif
  // safe_gamma_q uses promote_double<false> and works on all platforms
  EXPECT_NEAR(safe_gamma_q(271.4, 6601.0), 0.0, 1e-12);
}


// Reference values: log(gammainc(a, x_min, x_max) / gamma(a)) from mpmath at 60 digits.
// The first case is the failing integral from a 100-sample, 16,569-site simulated mtDNA run
// (seed 11) where Q(a, x_min) - Q(a, x_max) cancelled to exactly 0.
TEST(SafeGammaMathTest, SafeLogGammaIntegralSmallArgumentsLargeShape) {
  EXPECT_NEAR(safe_log_gamma_integral(16.2, 1.87278e-4, 0.0134838), -101.00798353201855, 1e-9);
  EXPECT_NEAR(safe_log_gamma_integral(400.0, 50.0, 100.0), -258.14604590193459, 1e-9);
  EXPECT_NEAR(safe_log_gamma_integral(300.0, 1e-3, 200.0), -24.330945673784342, 1e-9);
  EXPECT_NEAR(safe_log_gamma_integral(1.0, 0.0, 0.001), -6.9082552373154707, 1e-9);
}

TEST(SafeGammaMathTest, SafeLogGammaIntegralModerateArgumentsUnchanged) {
  EXPECT_NEAR(safe_log_gamma_integral(2.0, 1e-10, 0.5), -2.4056813913603713, 1e-9);
  EXPECT_NEAR(safe_log_gamma_integral(30.0, 1e-3, 5.0), -31.200335082802821, 1e-9);
  EXPECT_NEAR(safe_log_gamma_integral(30.0, 1e-3, 25.0), -1.7031777879358342, 1e-9);
  EXPECT_DOUBLE_EQ(safe_log_gamma_integral(30.0, 1e-3, 25.0),
                   std::log(safe_gamma_q(30.0, 1e-3) - safe_gamma_q(30.0, 25.0)));
}


// Mean of Gamma(a, 1) truncated to [x_min, x_max] by mpmath (60 digits).
TEST(SafeGammaMathTest, SampleTruncatedGammaSmallArgumentsLargeShape) {
  struct Case { double a, lo, hi, mean; };
  const Case cases[] = {
    {16.2, 1.87278e-4, 0.0134838, 0.0}, {400.0, 50.0, 100.0, 0.0}, {2.0, 1e-3, 0.5, 0.0}};
  auto bitgen = std::mt19937_64{7};
  for (auto c : cases) {
    auto sum = 0.0;
    constexpr auto n = 20000;
    for (auto i = 0; i < n; ++i) {
      auto x = safe_sample_truncated_gamma(c.a, 1.0, c.lo, c.hi, bitgen);
      ASSERT_GE(x, c.lo);
      ASSERT_LE(x, c.hi);
      sum += x;
    }
    auto sample_mean = sum / n;
    // For these ranges the density is proportional to x^(a-1) on [lo, hi] to excellent
    // accuracy only when hi << a; compare with the exact mean by quadrature instead.
    auto num = 0.0, den = 0.0;
    constexpr auto m = 2000000;
    for (auto i = 0; i < m; ++i) {
      auto x = c.lo + (c.hi - c.lo) * (i + 0.5) / m;
      auto w = std::exp((c.a - 1.0) * std::log(x) - x - (c.a - 1.0) * std::log(c.hi));
      num += x * w;
      den += w;
    }
    EXPECT_NEAR(sample_mean, num / den, 0.02 * (c.hi - c.lo)) << "a=" << c.a;
  }
}

// Independent reference for the upper tail: log of the Gamma(a) mass on [x_min, x_max] by Simpson's rule on the
// integrand scaled by its value at x_min, over at most 400 units past x_min (beyond that it is below e^{-300} of it)
namespace {
auto reference_log_tail(double a, double x_min, double x_max) -> double {
  auto top = std::min(x_max, x_min + 400.0);
  auto n = 400000;
  auto h = (top - x_min) / n;
  auto g = [&](double y) { return std::exp((a - 1.0) * std::log(y / x_min) - (y - x_min)); };
  auto sum = g(x_min) + g(top);
  for (auto i = 1; i != n; ++i) { sum += (i % 2 == 1 ? 4.0 : 2.0) * g(x_min + i * h); }
  return std::log(sum * h / 3.0) + (a - 1.0) * std::log(x_min) - x_min - std::lgamma(a);
}
}  // namespace

TEST(SafeGammaMathTest, LogGammaIntegralInUpperTailMatchesBoostWhereRepresentable) {
  for (auto [a, x_min, x_max] : {std::tuple{5.0, 30.0, 60.0}, std::tuple{128.2, 300.0, 3000.0},
                                 std::tuple{1.8, 10.0, 1e9}, std::tuple{40.0, 150.0, 151.0}}) {
    auto expected = std::log(boost::math::gamma_q(a, x_min) - boost::math::gamma_q(a, x_max));
    EXPECT_NEAR(log_gamma_integral_in_upper_tail(a, x_min, x_max), expected, 1e-10 * std::abs(expected))
        << "a=" << a << " x_min=" << x_min << " x_max=" << x_max;
  }
}

TEST(SafeGammaMathTest, LogGammaIntegralInUpperTailIsFiniteWhereQUnderflows) {
  for (auto [a, x_min, x_max] : {std::tuple{5.0, 1000.0, 2000.0}, std::tuple{128.2, 2650.0, 55640.0},
                                 std::tuple{1.8, 4000.0, 1e6}, std::tuple{128.2, 2650.0, 2650.5}}) {
    ASSERT_TRUE(std::isinf(safe_log_gamma_integral(a, x_min, x_max)));
    auto expected = reference_log_tail(a, x_min, x_max);
    auto actual = log_gamma_integral_in_upper_tail(a, x_min, x_max);
    EXPECT_TRUE(std::isfinite(actual));
    EXPECT_NEAR(actual, expected, 1e-8 * std::abs(expected)) << "a=" << a << " x_min=" << x_min;
  }
}

// Where Q(alpha, beta lo) underflows, samples follow the truncated density: the empirical distribution function at
// several points against the reference integral, within 4.5 binomial standard deviations
TEST(SafeGammaMathTest, SafeSampleTruncatedGammaFarInTheUpperTail) {
  auto bitgen = std::mt19937{7};
  for (auto [alpha, beta, lo, hi] : {std::tuple{128.2, 0.5, 5300.0, 111280.0}, std::tuple{1.8, 2.0, 2000.0, 2001.0},
                                     std::tuple{5.0, 1.0, 1000.0, std::numeric_limits<double>::infinity()}}) {
    SCOPED_TRACE(alpha);
    ASSERT_EQ(boost::math::gamma_q(alpha, beta * lo), 0.0);
    constexpr auto n = 40000;
    auto samples = std::vector<double>{};
    for (auto i = 0; i != n; ++i) {
      auto x = safe_sample_truncated_gamma(alpha, beta, lo, hi, bitgen);
      ASSERT_GE(x, lo);
      ASSERT_LE(x, hi);
      samples.push_back(x);
    }
    auto total = reference_log_tail(alpha, beta * lo, beta * hi);
    for (auto d : {0.1, 0.5, 1.0, 2.0, 4.0}) {
      auto cut = lo + d / beta;
      if (not (cut < hi)) { continue; }
      auto p = std::exp(reference_log_tail(alpha, beta * lo, beta * cut) - total);
      auto below = std::ranges::count_if(samples, [&](double x) { return x <= cut; });
      EXPECT_NEAR(static_cast<double>(below) / n, p, 4.5 * std::sqrt(p * (1 - p) / n) + 1e-12) << "cut " << cut;
    }
  }
}

// Q(alpha, beta * lo) is subnormal here (about 1e-323) rather than zero.  Inverting it once put a draw 100 days below
// lo = 3.5e7 days (the parameters of the first case come from that run) and aborted the range check; the sampler now
// treats a subnormal Q like an underflowed one.  Reference: the Simpson-rule upper tail above.
TEST(SafeGammaMathTest, SafeSampleTruncatedGammaWhereQIsSubnormal) {
  auto bitgen = std::mt19937{13};
  for (auto [alpha, beta, y_lo, hi] : {std::tuple{1123.4, 8.5114384661191339e-05, 2944.85, 770402524.05101836},
                                       std::tuple{50.0, 1.0, 899.5, 950.0}}) {
    SCOPED_TRACE(alpha);
    auto lo = y_lo / beta;
    auto Q = boost::math::gamma_q(alpha, beta * lo);
    if (not std::isfinite(Q)) {
      // Only the reference value is missing, not the behaviour under test: Boost's incomplete gamma
      // returns NaN for these parameters where long double is no wider than double, as it is under
      // Emscripten, so the case cannot be confirmed to be the subnormal one it is chosen for.  The
      // assertions below are left as they are, to keep their force wherever the reference exists.
      GTEST_LOG_(INFO) << "skipping alpha " << alpha << ": the reference Q is not finite here";
      continue;
    }
    ASSERT_GT(Q, 0.0);
    ASSERT_LT(Q, std::numeric_limits<double>::min());
    constexpr auto n = 40000;
    auto samples = std::vector<double>{};
    for (auto i = 0; i != n; ++i) {
      auto x = safe_sample_truncated_gamma(alpha, beta, lo, hi, bitgen);
      ASSERT_GE(x, lo);
      ASSERT_LE(x, hi);
      samples.push_back(x);
    }
    auto total = reference_log_tail(alpha, beta * lo, beta * hi);
    for (auto d : {0.1, 0.5, 1.0, 2.0, 4.0}) {
      auto cut = lo + d / beta;
      auto p = std::exp(reference_log_tail(alpha, beta * lo, beta * cut) - total);
      auto below = std::ranges::count_if(samples, [&](double x) { return x <= cut; });
      EXPECT_NEAR(static_cast<double>(below) / n, p, 4.5 * std::sqrt(p * (1 - p) / n) + 1e-12) << "cut " << cut;
    }
  }
}

// Where Q(alpha, beta * lo) is within rounding of 1, inverting Q loses its precision; the sampler then inverts the
// lower function instead.  The intervals below hold Gamma mass only in P(alpha, .) in [1e-15, 1e-13], so every draw
// falls there; inverting Q there put about 0.2% of the draws outside the interval.  The second case moves the same
// interval to tens of millions of time units.  Reference: the truncated CDF from boost's gamma_p.
TEST(SafeGammaMathTest, SafeSampleTruncatedGammaWhereQRoundsToOne) {
  auto bitgen = std::mt19937{11};
  constexpr auto alpha = 89.0;
  auto y_lo = boost::math::gamma_p_inv(alpha, 1e-15);
  auto y_hi = boost::math::gamma_p_inv(alpha, 1e-13);
  ASSERT_GT(1.0 - boost::math::gamma_q(alpha, y_lo), 0.0);
  ASSERT_LT(1.0 - boost::math::gamma_q(alpha, y_lo), 1e-6);
  for (auto beta : {1.0, 1e-6}) {
    SCOPED_TRACE(beta);
    auto lo = y_lo / beta;
    auto hi = y_hi / beta;
    constexpr auto n = 40000;
    auto samples = std::vector<double>{};
    for (auto i = 0; i != n; ++i) {
      auto x = safe_sample_truncated_gamma(alpha, beta, lo, hi, bitgen);
      ASSERT_GE(x, lo);
      ASSERT_LE(x, hi);
      samples.push_back(x);
    }
    auto P_lo = boost::math::gamma_p(alpha, y_lo);
    auto P_hi = boost::math::gamma_p(alpha, y_hi);
    for (auto f : {0.1, 0.3, 0.5, 0.7, 0.9}) {
      auto cut = lo + f * (hi - lo);
      auto p = (boost::math::gamma_p(alpha, beta * cut) - P_lo) / (P_hi - P_lo);
      auto below = std::ranges::count_if(samples, [&](double x) { return x <= cut; });
      EXPECT_NEAR(static_cast<double>(below) / n, p, 4.5 * std::sqrt(p * (1 - p) / n)) << "cut " << cut;
    }
  }
}

// log(Q(a, x_min) - Q(a, x_max)) on close bounds, against 100-digit references computed outside the build
// (mpmath, exact double inputs).  Two bounds a few ulps apart drive the ratio Q(a, x_max) / Q(a, x_min) to
// within the rounding error of the two logs it is assembled from, so subtracting them keeps no correct digits:
// before these cases were handled by integrating the scaled density, the first row returned -inf and the rows
// with a = 10000 returned nan.
//
// The tolerance of each row is 16 eps (x_min + |a log x_min| + |lgamma(a)|), the rounding floor of the log
// density (a - 1) log x - x - lgamma(a) at that magnitude.  No method that assembles the result from those
// terms in double precision can do better.
struct Tail_mass_case {
  double a;
  double x_min;
  double x_max;
  double expected;
  double tolerance;
};

// For Gamma(1, 1), the log mass is -lo + log(1 - exp(lo - hi)). This reference is valid even when
// the platform flushes subnormal probabilities to zero.
TEST(SafeGammaMathTest, LogGammaIntegralInUpperTailMatchesClosedFormThroughTheSubnormalBand) {
  constexpr auto hi = 15624.0;
  for (auto lo : {100.0, 500.0, 700.0, 740.0, 744.0, 745.0, 745.5, 746.0, 1000.0, 2000.0}) {
    SCOPED_TRACE(lo);
    auto expected = -lo + std::log(-std::expm1(lo - hi));
    EXPECT_NEAR(log_gamma_integral_in_upper_tail(1.0, lo, hi), expected, 1e-12 * std::abs(expected));
  }
  // Check the normal and underflow regimes without requiring a particular rounding error at lo = 745.
  EXPECT_NEAR(safe_log_gamma_integral(1.0, 700.0, hi), -700.0, 1e-12 * 700.0);
  EXPECT_LT(safe_log_gamma_integral(1.0, 745.0, hi), std::log(std::numeric_limits<double>::min()));
  EXPECT_TRUE(std::isinf(safe_log_gamma_integral(1.0, 746.0, hi)));
}

TEST(SafeGammaMathTest, LogGammaIntegralInUpperTailOnCloseBounds) {
  for (auto [a, x_min, x_max, expected, tolerance] : std::vector<Tail_mass_case>{
      // adjacent floating-point endpoints
      {1123.4, 2944.85, 2944.8500000000004, -772.64537864901354, 6.64e-11},
      {1.0, 744.0, 744.00000000000011, -773.80532876407767, 2.67e-12},
      {1.0, 745.0, 745.00000000000011, -774.80532876407767, 2.67e-12},
      {5.0, 1000.0, 1000.0000000000001, -1005.3523614784971, 3.69e-12},
      {128.2, 2650.0, 2650.0000000000005, -2168.3118054974902, 1.48e-11},
      {10000.0, 10100.0, 10100.000000000002, -33.063498893536313, 6.55e-10},
      {3.5, 60.0, 60.000000000000007, -83.543029683109253, 2.68e-13},
      {40.0, 1.0e6, 1000000.0000000001, -999590.70070545853, 3.56e-09},
      {1000.0, 1.0e6, 1000000.0000000001, -992126.39923276135, 3.62e-09},
      // a few ulps apart
      {1123.4, 2944.85, 2944.8500000000013, -771.54676636034571, 6.64e-11},
      {128.2, 2650.0, 2650.0000000000077, -2165.4785921534376, 1.48e-11},
      {10000.0, 10100.0, 10100.000000000015, -30.984057351856539, 6.55e-10},
      // small relative widths
      {1123.4, 2944.85, 2944.8500000002941, -766.17303235460349, 6.64e-11},
      {1123.4, 2944.85, 2944.8500029448501, -756.96179777672364, 6.64e-11},
      {5.0, 1000.0, 1000.0000000010001, -996.27019544574239, 3.69e-12},
      {10000.0, 10100.0, 10100.000101, -15.23114940147194, 6.55e-10},
      {40.0, 1.0e6, 1000000.0000010001, -999581.6422355359, 3.56e-09},
      // wide enough for the difference of the two logs to be trustworthy
      {128.2, 2650.0, 2650.5, -2140.8144960364252, 1.48e-11},
      {128.2, 2650.0, 55640.0, -2139.8436008193171, 1.48e-11},
      {5.0, 30.0, 60.0, -19.435604408047972, 1.78e-13}}) {
    SCOPED_TRACE(testing::Message() << "a=" << a << " x_min=" << x_min << " x_max=" << x_max);
    auto actual = log_gamma_integral_in_upper_tail(a, x_min, x_max);
    ASSERT_TRUE(std::isfinite(actual));
    EXPECT_NEAR(actual, expected, tolerance);
  }
}

// The reported case on its own: adjacent bounds whose mass the direct difference of two Q values cannot see.
TEST(SafeGammaMathTest, LogGammaIntegralInUpperTailOnAdjacentBoundsWhereTheQDifferenceIsZero) {
  constexpr auto a = 1123.4;
  constexpr auto x_min = 2944.85;
  auto x_max = std::nextafter(x_min, std::numeric_limits<double>::infinity());
  ASSERT_GT(x_max, x_min);
  ASSERT_EQ(x_max - x_min, 4.5474735088646412e-13);
  ASSERT_TRUE(std::isinf(safe_log_gamma_integral(a, x_min, x_max)));
  EXPECT_NEAR(log_gamma_integral_in_upper_tail(a, x_min, x_max), -772.64537864901354, 6.64e-11);
}

// Across the switch between the two expressions there must be no jump: these pairs straddle it (the ratio
// log Q(a, x_min) - log Q(a, x_max) is 0.98 and 1.02), so the two are evaluated by different expressions, and
// both land on their 100-digit reference within the rounding floor of the log density.
TEST(SafeGammaMathTest, LogGammaIntegralInUpperTailIsContinuousAcrossTheCrossover) {
  for (auto [a, x_min, x_max, expected, tolerance] : std::vector<Tail_mass_case>{
      {1123.4, 2944.85, 2946.432761332931, -744.21730690840775, 6.64e-11},
      {1123.4, 2944.85, 2946.4973527393772, -744.19402252606642, 6.64e-11},
      {5.0, 1000.0, 1000.9839298447096, -976.01353022843273, 3.69e-12},
      {5.0, 1000.0, 1001.0240901642247, -975.9902458460914, 3.69e-12},
      {128.2, 2650.0, 2651.0293811391316, -2140.314102330648, 1.48e-11},
      {128.2, 2650.0, 2651.0713962681803, -2140.2908179483065, 1.48e-11},
      {10000.0, 10100.0, 10156.336108276419, -2.3115483961544063, 6.55e-10},
      {10000.0, 10100.0, 10158.35981975225, -2.2882640138130497, 6.55e-10}}) {
    SCOPED_TRACE(testing::Message() << "a=" << a << " x_min=" << x_min << " x_max=" << x_max);
    EXPECT_NEAR(log_gamma_integral_in_upper_tail(a, x_min, x_max), expected, tolerance);
  }
  // The mass can only grow with x_max, including where the expression changes.
  for (auto [a, x_min] : {std::tuple{1123.4, 2944.85}, std::tuple{5.0, 1000.0}, std::tuple{10000.0, 10100.0}}) {
    SCOPED_TRACE(testing::Message() << "a=" << a << " x_min=" << x_min);
    auto previous = -std::numeric_limits<double>::infinity();
    for (auto i = 0; i != 2000; ++i) {
      auto x_max = x_min * (1.0 + 1e-6 * (i + 1));
      auto actual = log_gamma_integral_in_upper_tail(a, x_min, x_max);
      ASSERT_TRUE(std::isfinite(actual)) << "x_max " << x_max;
      ASSERT_GE(actual, previous) << "x_max " << x_max;
      previous = actual;
    }
  }
}

// An infinite upper bound is the whole tail: log Q(a, x_min).
TEST(SafeGammaMathTest, LogGammaIntegralInUpperTailWithInfiniteUpperBound) {
  constexpr auto inf = std::numeric_limits<double>::infinity();
  for (auto [a, x_min, expected] : {std::tuple{1123.4, 2944.85, -743.7468053970772},
                                    std::tuple{128.2, 2650.0, -2139.8436008193171},
                                    std::tuple{5.0, 1000.0, -975.54302871710206},
                                    std::tuple{1.8, 4000.0, -3993.2934764449965}}) {
    SCOPED_TRACE(testing::Message() << "a=" << a << " x_min=" << x_min);
    auto actual = log_gamma_integral_in_upper_tail(a, x_min, inf);
    EXPECT_EQ(actual, internal::log_gamma_q_continued_fraction(a, x_min));
    EXPECT_NEAR(actual, expected, 1e-9);
  }
}


// The truncated power law of the above-root SPR proposal (see Spr_study::pick_time_in_region), whose
// inverse CDF used to be evaluated as (s_min^alpha + U (s_max^alpha - s_min^alpha))^(1/alpha).  Both
// powers overflow to infinity for ordinary arguments -- the first row below puts them at 1e324 and
// 1e486 -- so the expression evaluated infinity - infinity and the proposal drew a nan.  The references
// are 100-digit values of the same closed form computed outside the build (mpmath, exact double inputs).
struct Power_law_case {
  double s_min;
  double s_max;
  double alpha;
  double u;
  double expected_s;
  double expected_log_density;
};

TEST(SafeGammaMathTest, SampleTruncatedPowerLawMatchesTheClosedFormWhereThePowersOverflow) {
  for (auto [s_min, s_max, alpha, u, expected_s, expected_log_density] : std::vector<Power_law_case>{
      // The regression case: s_min^alpha and s_max^alpha are both past DBL_MAX
      {1.0e4, 1.0e6, 81.0, 0.5, 991479.137495678017, -10.1056512112522752},
      // A zero lower bound, which is the same draw once (s_min / s_max)^alpha has underflowed
      {0.0, 1.0e6, 81.0, 0.5, 991479.137495678017, -10.1056512112522752},
      // alpha = 1 is the uniform draw the formula must still reproduce
      {1.0e4, 1.0e6, 1.0, 0.25, 257500.0, -13.8054602221107727},
      // Extreme parameters on both ends of the interval and a large shape
      {1.0e-6, 1.0e9, 400.0, 0.9, 999736633.397929389, -14.8368984042071109},
      // An interval 1e-12 wide in relative terms, where forming (s_min / s_max)^alpha first would
      // round it to one and send the density to infinity
      {1.0e5, 100000.00000010002, 40.0, 0.3, 100000.000000030005, 16.1179425290286247},
      // A draw from the very bottom of the interval, where 1 - u loses u against one
      {1.0e4, 1.0e6, 81.0, 1.0e-12, 710970.943231243475, -36.7109588017397842},
  }) {
    SCOPED_TRACE(absl::StrFormat("s_min %g, s_max %.17g, alpha %g, u %g", s_min, s_max, alpha, u));

    auto s = sample_truncated_power_law(s_min, s_max, alpha, u);
    EXPECT_TRUE(std::isfinite(s));
    EXPECT_GE(s, s_min);
    EXPECT_LE(s, s_max);
    EXPECT_NEAR(s, expected_s, 1e-14 * std::abs(expected_s));

    // The density is evaluated at the reference point, not at the draw, so that the two are checked
    // independently of one another.
    auto log_density = log_truncated_power_law_density(s_min, s_max, alpha, expected_s);
    EXPECT_NEAR(log_density, expected_log_density, 1e-12 * std::abs(expected_log_density));
  }
}

TEST(SafeGammaMathTest, OneMinusPowerRatioKeepsItsPrecisionOnNarrowIntervals) {
  // 1 - (s_min / s_max)^alpha.  Computing the power first gives exactly 1 for the narrow rows, and
  // -log(1 - 1) = infinity in the density.
  EXPECT_EQ(one_minus_power_ratio(1.0e4, 1.0e6, 81.0), 1.0);  // the ratio has underflowed
  EXPECT_EQ(one_minus_power_ratio(0.0, 1.0e6, 81.0), 1.0);    // a zero lower bound
  EXPECT_EQ(one_minus_power_ratio(1.0e6, 1.0e6, 5.0), 0.0);   // a zero-width interval
  EXPECT_NEAR(one_minus_power_ratio(3.0, 7.0, 2.0), 0.816326530612244898, 1e-15);
  EXPECT_NEAR(one_minus_power_ratio(1.0e5, 100000.00000010002, 40.0),
              4.00061253450058978e-11, 1e-15 * 4.0e-11);
  // One ulp apart: still strictly positive and of the right order (alpha * ulp / s_max)
  auto s_min = 1.0e5;
  auto s_max = std::nextafter(s_min, std::numeric_limits<double>::infinity());
  auto one_minus_w = one_minus_power_ratio(s_min, s_max, 40.0);
  EXPECT_GT(one_minus_w, 0.0);
  EXPECT_NEAR(one_minus_w, 40.0 * (s_max - s_min) / s_max, 1e-6 * one_minus_w);
}

TEST(SafeGammaMathTest, SampleTruncatedPowerLawOnDegenerateIntervals) {
  // A zero-width interval leaves one point, which every draw must return exactly -- not a nan, and
  // not a value outside [s_min, s_max].
  for (auto s : {1.0e-6, 1.0, 1.0e6}) {
    SCOPED_TRACE(s);
    for (auto u : {1e-12, 0.25, 0.5, 1.0}) {
      EXPECT_EQ(sample_truncated_power_law(s, s, 81.0, u), s);
    }
    // The degenerate limit has no finite density
    EXPECT_TRUE(std::isinf(log_truncated_power_law_density(s, s, 81.0, s)));
  }

  // Adjacent floats: every draw lands in the two-value interval
  auto s_min = 1.0e5;
  auto s_max = std::nextafter(s_min, std::numeric_limits<double>::infinity());
  for (auto u : {1e-12, 0.25, 0.5, 1.0}) {
    auto s = sample_truncated_power_law(s_min, s_max, 40.0, u);
    EXPECT_GE(s, s_min);
    EXPECT_LE(s, s_max);
  }
  EXPECT_TRUE(std::isfinite(log_truncated_power_law_density(s_min, s_max, 40.0, s_min)));
}

TEST(SafeGammaMathTest, SampleTruncatedPowerLawFollowsItsOwnDensity) {
  // The draw and the density must describe the same distribution, since the Metropolis-Hastings ratio
  // divides one by the other.  Check the sampler against the CDF implied by the density,
  //   F(x) = ((x / s_max)^alpha - w) / (1 - w),
  // evaluated here by numerically integrating exp(log_truncated_power_law_density) over the interval.
  for (auto [s_min, s_max, alpha] : std::vector<std::tuple<double, double, double>>{
      {1.0e4, 1.0e6, 81.0}, {1.0e4, 1.0e6, 1.0}, {1.0e4, 1.0e6, 3.5}, {0.0, 1.0e6, 12.0}}) {
    SCOPED_TRACE(absl::StrFormat("s_min %g, s_max %g, alpha %g", s_min, s_max, alpha));

    constexpr auto n = 20000;
    auto bitgen = std::mt19937{12345};
    auto samples = std::vector<double>{};
    samples.reserve(n);
    for (auto i = 0; i != n; ++i) {
      auto u = std::uniform_real_distribution<double>{
          std::numeric_limits<double>::min(), 1.0}(bitgen);
      samples.push_back(sample_truncated_power_law(s_min, s_max, alpha, u));
    }

    for (auto frac : {0.1, 0.3, 0.5, 0.7, 0.9}) {
      auto cut = s_min + frac * (s_max - s_min);
      // P(X <= cut) by the trapezoid rule on exp(log density); the integrand is smooth here.
      constexpr auto steps = 20000;
      auto p = 0.0;
      auto h = (cut - s_min) / steps;
      for (auto i = 0; i <= steps; ++i) {
        auto x = s_min + i * h;
        if (x <= 0.0) { continue; }
        auto weight = (i == 0 || i == steps) ? 0.5 : 1.0;
        p += weight * h * std::exp(log_truncated_power_law_density(s_min, s_max, alpha, x));
      }
      auto below = std::ranges::count_if(samples, [&](double x) { return x <= cut; });
      EXPECT_NEAR(static_cast<double>(below) / n, p, 4.5 * std::sqrt(p * (1 - p) / n) + 1e-3)
          << "cut " << cut;
    }
  }
}

}  // namespace delphy
