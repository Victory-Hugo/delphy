#pragma once
#include <algorithm>
#include <cmath>
#include <array>
#include <random>
#include <stdexcept>
#include <vector>
#include "b10_kingman.hpp"

namespace h20 {
using Real=long double;
inline constexpr double days=365., sigma=3500.*days;
inline void check(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
struct Draw {double proposed; Real uniform;};
inline auto draw(std::mt19937_64& rng,double age) -> Draw {
  // Independent stream, exactly three 64-bit words per attempt. No redraw at a boundary.
  auto u=[&]() -> double {return std::ldexp(static_cast<double>(rng()>>12)+.5,-52);};
  const auto u1=u();
  const auto u2=u();
  const auto z=std::sqrt(-2.*std::log(u1))*std::cos(6.2831853071795864769*u2);
  return {age+sigma*z,u()};
}
struct Root {
  double T,a,b;
  long long ka,kb;
  Real ha,hb;
};
struct Ratio {
  Real jac,dg,dc;
  auto total() const -> Real {return jac+dg+dc;}
};
inline auto ratio(const Root& d,double y,const std::vector<double>& x,
                  const std::vector<double>& g) -> Ratio {
  check(std::isfinite(d.T) && std::isfinite(y) && std::min(d.T,y)>std::max(d.a,d.b)
        && std::min(d.a,d.b)>=0 && d.ka>=0 && d.kb>=0 && d.ha>=0 && d.hb>=0,"H20 invalid state");
  const Real dx=static_cast<Real>(y)-d.T;
  auto term=[&](double a) {return std::log1p(dx/(static_cast<Real>(d.T)-a));};
  // Two lineages between the older child and the root. The artificial lower
  // part from time zero to that child is identical and cancels.
  Ratio r{d.ka*term(d.a)+d.kb*term(d.b),-(d.ha+d.hb)*dx,
          b10::kingman({y},x,g)-b10::kingman({d.T},x,g)};
  check(std::isfinite(r.total()),"H20 nonfinite log ratio");
  return r;
}
template<class Events> auto warp(Events& events,double a,double oldT,double newT) -> void {
  check(oldT>a && newT>a,"H20 invalid length");
  Real factor=(static_cast<Real>(newT)-a)/(static_cast<Real>(oldT)-a);
  double last=-newT;
  for (auto& m:events) {
    check(m.t > -oldT && m.t < -a,"H20 invalid old time");
    const auto t=static_cast<double>(-a+(static_cast<Real>(m.t)+a)*factor);
    check(t > -newT && t < -a && t>=last && std::isfinite(t),"H20 rounded event outside branch");
    m.t=t;
    last=t;
  }
}
} // namespace h20
