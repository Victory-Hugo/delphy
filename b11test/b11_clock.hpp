#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace b11 {

// Stepwise Skygrid, all tips at age zero. Supply *only* the unmodified
// skeleton's internal ages, including its root, excluding the graft node.
// knots and gamma retain the native SPR1 order (negative times ending at 0).
class SkeletonHazard {
    using Real = long double;
    std::vector<double> cuts_;
    std::vector<Real> gamma_, cumulative_, rate_;
    Real base_ = 0;
public:
    SkeletonHazard(std::span<const double> events, std::span<const double> knots,
                   std::span<const double> gamma) {
        if (knots.empty() || knots.size()!=gamma.size() || knots.back()!=0.)
            throw std::invalid_argument("invalid present-day Skygrid");
        for (std::size_t i=0;i<knots.size();++i) {
            if (!std::isfinite(knots[i]) || !std::isfinite(gamma[i]) ||
                (i && knots[i]<=knots[i-1])) throw std::invalid_argument("Skygrid order");
            cuts_.push_back(-knots[i]);
        }
        std::vector<double> ages(events.begin(),events.end());
        for (double t:ages) {
            if (!std::isfinite(t) || t<=0.) throw std::invalid_argument("skeleton age");
            cuts_.push_back(t);
        }
        std::sort(ages.begin(),ages.end());
        std::sort(cuts_.begin(),cuts_.end());
        cuts_.erase(std::unique(cuts_.begin(),cuts_.end()),cuts_.end());
        std::size_t j=0, band=knots.size()-1;
        Real previous=0, invN=0, integrated=0;
        for (double cut:cuts_) {
            const Real n=ages.size()-j+1;
            const Real increment=(cut-previous)*invN;
            base_-=n*(n-1)*increment/2;
            // Inserting one extra lineage changes choose(n,2) by n until its graft.
            integrated+=n*increment;
            while (band>0 && -knots[band-1]<=cut) --band;
            invN=std::exp(-static_cast<Real>(gamma[band]));
            while (j<ages.size() && ages[j]==cut) {
                base_-=gamma[band];
                ++j;
            }
            previous=cut;
            gamma_.push_back(gamma[band]);
            cumulative_.push_back(integrated);
            rate_.push_back((ages.size()-j+1)*invN);
            if (!(rate_.back()>0) || !std::isfinite(rate_.back()) ||
                !std::isfinite(integrated) || !std::isfinite(base_))
                throw std::overflow_error("unrepresentable coalescent hazard");
        }
    }
    std::span<const double> cuts() const { return cuts_; }
    Real base() const { return base_; }
    Real relative(double t) const {
        if (!(t>0.) || !std::isfinite(t)) throw std::domain_error("graft age");
        const auto k=std::upper_bound(cuts_.begin(),cuts_.end(),t)-cuts_.begin()-1;
        return -gamma_[k]-cumulative_[k]-(static_cast<Real>(t)-cuts_[k])*rate_[k];
    }
    Real operator()(double t) const { return base_+relative(t); }
};

// Construct anew for each possible partner from the common cut skeleton.
// log_weight(age_in_days) is the B8 local sequence log ratio plus the exact
// SkeletonHazard, with any further age-dependent factors allowed by the model.
// The calibration/clock setup in B9 fixes all other factors. The callback is
// used during construction only, and must not depend on a random graft history.
// Draw and score with the 12-point cell masses. logZ is a 24-point diagnostic.
class Clock {
    using Real=long double;
    static constexpr Real neg_inf=-std::numeric_limits<Real>::infinity();
    struct Point { double x,w; };
    // Positive nodes and weights of Gauss-Legendre on [-1,1], mirrored below.
    static constexpr std::array<Point,3> gl6{{
        {0.2386191860831969, 0.46791393457269104},
        {0.66120938646626448, 0.36076157304813872},
        {0.93246951420315194, 0.17132449237917027},
    }};
    static constexpr std::array<Point,6> gl12{{
        {0.12523340851146891, 0.24914704581340269},
        {0.36783149899818018, 0.23349253653835461},
        {0.58731795428661748, 0.20316742672306573},
        {0.76990267419430469, 0.16007832854334642},
        {0.9041172563704748, 0.10693932599531907},
        {0.98156063424671924, 0.047175336386511411},
    }};
    static constexpr std::array<Point,12> gl24{{
        {0.06405689286260563, 0.12793819534675202},
        {0.19111886747361631, 0.12583745634682825},
        {0.3150426796961634, 0.12167047292780329},
        {0.43379350762604513, 0.11550566805372552},
        {0.54542147138883956, 0.10744427011596556},
        {0.64809365193697555, 0.097618652104113926},
        {0.74012419157855436, 0.086190161531953205},
        {0.82000198597390295, 0.073346481411080161},
        {0.88641552700440107, 0.05929858491543636},
        {0.9382745520027328, 0.044277438817419412},
        {0.97472855597130947, 0.028531388628933559},
        {0.99518721999702131, 0.01234122979998869},
    }};
    struct Interval { double lo,hi; Real low,high; };
    template<std::size_t K,class F>
    static Real quad(double lo,double hi,const std::array<Point,K>& nodes,F& f) {
        const Real half=(static_cast<Real>(hi)-lo)/2;
        std::array<Real,2*K> values;
        Real mx=neg_inf;
        std::size_t i=0;
        for (auto [x,w]:nodes) for (int sign:{-1,1}) {
            const double t=static_cast<double>(lo+half*(1+sign*static_cast<Real>(x)));
            if (!(lo<t && t<hi)) throw std::range_error("quadrature age rounded to boundary");
            const Real value=f(t);
            if (!std::isfinite(value) && value!=neg_inf) throw std::domain_error("invalid log weight");
            values[i]=value+std::log(static_cast<Real>(w));
            mx=std::max(mx,values[i++]);
        }
        if (mx==neg_inf) return neg_inf;
        Real sum=0;
        for (Real value:values) sum+=std::exp(value-mx);
        return mx+(std::log(half)+std::log(sum));
    }
    template<class F>
    static Interval make_interval(double lo,double hi,F& f) {
        return {lo,hi,quad(lo,hi,gl6,f),quad(lo,hi,gl12,f)};
    }
    template<class F>
    static std::vector<Interval> partition(double T,std::span<const double> cuts,F& f) {
        std::vector<double> edges{0.,T};
        for (double cut:cuts) {
            if (!std::isfinite(cut)) throw std::invalid_argument("nonfinite cut");
            if (cut>0. && cut<T) edges.push_back(cut);
        }
        std::sort(edges.begin(),edges.end());
        edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
        std::vector<Interval> bins;
        for (std::size_t i=1;i<edges.size();++i)
            bins.push_back(make_interval(edges[i-1],edges[i],f));
        for (int step=0;step<18;++step) {
            Real max12=neg_inf;
            for (const auto& b:bins) max12=std::max(max12,b.high);
            if (!std::isfinite(max12)) throw std::domain_error("no finite time mass");
            Real total=0, error=0;
            std::vector<Real> err;
            for (const auto& b:bins) {
                const auto hi=std::exp(b.high-max12);
                total+=hi;
                err.push_back(std::abs(hi-std::exp(b.low-max12)));
                error+=err.back();
            }
            if (error<1e-10L*total) return bins;
            if (step==17) break;
            std::vector<Interval> next;
            for (std::size_t i=0;i<bins.size();++i) {
                const auto& b=bins[i];
                if (err[i]>1e-11L*total/bins.size()) {
                    const double mid=std::midpoint(b.lo,b.hi);
                    next.push_back(make_interval(b.lo,mid,f));
                    next.push_back(make_interval(mid,b.hi,f));
                } else next.push_back(b);
            }
            bins.swap(next);
        }
        throw std::range_error("clock refinement did not converge");
    }
public:
    struct Cell { double lo,hi; Real probability,log_density; };
private:
    double T_;
    Real logZ_;
    std::vector<Cell> cells_;
    std::vector<std::size_t> order_;
    std::vector<Real> cdf_;
public:
    template<class F>
    Clock(double T,std::span<const double> cuts,F&& log_weight,Real floor=0.01L):T_(T) {
        if (!(T>0.) || !std::isfinite(T) || !(floor>0 && floor<1))
            throw std::invalid_argument("invalid time support or floor");
        const auto bins=partition(T,cuts,log_weight);
        Real peak=neg_inf;
        for (const auto& b:bins) peak=std::max(peak,b.high);
        Real w12=0,w24=0;
        for (const auto& b:bins) {
            w12+=std::exp(b.high-peak);
            w24+=std::exp(quad(b.lo,b.hi,gl24,log_weight)-peak);
        }
        if (!(w24>0) || !std::isfinite(w24) || std::abs(std::log(w24)-std::log(w12))>1e-7L)
            throw std::range_error("clock quadrature mismatch");
        logZ_=peak+std::log(w24);
        for (const auto& b:bins) {
            const Real width=static_cast<Real>(b.hi)-b.lo;
            const Real mass=(1-floor)*std::exp(b.high-peak)/w12+floor*(width/T);
            if (!(mass>0) || !std::isfinite(mass)) throw std::range_error("lost clock support");
            cells_.push_back({b.lo,b.hi,mass,0});
        }
        // Accumulate smallest masses first to avoid losing tails after a near-unit bin.
        order_.resize(cells_.size());
        std::iota(order_.begin(),order_.end(),std::size_t{0});
        std::stable_sort(order_.begin(),order_.end(),[&](auto i,auto j){
            return cells_[i].probability<cells_[j].probability;
        });
        Real norm=0;
        for (auto i:order_) {
            norm+=cells_[i].probability;
            cdf_.push_back(norm);
        }
        for (auto& p:cdf_) p/=norm;
        for (auto& c:cells_) {
            c.probability/=norm;
            c.log_density=std::log(c.probability)-std::log(static_cast<Real>(c.hi)-c.lo);
        }
    }
    std::span<const Cell> cells() const { return cells_; }
    Real logZ() const { return logZ_; }
    Real logq(double t) const {
        if (!(0.<t && t<T_)) throw std::domain_error("graft outside support");
        // Internal breakpoint belongs to the cell on its right (B8 side='right').
        return std::upper_bound(cells_.begin(),cells_.end(),t,
            [](double x,const Cell& c){return x<c.hi;})->log_density;
    }
    template<class URBG>
    double draw(URBG& rng) const {
        // A single 64-bit fraction would assign all sub-2^-64 tails to
        // the smallest bin on an all-zero word. Continue through leading
        // zero words and refill the significant bits of the first nonzero word.
        std::uniform_int_distribution<std::uint64_t> bits;
        auto uniform=[&] {
            int exponent=-64;
            auto word=bits(rng);
            while (!word) {
                exponent-=64;
                if (exponent<std::numeric_limits<Real>::min_exponent-128)
                    throw std::range_error("clock uniform exponent underflow");
                word=bits(rng);
            }
            const int shift=std::countl_zero(word);
            if (shift) {
                word=(word<<shift)|(bits(rng)>>(64-shift));
                exponent-=shift;
            }
            const Real u=std::ldexp(static_cast<Real>(word),exponent);
            if (!(u>0)) throw std::range_error("clock uniform underflow");
            return std::min(u,std::nextafter(1.L,0.L));
        };
        const auto i=std::upper_bound(cdf_.begin(),cdf_.end(),uniform())-cdf_.begin();
        const auto& c=cells_.at(order_.at(i));
        const double t=static_cast<double>(c.lo+uniform()*(static_cast<Real>(c.hi)-c.lo));
        if (!(t>c.lo && t<c.hi)) throw std::range_error("draw rounded to boundary");
        return t;
    }
};
} // namespace b11
