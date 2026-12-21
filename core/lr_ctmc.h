#ifndef DELPHY_LR_CTMC_H_
#define DELPHY_LR_CTMC_H_

// Ordered four-state CTMC bridges for labelled sites. Times run from parent to child.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

namespace delphy::lr_ctmc {
using Matrix = std::array<std::array<double,4>,4>;
struct Jump { double time; int from, to; };
using Path = std::vector<Jump>;
using Sparse = std::map<std::size_t,Path>;
struct Score { long double raw, conditional; };

namespace detail {
using Real = long double;
using Vec = std::array<Real,5>;
using Mat = std::array<Vec,5>;
using Engine = std::mt19937_64;
inline void check(bool ok, const char* why) {
    if (not ok) throw std::domain_error(why);
}
inline Real uniform(Engine& rng) {
    Real u;
    do { u=std::ldexp(static_cast<Real>(rng()),-64); } while (not (u>0 && u<1));
    return u;
}
struct Chain {
    Mat B{};
    Real x;
    Chain(const Matrix& Q,double t) {
        check(std::isfinite(t) && t>=0,"CTMC duration");
        Real rate=0;
        for (int i=0;i<4;++i) {
            Real sum=0;
            for (int j=0;j<4;++j) {
                check(std::isfinite(Q[i][j]) && (i==j ? Q[i][j]<0 : Q[i][j]>0),
                      "CTMC requires positive off-diagonal rates");
                sum+=Q[i][j];
            }
            check(std::abs(sum)<=1.e-11L*(-Q[i][i]),"CTMC row sum");
            rate=std::max(rate,-static_cast<Real>(Q[i][i]));
        }
        x=rate*t;
        check((t==0 || x>0) && x<=4096,"CTMC intensity outside tested range");
        for (int i=0;i<4;++i)
            for (int j=0;j<4;++j) B[i][j]=(i==j)+Q[i][j]/rate;
    }
};
inline Mat product(const Mat& a,const Mat& b) {
    Mat out{};
    for (int i=0;i<4;++i)
        for (int k=0;k<4;++k)
            for (int j=0;j<4;++j) out[i][j]+=a[i][k]*b[k][j];
    return out;
}
inline constexpr Real eps=std::numeric_limits<Real>::epsilon();

// If a==b, state 4 represents "still in a, no real jump yet". Its virtual
// self-jumps stay in 4. Arriving at b from 4 requires a true positive return.
struct Law : Chain {
    int start, a, b;
    Real weight=1, offset=0, tail=0, logp=0, logempty=0;
    std::vector<Vec> suffix{Vec{}};
    std::vector<Real> cdf{0};
    void advance() {
        const auto n=cdf.size();
        Vec h{};
        for (int i=0;i<5;++i)
            for (int j=0;j<5;++j) h[i]+=B[i][j]*suffix.back()[j];
        suffix.push_back(h);
        weight*=x/n;
        if (weight>1.e100L) {
            weight*=1.e-100L;
            for (auto& v:cdf) v*=1.e-100L;
            offset+=std::log(1.e100L);
        }
        cdf.push_back(cdf.back()+weight*h[start]);
        // Beyond n, the remaining Poisson series is bounded by a geometric sum.
        tail=n+1>x ? weight*x/(n+1-x) : std::numeric_limits<Real>::infinity();
        check(weight>0 || cdf.back()>0,"CTMC bridge mass underflow");
    }
    Law(const Matrix& Q, double t, int from, int to) :
        Chain(Q,t), start(from==to ? 4 : from), a(from), b(to) {
        check(t>0 && 0<=a && a<4 && 0<=b && b<4,"CTMC endpoints");
        if (a==b) {
            B[4]=B[a];
            B[4][4]=B[a][a];
            B[4][a]=0;
        }
        suffix[0][b]=1;
        do { advance(); } while (cdf.back()<=0 || tail>eps*cdf.back());
        const Real positive=std::log(cdf.back())+offset-x;
        if (a!=b) {
            logp=positive;
            logempty=-std::numeric_limits<Real>::infinity();
        } else {
            const Real zero=static_cast<Real>(Q[a][a])*t;
            const Real d=positive-zero;
            logempty=-(std::max(0.L,d)+std::log1p(std::exp(-std::abs(d))));
            logp=zero-logempty;
            check(logempty<0,"CTMC return probability underflow");
        }
    }
    std::size_t potential(Engine& rng) {
        const Real u=uniform(rng);
        for (;;) {
            auto lo=std::upper_bound(cdf.begin(),cdf.end(),u*cdf.back());
            auto hi=std::upper_bound(cdf.begin(),cdf.end(),u*(cdf.back()+tail));
            if (lo==hi && lo!=cdf.end()) return static_cast<std::size_t>(lo-cdf.begin());
            check(tail>0,"CTMC quantile not resolved");
            advance();
        }
    }
    Path draw(double t, Engine& rng) {
        auto n=potential(rng);
        std::vector<double> times(n);
        for (auto& w:times) w=static_cast<double>(uniform(rng)*t);
        std::sort(times.begin(),times.end());
        check(times.front()>0 && times.back()<t &&
              std::adjacent_find(times.begin(),times.end())==times.end(),
              "CTMC ordered times not representable");
        int cur=start;
        Path path;
        for (double time:times) {
            Vec c{};
            Real sum=0;
            --n;
            for (int i=0;i<5;++i) c[i]=(sum+=B[cur][i]*suffix[n][i]);
            check(sum>0,"CTMC bridge lost support");
            auto next=static_cast<int>(std::upper_bound(c.begin(),c.end(),uniform(rng)*sum)-c.begin());
            check(next<5,"CTMC state not resolved");
            if (cur!=next) path.push_back({time,cur==4 ? a : cur,next});
            cur=next;
        }
        check(cur==b && not path.empty(),"CTMC terminal state");
        return path;
    }
};
} // namespace detail

// exp(Qt) by uniformization and repeated squaring. The tail test covers the
// smallest entry as well as the diagonal, including very short branches.
inline Matrix transition(const Matrix& Q,double t) {
    using namespace detail;
    Chain c(Q,t);
    int squares=0;
    while (c.x>0.125L) { c.x/=2; ++squares; }
    Mat sum{};
    for (int i=0;i<4;++i) sum[i][i]=1;
    Mat power=sum;
    if (c.x>0) {
        Real w=1;
        for (std::size_t n=1;;++n) {
            power=product(power,c.B);
            w*=c.x/n;
            Real smallest=1;
            for (int i=0;i<4;++i) for (int j=0;j<4;++j) {
                sum[i][j]+=w*power[i][j];
                smallest=std::min(smallest,sum[i][j]);
            }
            check(smallest>0 || w>0,"CTMC matrix underflow");
            if (smallest>0 && w*c.x/(n+1-c.x)<=eps*smallest) break;
        }
        const Real scale=std::exp(-c.x);
        for (auto& row:sum) for (auto& v:row) v*=scale;
    }
    for (int s=0;s<squares;++s) sum=product(sum,sum);
    Matrix out{};
    for (int i=0;i<4;++i) for (int j=0;j<4;++j) {
        out[i][j]=static_cast<double>(sum[i][j]);
        check(std::isfinite(out[i][j]) && (t==0 || out[i][j]>0),"CTMC transition underflow");
    }
    return out;
}

// Physical labels are 0..n-1. Missing map entries stand for empty paths.
// The number of failures before each positive return is geometric. Using
// logempty directly avoids cancellation when exp(logempty) rounds to one.
inline Sparse sample(const Matrix& Q,double t,int a,int b,std::size_t n,std::mt19937_64& rng) {
    detail::Law law(Q,t,a,b);
    Sparse result;
    for (std::size_t i=0;i<n;++i) {
        if (a==b) {
            const auto k=std::log(detail::uniform(rng))/law.logempty;
            if (k>=static_cast<detail::Real>(n-i)) break;
            i+=static_cast<std::size_t>(k);
        }
        result.emplace_hint(result.end(),i,law.draw(t,rng));
    }
    return result;
}

// Densities are with respect to ordered physical jump times at labelled sites.
// No coefficient for choosing sites or ordering virtual events is needed.
inline Score score(const Matrix& Q,double t,int a,int b,std::size_t n,const Sparse& paths) {
    using namespace detail;
    Law law(Q,t,a,b);
    check(paths.size()<=n && (a==b || paths.size()==n),"CTMC missing paths");
    const Real empty=static_cast<Real>(n-paths.size());
    Score out{empty*Q[a][a]*t,empty ? empty*law.logempty : 0};
    for (const auto& [site,path]:paths) {
        check(site<n && not path.empty(),"CTMC invalid site or empty path");
        Real last=0,density=0;
        int cur=a;
        for (auto e:path) {
            check(e.time>last && e.time<t && e.from==cur &&
                  e.to>=0 && e.to<4 && e.to!=cur,"CTMC discontinuous or invalid path");
            density+=Q[cur][cur]*(e.time-last)+std::log(static_cast<Real>(Q[cur][e.to]));
            cur=e.to;
            last=e.time;
        }
        check(cur==b,"CTMC wrong endpoint");
        density+=Q[cur][cur]*(t-last);
        out.raw+=density;
        out.conditional+=density-law.logp;
    }
    return out;
}
}  // namespace delphy::lr_ctmc

#endif  // DELPHY_LR_CTMC_H_
