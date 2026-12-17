#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace b11 {
using RateMatrix = std::array<std::array<double,4>,4>;

// Reference implementation, not an optimized matrix exponential. The input
// already includes the clock, in days^-1. All 12 off-diagonals must be positive.
class Transition {
    using W=long double;
    using M=std::array<std::array<W,4>,4>;
    M R{};
    W omega=0;
    static M multiply(const M& a,const M& b) {
        M c{};
        for (int i=0;i<4;i++) for (int k=0;k<4;k++)
            for (int j=0;j<4;j++) c[i][j]+=a[i][k]*b[k][j];
        return c;
    }
public:
    explicit Transition(const RateMatrix& q) {
        std::array<W,4> exit{};
        for (int i=0;i<4;++i) {
            for (int j=0;j<4;++j) {
                if (!std::isfinite(q[i][j]) || (i!=j && q[i][j]<=0))
                    throw std::invalid_argument("invalid GTR generator");
                if (i!=j) exit[i]+=q[i][j];
            }
            if (std::abs(q[i][i]+exit[i])>2e-11L*exit[i])
                throw std::invalid_argument("invalid generator row");
            omega=std::max(omega,exit[i]);
        }
        for (int i=0;i<4;++i) for (int j=0;j<4;++j)
            R[i][j]=(i==j)?(1-exit[i]/omega):q[i][j]/omega;
    }
    RateMatrix operator()(double t) const {
        if (!(t>0 && std::isfinite(t))) throw std::domain_error("time in open branch");
        W l=omega*t;
        if (!(l>0 && std::isfinite(l))) throw std::range_error("invalid expected count");
        int squarings=0;
        while (l>.25L) { l*=.5L; ++squarings; }
        M power{},sum{};
        for (int i=0;i<4;++i) sum[i][i]=power[i][i]=1;
        W term=1;
        for (int k=1;;++k) {
            power=multiply(power,R);
            term*=l/k;
            for (int i=0;i<4;i++) for (int j=0;j<4;j++) sum[i][j]+=term*power[i][j];
            if (k>=4 && term<1e-22L*l) break;
            if (k>128) throw std::runtime_error("Poisson expansion");
        }
        // Normalization absorbs the common exp(-l) and rounding in each square.
        for (int k=0;k<=squarings;k++) {
            for (auto& row:sum) {
                W s=row[0]+row[1]+row[2]+row[3];
                for (auto& x:row) x/=s;
            }
            if (k<squarings) sum=multiply(sum,sum);
        }
        RateMatrix p{};
        for (int i=0;i<4;i++) for (int j=0;j<4;j++) {
            p[i][j]=static_cast<double>(sum[i][j]);
            if (!(p[i][j]>0 && p[i][j]<=1)) throw std::range_error("unrepresentable transition");
        }
        return p;
    }
};

// h must be taken from the cut skeleton. When only X is visible the
// corresponding ancestor is the FIRST observable anchor above v, possibly
// the fixed root. The offset is independent of t but depends on the arm.
class PatternCounts {
    using I=std::int64_t;
    static void add(I& n,I w) {
        if (w<=0 || n>std::numeric_limits<I>::max()-w) throw std::range_error("invalid weight");
        n+=w;
    }
    friend class LocalScore;
    std::array<I,64> joint_{};
    std::map<double,std::array<I,16>> anchors_;
    I total_=0;
public:
    void site(int h,int v,int x,I weight=1,double anchor_age=0.) {
        if (x<0 || x>4 || v<0 || v>4 || h<0 || h>4 || (x<4 && h==4))
            throw std::invalid_argument("unresolved anchor or endpoint");
        if (x<4 && v==4 && !(anchor_age>0 && std::isfinite(anchor_age)))
            throw std::invalid_argument("missing partner requires visible ancestor age");
        add(total_,weight);
        if (x==4) return;
        if (v==4) add(anchors_[anchor_age][4*h+x],weight);
        else add(joint_[16*h+4*v+x],weight);
    }
    I total() const { return total_; }
};
class LocalScore {
    using W=long double;
    Transition P;
    struct Bin {int h,v,x; std::int64_t n;};
    std::vector<Bin> triples;
    double T;
    RateMatrix bare;
    W offset=0;
    static W logp(const RateMatrix& p,int i,int j) {
        if (i!=j) return std::log(W(p[i][j]));
        W lost=0;
        for (int k=0;k<4;++k) if (k!=i) lost+=p[i][k];
        return lost<.5L?std::log1p(-lost):std::log(W(p[i][j]));
    }
public:
    LocalScore(const Transition& tr,double parent_age,const PatternCounts& in)
        :P(tr),T(parent_age),bare(P(T)) {
        if (!in.total_) throw std::invalid_argument("no physical columns");
        for (int i=0;i<64;++i) if (in.joint_[i])
            triples.push_back({i/16,i/4%4,i%4,in.joint_[i]});
        for (const auto& [age,counts]:in.anchors_) {
            if (age<T) throw std::invalid_argument("anchor below partner parent");
            auto p=P(age);
            for (int i=0;i<16;++i) if (counts[i]) offset+=counts[i]*logp(p,i/4,i%4);
        }
    }
    double upper() const {return T;}
    W operator()(double t) const {
        if (!(t>0 && t<T)) throw std::domain_error("junction age");
        const auto a=P(T-t),d=P(t);
        W score=offset;
        for (auto [h,v,x,n]:triples) {
            W prob=0,miss=0;
            for (int j=0;j<4;++j) {
                const W path=W(a[h][j])*d[j][v];
                prob+=path*d[j][x];
                if (h==v && h==x) for (int y=0;y<4;++y) if (y!=x) miss+=path*d[j][y];
            }
            // Small complements occur millions of times in a shared tail.
            const W z=(h==v && h==x && miss<.5L*bare[h][v]) ?
                  std::log1p(-miss/bare[h][v]):std::log(prob/bare[h][v]);
            score+=n*z;
        }
        if (!std::isfinite(score)) throw std::range_error("nonfinite marginal log score");
        return score;
    }
};

// This contains neither an extra history term nor a grid-cell correction.
// If scheduling or selecting X is state dependent, include the reverse minus
// forward log probability as log_selection. Structural self-loops stay outside.
struct MarginalTerms {
    long double delta_sequence,delta_exact,delta_cal,log_partner,log_time,log_selection;
    long double ratio() const {
        const auto r=delta_sequence+delta_exact+delta_cal+log_partner+log_time+log_selection;
        if (!std::isfinite(r)) throw std::range_error("nonfinite in-support MH");
        return r;
    }
    bool accept(long double logu) const {
        if (!(logu<0 && std::isfinite(logu))) throw std::domain_error("open uniform required");
        return logu<std::min(0.L,ratio());
    }
};
} // namespace b11
