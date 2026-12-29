#pragma once
// Rooted local block. Day units. Slot 0 is the exterior parent; slot 1 = U, 2 = J,
// 3..5 are the three roots, 6..11 are their optional pairs of tips.
#include "ctmc.hpp"
#include <array>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <set>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>
#include <limits>
#include <functional>
#include <string>
namespace b15 {
using b15ctmc::Matrix;
using Real=long double;
using RNG=std::mt19937_64;
using Bases=std::array<int,12>;
using Ages=std::array<double,12>;
constexpr int absent=4,hidden=5;
inline void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
inline int outer(int r){check(r>=0 && r<3,"bad resolution");return 5-r;}
inline double u01(RNG& g){return std::generate_canonical<double,53>(g);}
inline Real lse(Real a,Real b){
    if(a<b)std::swap(a,b);
    return !std::isfinite(b)?a:a+std::log1p(std::exp(b-a));
}
// Each pattern has explicit physical columns plus an optional run of default
// tail columns. Holes must exclude every explicit label, even of another pattern.
struct Sites {
    std::vector<size_t> explicit_ids,holes;
    size_t start=0,count=0;
    size_t n()const{return explicit_ids.size()+count-holes.size();}
    size_t at(size_t j)const{
        check(j<n(),"site rank");
        if(j<explicit_ids.size())return explicit_ids[j];
        j-=explicit_ids.size();
        return start+j+(std::upper_bound(holes.begin(),holes.end(),j)-holes.begin());
    }
};
struct Sky {
    std::vector<double> cuts,knots,gamma,events;
    std::vector<Real> hazard,area;
    Real logN(double t)const{
        auto i=std::lower_bound(knots.begin(),knots.end(),-t)-knots.begin();
        return gamma[std::min<size_t>(i,gamma.size()-1)];
    }
    void prepare(){
        check(!knots.empty() && gamma.size()==knots.size() && knots.back()<=0,"grid");
        for(size_t i=0;i<knots.size();++i)check(std::isfinite(gamma[i]) && std::isfinite(knots[i]) && (!i||knots[i-1]<knots[i]),"grid order");
        check(!events.empty() && *std::min_element(events.begin(),events.end())>0,"events");
        std::sort(events.begin(),events.end()); cuts=events;cuts.push_back(0);
        for(double v:knots)cuts.push_back(-v);
        std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
        area.clear();hazard.clear();
        for(size_t i=0;i<cuts.size();++i){
            auto age=cuts[i];
            auto k=1+(events.end()-std::upper_bound(events.begin(),events.end(),age));
            area.push_back(i?area.back()+hazard.back()*(age-cuts[i-1]):0.L);
            hazard.push_back(k*std::exp(-logN(age)));
        }
    }
    Real prior(double t)const{
        auto i=std::upper_bound(cuts.begin(),cuts.end(),t)-cuts.begin()-1;
        return -logN(t)-area[i]-hazard[i]*(t-cuts[i]);
    }
    Real full(double t)const{
        auto all=events;all.insert(std::upper_bound(all.begin(),all.end(),t),t);
        auto xs=cuts;xs.insert(std::upper_bound(xs.begin(),xs.end(),t),t);
        Real l=0;
        for(auto v:all)l-=logN(v);
        for(size_t i=1;i<xs.size();++i){
            double x=xs[i-1],y=xs[i];
            Real k=1+(all.end()-std::upper_bound(all.begin(),all.end(),x));
            l-=k*(k-1)/2*(y-x)*std::exp(-logN(x));
        }
        return l;
    }
};
struct Block {
    Ages age{};
    Matrix q{};
    Sky sky;
    int mask=0;
    std::map<Bases,Sites> groups;
    double lo(int r)const{
        double a=0;
        for(int k=3;k<=5;++k)if(outer(r)!=k)a=std::max(a,age[k]);
        return a;
    }
    bool expanded(int k)const{return mask&(1<<(k-3));}
    Bases exterior(Bases s)const{
        s[1]=s[2]=hidden;
        for(int k=3;k<=5;++k){
            if(!expanded(k)){s[k*2]=s[k*2+1]=absent;continue;}
            bool missing=s[2*k]==absent && s[2*k+1]==absent;
            check((s[k]==absent)==missing,"noncanonical mask");
            s[k]=missing?absent:hidden;
        }
        return s;
    }
    std::vector<double> split(int r,int bins)const{
        double l=lo(r),h=age[1];
        std::vector<double> v{l,h};
        for(int j=1;j<bins;++j)v.push_back(l+(h-l)*j/bins);
        for(auto a:sky.cuts)if(l<a&&a<h)v.push_back(a);
        std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());
        return v;
    }
};
struct Eval {
    const Block& b;
    int r;
    Ages age;
    std::array<int,12> parent{};
    std::array<Matrix,12> T{};
    Eval(const Block& z,int mode,double t):b(z),r(mode),age(z.age){
        check(t>b.lo(r) && t<age[1],"illegal J time");
        age[2]=t;parent.fill(-1);parent[1]=0;parent[2]=1;
        for(int k=3;k<6;++k){
            parent[k]=(k==outer(r))?1:2;
            if(b.expanded(k))parent[2*k]=parent[2*k+1]=k;
        }
        for(int k=1;k<12;++k)if(parent[k]>=0){
            auto len=age[parent[k]]-age[k];check(len>0,"nonpositive length");
            T[k]=b15ctmc::transition(b.q,len);
        }
    }
    Bases masks(Bases s)const{
        bool mj=true;
        for(int k=3;k<=5;++k)if(parent[k]==2&&s[k]!=absent)mj=false;
        if(mj)s[2]=absent;
        if(mj&&s[outer(r)]==absent)s[1]=absent;
        check(s[0]!=absent||s[1]==absent,"missing exterior");
        return s;
    }
    Real prune(const Bases& fixed)const{
        const auto s=masks(fixed);
        if(s[1]==absent)return 1;
        std::array<std::array<Real,4>,12> work{};
        for(auto& v:work)v.fill(1);
        for(int k=11;k>=1;--k){
            int p=parent[k];if(p<0||s[k]==absent)continue;
            for(int a=0;a<4;++a){
                Real w=0;
                if(s[k]==hidden)for(int h=0;h<4;++h)w+=T[k][a][h]*work[k][h];
                else w=T[k][a][s[k]];
                work[p][a]*=w;
            }
        }
        check(work[0][s[0]]>0,"zero weight");
        return work[0][s[0]];
    }
    Real logL()const{
        Real a=0;
        for(const auto& g:b.groups)a+=g.second.n()*std::log(prune(g.first));
        return a;
    }
    Real weight()const{return logL()+b.sky.prior(age[2]);}
};
struct Segment {int r;double a,b;Real mass;};
struct Proposal {
    std::vector<Segment> seg;
    std::array<Real,3> prob{};
    explicit Proposal(const Block& b,int bins=48,Real eps=.05L){
        check(bins>0&&eps>0&&eps<=1,"invalid proposal");
        Real z=-INFINITY;
        for(int r=0;r<3;++r){
            auto v=b.split(r,bins);
            for(size_t j=1;j<v.size();++j){
                double a=v[j-1],c=v[j];
                Real logm=Eval(b,r,std::midpoint(a,c)).weight()+std::log(c-a);
                z=lse(z,logm);seg.push_back({r,a,c,logm});
            }
        }
        Real sum=0;
        for(auto& s:seg){
            s.mass=(1-eps)*std::exp(s.mass-z)+eps*(s.b-s.a)/(3*(b.age[1]-b.lo(s.r)));
            sum+=s.mass;
        }
        for(auto& s:seg){s.mass/=sum;prob[s.r]+=s.mass;}
    }
    Real logq(int r,double t)const{
        for(const auto& s:seg)if(r==s.r && s.a<=t && t<s.b)return std::log(s.mass/(s.b-s.a));
        throw std::runtime_error("outside proposal");
    }
    std::pair<int,double> draw(RNG& rng)const{
        Real u=u01(rng);
        for(auto& s:seg){
            if(u<s.mass){
                double t=s.a+(s.b-s.a)*u01(rng);
                check(s.a<t&&t<s.b,"floating-point endpoint in draw");return {s.r,t};
            }
            u-=s.mass;
        }
        throw std::runtime_error("proposal mass rounding");
    }
};
} // namespace b15
