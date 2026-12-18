#pragma once
#include "block.hpp"
namespace b15 {
struct Assignment {Bases s;Real w;};
inline std::vector<Assignment> assignments(const Eval& e,Bases s){
    s=e.masks(s);
    std::vector<Assignment> z;
    auto rec=[&](auto&& self,int k,Real w)->void{
        if(k==12){z.push_back({s,w});return;}
        int p=e.parent[k];
        if(p<0||s[k]==absent){self(self,k+1,w);return;}
        check(s[p]<4,"missing parent");
        if(s[k]!=hidden){self(self,k+1,w*e.T[k][s[p]][s[k]]);return;}
        for(int h=0;h<4;++h){s[k]=h;self(self,k+1,w*e.T[k][s[p]][h]);}
        s[k]=hidden;
    };
    rec(rec,1,1);
    std::sort(z.begin(),z.end(),[](const auto& a,const auto& b){return a.w<b.w;});
    return z;
}
// Sparse Fisher-Yates: rank i corresponds to the i-th unassigned physical site.
struct Pool {
    size_t left;
    std::map<size_t,size_t> swap;
    size_t at(size_t i)const{
        auto j=swap.find(i);return j==swap.end()?i:j->second;
    }
    size_t pop(RNG& rng){
        auto i=std::uniform_int_distribution<size_t>(0,left-1)(rng);
        auto old=at(i),last=at(--left);
        if(i!=left)swap[i]=last;
        swap.erase(left);return old;
    }
};
struct History {
    std::array<b15ctmc::Sparse,12> path; // physical labels, not local ranks
    Real raw=0,conditional=0,logL=0;
    size_t n_events=0,n_five=0;
    std::string u="?????",z="?????";
    Real error()const{return std::abs(raw-conditional-logL);}
};
using Watch=std::array<size_t,5>;
inline History history(const Eval& e,const Watch& watch,RNG& rng){
    History out;
    for(const auto& [pattern,site]:e.b.groups){
        if(!site.n())continue;
        auto options=assignments(e,pattern);
        Real total=0;
        for(auto& v:options)total+=v.w;
        auto norm=e.prune(pattern);check(std::abs(total/norm-1)<2.e-12L,"enumeration vs pruning");
        out.logL+=site.n()*std::log(norm);
        Pool pool{site.n(),{}};
        std::map<size_t,Bases> changes;
        Real rem=total;
        for(size_t i=0;i<options.size()&&pool.left;++i){
            auto& item=options[i];const auto& a=item.s;
            bool main=(i+1==options.size());
            check(item.w>0 && rem>0,"hidden probability");
            size_t n=main?pool.left:std::binomial_distribution<size_t>(pool.left,double(item.w/rem))(rng);
            rem-=item.w;if(!n)continue;
            out.conditional+=n*std::log(item.w/total);
            std::vector<size_t> subset;
            if(!main)for(size_t h=0;h<n;++h){
                auto col=site.at(pool.pop(rng));
                subset.push_back(col);check(changes.emplace(col,a).second,"duplicate site");
            }
            for(int k=1;k<12;++k){
                int p=e.parent[k];if(p<0||a[k]==absent)continue;
                double len=e.age[p]-e.age[k];
                auto paths=b15ctmc::sample(e.b.q,len,a[p],a[k],n,rng);
                auto d=b15ctmc::score(e.b.q,len,a[p],a[k],n,paths);
                out.raw+=d.raw;out.conditional+=d.conditional;
                for(auto& [j,v]:paths){
                    auto col=main?site.at(pool.at(j)):subset.at(j);
                    out.n_events+=v.size();
                    if(std::find(watch.begin(),watch.end(),col)!=watch.end())out.n_five+=v.size();
                    check(out.path[k].emplace(col,std::move(v)).second,"duplicate path");
                }
            }
            if(main)pool.left=0;
        }
        check(!pool.left,"unassigned column");
        for(size_t h=0;h<watch.size();++h){
            auto col=watch[h];
            if(!std::binary_search(site.explicit_ids.begin(),site.explicit_ids.end(),col))continue;
            auto it=changes.find(col);
            const auto& x=(it==changes.end())?options.back().s:it->second;
            out.u[h]="ACGTN"[x[1]];out.z[h]="ACGTN"[x[5]];
        }
    }
    check(out.u.find('?')==std::string::npos && out.error()<2.e-6L,"path identity or watch");
    return out;
}
} // namespace b15
