#pragma once
#include "selector.hpp"
#include "histories.hpp"
namespace b15 {
// This adapter expects a fixed exterior from the caller. Physical column order
// and leaf-key order are not interchangeable. Unused slots remain -1.
struct Mapping {
    delphy::b15::Block block;
    std::array<int,12> node;
    int r,mask;
    Mapping(const delphy::b15::Layout& x,int j,delphy::b15::Extension ext)
        :block(x.block(j,ext)),r(-1),mask(0){
        node.fill(-1);node[0]=block.p;node[1]=block.u;node[2]=j;
        for(int k=3;k<=5;++k){
            int a=node[k]=block.roots[k-3];
            if(a==block.outside)r=5-k;
            if(std::find(block.expand.begin(),block.expand.end(),a)==block.expand.end())continue;
            mask|=1<<(k-3);
            node[k*2]=x.nodes()[a].child[0];node[k*2+1]=x.nodes()[a].child[1];
        }
        check(r>=0,"outside subtree");
    }
    void match(const delphy::b15::Layout& x,const Block& b)const{
        check(b.mask==mask,"incorrect expansion");
        for(int k=0;k<12;++k)if(node[k]>=0)
            check(b.age[k]==x.nodes().at(node[k]).age,"wrong node age or label order");
    }
};
struct Candidate {
    delphy::b15::Layout layout;
    Mapping map;
    History sample;
    Real ell,logu;
    bool accepted;
};
inline Candidate propose_split(const delphy::b15::Layout& tree,int j,const Block& b,
                         delphy::b15::Extension ext,const Watch& watch,RNG& rng,RNG& accept,RNG& paths){
    Mapping old(tree,j,ext);
    old.match(tree,b);
    Proposal q(b);
    auto [r,t]=q.draw(rng);
    auto changed=tree.rewire(j,old.node[outer(r)],t);
    Mapping back(changed,j,ext);
    check(back.r==r&&back.node==old.node&&back.mask==old.mask,"asymmetric root map");
    auto rollback=changed.rewire(j,old.block.outside,b.age[2]);
    check(tree.nodes()==rollback.nodes(),"slot round trip");
    auto w=b;w.age[2]=t;
    back.match(changed,w);
    auto now=Eval(b,r,t);
    auto sample=history(now,watch,paths);
    // Draw is conditional on preserved boundary. Actual old histories do not enter this ratio.
    Real ratio=now.weight()-Eval(b,old.r,b.age[2]).weight()
             +Proposal(w).logq(old.r,b.age[2])-q.logq(r,t)
             +std::log(back.block.probability)-std::log(old.block.probability);
    Real lu=std::log1p(-u01(accept));
    return {std::move(changed),back,std::move(sample),ratio,lu,lu<std::min(0.L,ratio)};
}
inline Candidate propose(const delphy::b15::Layout& tree,int j,const Block& b,
                         delphy::b15::Extension ext,const Watch& watch,RNG& rng){
    return propose_split(tree,j,b,ext,watch,rng,rng,rng);
}
} // namespace b15
