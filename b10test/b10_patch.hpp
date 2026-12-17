#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <istream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b10 {
inline void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
inline void token(std::istream& in, const char* expected) {
    std::string got;
    if (!(in >> got) || got != expected) throw std::runtime_error(std::string("expected ")+expected);
}
struct Event {
    int from, site, to;
    double t;
    bool operator==(const Event&) const = default;
};
struct Miss {
    std::set<std::pair<int,int>> intervals;
    std::map<int,int> from_states;
    bool operator==(const Miss&) const = default;
};
struct Node {
    int parent;
    std::array<int,2> children;
    double t;
    std::vector<Event> mutations;
    Miss missations;
    bool operator==(const Node&) const = default;
};
struct Patch {
    int rep, x, p, a, b, before, after;
    double dg, dc;
    std::map<int,Node> nodes;
};
inline double number(std::istream& in) {
    std::string s; in>>s;
    std::size_t used=0;
    const double x=std::stod(s,&used);
    require(used==s.size() && !std::isnan(x),"invalid time");
    return x;
}
inline void body(std::istream& in,Node& v,int m,int width,int nf,int L,int V) {
    require(m>=0 && width>=0 && width<=V && nf>=0 && nf<=width,"invalid counts");
    for (int j=0;j<m;++j) {
        token(in,"M");
        int a,k,b;
        require(bool(in>>a>>k>>b) && k>=0 && k<L && a>=0 && a<4 && b>=0 && b<4 && a!=b,"mutation");
        v.mutations.push_back({a,k,b,number(in)});
    }
    int start=0;
    for (;width>0;) {
        token(in,"I");
        int l,r;
        require(bool(in>>l>>r) && start<=l && l<r && r<=V && r-l<=width,"mask");
        v.missations.intervals.emplace(l,r);
        width-=r-l;
        start=r;
    }
    for (int j=0;j<nf;++j) {
        token(in,"F");
        int k,b;
        require(bool(in>>k>>b) && k>=0 && k<V && b>=0 && b<4 &&
                v.missations.from_states.emplace(k,b).second,"from_state");
    }
}
inline Patch read_patch(std::istream& in,int n,int L,int V) {
    token(in,"B10PATCH");
    Patch z{};
    int count;
    require(bool(in>>z.rep>>z.x>>z.p>>z.a>>z.b>>z.before>>z.after>>z.dg>>z.dc>>count)
        && count>=4 && count<=n && z.before>=0 && z.after>=0 &&
        std::isfinite(z.dg) && std::isfinite(z.dc),"patch header");
    for (int k=0;k<count;++k) {
        token(in,"N");
        Node v{};
        int i,m,w,nf;
        require(bool(in>>i>>v.parent>>v.children[0]>>v.children[1]>>v.t>>m>>w>>nf)
           && i>=0 && i<n && std::isfinite(v.t),"patch node");
        body(in,v,m,w,nf,L,V);
        require(z.nodes.emplace(i,std::move(v)).second,"duplicate node");
    }
    token(in,"end");
    const std::set<int> key{z.x,z.p,z.a,z.b};
    require(key.size()==4,"invalid labels");
    for (int i:key) require(z.nodes.contains(i),"missing arm");
    return z;
}
// Only call on a detached candidate. Rebuild all derived quantities before use.
// Snapshot::tree in the B4 experiment uses the same parent/children layout.
// Supply [](int i){return real_seq_letter_from_index(i);} for the Delphy tree.
template<class Tree,class Letter>
void apply_detached(Tree& detached,const Patch& patch,Letter letter) {
    for (const auto& [i,node]:patch.nodes) {
        auto& v=detached.at(i);
        v.parent=node.parent;
        v.children={node.children[0],node.children[1]};
        v.t=node.t;
        v.mutations.clear();
        for (const auto& e:node.mutations)
            v.mutations.push_back({letter(e.from),e.site,letter(e.to),e.t});
        v.missations.intervals.clear();
        v.missations.from_states.clear();
        for (auto [l,r]:node.missations.intervals) v.missations.intervals.insert({l,r});
        for (auto [s,a]:node.missations.from_states) v.missations.from_states.emplace(s,letter(a));
    }
}
} // namespace b10
