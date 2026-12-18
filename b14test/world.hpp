#pragma once
#include "b11_clock.hpp"
#include "b11_junction.hpp"
#include "b11_marginal.hpp"
#include "b11_partner.hpp"
#include "b10_bridge.hpp"
#include "b10_kingman.hpp"
#include <set>
#include <map>
#include <bit>
#include <numeric>

namespace delphy::online {
using Row = std::vector<std::uint8_t>;
using Keys = std::vector<int>;
using Lift = std::map<int,Keys>;
using Wide = long double;
using Engine = std::mt19937_64;
using Tail = std::array<int,4>;
using Matrix = b11::RateMatrix;
constexpr int V = 66315;
constexpr int L = 8884876;

auto number_id(const std::string& name) -> int {
  auto pos = name.find('_');
  require(pos!=std::string::npos,"missing tip identifier");
  return std::stoi(name.substr(pos+1));
}
auto elapsed(std::chrono::steady_clock::time_point start) -> double {
  return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
}
auto generator(const Global_evo_model& evo) -> Matrix {
  const auto& m = evo.partition_evo_model.at(0);
  Matrix q{};
  for (auto i : k_all_real_seq_letters) {
    for (auto j : k_all_real_seq_letters) { q[index_of(i)][index_of(j)]=m.mu*m.q_ab[i][j]; }
  }
  return q;
}
struct Columns {
  const Phylo_tree& tree;
  Tail bounds{};
  Keys extra;
  std::array<Keys,4> excluded;
  std::map<int,Row> cache;
  Row ref;
  explicit Columns(const Phylo_tree& t, Tail sizes, const Keys& also={}) : tree(t),extra(also) {
    auto start=V;
    for (int i=0;i<4;++i) {
      bounds[i]=start+sizes[i];
      for (;start<bounds[i];++start) {
        if (index_of(t.ref_sequence.at(start))!=i) { extra.push_back(start); }
      }
    }
    require(start==L && t.num_sites()==L,"column count");
    for (auto i : index_order_traversal(t)) {
      for (const auto& m : t.at(i).mutations) { if (m.site>=V) { extra.push_back(m.site); } }
    }
    std::ranges::sort(extra);
    extra.erase(std::unique(extra.begin(),extra.end()),extra.end());
    for (auto k:extra) { excluded.at(base(k)).push_back(k); }
    ref.resize(V+extra.size());
    for (int j=0;j<size();++j) { ref[j]=index_of(t.ref_sequence.at(label(j))); }
  }
  auto base(int site) const -> int { return std::upper_bound(bounds.begin(),bounds.end(),site)-bounds.begin(); }
  auto size() const -> int {return V+static_cast<int>(extra.size());}
  auto label(int j) const -> int {return j<V ? j : extra.at(j-V);}
  auto rank(int k) const -> int {
    if (k<V) { return k; }
    auto it=std::lower_bound(extra.begin(),extra.end(),k);
    require(it!=extra.end() && *it==k,"unmapped event");
    return V+(it-extra.begin());
  }
  auto ordinary(int i) const -> int {return bounds[i]-(i==0?V:bounds[i-1])-static_cast<int>(excluded[i].size());}
  auto extend(int i, Row& row) const -> void {
    const auto& n=tree.at(i);
    for (auto [lo,hi] : n.missations.intervals) {
      require(lo>=0 && lo<hi && hi<=V,"invalid missing range");
      for (int j=lo;j<hi;++j) {
        auto it=n.missations.from_states.find(j);
        auto b=it==n.missations.from_states.end()?ref[j]:index_of(it->second);
        require(row[j]==b,"mask parent base");
        row[j]=4;
      }
    }
    auto last=i==tree.root?-std::numeric_limits<double>::infinity():tree.at_parent_of(i).t;
    for (auto m:n.mutations) {
      int j=rank(m.site);
      require(row[j]==index_of(m.from) && m.from!=m.to,"event continuity");
      if (i!=tree.root) { require(m.t>=last && m.t>tree.at_parent_of(i).t && m.t<n.t,"event time"); }
      last=m.t;
      row[j]=index_of(m.to);
    }
  }
  auto seq(int i) -> const Row& {
    if (auto it=cache.find(i);it!=cache.end()) {return it->second;}
    auto data=(i==tree.root ? ref : seq(tree.at(i).parent));
    extend(i,data);
    return cache.emplace(i,std::move(data)).first->second;
  }
};
struct Fingerprint {
  std::vector<std::array<uint64_t,3>> data;
  explicit Fingerprint(const Row& r) : data((V+63)/64) {
    for (int i=0;i<V;++i) {
      uint64_t bit=uint64_t{1}<<(i%64);
      auto& a=data[i/64];
      if (r[i]!=4) { a[0]|=bit; }
      if (r[i]&1) { a[1]|=bit; }
      if (r[i]&2) { a[2]|=bit; }
    }
  }
  auto distance(const Fingerprint& b) const -> int {
    int d=0;
    for (size_t i=0;i<data.size();++i) {
      const auto& x=data[i];const auto& y=b.data[i];
      d+=std::popcount(x[0]&y[0]&((x[1]^y[1])|(x[2]^y[2])));
    }
    return d;
  }
};
struct Panel {
  Tail sizes;
  Keys eligible;
  std::map<int,int> id,node;
  std::map<int,Fingerprint> tips;
  Panel(const Phylo_tree& t,const Calibration_set& groups,Tail count) : sizes(count) {
    std::set<std::string> forbidden;
    for (const auto& g:groups.calibrations) {
      require(g.require_monophyly && !g.all_tips,"calibration mode");
      forbidden.insert(g.taxa.begin(),g.taxa.end());
    }
    Columns w(t,sizes);
    auto walk=[&](auto&& self,int i,Row row)->void {
      w.extend(i,row);
      auto& n=t.at(i);
      if (n.is_tip()) {
        require(n.t==0,"tip date");
        int label=number_id(n.name);
        require(node.emplace(label,i).second,"duplicate tip");
        id.emplace(i,label);
        for (int j=V;j<w.size();++j) {require(row[j]==w.base(w.label(j)),"tail observation");}
        if (!forbidden.contains(n.name)) {
          eligible.push_back(i);
          tips.emplace(i,Fingerprint(row));
        }
      } else {
        self(self,n.left_child(),row);self(self,n.right_child(),std::move(row));
      }
    };
    walk(walk,t.root,w.ref);
    require(id.size()==1043 && eligible.size()==659,"unexpected eligibility");
    std::ranges::sort(eligible,[&](int i,int j){return id.at(i)<id.at(j);});
  }
  auto sibling(const Phylo_tree& t,int x) const -> int {return t.at_parent_of(x).sibling_of(x);}
  auto position(const Phylo_tree& t) const -> std::string {
    auto v=sibling(t,node.at(63));
    if (id.contains(v) && (id.at(v)==724 || id.at(v)==173)) {return std::to_string(id.at(v));}
    return "other";
  }
};
struct Cut {
  Columns& w;
  const Phylo_tree& t;
  const Panel& panel;
  int x,p,a,g,slot;
  Keys pa;
  std::map<int,Row> skeleton;
  std::vector<double> ages;
  std::vector<b11::PartnerTip> legal;
  explicit Cut(Columns& cols,const Panel& s,int tip) :
      w(cols),t(cols.tree),panel(s),x(tip),p(t.at(x).parent),a(s.sibling(t,x)),
      g(t.at(p).parent),slot(t.at(p).left_child()==x?0:1),pa(t.size()) {
    require(p!=t.root && t.at(a).is_tip() && s.tips.contains(a),"invalid cut");
    for (auto i:index_order_traversal(t)) {
      pa[i]=t.at(i).parent;
      if (!t.at(i).is_tip() && i!=p) {ages.push_back(-t.at(i).t);}
    }
    pa[a]=g; pa[x]=pa[p]=-1;
    for (int i:s.eligible) {
      if (i!=x && -t.at(pa[i]).t>0.) {legal.push_back({i,pa[i],s.tips.at(x).distance(s.tips.at(i))});}
    }
    // Only ancestors of the suppressed junction can lose visibility.
    int prev=p;
    for (int i=g;i!=t.root;prev=i,i=pa[i]) {
      const auto& other=w.seq(t.at(i).sibling_of(prev));
      const auto& down=prev==p ? w.seq(a) : skeleton.at(prev);
      auto data=w.seq(i);
      for (int j=0;j<V;++j) { if (other[j]==4 && down[j]==4) {data[j]=4;} }
      skeleton.emplace(i,std::move(data));
    }
  }
  auto anchor(int i) -> const Row& { return skeleton.contains(i)?skeleton.at(i):w.seq(i); }
  auto arm(int v,Lift& lift) -> b11::PatternCounts {
    const auto& focal=w.seq(x);
    const auto& end=w.seq(v);
    const auto& top=anchor(pa[v]);
    b11::PatternCounts c;
    for (int j=0;j<w.size();++j) {
      if (focal[j]<4 && end[j]==4) {
        auto h=pa[v];
        while (h!=t.root && anchor(h)[j]==4) {lift[h].push_back(j);h=pa[h];}
        c.site(anchor(h)[j],4,focal[j],1,-t.at(h).t);
      } else {c.site(top[j],end[j],focal[j]);}
    }
    for (int i=0;i<4;++i) {if (w.ordinary(i)) {c.site(i,i,i,w.ordinary(i));}}
    require(c.total()==L,"pattern weights");
    return c;
  }
};
struct Proposal {
  Cut& c;
  int b;
  Matrix q;
  b11::Transition P;
  b11::SkeletonHazard hazard;
  Lift left,right,all;
  b11::LocalScore A,B;
  b11::Clock ca,cb;
  std::set<int> main;
  Proposal(Cut& cut,int target,const Matrix& matrix,const Skygrid_pop_model& sky) :
      c(cut),b(target),q(matrix),P(q),hazard(c.ages,sky.x(),sky.gamma()),
      A(P,-c.t.at(c.g).t,c.arm(c.a,left)),B(P,-c.t.at(c.pa[b]).t,c.arm(b,right)),
      ca(A.upper(),hazard.cuts(),[&](double t){return A(t)+hazard.relative(t);}),
      cb(B.upper(),hazard.cuts(),[&](double t){return B(t)+hazard.relative(t);}),
      main{c.x,c.p,c.a,b} {
    all=left;
    for (const auto& [i,k]:right) {
      auto& a=all[i];a.insert(a.end(),k.begin(),k.end());std::ranges::sort(a);
      a.erase(std::unique(a.begin(),a.end()),a.end());
    }
  }
  auto terms(double t,double u,const b11::PartnerProposal& partner) const -> b11::MarginalTerms {
    return {B(u)-A(t),hazard.relative(u)-hazard.relative(t),0.,partner.log_q_ratio,ca.logq(t)-cb.logq(u),0.};
  }
};
}  // namespace delphy::online
