#pragma once
#include <openssl/sha.h>
#include "frozen18.hpp"
namespace delphy::online {
using Timer=std::chrono::steady_clock;
auto digest(const std::string& s) -> std::string {
  unsigned char d[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(s.data()),s.size(),d);
  std::ostringstream out;
  for (auto x:d) {out<<std::setfill('0')<<std::setw(2)<<std::hex<<int(x);}
  return out.str();
}
auto physical(const Phylo_tree& t) -> std::string {
  std::ostringstream out;
  out<<std::hexfloat<<t.root<<' ';
  for (auto a:t.ref_sequence) {out.put(static_cast<char>('A'+index_of(a)));}
  for (auto i:index_order_traversal(t)) {
    const auto& n=t.at(i);
    out<<'|'<<i<<' '<<n.parent<<' '<<n.t<<' '<<n.t_min<<' '<<n.t_max<<' '<<std::quoted(n.name);
    if (!n.is_tip()) {out<<' '<<n.left_child()<<' '<<n.right_child();}
    for (auto m:n.mutations) {out<<" M "<<index_of(m.from)<<' '<<m.site<<' '<<index_of(m.to)<<' '<<m.t;}
    for (auto [a,b]:n.missations.intervals) {out<<" I "<<a<<' '<<b;}
    auto sorted=std::map<int,int>{};
    for (auto [j,a]:n.missations.from_states) {sorted[j]=index_of(a);}
    for (auto [j,a]:sorted) {out<<" F "<<j<<' '<<a;}
  }
  return digest(out.str());
}
struct Outcome {
  int x=-1,a=-1,b=-1,before=-1,trial=-1,after=-1,added=0,removed=0,lift=0,shared=0;
  std::string status="self",reason="NA",prior_pos,final_pos;
  double select=0,clock=0,history=0,refresh=0,total=0,t=0,u=0;
  Wide logu=0,ell=0,seq=0,coal=0,cal=0,lq=0,lg=0,rev=0,eg=0,ec=0,ea=0,expl=0,oldhist=0,newhist=0,dg=0;
  double cell_corr=0;
  bool verified=false;
  auto write(std::ostream& f,int pair,int cycle) const -> void {
    auto label=[](int k){return k<0?std::string{"NA"}:std::to_string(k);};
    f<<pair<<'\t'<<cycle<<'\t'<<x<<'\t'<<status<<'\t'<<reason<<'\t'<<label(a)<<'\t'<<label(b)<<'\t'
     <<before<<'\t'<<label(trial)<<'\t'<<after<<'\t';
    if (status=="self") { f<<"NA\tNA\tNA\tNA\tNA\tNA\tNA"; }
    else {f<<seq<<'\t'<<coal<<'\t'<<cal<<'\t'<<lq<<'\t'<<lg<<'\t'<<ell<<'\t'<<logu;}
    f<<'\t'<<total<<'\t'<<select<<'\t'<<clock<<'\t'<<history<<'\t'<<refresh<<'\t'<<prior_pos<<'\t'<<final_pos
     <<'\t'<<t<<'\t'<<u<<'\t'<<verified<<'\t'<<rev<<'\t'<<eg<<'\t'<<ec<<'\t'<<ea<<'\t'<<expl
     <<'\t'<<oldhist<<'\t'<<newhist<<'\t'<<dg<<'\t'<<cell_corr<<'\t'<<lift<<'\t'<<shared<<'\t'<<added<<'\t'<<removed<<'\n';
    f.flush();
  }
};
struct Control {
  ::b18::Frozen priority18;
  const Panel& panel;
  Engine select;
  uint64_t seed;
  bool enabled=false,audit=false,lazy=false;
  int calls=0,batches=0,force_batch=-1,force_update=-1,fail=0;
  bool last_batch=false,natural_batch=false;
  double correction=0;
  std::string boundary;
  Outcome result;
  Control(const Panel& p,uint64_t s):panel(p),select(s),seed(s){}
};
inline Control* ctrl=nullptr;
inline constexpr const char* event_header=
 "pair\tcycle\tx\tstatus\treason\told\ttarget\tbefore_M\tcandidate_M\tafter_M\tdseq\tdcoal\tdcal\tlogq\tlogg\tell\tlogu\toperator_s"
 "\tselection_s\tintegration_s\tpaths_s\tcache_s\tpre_pos\tpost_pos\told_age\tnew_age\tverified\treverse_sum\tpath_error"
 "\tcoal_error\tcal_error\texplicit\told_hist\tnew_hist\tdelta_G\tdelta_corr\tlift_keys\tshared_keys\tnew_tail\tlost_tail\n";
auto equivalent(Cut& a,Cut& b,const Proposal& fwd,const Proposal& back) -> void {
  require(a.x==b.x && a.p==b.p && a.slot==b.slot && a.pa==b.pa &&
          a.ages==b.ages && a.t.root==b.t.root && fwd.left==back.right && fwd.right==back.left,"reverse skeleton");
  auto slots=[](const Cut& c,int i) {
    auto l=c.t.at(i).left_child(),r=c.t.at(i).right_child();
    return std::pair{l==c.p?c.a:l,r==c.p?c.a:r};
  };
  for (auto i:index_order_traversal(a.t)) {
    if (i==a.p) {continue;}
    const auto& v=a.t.at(i);
    const auto& u=b.t.at(i);
    require(v.name==u.name && v.t==u.t && v.is_tip()==u.is_tip() &&
            (v.is_tip() || slots(a,i)==slots(b,i)),"outside attachment");
    if (!fwd.main.contains(i)) {
      if (!fwd.all.contains(i)) {require(u.mutations==v.mutations,"outside event");}
      else {
        auto fixed=[&](const auto& n) {
          auto m=n.mutations;
          const auto& k=fwd.all.at(i);
          std::erase_if(m,[&](const auto& e){return std::binary_search(k.begin(),k.end(),e.site);});
          return m;
        };
        require(fixed(u)==fixed(v),"outside lift");
      }
    }
  }
  for (int i:{a.x,a.a,b.a}) {
    const auto& r=a.w.seq(i);const auto& s=b.w.seq(i);
    require(std::equal(r.begin(),r.begin()+V,s.begin()),"observed data");
    for (int k=V;k<b.w.size();++k) {require(s[k]==b.w.base(b.w.label(k)),"physical tail");}
  }
  for (int v:{a.a,b.a}) {
    for (int i=a.pa[v];;i=a.pa[i]) {
      const auto& l=a.anchor(i);const auto& r=b.anchor(i);
      require(std::equal(l.begin(),l.begin()+V,r.begin()),"skeleton anchor");
      if (i==a.t.root) {break;}
    }
  }
}
}  // namespace delphy::online
