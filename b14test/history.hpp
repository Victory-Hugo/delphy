#pragma once
#include "world.hpp"
namespace delphy::online {
auto graft(Proposal& z,double u,Engine& rng) -> Phylo_tree {
  auto& c=z.c;
  auto& w=c.w;
  int x=c.x,p=c.p,a=c.a,b=z.b;
  auto tree=c.t;
  auto change=[&](int h,int old_child,int replacement) {
    auto& n=tree.at(h);
    require(n.left_child()==old_child || n.right_child()==old_child,"external slot");
    n.children={n.left_child()==old_child?replacement:n.left_child(),
                n.right_child()==old_child?replacement:n.right_child()};
    tree.at(replacement).parent=h;
  };
  change(c.g,p,a);
  change(c.pa[b],b,p);
  tree.at(p).children={c.slot==0?x:b,c.slot==0?b:x};
  tree.at(p).t=-u;
  tree.at(b).parent=p;
  std::map<int,Row> changed;
  std::set<int> scope=z.main;
  for (const auto& [i,k]:z.all) {
    auto& row=changed[i];row=w.seq(i);
    for (int j:k) {row[j]=4;}
    scope.insert(i);scope.insert(tree.at(i).left_child());scope.insert(tree.at(i).right_child());
    auto& ev=tree.at(i).mutations;
    std::erase_if(ev,[&](const auto& m){return std::binary_search(k.begin(),k.end(),m.site);});
  }
  auto col=[&](int i)->const Row& {return changed.contains(i)?changed.at(i):w.seq(i);};
  Keys lifts;
  for (int i=c.pa[b];z.right.contains(i);i=c.pa[i]) {lifts.push_back(i);}
  require(lifts.size()==z.right.size(),"noncontiguous lifts");
  std::reverse(lifts.begin(),lifts.end());
  for (int i:lifts) {
    int h=c.pa[i];
    auto law=b11::JunctionTable(z.P(tree.at(i).t-tree.at(h).t),z.P(-tree.at(i).t));
    for (int j:z.right.at(i)) { changed.at(i)[j]=law(col(h)[j],4,col(x)[j]).draw(rng); }
  }
  auto junction=b11::JunctionTable(z.P(z.B.upper()-u),z.P(u));
  auto& v=changed[p];v.resize(w.size());
  const auto& parent=col(c.pa[b]);
  const auto& side=col(b);
  const auto& focal=col(x);
  for (int j=0;j<w.size();++j) { v[j]=junction(parent[j],side[j],focal[j]).draw(rng); }
  std::map<int,int> rare;
  std::vector<b11::TailSites> tail;
  for (int i=0;i<4;++i) {
    auto start=i?w.bounds[i-1]:V;
    auto exc=std::vector<int64_t>(w.excluded[i].begin(),w.excluded[i].end());
    for (const auto& r:b11::draw_tail(junction,i,b11::TailSites(start,w.bounds[i],exc),rng)) {
      require(rare.emplace(r.site,r.base).second,"duplicate rare label");
      exc.push_back(r.site);
    }
    std::ranges::sort(exc);
    tail.emplace_back(start,w.bounds[i],exc);
  }
  for (int i:scope) {
    auto& n=tree.at(i);
    const auto& src=col(n.parent);
    const auto& dst=col(i);
    auto& mask=n.missations;
    mask.from_states.clear();mask.intervals.clear();
    for (int j=0;j<V;) {
      if (dst[j]<4 || src[j]==4) {
        require(dst[j]==4 || src[j]<4,"unresolved endpoint");
        ++j;
      } else {
        auto lo=j;
        while (j<V && dst[j]==4 && src[j]<4) {
          if (src[j]!=w.ref[j]) {mask.from_states.emplace(j,real_seq_letter_from_index(src[j]));}
          ++j;
        }
        mask.intervals.insert({lo,j});
      }
    }
    bool main=z.main.contains(i);
    if (!main && !z.right.contains(i)) {continue;}
    Row from,to;
    Keys labels;
    auto append=[&](int j) {
      if (dst[j]<4) {
        require(src[j]<4,"bridge top");
        labels.push_back(w.label(j));from.push_back(src[j]);to.push_back(dst[j]);
      }
    };
    if (main) {
      n.mutations.clear();
      for (int j=0;j<w.size();++j) { append(j); }
      for (auto [k,base]:rare) {
        labels.push_back(k);
        from.push_back(n.parent==p?base:w.base(k));
        to.push_back(i==p?base:w.base(k));
      }
    } else {
      for (int j:z.right.at(i)) {append(j);}
    }
    auto top=tree.at(n.parent).t, length=n.t-top;
    auto store=[&](const b10::Jump& m,int k) {
      double t=top+m.elapsed;
      require(top<t && t<n.t,"bridge event boundary");
      n.mutations.push_back({real_seq_letter_from_index(m.from),k,real_seq_letter_from_index(m.to),t});
    };
    for (auto m:b10::draw_bridge(z.q,length,from,to,rng)) {store(m,labels.at(m.row));}
    if (main) {
      for (int k=0;k<4;++k) {
        for (auto m:b10::draw_same(z.q,length,k,tail[k].size(),rng)) {store(m,tail[k].physical(m.row));}
      }
    }
    sort_mutations(n.mutations);
  }
  return tree;
}
struct Density {
  Wide path=0,bridge=0,junction=0,bare=0;
  int events=0;
  auto hist() const -> Wide {return bridge+junction;}
};
auto log_transition(const Matrix& m,int a,int b) -> Wide {
  if (a==b) {
    Wide lost=0;
    for (int i=0;i<4;++i) {if (i!=a) {lost+=m[a][i];}}
    if (lost<.5L) {return std::log1p(-lost);}
  }
  return std::log(static_cast<Wide>(m[a][b]));
}
// Evaluate this tree as the history sampled conditional on its own attachment.
auto density(Proposal& z) -> Density {
  auto& c=z.c; auto& w=c.w; auto& t=c.t;
  auto score=Density{};
  auto age=-t.at(c.p).t;
  const auto& focal=w.seq(c.x);
  auto law=b11::JunctionTable(z.P(z.A.upper()-age),z.P(age));
  const auto& top=w.seq(c.g);
  const auto& side=w.seq(c.a);
  const auto& node=w.seq(c.p);
  for (int j=0;j<w.size();++j) {score.junction+=law(top[j],side[j],focal[j]).log_prob(node[j]);}
  for (int i=0;i<4;++i) {score.junction+=w.ordinary(i)*law(i,i,i).log_prob(i);}
  for (auto& [i,k]:z.left) {
    auto src=t.at(i).parent;
    auto row=b11::JunctionTable(z.P(t.at(i).t-t.at(src).t),z.P(-t.at(i).t));
    for (int j:k) {score.junction+=row(w.seq(src)[j],4,focal[j]).log_prob(w.seq(i)[j]);}
  }
  for (int i:{c.a,z.b}) {
    auto tr=z.P(-t.at(c.pa[i]).t);
    const auto& h=c.anchor(c.pa[i]);
    const auto& v=w.seq(i);
    int freq[4][4]{};
    for (int j=0;j<w.size();++j) {if (v[j]<4) {require(h[j]<4,"bare top");++freq[h[j]][v[j]];}}
    for (int a=0;a<4;++a) {
      freq[a][a]+=w.ordinary(a);
      for (int b=0;b<4;++b) {score.bare+=freq[a][b]*log_transition(tr,a,b);}
    }
  }
  auto active=z.main;
  for (const auto& [i,keys]:z.all) {active.insert(i);}
  for (auto i:active) {
    bool main=z.main.contains(i);
    int h=t.at(i).parent;
    const auto& src=w.seq(h);
    const auto& dst=w.seq(i);
    auto length=t.at(i).t-t.at(h).t;
    auto tr=z.P(length);
    int freq[4][4]{};
    auto add=[&](int k) {
      if (dst[k]<4) {require(src[k]<4,"invisible source");++freq[src[k]][dst[k]];}
    };
    if (main) {
      for (int j=0;j<w.size();++j) {add(j);}
      for (int j=0;j<4;++j) {freq[j][j]+=w.ordinary(j);}
    } else if (z.left.contains(i)) {
      for (int j:z.left.at(i)) {require(dst[j]<4,"lift lost");add(j);}
    }
    Wide norm=0,g=0;
    for (int a=0;a<4;++a) {
      for (int b=0;b<4;++b) {
        g+=static_cast<Wide>(freq[a][b])*length*z.q[a][a];
        norm+=freq[a][b]*log_transition(tr,a,b);
      }
    }
    auto endpoint=src;
    for (const auto& m:t.at(i).mutations) {
      if (!main && !std::binary_search(z.all.at(i).begin(),z.all.at(i).end(),m.site)) {continue;}
      int k=w.rank(m.site),a=index_of(m.from),b=index_of(m.to);
      require(endpoint[k]==a && dst[k]!=4 && t.at(h).t<m.t && m.t<t.at(i).t,"path support");
      endpoint[k]=b;
      g+=std::log(static_cast<Wide>(z.q[a][b]))+(t.at(i).t-m.t)*(z.q[b][b]-z.q[a][a]);
      ++score.events;
    }
    if (main) {
      for (int j=0;j<w.size();++j) {require(dst[j]==4 || endpoint[j]==dst[j],"main endpoint");}
    } else {
      for (int j:z.all.at(i)) {require(dst[j]==4 || endpoint[j]==dst[j],"lift endpoint");}
    }
    score.path+=g;
    score.bridge+=g-norm;
  }
  require(std::abs(score.path-score.hist()-score.bare-z.A(age))<1.e-6L,"history identity");
  return score;
}
}  // namespace delphy::online
