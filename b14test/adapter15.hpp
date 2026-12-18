#pragma once

#include "move.hpp"

namespace delphy::test15 {
namespace math = ::b15;
namespace sel = delphy::b15;

using Mapping = math::Mapping;
using Layout = sel::Layout;
using Columns = online::Columns;
using Bases = math::Bases;
using Real = math::Real;

auto layout(const Phylo_tree& t, const Calibration_set& cal, const std::vector<int>& targets, double rho) -> Layout {
  auto names = std::map<std::string,int>{};
  auto v = std::vector<sel::Node>(std::ssize(t));
  for (auto i : index_order_traversal(t)) {
    const auto& a = t.at(i);
    auto& x = v[i];
    x.parent = a.parent;
    x.age = -a.t;
    if (a.is_tip()) {
      require(a.t == 0. && names.emplace(a.name,i).second, "tip time or label");
    } else {
      x.child = {a.left_child(),a.right_child()};
    }
  }
  auto key = uint64_t{};
  for (const auto& [name,i] : names) { v[i].leaf_key = ++key; }
  require(std::ssize(cal.calibrations) == std::ssize(targets), "calibration count");
  auto hard = std::set<int>{};
  for (auto k = 0; k < std::ssize(targets); ++k) {
    const auto& g = cal.calibrations[k];
    require(g.require_monophyly && not g.all_tips, "only fixed hard anchor sets supported");
    auto pending = std::set<std::string>{g.taxa.begin(),g.taxa.end()};
    auto check = [&](auto&& self, int i) -> void {
      const auto& a = t.at(i);
      if (a.is_tip()) {
        require(pending.erase(a.name) == 1, "hard clade has foreign leaf");
      } else {
        self(self,a.left_child());
        self(self,a.right_child());
      }
    };
    check(check,targets[k]);
    require(pending.empty(), "hard clade incomplete");
    hard.insert(targets[k]);
  }
  return Layout{std::move(v),{hard.begin(),hard.end()},rho};
}

struct Frame {
  Mapping map;
  Columns w;
  math::Block b;
  std::array<const online::Row*,12> row{};

  auto site(int j) const -> Bases {
    auto s = Bases{};
    s.fill(math::absent);
    for (auto k = 0; k < 12; ++k) { if (row[k]) { s[k] = row[k]->at(j); } }
    return s;
  }

  Frame(const Phylo_tree& t, online::Tail sizes, const Global_evo_model& evo, const Skygrid_pop_model& sky,
        const Layout& x, int j, sel::Extension ext) : map{x,j,ext}, w{t,sizes} {
    b.mask = map.mask;
    b.q = online::generator(evo);
    b.sky.knots = sky.x();
    b.sky.gamma = sky.gamma();
    for (auto v : index_order_traversal(t)) {
      if (v != j && not t.at(v).is_tip()) { b.sky.events.push_back(-t.at(v).t); }
    }
    b.sky.prepare();
    for (auto k = 0; k < 12; ++k) {
      if (auto i = map.node[k]; i >= 0) {
        b.age[k] = -t.at(i).t;
        row[k] = &w.seq(i);
      }
    }
    for (auto l = 0; l < w.size(); ++l) {
      b.groups[b.exterior(site(l))].explicit_ids.push_back(w.label(l)+1);
      if (l) { require(w.label(l) > w.label(l-1), "duplicate physical label"); }
    }
    auto start = online::V;
    for (auto c = 0; c < 4; ++c) {
      auto s = Bases{};
      s.fill(c);
      auto& group = b.groups[b.exterior(s)];
      group.start = start + 1;
      group.count = sizes[c];
      for (auto l : w.excluded[c]) { group.holes.push_back(l - start - group.holes.size()); }
      require(group.count-group.holes.size() == static_cast<size_t>(w.ordinary(c)), "tail holes");
      start += sizes[c];
    }
    auto coverage = size_t{};
    for (const auto& [s,g] : b.groups) { coverage += g.n(); }
    require(coverage == static_cast<size_t>(t.num_sites()), "physical column coverage");
    map.match(x,b);
  }

  // Reconstruct the conditional density from the actual annotated branches.
  // For a fixed internal assignment, p(states | exterior) = product(T) / L.
  auto score() const -> math::History {
    auto e = math::Eval{b,map.r,b.age[2]};
    auto out = math::History{};
    using Key = std::array<int,3>;
    auto counts = std::map<Key,size_t>{};
    auto streams = std::map<Key,b15ctmc::Sparse>{};
    auto observed = std::map<Bases,size_t>{};
    for (auto l = 0; l < w.size(); ++l) { ++observed[site(l)]; }
    for (auto a = 0; a < 4; ++a) {
      auto s = Bases{};
      for (auto k = 0; k < 12; ++k) { s[k] = row[k] ? a : math::absent; }
      observed[s] += w.ordinary(a);
    }
    for (const auto& [s,n] : observed) {
      auto fixed = b.exterior(s);
      auto masked = e.masks(fixed);
      auto norm = e.prune(fixed);
      auto log_joint = Real{};
      for (auto k = 1; k < 12; ++k) {
        auto h = e.parent[k];
        if (h < 0) { continue; }
        require((s[k] == math::absent) == (masked[k] == math::absent), "internal mask");
        if (s[k] == math::absent) { continue; }
        require(s[h] < 4 && s[k] < 4, "missing parent of active edge");
        counts[{k,s[h],s[k]}] += n;
        log_joint += std::log(static_cast<Real>(e.T[k][s[h]][s[k]]));
      }
      out.logL += n * std::log(norm);
      out.conditional += n * (log_joint - std::log(norm));
    }
    for (auto k = 1; k < 12; ++k) {
      auto p = e.parent[k];
      if (p < 0) { continue; }
      const auto& v = w.tree.at(map.node[k]);
      require(v.parent == map.node[p], "edge mapping");
      for (const auto& m : v.mutations) {
        auto l = w.rank(m.site);
        out.path[k][m.site+1].push_back({m.t-w.tree.at(v.parent).t,index_of(m.from),index_of(m.to)});
        ++out.n_events;
        require(l >= 0 && l < w.size(), "path label");
      }
      for (const auto& [site,path] : out.path[k]) {
        auto l = w.rank(static_cast<int>(site-1));
        auto key = Key{k,row[p]->at(l),row[k]->at(l)};
        require(counts.contains(key), "path on missing edge");
        auto& g = streams[key];
        g.emplace(g.size(),path);
      }
    }
    for (const auto& [key,n] : counts) {
      auto [k,a,c] = key;
      auto d = b15ctmc::score(b.q,b.age[e.parent[k]]-b.age[k],a,c,n,streams[key]);
      out.raw += d.raw;
      out.conditional += d.conditional;
    }
    require(out.error() < 2.e-6L, "native conditional density");
    return out;
  }
};

struct Injected {
  int point;
};
auto interrupt(int requested, int point) -> void {
  if (requested == point) { throw Injected{point}; }
}

auto write(const Frame& old, const math::Candidate& next, int fault) -> Phylo_tree {
  auto t = old.w.tree;
  const auto& ids = next.map.node;
  require(ids == old.map.node, "changed slots");
  for (auto k = 1; k < 12; ++k) {
    auto i = ids[k];
    if (i < 0) { continue; }
    const auto& x = next.layout.nodes().at(i);
    auto& v = t.at(i);
    v.parent = x.parent;
    v.children = {x.child[0],x.child[1]};
    v.t = -x.age;
  }
  interrupt(fault,1);
  auto e = math::Eval{old.b,next.map.r,-t.at(ids[2]).t};
  auto masks = std::vector<Bases>(online::V);
  for (auto l = 0; l < online::V; ++l) { masks[l] = e.masks(old.b.exterior(old.site(l))); }
  auto values = std::array<online::Row,12>{};
  values[0] = *old.row[0];
  for (auto k = 1; k < 12; ++k) {
    auto p = e.parent[k];
    if (p < 0) { continue; }
    auto& v = t.at(ids[k]);
    auto& row = values[k];
    row = values[p];
    v.mutations.clear();
    auto& missing = v.missations;
    missing.from_states.clear();
    missing.intervals.clear();
    for (auto l = 0; l < online::V; ) {
      if (masks[l][k] != math::absent) {
        require(row[l] < 4, "child below missing state");
        ++l;
      } else if (row[l] == 4) {
        ++l;
      } else {
        auto lo = l;
        while (l < online::V && masks[l][k] == math::absent && row[l] != 4) {
          if (row[l] != old.w.ref[l]) { missing.from_states.emplace(l,real_seq_letter_from_index(row[l])); }
          row[l++] = 4;
        }
        missing.intervals.insert({lo,l});
      }
    }
    for (const auto& [col,path] : next.sample.path[k]) {
      require(col >= 1 && col <= static_cast<size_t>(t.num_sites()), "physical column outside alignment");
      auto last = t.at(v.parent).t;
      for (auto m : path) {
        auto time = t.at(v.parent).t + m.time;
        require(time > last && time < v.t, "rounded native jump time");
        auto site = static_cast<int>(col-1);
        if (site < online::V) {
          require(row[site] == m.from, "generated path discontinuity");
          row[site] = m.to;
        }
        v.mutations.push_back({real_seq_letter_from_index(m.from),site,real_seq_letter_from_index(m.to),time});
        last = time;
      }
    }
    sort_mutations(v.mutations);
  }
  interrupt(fault,2);
  assert_phylo_tree_integrity(t,true);
  return t;
}

// Adding a jump in the synthetic constant tail changes its sparse encoding.
// Compare the actual fixed endpoints on the union of both sets of exceptions.
auto compare(const Frame& x, const Frame& y) -> void {
  require(x.map.node == y.map.node && x.b.mask == y.b.mask && x.b.q == y.b.q &&
          x.b.sky.knots == y.b.sky.knots && x.b.sky.gamma == y.b.sky.gamma &&
          x.b.sky.events == y.b.sky.events, "reverse model or skeleton");
  auto count = [](const Frame& a) {
    auto n = std::map<Bases,size_t>{};
    for (const auto& [s,g] : a.b.groups) { n[s] = g.n(); }
    return n;
  };
  require(count(x) == count(y), "reverse pattern counts");
  for (auto k = 0; k < 12; ++k) {
    if (k != 2) { require(x.b.age[k] == y.b.age[k], "changed exterior age"); }
  }
  for (auto l = 0; l < online::V; ++l) {
    require(x.b.exterior(x.site(l)) == y.b.exterior(y.site(l)), "changed exterior column");
  }
  auto tail = std::set<int>{x.w.extra.begin(),x.w.extra.end()};
  tail.insert(y.w.extra.begin(),y.w.extra.end());
  auto exterior = [](const Frame& f, int l) {
    auto s = Bases{};
    s.fill(f.w.base(l));
    if (std::binary_search(f.w.extra.begin(),f.w.extra.end(),l)) { s = f.site(f.w.rank(l)); }
    return f.b.exterior(s);
  };
  for (auto l : tail) { require(exterior(x,l) == exterior(y,l), "changed physical tail endpoint"); }
}

// Validate every tip, including calibrated tips and both terminal masks.
auto observations(const Phylo_tree& t, online::Tail sizes) -> std::string {
  auto w = Columns{t,sizes};
  auto leaves = std::map<std::string,std::string>{};
  auto visit = [&](auto&& self, int i, online::Row row) -> void {
    w.extend(i,row);
    const auto& v = t.at(i);
    if (v.is_tip()) {
      for (auto j = online::V; j < w.size(); ++j) {
        require(row[j] == w.base(w.label(j)), "changed tail observation");
      }
      leaves.emplace(v.name,online::digest(std::string(row.begin(),row.begin()+online::V)));
    } else {
      self(self,v.left_child(),row);
      self(self,v.right_child(),std::move(row));
    }
  };
  visit(visit,t.root,w.ref);
  auto h = std::ostringstream{};
  for (const auto& [name,a] : leaves) { h << std::quoted(name) << a; }
  return online::digest(h.str());
}
}  // namespace delphy::test15
