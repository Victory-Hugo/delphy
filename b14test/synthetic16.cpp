#include <array>
#include <iostream>
#include <vector>

#include "move.hpp"

int main() {
  using namespace b15;
  namespace sel = delphy::b15;
  auto nodes = std::vector<sel::Node>(13);
  for (auto i = 0; i < 13; ++i) { nodes[i].leaf_key = i+1; }
  auto join = [&](int p, int x, int y, double age) {
    nodes[p].child = {x,y};
    nodes[x].parent = nodes[y].parent = p;
    nodes[p].age = age;
  };
  join(0,1,12,15);
  join(1,2,5,10);
  join(2,3,4,7);
  join(3,6,7,2);
  join(4,8,9,3);
  join(5,10,11,4);
  auto tree = sel::Layout{nodes,{3,5},.1};
  auto ext = sel::Extension::all_cherries;
  auto old = Mapping{tree,2,ext};
  check(old.mask == 7 && old.node[11] == 11,"three cherries");
  auto root_stop = false, hard_stop = false;
  for (auto i = 0; i < std::ssize(tree.edges()); ++i) {
    auto pick = tree.uniform_route(i);
    root_stop |= pick.stop == sel::Stop::root_parent;
    hard_stop |= pick.stop == sel::Stop::hard_calibration;
  }
  check(root_stop && hard_stop,"ineligible branches");
  auto b = Block{};
  b.mask = 7;
  b.sky.events = {2,3,4,10,15};
  b.sky.knots = {-6.,0.};
  b.sky.gamma = {3.,3.5};
  b.sky.prepare();
  for (auto i = 0; i < 12; ++i) { b.age[i] = nodes[i].age; }
  for (auto i = 0; i < 4; ++i) {
    for (auto j = 0; j < 4; ++j) { b.q[i][j] = i == j ? -.03 : .01; }
  }
  for (auto k = 0; k < 64; ++k) {
    auto a = Bases{};
    for (auto i = 0; i < 6; ++i) { a[i+6] = (k >> i)&1 ? absent : i%3; }
    for (auto i = 3; i < 6; ++i) {
      if (a[2*i] == absent && a[2*i+1] == absent) { a[i] = absent; }
    }
    b.groups[b.exterior(a)].explicit_ids.push_back(k+1);
  }
  auto choice = RNG{612}, accept = RNG{718}, paths = RNG{910};
  auto yes = 0, changed = 0;
  for (auto n = 0; n < 96; ++n) {
    auto c = propose_split(tree,2,b,ext,{1,2,3,4,5},choice,accept,paths);
    check(c.sample.error()<2.e-6 && c.map.mask == 7,"history or mask");
    check(sel::log_selection_ratio(old.block,c.map.block) == 0.,"reverse probability");
    auto reverse = b;
    reverse.age[2] = c.layout.nodes()[2].age;
    auto q = Proposal{reverse};
    auto ell = Eval{reverse,old.r,b.age[2]}.weight()-Eval{reverse,c.map.r,reverse.age[2]}.weight()
        + q.logq(c.map.r,reverse.age[2])-q.logq(old.r,b.age[2]);
    check(std::abs(ell+c.ell)<5.e-6,"reverse ratio");
    for (auto i = 1; i < 12; ++i) {
      auto d = c.layout.nodes()[c.layout.nodes()[i].parent].age-c.layout.nodes()[i].age;
      for (const auto& [col,path] : c.sample.path[i]) {
        check(col < 64 && path.front().time>0. && path.back().time<d,"missing or invalid branch");
        if (i>=6) { check((((col-1)>>(i-6))&1)==0,"jump on missing tip"); }
      }
    }
    yes += c.accepted;
    changed += c.accepted && old.r != c.map.r;
  }
  check(yes > 0 && yes < 96 && changed > 0,"coverage");
  std::cout << "PASS 11 branches, all 64 masks, root and hard stops, 96 ratios, "
            << yes << " accepts, " << changed << " accepted geometry changes\n";
}
