// One-step correspondence of the production local block update (`core/local_block_update.h`) with the research
// version of the same move (`research_block/selector.hpp`, `block.hpp`, `histories.hpp`, `move.hpp`) on identical inputs
// and identical random streams: selection, block mapping, proposed resolution and time, log acceptance ratio,
// acceptance variate, decision and the sampled histories.  The research version supports one partition, tips at
// time 0 and a staircase population curve; the inputs are drawn within that scope.
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "local_block_update.h"
#include "lr_reference.h"
#include "research_block/move.hpp"

using namespace delphy;
using namespace delphy::lrref;

namespace {

// Research block for J in tree t, built from explicit node sequences.
struct Research {
  delphy::b15::Layout layout;
  ::b15::Block block;
};

auto research_layout(const Phylo_tree& t, const std::vector<int>& anchors, double rho) -> delphy::b15::Layout {
  auto names = std::map<std::string, int>{};
  auto v = std::vector<delphy::b15::Node>(std::ssize(t));
  for (auto i = 0; i < std::ssize(t); ++i) {
    const auto& a = t.at(i);
    v[i].parent = a.parent;
    v[i].age = -a.t;
    if (a.is_tip()) { names.emplace(a.name, i); } else { v[i].child = {a.left_child(), a.right_child()}; }
  }
  auto key = std::uint64_t{};
  for (const auto& [name, i] : names) { v[i].leaf_key = ++key; }
  auto hard = std::set<int>{anchors.begin(), anchors.end()};
  return delphy::b15::Layout{std::move(v), {hard.begin(), hard.end()}, rho};
}

auto research_block(const Phylo_tree& t, const delphy::b15::Layout& x, int j, const Instance& in,
                    const lr::Tail& tail) -> ::b15::Block {
  auto map = ::b15::Mapping{x, j, delphy::b15::Extension::all_cherries};
  auto w = lr::Columns{t, tail};
  auto b = ::b15::Block{};
  b.mask = map.mask;
  b.q = in.gen(0);
  b.sky.knots = in.knots;
  b.sky.gamma = in.gamma;
  for (auto v = 0; v < std::ssize(t); ++v) { if (v != j && not t.at(v).is_tip()) { b.sky.events.push_back(-t.at(v).t); } }
  b.sky.prepare();
  auto row = std::array<const lr::Row*, 12>{};
  for (auto k = 0; k < 12; ++k) {
    if (auto i = map.node[k]; i >= 0) { b.age[k] = -t.at(i).t; row[k] = &w.seq(i); }
  }
  auto site = [&](int l) {
    auto s = ::b15::Bases{};
    s.fill(::b15::absent);
    for (auto k = 0; k < 12; ++k) { if (row[k]) { s[k] = (*row[k])[l]; } }
    return s;
  };
  for (auto l = 0; l < w.size(); ++l) { b.groups[b.exterior(site(l))].explicit_ids.push_back(w.label(l) + 1); }
  for (auto r = 0; r < w.runs(); ++r) {
    auto s = ::b15::Bases{};
    s.fill(lr::Columns::run_base(r));
    auto& g = b.groups[b.exterior(s)];
    auto start = static_cast<std::size_t>(w.run_start(r));
    if (g.count != 0) { fail("two runs in one research group"); }
    g.start = start + 1;
    g.count = static_cast<std::size_t>(w.bounds[r]) - start;
    for (auto l : w.excluded[r]) { g.holes.push_back(l - start - g.holes.size()); }
  }
  map.match(x, b);
  return b;
}

}  // namespace

int main(int argc, char** argv) try {
  auto scope = Local_arena_scope{};
  auto states = argc > 1 ? std::stoi(argv[1]) : 30;
  auto draws = argc > 2 ? std::stoi(argv[2]) : 20;
  auto seed = argc > 3 ? std::stoull(argv[3]) : 2026u;
  auto scs = std::vector<Scenario>{};
  {
    auto a = Scenario{"r_basic8"};
    a.tips = 8; a.columns = 14; a.rate = 0.6; a.knots = 3;
    scs.push_back(a);
    auto b = Scenario{"r_tail_missing_cal7"};
    b.tips = 7; b.columns = 12; b.tail_columns = 3; b.rate = 0.4; b.knots = 3; b.missing = 0.12;
    b.calibration = true;
    scs.push_back(b);
    auto c = Scenario{"r_perday10"};
    c.tips = 10; c.columns = 16; c.tail_columns = 2; c.rate = 0.3; c.scale = 3.0e7; c.knots = 4;
    scs.push_back(c);
  }
  auto compared = 0L, decided = 0L, accepted = 0L, topo = 0L;
  auto worst_ell = 0.0;
  for (const auto& sc : scs) {
    auto g = lr::Engine{seed ^ std::hash<std::string>{}(sc.name)};
    for (auto st = 0; st < states; ++st) {
      auto in = random_instance(sc, g);
      setup_calibration(sc, in);
      auto tail = lr::Tail{};
      auto s = draw_state(sc, in, g, tail);
      auto m = lblock::Model{};
      m.q = {in.gen(0)};
      m.pop = in.pop.get();
      m.knots = in.knots;
      m.tail = tail;
      if (not in.cal_taxa.empty()) {
        m.calibrations = &in.cal;
        m.anchors = bind_calibrations_ignoring_times(in.cal, s);
      }
      auto cfg = lblock::Config{};
      auto x = research_layout(s, m.anchors, cfg.rho);
      for (auto k = 0; k < draws; ++k) {
        auto streams = lblock::Streams{lr::Engine{g()}, lr::Engine{g()}, lr::Engine{g()}};
        auto copy = streams;
        auto opt = lblock::Options{};
        opt.always_write = true;
        auto p = lblock::propose(s, m, cfg, streams, opt);
        auto pick = x.draw(copy.choice);
        if (pick.j != p.pick.j || static_cast<int>(pick.stop) != p.pick.stop) { fail(sc.name + ": selection"); }
        ++compared;
        if (p.stop != lblock::k_none) {
          if (not(copy == streams)) { fail(sc.name + ": streams after a stop"); }
          continue;
        }
        auto b = research_block(s, x, pick.j, in, tail);
        auto watch = ::b15::Watch{1, 2, 3, 4, 5};
        auto c = ::b15::propose_split(x, pick.j, b, delphy::b15::Extension::all_cherries, watch, copy.choice,
                                      copy.accept, copy.paths);
        ++decided;
        auto ell_err = std::abs(static_cast<double>(c.ell - p.log_alpha));
        worst_ell = std::max(worst_ell, ell_err);
        auto age_new = c.layout.nodes()[pick.j].age;
        if (c.map.r != p.r_new || age_new != p.age_new) { fail(sc.name + ": proposed resolution or time"); }
        if (c.logu != p.log_u || c.accepted != p.accepted) { fail(sc.name + ": acceptance variate or decision"); }
        if (not(ell_err < 1e-9)) { fail(sc.name + ": log acceptance ratio " + std::to_string(ell_err)); }
        // Histories: same columns, same jumps (research labels are 1-based)
        for (auto kk = 1; kk < 12; ++kk) {
          const auto& a = c.sample.path[kk];
          const auto& d = p.history.path[kk];
          if (a.size() != d.size()) { fail(sc.name + ": number of paths on block branch " + std::to_string(kk)); }
          for (const auto& [col, path] : a) {
            auto it = d.find(col - 1);
            if (it == d.end() || it->second.size() != path.size()) { fail(sc.name + ": path columns"); }
            for (std::size_t e = 0; e < path.size(); ++e) {
              if (path[e].time != it->second[e].time || path[e].from != it->second[e].from ||
                  path[e].to != it->second[e].to) {
                fail(sc.name + ": jumps");
              }
            }
          }
        }
        accepted += p.accepted;
        topo += p.accepted && p.r_new != p.r_old;
      }
    }
  }
  std::cout << "research correspondence: attempts " << compared << " complete " << decided << " accepted " << accepted
            << " topology changed " << topo << " worst |log alpha difference| " << std::setprecision(3) << worst_ell
            << " ; selection, mapping, proposal, variates, decisions and histories identical\n";
  return decided > 0 ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << "FAIL exception: " << e.what() << '\n';
  return 2;
}
