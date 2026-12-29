// Checks the long-range regraft on the state of a real run against the sparse independent reference.
//
//   lr_tree_check <delphy options>
//
// The options are those of a `delphy` run (data, model, starting tree); outputs named there are opened but not
// written.  The run is advanced by LRC_BURN local steps (default 0), then LRC_PROPOSALS complete proposals (default
// 20) are each compared with the full identity of `lr_sparse_reference.h`.  Accepted proposals are applied, so the
// checks move along an LR-only chain.  LRC_SEED seeds the proposals (default 1).  With LRC_FORCED_X, X is the
// node of that name (the selection term is then absent on both sides).  LRC_CROSS_ROOT=1 lets the proposals cross
// the root (`lr::Config::cross_root`).  Supported: no per-column rate multipliers,
// staircase Skygrid, any number of partitions, calibrations.  Test code only.

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "calibration.h"
#include "cmdline.h"
#include "coalescent_grid.h"
#include "exact_coalescent.h"
#include "long_range_regraft.h"
#include "lr_reference.h"
#include "lr_sparse_reference.h"
#include "pop_model.h"
#include "run.h"

using namespace delphy;
using namespace delphy::lrref;

namespace {

auto env_long(const char* name, long dflt) -> long {
  const auto* v = std::getenv(name);
  return v ? std::stol(v) : dflt;
}

auto seconds_since(std::chrono::steady_clock::time_point t0) -> double {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// MRCA of the calibrated sample set, or k_no_node when it is not a clade and the calibration requires one.
auto calibration_node(const Phylo_tree& t, const Calibration& c) -> int {
  if (c.all_tips) { return t.root; }
  auto [ok, m] = is_clade(t, c.taxa);
  return ok || not c.require_monophyly ? m : k_no_node;
}

}  // namespace

auto main(int argc, char** argv) -> int {
  try {
    auto cl = process_args(argc, argv);
    auto& run = *cl.run;
    auto burn = env_long("LRC_BURN", 0);
    auto want = env_long("LRC_PROPOSALS", 20);
    auto seed = static_cast<std::uint64_t>(env_long("LRC_SEED", 1));
    const auto* forced_env = std::getenv("LRC_FORCED_X");
    auto t0 = std::chrono::steady_clock::now();
    for (auto done = 0L; done < burn;) {
      auto n = std::min(burn - done, 1000000L);
      run.do_mcmc_steps(static_cast<int>(n));
      done += n;
    }
    std::cout << "burn " << burn << " steps in " << seconds_since(t0) << " s" << std::endl;

    auto m = lr::Model{};
    run.fill_long_range_regraft_model(m);
    if (m.nu) {
      for (auto x : *m.nu) { if (x != 1.0) { std::cerr << "per-column rate multipliers are not supported\n"; return 2; } }
    }
    if (m.knots.empty()) { std::cerr << "only the staircase Skygrid is supported\n"; return 2; }
    auto tree = Phylo_tree{run.tree()};

    auto sm = sparse::Model{};
    const auto& evo = run.evo();
    if (m.partition_q.empty()) { sm.q.push_back(m.q); } else { sm.q = m.partition_q; }
    if (m.partition_for_site) { sm.part = m.partition_for_site; }
    for (const auto& pm : evo.partition_evo_model) {
      auto pi = std::array<double, 4>{};
      for (auto a : k_all_real_seq_letters) { pi[index_of(a)] = pm.pi_a[a]; }
      sm.pi.push_back(pi);
    }
    if (sm.pi.size() != sm.q.size()) { std::cerr << "partition count mismatch\n"; return 2; }
    auto pop = Instance{};
    pop.kind = Pop_kind::staircase;
    pop.knots = m.knots;
    pop.gamma = m.gamma;
    sm.pop = &pop;
    const auto& cals = run.calibrations();
    sm.extra = [&](const Phylo_tree& t) -> LD {
      if (cals.empty()) { return 0; }
      auto nodes = std::vector<Node_index>{};
      for (const auto& c : cals.calibrations) {
        auto v = calibration_node(t, c);
        if (v == k_no_node) { return k_ninf; }
        nodes.push_back(v);
      }
      return calc_log_calibration_prior(cals, nodes, t);
    };

    // Cross-checks of the reference's own pieces against the core on the starting state
    auto king = kingman_ref(tree, pop);
    auto core_king = calc_exact_coalescent_log_prior(coalescent_event_times_of(tree), run.pop_model());
    std::cout << std::setprecision(12) << "kingman reference " << static_cast<double>(king) << " core " << core_king
              << " difference " << static_cast<double>(king - core_king) << '\n';
    if (!(std::abs(static_cast<double>(king) - core_king) < 1e-6 * std::max(1.0, std::abs(core_king)))) {
      std::cerr << "independent Kingman density disagrees with the core\n";
      return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    auto cols = sparse::Columns{tree, sm};
    std::cout << "columns " << cols.L << " partitions " << cols.P << " tips " << (std::ssize(tree) + 1) / 2
              << " setup " << seconds_since(t1) << " s\n";

    auto rng = lr::Engine{seed};
    auto opt = lr::Options{};
    if (forced_env) { opt.forced_x = std::string{forced_env}; }
    auto cfg = lr::Config{};
    cfg.cross_root = env_long("LRC_CROSS_ROOT", 0) != 0;
    auto checked = 0L, failed = 0L, accepted = 0L, attempts = 0L;
    auto stops = std::map<int, long>{};
    auto worst = 0.0;
    while (checked < want && attempts < 100 * want) {
      ++attempts;
      auto p = lr::propose(tree, m, cfg, rng, opt);
      if (p.stop == lr::k_invalid) { std::cerr << "invalid proposal: " << p.reason << '\n'; return 1; }
      if (p.stop != 0) {
        stops[p.stop]++;
        if (attempts % 50 == 0) {
          std::cout << "attempts " << attempts << " checked " << checked;
          for (const auto& [k, n] : stops) { std::cout << " stop" << k << '=' << n; }
          std::cout << std::endl;
        }
        continue;
      }
      auto tc = std::chrono::steady_clock::now();
      auto id = sparse::identity(tree, p, cols, sm, cfg, forced_env != nullptr);
      ++checked;
      worst = std::max(worst, id.error);
      auto bad = !(id.error < 1e-6);
      failed += bad;
      auto ok = lr::accept(p, rng);
      std::cout << "check " << checked << " X " << p.X << " target " << p.S2 << " log_r " << p.log_r
                << " reference " << static_cast<double>(id.expected) << " error " << id.error
                << (bad ? " FAIL" : "") << (ok ? " accepted" : "") << (p.G == k_no_node ? " root_removed" : "")
                << (p.G2 == k_no_node ? " above_root" : "") << " (" << seconds_since(tc) << " s)\n"
                << std::flush;
      if (ok) {
        ++accepted;
        tree = std::move(*p.candidate);
        m.anchors = std::move(p.anchors);
      }
    }
    std::cout << "lr_tree_check checked " << checked << " failed " << failed << " worst " << worst << " accepted "
              << accepted << " attempts " << attempts;
    for (const auto& [k, n] : stops) { std::cout << " stop" << k << '=' << n; }
    std::cout << '\n';
    return checked > 0 && failed == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "lr_tree_check: " << e.what() << '\n';
    return 1;
  }
}
