// Audit of the target support of the long-range regraft on the states of a real run.
//
//   lr_shortlist_audit <delphy options>
//
// The options are those of a `delphy` run (data, model, moves; outputs named there are opened but not written).  The
// run is advanced AUD_POINTS times by AUD_STEPS steps (default 20 x one batch); at each point AUD_PROPOSALS
// diagnostic proposals (default 50) are made from the state without being applied, once with the shortlist rule and
// once with the full-support mixture of share AUD_FULL (default 0.2, temperature AUD_TEMPERATURE, default 36), from
// the same random stream state.  One tab-separated line per proposal goes to standard output: point, tips, rule, stop
// reason, number of ranked branches, positions of S and S2 in the ranking, differing columns of S and S2 from X, the
// time spent and log r.  AUD_SEED seeds the proposals (default 1).  Test code only.

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>

#include "cmdline.h"
#include "long_range_regraft.h"
#include "run.h"

using namespace delphy;

namespace {

auto env_double(const char* name, double dflt) -> double {
  const auto* v = std::getenv(name);
  return v ? std::stod(v) : dflt;
}

}  // namespace

auto main(int argc, char** argv) -> int {
  try {
    auto cl = process_args(argc, argv);
    auto& run = *cl.run;
    auto points = static_cast<long>(env_double("AUD_POINTS", 20));
    auto steps = static_cast<long>(env_double("AUD_STEPS", static_cast<double>(run.local_moves_per_global_move())));
    auto proposals = static_cast<long>(env_double("AUD_PROPOSALS", 50));
    auto seed = static_cast<std::uint64_t>(env_double("AUD_SEED", 1));
    auto full = lr::Config{};
    full.full_support = env_double("AUD_FULL", 0.2);
    full.full_temperature = env_double("AUD_TEMPERATURE", 36.0);
    auto rng = lr::Engine{seed};
    auto tips = (std::ssize(run.tree()) + 1) / 2;
    std::cout << "point\ttips\trule\tstop\tranked\trank_s\trank_s2\te_old\te_new\tfull_draw\tseconds\tlog_r\n";
    for (auto point = 0L; point < points; ++point) {
      for (auto done = 0L; done < steps;) {
        auto n = std::min(steps - done, 1000000L);
        run.do_mcmc_steps(static_cast<int>(n));
        done += n;
      }
      auto m = lr::Model{};
      run.fill_long_range_regraft_model(m);
      const auto& tree = run.tree();
      for (auto k = 0L; k < proposals; ++k) {
        auto start = rng;
        for (auto rule = 0; rule < 2; ++rule) {
          auto g = start;
          auto t0 = std::chrono::steady_clock::now();
          auto p = lr::propose(tree, m, rule == 0 ? lr::Config{} : full, g);
          auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          std::cout << point << '\t' << tips << '\t' << (rule == 0 ? "shortlist" : "full") << '\t' << p.stop << '\t'
                    << p.ranked << '\t' << p.rank_s << '\t' << p.rank_s2 << '\t' << p.e_old << '\t' << p.e_new << '\t'
                    << p.full_draw << '\t' << seconds << '\t'
                    << (p.stop == 0 ? static_cast<double>(p.log_r) : 0.0) << '\n';
          if (rule == 1) { rng = g; }
        }
      }
      std::cout << std::flush;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "lr_shortlist_audit: " << e.what() << '\n';
    return 1;
  }
}
