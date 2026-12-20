  // Inside Kernel_test_peer.  Paired research driver for whole-tree event counts: ordinary cycles of
  // 41,700 local moves (one exact-correction batch), optional B11 at the batch boundary and optional
  // extra kernels after it.  Every extra kernel leaves the posterior invariant on its own.

  struct Ess_config {
    bool b11 = true;
    Local_move_mix mix{.spr1_wide_fraction = .001};
    int fitch_every = 0;
    int profile_every = 0;    // multiple of fitch_every; writes columns with Fitch score >= 2
    int extra_every = 0;      // B15/B16 local block update after every k-th cycle
    uint64_t extra_seed = 0;
    int lr_every = 0;         // long-range integrated regraft after every k-th cycle
    int lr_count = 1;         // proposals per invocation
    uint64_t lr_seed = 0;
    Lr_config lr;
    int threads = 1;          // tree parts and pool threads; only for the plain local mix
    int trees_every = 0;      // write the tree every k cycles (diagnostics, no random numbers)
    int colprof_every = 0;    // write original columns with >= 2 events every k cycles
    std::string text;
  };

  static auto parse_ess(const std::string& text) -> Ess_config {
    auto c = Ess_config{};
    c.text = text;
    auto in = std::istringstream{text};
    for (auto item = std::string{}; std::getline(in, item, ','); ) {
      if (item.empty() || item == "A") { continue; }
      auto eq = item.find('=');
      require(eq != std::string::npos, ("ESS option needs key=value: " + item).c_str());
      auto key = item.substr(0, eq);
      auto value = item.substr(eq + 1);
      auto number = [&] {
        auto pos = std::size_t{};
        auto x = std::stod(value, &pos);
        require(pos == value.size() && std::isfinite(x), ("ESS option value: " + item).c_str());
        return x;
      };
      auto integer = [&] {
        auto x = number();
        require(x == std::floor(x) && x >= 0 && x <= 1e9, ("ESS integer option: " + item).c_str());
        return static_cast<int>(x);
      };
      if (key == "b11") { c.b11 = integer() != 0; }
      else if (key == "wide") { c.mix.spr1_wide_fraction = number(); }
      else if (key == "wmax") { c.mix.spr1_wide_max_muts = integer(); }
      else if (key == "narrow") { c.mix.spr1_narrow_max_muts = integer(); }
      else if (key == "nanneal") { c.mix.spr1_narrow_annealing = number(); }
      else if (key == "wanneal") { c.mix.spr1_wide_annealing = number(); }
      else if (key == "spr") { c.mix.spr1 = number(); }
      else if (key == "slide") { c.mix.subtree_slide = number(); }
      else if (key == "reform") { c.mix.branch_reform = number(); }
      else if (key == "inner") { c.mix.inner_node_displace = number(); }
      else if (key == "fitch") { c.fitch_every = integer(); }
      else if (key == "profile") { c.profile_every = integer(); }
      else if (key == "extra") { c.extra_every = integer(); }
      else if (key == "eseed") { c.extra_seed = std::stoull(value); }
      else if (key == "lr") { c.lr_every = integer(); }
      else if (key == "lrn") { c.lr_count = integer(); }
      else if (key == "lrcost") { c.lr.cost = number(); }
      else if (key == "lrk") { c.lr.shortlist = integer(); }
      else if (key == "lrtension") { c.lr.tension = number(); }
      else if (key == "lrbins") { c.lr.bins = integer(); }
      else if (key == "lseed") { c.lr_seed = std::stoull(value); }
      else if (key == "lrlegacy") { c.lr.legacy = integer() != 0; }
      else if (key == "threads") { c.threads = integer(); }
      else if (key == "trees") { c.trees_every = integer(); }
      else if (key == "colprof") { c.colprof_every = integer(); }
      else { require(false, ("unknown ESS option " + key).c_str()); }
    }
    return c;
  }

  // Fixed tip observations of the original columns, bit-sliced by 64 columns, for Fitch scores of the
  // current topology.  Missing observations admit every state.
  struct Ess_fitch {
    int chunks = 0;
    std::vector<int> tip_index;                 // node -> tip row, or -1
    std::vector<std::array<uint64_t,4>> planes;  // [tip * chunks + chunk][state]

    explicit Ess_fitch(const Phylo_tree& t) {
      chunks = (online::V + 63) / 64;
      tip_index.assign(std::ssize(t), -1);
      auto tips = 0;
      for (auto i : index_order_traversal(t)) { if (t.at(i).is_tip()) { tip_index[i] = tips++; } }
      planes.assign(static_cast<std::size_t>(tips) * chunks, {0, 0, 0, 0});
      auto cur = std::vector<int8_t>(online::V);
      for (auto l = 0; l < online::V; ++l) { cur[l] = static_cast<int8_t>(index_of(t.ref_sequence.at(l))); }
      auto undo = std::vector<std::pair<int,int8_t>>{};
      auto visit = [&](auto&& self, int i) -> void {
        auto mark = undo.size();
        const auto& v = t.at(i);
        for (const auto& m : v.mutations) {
          if (m.site < online::V) { undo.emplace_back(m.site, cur[m.site]); cur[m.site] = static_cast<int8_t>(index_of(m.to)); }
        }
        for (auto [lo, hi] : v.missations.intervals) {
          for (auto l = lo; l < std::min(hi, online::V); ++l) { undo.emplace_back(l, cur[l]); cur[l] = 4; }
        }
        if (v.is_tip()) {
          auto row = static_cast<std::size_t>(tip_index[i]) * chunks;
          for (auto l = 0; l < online::V; ++l) {
            auto bit = uint64_t{1} << (l % 64);
            auto& p = planes[row + l / 64];
            if (cur[l] == 4) { for (auto& w : p) { w |= bit; } }
            else { p[cur[l]] |= bit; }
          }
        } else {
          self(self, v.left_child());
          self(self, v.right_child());
        }
        while (undo.size() > mark) { cur[undo.back().first] = undo.back().second; undo.pop_back(); }
      };
      visit(visit, t.root);
      require(tips == 1043, "ESS Fitch tip count");
    }

    // With `per_column`, also fills the Fitch score of every original column.
    auto score(const Phylo_tree& t, std::vector<uint16_t>* per_column = nullptr) const -> int64_t {
      auto order = std::vector<int>{};
      order.reserve(std::ssize(t));
      for (auto i : post_order_traversal(t)) { order.push_back(i); }
      auto sets = std::vector<std::array<uint64_t,4>>(std::ssize(t));
      auto total = int64_t{0};
      auto last = online::V % 64 == 0 ? ~uint64_t{0} : (uint64_t{1} << (online::V % 64)) - 1;
      for (auto c = 0; c < chunks; ++c) {
        auto valid = c + 1 == chunks ? last : ~uint64_t{0};
        for (auto i : order) {
          const auto& v = t.at(i);
          auto& s = sets[i];
          if (v.is_tip()) { s = planes[static_cast<std::size_t>(tip_index[i]) * chunks + c]; continue; }
          const auto& a = sets[v.left_child()];
          const auto& b = sets[v.right_child()];
          auto meet = std::array<uint64_t,4>{a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]};
          auto empty = ~(meet[0] | meet[1] | meet[2] | meet[3]) & valid;
          total += std::popcount(empty);
          if (per_column) {
            for (auto e = empty; e; e &= e - 1) { ++(*per_column)[c * 64 + std::countr_zero(e)]; }
          }
          for (auto k = 0; k < 4; ++k) { s[k] = meet[k] | (empty & (a[k] | b[k])); }
        }
      }
      return total;
    }
  };

  struct Ess_counts { int64_t orig = 0, added = 0; };
  static auto ess_counts(const Phylo_tree& t) -> Ess_counts {
    auto c = Ess_counts{};
    for (auto i : index_order_traversal(t)) {
      if (i == t.root) { continue; }
      for (const auto& m : t.at(i).mutations) { if (m.site < online::V) { ++c.orig; } else { ++c.added; } }
    }
    return c;
  }

  static auto ess_mrca_age(const Phylo_tree& t, int a, int b) -> double {
    auto up = std::set<int>{};
    for (auto i = a; i != k_no_node; i = t.at(i).parent) { up.insert(i); }
    auto j = b;
    while (not up.contains(j)) { j = t.at(j).parent; }
    return -t.at(j).t / 365.;
  }

  // --ess snapshot run_seed b11_seed cycles config prefix
  static auto ess(int argc, char** argv) -> int {
    auto process_start = online::Timer::now();
    require(argc == 8, "--ess snapshot run_seed b11_seed cycles config prefix");
    for (auto key : {"DELPHY_B15_CAPTURE", "DELPHY_B17_TRACE", "DELPHY_B19_ROOT", "DELPHY_B20_MODE",
                     "DELPHY_B21_CAPTURE", "DELPHY_B22_MODE"}) {
      require(std::getenv(key) == nullptr, (std::string{"historical switch set: "} + key).c_str());
    }
    auto snap = Snapshot{argv[2]};
    auto run_seed = static_cast<unsigned>(std::stoul(argv[3]));
    auto b11_seed = std::stoull(argv[4]);
    auto cycles = std::stoi(argv[5]);
    auto cfg = parse_ess(argv[6]);
    auto prefix = std::string{argv[7]};
    require(cycles > 0, "ESS cycles");
    auto diagnostic = std::getenv("ESS_LR_CHECK") != nullptr || std::getenv("ESS_PROBE_TIP") != nullptr;
    if (not diagnostic) {
      // Chains never inherit diagnostic switches.
      for (auto key : {"ESS_LR_FORCE_X", "ESS_PROBE_TRIES"}) {
        require(std::getenv(key) == nullptr, (std::string{"diagnostic switch set: "} + key).c_str());
      }
    }
    require(cfg.threads >= 1 && cfg.threads <= 64, "ESS threads");
    require(cfg.threads == 1 || (not cfg.b11 && cfg.extra_every == 0 && cfg.lr_every == 0 && cfg.fitch_every == 0),
            "ESS threads > 1 only for the plain local mix");
    auto pool = ctpl::thread_pool{cfg.threads};
    auto live = init(pool, snap, run_seed);
    auto& r = *live;
    r.set_local_move_mix(cfg.mix);
    auto panel = online::Panel{r.tree_, r.calibrations_, {1841399, 2539443, 2572713, 1865006}};
    auto c = online::Control{panel, b11_seed};
    c.enabled = cfg.b11;
    c.lazy = true;
    guard15(r);
    audit(r);
    require(r.step_ == 0 && r.exact_batches_proposed_ == 0 && r.local_moves_per_global_move_ == 41700, "ESS start");
    if (cfg.threads > 1) {
      r.set_num_parts(cfg.threads);
      bind(r);
    }
    require(cfg.extra_every == 0 || cfg.extra_seed != 0, "ESS extra update needs eseed");
    auto mix64 = [](uint64_t z) { z += 0x9e3779b97f4a7c15ULL; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                                  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); };
    auto random = Streams16{::b15::RNG{mix64(cfg.extra_seed)}, ::b15::RNG{mix64(cfg.extra_seed + 1)},
                            ::b15::RNG{mix64(cfg.extra_seed + 2)}};
    require(cfg.lr_every == 0 || cfg.lr_seed != 0, "ESS long-range regraft needs lseed");
    require(cfg.lr.cost >= 0 && cfg.lr.shortlist >= 1 && cfg.lr.tension >= 0 && cfg.lr.bins >= 1 && cfg.lr_count >= 1,
            "ESS long-range settings");
    auto lr_rng = ::b15::RNG{mix64(cfg.lr_seed + 3)};
    auto fitch = std::optional<Ess_fitch>{};
    if (cfg.fitch_every > 0) { fitch.emplace(r.tree_); }
    const auto x364 = panel.node.at(364), x750 = panel.node.at(750);
    require(not std::filesystem::exists(prefix + ".tsv"), "ESS output exists");
    auto out = std::ofstream{prefix + ".tsv"};
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17);
    out << "cycle\telapsed_s\tnumMuts\tn_orig\tn_added\trootHeight\tclockRate\tage_X\tposterior\ttau"
           "\tbatch_accept\tb11_status\tfitch\tfitch_s\tordinary_s\tb11_rng_sha\textra\textra_s\tlr\tlr_s\tlr_stops\tlr_commit_s\n";
    auto prof = std::ofstream{};
    if (cfg.profile_every > 0) {
      require(cfg.fitch_every > 0 && cfg.profile_every % cfg.fitch_every == 0, "ESS profile cadence");
      prof.open(prefix + ".profile");
      prof.exceptions(std::ios::badbit | std::ios::failbit);
    }
    auto write_tree = [&](const std::string& path) {
      auto f = std::ofstream{path};
      f.exceptions(std::ios::badbit | std::ios::failbit);
      f << std::setprecision(10);
      auto rec = [&](auto&& self, Node_index n) -> void {
        const auto& x = r.tree_.at(n);
        if (x.is_tip()) {
          f << x.name;
        } else {
          f << '(';
          auto first = true;
          for (auto ch : x.children) { if (!first) { f << ','; } first = false; self(self, ch); }
          f << ')';
        }
        if (n != r.tree_.root) { f << ':' << (x.t - r.tree_.at(x.parent).t); }
      };
      rec(rec, r.tree_.root);
      f << ";\n";
    };
    write_tree(prefix + ".start.nwk");
    auto trees_out = std::ofstream{};
    if (cfg.trees_every > 0) {
      trees_out.open(prefix + ".trees.nwk");
      trees_out.exceptions(std::ios::badbit | std::ios::failbit);
    }
    auto colprof_out = std::ofstream{};
    if (cfg.colprof_every > 0) {
      colprof_out.open(prefix + ".colprof");
      colprof_out.exceptions(std::ios::badbit | std::ios::failbit);
    }
    if (const char* n = std::getenv("ESS_LR_CHECK")) {
      // Diagnostics: every proposal is staged and the native posterior difference compared with the analytic one.
      auto worst = 0., worst_q = 0.;
      auto counts = std::map<std::string,int>{};
      auto forced = std::optional<std::string>{};
      if (const char* f = std::getenv("ESS_LR_FORCE_X")) { forced = std::string{f}; }
      auto tol = 1e-6, tol_q = 1e-9;
      auto checked = 0, checked_q = 0, nonfinite = 0, failed = 0;
      for (auto k = 0; k < std::stoi(n); ++k) {
        auto dd = lr_move(r, panel.sizes, cfg.lr, lr_rng, true, forced);
        auto state = dd.stop ? "stop" + std::to_string(dd.stop) : dd.taken ? std::string{"accept"} : std::string{"reject"};
        ++counts[state];
        if (dd.stop == 0) {
          if (std::isfinite(dd.check_error)) { ++checked; worst = std::max(worst, std::abs(dd.check_error)); failed += std::abs(dd.check_error) > tol; }
          else { ++nonfinite; }
          if (!forced) {
            if (std::isfinite(dd.check_q)) { ++checked_q; worst_q = std::max(worst_q, std::abs(dd.check_q)); failed += std::abs(dd.check_q) > tol_q; }
            else { ++nonfinite; }
          }
        }
        auto sib = [&](int v) {
          if (v < 0) { return std::string{"-"}; }
          auto st = std::vector<int>{v};
          auto best = std::string{};
          auto cnt = 0;
          while (!st.empty()) {
            auto m = st.back(); st.pop_back();
            if (r.tree_.at(m).is_tip()) { ++cnt; if (best.empty() || r.tree_.at(m).name < best) { best = r.tree_.at(m).name; } }
            else { for (auto c : r.tree_.at(m).children) { st.push_back(c); } }
          }
          return std::to_string(cnt) + ":" + best;
        };
        std::cout << std::setprecision(10) << "lrcheck " << k << ' ' << state << " x=" << dd.x << " to=" << sib(dd.s_new) << " e=" << dd.e_old
                  << "->" << dd.e_new << " logr=" << static_cast<double>(dd.log_r) << " dz=" << static_cast<double>(dd.dz)
                  << " dprior=" << static_cast<double>(dd.dprior) << " dq=" << static_cast<double>(dd.dq)
                  << " err=" << dd.check_error << " qerr=" << dd.check_q << " s=" << dd.seconds << " stages=" << dd.stage[0] << ',' << dd.stage[1]
                  << ',' << dd.stage[2] << ',' << dd.stage[3] << '\n';
        if (dd.taken) { audit(r); }
      }
      auto total = 0;
      for (const auto& [k, v] : counts) { std::cout << "lrcount " << k << ' ' << v << '\n'; total += v; }
      std::cout << "lrsummary attempts " << total << " checked_posterior " << checked << " checked_q " << checked_q
                << " nonfinite " << nonfinite << " failed " << failed << " tol " << tol << " tol_q " << tol_q << '\n';
      std::cout << "lrworst " << worst << " q " << worst_q << std::endl;
      require(total == std::stoi(n), "LR check: unaccounted attempts");
      return failed == 0 && nonfinite == 0 ? 0 : 3;
    }
    if (const char* probe = std::getenv("ESS_PROBE_TIP")) {
      // Diagnostics: repeated forced wide SPR on one tip of the subrun, outside the exact batch correction.
      auto& sub = r.subruns_.at(0);
      auto x = Node_index{k_no_node};
      for (auto i = 0; i < std::ssize(sub.tree()); ++i) { if (sub.tree().at(i).name == probe) { x = i; } }
      require(x != k_no_node, "ESS probe tip");
      auto sibling = [&] {
        auto p = sub.tree().at(x).parent;
        auto names = std::vector<std::string>{};
        auto stack = std::vector<Node_index>{};
        for (auto ch : sub.tree().at(p).children) { if (ch != x) { stack.push_back(ch); } }
        while (!stack.empty()) {
          auto n = stack.back(); stack.pop_back();
          if (sub.tree().at(n).is_tip()) { names.push_back(sub.tree().at(n).name); }
          else { for (auto ch : sub.tree().at(n).children) { stack.push_back(ch); } }
        }
        std::ranges::sort(names);
        auto o = std::ostringstream{};
        o << names.size() << ':' << (names.empty() ? "" : names.front()) << ":dt=" << (sub.tree().at(x).t - sub.tree().at(p).t);
        return o.str();
      };
      sub.spr1_forced_x_ = x;
      auto tries = std::stoi(std::getenv("ESS_PROBE_TRIES"));
      std::cout << "probe start " << sibling() << '\n';
      for (auto k = 0; k < tries; ++k) {
        auto terms = Subrun::Spr_terms{};
        auto before = sibling();
        sub.spr1_move(&terms);
        auto after = sibling();
        auto target = std::string{"-"};
        if (sub.spr1_last_new_s_ != k_no_node) {
          auto n = sub.spr1_last_new_s_;
          auto names = std::vector<std::string>{};
          auto stack = std::vector<Node_index>{n};
          while (!stack.empty()) {
            auto m = stack.back(); stack.pop_back();
            if (sub.tree().at(m).is_tip()) { names.push_back(sub.tree().at(m).name); }
            else { for (auto ch : sub.tree().at(m).children) { stack.push_back(ch); } }
          }
          std::ranges::sort(names);
          auto o = std::ostringstream{};
          o << "S=" << names.size() << ':' << names.front() << " m=" << sub.spr1_last_min_muts_ << " mmin="
            << sub.spr1_last_old_min_muts_ << " regions=" << sub.spr1_last_regions_
            << " tP=" << (sub.tree().at(x).t - sub.spr1_last_t_);
          target = o.str();
          sub.spr1_last_new_s_ = k_no_node;
        }
        std::cout << "probe " << k << ' ' << (before == after ? "same" : "moved") << ' ' << after << ' ' << target
                  << " fwd=" << terms.forward << " rev=" << terms.reverse << " dG=" << terms.delta_g << '\n';
      }
      auto clade = [&](Node_index n) {
        auto names = std::vector<std::string>{};
        auto stack = std::vector<Node_index>{n};
        while (!stack.empty()) {
          auto m = stack.back(); stack.pop_back();
          if (sub.tree().at(m).is_tip()) { names.push_back(sub.tree().at(m).name); }
          else { for (auto ch : sub.tree().at(m).children) { stack.push_back(ch); } }
        }
        std::ranges::sort(names);
        return std::to_string(names.size()) + ':' + names.front();
      };
      for (const auto& [w, b, m, t0, t1] : sub.spr1_last_top_) {
        std::cout << "region logW=" << w << " S=" << clade(b) << " m=" << m << " t=" << (sub.tree().at(x).t - t1)
                  << ".." << (sub.tree().at(x).t - t0) << '\n';
      }
      sub.spr1_forced_x_ = k_no_node;
      return 0;
    }
    online::ctrl = &c;
    auto begin = online::Timer::now();
    auto init_s = online::elapsed(process_start);
    auto fitch_total = 0.;
    for (auto i = 0; i <= cycles; ++i) {
      auto accepted = r.exact_batches_accepted_;
            auto ordinary = 0.;
      if (i) {
        auto tick = online::Timer::now();
        r.do_mcmc_steps(41700);
        ordinary = online::elapsed(tick);
        require(r.step_ == 41700LL * i && r.exact_batches_proposed_ == i, "ESS cadence");
        require(not cfg.b11 || c.calls == i, "ESS B11 cadence");
      } else {
        begin = online::Timer::now();
      }
      auto extra_s = 0.;
      auto extra_state = std::string{"-"};
      if (i && cfg.extra_every > 0 && i % cfg.extra_every == 0) {
        auto tick = online::Timer::now();
        auto d = extra16(r, panel.sizes, random, false);
        extra_s = online::elapsed(tick);
        extra_state = d.stop != 0 ? "stop" : d.taken ? "accept" : "reject";
        require(r.step_ == 41700LL * i, "ESS extra update changed the step count");
      }
      auto lr_state = std::string{"-"};
      auto lr_s = 0., lr_commit_s = 0.;
      auto lr_stops = std::string{"-"};
      if (i && cfg.lr_every > 0 && i % cfg.lr_every == 0) {
        auto acc = 0, stops = 0;
        lr_stops.clear();
        for (auto k = 0; k < cfg.lr_count; ++k) {
          auto dd = lr_move(r, panel.sizes, cfg.lr, lr_rng, false);
          lr_s += dd.seconds;
          lr_commit_s += dd.commit_s;
          acc += dd.taken;
          stops += dd.stop != 0;
          lr_stops += (k ? "," : "") + std::to_string(dd.stop) + (dd.taken ? "a" : dd.stop ? "" : "r");
        }
        lr_state = std::to_string(acc) + "/" + std::to_string(cfg.lr_count) + "/" + std::to_string(stops);
        require(r.step_ == 41700LL * i, "ESS long-range regraft changed the step count");
      }
      auto counts = ess_counts(r.tree_);
      require(counts.orig + counts.added == r.num_muts(), "ESS physical count");
      auto f = int64_t{-1};
      auto fs = 0.;
      if (fitch && (i % cfg.fitch_every == 0)) {
        auto tick = online::Timer::now();
        auto profile = cfg.profile_every > 0 && i % cfg.profile_every == 0;
        auto cols = std::vector<uint16_t>(profile ? online::V : 0);
        f = fitch->score(r.tree_, profile ? &cols : nullptr);
        if (profile) {
          prof << i;
          for (auto l = 0; l < online::V; ++l) { if (cols[l] >= 2) { prof << '\t' << l + 1 << ':' << cols[l]; } }
          prof << '\n';
        }
        fs = online::elapsed(tick);
        fitch_total += fs;
      }
      auto logp = r.log_posterior();
      require(std::isfinite(logp), "non-finite posterior");
      auto b11_rng = std::ostringstream{};
      b11_rng << c.select;
      out << i << '\t' << (i ? online::elapsed(begin) : 0.) << '\t' << r.num_muts() << '\t' << counts.orig << '\t'
          << counts.added << '\t' << -r.tree_.at_root().t / 365. << '\t' << 365. * r.mu() << '\t'
          << ess_mrca_age(r.tree_, x364, x750) << '\t' << logp << '\t' << r.skygrid_tau_ << '\t'
          << (r.exact_batches_accepted_ - accepted) << '\t'
          << (cfg.b11 && i ? c.result.status : std::string{"-"}) << '\t' << f << '\t' << fs
          << '\t' << ordinary << '\t' << (i % 100 == 0 ? online::digest(b11_rng.str()) : std::string{"-"}) << '\t' << extra_state
          << '\t' << extra_s << '\t' << lr_state << '\t' << lr_s << '\t' << lr_stops << '\t' << lr_commit_s << '\n';
      if (cfg.trees_every > 0 && i % cfg.trees_every == 0) {
        write_tree(prefix + ".tmp.nwk");
        auto in = std::ifstream{prefix + ".tmp.nwk"};
        trees_out << i << '\t' << in.rdbuf();
        trees_out.flush();
      }
      if (cfg.colprof_every > 0 && i % cfg.colprof_every == 0) {
        auto per = std::map<int,int>{};
        for (auto v : index_order_traversal(r.tree_)) {
          if (v == r.tree_.root) { continue; }
          for (const auto& m : r.tree_.at(v).mutations) { if (m.site < online::V) { ++per[m.site]; } }
        }
        colprof_out << i;
        for (const auto& [site, k] : per) { if (k >= 2) { colprof_out << '\t' << site + 1 << ':' << k; } }
        colprof_out << '\n';
      }
      if (i % 50 == 0) { out.flush(); }
    }
    out.close();
    online::ctrl = nullptr;
    write_tree(prefix + ".end.nwk");
    std::cout << std::setprecision(17) << "PASS ess cycles=" << cycles << " config=" << cfg.text
              << " init_s=" << init_s << " loop_s=" << online::elapsed(begin) << " fitch_s=" << fitch_total
              << " final=" << online::physical(r.tree_) << " rng=" << streams(r) << std::endl;
    return 0;
  }
