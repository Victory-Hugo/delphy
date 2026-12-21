  // --lrsmall SCENARIO CHAINS CYCLES LRN SEED PREFIX [check|truth]: the long-range regraft combined with Delphy's ordinary
  // updates on a small generated data set.  Arm 0 runs the ordinary updates only, arm 1 adds LRN proposals after
  // every cycle; every chain starts from its own dispersed random tree with the same tip data.  One row per cycle
  // in PREFIX.tsv (arm, chain, cycle, topology, node times, event count, log posterior).
  static auto lrsmall(int argc, char** argv) -> int {
    require(argc == 8 || (argc == 9 && (std::string{argv[8]} == "check" || std::string{argv[8]} == "truth")),
            "--lrsmall scenario chains cycles lrn seed prefix [check|truth]");
    // truth: every chain starts from the generating state, an exact posterior draw, so every later state is one too.
    auto checking = argc == 9 && std::string{argv[8]} == "check";
    auto from_truth = argc == 9 && std::string{argv[8]} == "truth";
    auto checked = 0, failed = 0;
    auto worst = 0.0, worst_q = 0.0;
    auto which = std::stoi(argv[2]);
    auto chains = std::stoi(argv[3]);
    auto cycles = std::stoi(argv[4]);
    auto lrn = std::stoi(argv[5]);
    auto seed = std::stoull(argv[6]);
    auto prefix = std::string{argv[7]};
    auto scale = 3.0e4;  // days
    auto all = std::vector<lrtest::Scenario>{};
    {
      auto a = lrtest::Scenario{"run_basic6", 6, 40, {0, 0, 0, 0}, 0.5, scale, false, 2, 0.0, 0.0, false};
      a.cfg.bins = 8;
      all.push_back(a);
      auto b = lrtest::Scenario{"run_missing_hetero7", 7, 30, {0, 0, 0, 0}, 0.4, scale, true, 3, 0.2, 0.05, false};
      b.cfg.shortlist = 4;
      all.push_back(b);
      auto c = lrtest::Scenario{"run_slow8", 8, 60, {0, 0, 0, 0}, 0.12, scale, false, 2, 0.0, 0.0, false};
      all.push_back(c);
    }
    require(which >= 0 && which < std::ssize(all), "lrsmall scenario");
    const auto& sc = all[which];
    auto g = lrc::Engine{seed};
    auto in = lrtest::random_instance(sc, g);
    auto tail = lrc::Tail{};
    auto data = lrtest::draw_state(sc, in, g, tail);
    auto out = std::ofstream{prefix + ".tsv"};
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(12) << "arm\tchain\tcycle\ttopology\troot_t\tt01\tt02\tnum_muts\tlogp\tlr_acc\n";
    auto topo = [](const Phylo_tree& t) {
      auto go = [&](auto&& self, int v) -> std::string {
        if (t.at(v).is_tip()) { return t.at(v).name; }
        auto a = self(self, t.at(v).children[0]), b = self(self, t.at(v).children[1]);
        if (b < a) { std::swap(a, b); }
        return "(" + a + "," + b + ")";
      };
      return go(go, t.root);
    };
    auto mrca_t = [](const Phylo_tree& t, const std::string& x, const std::string& y) {
      auto find = [&](const std::string& n) { for (auto v = 0; v < std::ssize(t); ++v) { if (t.at(v).name == n) { return v; } } return -1; };
      auto up = std::set<int>{};
      for (auto v = find(x); v != k_no_node; v = t.at(v).parent) { up.insert(v); }
      auto v = find(y);
      while (!up.contains(v)) { v = t.at(v).parent; }
      return t.at(v).t;
    };
    // The generating state is a draw from the joint model the chains target: its summaries are the truth for
    // simulation-based calibration.
    {
      auto muts = 0;
      for (auto v = 0; v < std::ssize(data); ++v) { muts += static_cast<int>(std::ssize(data.at(v).mutations)); }
      auto truth = std::ofstream{prefix + ".truth.tsv"};
      truth.exceptions(std::ios::badbit | std::ios::failbit);
      truth << std::setprecision(12) << "topology\troot_t\tt01\tt02\tnum_muts\n"
            << topo(data) << '\t' << data.at_root().t << '\t' << mrca_t(data, "T0", "T1") << '\t' << mrca_t(data, "T0", "T2")
            << '\t' << muts << '\n';
    }
    // Generic GTR from the generator.
    auto m = parse_subst_model("GTR+FO");
    for (auto a : k_all_real_seq_letters) { m.pi_a[a] = in.pi[index_of(a)]; }
    auto i = 0;
    for (auto [a, b] : exchangeability_pairs()) { m.class_rate.at(i++) = in.q[index_of(a)][index_of(b)] / in.pi[index_of(b)]; }
    const auto ref = m.class_rate.at(k_reference_exchangeability);
    for (auto& v : m.class_rate) { v /= ref; }
    m.mu = 1.0;
    m.validate();
    auto unit = m.derive_site_evo_model();
    m.mu = in.q[0][1] / unit.q_ab[Real_seq_letter::A][Real_seq_letter::C];
    auto check = m.derive_site_evo_model();
    for (auto a : k_all_real_seq_letters) {
      for (auto b : k_all_real_seq_letters) {
        close(m.mu * check.q_ab[a][b], in.q[index_of(a)][index_of(b)], 1e-12 * std::abs(in.q[0][0]) + 1e-300, "small GTR");
      }
    }
    auto sky_model = std::make_shared<Skygrid_pop_model>(in.knots, in.gamma, Skygrid_pop_model::Type::k_staircase);
    for (auto arm = 0; arm < 2; ++arm) {
      for (auto c = 0; c < chains; ++c) {
        auto start = from_truth ? data : lrtest::random_start(data, in, scale, g);
        auto pool = ctpl::thread_pool{1};
        auto chain_seed = static_cast<unsigned>(seed * 1000 + arm * 100 + c);
        auto p = std::make_unique<Run>(pool, std::mt19937{chain_seed}, chain_seed, start, scale / 50);
        auto& r = *p;
        r.set_num_parts(1);
        r.set_topology_moves_enabled(true);
        r.set_skip_fixed_tip_moves(true);
        r.set_subst_model(m);
        r.set_mu(m.mu);
        r.set_alpha_move_enabled(false);
        r.set_mu_move_enabled(false);
        r.set_subst_frequencies_move_enabled(false);
        r.set_subst_exchangeability_move_enabled(false);
        r.set_pop_model(sky_model);
        r.set_pop_moves_per_global_move(0);
        r.set_skygrid_tau_move_enabled(false);
        r.set_coal_prior_fixed_t_step(scale / 50);
        r.set_exact_coalescent_correction(true);
        r.set_local_moves_per_global_move(20 * static_cast<int>(std::ssize(start)));
        bind(r);
        guard15(r);
        auto lr_rng = ::b15::RNG{seed * 7919 + arm * 31 + c};
        auto cfg = sc.cfg;
        auto steps = 20 * static_cast<int>(std::ssize(start));
        for (auto k = 0; k <= cycles; ++k) {
          auto acc = 0;
          if (k) {
            r.do_mcmc_steps(steps);
            if (arm == 1) {
              for (auto j = 0; j < lrn; ++j) {
                auto d = lr_move(r, {0, 0, 0, 0}, cfg, lr_rng, checking);
                require(d.stop != lrc::k_invalid, "lrsmall invalid LR proposal");
                if (checking && d.stop == lrc::k_none) {
                  ++checked;
                  auto e = std::abs(d.check_error), eq = std::abs(d.check_q);
                  if (!(e <= 1e-6) || !(eq <= 1e-9)) { ++failed; }
                  worst = std::max(worst, e);
                  worst_q = std::max(worst_q, eq);
                }
                acc += d.taken;
              }
            }
          }
          const auto& t = r.tree_;
          out << arm << '\t' << c << '\t' << k << '\t' << topo(t) << '\t' << t.at_root().t << '\t' << mrca_t(t, "T0", "T1")
              << '\t' << mrca_t(t, "T0", "T2") << '\t' << r.num_muts() << '\t' << r.log_posterior() << '\t' << acc << '\n';
        }
        if (not r.ref_cum_Q_l_is_current()) { (void)r.cur_ref_cum_Q_l(); }
        if (not r.ref_site_stats_inputs_unchanged()) { (void)r.cur_ref_site_stats(); }
        bind(r);
        audit(r);
      }
    }
    if (checking) {
      std::cout << "lrsmall_check checked " << checked << " failed " << failed << " worst " << worst << " worst_q " << worst_q
                << std::endl;
      if (failed || checked == 0) { return 3; }
    }
    std::cout << "PASS lrsmall " << sc.name << " chains " << chains << " cycles " << cycles << std::endl;
    return 0;
  }
