  // --lrequiv small SCENARIO CYCLES COUNT SEED [truth]
  // --lrequiv snapshot PATH RUN_SEED CYCLES COUNT SEED A,C,G,T NARROW
  // The long-range regraft of the research driver (lr_move with the default settings after every cycle, as --ess
  // does) and the one built into Run (Run::Long_range_regraft_settings), from the same state and seeds.  After
  // every cycle of one batch the two runs must have identical trees (topology, times, mutations, missations,
  // reference), log posteriors, steps, calibration nodes and random number generators.  A third run with the
  // built-in regraft advances three batches per call and is compared at those cycles.
  static auto lr_state_text(const Run& r) -> std::string {
    auto o = std::ostringstream{};
    o << std::hexfloat;
    const auto& t = r.tree_;
    o << "root " << t.root << " ref ";
    for (auto c : t.ref_sequence) { o << to_char(c); }
    o << '\n';
    for (auto v = 0; v < std::ssize(t); ++v) {
      const auto& n = t.at(v);
      o << v << ' ' << n.name << ' ' << n.parent << ' ' << n.t;
      for (auto c : n.children) { o << " c" << c; }
      for (const auto& m : n.mutations) { o << " m" << to_char(m.from) << m.site << to_char(m.to) << '@' << m.t; }
      for (auto [lo, hi] : n.missations.intervals) { o << " x" << lo << '-' << hi; }
      for (const auto& [site, from] : n.missations.from_states) { o << " f" << site << to_char(from); }
      o << '\n';
    }
    o << "cal";
    for (auto c : r.calibration_nodes_) { o << ' ' << c; }
    o << "\nstep " << r.step_ << " logp " << r.log_posterior() << '\n';
    return o.str();
  }

  static auto lrequiv(int argc, char** argv) -> int {
    require(argc >= 3, "--lrequiv small|snapshot ...");
    auto mode = std::string{argv[2]};
    auto pool = ctpl::thread_pool{1};
    auto base = std::unique_ptr<Run>{};
    auto cycles = 0, count = 0;
    auto lr_seed = uint64_t{0};
    auto sizes = online::Tail{0, 0, 0, 0};
    auto steps = 0;
    auto data_holder = std::optional<Phylo_tree>{};
    std::shared_ptr<Skygrid_pop_model> sky_model;
    if (mode == "small") {
      require(argc == 7 || (argc == 8 && std::string{argv[7]} == "truth"), "--lrequiv small SCENARIO CYCLES COUNT SEED [truth]");
      auto which = std::stoi(argv[3]);
      cycles = std::stoi(argv[4]);
      count = std::stoi(argv[5]);
      lr_seed = std::stoull(argv[6]);
      auto scale = 3.0e4;
      auto all = std::vector<lrtest::Scenario>{
          lrtest::Scenario{"run_basic6", 6, 40, {0, 0, 0, 0}, 0.5, scale, false, 2, 0.0, 0.0, false},
          lrtest::Scenario{"run_missing_hetero7", 7, 30, {0, 0, 0, 0}, 0.4, scale, true, 3, 0.2, 0.05, false},
          lrtest::Scenario{"run_slow8", 8, 60, {0, 0, 0, 0}, 0.12, scale, false, 2, 0.0, 0.0, false},
          lrtest::Scenario{"run_grouped6", 6, 20, {2, 1, 1, 2}, 0.15, scale, true, 2, 0.1, 0.0, false},
      };
      require(which >= 0 && which < std::ssize(all), "lrequiv scenario");
      const auto& sc = all[which];
      auto g = lrc::Engine{lr_seed};
      auto in = lrtest::random_instance(sc, g);
      auto tail = lrc::Tail{};
      auto data = lrtest::draw_state(sc, in, g, tail);
      for (auto c = 0; c < 4; ++c) { sizes[c] = static_cast<int>(tail[c]); }
      auto start = argc == 8 ? data : lrtest::random_start(data, in, scale, g);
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
      sky_model = std::make_shared<Skygrid_pop_model>(in.knots, in.gamma, Skygrid_pop_model::Type::k_staircase);
      auto run_seed = static_cast<unsigned>(lr_seed * 1000 + 7);
      base = std::make_unique<Run>(pool, std::mt19937{run_seed}, run_seed, start, scale / 50);
      auto& r = *base;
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
      steps = 20 * static_cast<int>(std::ssize(start));
      r.set_local_moves_per_global_move(steps);
      bind(r);
      guard15(r);
    } else if (mode == "snapshot") {
      require(argc == 10, "--lrequiv snapshot PATH RUN_SEED CYCLES COUNT SEED A,C,G,T NARROW");
      auto snap = Snapshot{argv[3]};
      auto run_seed = static_cast<unsigned>(std::stoul(argv[4]));
      cycles = std::stoi(argv[5]);
      count = std::stoi(argv[6]);
      lr_seed = std::stoull(argv[7]);
      auto in = std::istringstream{argv[8]};
      auto field = std::string{};
      for (auto c = 0; c < 4; ++c) {
        require(static_cast<bool>(std::getline(in, field, ',')), "grouped site counts A,C,G,T");
        sizes[c] = std::stoi(field);
      }
      base = init(pool, snap, run_seed);
      auto mix = Local_move_mix{.spr1_wide_fraction = .001};
      mix.spr1_narrow_max_muts = std::stoi(argv[9]);
      base->set_local_move_mix(mix);
      guard15(*base);
      audit(*base);
      steps = base->local_moves_per_global_move_;
    } else {
      require(false, "--lrequiv small|snapshot");
    }
    require(cycles > 0 && count > 0 && lr_seed != 0, "lrequiv cycles, count and seed");
    auto mix64 = [](uint64_t z) { z += 0x9e3779b97f4a7c15ULL; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                                  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); };

    // Research arm: exactly the cadence of --ess.
    auto research = std::make_unique<Run>(*base);
    auto lr_rng = ::b15::RNG{mix64(lr_seed + 3)};
    // Built-in arms.
    auto settings = Run::Long_range_regraft_settings{};
    settings.every = 1;
    settings.count = count;
    settings.seed = lr_seed;
    for (auto c = 0; c < 4; ++c) { settings.grouped_constant_sites[c] = sizes[c]; }
    auto builtin = std::make_unique<Run>(*base);
    builtin->set_long_range_regraft_settings(settings);
    auto chunked = std::make_unique<Run>(*base);
    chunked->set_long_range_regraft_settings(settings);
    // Control without the regraft: does the call size change the chain of the ordinary moves alone?
    auto plain1 = std::make_unique<Run>(*base), plain3 = std::make_unique<Run>(*base);
    auto plain_same = 0;
    require(lr_state_text(*research) == lr_state_text(*builtin), "lrequiv initial state");

    auto taken = 0, stops = 0, chunk_same = 0, chunk_checked = 0;
    for (auto i = 1; i <= cycles; ++i) {
      research->do_mcmc_steps(steps);
      for (auto k = 0; k < count; ++k) {
        auto d = lr_move(*research, sizes, Lr_config{}, lr_rng, false);
        taken += d.taken;
        stops += d.stop != 0;
      }
      builtin->do_mcmc_steps(steps);
      auto a = lr_state_text(*research), b = lr_state_text(*builtin);
      if (a != b || not (research->bitgen_ == builtin->bitgen_) || not (research->subbitgens_ == builtin->subbitgens_) ||
          not (lr_rng == builtin->long_range_regraft_bitgen_)) {
        std::cout << "FAIL lrequiv cycle " << i << " state " << (a == b ? "same" : "differs") << " bitgen "
                  << (research->bitgen_ == builtin->bitgen_) << " lr_rng " << (lr_rng == builtin->long_range_regraft_bitgen_)
                  << std::endl;
        return 3;
      }
      plain1->do_mcmc_steps(steps);
      if (i % 3 == 0) {
        chunked->do_mcmc_steps(3 * steps);
        plain3->do_mcmc_steps(3 * steps);
        ++chunk_checked;
        chunk_same += lr_state_text(*chunked) == b;
        plain_same += lr_state_text(*plain3) == lr_state_text(*plain1);
      }
    }
    const auto& n = builtin->long_range_regraft_counts();
    require(n.proposed == int64_t{cycles} * count && n.accepted == taken && n.stopped == stops, "lrequiv counts");
    if (not builtin->ref_cum_Q_l_is_current()) { (void)builtin->cur_ref_cum_Q_l(); }
    if (not builtin->ref_site_stats_inputs_unchanged()) { (void)builtin->cur_ref_site_stats(); }
    bind(*builtin);
    audit(*builtin);
    std::cout << "PASS lrequiv " << mode << " cycles " << cycles << " proposals " << n.proposed << " accepted "
              << n.accepted << " stopped " << n.stopped << " | three-batch calls identical at " << chunk_same << "/"
              << chunk_checked << " checks (without the regraft: " << plain_same << "/" << chunk_checked << ")" << std::endl;
    return 0;
  }
