  struct Monitor16 {
    int j = -1, u = -1, b6 = 0, five = 0, tail = 0, variable = 0;
    double age_x = 0.;
    std::string res = "other", bases = "?????";
    bool strict = false;

    Monitor16(const Phylo_tree& tree, const online::Boundary14& panel, std::vector<int>& counts) {
      using C = online::Boundary14::Counts;
      int g = -1, x = -1, z = -1;
      bool have_x = false;
      std::fill(counts.begin(),counts.end(),0);
      auto visit = [&](auto&& self, int i) -> C {
        const auto& v = tree.at(i);
        if (i != tree.root) {
          for (const auto& m : v.mutations) {
            if (m.site >= online::V) { ++tail; }
            else { ++counts[m.site]; }
          }
        }
        if (v.is_tip()) {
          auto id = panel.panel.id.at(i);
          return {1,int(panel.g.contains(id)),int(id==364 || id==750),int(id==63 || id==173),0};
        }
        auto a = self(self,v.left_child());
        auto b = self(self,v.right_child());
        auto c = C{a.all+b.all,a.ng+b.ng,a.nx+b.nx,a.nz+b.nz,0};
        if (c.ng == 384 && c.all == 384) { g = i; }
        if (c.nx == 2 && not have_x) { age_x = -v.t/365.; have_x = true; }
        if (c.nx == 2 && c.all == 2) { x = i; }
        if (c.nz == 2 && c.all == 2) { z = i; }
        if (c.ng+c.nx == 386 && c.all == 386) { b6 = 1; }
        if (c.ng+c.nx+c.nz == 388 && u < 0) {
          u = i;
          if (c.all == 388 && x >= 0 && z >= 0 && u != tree.root) {
            for (auto h : {g,x,z}) {
              if (tree.at(h).parent == u) { continue; }
              j = tree.at(h).parent;
              require(tree.at(j).parent == u, "bad monitored triple");
            }
            require(j >= 0, "missing monitored edge");
            res = tree.at(z).parent == u ? "GX" : tree.at(x).parent == u ? "GZ" : "XZ";
          }
        }
        return c;
      };
      auto total = visit(visit,tree.root);
      require(total.all == 1043 && u >= 0 && age_x > 0 && g >= 0, "monitor leaf set");
      for (auto k = 0; k < 5; ++k) {
        auto site = static_cast<int>(watch16[k])-1;
        five += counts[site];
        auto state = index_of(tree.ref_sequence.at(site));
        for (auto node = u; node >= 0; node = tree.at(node).parent) {
          const auto& v = tree.at(node);
          auto found = false;
          for (auto [l,h] : v.missations.intervals) {
            if (l <= site && site < h) { state = 4; found = true; break; }
          }
          if (found) { break; }
          for (auto it = v.mutations.rbegin(); it != v.mutations.rend(); ++it) {
            if (it->site == site) { state = index_of(it->to); found = true; break; }
          }
          if (found) { break; }
        }
        bases[k] = "ACGTN"[state];
      }
      variable = std::accumulate(counts.begin(),counts.end(),0);
      strict = res == "GX" && bases == "ACCAC" && five == 5;
    }
  };

  // Recover only the B11 selector, which was external to the serialized Run.
  // Each non-self event ends in a recorded draw from open01.
  static auto restore_control16(online::Control& c, const std::string& file, int count) -> void {
    auto in = std::ifstream{file};
    auto line = std::string{};
    require(bool(std::getline(in,line)), "missing original B11 events");
    for (auto j = 1; j <= count; ++j) {
      require(bool(std::getline(in,line)), "short B11 events");
      auto row = std::istringstream{line};
      auto fields = std::array<std::string,17>{};
      for (auto& f : fields) { require(bool(std::getline(row,f,'\t')), "B11 event columns"); }
      auto k = std::uniform_int_distribution<int>{0,static_cast<int>(std::ssize(c.panel.eligible))-1}(c.select);
      require(std::stoi(fields[1]) == j && c.panel.id.at(c.panel.eligible[k]) == std::stoi(fields[2]),
              "historical selector sequence");
      if (fields[3] != "self") {
        auto wanted = std::stold(fields[16]);
        auto matched = false;
        for (auto i = 0; i < 64; ++i) {
          auto got = std::log(b11::junction_detail::open01(c.select));
          if (std::abs(got-wanted)<1.e-15L) { matched = true; break; }
        }
        require(matched, "missing historical B11 acceptance variate");
      }
    }
    c.calls = c.batches = count;
    std::cout << "PASS reconstructed B11 selections " << count << std::endl;
  }

  static auto run16(int argc, char** argv, const char* table18=nullptr) -> int {
    using namespace online;
    require(argc == 16 || argc == 17,
            "--b16 mode source run_seed b11_seed pair arm cycles period sha checkpoint choice accept paths prefix [events]");
    auto mode = std::string{argv[2]};
    const bool audit18 = table18 && mode=="audit18";
    if (audit18) { mode="live"; }
    auto seed = static_cast<unsigned>(std::stoul(argv[4]));
    auto pair = std::string{argv[6]}, arm = std::string{argv[7]}, source = std::string{argv[10]};
    auto cycles = std::stoi(argv[8]), period = std::stoi(argv[9]);
    auto stress = std::string{argv[11]} != "-";
    auto prefix = std::string{argv[15]};
    auto verify = mode == "control" || mode == "resume";
    require(verify || mode == "shadow" || mode == "live" || mode == "check", "unknown B16 mode");
    require((arm == "A" && period == 0) || (arm == "B" && period > 0), "inconsistent period");
    require(cycles > 0 && std::ssize(source) == 64 && (mode == "resume") == (argc == 17), "B16 arguments");
    auto snap = Snapshot{argv[3]};
    auto pool = ctpl::thread_pool{1};
    auto live = init(pool,snap,seed);
    auto& r = *live;
    if (stress) {
      restore15(r,argv[11]);
      auto file = std::ifstream{argv[11]};
      auto token = std::string{};
      for (auto k = 0; k < 9; ++k) { file >> token; }
      auto version = int64_t{};
      require(bool(file >> version) && r.ref_cum_Q_l_is_current(), "restored reference");
      r.ref_version_ = version;
      r.invalidate_derived_quantities_same_reference();
      verify_bound(r);
      if (mode != "resume") {
        r.bitgen_.seed(seed);
        r.subbitgens_.at(0).seed(r.bitgen_());
      }
    }
    auto panel = Panel{r.tree_,r.calibrations_,{1841399,2539443,2572713,1865006}};
    auto monitor = Boundary14{prefix,panel,r.calibrations_};
    auto c = Control{panel,std::stoull(argv[5])};
    c.enabled = c.lazy = true;
    if (table18) {
      std::ifstream file18{table18};
      require(file18.is_open(),"B18 missing priority file");
      c.priority18=::b18::Frozen{panel,file18};
      c.audit=audit18;
      c.lazy=!audit18;
    }
    auto start_step = r.step_;
    auto start_batches = r.exact_batches_proposed_;
    require(start_step == 41700LL*start_batches && r.next_global_move_step_ <= start_step &&
            r.local_moves_per_global_move_ == 41700 && (not stress || start_batches == 2306), "start schedule");
    if (mode == "resume") { restore_control16(c,argv[16],start_batches); }
    auto random = Streams16{::b15::RNG{std::stoull(argv[12])},::b15::RNG{std::stoull(argv[13])},
                            ::b15::RNG{std::stoull(argv[14])}};
    auto original = random;
    guard15(r);
    audit(r);
    if (mode == "check") { return equivalence16(r,panel,random,c.seed); }
    ctrl = &c;
    auto open_file = [&](const std::string& suffix) {
      require(not std::filesystem::exists(prefix+suffix), "output exists");
      auto f = std::ofstream{prefix+suffix};
      f.exceptions(std::ios::badbit | std::ios::failbit);
      f << std::setprecision(19);
      return f;
    };
    auto out = open_file(".tsv"), events = open_file(".extra"), original_events = open_file(".b11");
    auto sites = open_file(".sites");
    const bool instrument20=mode=="live" && !table18 && !stress && period==0 &&
        !std::getenv("DELPHY_B19_ROOT") && !std::getenv("DELPHY_B17_TRACE") &&
        !std::getenv("DELPHY_B15_CAPTURE");
    const auto env20=std::getenv("DELPHY_B20_MODE");
    const auto seed20=std::getenv("DELPHY_B20_SEED");
    const auto mode20=std::string{env20 ? env20 : ""};
    require((!env20 && !seed20) || (instrument20 && seed20 &&
            (mode20=="live" || mode20=="audit")), "H20 single-arm setup");
    auto hlog20=std::ofstream{}, slog20=std::ofstream{};
    auto random20=std::mt19937_64{};
    if (instrument20) slog20=open_file(".scale20");
    if (env20) {
      random20.seed(std::stoull(seed20));
      hlog20=open_file(".h20");
      hlog20<<"cycle\tvalid\taccepted\tT0\tT1\tproposed\tlogmh\tlogu\tkA\tkB\tmove_s"
                "\tjac\tdeltaG\tdeltaCoal\tuniform\tfold_error\tforward_error\trev_error\trefresh_s\ta\tb\n";
    }
    auto deep21=std::ofstream{};
    const auto capture=std::getenv("DELPHY_B21_CAPTURE")!=nullptr;
    if (capture) {
      require(instrument20 && !env20 && !seed20 && cycles==2500,"B21 A only");
      deep21=open_file(".deep21");
    }
    const auto env22=std::getenv("DELPHY_B22_MODE");
    const auto seed22=std::getenv("DELPHY_B22_SEED");
    const auto mode22=std::string{env22 ? env22 : ""};
    require((!env22 && !seed22) || (instrument20 && !env20 && !seed20 && !capture && seed22 &&
            (mode22=="live" || mode22=="audit")), "Y22 single-arm setup");
    auto ylog22=std::ofstream{};
    auto random22=std::mt19937_64{};
    if (env22) {
      const auto key=std::stoull(seed22);
      require(std::to_string(key)==seed22,"Y22 seed format");
      random22.seed(key);
      std::cout<<"B22 seed="<<key<<" mode="<<mode22<<" sigma=1750"<<std::endl;
      ylog22=open_file(".y22");
      ylog22<<"cycle\tvalid\taccepted\tT0\tT1\tL0\tL1\tY0\tY1\tmu\tproposed\tlogmh\tlogu"
             "\tkTL\tkTY\tkY1\tkY2\tmove_s\tjac\tdeltaG\tdeltaCoal\tuniform\tfold_error"
             "\tforward_error\trev_error\trefresh_s\treason\tverified\tmutations\n";
    }
    auto r19=std::ofstream{};
    auto first19=std::vector<int>{}, second19=std::vector<int>{};
    const auto enabled19=std::getenv("DELPHY_B19_ROOT")!=nullptr;
    if (enabled19) {
      require(mode=="live" && !stress && !audit18 && std::getenv("DELPHY_B17_TRACE")==nullptr &&
              std::getenv("DELPHY_B15_CAPTURE")==nullptr,"B19 fresh live replays only");
      r19=open_file(".root19");
    }
    auto f17=std::ofstream{}, p17=std::ofstream{}, components=std::ofstream{};
    if (std::getenv("DELPHY_B17_TRACE")!=nullptr) {
      require(mode=="live" && !stress,"B17 diagnostic: formal replays only");
      f17=open_file(".sites17");
      p17=open_file(".odds17");
      f17 << "cycle\tphase\tsite\tM\tD\tF\n";
      p17 << "cycle\tx\ttarget\told\tstatus\tlegal\tnsource\tqf\tqr\talpha\tprob\n";
      components=open_file(".terms17");
      components << "cycle\tx\tdraw\tage_days\tseq\tcoal\tcal\tpartner\tage\tselection\tell\tflat\tnear\ttree\n";
      terms17=&components;
      states17=&f17; odds17=&p17;
    }
    original_events << event_header;
    out << "pair\tarm\tsource_sha\tcycle\telapsed_s\tnumMuts\tage_X\tB6\trootHeight\tclockRate\tposterior\ttau"
           "\tresolution\tU5\tM5\tstrict\tdue\teligible\ttarget\taccepted\tlocal_ok\tdirect_hit\textra_s"
           "\toriginal_M\ttail_M\tpre_strict\tpre_resolution\tpre_five\tpre_U5\tpre_B6\tstep\tbatch_accept"
           "\tpos63\tbefore_pos\tref_version\tmodel_sha\ttree_sha\trng_sha\tb11_rng_sha";
    for (auto k = 0; k < std::ssize(sky(r).gamma()); ++k) { out << "\tlogNe_" << k; }
    out << std::endl;
    events << "cycle\tsource\tanchor\tj\tstop\treason\tmask\tbranches\told\tproposal\tage_days\tforward\treverse"
              "\tlogqx\tlogqy\tell\tlogu\taccepted\ttarget\tbefore_M\tafter_M\tselection_s\tbuild_s\tproposal_s"
              "\thistory_write_s\tcopy_refresh_s\textra_s\tstale_table_refresh" << std::endl;
    auto counts = std::vector<int>(V);
    auto burden = std::array<std::vector<int>,2>{std::vector<int>(V),std::vector<int>(V)};
    auto schedule = b16_bench::Cadence{static_cast<uint64_t>(period)};
    auto begin = Timer::now();
    auto initial_calls = c.calls;
    for (auto i = 0; i <= cycles; ++i) try {
      tick17=i;
      auto accepted = r.exact_batches_accepted_;
      if (i) {
        r.do_mcmc_steps(41700);
        require(c.calls == initial_calls+i && c.batches == initial_calls+i && c.result.after == r.num_muts() &&
                c.result.final_pos == panel.position(r.tree_), "ordinary cadence or B11 ledger");
        c.result.write(original_events,pair[0]=='S' ? -std::stoi(pair.substr(1)) : std::stoi(pair),i);
      }
      // Exact-target composition at the completed ordinary cycle boundary.
      if (i && env20) step20(r,panel.sizes,i,random20,mode20=="audit",hlog20);
      if (i && env22) step22(r,panel.sizes,i,random22,mode22=="audit" || i==1 || i%250==0,ylog22);
      if (instrument20) scale20(r,i,slog20);
      if (capture && i%10==0) capture21(r,panel.sizes,i,deep21);
      auto before = r.num_muts();
      auto pre = Monitor16{r.tree_,monitor,counts};
      require(before == pre.variable+pre.tail, "pre-event count");
      trace17(r.tree_,"before_extra",&counts);
      auto d = Draw16{};
      auto extra = 0.;
      auto due = i && schedule.tick(i,[&] {
        auto tick = Timer::now();
        if (mode == "shadow") {
          auto copy = random;
          auto initial = online::physical(r.tree_);
          auto reference = std::make_unique<Run>(r);
          verify_bound(*reference);
          auto base = test15::layout(reference->tree_,r.calibrations_,r.calibration_nodes_,.1);
          auto pick = base.draw(copy.choice);
          d = extra16(r,panel.sizes,random,true);
          require(pick.j == d.j && static_cast<int>(pick.stop) == d.stop, "live route");
          if (d.stop == 0) {
            auto tips = test15::observations(reference->tree_,panel.sizes);
            auto f = step15(*reference,d.j,panel.sizes,b15::Extension::all_cherries,.1,copy.choice,
                            watch16,tips,0,-1,&copy.accept,&copy.paths);
            require(f.candidate == d.candidate && std::abs(f.full-d.ell)<5.e-6 && f.taken == d.taken &&
                    f.logu == d.logu && f.identity<2.e-6 && f.proposed_age == d.age, "live density");
            if (d.taken) {
              audit(r);
              require(mark15(r) == mark15(*reference), "live refreshed cache");
            }
            std::cout << "SHADOW " << i << ' ' << d.taken << ' ' << d.refreshed << ' '
                      << std::abs(f.full-d.ell) << ' ' << f.identity << ' ' << f.cache_error << std::endl;
          }
          require(copy == random && streams(r) == streams(*reference) && model(r) == model(*reference) &&
                  online::physical(r.tree_) == (d.taken ? d.candidate : initial), "live commit or rejection");
        } else {
          d = extra16(r,panel.sizes,random,false);
        }
        extra = elapsed(tick);
      });
      auto eligible = due && d.stop == 0;
      auto target = eligible && d.j == pre.j;
      auto state = d.taken ? Monitor16{r.tree_,monitor,counts} : pre;
      trace17(r.tree_,"end",&counts);
      require(r.num_muts() == state.variable+state.tail && r.step_ == start_step+41700LL*i &&
              r.exact_batches_proposed_ == start_batches+i, "end of cycle");
      if (due) {
        auto reasons = std::array<const char*,4>{"eligible","no_edge","root_parent","hard_anchor"};
        auto why = eligible ? (d.taken ? "accept" : "mh_reject") : reasons.at(d.stop);
        events << i << '\t' << d.route << '\t' << d.anchor << '\t' << d.j << '\t' << d.stop << '\t' << why
               << '\t' << d.mask << '\t' << (eligible ? 5+2*std::popcount(unsigned(d.mask)) : 0)
               << '\t' << d.before << '\t' << d.after << '\t' << d.age << '\t' << d.p << '\t' << d.rp << '\t'
               << d.qx << '\t' << d.qy << '\t' << d.ell << '\t' << d.logu << '\t' << d.taken << '\t' << target
               << '\t' << before << '\t' << r.num_muts() << '\t' << d.select << '\t' << d.build << '\t' << d.proposal
               << '\t' << d.history << '\t' << d.stage << '\t' << extra << '\t' << d.refreshed << std::endl;
      }
      for (auto k = 0; k < 2; ++k) {
        if (i > (k+1)*cycles/5) {
          for (auto l = 0; l < V; ++l) { burden[k][l] += counts[l]; }
        }
      }
      if (enabled19) {
        first19.push_back(counts.at(4695-1));
        second19.push_back(counts.at(44957-1));
        if (i%50==0 || i==cycles) {
          capture19(r,panel.sizes,i,r19,first19,second19);
          first19.clear();
          second19.clear();
        }
      }
      auto model_sha = model(r);
      auto detailed = verify || i == 0;
      auto physical_sha = detailed ? physical(r.tree_) : "NA";
      auto rng_sha = detailed ? streams(r) : "NA";
      auto b11_rng = std::ostringstream{};
      b11_rng << c.select;
      auto logp = r.log_posterior();
      require(std::isfinite(logp), "non-finite posterior");
      if (not i) { begin = Timer::now(); }
      out << pair << '\t' << arm << '\t' << source << '\t' << i << '\t' << (i ? elapsed(begin) : 0.) << '\t'
          << r.num_muts() << '\t' << state.age_x << '\t' << state.b6 << '\t' << -r.tree_.at_root().t/365.
          << '\t' << 365.*r.mu() << '\t' << logp << '\t' << r.skygrid_tau_ << '\t' << state.res << '\t'
          << state.bases << '\t' << state.five << '\t' << state.strict << '\t' << due << '\t' << eligible << '\t'
          << target << '\t' << d.taken << '\t' << (pre.j>=0) << '\t' << (target && d.taken && state.strict)
          << '\t' << extra << '\t' << state.variable << '\t' << state.tail << '\t' << pre.strict << '\t'
          << pre.res << '\t' << pre.five << '\t' << pre.bases << '\t' << pre.b6 << '\t' << r.step_ << '\t'
          << r.exact_batches_accepted_-accepted << '\t' << panel.position(r.tree_) << '\t'
          << (i ? c.result.prior_pos : panel.position(r.tree_)) << '\t' << r.ref_version_ << '\t' << model_sha
          << '\t' << physical_sha << '\t' << rng_sha << '\t' << digest(b11_rng.str());
      for (auto v : sky(r).gamma()) { out << '\t' << v; }
      out << std::endl;
    } catch (...) {
      std::cerr << "FIRST_ERROR cycle=" << i << " step=" << r.step_ << std::endl;
      throw;
    }
    auto seconds = elapsed(begin);
    require(period || random == original, "disabled block consumed random draws");
    sites << "site\tsum20\tsum40\n";
    for (auto i = 0; i < V; ++i) { sites << i+1 << '\t' << burden[0][i] << '\t' << burden[1][i] << '\n'; }
    if (states17) { f17.close(); p17.close(); components.close(); terms17=nullptr; states17=nullptr; odds17=nullptr; }
    if (env22) ylog22.close();
    if (env20) hlog20.close();
    if (instrument20) slog20.close();
    if (capture) deep21.close();
    if (enabled19) r19.close();
    ctrl = nullptr;
    std::cout << std::setprecision(17) << "PASS cycles=" << cycles << " blocks=" << schedule.calls
              << " elapsed=" << seconds << " final=" << physical(r.tree_) << " rng=" << streams(r) << std::endl;
    return 0;
  }
