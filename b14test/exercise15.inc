  static auto exercise15(Run& r, const online::Panel& panel, int pair, int cycle, const std::string& prefix,
                         uint64_t seed, const std::string& suite) -> int {
    using namespace test15;
    auto& t = r.tree_;
    guard15(r);
    auto base = layout(t,r.calibrations_,r.calibration_nodes_,.1);
    auto orig = mark15(r);
    auto tips = observations(t,panel.sizes);
    const auto watch = math::Watch{35716,40016,41982,58228,65515};
    auto roots = std::array<int,3>{-1,t.at(panel.node.at(364)).parent,t.at(panel.node.at(63)).parent};
    for (auto k = 0; k < std::ssize(r.calibration_nodes_); ++k) {
      if (std::ssize(r.calibrations_.calibrations[k].taxa) == 384) { roots[0] = r.calibration_nodes_[k]; }
    }
    auto target = -1;
    for (auto j : base.edges()) {
      if (t.at(j).parent == t.root || std::ranges::find(base.anchors(),j) != base.anchors().end()) { continue; }
      auto b = base.block(j);
      if (cycle < 100 && std::ssize(b.expand) >= 1) { target = j; break; }
      if (std::is_permutation(roots.begin(),roots.end(),b.roots.begin())) { target = j; break; }
    }
    require(target >= 0, "diagnostic block not found");
    auto key = base.block(target);
    if (cycle >= 100) {
      require(key.anchor_count == 1 && key.expand.size() == 2 && t.at(panel.node.at(750)).parent == roots[1] &&
              t.at(panel.node.at(173)).parent == roots[2], "target geometry");
    }
    auto slot = std::ranges::find(key.roots,cycle < 100 ? key.expand.front() : roots[2])-key.roots.begin();
    auto z_only = static_cast<sel::Extension>(static_cast<int>(sel::Extension::slot_0)+slot);
    boundary_checks15(base,target);
    measure15(r,target,pair,cycle,prefix,seed);
    auto out = std::ofstream{prefix+".tsv"};
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(18)
        << "pair\tcycle\tcase\tmask\tj\told\tnew\tage\tselection\tlog_s_ratio\tqGX\tqGZ\tqXZ\tlogqx\tlogqy"
        << "\told_h\tnew_h\tdG\tdC\tdA\tdOther\tell\tfull\tback\tlogu\tnatural\tcommit\told_M\tnew_M"
        << "\tlocal_old\tlocal_new\told_returns\tnew_returns\ttail_before\ttail_after\tfull_err\tpath_err"
        << "\tidentity_err\tcache_err\tpropose_s\trefresh_s\tchecked_s\ttree_sha\tcandidate_sha\tkept_sha\n";
    auto label = [&](int j,int outside) -> std::string {
      if (j != target || cycle < 100) { return std::to_string(outside); }
      if (outside == roots[2]) { return "GX"; }
      return outside == roots[1] ? "GZ" : "XZ";
    };
    auto sequence = uint64_t{};
    auto test = [&](const std::string& tag, int j, int mode, int fault, int forced, double rho, bool advance) {
      std::cout << "START " << tag << ' ' << j << ' ' << mode << ' ' << fault << ' ' << forced << std::endl;
      auto ext = mode == 0 ? sel::Extension::none : mode == 4 ? z_only : sel::Extension::all_cherries;
      auto mark = math::RNG{seed + ++sequence};
      auto prior = mark;
      auto run = std::make_unique<Run>(r);
      verify_bound(*run);
      if (tag == "return_fixture") { return_fixture15(*run,panel.sizes,j,base); }
      auto initial = mark15(*run);
      auto before_cum = run->ref_cum_Q_l_;
      auto ids = base.block(j,ext);
      auto d = Result15{};
      try {
        d = step15(*run,j,panel.sizes,ext,rho,mark,watch,tips,fault,forced);
        require(fault < 1 || fault > 3, "injection missed");
      } catch (const Injected& interrupted) {
        require(interrupted.point == fault, "unexpected injection");
        audit(*run);
        require(initial == mark15(*run) && run->ref_cum_Q_l_ == before_cum && prior != mark && orig == mark15(r),
                "interruption rollback");
        std::cout << "PASS interrupted " << fault << ' ' << initial.tree << ' ' << initial.cache << std::endl;
        return;
      }
      auto after = mark15(*run);
      if (tag == "return_fixture") {
        require(d.old_returns > 0 && d.tail_old > 0, "old tail return lost");
      }
      if (not d.taken) {
        require(initial == after && run->ref_cum_Q_l_ == before_cum && prior != mark, "rejection rollback");
      } else {
        require(after.tree == d.candidate && initial.model == after.model && initial.streams == after.streams,
                "accepted transaction");
      }
      audit(*run);
      require(orig == mark15(r), "original changed");
      auto q = std::array<long double,3>{};
      for (auto h = 0; h < 3; ++h) {
        auto root = ids.roots[2-h];
        if (cycle >= 100 && j == target) {
          auto idx = std::ranges::find(roots,root)-roots.begin();
          q.at(2-idx) = d.q[h];
        } else { q[h] = d.q[h]; }
      }
      out << pair << '\t' << cycle << '\t' << tag << '\t' << mode << '\t' << j << '\t'
          << label(j,ids.outside) << '\t' << label(j,ids.roots[2-d.new_r]) << '\t' << d.proposed_age << '\t'
          << d.p << '\t' << d.selection << '\t' << q[0] << '\t' << q[1] << '\t' << q[2] << '\t'
          << d.qx << '\t' << d.qy << '\t' << d.hx << '\t' << d.hy << '\t' << d.dg << '\t' << d.dc << '\t'
          << d.dcal << '\t' << d.other << '\t' << d.ell << '\t' << d.full << '\t' << d.reverse << '\t'
          << d.logu << '\t' << d.natural << '\t' << d.taken << '\t' << d.old_n << '\t' << d.new_n << '\t'
          << d.old_m << '\t' << d.new_m << '\t' << d.old_returns << '\t' << d.new_returns << '\t'
          << d.tail_old << '\t' << d.tail_new << '\t' << d.error << '\t' << d.raw_error << '\t' << d.identity
          << '\t' << d.cache_error << '\t' << d.core_s << '\t' << d.refresh_s << '\t' << d.seconds << '\t'
          << initial.tree << '\t' << d.candidate << '\t' << after.tree << std::endl;
      if (j == target && d.taken) {
        auto w = online::Columns{run->tree_,panel.sizes};
        auto f = 0;
        for (auto i : index_order_traversal(run->tree_)) {
          if (i != run->tree_.root) {
            for (const auto& m : run->tree_.at(i).mutations) {
              f += std::ranges::find(watch,m.site+1) != watch.end();
            }
          }
        }
        auto u = std::string{};
        for (auto l : watch) { u.push_back("ACGTN"[w.seq(ids.u)[l-1]]); }
        std::cout << "OBS " << tag << ' ' << mode << ' ' << label(j,ids.roots[2-d.new_r]) << ' ' << f << ' ' << u << std::endl;
      }
      if (advance) {
        auto previous = run->step_;
        auto old_model = model(*run);
        auto old_local = run->subbitgens_.at(0);
        auto before = run->exact_batches_proposed_;
        require(run->next_global_move_step_ <= previous, "expected global boundary");
        run->do_mcmc_steps(64);
        require(run->step_ == previous+64 && model(*run) != old_model && run->subbitgens_[0] != old_local &&
                run->exact_batches_proposed_ == before+1, "normal global and local moves");
        auto g = run->log_posterior();
        auto sha = online::physical(run->tree_);
        auto random = streams(*run);
        auto local_counts = run->num_muts();
        auto local_g = run->log_G();
        auto local_c = run->log_coalescent_prior();
        auto local_a = run->log_calibration_prior();
        run->invalidate_derived_quantities();
        verify_bound(*run);
        close(local_g,run->log_G(),1.e-6,"post-update likelihood");
        close(local_c,run->log_coalescent_prior(),1.e-7,"post-update coalescent");
        close(local_a,run->log_calibration_prior(),1.e-8,"post-update calibration");
        require(run->num_muts() == local_counts, "post-update counts");
        close(g,run->log_posterior(),1.e-6,"post-update rebuild");
        require(sha == online::physical(run->tree_) && random == streams(*run) && orig == mark15(r),
                "normal move recovery");
        std::cout << "PASS continuation " << tag << ' ' << mode << ' ' << d.taken << ' ' << sha << std::endl;
      }
    };
    for (auto m : {0,4,6}) { test("reset",target,m,0,-1,.1,true); }
    for (auto rho : {0.,.1}) {
      auto general = layout(t,r.calibrations_,r.calibration_nodes_,rho);
      auto choice = math::RNG{seed+(rho > 0. ? 899 : 756)};
      auto pick = general.draw(choice);
      std::cout << "ATTEMPT " << rho << ' ' << pick.j << ' ' << static_cast<int>(pick.stop) << std::endl;
      if (pick.stop == sel::Stop::proceed) {
        test(rho > 0. ? "mixed" : "uniform",pick.j,6,0,-1,rho,true);
      }
    }
    if (suite == "deep") {
      test("return_fixture",target,6,4,-1,.1,false);
      for (auto h : {1,2,3}) { test("interrupt",target,6,h,-1,.1,false); }
      test("forced_reject",target,6,4,-1,.1,true);
      for (auto h : {0,1,2}) { test("geometry",target,6,5,h,.1,true); }
    }
    require(mark15(r) == orig, "frozen source changed");
    std::cout << "PASS B15 " << pair << ' ' << cycle << ' ' << tips << std::endl;
    return 0;
  }
