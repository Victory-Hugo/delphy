  // The monitored leaves and columns never enter the route, geometry, or MH decision.
  struct Streams16 {
    ::b15::RNG choice, accept, paths;
    auto operator==(const Streams16&) const -> bool = default;
  };
  struct Draw16 {
    int route = -1, anchor = -1, j = -1, stop = -1, before = -1, after = -1, mask = -1;
    bool taken = false, refreshed = false;
    double p = 0., rp = 0., age = 0., select = 0., build = 0., proposal = 0., history = 0., stage = 0.;
    long double qx = 0., qy = 0., ell = 0., logu = 0.;
    std::string candidate;
  };
  static constexpr ::b15::Watch watch16 = {35716,40016,41982,58228,65515};

  static auto extra16(Run& r, online::Tail tail, Streams16& random, bool checking) -> Draw16 {
    using namespace test15;
    auto scope = Local_arena_scope{};
    auto tick = online::Timer::now();
    auto d = Draw16{};
    auto tree = layout(r.tree_,r.calibrations_,r.calibration_nodes_,.1);
    auto pick = tree.draw(random.choice);
    d.route = static_cast<int>(pick.source);
    d.anchor = pick.anchor;
    d.j = pick.j;
    d.stop = static_cast<int>(pick.stop);
    d.select = online::elapsed(tick);
    if (pick.stop != sel::Stop::proceed) { return d; }
    tick = online::Timer::now();
    constexpr auto ext = sel::Extension::all_cherries;
    auto x = Frame{r.tree_,tail,r.evo_,sky(r),tree,pick.j,ext};
    const auto& b = x.b;
    d.mask = x.map.mask;
    d.before = x.map.r;
    d.p = x.map.block.probability;
    d.build = online::elapsed(tick);
    tick = online::Timer::now();
    auto q = math::Proposal{b};
    auto [res,age] = q.draw(random.choice);
    auto changed = tree.rewire(pick.j,x.map.node[math::outer(res)],age);
    auto back = Mapping{changed,pick.j,ext};
    require(back.r == res && back.node == x.map.node && back.mask == d.mask, "reverse mapping");
    require(changed.rewire(pick.j,x.map.block.outside,b.age[2]).nodes() == tree.nodes(), "reverse child slots");
    auto selection = sel::log_selection_ratio(x.map.block,back.block);
    d.after = res;
    d.rp = back.block.probability;
    d.age = age;
    // Proposal depends on exterior patterns and the coalescent skeleton excluding J.
    d.qx = q.logq(x.map.r,b.age[2]);
    d.qy = q.logq(res,age);
    auto e = math::Eval{b,res,age};
    d.ell = e.weight()-math::Eval{b,x.map.r,b.age[2]}.weight()+d.qx-d.qy+selection;
    d.logu = std::log1p(-math::u01(random.accept));
    require(std::isfinite(d.ell) && std::isfinite(d.logu) && std::abs(selection)<1.e-14, "invalid B16 ratio");
    d.taken = d.logu < std::min(0.L,d.ell);
    d.proposal = online::elapsed(tick);

    // Generate the conditional paths even for rejections so that both implementations
    // advance identical streams. A failed draw or invalid path aborts this replicate.
    tick = online::Timer::now();
    auto a = math::Candidate{std::move(changed),back,math::history(e,watch16,random.paths),d.ell,d.logu,d.taken};
    auto candidate = test15::write(x,a,0);
    d.history = online::elapsed(tick);
    if (checking) { d.candidate = online::physical(candidate); }
    if (d.taken) {
      tick = online::Timer::now();
      auto anchors = bind_calibrations_ignoring_times(r.calibrations_,candidate);
      require(anchors == r.calibration_nodes_, "hard anchor changed");
      d.refreshed = not r.ref_cum_Q_l_is_current();
      auto next = stage15(r,std::move(candidate),anchors,0);
      require(next->step_ == r.step_ && next->next_global_move_step_ == r.next_global_move_step_ &&
              next->exact_batches_proposed_ == r.exact_batches_proposed_ &&
              next->exact_batches_accepted_ == r.exact_batches_accepted_ && next->bitgen_ == r.bitgen_ &&
              next->subbitgens_ == r.subbitgens_ && next->ref_cum_Q_l_is_current() &&
              (d.refreshed || next->ref_cum_Q_l_ == r.ref_cum_Q_l_) &&
              next->ref_version_ == r.ref_version_ && next->pop_model_ == r.pop_model_, "transaction schedule");
      r = std::move(*next);
      d.stage = online::elapsed(tick);
    }
    return d;
  }

  static auto equivalence16(Run& r, const online::Panel& panel, Streams16 random, uint64_t seed) -> int {
    auto seen = std::set<int>{};
    auto tips = test15::observations(r.tree_,panel.sizes);
    auto base = mark15(r);
    auto layout = test15::layout(r.tree_,r.calibrations_,r.calibration_nodes_,.1);
    auto fast = std::make_unique<Run>(r);
    verify_bound(*fast);
    for (auto i = 0; i < 512; ++i) {
      auto copy = random;
      auto pick = layout.draw(copy.choice);
      auto old = mark15(*fast);
      auto d = extra16(*fast,panel.sizes,random,true);
      require(d.j == pick.j && d.stop == static_cast<int>(pick.stop), "route mismatch");
      if (d.stop != 0) {
        require(copy == random && mark15(*fast) == old, "invalid attempt changed state");
        continue;
      }
      auto category = not d.taken ? 0 : d.before == d.after ? 1 : 2;
      if (seen.insert(category).second || i < 3) {
        auto full = std::make_unique<Run>(r);
        verify_bound(*full);
        require(mark15(*full) == old, "different initial state");
        auto f = step15(*full,pick.j,panel.sizes,b15::Extension::all_cherries,.1,copy.choice,
                        watch16,tips,0,-1,&copy.accept,&copy.paths);
        require(random == copy && f.candidate == d.candidate && f.taken == d.taken && f.new_r == d.after &&
                f.old_r == d.before && f.proposed_age == d.age && d.logu == f.logu &&
                std::abs(f.ell-d.ell)<1.e-8 && std::abs(f.full-d.ell)<5.e-6 &&
                f.identity < 2.e-6 && std::abs(f.qx-d.qx)<1.e-8 && std::abs(f.qy-d.qy)<1.e-8 &&
                std::abs(f.p-d.p)<1.e-14 && d.p == d.rp, "same-stream density or history mismatch");
        audit(*fast);
        auto kept = mark15(*fast);
        require(kept == mark15(*full) && (d.taken || kept == old), "cache or rejection mismatch");
        auto normal = [&](Run& state) {
          auto c = online::Control{panel,seed};
          c.enabled = c.lazy = true;
          online::ctrl = &c;
          auto prev = state.step_;
          state.do_mcmc_steps(41700);
          online::ctrl = nullptr;
          require(c.calls == 1 && c.batches == 1 && state.step_ == prev+41700, "post-transaction batch");
          state.log_posterior();
          auto m = mark15(state);
          auto p = state.log_posterior();
          state.invalidate_derived_quantities();
          verify_bound(state);
          close(p,state.log_posterior(),1.e-6,"subsequent posterior");
          require(m.tree == online::physical(state.tree_) && m.streams == streams(state), "subsequent state");
          return m;
        };
        auto left = normal(*fast);
        auto right = normal(*full);
        require(left == right, "normal batch drift");
        std::cout << std::setprecision(18) << "CASE " << i << ' ' << category << ' ' << d.j << ' ' << d.mask
                  << ' ' << d.ell << ' ' << f.full << ' ' << f.identity << ' ' << f.cache_error << ' '
                  << d.candidate << ' ' << kept.cache << ' ' << left.tree << std::endl;
      }
      if (seen.size() == 3) {
        require(mark15(r) == base, "check modified original");
        std::cout << "PASS same streams, actual paths, rejection, refresh, topology and next full batch" << std::endl;
        return 0;
      }
      fast = std::make_unique<Run>(r);
      auto main = fast->bitgen_, local = fast->subbitgens_[0];
      bind(*fast);
      fast->bitgen_ = main;
      fast->subbitgens_[0] = local;
    }
    throw std::runtime_error("incomplete natural decision coverage");
  }
