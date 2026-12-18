  struct Check15 {
    std::string tree, model, streams, local, cache;
    auto operator==(const Check15&) const -> bool = default;
  };
  static auto mark15(Run& r) -> Check15 {
    auto& sub = r.subruns_.at(0);
    auto o = std::ostringstream{};
    o << std::hexfloat << r.ref_version_ << ' ' << r.step_ << ' ' << r.next_global_move_step_ << ' '
      << r.exact_batches_accepted_ << ' ' << r.exact_batches_proposed_ << ' ' << r.log_G() << ' '
      << r.log_posterior() << ' ' << r.log_coalescent_prior() << ' ' << r.log_calibration_prior() << ' '
      << r.log_other_priors() << ' ' << r.log_coal_exact_delta() << ' ' << r.num_muts() << ' '
      << sub.log_G() << ' ' << sub.log_augmented_coalescent_prior();
    for (auto i : r.calibration_nodes_) { o << ' ' << i; }
    for (auto i : sub.save_calibration_nodes()) { o << ' ' << i; }
    for (auto i : index_order_traversal(sub.tree())) {
      o << ' ' << r.tree_partition_.parts().at(0).at(i).orig_tree_index() << ' ' << sub.lambda_i()[i]
        << ' ' << sub.num_sites_missing_at_every_node()[i];
    }
    return {online::physical(r.tree_),model(r),streams(r),online::physical(sub.tree()),online::digest(o.str())};
  }
  static auto guard15(const Run& r) -> void {
    require(r.num_parts_ == 1 && r.exact_coalescent_correction_ && r.evo_.num_partitions() == 1 &&
            sky(r).type() == Skygrid_pop_model::Type::k_staircase && r.coal_prior_fixed_t_step_ > 0. &&
            std::ranges::all_of(r.evo_.nu_l,[](double x) { return x == 1.; }), "unsupported B15 test settings");
  }
  struct Result15 {
    std::string candidate;
    int old_r{}, new_r{}, old_n{}, new_n{}, old_m{}, new_m{}, tail_old{}, tail_new{};
    long double ell{}, full{}, reverse{}, logu{}, hx{}, hy{}, qx{}, qy{}, selection{}, dg{}, dc{}, dcal{}, other{};
    double error{}, raw_error{}, identity{}, seconds{}, core_s{}, refresh_s{}, proposed_age{}, p{}, cache_error{};
    bool natural{}, taken{};
    int old_returns{}, new_returns{};
    std::array<long double,3> q{};
  };
  static auto returns15(const ::b15::History& h) -> int {
    auto n = 0;
    for (const auto& path : h.path) {
      for (const auto& [l,v] : path) { n += v.front().from == v.back().to; }
    }
    return n;
  }
  // A fixed endpoint is only for deterministic coverage of rare candidate geometries.
  static auto fixture15(const test15::Frame& x, const test15::Layout& tree, b15::Extension ext,
                        int forced, const ::b15::Watch& watch, ::b15::RNG& rng) -> ::b15::Candidate {
    auto j = x.map.block.j;
    const auto& b = x.b;
    auto t = std::midpoint(b.lo(forced),b.age[1]);
    auto changed = tree.rewire(j,x.map.node[::b15::outer(forced)],t);
    auto back = ::b15::Mapping{changed,j,ext};
    auto e = ::b15::Eval{b,forced,t};
    auto q = ::b15::Proposal{b};
    auto ell = e.weight()-::b15::Eval(b,x.map.r,b.age[2]).weight() + q.logq(x.map.r,b.age[2])
             - q.logq(forced,t) + b15::log_selection_ratio(x.map.block,back.block);
    auto sample = ::b15::history(e,watch,rng);
    auto lu = std::log1p(-::b15::u01(rng));
    return {std::move(changed),back,std::move(sample),ell,lu,lu<std::min(0.L,ell)};
  }
  static auto stage15(Run& r, Phylo_tree candidate, const std::vector<int>& anchors, int fault)
      -> std::unique_ptr<Run> {
    auto next = std::make_unique<Run>(r);
    // Run::normalize_root can re-reference the source at a completed cycle.
    // Rebuild stale tables only on the staged copy, preserving rollback semantics.
    if (not next->ref_cum_Q_l_is_current()) { (void)next->cur_ref_cum_Q_l(); }
    if (not next->ref_site_stats_inputs_unchanged()) { (void)next->cur_ref_site_stats(); }
    require(next->ref_cum_Q_l_is_current() && next->ref_site_stats_inputs_unchanged(), "invalid source reference");
    next->tree_ = std::move(candidate);
    next->invalidate_derived_quantities_same_reference();
    next->calibration_nodes_ = anchors;
    next->repartition();
    next->validate_derived_quantities();
    test15::interrupt(fault,3);
    next->push_global_params_to_subruns();
    next->subruns_.front().validate_derived_quantities();
    next->bitgen_ = r.bitgen_;
    next->subbitgens_[0] = r.subbitgens_[0];
    return next;
  }

  static auto step15(Run& r, int j, online::Tail tail, b15::Extension ext, double rho,
                     ::b15::RNG& rng, const ::b15::Watch& watch, const std::string& tip_hash,
                     int fault, int forced = -1, ::b15::RNG* accept = nullptr, ::b15::RNG* paths = nullptr) -> Result15 {
    using namespace test15;
    auto start = online::Timer::now();
    auto d = Result15{};
    guard15(r);
    auto old = audit(r);
    auto tree = layout(r.tree_,r.calibrations_,r.calibration_nodes_,rho);
    auto x = Frame{r.tree_,tail,r.evo_,sky(r),tree,j,ext};
    auto now = online::Timer::now();
    auto a = forced < 0 ? math::propose_split(tree,j,x.b,ext,watch,rng,
        accept ? *accept : rng,paths ? *paths : rng) : fixture15(x,tree,ext,forced,watch,rng);
    d.core_s = online::elapsed(now);
    d.ell = a.ell;
    d.logu = a.logu;
    d.natural = a.accepted;
    d.old_r = x.map.r;
    d.new_r = a.map.r;
    d.p = x.map.block.probability;
    auto candidate = test15::write(x,a,fault);
    d.candidate = online::physical(candidate);
    require(observations(candidate,tail) == tip_hash, "tip sequence or mask mismatch");
    auto anchors = bind_calibrations_ignoring_times(r.calibrations_,candidate);
    require(anchors == r.calibration_nodes_, "calibration node changed");
    auto reverse = layout(candidate,r.calibrations_,anchors,rho);
    require(reverse.nodes() == a.layout.nodes(), "candidate topology or slots");
    auto y = Frame{candidate,tail,r.evo_,sky(r),reverse,j,ext};
    compare(x,y);
    require(reverse.rewire(j,x.map.block.outside,x.b.age[2]).nodes() == tree.nodes(), "reverse slots");
    auto hx = x.score(), hy = y.score();
    d.old_n = old.count;
    d.new_n = calc_num_muts(candidate);
    d.old_m = static_cast<int>(hx.n_events);
    d.new_m = static_cast<int>(hy.n_events);
    d.tail_old = std::ssize(x.w.extra);
    d.tail_new = std::ssize(y.w.extra);
    d.old_returns = returns15(hx);
    d.new_returns = returns15(hy);
    require(d.new_n-d.old_n == d.new_m-d.old_m && hy.n_events == a.sample.n_events, "physical event counts");
    d.hx = hx.conditional;
    d.hy = hy.conditional;
    d.identity = std::max({hx.error(),hy.error(),a.sample.error(),std::abs(hy.raw-a.sample.raw),
                            std::abs(d.hy-a.sample.conditional)});
    require(d.identity < 2.e-6, "written history density");
    auto qx = math::Proposal{x.b}, qy = math::Proposal{y.b};
    d.q = qx.prob;
    d.proposed_age = y.b.age[2];
    d.qx = qy.logq(x.map.r,x.b.age[2]);
    d.qy = qx.logq(y.map.r,y.b.age[2]);
    d.selection = b15::log_selection_ratio(x.map.block,y.map.block);
    auto old_weight = math::Eval(y.b,x.map.r,x.b.age[2]).weight();
    auto new_weight = math::Eval(y.b,y.map.r,y.b.age[2]).weight();
    d.reverse = old_weight-new_weight + qx.logq(y.map.r,y.b.age[2])-qy.logq(x.map.r,x.b.age[2])
                + b15::log_selection_ratio(y.map.block,x.map.block);
    require(std::abs(d.reverse+d.ell) < 5.e-6 && std::abs(d.selection) < 1.e-14 &&
            std::abs(qx.logq(x.map.r,x.b.age[2])-d.qx) < 1.e-8 &&
            std::abs(qy.logq(y.map.r,y.b.age[2])-d.qy) < 1.e-8, "reverse proposal density");

    // Stage all writes on a Run copy. Rebind every local reference before accessing the new partition.
    now = online::Timer::now();
    auto next = stage15(r,std::move(candidate),anchors,fault);
    d.refresh_s = online::elapsed(now);
    require(model(*next) == model(r) && streams(*next) == streams(r) &&
            next->step_ == r.step_ && next->next_global_move_step_ == r.next_global_move_step_ &&
            next->ref_cum_Q_l_ == r.ref_cum_Q_l_ && next->ref_version_ == r.ref_version_, "Run state transfer");
    auto current = audit(*next);
    d.cache_error = std::max({current.g_err,current.local_err,current.exact_err,current.cell_err,
                              current.aug_err,current.cal_err,current.tw_err,current.rate_err});
    d.dg = current.g-old.g;
    d.dc = current.exact-old.exact;
    d.dcal = current.cal-old.cal;
    d.other = current.other-old.other;
    d.raw_error = std::abs(d.dg-(hy.raw-hx.raw));
    require(d.raw_error < 1.e-6 && std::abs(d.dc-(y.b.sky.full(y.b.age[2])-x.b.sky.full(x.b.age[2]))) < 1.e-7 &&
            std::abs(d.dcal) < 1.e-8 && std::abs(d.other) < 1.e-8, "full target components");
    d.full = d.dg+d.dc+d.dcal+d.other+d.hx-d.hy+d.qx-d.qy+d.selection;
    d.error = std::abs(d.full-d.ell);
    auto full_delta = next->log_posterior()-r.log_posterior() + d.hx-d.hy+d.qx-d.qy+d.selection;
    require(d.error < 5.e-6 && std::abs(full_delta-d.ell) < 5.e-6 &&
            (d.logu < std::min(0.L,d.full)) == d.natural &&
            (d.logu < std::min(0.L,full_delta)) == d.natural, "full MH decision");
    d.taken = fault == 5 || (fault == 0 && d.natural);
    if (d.taken) {
      static_assert(std::is_nothrow_move_assignable_v<Run>);
      r = std::move(*next);
      audit(r,false);
      require(online::physical(r.tree_) == d.candidate, "committed tree");
    }
    d.seconds = online::elapsed(start);
    return d;
  }
