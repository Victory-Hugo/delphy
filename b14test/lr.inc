  // Long-range regraft of a subtree X with the histories of the affected branches integrated out: adapter from a
  // Run to the data-independent core in lr_core.hpp.  The target is the Run's posterior with the exact coalescent
  // correction; settings whose posterior the core does not reproduce are refused.
  using Lr_config = lrc::Config;
  struct Lr_draw {
    int x = -1, s_old = -1, s_new = -1, e_old = -1, e_new = -1, stop = 0;
    bool taken = false;
    long double log_r = 0, dz = 0, dprior = 0, dq = 0;
    double t_old = 0, t_new = 0, seconds = 0, commit_s = 0;
    std::array<double,4> stage{};  // X and distances, ratio terms, paths, calibration and selection
    double check_error = std::numeric_limits<double>::quiet_NaN();
    double check_q = std::numeric_limits<double>::quiet_NaN();
    std::string reason;
  };

  static auto lr_guard(const Run& r) -> void {
    require(r.num_parts_ == 1 && r.subruns_.size() == 1, "LR needs one tree partition");
    require(r.exact_coalescent_correction_, "LR needs the exact coalescent correction");
    require(r.evo_.num_partitions() == 1, "LR needs one site partition");
    require(std::ranges::all_of(r.evo_.nu_l, [](double v) { return v == 1.; }), "LR needs unit site rates");
    require(not r.mpox_hack_enabled_, "LR does not support the mpox hack");
    const auto* s = dynamic_cast<const Skygrid_pop_model*>(r.pop_model_.get());
    require(s != nullptr && s->type() == Skygrid_pop_model::Type::k_staircase, "LR needs a staircase Skygrid");
  }

  // Cache of the grouped columns whose reference differs from their group base, per reference version.
  struct Lr_ref_cache {
    const void* run = nullptr;
    int64_t version = -1;
    online::Tail sizes{};
    std::shared_ptr<const std::vector<int>> list;
  };
  static auto lr_ref_cache() -> Lr_ref_cache& { static auto c = Lr_ref_cache{}; return c; }

  static auto lr_model(const Run& r, online::Tail sizes) -> lrc::Model {
    lr_guard(r);
    auto m = lrc::Model{};
    m.q = online::generator(r.evo_);
    for (auto c = 0; c < 4; ++c) {
      require(sizes[c] >= 0, "LR grouped column count");
      m.tail[c] = static_cast<std::size_t>(sizes[c]);
    }
    m.knots = sky(r).x();
    m.gamma = sky(r).gamma();
    m.calibrations = &r.calibrations_;
    m.anchors = r.calibration_nodes_;
    auto& c = lr_ref_cache();
    if (c.run != &r || c.version != static_cast<int64_t>(r.ref_version_) || c.sizes != sizes || !c.list) {
      c = Lr_ref_cache{&r, static_cast<int64_t>(r.ref_version_), sizes,
                       std::make_shared<const std::vector<int>>(lrc::tail_ref_mismatches(r.tree_, m.tail))};
    }
    m.ref_mismatch = c.list;
    m.verify_every_candidate = false;
    return m;
  }

  // Commit a checked candidate in place.  Equivalent to stage15 followed by a move: the generators are restored to
  // their state before the commit, as stage15 does on its copy.
  static auto lr_commit(Run& r, Phylo_tree candidate, const std::vector<int>& anchors) -> void {
    assert_phylo_tree_integrity(candidate, true);
    auto bitgen = r.bitgen_;
    auto sub0 = r.subbitgens_[0];
    if (not r.ref_cum_Q_l_is_current()) { (void)r.cur_ref_cum_Q_l(); }
    if (not r.ref_site_stats_inputs_unchanged()) { (void)r.cur_ref_site_stats(); }
    require(r.ref_cum_Q_l_is_current() && r.ref_site_stats_inputs_unchanged(), "LR commit: stale reference");
    r.tree_ = std::move(candidate);
    r.invalidate_derived_quantities_same_reference();
    r.calibration_nodes_ = anchors;
    r.repartition();
    r.validate_derived_quantities();
    r.push_global_params_to_subruns();
    r.subruns_.front().validate_derived_quantities();
    r.bitgen_ = bitgen;
    r.subbitgens_[0] = sub0;
  }

  // One LR proposal on the Run.  With `checking`, the candidate is staged and the native posterior difference and the
  // reverse density recomputed on it are compared with the values used in log r.
  static auto lr_move(Run& r, online::Tail sizes, const Lr_config& cfg, ::b15::RNG& rng, bool checking,
                      const std::optional<std::string>& forced_x = std::nullopt) -> Lr_draw {
    auto tick = online::Timer::now();
    auto d = Lr_draw{};
    auto m = lr_model(r, sizes);
    auto opt = lrc::Options{};
    opt.forced_x = forced_x;
    auto p = lrc::propose(r.tree_, m, cfg, rng, opt);
    d.x = p.X; d.s_old = p.S; d.s_new = p.S2; d.e_old = p.e_old; d.e_new = p.e_new; d.stop = p.stop;
    d.log_r = p.log_r; d.dz = p.dz; d.dprior = p.dprior; d.dq = p.dq; d.t_old = p.t_old; d.t_new = p.tau;
    d.stage = p.stage;
    d.reason = p.reason;
    if (p.stop == lrc::k_invalid) {
      // Never committed.  Checking runs treat it as a failure.
      require(not checking, ("LR invalid proposal: " + p.reason).c_str());
      d.seconds = online::elapsed(tick);
      return d;
    }
    if (p.stop != lrc::k_none) { d.seconds = online::elapsed(tick); return d; }
    auto taken = lrc::accept(p, rng);
    if (checking) {
      auto next = stage15(r, *p.candidate, p.anchors, 0);
      auto native = next->log_posterior() - r.log_posterior();
      auto raw = [&](const Phylo_tree& tree, lrc::Columns& w, const std::array<int,4>& kids) {
        auto out = 0.L;
        for (auto kid : kids) {
          auto par = tree.at(kid).parent;
          auto len = tree.at(kid).t - tree.at(par).t;
          const auto& up = w.seq(par);
          const auto& down = w.seq(kid);
          auto by_state = std::array<long double,4>{};
          for (auto l = 0; l < w.size(); ++l) { if (down[l] != 4) { by_state[up[l]] += 1; } }
          for (auto c = 0; c < 4; ++c) { by_state[c] += w.ordinary(c); }
          for (auto c = 0; c < 4; ++c) { out += by_state[c] * m.q[c][c] * len; }
          auto last = std::map<int,double>{};
          auto cur = std::map<int,int>{};
          for (const auto& mu : tree.at(kid).mutations) {
            auto prev = last.contains(mu.site) ? last[mu.site] : tree.at(par).t;
            auto a = index_of(mu.from), b = index_of(mu.to);
            if (!cur.contains(mu.site)) { out -= m.q[a][a] * len; }
            out += m.q[a][a] * (mu.t - prev) + std::log(static_cast<long double>(m.q[a][b]));
            last[mu.site] = mu.t;
            cur[mu.site] = b;
          }
          for (const auto& [site, b] : cur) { out += m.q[b][b] * (tree.at(kid).t - last[site]); }
        }
        return out;
      };
      assert_phylo_tree_integrity(*p.candidate, true);
      auto w_old = lrc::Columns{r.tree_, m.tail};
      auto w_new = lrc::Columns{*p.candidate, m.tail};
      auto analytic = (raw(*p.candidate, w_new, {p.S, p.P, p.S2, p.X}) - raw(r.tree_, w_old, {p.P, p.S, p.X, p.S2}))
                    + p.dprior;
      d.check_error = static_cast<double>(native - analytic);
      if (!forced_x) {
        auto m2 = m;
        m2.anchors = p.anchors;
        auto rev = lrc::log_q(*p.candidate, m2, cfg, p.X, p.S, p.t_old);
        auto fwd = lrc::log_q(r.tree_, m, cfg, p.X, p.S2, p.tau);
        d.check_q = static_cast<double>((rev - fwd) - p.dq);
      }
    }
    if (taken) {
      auto c0 = online::Timer::now();
      if (cfg.legacy) {
        auto next = stage15(r, std::move(*p.candidate), p.anchors, 0);
        r = std::move(*next);
      } else {
        lr_commit(r, std::move(*p.candidate), p.anchors);
      }
      d.commit_s = online::elapsed(c0);
    }
    d.taken = taken;
    d.seconds = online::elapsed(tick);
    return d;
  }
