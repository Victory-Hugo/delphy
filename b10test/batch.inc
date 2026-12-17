  static auto digest(const Phylo_tree& tree) -> uint64_t {
    auto bits = uint64_t{14695981039346656037ULL};
    auto add = [&](auto x) { bits = (bits ^ static_cast<uint64_t>(x)) * 1099511628211ULL; };
    add(tree.root);
    for (auto a : tree.ref_sequence) { add(a); }
    for (auto i : index_order_traversal(tree)) {
      const auto& n = tree.at(i);
      add(i); add(n.parent); add(std::bit_cast<uint64_t>(n.t));
      if (n.is_inner_node()) { add(n.left_child()); add(n.right_child()); }
      add(n.mutations.size());
      for (const auto& m : n.mutations) { add(m.from); add(m.site); add(m.to); add(std::bit_cast<uint64_t>(m.t)); }
      for (auto [l,r] : n.missations.intervals) { add(l); add(r); }
      for (auto [l,a] : n.missations.from_states) { add(l); add(a); }
    }
    return bits;
  }
  static auto disabled(Run& r) -> void {
    r.next_global_move_step_ = r.step_ + r.local_moves_per_global_move_;
    for (auto n : {16,128}) { r.do_mcmc_steps(n); }
    bind(r);
    auto a = audit(r);
    std::cout << "digest\tG\tC\taccepted_batches\tnext_main\tnext_part\n"
              << digest(r.tree_) << '\t' << a.g << '\t' << a.exact << '\t' << r.exact_batches_accepted_
              << '\t' << r.bitgen_() << '\t' << r.subbitgens_[0]() << '\n';
    std::cerr << r.bitgen_ << '\n' << r.subbitgens_[0] << '\n';
  }
  static auto control_batch(Run& r, int n, int outcome) -> Gate {
    gate = Gate{};
    gate.force = outcome;
    auto before = r.tree_;
    auto proposed = r.exact_batches_proposed_;
    auto accepted = r.exact_batches_accepted_;
    auto sub = r.subbitgens_[0];
    auto step = r.step_;
    auto correction = r.log_coal_exact_delta();
    r.do_mcmc_steps(n);
    require(gate.calls == 1 && r.exact_batches_proposed_ == proposed+1 &&
            r.exact_batches_accepted_ == accepted+outcome && r.step_ == step+n &&
            sub != r.subbitgens_[0], "batch counters or random stream");
    auto& trial = *gate.proposed;
    require(!same_tree(before,trial), "empty batch");
    auto grid = Scalable_coalescent_prior{r.pop_model_,static_cast<int>(std::ssize(trial)),r.t_max_tip_,
                                          r.coalescent_prior_.t_step()};
    for (auto i : index_order_traversal(trial)) {
      if (trial.at(i).is_tip()) { grid.mark_as_tip(i); }
      else { grid.mark_as_coalescence(i); }
    }
    for (auto i : index_order_traversal(trial)) {
      if (trial.at(i).is_tip()) { grid.displace_tip(i,trial.at(i).t); }
      else { grid.displace_coalescence(i,trial.at(i).t); }
    }
    auto exact = Exact_coalescent_events{coalescent_event_times_of(trial)}.calc_log_prior(*r.pop_model_);
    close(gate.ratio,exact-grid.calc_log_prior()-correction,1e-8,"batch correction");
    if (!trial.at_root().mutations.empty()) { rereference_to_root_sequence(trial); }
    require(same_tree(r.tree_,outcome ? trial : before),"restored wrong tree");
    r.validate_derived_quantities();
    if (r.subruns_.front().tree().ref_sequence!=r.tree_.ref_sequence) {
      std::cerr << "Rebind after normalized root: step " << r.step_ << " outcome " << outcome << '\n';
      bind(r);
    } else if (!outcome || !r.ref_cum_Q_l_is_current()) {
      r.push_global_params_to_subruns();
    }
    audit(r);
    return std::move(gate);
  }
  static auto make_candidate(ctpl::thread_pool& pool, const Snapshot& s, const Run& live,
                             const Phylo_tree& modified) -> std::unique_ptr<Run> {
    auto q = init(pool,s,901);
    install(*q,modified);
    // Staging has its own workspace RNG. Transfer the advancing live streams only at the boundary.
    q->bitgen_ = live.bitgen_;
    q->subbitgens_[0] = live.subbitgens_[0];
    q->step_ = live.step_;
    q->next_global_move_step_ = live.next_global_move_step_;
    q->next_partition_stencil_refresh_step_ = live.next_partition_stencil_refresh_step_;
    q->exact_batches_proposed_ = live.exact_batches_proposed_;
    q->exact_batches_accepted_ = live.exact_batches_accepted_;
    q->move_counts_ = live.move_counts_;
    require(q->ref_cum_Q_l_ != live.ref_cum_Q_l_ && q->shared_evo_ != live.shared_evo_,
            "shared staging caches");
    return q;
  }
  static auto matrix(ctpl::thread_pool& pool, const Snapshot& s, const b10::Patch& z, const Proposal& h) -> void {
    std::cout << "seed\tprev\tupdate\tnext\tprev_natural\tnext_natural\tprev_ratio\tnext_ratio"
              << "\tinitial\tprev_trial\tbefore\tafter\tnext_trial\tfinal\tbefore_N\tafter_N\tfinal_N"
              << "\tMH\tcache_verified\trng_advanced\n";
    for (auto prev : {0,1}) {
      for (auto update : {0,1}) {
        for (auto next : {0,1}) {
          auto scope = Local_arena_scope{};
          auto seed = std::getenv("B10_SEED") ? std::stoul(std::getenv("B10_SEED")) : 901UL;
          auto live = init(pool,s,seed);
          live->next_global_move_step_ = live->step_ + live->local_moves_per_global_move_;
          auto original = live->tree_;
          live->set_local_move_mix({.branch_reform=1.e12,.spr1_wide_fraction=.001});
          auto pre = control_batch(*live,16,prev);
          live->set_local_move_mix({.spr1_wide_fraction=.001});
          auto before = live->tree_;
          auto old = audit(*live);
          auto proposed = s.tree;
          apply(proposed,z);
          rereference_to_root_sequence(proposed);
          auto candidate = before;
          require(before.ref_sequence==proposed.ref_sequence,"incompatible reference");
          for (const auto& arm : z.nodes) {
            auto i = arm.first;
            candidate.at(i) = proposed.at(i);
            original.at(i) = before.at(i);
          }
          auto baseline = s.tree;
          rereference_to_root_sequence(baseline);
          require(same_tree(baseline,original),"previous batch touched a frozen arm");
          assert_phylo_tree_integrity(candidate,true);
          auto main_rng = live->bitgen_, sub_rng = live->subbitgens_[0];
          auto staged = make_candidate(pool,s,*live,candidate);
          auto a = audit(*staged);
          close(a.g-old.g,z.dg,1e-6,"batch G");
          close(a.exact-old.exact,z.dc,1e-8,"batch C");
          close(a.cal,old.cal,1e-8,"batch calibration");
          close(a.other,old.other,1e-8,"batch priors");
          auto ratio = b10::Terms{a.g-old.g+h.old_hist-h.new_hist,a.exact-old.exact,a.cal-old.cal,h.partner,h.time}.log_ratio();
          close(ratio,h.condensed,1e-6,"batch MH");
          require(a.count-old.count == z.after-z.before,"batch count difference");
          if (update) { live.swap(staged); }
          require(main_rng==live->bitgen_ && sub_rng==live->subbitgens_[0],"independent move changed batch RNG");
          auto after = live->tree_;
          require(same_tree(after,update ? candidate : before),"wrong transfer");
          auto kept = audit(*live);
          auto post = control_batch(*live,128,next);
          require(next || same_tree(after,live->tree_),"next rejection lost update");
          require(live->exact_batches_accepted_==prev+next && live->exact_batches_proposed_==2,"batch ledger");
          auto last = audit(*live);
          std::cout << seed << '\t' << prev << '\t' << update << '\t' << next << '\t' << pre.natural << '\t' << post.natural
                    << '\t' << pre.ratio << '\t' << post.ratio << '\t' << digest(baseline) << '\t' << digest(*pre.proposed)
                    << '\t' << digest(before) << '\t' << digest(after) << '\t' << digest(*post.proposed) << '\t'
                    << digest(live->tree_) << '\t' << old.count << '\t' << kept.count << '\t' << last.count
                    << '\t' << ratio << "\t1\t1" << std::endl;
        }
      }
    }
  }
  static auto faults(ctpl::thread_pool& pool, const Snapshot& s, const b10::Patch& z) -> void {
    auto live = init(pool,s,901);
    auto* ptr = live.get();
    auto data = live->tree_;
    auto cache = live->ref_cum_Q_l_;
    auto version = live->ref_version_;
    auto rng = live->bitgen_, sub = live->subbitgens_[0];
    auto test_rng = std::mt19937{1729};
    auto old = audit(*live);
    auto check = [&] {
      require(ptr==live.get() && same_tree(live->tree_,data) && live->ref_cum_Q_l_==cache &&
              live->ref_version_==version && live->bitgen_==rng && live->subbitgens_[0]==sub,
              "transaction changed live state");
      auto kept = audit(*live);
      require(kept.g==old.g && kept.count==old.count && kept.cell==old.cell && kept.exact==old.exact &&
              kept.cal==old.cal && kept.other==old.other,"changed live score");
    };
    std::cout << "test\tobserved\tretained\tverified\n";
    for (auto fault = 0; fault < 3; ++fault) {
      auto built = 0, checked = 0;
      auto expected = test_rng;
      expected();
      auto u = std::log((static_cast<double>(test_rng())+.5)/4294967296.);
      auto reason = std::string{"reject"};
      try {
        auto ok = b10::attempt(live,{fault==0 ? -100. : 0.,0.,0.,0.,0.},u,
            [&](const Run& source) {
              ++built;
              auto tree = s.tree;
              auto patch = z;
              if (fault==1) { patch.p = patch.x; }
              apply(tree,patch);
              rereference_to_root_sequence(tree);
              auto q = make_candidate(pool,s,source,tree);
              audit(*q);
              if (fault==2) { ++q->num_muts_; }
              return q;
            },
            [&](const Run&,const Run& candidate) {
              ++checked;
              require(candidate.num_muts()==calc_num_muts(candidate.tree()),"mutant count cache");
            });
        require(!ok && fault==0,"masked abnormal exit");
      } catch (const std::runtime_error& e) {
        reason = e.what();
        if (!((fault==1 && reason=="patch source") || (fault==2 && reason=="mutant count cache"))) { throw; }
      }
      require(built==(fault!=0) && checked==(fault==2) && test_rng==expected,"incorrect transaction flow");
      check();
      std::cout << fault << '\t' << reason << '\t' << digest(data) << "\t1\n";
    }
    auto q = init(pool,s,901);
    auto stale = [&](const char* name) {
      require(!q->ref_cum_Q_l_is_current(),"stale reference reused");
      check();
      std::cout << name << "\tcache_miss\t" << digest(data) << "\t1\n";
    };
    ++q->ref_version_; stale("reference"); --q->ref_version_;
    ++q->site_layout_version_; stale("layout"); --q->site_layout_version_;
    ++q->evo_nu_l_version_; stale("nu"); --q->evo_nu_l_version_;
    auto mu = q->mu();
    q->evo_.partition_evo_model[0].mu = 2.*mu;
    stale("model");
    q->evo_.partition_evo_model[0].mu = mu;
    require(q->ref_cum_Q_l_is_current(),"false cache miss");
    auto prior = q->ref_cum_Q_l_;
    q->set_mu(2.*mu);
    bind(*q);
    require(prior!=q->ref_cum_Q_l_,"failed model refresh");
    audit(*q);
    q->set_mu(mu);
    bind(*q);
    close(audit(*q).g,old.g,1e-6,"model restore");
    check();
    std::cout << "model_restore\trebuilt\t" << digest(data) << "\t1\n";
  }

  static auto more(const Snapshot& s, const b10::Patch& z, const Proposal& h, const std::string& mode) -> void {
    auto pool = ctpl::thread_pool{1};
    if (mode=="faults") { faults(pool,s,z); return; }
    if (mode=="batch") { matrix(pool,s,z,h); return; }
    if (mode=="disabled") { auto live=init(pool,s,901); disabled(*live); return; }
    throw std::runtime_error("unknown diagnostic");
  }
