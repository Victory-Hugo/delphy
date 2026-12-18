  static auto sky(const Run& r) -> const Skygrid_pop_model& {
    return dynamic_cast<const Skygrid_pop_model&>(*r.pop_model_);
  }
  static auto model(const Run& r) -> std::string {
    std::ostringstream out;
    out<<std::hexfloat<<r.mu()<<' '<<r.skygrid_tau_<<' '<<r.alpha_<<' '<<r.mu_prior_alpha_<<' '<<r.mu_prior_beta_
       <<' '<<r.skygrid_tau_prior_alpha_<<' '<<r.skygrid_tau_prior_beta_<<' '<<r.skygrid_low_gamma_barrier_loc_
       <<' '<<r.skygrid_low_gamma_barrier_scale_<<' '<<r.coal_prior_fixed_t_step_<<' '<<r.local_moves_per_global_move_
       <<' '<<r.local_move_mix_.spr1_wide_fraction<<' '<<r.num_parts_<<' '<<r.exact_coalescent_correction_;
    for (auto a:k_all_real_seq_letters) {out<<' '<<r.subst_model_.pi_a[a];}
    for (auto x:r.subst_model_.class_rate) {out<<' '<<x;}
    for (auto x:sky(r).x()) {out<<' '<<x;}
    for (auto x:sky(r).gamma()) {out<<' '<<x;}
    for (const auto& c:r.calibrations_.calibrations) {
      auto& p=c.prior;
      out<<' '<<c.reference_t<<' '<<int(p.distribution)<<' '<<p.mean<<' '<<p.stddev<<' '<<p.median<<' '<<p.sigma
         <<' '<<p.youngest_age<<' '<<p.oldest_age<<' '<<c.require_monophyly<<' '<<c.all_tips;
      for (const auto& t:c.taxa) {out<<' '<<std::quoted(t);}
    }
    return online::digest(out.str());
  }
  static auto streams(const Run& r) -> std::string {
    std::ostringstream out;
    out<<r.bitgen_<<'\n'<<r.subbitgens_.at(0);
    return online::digest(out.str());
  }
  static auto exchange(Run& r,online::Control& ctl,int fixed=-1,int chosen=-1,bool keep_source=false) -> online::Outcome {
    using namespace online;
    auto start=Timer::now();
    auto scope=Local_arena_scope{};
    auto& panel=ctl.panel;
    auto& t=r.tree_;
    Outcome d;
    ++ctl.calls;
    int x=fixed>=0?fixed:ctl.priority18.active()?ctl.priority18.draw(ctl.select):panel.eligible[std::uniform_int_distribution<int>(0,static_cast<int>(panel.eligible.size())-1)(ctl.select)];
    d.x=panel.id.at(x);
    d.before=d.after=calc_num_muts(t);
    d.prior_pos=d.final_pos=panel.position(t);
    auto self=[&](const char* reason) {
      require(fixed<0,"forced source ineligible");
      d.reason=reason;d.select=d.total=elapsed(start);return d;
    };
    int p=t.at(x).parent;
    if (p==t.root) {return self("root");}
    auto a=panel.sibling(t,x);
    if (!t.at(a).is_tip()) {return self("internal");}
    d.a=panel.id.at(a);
    if (!panel.tips.contains(a) || !panel.tips.contains(x)) {return self("calibration");}
    Columns w(t,panel.sizes);
    Cut c(w,panel,x);
    b11::PartnerKernel partners(c.legal);
    if (!partners.eligible(a)) {return self("support");}
    auto partner=chosen>=0?partners.pair(a,chosen):partners.draw(a,ctl.select);
    auto b=partner.to;
    d.b=panel.id.at(b);
    d.select=elapsed(start);
    auto tick=Timer::now();
    auto matrix=generator(r.evo_);
    online::Proposal z(c,b,matrix,sky(r));
    d.t=-t.at(p).t;
    d.u=z.cb.draw(ctl.select);
    auto forward=z.terms(d.t,d.u,partner);
    // A fixed label mixture cancels between the move and its reverse.
    if (ctl.priority18.active()) {
      require(fixed<0 && forward.log_selection==0 && ctl.priority18.probability(x)>0,"B18 selected source");
    }
    d.ell=forward.ratio();d.seq=forward.delta_sequence;d.coal=forward.delta_exact;
    d.lq=forward.log_partner;d.lg=forward.log_time;
    d.logu=std::log(b11::junction_detail::open01(ctl.select));
    bool natural=forward.accept(d.logu);
    bool take=ctl.force_update<0?natural:ctl.force_update==1;
    d.status=take?"accept":"reject";
    d.clock=elapsed(tick);
    for (const auto& [i,k]:z.all) {d.lift+=k.size();}
    d.shared=-d.lift;
    for (const auto* edges:{&z.left,&z.right}) {for (const auto& [i,k]:*edges) {d.shared+=k.size();}}
    if (ctl.lazy && !take) {d.total=elapsed(start);return d;}
    // Independent per-opportunity marks keep subsequent selection and history streams aligned.
    auto history_seed=std::seed_seq{uint32_t(ctl.seed),uint32_t(ctl.seed>>32),uint32_t(ctl.calls),uint32_t(0xb114)};
    Engine marks(history_seed);
    tick=Timer::now();
    auto candidate=graft(z,d.u,marks);
    if (ctl.fail==1) {throw std::runtime_error("injected build");}
    d.history=elapsed(tick);
    d.trial=calc_num_muts(candidate);
    if (ctl.audit) {
      assert_phylo_tree_integrity(candidate,true);
      Columns rebuilt(candidate,panel.sizes);
      Cut back(rebuilt,panel,x);
      require(back.a==b,"reverse source");
      if (ctl.priority18.active()) {
        require(back.x==x && panel.node.at(d.x)==back.x &&
                ctl.priority18.probability(back.x)==ctl.priority18.probability(x),"B18 reverse label");
      }
      b11::PartnerKernel second(back.legal);
      require(second.same_inputs(partners),"partner inputs");
      auto rev_partner=second.pair(b,a);
      online::Proposal backwards(back,a,generator(r.evo_),sky(r));
      equivalent(c,back,z,backwards);
      auto rev=backwards.terms(-candidate.at(back.p).t,-t.at(c.p).t,rev_partner);
      d.rev=d.ell+rev.ratio();
      require(std::abs(d.rev)<1e-8 && std::abs(rev.log_time+d.lg)<1e-8 &&
              std::abs(rev.log_partner+d.lq)<1e-12,"reverse density");
      auto old=density(z),next=density(backwards);
      require(d.trial-d.before==next.events-old.events,"local jump delta");
      d.oldhist=old.hist();d.newhist=next.hist();d.dg=next.path-old.path;
      for (int i:rebuilt.extra) {d.added+=!std::binary_search(w.extra.begin(),w.extra.end(),i);}
      for (int i:w.extra) {d.removed+=!std::binary_search(rebuilt.extra.begin(),rebuilt.extra.end(),i);}
      require(std::abs(d.dg+d.oldhist-d.newhist-d.seq)<1e-6,"explicit sequence");
    }
    tick=Timer::now();
    // Copy the entire current Run, including all live hyperparameters and counters.
    // Recreate local references before use. Shared model/rate tables have copy-on-write guards.
    auto next=std::make_unique<Run>(r);
    install(*next,std::move(candidate));
    next->bitgen_=r.bitgen_;
    next->subbitgens_.at(0)=r.subbitgens_.at(0);
    require(next->num_muts()==d.trial && next->calibration_nodes_==r.calibration_nodes_ &&
            next->ref_cum_Q_l_is_current() && next->ref_site_stats_inputs_unchanged(),"derived state");
    require(next->step_==r.step_ && next->next_global_move_step_==r.next_global_move_step_ &&
            next->exact_batches_accepted_==r.exact_batches_accepted_ &&
            next->exact_batches_proposed_==r.exact_batches_proposed_ &&
            next->prng_seed_==r.prng_seed_ && next->pop_model_==r.pop_model_ &&
            next->mu()==r.mu() && next->skygrid_tau_==r.skygrid_tau_,"runtime state");
    d.refresh=elapsed(tick);
    if (ctl.audit) {
      auto s=audit(*next);
      require(model(r)==model(*next) && streams(r)==streams(*next),"runtime transfer");
      double oldg=r.calc_cur_log_G();
      double oldc=r.calc_cur_log_coalescent_exact();
      auto da=s.cal-r.calc_cur_log_calibration_prior();
      d.ec=(s.exact-oldc)-d.coal;
      d.ea=da;
      d.cal=da;
      d.eg=(s.g-oldg)-d.dg;
      d.expl=(s.g-oldg)+d.oldhist-d.newhist+(s.exact-oldc)+da+d.lq+d.lg;
      auto grid=Scalable_coalescent_prior{r.pop_model_,static_cast<int>(std::ssize(t)),r.t_max_tip_,r.coalescent_prior_.t_step()};
      for (auto i:index_order_traversal(t)) {
        if (t.at(i).is_tip()) {grid.mark_as_tip(i);} else {grid.mark_as_coalescence(i);}
      }
      for (auto i:index_order_traversal(t)) {
        if (t.at(i).is_tip()) {grid.displace_tip(i,t.at(i).t);} else {grid.displace_coalescence(i,t.at(i).t);}
      }
      d.cell_corr=(s.exact-s.cell)-(oldc-grid.calc_log_prior());
      close(s.other,r.calc_cur_log_other_priors(),1e-8,"other prior changed");
      close(d.eg,0.,1e-6,"full G delta");close(d.ec,0.,1e-8,"full C delta");close(da,0.,1e-8,"full A delta");
      close(d.expl,d.ell,1e-6,"MH identity");
      require((d.logu<std::min<Wide>(0,d.expl))==natural,"explicit decision");
      d.verified=true;
    }
    if (ctl.fail==2) {throw std::runtime_error("injected verification");}
    if (take) {
      d.after=d.trial;d.final_pos=panel.position(next->tree_);
      if (!keep_source) {
        static_assert(std::is_nothrow_move_assignable_v<Run>);
        r=std::move(*next);
        if (ctl.audit) {audit(r,false);}
      }
    }
    d.total=elapsed(start);
    return d;
  }
