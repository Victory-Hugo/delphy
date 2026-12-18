  // Diagnostic executable only. The Run RNG and the existing auxiliary streams
  // are never used by H. Root reference differences are not physical events.
  static auto measure20(const Run& r,online::Tail sizes) -> h20::Root {
    const auto& t=r.tree_;
    const auto& root=t.at_root();
    const auto i=root.left_child(), j=root.right_child();
    const auto& v=t.at(i);
    const auto& w=t.at(j);
    require(r.exact_coalescent_correction_ && r.num_parts_==1 &&
            std::find(r.calibration_nodes_.begin(),r.calibration_nodes_.end(),t.root)==r.calibration_nodes_.end(),
            "H20 needs uncalibrated root and exact prior");
    online::Columns cols{t,sizes};
    const auto& rr=cols.seq(t.root);
    const auto q=online::generator(r.evo_);
    auto exposure=[&](int node) {
      const auto& end=cols.seq(node);
      const auto& branch=t.at(node);
      std::array<long long,4> bases{};
      for (int k=0;k<4;++k) bases[k]=cols.ordinary(k);
      for (int k=0;k<cols.size();++k) {
        if (end[k]!=4) ++bases.at(rr[k]);
      }
      h20::Real h=0;
      for (int k=0;k<4;++k) h-=static_cast<h20::Real>(bases[k])*q[k][k];
      for (const auto& m:branch.mutations) {
        auto f=index_of(m.from), g=index_of(m.to);
        h20::Real rem=(static_cast<h20::Real>(branch.t)-m.t)/(branch.t-root.t);
        require(rem>0 && rem<1,"H20 event at endpoint");
        h+=rem*(q[f][f]-q[g][g]);
      }
      return h;
    };
    return {-root.t,-v.t,-w.t,static_cast<long long>(v.mutations.size()),
            static_cast<long long>(w.mutations.size()),exposure(i),exposure(j)};
  }
  static auto warp20(Phylo_tree& tree,double Y) -> void {
    const auto T=-tree.at_root().t;
    for (auto i : {tree.at_root().left_child(),tree.at_root().right_child()}) {
      auto& child=tree.at(i);
      h20::warp(child.mutations,-child.t,T,Y);
    }
    tree.at(tree.root).t=-Y;
  }
  template<class R> static auto abslog20(const R& r) -> double {
    if constexpr (requires {r.global_scale_abs_log_scale_accepted();})
      return r.global_scale_abs_log_scale_accepted();
    return -1.;
  }
  static auto scale20(const Run& r,int cycle,std::ostream& out) -> void {
    const auto& t=r.tree_;
    const auto& v=t.at_root();
    const auto& a=t.at(v.left_child());
    const auto& b=t.at(v.right_child());
    if (!cycle) out<<"cycle\tT\ta\tb\tkA\tkB\trate\tproposed\taccepted\tabslog\n";
    out<<cycle<<'\t'<<-v.t/365.<<'\t'<<-a.t/365.<<'\t'<<-b.t/365.<<'\t'
       <<a.mutations.size()<<'\t'<<b.mutations.size()<<'\t'<<r.mu()*365.<<'\t'
       <<r.global_scale_moves_proposed()<<'\t'<<r.global_scale_moves_accepted()<<'\t'<<abslog20(r)<<'\n';
  }
  static auto step20(Run& r,online::Tail sizes,int cycle,std::mt19937_64& engine,
                     bool checking,std::ostream& out) -> void {
    auto tick=online::Timer::now();
    auto scope=Local_arena_scope{};
    // guard15 is also checked once immediately before the run16 loop.
    guard15(r);
    auto d=measure20(r,sizes);
    const auto z=h20::draw(engine,d.T);
    const auto logu=std::log(z.uniform);
    const auto y=z.proposed;
    require(std::isfinite(y) && std::isfinite(logu),"H20 variate");
    const bool legal=y>std::max(d.a,d.b);
    auto h=h20::Ratio{};
    auto taken=false;
    auto refresh=0.;
    h20::Real fold=0, forward=0, reverse=0;
    std::string physical,params,rng;
    if (checking) {
      physical=online::physical(r.tree_);
      params=model(r);
      rng=streams(r);
    }
    if (legal) {
      h=h20::ratio(d,y,sky(r).x(),sky(r).gamma());
      taken=logu<std::min(0.L,h.total());
      if (taken || checking) {
        auto start=online::Timer::now();
        auto candidate=r.tree_;
        warp20(candidate,y);
        auto anchors=bind_calibrations_ignoring_times(r.calibrations_,candidate);
        require(anchors==r.calibration_nodes_,"H20 calibration targets");
        auto next=stage15(r,std::move(candidate),anchors,0);
        require(next->step_==r.step_ && next->next_global_move_step_==r.next_global_move_step_ &&
                next->exact_batches_proposed_==r.exact_batches_proposed_ &&
                next->exact_batches_accepted_==r.exact_batches_accepted_ &&
                next->global_scale_moves_proposed()==r.global_scale_moves_proposed() &&
                next->global_scale_moves_accepted()==r.global_scale_moves_accepted() &&
                abslog20(*next)==abslog20(r) && next->bitgen_==r.bitgen_ && next->subbitgens_==r.subbitgens_ &&
                next->ref_version_==r.ref_version_ && next->ref_cum_Q_l_is_current() &&
                next->pop_model_==r.pop_model_ && next->num_muts()==r.num_muts() && next->mu()==r.mu(),
                "H20 stage schedule or model");
        refresh=online::elapsed(start);
        if (checking) {
          // Rebuild the pre-state separately, including possibly stale tables
          // after root normalization. No edits to the original on rejection.
          auto base=stage15(r,r.tree_,r.calibration_nodes_,0);
          auto old=audit(*base);
          auto cur=audit(*next);
          require(model(*next)==params && streams(*next)==rng &&
                  model(*base)==params && streams(*base)==rng,"H20 changed model or RNG");
          const auto full=cur.g-old.g+cur.exact-old.exact+cur.cal-old.cal+cur.other-old.other+h.jac;
          const auto post=next->log_posterior()-base->log_posterior()+h.jac;
          forward=std::max(std::abs(full-h.total()),std::abs(post-h.total()));
          require(std::abs(cur.g-old.g-h.dg)<2.e-6 && std::abs(cur.exact-old.exact-h.dc)<1.e-7 &&
                  std::abs(cur.cal-old.cal)<1.e-8 && std::abs(cur.other-old.other)<1.e-8 &&
                  forward<5.e-6 && (logu<std::min(0.L,full))==taken &&
                  (logu<std::min(0.L,post))==taken,"H20 independent MH ratio");
          auto back=h20::ratio(measure20(*next,sizes),d.T,sky(*next).x(),sky(*next).gamma());
          reverse=std::abs(h.total()+back.total());
          auto recovered=next->tree_;
          warp20(recovered,d.T);
          for (int i:{r.tree_.at_root().left_child(),r.tree_.at_root().right_child()}) {
            const auto& src=r.tree_.at(i).mutations;
            auto& dst=recovered.at(i).mutations;
            require(src.size()==dst.size(),"H20 events lost");
            for (std::size_t k=0;k<src.size();++k) {
              fold=std::max(fold,std::abs(static_cast<h20::Real>(src[k].t)-dst[k].t));
              dst[k].t=src[k].t;
            }
          }
          require(fold<5.e-6 && reverse<5.e-6 && online::physical(recovered)==physical,"H20 inverse");
        }
        if (taken) {
          static_assert(std::is_nothrow_move_assignable_v<Run>);
          r=std::move(*next);
          if (checking) audit(r,false);
        }
      }
    }
    if (checking && !taken) {
      require(online::physical(r.tree_)==physical && params==model(r) && rng==streams(r),"H20 rejected write");
    }
    require(-r.tree_.at_root().t==(taken?y:d.T),"H20 wrong resulting age");
    auto elapsed=online::elapsed(tick);
    out<<cycle<<'\t'<<legal<<'\t'<<taken<<'\t'<<d.T/365.<<'\t'<<-r.tree_.at_root().t/365.
       <<'\t'<<y/365.<<'\t';
    if (legal) out<<h.total(); else out<<"NA";
    out<<'\t'<<logu<<'\t'<<d.ka<<'\t'<<d.kb<<'\t'<<elapsed<<'\t';
    if (legal) out<<h.jac<<'\t'<<h.dg<<'\t'<<h.dc;
    else out<<"NA\tNA\tNA";
    out<<'\t'<<z.uniform<<'\t';
    if (checking && legal) out<<fold<<'\t'<<forward<<'\t'<<reverse;
    else out<<"NA\tNA\tNA";
    out<<'\t'<<refresh<<'\t'<<d.a/365.<<'\t'<<d.b/365.<<'\n';
  }
