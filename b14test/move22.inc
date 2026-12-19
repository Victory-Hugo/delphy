  // Fixed-direction Y. Age order is part of the support and never relabelled
  // inside a proposal. All ages used in calculations are positive days.
  struct Y22 {
    // T, L (older), Y (younger), Y's children. Only edges TL,TY,Y1,Y2 change.
    std::array<int,5> id{};
    std::array<double,5> age{};
    std::array<long long,4> count{};
    bool shape=false, blocked=false;
  };
  static auto state22(const Run& r) -> Y22 {
    const auto& t=r.tree_;
    const auto& root=t.at_root();
    Y22 d;
    auto& i=d.id;
    i={t.root,root.left_child(),root.right_child(),-1,-1};
    if (t.at(i[1]).t>t.at(i[2]).t) std::swap(i[1],i[2]);
    d.shape=!t.at(i[1]).is_tip() && !t.at(i[2]).is_tip() && t.at(i[1]).t<t.at(i[2]).t;
    if (d.shape) {
      i[3]=t.at(i[2]).left_child();
      i[4]=t.at(i[2]).right_child();
    }
    for (int k=0;k<(d.shape?5:3);++k) {
      d.age[k]=-t.at(i[k]).t;
      if (k) d.count[k-1]=static_cast<long long>(t.at(i[k]).mutations.size());
    }
    for (int k:{0,2}) {
      const auto& a=r.calibration_nodes_;
      if (std::find(a.begin(),a.end(),i[k])!=a.end()) d.blocked=true;
    }
    return d;
  }
  static auto shift22(const Y22& d,double dx) -> std::array<double,5> {
    auto z=d.age;
    z[0]+=dx;
    z[2]+=2.*dx;
    return z;
  }
  static auto support22(const Y22& d,const std::array<double,5>& z) -> const char* {
    if (!d.shape) return "shape";
    if (d.blocked) return "calibration";
    if (!(z[0]>z[1] && z[1]>z[2] && z[2]>std::max(z[3],z[4]))) return "geometry";
    return "ok";
  }
  static auto ratio22(const Run& r,online::Tail sizes,const Y22& d,
                      const std::array<double,5>& y) -> h20::Ratio {
    using W=long double;
    const auto& z=d.age;
    const auto& t=r.tree_;
    const auto& id=d.id;
    online::Columns cols{t,sizes};
    const auto q=online::generator(r.evo_);
    auto score=h20::Ratio{};
    for (int k=1;k<=4;++k) {
      int p=k<3?0:2;
      const auto& v=t.at(id[k]);
      const W a=static_cast<W>(z[p])-z[k], b=static_cast<W>(y[p])-y[k];
      require(a>0 && b>0 && v.parent==id[p],"Y22 branch");
      const auto& src=cols.seq(id[p]);
      const auto& dst=cols.seq(id[k]);
      std::array<long long,4> n{};
      for (int j=0;j<4;++j) n[j]=cols.ordinary(j);
      for (int j=0;j<cols.size();++j) if (dst[j]!=4) ++n.at(src[j]);
      W h=0;
      for (int j=0;j<4;++j) h-=static_cast<W>(n[j])*q[j][j];
      for (const auto& m:v.mutations) {
        auto f=index_of(m.from), g=index_of(m.to);
        W rem=(-static_cast<W>(m.t)-z[k])/a;
        require(rem>0 && rem<1,"Y22 old event at endpoint");
        h+=rem*(q[f][f]-q[g][g]);
      }
      require(h>=0 && std::isfinite(h),"Y22 exposure");
      score.dg-=h*(b-a);
      score.jac+=d.count[k-1]*std::log(b/a);
    }
    // The younger child can pass unrelated coalescences and grid boundaries.
    // Preserve every unrelated age. kingman sorts and integrates both spectra.
    std::vector<double> ages;
    for (auto i:index_order_traversal(t)) {
      if (t.at(i).is_tip()) {
        require(t.at(i).t==0.,"Y22 tips must be contemporaneous at day zero");
      } else if (i!=id[0] && i!=id[2]) ages.push_back(-t.at(i).t);
    }
    require(ages.size()==1040,"Y22 coalescence count");
    auto prior=[&](const auto& v) {
      ages.resize(1040);
      ages.push_back(v[0]);
      ages.push_back(v[2]);
      return b10::kingman(ages,sky(r).x(),sky(r).gamma());
    };
    const auto before=prior(z);
    score.dc=prior(y)-before;
    require(std::isfinite(score.total()),"Y22 ratio");
    return score;
  }
  static auto warp22(Phylo_tree& t,const Y22& d,const std::array<double,5>& y) -> void {
    using W=long double;
    const auto& z=d.age;
    for (int k=1;k<=4;++k) {
      int p=k<3?0:2;
      const W factor=(static_cast<W>(y[p])-y[k])/(static_cast<W>(z[p])-z[k]);
      double last=-y[p];
      for (auto& m:t.at(d.id[k]).mutations) {
        require(m.t>-z[p] && m.t<-z[k],"Y22 invalid event");
        const auto s=static_cast<double>(-y[k]+(static_cast<W>(m.t)+z[k])*factor);
        require(s>=last && s>-y[p] && s<-y[k],"Y22 rounded event");
        m.t=last=s;
      }
    }
    for (int k:{0,2}) t.at(d.id[k]).t=-y[k];
  }
  static auto step22(Run& r,online::Tail sizes,int cycle,std::mt19937_64& engine,
                     bool checking,std::ostream& out) -> void {
    using W=long double;
    const auto tick=online::Timer::now();
    auto scope=Local_arena_scope{};
    guard15(r);
    const auto d=state22(r);
    const auto& z=d.age;
    const auto count=r.num_muts();
    const auto mu=365.*r.mu();
    // Box-Muller, three fresh words unconditional on support, no redraw.
    static_assert(h20::sigma==3500.*365.);
    const auto draw=h20::draw(engine,0.);
    const auto dx=.5*draw.proposed;
    const W logu=std::log(draw.uniform);
    require(std::isfinite(dx) && std::isfinite(logu) && mu>0,"Y22 variates");
    const auto y=shift22(d,dx);
    const auto reason=std::string{support22(d,y)};
    const bool valid=reason=="ok";
    auto h=h20::Ratio{};
    bool taken=false;
    double refresh=0;
    W fold=0,forward=0,reverse=0;
    std::string original,params,rng;
    if (checking) {
      original=online::physical(r.tree_);
      params=model(r);
      rng=streams(r);
    }
    if (valid) {
      h=ratio22(r,sizes,d,y);
      taken=logu<std::min(0.L,h.total());
      if (taken || checking) {
        const auto start=online::Timer::now();
        auto candidate=r.tree_;
        warp22(candidate,d,y);
        auto anchors=bind_calibrations_ignoring_times(r.calibrations_,candidate);
        require(anchors==r.calibration_nodes_,"Y22 calibration targets");
        auto next=stage15(r,std::move(candidate),anchors,0);
        require(next->step_==r.step_ && next->next_global_move_step_==r.next_global_move_step_ &&
                next->exact_batches_proposed_==r.exact_batches_proposed_ &&
                next->exact_batches_accepted_==r.exact_batches_accepted_ &&
                next->global_scale_moves_proposed()==r.global_scale_moves_proposed() &&
                next->global_scale_moves_accepted()==r.global_scale_moves_accepted() &&
                abslog20(*next)==abslog20(r) && next->bitgen_==r.bitgen_ && next->subbitgens_==r.subbitgens_ &&
                next->ref_version_==r.ref_version_ && next->ref_cum_Q_l_is_current() &&
                next->pop_model_==r.pop_model_ && next->num_muts()==count && next->mu()==r.mu(),
                "Y22 stage schedule or model");
        refresh=online::elapsed(start);
        if (checking) {
          auto base=stage15(r,r.tree_,r.calibration_nodes_,0);
          auto old=audit(*base);
          auto cur=audit(*next);
          require(model(*next)==params && streams(*next)==rng &&
                  model(*base)==params && streams(*base)==rng,"Y22 changed model or RNG");
          const W full=(cur.g-old.g)+(cur.exact-old.exact)+(cur.cal-old.cal)+(cur.other-old.other)+h.jac;
          const W post=next->log_posterior()-base->log_posterior()+h.jac;
          forward=std::max(std::abs(full-h.total()),std::abs(post-h.total()));
          require(std::abs(cur.g-old.g-h.dg)<2.e-6L && std::abs(cur.exact-old.exact-h.dc)<1.e-7L &&
                  std::abs(cur.cal-old.cal)<1.e-8 && std::abs(cur.other-old.other)<1.e-8 &&
                  forward<5.e-6L && (logu<std::min(0.L,full))==taken &&
                  (logu<std::min(0.L,post))==taken,"Y22 independent MH ratio");
          const auto back=state22(*next);
          const auto x=shift22(back,-dx);
          require(back.id==d.id && back.age==y && back.count==d.count &&
                  std::string{support22(back,x)}=="ok","Y22 reverse support");
          reverse=std::abs(h.total()+ratio22(*next,sizes,back,x).total());
          auto recovered=next->tree_;
          warp22(recovered,back,x);
          for (int i:d.id) {
            const auto& src=r.tree_.at(i);
            auto& dst=recovered.at(i);
            fold=std::max(fold,std::abs(static_cast<W>(src.t)-dst.t));
            dst.t=src.t;
            require(src.mutations.size()==dst.mutations.size(),"Y22 events lost");
            if (i==d.id[0]) continue; // Reference differences are never physical substitutions.
            for (std::size_t k=0;k<src.mutations.size();++k) {
              fold=std::max(fold,std::abs(static_cast<W>(src.mutations[k].t)-dst.mutations[k].t));
              dst.mutations[k].t=src.mutations[k].t;
            }
          }
          require(fold<5.e-6L && reverse<5.e-6L && online::physical(recovered)==original,"Y22 inverse");
          require(online::physical(r.tree_)==original && model(r)==params && streams(r)==rng,
                  "Y22 staged write");
        }
        if (taken) {
          static_assert(std::is_nothrow_move_assignable_v<Run>);
          r=std::move(*next);
          if (checking) audit(r,false);
        }
      }
    }
    if (checking && !taken) {
      require(online::physical(r.tree_)==original && params==model(r) && rng==streams(r),"Y22 rejected write");
    }
    const auto end=state22(r);
    require(end.id==d.id && end.age==(taken?y:z) && end.count==d.count && mu==365.*r.mu() &&
            count==r.num_muts(),"Y22 wrong final state");
    const auto elapsed=online::elapsed(tick);
    out<<cycle<<'\t'<<valid<<'\t'<<taken;
    for (int i=0;i<3;++i) out<<'\t'<<z[i]/365.<<'\t'<<end.age[i]/365.;
    out<<'\t'<<mu<<'\t'<<dx/365.<<'\t'<<h.total()<<'\t'<<logu;
    for (auto k:d.count) out<<'\t'<<k;
    out<<'\t'<<elapsed<<'\t'<<h.jac<<'\t'<<h.dg<<'\t'<<h.dc<<'\t'<<draw.uniform
       <<'\t'<<fold<<'\t'<<forward<<'\t'<<reverse<<'\t'<<refresh<<'\t'<<reason
       <<'\t'<<(valid && checking)<<'\t'<<count<<'\n';
  }
