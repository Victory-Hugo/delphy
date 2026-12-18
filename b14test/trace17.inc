  // Diagnostic target only. File handles are local to the single B16 test run.
  inline static std::ofstream* states17 = nullptr;
  inline static std::ofstream* odds17 = nullptr;
  inline static std::ofstream* terms17 = nullptr;
  inline static int tick17 = 0;
  inline static constexpr std::array<int,13> sites17 =
      {1096,4475,4695,7532,18333,21760,35716,40016,41982,43082,44957,58228,65515};

  static auto trace17(const Phylo_tree& t, const char* phase, const std::vector<int>* expected) -> void {
    if (!states17) { return; }
    using Bases = std::array<int,13>;
    Bases m{}, d{}, f{}, ref{};
    for (int k=0;k<13;++k) { ref[k] = index_of(t.ref_sequence.at(sites17[k]-1)); }
    auto visit = [&](auto&& self, int node, Bases v) -> Bases {
      const auto& n = t.at(node);
      const auto parent = v;
      for (auto [lo,hi] : n.missations.intervals) {
        for (int k=0;k<13;++k) {
          if (lo<=sites17[k]-1 && sites17[k]-1<hi) { v[k]=4; }
        }
      }
      for (const auto& e : n.mutations) {
        auto p = std::lower_bound(sites17.begin(),sites17.end(),e.site+1);
        if (p==sites17.end() || *p!=e.site+1) { continue; }
        const auto k = p-sites17.begin();
        require(v[k]==index_of(e.from) && e.from!=e.to,"B17 discontinuous history");
        v[k]=index_of(e.to);
        if (node!=t.root) { ++m[k]; }
      }
      for (int k=0;k<13;++k) {
        if (node!=t.root && v[k]<4 && parent[k]!=v[k]) { ++d[k]; }
      }
      if (n.is_tip()) {
        for (auto& a : v) { a = a==4 ? 15 : (1<<a); }
        return v;
      }
      auto l = self(self,n.left_child(),v);
      auto r = self(self,n.right_child(),v);
      for (int k=0;k<13;++k) {
        int common = l[k]&r[k];
        if (!common) { ++f[k]; }
        l[k]=common ? common : (l[k]|r[k]);
      }
      return l;
    };
    visit(visit,t.root,ref);
    for (int k=0;k<13;++k) {
      require(f[k]<=d[k] && d[k]<=m[k],"B17 F,D,M");
      if (expected) { require(m[k]==expected->at(sites17[k]-1),"B17 monitor discrepancy"); }
      *states17 << tick17 << '\t' << phase << '\t' << sites17[k] << '\t' << m[k] << '\t' << d[k] << '\t' << f[k] << '\n';
    }
  }

  // Probe both orientations on a predeclared grid. No graft, acceptance draw, or write to Run.
  static auto probe17(Run& r, online::Control& ctl) -> void {
    using namespace online;
    if (!states17) { return; }
    trace17(r.tree_,"before_b11",nullptr);
    if (tick17!=1 && tick17%100!=0 && tick17!=27 && tick17!=641 && tick17!=1081) { return; }
    auto scope = Local_arena_scope{};
    const auto& t=r.tree_;
    auto& panel=ctl.panel;
    for (int label : {63,173}) {
      int other=label==63?173:63;
      int x=panel.node.at(label), b=panel.node.at(other);
      auto emit=[&](const char* why, int old, int legal, double qf, double qr, double alpha) {
        *odds17 << tick17 << '\t' << label << '\t' << other << '\t' << old << '\t' << why << '\t'
                << legal << '\t' << panel.eligible.size() << '\t' << qf << '\t' << qr << '\t'
                << alpha << '\t' << (qf*alpha/panel.eligible.size()) << '\n';
      };
      int p=t.at(x).parent;
      if (p==t.root || !panel.tips.contains(x)) { emit("source",-1,0,0,0,0);continue; }
      int a=panel.sibling(t,x);
      if (!t.at(a).is_tip()) { emit("internal",-1,0,0,0,0);continue; }
      int old=panel.id.at(a);
      if (a==b) { emit("already",old,0,0,0,0);continue; }
      if (!panel.tips.contains(a)) { emit("calibration",old,0,0,0,0);continue; }
      Columns w(t,panel.sizes);
      Cut c(w,panel,x);
      b11::PartnerKernel partners(c.legal);
      int count=static_cast<int>(c.legal.size());
      if (!partners.eligible(a) || partners.probability(a,b)==0) { emit("support",old,count,0,0,0);continue; }
      auto pair=partners.pair(a,b);
      online::Proposal z(c,b,generator(r.evo_),sky(r));
      std::seed_seq seed{uint32_t(0x17d1),uint32_t(ctl.seed),uint32_t(ctl.seed>>32),uint32_t(tick17),uint32_t(label)};
      online::Engine aux(seed);
      // Check the full partner probability against the three component weights.
      auto min_dist = c.legal.front().distance;
      auto target_dist = min_dist;
      auto pa = -1;
      auto nmin = 0;
      for (const auto& item : c.legal) {
        if (item.node==a) { pa=item.parent; continue; }
        if (item.node==b) { target_dist=item.distance; }
        if (!nmin || item.distance<min_dist) { min_dist=item.distance; nmin=0; }
        if (item.distance==min_dist) { ++nmin; }
      }
      auto sibling = -1;
      for (const auto& item : c.legal) {
        if (item.node!=a && item.parent==pa) { sibling=item.node; }
      }
      const double flat=0.10/(count-1);
      const double near=target_dist==min_dist ? 0.45/nmin : 0.;
      const double tree=sibling<0 ? 0.45/(count-1) : (sibling==b ? 0.45 : 0.);
      require(nmin>0 && pa>=0 && std::abs(pair.q_forward-flat-near-tree)<1.e-14,"B17 partner weights");
      double alpha=0.;
      for (int j=0;j<64;++j) {
        const double u=z.cb.draw(aux);
        auto h=z.terms(-t.at(p).t,u,pair);
        const double ell=h.ratio();
        *terms17 << tick17 << '\t' << label << '\t' << j << '\t' << u << '\t' << h.delta_sequence
                 << '\t' << h.delta_exact << '\t' << h.delta_cal << '\t' << h.log_partner
                 << '\t' << h.log_time << '\t' << h.log_selection << '\t' << ell
                 << '\t' << flat << '\t' << near << '\t' << tree << '\n';
        require(std::isfinite(ell),"B17 log ratio");
        alpha+=std::exp(std::min(ell,0.))/64.;
      }
      emit("ok",old,count,pair.q_forward,pair.q_reverse,alpha);
    }
  }
