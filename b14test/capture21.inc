  // A read-only probe. The only mutable states in the audit are private copies.
  static auto capture21(Run& r,online::Tail sizes,int cycle,std::ostream& out) -> void {
    auto scope=Local_arena_scope{};
    using W=long double;
    const auto& t=r.tree_;
    const auto& root=t.at_root();
    guard15(r);
    std::array<int,7> id{t.root,root.left_child(),root.right_child(),-1,-1,-1,-1};
    if (t.at(id[1]).t>t.at(id[2]).t) std::swap(id[1],id[2]);
    require(!t.at(id[1]).is_tip() && !t.at(id[2]).is_tip() &&
            t.at(id[1]).t<t.at(id[2]).t,"B21 needs two distinct internal children");
    for (int i:{1,2}) {
      id[2*i+1]=t.at(id[i]).left_child();
      id[2*i+2]=t.at(id[i]).right_child();
    }
    std::array<double,7> z{};
    std::array<int,3> cal{};
    for (int i=0;i<7;++i) z[i]=-t.at(id[i]).t;
    for (int i=0;i<3;++i) {
      cal[i]=std::find(r.calibration_nodes_.begin(),r.calibration_nodes_.end(),id[i])!=r.calibration_nodes_.end();
    }
    std::array<long long,6> count{};
    std::array<W,6> h{};
    online::Columns cols{t,sizes};
    auto q=online::generator(r.evo_);
    for (int k=0;k<6;++k) {
      const int parent=id[k/2],child=id[k+1];
      const auto& v=t.at(child);
      require(v.parent==parent && t.at(parent).t<v.t,"B21 edge");
      const auto& a=cols.seq(parent);
      const auto& b=cols.seq(child);
      std::array<long long,4> freq{};
      for (int j=0;j<4;++j) freq[j]=cols.ordinary(j);
      for (int j=0;j<cols.size();++j) if (b[j]!=4) ++freq.at(a[j]);
      for (int j=0;j<4;++j) h[k]-=static_cast<W>(freq[j])*q[j][j];
      count[k]=static_cast<long long>(v.mutations.size());
      for (const auto& m:v.mutations) {
        const auto f=index_of(m.from),g=index_of(m.to);
        const W rem=(static_cast<W>(v.t)-m.t)/(v.t-t.at(parent).t);
        require(rem>0 && rem<1,"B21 mutation endpoint");
        h[k]+=rem*(q[f][f]-q[g][g]);
      }
      require(h[k]>=0 && std::isfinite(h[k]),"B21 exposure");
    }
    std::vector<double> other;
    for (auto i:index_order_traversal(t)) {
      if (i!=id[0] && i!=id[1] && i!=id[2] && !t.at(i).is_tip()) other.push_back(-t.at(i).t);
    }
    std::sort(other.begin(),other.end());
    require(other.size()==1039 && other.front()>0 && other.back()<z[1],"B21 coalescences");
    // Direction 0 is the old H as a reference. All other directions preserve S.
    const std::array<std::array<int,3>,4> dirs{{{1,0,0},{1,1,1},{1,2,0},{1,0,2}}};
    std::array<double,4> trial{};
    std::array<W,4> logratio{},error{},inv{};
    if (cycle%500==0) {
      auto orig=online::physical(t),rng=streams(r),params=model(r);
      auto copy=stage15(r,t,r.calibration_nodes_,0);
      auto old=audit(*copy);
      for (int j=0;j<4;++j) {
        auto v=dirs[j];
        if (cal[0] || (cal[1] && v[1]) || (cal[2] && v[2])) continue;
        double dx=((cycle/500+j)%2==0?1.:-1.)*1000.*365.;
        std::array<double,7> y=z;
        auto legal=[&]() {
          for (int i=0;i<3;++i) y[i]=z[i]+v[i]*dx;
          if (y[1]<=y[2]) return false;
          for (int k=0;k<6;++k) if (y[k/2]<=y[k+1]) return false;
          return true;
        };
        for (int m=0;m<50 && !legal();++m) dx*=.5;
        require(legal() && y[0]!=z[0],"B21 audit support");
        trial[j]=dx;
        auto tree=t;
        W jac=0,seq=0;
        for (int k=0;k<6;++k) {
          const W a=z[k/2]-z[k+1], b=y[k/2]-y[k+1];
          jac+=count[k]*std::log(b/a);
          seq-=h[k]*(b-a);
          auto& child=tree.at(id[k+1]);
          auto last=-y[k/2];
          for (auto& m:child.mutations) {
            const W rem=(-static_cast<W>(m.t)-z[k+1])/a;
            const double s=static_cast<double>(-y[k+1]-rem*b);
            require(s>=last && s>-y[k/2] && s<-y[k+1],"B21 event range");
            const W recovered=-z[k+1]-(-static_cast<W>(s)-y[k+1])*a/b;
            inv[j]=std::max(inv[j],std::abs(recovered-m.t));
            last=s;
            m.t=s;
          }
        }
        for (int i=0;i<3;++i) tree.at(id[i]).t=-y[i];
        auto anchors=bind_calibrations_ignoring_times(r.calibrations_,tree);
        require(anchors==r.calibration_nodes_,"B21 changed calibration");
        auto next=stage15(r,std::move(tree),anchors,0);
        auto cur=audit(*next);
        auto coal=[&](const auto& ages) {
          auto all=other;
          all.insert(all.end(),ages.begin(),ages.begin()+3);
          return b10::kingman(all,sky(r).x(),sky(r).gamma());
        };
        W dc=coal(y)-coal(z);
        logratio[j]=seq+dc+jac;
        W full=next->log_posterior()-copy->log_posterior()+jac;
        error[j]=std::abs(full-logratio[j]);
        require(std::abs(cur.g-old.g-seq)<2.e-6L && std::abs(cur.exact-old.exact-dc)<1.e-7L &&
                std::abs(cur.cal-old.cal)<1.e-8 && std::abs(cur.other-old.other)<1.e-8 &&
                error[j]<5.e-6L && inv[j]<5.e-6L && next->num_muts()==copy->num_muts() &&
                params==model(*next) && rng==streams(*next),"B21 independent target or inverse");
      }
      require(online::physical(t)==orig && rng==streams(r) && params==model(r),"B21 altered source");
    }
    if (cycle==0) out<<"cycle\tage\tK\th\tcal\tother\ttrial\tlogratio\terror\tinverse\n";
    out<<cycle;
    auto put=[&](const auto& a) {
      char sep='\t';
      for (auto x:a) {out<<sep<<x;sep=',';}
    };
    put(z);put(count);put(h);put(cal);put(other);put(trial);put(logratio);put(error);put(inv);
    out<<'\n';
  }
