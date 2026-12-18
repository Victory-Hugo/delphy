  // Inside Kernel_test_peer. No draws, re-rooting, cache correction or reference edits.
  template <class R> static auto weight19(const R& r) -> double {
    if constexpr (requires { r.marginal_node_time_weight(); }) return r.marginal_node_time_weight();
    return -1.;
  }
  template <class R> static auto window19(const R& r) -> double {
    if constexpr (requires { r.marginal_node_time_window(); }) return r.marginal_node_time_window();
    return -1.;
  }
  static auto capture19(const Run& r, online::Tail sizes, int cycle, std::ostream& out,
                        const std::vector<int>& first, const std::vector<int>& second) -> void {
    guard15(r);
    const auto& t = r.tree_;
    const auto& v = t.at_root();
    const auto i = v.left_child(), j = v.right_child();
    require(std::find(r.calibration_nodes_.begin(),r.calibration_nodes_.end(),t.root)==r.calibration_nodes_.end(),
            "B19 needs an uncalibrated root");
    const double T = -v.t, a = -t.at(i).t, b = -t.at(j).t;
    require(T > std::max(a,b) && std::min(a,b)>=0., "root child age");
    online::Columns w{t,sizes};
    const auto& rr = w.seq(t.root);
    const auto& ca = w.seq(i);
    const auto& cb = w.seq(j);
    const auto q = online::generator(r.evo_);
    using Four = std::array<double,4>;
    Four pi{};
    for (auto l : k_all_real_seq_letters) {
      pi[index_of(l)] = r.evo_.partition_evo_model.at(0).pi_a[l];
    }
    using Counts = std::array<long long,16>;
    Counts ra{}, rb{}, ab{};
    long long total=0, missing=0;
    auto add = [&](int h, int x, int y, long long n) {
      require(n>=0 && h>=0 && x>=0 && y>=0 && h<=4 && x<=4 && y<=4, "B19 state");
      total += n;
      if (x!=4) { require(h!=4,"A visible without root"); ra.at(4*h+x)+=n; }
      if (y!=4) { require(h!=4,"B visible without root"); rb.at(4*h+y)+=n; }
      if (x!=4 && y!=4) ab.at(4*x+y)+=n;
      if (x==4 && y==4) missing+=n;
    };
    for (int k=0; k<w.size(); ++k) add(rr[k],ca[k],cb[k],1);
    for (int k=0; k<4; ++k) add(k,k,k,w.ordinary(k));
    require(total==online::L,"B19 site mass");
    double limit = std::max(a,b);
    long double hazard=0.;
    auto integrated = [&](const auto& node,const Counts& m) {
      long double z=0.;
      for (int u=0; u<16; ++u) z-=static_cast<long double>(m[u])*q[u/4][u/4];
      hazard+=z;
      for (const auto& mut : node.mutations) {
        const auto u=index_of(mut.from), l=index_of(mut.to);
        const long double rem=(node.t-mut.t)/(node.t-v.t);
        require(rem>0 && rem<1,"B19 branch event time");
        z+=rem*(q[u][u]-q[l][l]);
        limit=std::max(limit,-static_cast<double>(mut.t));
      }
      return z;
    };
    const auto ha=integrated(t.at(i),ra);
    const auto hb=integrated(t.at(j),rb);
    const auto& sub = r.subruns_.at(0);
    if (!cycle) out << "cycle\tT\ta\tb\tlimit\thazard\tka\tkb\tha\thb\tmu\tweight\twindow\tsub_weight\tsub_window"
                       "\tmissing\tpi\tQ\tra\trb\tab\tx\tgamma\tc4695\tc44957\n";
    out << cycle << '\t' << T << '\t' << a << '\t' << b << '\t' << limit << '\t' << hazard << '\t'
        << t.at(i).mutations.size() << '\t' << t.at(j).mutations.size() << '\t' << ha << '\t' << hb
        << '\t' << r.mu() << '\t' << weight19(r) << '\t' << window19(r)
        << '\t' << weight19(sub) << '\t' << window19(sub) << '\t' << missing;
    auto write = [&](const auto& data) {
      char sep = '\t';
      for (const auto& value:data) { out << sep << value; sep=','; }
    };
    std::array<double,16> qv{};
    for (int k=0; k<16; ++k) qv[k]=q[k/4][k%4];
    write(pi); write(qv); write(ra); write(rb); write(ab);
    write(sky(r).x()); write(sky(r).gamma()); write(first); write(second);
    out << '\n';
  }
