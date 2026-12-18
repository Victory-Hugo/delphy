  static auto measure15(Run& r, int target, int pair, int cycle, const std::string& prefix, uint64_t seed) -> void {
    using namespace test15;
    auto file = std::ofstream{prefix+".selection.tsv"};
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file << std::setprecision(17) << "pair\tcycle\trho\tj\tstatus\tfocus\tanchors\tcherries\tattempts\thits"
         << "\tobserved\ttheory\tmean_route_ns\tlayout_us\twall_s\n";
    for (auto rho : {0.,.1}) {
      auto start = online::Timer::now();
      auto x = layout(r.tree_,r.calibrations_,r.calibration_nodes_,rho);
      auto micros = 1.e6*online::elapsed(start);
      auto size = std::ssize(x.nodes())+1;
      auto count = std::vector<int>(size);
      auto nanos = std::vector<double>(size);
      auto probability = std::vector<double>(size);
      auto state = std::vector<int>(size,-1);
      auto degrees = std::vector<int>(size,-1);
      auto cherries = std::vector<int>(size,-1);
      auto add = [&](sel::Attempt a,double prob) {
        auto idx = a.j+1;
        probability.at(idx) += prob;
        state[idx] = static_cast<int>(a.stop);
        if (a.stop == sel::Stop::proceed) {
          auto b = x.block(a.j);
          degrees[idx] = b.anchor_count;
          cherries[idx] = std::ssize(b.expand);
        }
      };
      for (auto k = 0; k < std::ssize(x.edges()); ++k) {
        add(x.uniform_route(k),(1.-rho)/std::ssize(x.edges()));
      }
      if (rho > 0.) {
        for (auto k = 0; k < std::ssize(x.anchors()); ++k) {
          for (auto up : {true,false}) { add(x.anchor_route(k,up),rho/(2*std::ssize(x.anchors()))); }
        }
      }
      close(std::accumulate(probability.begin(),probability.end(),0.),1.,1.e-12,"route mass");
      auto rng = math::RNG{seed + (rho > 0. ? 531 : 721)};
      constexpr auto attempts = 1'000'000;
      start = online::Timer::now();
      for (auto draw = 0; draw < attempts; ++draw) {
        auto tick = online::Timer::now();
        auto pick = x.draw(rng);
        auto idx = pick.j+1;
        if (pick.stop == sel::Stop::proceed) {
          auto b = x.block(pick.j);
          require(std::abs(b.probability-probability[idx]) < 1.e-14 && b.anchor_count == degrees[idx] &&
                  std::ssize(b.expand) == cherries[idx], "marginal route mismatch");
        }
        nanos[idx] += 1.e9*online::elapsed(tick);
        ++count[idx];
        require(state[idx] == static_cast<int>(pick.stop), "selection status");
      }
      auto seconds = online::elapsed(start);
      for (auto idx = 0; idx < size; ++idx) {
        if (state[idx] < 0) { continue; }
        file << pair << '\t' << cycle << '\t' << rho << '\t' << idx-1 << '\t' << state[idx] << '\t'
             << (idx == target+1) << '\t' << degrees[idx] << '\t' << cherries[idx] << '\t' << attempts << '\t'
             << count[idx] << '\t' << count[idx]/double(attempts) << '\t' << probability[idx] << '\t'
             << nanos[idx]/std::max(1,count[idx]) << '\t' << micros << '\t' << seconds << '\n';
      }
    }
  }
  static auto boundary_checks15(const test15::Layout& x, int target) -> void {
    auto body = x.block(target);
    auto caught = 0;
    for (auto anchor : x.anchors()) {
      try { (void)x.block(anchor); } catch (const std::invalid_argument&) { ++caught; }
    }
    require(caught == std::ssize(x.anchors()), "hard anchor selected");
    for (auto outside : body.roots) {
      auto lo = 0.;
      for (auto h : body.roots) { if (outside != h) { lo = std::max(lo,x.nodes().at(h).age); } }
      for (auto age : {lo,x.nodes().at(body.u).age}) {
        try { (void)x.rewire(target,outside,age); } catch (const std::invalid_argument&) { ++caught; }
      }
    }
    require(caught == 6 + std::ssize(x.anchors()), "age boundary accepted");
    std::cout << "PASS boundaries " << std::ssize(x.anchors()) << " 6" << std::endl;
  }
  static auto return_fixture15(Run& r, online::Tail sizes, int j, const test15::Layout& tree) -> void {
    auto copy = r.tree_;
    auto w = online::Columns{copy,sizes};
    auto l = online::V;
    while (std::binary_search(w.extra.begin(),w.extra.end(),l)) { ++l; }
    auto a = real_seq_letter_from_index(w.base(l));
    auto b = real_seq_letter_from_index((w.base(l)+1)%4);
    auto v = tree.block(j).expand.front();
    auto& child = copy.at(copy.at(v).left_child());
    auto span = child.t-copy.at(v).t;
    child.mutations.push_back({a,l,b,child.t-span*.75});
    child.mutations.push_back({b,l,a,child.t-span*.25});
    sort_mutations(child.mutations);
    assert_phylo_tree_integrity(copy,true);
    auto n = r.num_muts();
    install(r,std::move(copy));
    require(r.num_muts() == n+2, "positive return fixture");
  }
