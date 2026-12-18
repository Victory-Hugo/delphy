  static auto restore15(Run& r, const std::string& file) -> void {
    auto in = std::ifstream{file};
    in.exceptions(std::ios::badbit | std::ios::failbit);
    tag(in, "B15");
    auto tree_hash = std::string{}, model_hash = std::string{}, stream_hash = std::string{};
    auto posterior = 0.;
    auto ref_version = int64_t{};
    auto main = std::mt19937{}, local = std::mt19937{};
    in >> tree_hash >> model_hash >> stream_hash >> posterior >> r.step_ >> r.next_global_move_step_
       >> r.exact_batches_accepted_ >> r.exact_batches_proposed_ >> ref_version >> main >> local;
    auto m = r.subst_model_;
    in >> r.skygrid_tau_ >> m.mu;
    for (auto a : k_all_real_seq_letters) { in >> m.pi_a[a]; }
    for (auto& v : m.class_rate) { in >> v; }
    auto knots = sky(r).x(), gamma = sky(r).gamma();
    for (auto& v : knots) { in >> v; }
    for (auto& v : gamma) { in >> v; }
    require(knots == sky(r).x(), "grid changed");
    r.set_subst_model(m);
    r.set_mu(m.mu);
    r.set_pop_model(std::make_shared<Skygrid_pop_model>(knots, gamma, Skygrid_pop_model::Type::k_staircase));
    auto root = 0, n = 0, length = 0;
    auto ref = std::string{};
    in >> root >> n >> length >> ref;
    require(n == std::ssize(r.tree_) && length == r.tree_.num_sites() && length == std::ssize(ref), "dimensions");
    auto tree = Phylo_tree{n};
    tree.root = root;
    tree.ref_sequence.resize(length);
    for (auto l = 0; l < length; ++l) {
      require(ref[l] >= 'A' && ref[l] <= 'D', "invalid reference code");
      tree.ref_sequence[l] = real_seq_letter_from_index(ref[l]-'A');
    }
    for (auto i : index_order_traversal(tree)) {
      auto& v = tree.at(i);
      auto id = 0, a = 0, b = 0, nm = 0, ni = 0, nf = 0;
      in >> id >> v.parent >> a >> b >> v.t;
      v.t_min = static_cast<float>(number(in));
      v.t_max = static_cast<float>(number(in));
      in >> std::quoted(v.name) >> nm >> ni >> nf;
      require(i == id && nm >= 0 && ni >= 0 && nf >= 0, "checkpoint node");
      v.children = {a,b};
      for (auto j = 0; j < nm; ++j) {
        auto from = 0, l = 0, to = 0;
        auto t = 0.;
        in >> from >> l >> to >> t;
        v.mutations.push_back({real_seq_letter_from_index(from), l, real_seq_letter_from_index(to), t});
      }
      while (ni > 0) {
        auto lo = 0, hi = 0;
        in >> lo >> hi;
        require(lo >= 0 && hi > lo && hi <= length && hi-lo <= ni, "checkpoint mask");
        v.missations.intervals.insert({lo,hi});
        ni -= hi-lo;
      }
      for (auto j = 0; j < nf; ++j) {
        auto l = 0, x = 0;
        in >> l >> x;
        v.missations.from_states.emplace(l, real_seq_letter_from_index(x));
      }
    }
    tag(in, "END");
    require(online::physical(tree) == tree_hash, "tree checkpoint mismatch");
    assert_phylo_tree_integrity(tree,true);
    r.invalidate_derived_quantities();
    install(r, std::move(tree));
    r.bitgen_ = main;
    r.subbitgens_.at(0) = local;
    require(model(r) == model_hash && streams(r) == stream_hash && online::physical(r.tree_) == tree_hash,
            "checkpoint tree, model or random streams changed");
    close(r.log_posterior(), posterior, 1.e-6, "checkpoint posterior");
    audit(r);
    std::cout << "RESTORED " << tree_hash << ' ' << model_hash << ' ' << stream_hash << ' '
              << std::setprecision(17) << r.log_posterior()-posterior << ' ' << ref_version << std::endl;
  }
