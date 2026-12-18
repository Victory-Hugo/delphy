  // Private diagnostic checkpoint. The unchanged model settings come from the B11 initializer.
  static auto capture15(Run& r, const std::string& file) -> void {
    require(not std::filesystem::exists(file), "existing checkpoint");
    auto out = std::ofstream{file};
    out.exceptions(std::ios::badbit | std::ios::failbit);
    const auto& t = r.tree_;
    const auto& m = r.subst_model_;
    out << std::setprecision(17) << "B15 " << online::physical(t) << ' ' << model(r) << ' ' << streams(r)
        << ' ' << r.log_posterior() << ' ' << r.step_ << ' ' << r.next_global_move_step_ << ' '
        << r.exact_batches_accepted_ << ' ' << r.exact_batches_proposed_ << ' ' << r.ref_version_ << '\n'
        << r.bitgen_ << '\n' << r.subbitgens_.at(0) << '\n' << r.skygrid_tau_ << ' ' << m.mu;
    for (auto a : k_all_real_seq_letters) { out << ' ' << m.pi_a[a]; }
    for (auto v : m.class_rate) { out << ' ' << v; }
    for (auto v : sky(r).x()) { out << ' ' << v; }
    for (auto v : sky(r).gamma()) { out << ' ' << v; }
    out << '\n' << t.root << ' ' << std::ssize(t) << ' ' << t.num_sites() << '\n';
    for (auto a : t.ref_sequence) { out.put(static_cast<char>('A' + index_of(a))); }
    out << '\n';
    for (auto i : index_order_traversal(t)) {
      const auto& v = t.at(i);
      out << i << ' ' << v.parent << ' ' << (v.is_tip() ? -1 : v.left_child()) << ' '
          << (v.is_tip() ? -1 : v.right_child()) << ' ' << v.t << ' ' << v.t_min << ' ' << v.t_max
          << ' ' << std::quoted(v.name) << ' ' << std::ssize(v.mutations) << ' '
          << v.missations.intervals.num_sites() << ' ' << std::ssize(v.missations.from_states) << '\n';
      for (auto a : v.mutations) {
        out << index_of(a.from) << ' ' << a.site << ' ' << index_of(a.to) << ' ' << a.t << '\n';
      }
      for (auto [a,b] : v.missations.intervals) { out << a << ' ' << b << '\n'; }
      auto ordered = std::map<int,int>{};
      for (auto [l,a] : v.missations.from_states) { ordered.emplace(l,index_of(a)); }
      for (auto [l,a] : ordered) { out << l << ' ' << a << '\n'; }
    }
    out << "END\n";
    out.close();
  }
