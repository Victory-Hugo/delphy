  // Long-range regraft of a subtree X with the histories of the affected branches integrated out.
  //
  // State s: X hangs from P on branch G->S.  State s': X hangs from P' on branch G2->S2 of the tree without X.
  // Fixed exterior U: the sequences of G, S, X, G2, S2 and every path outside the affected branches.  Integrated:
  // the state of P and the paths on G->P, P->S, P->X, G2->S2 (in s) or G->S, G2->P', P'->S2, P'->X (in s').
  //
  //   log r = log Z(s') - log Z(s) + log prior(s') - log prior(s) + log q(s | s') - log q(s' | s),
  //
  // Z is the product over columns of the integrated branch densities, the prior is the exact coalescent prior of
  // the node ages (only P's age changes; calibration targets and their ages must be unchanged), and q is the choice
  // of X, the choice of the target branch and a piecewise-constant density of the new age.  X is drawn with weight
  // 1 + tension * (Poisson deviance of its branch's event count), which depends on the paths and is recomputed on the
  // candidate.  The target is drawn among a shortlist (the `shortlist` branches of the pruned tree with the lowest
  // cheap score) with probability proportional to its integrated mass; a reverse branch outside the reverse
  // shortlist rejects the proposal.  Paths are drawn from their exact conditional distribution given U.
  struct Lr_config {
    double cost = 9.0;     // cheap score: nats per differing column
    int shortlist = 32;
    int bins = 32;         // piecewise-constant age proposal on the target branch
    double tension = 1.0;  // 0: X uniform
  };
  struct Lr_draw {
    int x = -1, s_old = -1, s_new = -1, e_old = -1, e_new = -1, stop = 0;
    bool taken = false;
    long double log_r = 0, dz = 0, dprior = 0, dq = 0;
    double t_old = 0, t_new = 0, seconds = 0;
    std::array<double,5> stage{};  // setup, distances, branches, paths, commit
    double check_error = std::numeric_limits<double>::quiet_NaN();
    double check_q = std::numeric_limits<double>::quiet_NaN();
  };

  using Lr_key = std::array<int,5>;  // states at G, S, X, G2, S2; 4 = absent
  using Lr_mat = b15ctmc::Matrix;

  static auto lr_three(const Lr_mat& a, const Lr_mat& b, const Lr_mat& c, int g, int s, int x) -> long double {
    if (s == 4 && x == 4) { return 1.L; }
    require(g < 4, "LR absent parent of a present child");
    auto w = 0.L;
    for (auto j = 0; j < 4; ++j) {
      w += static_cast<long double>(a[g][j]) * (s == 4 ? 1.L : b[j][s]) * (x == 4 ? 1.L : c[j][x]);
    }
    return w;
  }
  static auto lr_one(const Lr_mat& a, int g, int s) -> long double {
    if (s == 4) { return 1.L; }
    require(g < 4, "LR absent parent of a present child");
    return a[g][s];
  }

  // Integrated density of the three branches below a junction at time t on branch top->bottom, for each pattern.
  static auto lr_log_three(const Lr_mat& q, const std::map<std::array<int,3>,size_t>& n,
                           double t_top, double t_bottom, double t_x, double t) -> long double {
    auto a = b15ctmc::transition(q, t - t_top);
    auto b = b15ctmc::transition(q, t_bottom - t);
    auto c = b15ctmc::transition(q, t_x - t);
    auto out = 0.L;
    for (const auto& [k, m] : n) { out += m * std::log(lr_three(a, b, c, k[0], k[1], k[2])); }
    return out;
  }
  static auto lr_log_one(const Lr_mat& q, const std::map<std::array<int,2>,size_t>& n, double len) -> long double {
    auto a = b15ctmc::transition(q, len);
    auto out = 0.L;
    for (const auto& [k, m] : n) { out += m * std::log(lr_one(a, k[0], k[1])); }
    return out;
  }

  // Spectral form of a reversible rate matrix, P(t) = sum_k exp(e_k t) u_k v_k.  Used only for proposal weights.
  struct Lr_spectral {
    std::array<double,4> e{};
    std::array<std::array<std::array<double,4>,4>,4> uv{};  // uv[k][i][j]
    explicit Lr_spectral(const Lr_mat& q) {
      auto pi = std::array<double,4>{1., 0., 0., 0.};
      for (auto j = 1; j < 4; ++j) { pi[j] = q[0][j] / q[j][0]; }
      auto sum = pi[0] + pi[1] + pi[2] + pi[3];
      for (auto& v : pi) { v /= sum; }
      auto a = std::array<std::array<double,4>,4>{};
      for (auto i = 0; i < 4; ++i) {
        for (auto j = 0; j < 4; ++j) { a[i][j] = std::sqrt(pi[i] / pi[j]) * q[i][j]; }
      }
      for (auto i = 0; i < 4; ++i) {
        for (auto j = i + 1; j < 4; ++j) { a[i][j] = a[j][i] = 0.5 * (a[i][j] + a[j][i]); }
      }
      auto vec = std::array<std::array<double,4>,4>{};
      for (auto i = 0; i < 4; ++i) { vec[i][i] = 1.; }
      for (auto sweep = 0; sweep < 100; ++sweep) {
        auto off = 0.;
        for (auto i = 0; i < 4; ++i) { for (auto j = i + 1; j < 4; ++j) { off += a[i][j] * a[i][j]; } }
        if (off < 1e-30) { break; }
        for (auto p = 0; p < 4; ++p) {
          for (auto r = p + 1; r < 4; ++r) {
            if (std::abs(a[p][r]) < 1e-300) { continue; }
            auto theta = 0.5 * std::atan2(2 * a[p][r], a[r][r] - a[p][p]);
            auto c = std::cos(theta), sn = std::sin(theta);
            for (auto k = 0; k < 4; ++k) {
              auto akp = a[k][p], akr = a[k][r];
              a[k][p] = c * akp - sn * akr;
              a[k][r] = sn * akp + c * akr;
            }
            for (auto k = 0; k < 4; ++k) {
              auto apk = a[p][k], ark = a[r][k];
              a[p][k] = c * apk - sn * ark;
              a[r][k] = sn * apk + c * ark;
            }
            for (auto k = 0; k < 4; ++k) {
              auto vkp = vec[k][p], vkr = vec[k][r];
              vec[k][p] = c * vkp - sn * vkr;
              vec[k][r] = sn * vkp + c * vkr;
            }
          }
        }
      }
      for (auto k = 0; k < 4; ++k) {
        e[k] = a[k][k];
        for (auto i = 0; i < 4; ++i) {
          for (auto j = 0; j < 4; ++j) { uv[k][i][j] = std::sqrt(pi[j] / pi[i]) * vec[i][k] * vec[j][k]; }
        }
      }
    }
    auto operator()(double t) const -> Lr_mat {
      auto out = Lr_mat{};
      for (auto k = 0; k < 4; ++k) {
        auto x = std::exp(e[k] * t);
        for (auto i = 0; i < 4; ++i) { for (auto j = 0; j < 4; ++j) { out[i][j] += x * uv[k][i][j]; } }
      }
      for (auto& row : out) { for (auto& v : row) { v = std::max(v, 1e-300); } }
      return out;
    }
  };

  struct Lr_bins {
    std::vector<double> cut;
    std::vector<long double> logw;
    long double log_norm = 0;
    auto log_density(double t) const -> long double {
      auto k = std::upper_bound(cut.begin(), cut.end(), t) - cut.begin() - 1;
      require(k >= 0 && k < std::ssize(logw), "LR age outside proposal support");
      return logw[k] - log_norm;
    }
  };
  static auto lr_bins(const Lr_spectral& q, const ::b15::Sky& sky, const std::map<std::array<int,3>,size_t>& n,
                      double t_top, double t_bottom, double t_x, int bins, long double offset) -> Lr_bins {
    auto out = Lr_bins{};
    auto hi = std::min(t_bottom, t_x);
    require(t_top < hi, "LR empty age interval");
    for (auto k = 0; k <= bins; ++k) { out.cut.push_back(k == bins ? hi : t_top + (hi - t_top) * k / bins); }
    auto best = -std::numeric_limits<long double>::infinity();
    for (auto k = 0; k < bins; ++k) {
      auto mid = 0.5 * (out.cut[k] + out.cut[k+1]);
      auto a = q(mid - t_top), b = q(t_bottom - mid), c = q(t_x - mid);
      auto v = sky.prior(-mid) - offset;
      for (const auto& [key, m] : n) { v += m * std::log(lr_three(a, b, c, key[0], key[1], key[2])); }
      out.logw.push_back(v);
      best = std::max(best, v);
    }
    auto sum = 0.L;
    for (auto k = 0; k < bins; ++k) { sum += std::exp(out.logw[k] - best) * (out.cut[k+1] - out.cut[k]); }
    out.log_norm = best + std::log(sum);
    return out;
  }

  // H(X, v) for every node v of the tree without X's subtree: the number of columns where both are observed and
  // differ.  P is skipped (S hangs from G); -1 marks nodes outside the pruned tree.
  static auto lr_distances(const Phylo_tree& t, online::Columns& w, int X, int P, const online::Row& x)
      -> std::vector<int> {
    auto h = std::vector<int>(std::ssize(t), -1);
    auto cur = w.ref;
    auto differs = [&](int l) { return x[l] != 4 && cur[l] != 4 && cur[l] != x[l]; };
    auto cnt = 0;
    for (auto l = 0; l < w.size(); ++l) { cnt += differs(l); }
    auto visit = [&](auto&& self, int v) -> void {
      const auto& n = t.at(v);
      auto undo = std::vector<std::pair<int,std::uint8_t>>{};
      auto set = [&](int l, std::uint8_t b) {
        if (cur[l] == b) { return; }
        cnt -= differs(l);
        undo.emplace_back(l, cur[l]);
        cur[l] = b;
        cnt += differs(l);
      };
      for (auto [lo, hi] : n.missations.intervals) { for (auto l = lo; l < hi; ++l) { set(l, 4); } }
      for (const auto& m : n.mutations) { set(w.rank(m.site), static_cast<std::uint8_t>(index_of(m.to))); }
      if (v != P) { h[v] = cnt; }
      for (auto c : n.children) { if (c != X) { self(self, c); } }
      for (auto it = undo.rbegin(); it != undo.rend(); ++it) {
        cnt -= differs(it->first);
        cur[it->first] = it->second;
        cnt += differs(it->first);
      }
    };
    visit(visit, t.root);
    return h;
  }

  struct Lr_frame {
    online::Columns w;
    std::map<Lr_key,::b15::Sites> groups;
    ::b15::Sky sky;
    Lr_mat q{};
    Lr_frame(const Phylo_tree& t, online::Tail sizes) : w{t, sizes} {}
  };

  static auto lr_groups(Lr_frame& f, online::Tail sizes, const std::array<int,5>& nodes) -> void {
    auto rows = std::array<const online::Row*,5>{};
    for (auto k = 0; k < 5; ++k) { rows[k] = &f.w.seq(nodes[k]); }
    auto flat = std::vector<std::vector<size_t>>(3125);
    for (auto l = 0; l < f.w.size(); ++l) {
      auto i = 0;
      for (auto k = 0; k < 5; ++k) { i = 5 * i + (*rows[k])[l]; }
      flat[i].push_back(f.w.label(l) + 1);
    }
    for (auto i = 0; i < 3125; ++i) {
      if (flat[i].empty()) { continue; }
      auto key = Lr_key{};
      for (auto k = 4, v = i; k >= 0; --k, v /= 5) { key[k] = v % 5; }
      f.groups[key].explicit_ids = std::move(flat[i]);
    }
    auto start = online::V;
    for (auto c = 0; c < 4; ++c) {
      auto& g = f.groups[Lr_key{c,c,c,c,c}];
      g.start = start + 1;
      g.count = sizes[c];
      for (auto l : f.w.excluded[c]) { g.holes.push_back(l - start - g.holes.size()); }
      start += sizes[c];
    }
    auto coverage = size_t{};
    for (const auto& [k, g] : f.groups) { coverage += g.n(); }
    require(coverage == static_cast<size_t>(f.w.tree.num_sites()), "LR column coverage");
  }

  static auto lr_is_anc_or_eq(const Phylo_tree& t, int a, int b) -> bool {
    for (auto v = b; v != k_no_node; v = t.at(v).parent) { if (v == a) { return true; } }
    return false;
  }

  // Draw the conditional paths of s' and write the candidate tree.
  static auto lr_write(const Run& r, Lr_frame& f, int X, int P, int G, int S, int G2, int S2, double tau,
                       ::b15::RNG& rng) -> Phylo_tree {
    auto t = r.tree_;
    const auto& q = f.q;
    auto t_g = t.at(G).t, t_s = t.at(S).t, t_x = t.at(X).t, t_g2 = t.at(G2).t, t_s2 = t.at(S2).t;
    auto a = b15ctmc::transition(q, tau - t_g2);
    auto b = b15ctmc::transition(q, t_s2 - tau);
    auto c = b15ctmc::transition(q, t_x - tau);
    // paths[edge][column label] with times relative to the edge start; edges: 0 G->S, 1 G2->P, 2 P->S2, 3 P->X
    auto paths = std::array<std::map<size_t,b15ctmc::Path>,4>{};
    auto p_state = std::vector<std::int8_t>(online::V + 1, -1);  // original columns' states at P (4 = absent)
    for (const auto& [key, site] : f.groups) {
      auto [g, s, x, g2, s2] = key;
      if (site.n() == 0) { continue; }
      auto need_all = s != 4;  // merged branch G->S
      // Junction state options.
      auto options = std::vector<std::pair<long double,int>>{};
      if (s2 == 4 && x == 4) {
        options.emplace_back(1.L, 4);
      } else {
        for (auto j = 0; j < 4; ++j) {
          options.emplace_back(static_cast<long double>(a[g2][j]) * (s2 == 4 ? 1.L : b[j][s2]) *
                               (x == 4 ? 1.L : c[j][x]), j);
        }
        std::ranges::sort(options);
      }
      auto total = 0.L;
      for (auto& o : options) { total += o.first; }
      // Assign junction states: every option but the most likely gets an explicit random subset.
      auto pool = ::b15::Pool{site.n(), {}};
      auto rem = total;
      auto subsets = std::vector<std::pair<int,std::vector<size_t>>>{};
      auto main_state = options.back().second;
      for (auto i = 0; i + 1 < std::ssize(options); ++i) {
        auto [w, j] = options[i];
        auto n = w > 0 ? std::binomial_distribution<size_t>(pool.left, static_cast<double>(w / rem))(rng) : 0;
        rem -= w;
        auto cols = std::vector<size_t>{};
        for (size_t h = 0; h < n; ++h) { cols.push_back(site.at(pool.pop(rng))); }
        subsets.emplace_back(j, std::move(cols));
      }
      // Remaining columns keep the most likely junction state; they stay implicit for the large tail groups.
      auto main_n = pool.left;
      auto main_at = [&](size_t i) { return site.at(pool.at(i)); };
      auto draw = [&](int edge, double len, int from, int to, size_t n, auto&& label) {
        if (n == 0) { return; }
        auto s = b15ctmc::sample(q, len, from, to, n, rng);
        for (auto& [i, path] : s) { require(paths[edge].emplace(label(i), std::move(path)).second, "LR duplicate path"); }
      };
      for (const auto& [j, cols] : subsets) {
        auto lab = [&](size_t i) { return cols[i]; };
        if (j != 4) {
          draw(1, tau - t_g2, g2, j, cols.size(), lab);
          if (s2 != 4) { draw(2, t_s2 - tau, j, s2, cols.size(), lab); }
          if (x != 4) { draw(3, t_x - tau, j, x, cols.size(), lab); }
        }
        for (auto col : cols) { if (col <= static_cast<size_t>(online::V)) { p_state[col] = static_cast<std::int8_t>(j); } }
      }
      if (main_state != 4) {
        draw(1, tau - t_g2, g2, main_state, main_n, main_at);
        if (s2 != 4) { draw(2, t_s2 - tau, main_state, s2, main_n, main_at); }
        if (x != 4) { draw(3, t_x - tau, main_state, x, main_n, main_at); }
      }
      for (auto col : site.explicit_ids) {
        if (col <= static_cast<size_t>(online::V) && p_state[col] < 0) { p_state[col] = static_cast<std::int8_t>(main_state); }
      }
      if (need_all) {
        auto lab = [&](size_t i) { return site.at(i); };
        draw(0, t_s - t_g, g, s, site.n(), lab);
      }
    }

    // Topology.
    auto replace_child = [&](int parent, int from, int to) {
      auto& ch = t.at(parent).children;
      auto it = std::ranges::find(ch, from);
      require(it != ch.end(), "LR child slot");
      *it = to;
    };
    replace_child(G, P, S);
    t.at(S).parent = G;
    replace_child(G2, S2, P);
    t.at(P).parent = G2;
    replace_child(P, S, S2);
    t.at(S2).parent = P;
    t.at(P).t = tau;

    // Rows of the parents of the rewritten edges, for continuity and missing data.
    const auto& row_g = f.w.seq(G);
    const auto& row_g2 = f.w.seq(G2);
    const auto& row_s = f.w.seq(S);
    const auto& row_s2 = f.w.seq(S2);
    const auto& row_x = f.w.seq(X);
    auto row_p = online::Row(online::V);
    for (auto l = 0; l < online::V; ++l) {
      auto v = p_state[static_cast<size_t>(l) + 1];
      require(v >= 0, "LR junction state");
      row_p[l] = static_cast<std::uint8_t>(v);
    }
    auto edge_nodes = std::array<int,4>{S, P, S2, X};
    auto parent_rows = std::array<const online::Row*,4>{&row_g, &row_g2, &row_p, &row_p};
    auto child_rows = std::array<const online::Row*,4>{&row_s, &row_p, &row_s2, &row_x};
    for (auto e = 0; e < 4; ++e) {
      auto& v = t.at(edge_nodes[e]);
      const auto& up = *parent_rows[e];
      const auto& down = *child_rows[e];
      v.mutations.clear();
      v.missations.from_states.clear();
      v.missations.intervals.clear();
      for (auto l = 0; l < online::V;) {
        if (down[l] == 4 && up[l] != 4) {
          auto lo = l;
          while (l < online::V && down[l] == 4 && up[l] != 4) {
            if (up[l] != f.w.ref[l]) { v.missations.from_states.emplace(l, real_seq_letter_from_index(up[l])); }
            ++l;
          }
          v.missations.intervals.insert({lo, l});
        } else {
          require(down[l] == 4 || up[l] != 4, "LR present child below absent parent");
          ++l;
        }
      }
      auto start = t.at(v.parent).t;
      for (const auto& [col, path] : paths[e]) {
        auto site = static_cast<int>(col - 1);
        auto last = start;
        for (auto m : path) {
          auto time = start + m.time;
          require(time > last && time < v.t, "LR rounded jump time");
          v.mutations.push_back({real_seq_letter_from_index(m.from), site, real_seq_letter_from_index(m.to), time});
          last = time;
        }
      }
      sort_mutations(v.mutations);
    }
    assert_phylo_tree_integrity(t, true);
    return t;
  }


  static auto lr_weights(const Phylo_tree& t, double lambda, double a) -> std::pair<std::vector<double>,double> {
    auto w = std::vector<double>(std::ssize(t), 0.0);
    auto sum = 0.0;
    for (auto v : index_order_traversal(t)) {
      if (v == t.root || t.at(v).parent == t.root) { continue; }
      auto mu = lambda * (t.at(v).t - t.at_parent_of(v).t);
      auto k = static_cast<double>(std::ssize(t.at(v).mutations));
      auto dev = 2.0 * ((k > 0 ? k * std::log(k / mu) : 0.0) - (k - mu));
      w[v] = 1.0 + a * std::max(0.0, dev);
      sum += w[v];
    }
    return {std::move(w), sum};
  }

  struct Lr_branch {
    Lr_bins bins;
    std::map<std::array<int,3>,size_t> n3;
    long double z1 = 0;
  };

  // Independent recomputation of log q for choosing X, the branch above `target` and the age `tau` from `state`.
  static auto lr_log_q(Run& state, online::Tail sizes, const Lr_config& cfg, int X, int target, double tau)
      -> long double {
    const auto& t = state.tree_;
    auto w = online::Columns{t, sizes};
    auto q = online::generator(state.evo_);
    auto spectral = Lr_spectral{q};
    auto lambda = 0.0;
    for (auto l = 0; l < w.size(); ++l) { lambda -= q[w.ref[l]][w.ref[l]]; }
    for (auto c = 0; c < 4; ++c) { lambda -= w.ordinary(c) * q[c][c]; }
    auto [wx, wsum] = lr_weights(t, lambda, cfg.tension);
    auto P = t.at(X).parent;
    auto G = t.at(P).parent;
    auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
    const auto& x = w.seq(X);
    auto t_x = t.at(X).t;
    auto h = lr_distances(t, w, X, P, x);
    auto top = [&](int v) { auto p = t.at(v).parent; return p == P ? G : p; };
    auto ranking = std::vector<std::pair<double,int>>{};
    for (auto v = 0; v < std::ssize(h); ++v) {
      if (h[v] < 0 || v == t.root || t.at(top(v)).t >= t_x) { continue; }
      auto up = top(v);
      ranking.emplace_back(std::min(cfg.cost * h[up] + lambda * (t_x - t.at(up).t),
                                    cfg.cost * h[v] + lambda * std::max(0.0, t_x - t.at(v).t)), v);
    }
    std::ranges::sort(ranking);
    auto list = std::vector<int>{};
    for (const auto& [c, v] : ranking) {
      if (v == S) { continue; }
      list.push_back(v);
      if (std::ssize(list) == cfg.shortlist) { break; }
    }
    if (std::ranges::find(list, target) == list.end()) { return -std::numeric_limits<long double>::infinity(); }
    auto sk = ::b15::Sky{};
    sk.knots = sky(state).x();
    sk.gamma = sky(state).gamma();
    for (auto v : index_order_traversal(t)) { if (v != P && not t.at(v).is_tip()) { sk.events.push_back(-t.at(v).t); } }
    sk.prepare();
    auto mass = std::map<int,Lr_bins>{};
    for (auto v : list) {
      auto up = top(v);
      const auto& ru = w.seq(up);
      const auto& rv = w.seq(v);
      auto n3 = std::map<std::array<int,3>,size_t>{};
      auto n1 = std::map<std::array<int,2>,size_t>{};
      auto feasible = true;
      for (auto l = 0; l < w.size(); ++l) {
        feasible = feasible && (ru[l] != 4 || x[l] == 4);
        ++n3[{ru[l], rv[l], x[l]}];
        ++n1[{ru[l], rv[l]}];
      }
      for (auto c = 0; c < 4; ++c) { n3[{c, c, c}] += w.ordinary(c); n1[{c, c}] += w.ordinary(c); }
      if (!feasible) { auto b = Lr_bins{}; b.log_norm = -std::numeric_limits<long double>::infinity(); mass[v] = b; continue; }
      mass[v] = lr_bins(spectral, sk, n3, t.at(up).t, t.at(v).t, t_x, cfg.bins, lr_log_one(q, n1, t.at(v).t - t.at(up).t));
    }
    auto best = -std::numeric_limits<long double>::infinity();
    for (const auto& [v, b] : mass) { best = std::max(best, b.log_norm); }
    auto sum = 0.L;
    for (const auto& [v, b] : mass) { sum += std::exp(b.log_norm - best); }
    const auto& b = mass.at(target);
    return std::log(wx[X] / wsum) + b.log_density(tau) + b.log_norm - (best + std::log(sum));
  }

  static auto lr_move(Run& r, online::Tail sizes, const Lr_config& cfg, ::b15::RNG& rng, bool checking) -> Lr_draw {
    auto tick = online::Timer::now();
    auto d = Lr_draw{};
    const auto& t = r.tree_;
    auto f = Lr_frame{t, sizes};
    f.q = online::generator(r.evo_);
    auto spectral = Lr_spectral{f.q};
    auto lambda = 0.0;
    for (auto l = 0; l < f.w.size(); ++l) { lambda -= f.q[f.w.ref[l]][f.w.ref[l]]; }
    for (auto c = 0; c < 4; ++c) { lambda -= f.w.ordinary(c) * f.q[c][c]; }

    // 1. X.
    auto [wx, wsum] = lr_weights(t, lambda, cfg.tension);
    auto X = -1;
    {
      auto u = ::b15::u01(rng) * wsum;
      for (auto v = 0; v < std::ssize(wx); ++v) {
        if (wx[v] <= 0) { continue; }
        X = v;
        u -= wx[v];
        if (u <= 0) { break; }
      }
    }
    auto forced = false;
    if (const char* name = std::getenv("ESS_LR_FORCE_X")) {
      // Diagnostics only: a state-independent choice of X.
      for (auto v = 0; v < std::ssize(wx); ++v) { if (wx[v] > 0 && t.at(v).name == name) { X = v; forced = true; } }
    }
    auto P = t.at(X).parent;
    auto G = t.at(P).parent;
    auto S = t.at(P).children[0] == X ? t.at(P).children[1] : t.at(P).children[0];
    d.x = X;
    d.s_old = S;
    const auto& x = f.w.seq(X);
    auto t_x = t.at(X).t;
    d.stage[0] = online::elapsed(tick);
    auto h = lr_distances(t, f.w, X, P, x);
    d.stage[1] = online::elapsed(tick);
    auto top = [&](int v) { auto p = t.at(v).parent; return p == P ? G : p; };

    // 2. Shortlists by cheap score.
    auto ranking = std::vector<std::pair<double,int>>{};
    for (auto v = 0; v < std::ssize(h); ++v) {
      if (h[v] < 0 || v == t.root || t.at(top(v)).t >= t_x) { continue; }
      auto up = top(v);
      auto near_top = cfg.cost * h[up] + lambda * (t_x - t.at(up).t);
      auto near_bottom = cfg.cost * h[v] + lambda * std::max(0.0, t_x - t.at(v).t);
      ranking.emplace_back(std::min(near_top, near_bottom), v);
    }
    std::ranges::sort(ranking);
    auto shortlist = [&](int excluded) {
      auto out = std::vector<int>{};
      for (const auto& [c, v] : ranking) {
        if (v == excluded) { continue; }
        out.push_back(v);
        if (std::ssize(out) == cfg.shortlist) { break; }
      }
      return out;
    };
    auto k_fwd = shortlist(S);
    if (k_fwd.empty()) { d.stop = 1; d.seconds = online::elapsed(tick); return d; }

    // Coalescent skeleton without P.
    const auto& sk = sky(r);
    f.sky.knots = sk.x();
    f.sky.gamma = sk.gamma();
    for (auto v : index_order_traversal(t)) {
      if (v != P && not t.at(v).is_tip()) { f.sky.events.push_back(-t.at(v).t); }
    }
    f.sky.prepare();

    auto info = std::map<int,Lr_branch>{};
    auto branch = [&](int v) -> const Lr_branch& {
      if (auto it = info.find(v); it != info.end()) { return it->second; }
      auto b = Lr_branch{};
      auto up = top(v);
      const auto& ru = f.w.seq(up);
      const auto& rv = f.w.seq(v);
      auto n1 = std::map<std::array<int,2>,size_t>{};
      auto feasible = true;
      auto flat = std::array<size_t,125>{};
      for (auto l = 0; l < f.w.size(); ++l) {
        feasible = feasible && (ru[l] != 4 || x[l] == 4);
        ++flat[25 * ru[l] + 5 * rv[l] + x[l]];
      }
      for (auto i = 0; i < 125; ++i) {
        if (!flat[i]) { continue; }
        b.n3[{i / 25, (i / 5) % 5, i % 5}] += flat[i];
        n1[{i / 25, (i / 5) % 5}] += flat[i];
      }
      if (!feasible) {
        // X cannot join here without changing which nodes are missing: zero proposal mass.
        b.bins.log_norm = -std::numeric_limits<long double>::infinity();
        return info.emplace(v, std::move(b)).first->second;
      }
      for (auto c = 0; c < 4; ++c) {
        b.n3[{c, c, c}] += f.w.ordinary(c);
        n1[{c, c}] += f.w.ordinary(c);
      }
      b.z1 = lr_log_one(f.q, n1, t.at(v).t - t.at(up).t);
      b.bins = lr_bins(spectral, f.sky, b.n3, t.at(up).t, t.at(v).t, t_x, cfg.bins, b.z1);
      return info.emplace(v, std::move(b)).first->second;
    };
    auto lse = [&](const std::vector<int>& set) {
      auto best = -std::numeric_limits<long double>::infinity();
      for (auto v : set) { best = std::max(best, branch(v).bins.log_norm); }
      auto sum = 0.L;
      if (!std::isfinite(best)) { return best; }
      for (auto v : set) { sum += std::exp(branch(v).bins.log_norm - best); }
      return best + std::log(sum);
    };
    auto lse_fwd = lse(k_fwd);
    if (!std::isfinite(lse_fwd)) { d.stop = 1; d.seconds = online::elapsed(tick); return d; }
    auto S2 = -1;
    {
      auto u = static_cast<long double>(::b15::u01(rng));
      for (auto v : k_fwd) {
        if (!std::isfinite(branch(v).bins.log_norm)) { continue; }
        S2 = v;
        u -= std::exp(branch(v).bins.log_norm - lse_fwd);
        if (u <= 0) { break; }
      }
    }
    auto G2 = top(S2);
    require(G2 != P && S2 != P && S2 != X && S2 != S, "LR target");
    d.s_new = S2;
    d.e_old = h[S];
    d.e_new = h[S2];
    auto k_rev = shortlist(S2);
    if (std::ranges::find(k_rev, S) == k_rev.end()) { d.stop = 5; d.seconds = online::elapsed(tick); return d; }
    auto lse_rev = lse(k_rev);
    if (!std::isfinite(branch(S).bins.log_norm)) { d.stop = 2; d.seconds = online::elapsed(tick); return d; }

    // 3. Missing-data pattern of every node other than the junction must be unchanged.
    {
      auto O = t.at(G).children[0] == P ? t.at(G).children[1] : t.at(G).children[0];
      auto check_g = !lr_is_anc_or_eq(t, G, G2);
      auto check_g2 = !lr_is_anc_or_eq(t, G2, G);
      const auto& rs = f.w.seq(S);
      const auto& ro = f.w.seq(O);
      const auto& rg2 = f.w.seq(G2);
      for (auto l = 0; l < online::V; ++l) {
        if (x[l] == 4) { continue; }
        if ((check_g && rs[l] == 4 && ro[l] == 4) || (check_g2 && rg2[l] == 4)) {
          d.stop = 2;
          d.seconds = online::elapsed(tick);
          return d;
        }
      }
    }

    // 4. New age and the ratio terms that do not depend on the paths.
    const auto& b_new = branch(S2);
    const auto& b_old = branch(S);
    auto bin_mass = std::vector<double>{};
    for (auto i = 0; i < cfg.bins; ++i) {
      bin_mass.push_back(static_cast<double>(std::exp(b_new.bins.logw[i] - b_new.bins.log_norm)) *
                         (b_new.bins.cut[i+1] - b_new.bins.cut[i]));
    }
    auto k = std::discrete_distribution<int>(bin_mass.begin(), bin_mass.end())(rng);
    auto tau = b_new.bins.cut[k] + (b_new.bins.cut[k+1] - b_new.bins.cut[k]) * ::b15::u01(rng);
    auto t_g2 = t.at(G2).t, t_s2 = t.at(S2).t, t_g = t.at(G).t, t_s = t.at(S).t, t_p = t.at(P).t;
    if (!(tau > t_g2 && tau < std::min(t_s2, t_x))) { d.stop = 4; d.seconds = online::elapsed(tick); return d; }
    d.t_old = t_p;
    d.t_new = tau;
    d.dz = (lr_log_three(f.q, b_new.n3, t_g2, t_s2, t_x, tau) + b_old.z1)
         - (lr_log_three(f.q, b_old.n3, t_g, t_s, t_x, t_p) + b_new.z1);
    d.dprior = f.sky.full(-tau) - f.sky.full(-t_p);
    d.dq = (b_old.bins.log_density(t_p) + b_old.bins.log_norm - lse_rev)
         - (b_new.bins.log_density(tau) + b_new.bins.log_norm - lse_fwd);

    // 5. Paths, calibration targets and the path-dependent choice of X.
    d.stage[2] = online::elapsed(tick);
    lr_groups(f, sizes, {G, S, X, G2, S2});
    auto candidate = lr_write(r, f, X, P, G, S, G2, S2, tau, rng);
    auto anchors = std::vector<int>{};
    try {
      anchors = bind_calibrations_ignoring_times(r.calibrations_, candidate);
    } catch (const std::exception&) {
      anchors.clear();
    }
    auto same = anchors == r.calibration_nodes_;
    for (auto a : anchors) { same = same && a != P; }
    if (!same) { d.stop = 3; d.seconds = online::elapsed(tick); return d; }
    auto selection = 0.L;
    if (!forced) {
      auto [wy, wysum] = lr_weights(candidate, lambda, cfg.tension);
      require(wy[X] > 0, "LR reverse choice of X");
      selection = std::log(wy[X] / wysum) - std::log(wx[X] / wsum);
    }
    d.dq += selection;
    d.log_r = d.dz + d.dprior + d.dq;
    d.stage[3] = online::elapsed(tick);
    auto taken = std::log(::b15::u01(rng)) < std::min(0.L, d.log_r);
    if (checking) {
      auto next = stage15(r, candidate, anchors, 0);
      auto native = next->log_posterior() - r.log_posterior();
      auto raw = [&](const Phylo_tree& tree, online::Columns& w, const std::array<int,4>& kids) {
        auto out = 0.L;
        for (auto kid : kids) {
          auto par = tree.at(kid).parent;
          auto len = tree.at(kid).t - tree.at(par).t;
          const auto& up = w.seq(par);
          const auto& down = w.seq(kid);
          auto by_state = std::array<size_t,4>{};
          for (auto l = 0; l < w.size(); ++l) { if (down[l] != 4) { ++by_state[up[l]]; } }
          for (auto c = 0; c < 4; ++c) { by_state[c] += w.ordinary(c); }
          for (auto c = 0; c < 4; ++c) { out += by_state[c] * f.q[c][c] * len; }
          auto last = std::map<int,double>{};
          auto cur = std::map<int,int>{};
          for (const auto& m : tree.at(kid).mutations) {
            auto prev = last.contains(m.site) ? last[m.site] : tree.at(par).t;
            auto a = index_of(m.from), b = index_of(m.to);
            if (!cur.contains(m.site)) { out -= f.q[a][a] * len; }
            out += f.q[a][a] * (m.t - prev) + std::log(static_cast<long double>(f.q[a][b]));
            last[m.site] = m.t;
            cur[m.site] = b;
          }
          for (const auto& [site, b] : cur) { out += f.q[b][b] * (tree.at(kid).t - last[site]); }
        }
        return out;
      };
      auto w_new = online::Columns(candidate, sizes);
      auto analytic = (raw(candidate, w_new, {S, P, S2, X}) - raw(t, f.w, {P, S, X, S2})) + d.dprior;
      d.check_error = static_cast<double>(native - analytic);
      if (!forced) {
        auto rev = lr_log_q(*next, sizes, cfg, X, S, t_p);
        auto fwd = lr_log_q(r, sizes, cfg, X, S2, tau);
        d.check_q = static_cast<double>((rev - fwd) - d.dq);
      }
    }
    if (taken) {
      auto next = stage15(r, std::move(candidate), anchors, 0);
      r = std::move(*next);
    }
    d.taken = taken;
    d.seconds = online::elapsed(tick);
    return d;
  }
