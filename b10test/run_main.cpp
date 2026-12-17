#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "run.h"
#include "snapshot.inc"

namespace delphy {
namespace {
struct Proposal {
  int rep;
  double old_hist, new_hist, partner, time, logu, condensed;
  int accepted;
  double dg_ind, dc_ind, dg_native, dc_native;
  int new_tail;
};
struct Record {
  int count;
  double g, exact, cell, cal, other;
  double g_err, local_err, cell_err, exact_err, cal_err, aug_err, tw_err, rate_err;
};

auto close(double a, double b, double tol, const char* name) -> double {
  auto err = std::abs(a - b);
  if (not (err < tol)) {
    std::cerr << std::setprecision(17) << name << " got " << a << " reference " << b << " error " << err << '\n';
    throw std::runtime_error(name);
  }
  return err;
}
auto same_tree(const Phylo_tree& a, const Phylo_tree& b) -> bool {
  if (a.root != b.root || a.size() != b.size() || a.ref_sequence != b.ref_sequence) { return false; }
  for (auto i : index_order_traversal(a)) {
    const auto& x = a.at(i);
    const auto& y = b.at(i);
    if (x.t != y.t || x.t_min != y.t_min || x.t_max != y.t_max || x.name != y.name ||
        x.parent != y.parent || x.children != y.children || x.mutations != y.mutations ||
        x.missations.intervals != y.missations.intervals || x.missations.from_states != y.missations.from_states) {
      return false;
    }
  }
  return true;
}
auto apply(Phylo_tree& tree, const b10::Patch& z) -> void {
  require(tree.at(z.x).parent == z.p && tree.at(z.a).parent == z.p && tree.root != z.p, "patch source");
  b10::apply_detached(tree, z, [](int i) { return real_seq_letter_from_index(i); });
  require(tree.at(z.b).parent == z.p && tree.at(z.x).parent == z.p, "patch destination");
  for (const auto& [i, node] : z.nodes) {
    if (i == tree.root) { continue; }
    auto last = tree.at_parent_of(i).t;
    for (const auto& e : node.mutations) {
      require(e.t >= last && e.t > tree.at_parent_of(i).t && e.t < node.t, "physical event time");
      last = e.t;
    }
  }
  assert_phylo_tree_integrity(tree, true);
}
auto calibration_set(const Snapshot& s) -> Calibration_set {
  auto result = Calibration_set{};
  for (const auto& c : s.calibrations) {
    auto& a = result.calibrations.emplace_back();
    a.name = "group" + std::to_string(c.node);
    a.reference_t = c.reference_t;
    a.prior = c.prior;
    a.require_monophyly = c.require_monophyly;
    a.all_tips = c.all_tips;
    for (auto v : c.tips) { a.taxa.push_back(s.tree.at(v).name); }
    std::ranges::sort(a.taxa);
  }
  require(result.size() == 2, "two calibration groups");
  return result;
}
auto subst(const Snapshot& s) -> Subst_model {
  const auto& e = s.evo->partition_evo_model.at(0);
  auto m = parse_subst_model("GTR+FO");
  m.mu = e.mu;
  m.pi_a = e.pi_a;
  auto i = 0;
  for (auto [a,b] : exchangeability_pairs()) { m.class_rate.at(i++) = e.q_ab[a][b] / e.pi_a[b]; }
  const auto ref = m.class_rate.at(k_reference_exchangeability);
  for (auto& v : m.class_rate) { v /= ref; }
  m.validate();
  auto actual = m.derive_site_evo_model();
  for (auto a : k_all_real_seq_letters) {
    for (auto b : k_all_real_seq_letters) { close(actual.q_ab[a][b],e.q_ab[a][b],1e-12,"GTR reconstruction"); }
  }
  return m;
}
}  // namespace

struct Gate {
  int force = -1, calls = 0;
  bool natural = false;
  double ratio = 0.;
  std::unique_ptr<Phylo_tree> proposed;
};
static Gate gate;

auto b10_batch_result(const Run& r, double ratio, bool natural) -> bool {
  if (gate.force < 0) { return natural; }
  ++gate.calls;
  gate.ratio = ratio;
  gate.natural = natural;
  gate.proposed = std::make_unique<Phylo_tree>(r.tree());
  return gate.force != 0;
}

struct Kernel_test_peer {

  static auto init(ctpl::thread_pool& pool, const Snapshot& s, unsigned seed) -> std::unique_ptr<Run> {
    auto p = std::make_unique<Run>(pool, std::mt19937{seed}, seed, s.tree, s.dt);
    auto& r = *p;
    require(s.dt == 20. * 365 && s.growth == 1 && s.t_max == 0, "B4 grid or sampling time");
    r.set_num_parts(1);
    r.set_threshold_partitioning(true);
    r.set_topology_moves_enabled(true);
    r.set_skip_fixed_tip_moves(true);
    r.set_incremental_calibration_targets(s.incremental);
    r.set_local_move_mix({.spr1_wide_fraction = .001});
    r.set_subst_model(subst(s));
    r.set_mu(s.evo->partition_evo_model.at(0).mu);
    require(r.mu() == s.evo->partition_evo_model.at(0).mu, "daily clock");
    r.set_alpha_move_enabled(false);
    r.set_mu_move_enabled(true);
    r.set_subst_frequencies_move_enabled(true);
    r.set_subst_exchangeability_move_enabled(true);
    r.set_mu_prior_alpha(1.);
    r.set_mu_prior_beta(365. / 8.333e-10);
    r.set_pop_model(s.sky);
    r.set_skygrid_tau_prior_alpha(.001);
    r.set_skygrid_tau_prior_beta(.001);
    r.set_skygrid_tau(1.);
    r.set_skygrid_tau_move_enabled(true);
    r.set_skygrid_low_gamma_barrier_loc(std::log(365. * 10.));
    r.set_coal_prior_fixed_t_step(s.dt);
    r.set_calibrations(calibration_set(s));
    r.set_exact_coalescent_correction(true);
    r.set_local_moves_per_global_move(20 * static_cast<int>(std::ssize(s.tree)));
    r.set_global_scale_move_window(.03);
    r.set_global_scale_moves_per_global_move(8);
    r.set_global_scale_batched(true);
    r.set_global_scale_refits_skygrid(true);
    r.set_global_scale_move_enabled(true);
    bind(r);
    return p;
  }
  static auto bind(Run& r) -> void {
    r.repartition();
    r.validate_derived_quantities();
    r.push_global_params_to_subruns();
    r.subruns_.front().validate_derived_quantities();
  }
  static auto install(Run& r, Phylo_tree tree) -> void {
    const auto same = tree.ref_sequence == r.tree_.ref_sequence && r.ref_cum_Q_l_is_current()
        && r.ref_site_stats_inputs_unchanged() && r.nu_version_ == r.evo_nu_l_version_;
    r.tree_ = std::move(tree);
    if (same) { r.invalidate_derived_quantities_same_reference(); }
    else { r.invalidate_derived_quantities(); }
    r.calibration_nodes_ = bind_calibrations_ignoring_times(r.calibrations_, r.tree_);
    bind(r);
  }
  static auto audit(Run& r, bool fresh = true) -> Record {
    r.validate_derived_quantities();
    auto& tree = r.tree_;
    const auto& evo = r.evo_;
    require(r.num_parts_ == 1 && r.subruns_.size() == 1 && r.topology_moves_enabled_ &&
            r.exact_coalescent_correction_ && evo.num_partitions() == 1, "Run mode");
    require(r.ref_cum_Q_l_is_current() && r.ref_site_stats_inputs_unchanged() &&
            r.evo_nu_l_version_ == r.nu_version_ && r.shared_evo_nu_l_version_ == r.evo_nu_l_version_ &&
            r.shared_evo_site_layout_version_ == r.site_layout_version_, "stale reference/model");
    auto& l = r.subruns_.front();
    l.validate_derived_quantities();
    require(&l.evo() == r.shared_evo_.get() && &l.coalescent_prior_part() == &r.coalescent_prior_parts_.front() &&
            &l.ref_cum_Q_l() == r.ref_cum_Q_l_.get() && l.tree().ref_sequence == tree.ref_sequence, "unbound subrun");
    require(r.calibration_nodes_ == bind_calibrations_ignoring_times(r.calibrations_, tree), "global calibration targets");
    auto targets = std::vector<int>{};
    require(l.find_calibration_targets(targets) && targets == l.save_calibration_nodes(), "local calibration targets");
    auto n = calc_num_muts(tree);
    const auto ab = calc_num_muts_ab(tree);
    require(n == r.num_muts() && n == calc_num_muts(l.tree()) && ab == r.num_muts_ab() &&
            ab == calc_num_muts_ab(l.tree()), "counts by type");
    const auto tw = calc_Ttwiddle_beta_a(tree,evo);
    auto tw_err = 0.;
    for (auto a : k_all_real_seq_letters) {
      tw_err = std::max(tw_err,close(tw.at(0)[a]/tree.num_sites(),r.Ttwiddle_beta_a().at(0)[a]/tree.num_sites(),
                                       1e-8,"residence per site"));
    }
    auto missing = calc_num_sites_missing_at_every_node(tree);
    auto cum = fresh ? calc_cum_Q_l_for_sequence(tree.ref_sequence,evo) : std::vector<double>{};
    if (fresh) { require(cum == *r.ref_cum_Q_l_, "cumulative rates"); }
    auto lambda = calc_lambda_i(tree,evo,fresh ? cum : *r.ref_cum_Q_l_);
    auto freq = calc_state_frequencies_per_partition_of(tree.ref_sequence,evo);
    require(freq == l.state_frequencies_of_ref_sequence_per_partition() &&
            freq == r.cur_ref_site_stats().state_frequencies && freq[0] == r.state_frequencies_of_ref_sequence(),
            "reference counts");
    auto rate_err = 0.;
    const auto& part = r.tree_partition_.parts().front();
    for (auto i : index_order_traversal(l.tree())) {
      auto k = part.at(i).orig_tree_index();
      require(l.tree().at(i).t == tree.at(k).t && l.num_sites_missing_at_every_node()[i] == missing[k], "age or missing");
      rate_err = std::max(rate_err,close(l.lambda_i()[i],lambda[k],1e-12,"node lambda"));
    }
    auto g = calc_log_root_prior(tree,evo,freq) + calc_log_G_below_root(tree,evo,lambda,freq);
    auto g_err = close(r.log_G(),g,1e-6,"global G");
    auto local_err = close(l.log_G(),g,1e-6,"local G");
    auto grid = Scalable_coalescent_prior{r.pop_model_,static_cast<int>(std::ssize(tree)),r.t_max_tip_,r.coalescent_prior_.t_step()};
    for (auto i : index_order_traversal(tree)) {
      if (tree.at(i).is_tip()) { grid.mark_as_tip(i); }
      else { grid.mark_as_coalescence(i); }
    }
    for (auto i : index_order_traversal(tree)) {
      if (tree.at(i).is_tip()) { grid.displace_tip(i,tree.at(i).t); }
      else { grid.displace_coalescence(i,tree.at(i).t); }
    }
    auto cell = grid.calc_log_prior();
    auto cell_err = close(cell,r.log_coalescent_prior_,1e-8,"grid prior");
    auto exact = Exact_coalescent_events{coalescent_event_times_of(tree)}.calc_log_prior(*r.pop_model_);
    auto exact_err = close(exact - cell,r.log_coal_exact_delta(),1e-8,"exact correction");
    close(exact,r.log_coalescent_prior(),1e-8,"exact prior");
    auto aug_err = close(l.log_augmented_coalescent_prior(),r.calc_cur_log_augmented_coalescent_prior(),1e-6,"local augmented");
    auto other = r.calc_cur_log_other_priors();
    close(other,r.log_other_priors(),1e-8,"other priors");
    auto cal = r.calc_cur_log_calibration_prior();
    auto cal_err = close(cal,r.log_calibration_prior_from_parts(),1e-8,"part calibration");
    close(cal,r.log_calibration_prior(),1e-8,"calibration");
    close(g+exact+cal+other,r.log_posterior(),1e-6,"full posterior");
    return {n,g,exact,cell,cal,other,g_err,local_err,cell_err,exact_err,cal_err,aug_err,tw_err,rate_err};
  }
  static auto tail_sites(const Phylo_tree& tree) -> std::set<int> {
    auto sites = std::set<int>{};
    for (auto i : index_order_traversal(tree)) {
      for (const auto& m : tree.at(i).mutations) {
        if (m.site>=66315) { sites.insert(m.site); }
      }
    }
    return sites;
  }
  static auto exceptional(const Phylo_tree& tree, const std::array<int,4>& counts) -> std::set<int> {
    auto sites = tail_sites(tree);
    auto site = 66315;
    for (auto i=0; i<4; ++i) {
      const auto b = real_seq_letter_from_index(i);
      for (auto j=0; j<counts[i]; ++j,++site) {
        if (tree.ref_sequence.at(site)!=b) { sites.insert(site); }
      }
    }
    require(site==tree.num_sites(),"constant tail length");
    return sites;
  }
  static auto check_new_tail(const Phylo_tree& tree, const std::set<int>& old, int expected) -> int {
    auto fresh = 0;
    for (auto k : tail_sites(tree)) {
      if (old.contains(k)) { continue; }
      ++fresh;
      auto returns = 0;
      for (auto i : index_order_traversal(tree)) {
        auto start = tree.ref_sequence[k], a = start;
        auto events = 0;
        for (const auto& m : tree.at(i).mutations) {
          if (m.site!=k) { continue; }
          require(m.from==a,"tail return start");
          a = m.to;
          ++events;
        }
        if (events) {
          require(events==2 && a==start,"tail return path");
          ++returns;
        }
      }
      require(returns==1,"tail return multiplicity");
    }
    require(fresh==expected,"new exceptional tail");
    return fresh;
  }
  static auto frozen(const Snapshot& s, std::istream& patches, std::istream& terms, int count,
                     const std::array<int,4>& counts, bool delayed) -> void {
    auto pool = ctpl::thread_pool{1};
    auto live = init(pool,s,901);
    auto staged = init(pool,s,901);
    auto old = audit(*live);
    close(old.cal,s.log_cal,1e-8,"snapshot calibration");
    auto* saved = live.get();
    const auto old_tail = exceptional(s.tree,counts);
    std::cout << "rep\told_count\tnew_count\tdelta_G\tdelta_C\tdelta_A\tdelta_other\tdelta_cell\tdelta_corr"
              << "\tlog_ratio\treverse\taccept\tkept_count\tg_err\tlocal_err\tcell_err\texact_err\tcal_err\taug_err"
              << "\ttw_err\trate_err\told_G\told_C\told_A\told_other\told_cell\tcache_hit\theader_G_diff\tMH_ind\tMH_native\told_tail\tnew_tail\tdelayed_build\n";
    for (auto i = 0; i < count; ++i) {
      auto scope = Local_arena_scope{};
      auto z = b10::read_patch(patches,static_cast<int>(std::ssize(s.tree)),s.tree.num_sites(),66315);
      auto h = read_terms(terms);
      require(z.rep == i && h.rep == i && z.before == old.count, "input key");
      auto tree = s.tree;
      apply(tree,z);
      check_new_tail(tree,old_tail,h.new_tail);
      rereference_to_root_sequence(tree);
      auto table = staged->ref_cum_Q_l_;
      install(*staged,std::move(tree));
      auto next = audit(*staged);
      auto dg = next.g-old.g, dc = next.exact-old.exact, da = next.cal-old.cal;
      auto dcell = next.cell-old.cell;
      auto corr = staged->log_coal_exact_delta()-live->log_coal_exact_delta();
      close(dcell+corr,dc,1e-8,"double counting");
      close(dg,z.dg,1e-6,"delta G");
      close(dc,z.dc,1e-8,"delta C");
      close(da,0.,1e-8,"delta A");
      close(next.other,old.other,1e-8,"delta other");
      require(z.after == next.count && live->calibration_nodes_ == staged->calibration_nodes_, "commit state");
      auto ell = b10::Terms{dg+h.old_hist-h.new_hist,dc,da,h.partner,h.time}.log_ratio();
      auto reverse = b10::Terms{old.g-next.g+h.new_hist-h.old_hist,old.exact-next.exact,
                                  old.cal-next.cal,-h.partner,-h.time}.log_ratio();
      close(ell+reverse,0.,1e-8,"reverse");
      close(ell,h.condensed,1e-6,"MH");
      auto ind = b10::Terms{h.dg_ind+h.old_hist-h.new_hist,h.dc_ind,da,h.partner,h.time}.log_ratio();
      auto native = b10::Terms{h.dg_native+h.old_hist-h.new_hist,h.dc_native,da,h.partner,h.time}.log_ratio();
      close(ind,h.condensed,1e-6,"independent MH");
      close(native,h.condensed,1e-6,"detached MH");
      auto accept = b10::accept(ind,h.logu);
      require(accept==b10::accept(native,h.logu) && accept==b10::accept(ell,h.logu) &&
              accept==b10::accept(h.condensed,h.logu),"joint decision");
      require(accept == h.accepted,"decision");
      const auto hit = table.get() == staged->ref_cum_Q_l_.get();
      if (accept) { live.swap(staged); }
      require(live->num_muts() == (accept ? z.after : z.before) && live->tree_.at(z.p).sibling_of(z.x)
              == (accept ? z.b : z.a),"retained state");
      auto built = 0;
      if (delayed) {
        auto lazy = init(pool,s,901);
        auto keep = b10::attempt(lazy,{h.condensed,0.,0.,0.,0.},h.logu,
            [&](const Run& start) {
              ++built;
              auto proposed = s.tree;
              apply(proposed,z);
              rereference_to_root_sequence(proposed);
              return make_candidate(pool,s,start,proposed);
            }, [&](const Run&,const Run& q) {
              require(q.num_muts()==z.after && q.ref_cum_Q_l_is_current(),"invalid delayed rebuild");
            });
        require(keep==accept && built==accept && same_tree(lazy->tree_,live->tree_) &&
                lazy->calibration_nodes_==live->calibration_nodes_, "delayed retained tree");
        auto lazy_score = audit(*lazy);
        require(lazy_score.count==live->num_muts(),"delayed nonroot count");
        close(lazy_score.g,live->log_G(),1e-6,"delayed G");
        close(lazy_score.cal,live->log_calibration_prior(),1e-8,"delayed calibration");
        close(lazy_score.exact,live->log_coalescent_prior(),1e-8,"delayed exact");
        close(lazy_score.cell,live->log_coalescent_prior_,1e-8,"delayed cell");
        close(lazy_score.other,live->log_other_priors(),1e-8,"delayed other");
      }
      if (h.new_tail) {
        require(accept && check_new_tail(live->tree_,old_tail,h.new_tail)==h.new_tail,
                "retained tail event lost");
        auto retained = exceptional(live->tree_,counts);
        for (auto k : tail_sites(live->tree_)) {
          require(retained.contains(k),"ordinary group reused a return column");
        }
      }
      std::cout << i << '\t' << old.count << '\t' << next.count << '\t' << dg << '\t' << dc << '\t' << da
                << '\t' << next.other-old.other << '\t' << dcell << '\t' << corr << '\t' << ell << '\t' << reverse
                << '\t' << accept << '\t' << live->num_muts() << '\t' << next.g_err << '\t' << next.local_err
                << '\t' << next.cell_err << '\t' << next.exact_err << '\t' << next.cal_err << '\t' << next.aug_err
                << '\t' << next.tw_err << '\t' << next.rate_err << '\t' << old.g << '\t' << old.exact
                << '\t' << old.cal << '\t' << old.other << '\t' << old.cell << '\t' << hit << '\t' << old.g-s.log_g
                << '\t' << ind << '\t' << native << '\t' << old_tail.size() << '\t' << h.new_tail
                << '\t' << (delayed ? built : -1) << std::endl;
      if (accept) { live.swap(staged); }
      require(live.get()==saved && live->num_muts()==old.count,"independent replicate");
    }
  }
  static auto read_terms(std::istream& in) -> Proposal {
    auto h = Proposal{};
    require(static_cast<bool>(in >> h.rep >> h.old_hist >> h.new_hist >> h.partner >> h.time >> h.logu >>
                              h.condensed >> h.accepted >> h.dg_ind >> h.dc_ind >> h.dg_native >> h.dc_native >> h.new_tail),"proposal terms");
    return h;
  }
#include "batch.inc"
};
}  // namespace delphy

int main(int argc, char** argv) try {
  using namespace delphy;
  auto scope = Local_arena_scope{};
  require(argc==6,"mode snapshot patch terms count");
  const auto s = Snapshot{argv[2]};
  auto patches = std::ifstream{argv[3]};
  auto terms = std::ifstream{argv[4]};
  std::cout << std::setprecision(17);
  auto counts = std::array<int,4>{};
  for (auto& n : counts) { require(static_cast<bool>(terms >> n) && n>=0,"tail mass"); }
  const auto delayed = std::string{argv[1]}=="delayed";
  if (std::string{argv[1]}=="frozen" || delayed) {
    Kernel_test_peer::frozen(s,patches,terms,std::stoi(argv[5]),counts,delayed);
  } else {
    const auto z = b10::read_patch(patches,static_cast<int>(std::ssize(s.tree)),s.tree.num_sites(),66315);
    Kernel_test_peer::more(s,z,Kernel_test_peer::read_terms(terms),argv[1]);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "B10 failure: " << e.what() << '\n';
  return 1;
}
