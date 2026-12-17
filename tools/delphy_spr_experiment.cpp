#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/random/distributions.h"
#include "absl/random/internal/generate_real.h"

#include "exact_coalescent.h"
#include "phylo_tree_calc.h"
#include "spr_move.h"
#include "spr_study.h"
#include "subrun.h"

namespace delphy {
namespace {

auto require(bool ok, const char* message) -> void {
  if (not ok) { throw std::runtime_error(message); }
}

auto tag(std::istream& in, const std::string& expected) -> void {
  auto s = std::string{};
  in >> s;
  if (s != expected) { throw std::runtime_error("Expected " + expected + ", got " + s); }
}

auto number(std::istream& in) -> double {
  auto s = std::string{};
  in >> s;
  return std::stod(s);
}

template<typename T>
auto read_vector(std::istream& in, std::vector<T>& v) -> void {
  auto n = 0;
  in >> n;
  require(n >= 0 && n < 100000000, "Invalid vector length");
  v.resize(n);
  for (auto& x : v) { in >> x; }
}

struct Snapshot {
  Phylo_tree tree;
  std::shared_ptr<const Global_evo_model> evo;
  std::shared_ptr<const Skygrid_pop_model> sky;
  int64_t step;
  int x, limit, mask;
  double t_max, log_g, log_coal, log_cal, tref, dt, growth;
  bool incremental, root_part;
  std::vector<double> k, kp, kt, pop, lambda;
  std::vector<int> active, leaves, missing;
  std::optional<Threshold_partition_constraint> cuts;
  std::vector<Local_calibration> calibrations;
  std::shared_ptr<const std::vector<double>> cum;
  Partition_vector<Seq_vector<int>> counts;

  explicit Snapshot(const std::string& path) {
    auto in = std::ifstream{path};
    in.exceptions(std::ios::badbit | std::ios::failbit);
    tag(in, "SPR1");
    auto n = 0, root = 0, length = 0, parts = 0;
    in >> step >> x >> root >> n >> length >> t_max >> limit >> log_g >> log_coal >> log_cal >> mask >> incremental;
    require(step > 0 && x >= 0 && x < n && root >= 0 && root < n && length > 0 && limit > 0, "Invalid header");
    tree = Phylo_tree{n};
    tree.root = root;
    tag(in, "model");
    in >> parts;
    require(parts > 0, "No model");
    auto models = std::vector<Site_evo_model>(parts);
    for (auto& m : models) {
      tag(in, "Q");
      in >> m.mu;
      for (auto a : k_all_real_seq_letters) { in >> m.pi_a[a]; }
      for (auto a : k_all_real_seq_letters) {
        for (auto b : k_all_real_seq_letters) { in >> m.q_ab[a][b]; }
      }
    }
    auto partitions = Site_vector<Partition_index>(length);
    auto rates = Site_vector<double>(length);
    tree.ref_sequence.resize(length);
    for (auto l = 0; l < length; ) {
      tag(in, "R");
      auto r = 0, a = 0, id = 0;
      auto rate = 0.0;
      in >> r >> a >> id >> rate;
      require(l < r && r <= length && id >= 0 && id < parts && rate > 0, "Invalid reference run");
      std::fill(tree.ref_sequence.begin()+l, tree.ref_sequence.begin()+r, real_seq_letter_from_index(a));
      std::fill(partitions.begin()+l, partitions.begin()+r, id);
      std::fill(rates.begin()+l, rates.begin()+r, rate);
      l = r;
    }
    evo = std::make_shared<Global_evo_model>(std::move(partitions), std::move(rates), std::move(models));
    tag(in, "sky");
    auto type = 0;
    in >> type;
    require(type == 1 || type == 2, "Unknown Skygrid type");
    auto knots = std::vector<double>{}, gamma = std::vector<double>{};
    read_vector(in, knots);
    tag(in, "gamma");
    read_vector(in, gamma);
    sky = std::make_shared<Skygrid_pop_model>(knots, gamma, static_cast<Skygrid_pop_model::Type>(type));
    tag(in, "grid");
    in >> tref >> dt >> growth >> root_part;
    tag(in, "k"); read_vector(in, k);
    tag(in, "kp"); read_vector(in, kp);
    tag(in, "kt"); read_vector(in, kt);
    tag(in, "pop"); read_vector(in, pop);
    tag(in, "active"); read_vector(in, active);
    tag(in, "leaves"); read_vector(in, leaves);
    tag(in, "constraint");
    auto has_cuts = false;
    in >> has_cuts;
    if (has_cuts) {
      auto& c = cuts.emplace();
      tag(in, "cuts");
      in >> c.min_cut_tips >> c.max_cut_tips;
      read_vector(in, c.tip_weights);
    }
    tag(in, "calibrations");
    auto nc = 0;
    in >> nc;
    require(nc >= 0 && nc <= n, "Invalid calibration count");
    calibrations.resize(nc);
    for (auto& c : calibrations) {
      tag(in, "cal");
      auto& p = c.prior;
      auto dist = 0;
      in >> c.node >> c.reference_t >> c.all_tips >> c.require_monophyly
         >> dist >> p.mean >> p.stddev >> p.median >> p.sigma;
      p.youngest_age = number(in);
      p.oldest_age = number(in);
      p.distribution = static_cast<Calibration_distribution>(dist);
      read_vector(in, c.tips);
      tag(in, "weights"); read_vector(in, c.tip_weights);
    }
    lambda.resize(n);
    missing.resize(n);
    for (auto i = 0; i < n; ++i) {
      tag(in, "N");
      auto id = 0, a = 0, b = 0, nm = 0, ni = 0, nf = 0;
      auto& v = tree.at(i);
      in >> id >> v.parent >> a >> b >> v.t;
      v.t_min = static_cast<float>(number(in));
      v.t_max = static_cast<float>(number(in));
      in >> lambda[i] >> missing[i] >> nm >> ni >> nf >> std::quoted(v.name);
      require(i == id && nm >= 0 && ni >= 0 && nf >= 0, "Invalid node");
      v.children = {a, b};
      for (auto j = 0; j < nm; ++j) {
        tag(in, "M");
        auto from = 0, site = 0, to = 0;
        in >> from >> site >> to;
        v.mutations.push_back({real_seq_letter_from_index(from), site, real_seq_letter_from_index(to), number(in)});
      }
      // SPR1 stores the number of covered sites, not the number of intervals.
      for (auto remaining = ni; remaining > 0; ) {
        tag(in, "I");
        auto l = 0, r = 0;
        in >> l >> r;
        require(l >= 0 && r > l && r <= length && r-l <= remaining, "Invalid missing range");
        remaining -= r-l;
        v.missations.intervals.insert({l, r});
      }
      require(v.missations.intervals.num_sites() == ni, "Overlapping missing ranges");
      for (auto j = 0; j < nf; ++j) {
        tag(in, "F");
        auto l = 0, base = 0;
        in >> l >> base;
        v.missations.from_states.emplace(l, real_seq_letter_from_index(base));
      }
    }
    tag(in, "end");
    require(root_part && tree.at(x).is_tip() && missing[x] < length, "Unsupported focal tip or tree part");
    auto init_gen = std::mt19937{0};
    auto init = Subrun{init_gen, tree, true, evo};
    cum = std::make_shared<std::vector<double>>(init.calc_cur_ref_cum_Q_l());
    counts = init.calc_cur_state_frequencies_of_ref_sequence_per_partition();
    assert_phylo_tree_integrity(tree, true);
  }
};

constexpr auto minus_inf = -std::numeric_limits<double>::infinity();
struct Mass {
  double peak = minus_inf;
  double total = 0.0;
  double fp = 0.0;
  int regions = 0, underflows = 0;
  auto log_p(const Spr_study& study) const -> double {
    return peak + std::log(total) - std::log(study.sum_W_over_Wmax);
  }
};

auto mass(const Spr_study& study, int edge) -> Mass {
  auto m = Mass{};
  for (const auto& r : study.candidate_regions) {
    if (r.branch == edge) {
      ++m.regions;
      m.peak = std::max(m.peak, r.log_W_over_Wmax);
      m.fp += r.W_over_Wmax;
      if (r.W_over_Wmax == 0.0 && std::isfinite(r.log_W_over_Wmax)) { ++m.underflows; }
    }
  }
  if (std::isfinite(m.peak)) {
    for (const auto& r : study.candidate_regions) {
      if (r.branch == edge) { m.total += std::exp(r.log_W_over_Wmax - m.peak); }
    }
  }
  m.fp /= study.sum_W_over_Wmax;
  return m;
}

auto draw_region(const Spr_study& study, int edge, const Mass& m, std::mt19937& rng) -> int {
  auto u = absl::Uniform<double>(rng, 0.0, m.total);
  auto last = -1;
  for (auto i = 0; i < std::ssize(study.candidate_regions); ++i) {
    const auto& r = study.candidate_regions[i];
    if (r.branch != edge) { continue; }
    auto w = std::exp(r.log_W_over_Wmax - m.peak);
    if (w > 0) {
      last = i;
      if (u < w) { return i; }
      u -= w;
    }
  }
  return last;
}

// Probe the existing ordered scan at fixed 64-bit inputs. No chain RNG is involved.
struct Fixed_word {
  using result_type = uint64_t;
  uint64_t bits;
  static constexpr auto min() -> uint64_t { return 0; }
  static constexpr auto max() -> uint64_t { return std::numeric_limits<uint64_t>::max(); }
  auto operator()() -> uint64_t { return bits; }
};

auto check_word_support(const Spr_study& study, int edge, std::ostream& out) -> void {
  const auto& a = study.candidate_regions;
  const auto n = static_cast<int>(a.size());
  require(a.front().branch != edge && study.sum_W_over_Wmax >= 1.0, "Unexpected scan fallback");
  // The index before the fallback to zero is nondecreasing in the input word.
  auto index = [&](uint64_t bits) {
    auto r = absl::random_internal::GenerateRealFromBits<double>(bits) * study.sum_W_over_Wmax;
    require(r < study.sum_W_over_Wmax, "Uniform upper boundary");
    for (auto i = 0; i < n; ++i) {
      if (a[i].W_over_Wmax >= r) { return i; }
      r -= a[i].W_over_Wmax;
    }
    return n;
  };
  auto check = [&](uint64_t bits) {
    auto fixed = Fixed_word{bits};
    auto i = index(bits);
    require(study.pick_nexus_region(fixed) == (i == n ? 0 : i), "Native scan boundary mismatch");
    return i;
  };
  auto last = [&](int before) {
    uint64_t lo = 0, hi = Fixed_word::max();
    while (lo < hi) {
      auto mid = hi - (hi-lo)/2;
      if (index(mid) < before) { lo = mid; }
      else { hi = mid-1; }
    }
    require(check(lo) < before && (lo == Fixed_word::max() || check(lo+1) >= before), "Non-monotone scan");
    return lo;
  };
  auto groups = 0;
  uint64_t support = 0;
  for (auto i = 0; i < n; ) {
    if (a[i].branch != edge) { ++i; continue; }
    auto left = i;
    while (i < n && a[i].branch == edge) { ++i; }
    support += last(i) - last(left);
    ++groups;
  }
  auto f = mass(study, edge);
  out << f.log_p(study) << '\t' << f.fp << '\t' << f.underflows << '\t' << groups << '\t'
      << support << '\t' << std::ldexp(static_cast<double>(support), -64) << '\n';
}

}  // namespace

struct Spr_experiment {
  static auto run(const Snapshot& s, int seed, int rep, int dest, std::ostream& out) -> void {
    auto scope = Local_arena_scope{};
    auto seq = std::seed_seq{uint32_t{0x42340001}, static_cast<uint32_t>(seed), static_cast<uint32_t>(s.step),
                             static_cast<uint32_t>(s.step >> 32), static_cast<uint32_t>(rep)};
    auto gen = std::mt19937{seq};
    auto part = Subrun{gen, s.tree, true, s.evo};
    auto& tree = part.tree_;
    auto coal = Very_scalable_coalescent_prior_part{
        s.sky, tree, gen, s.root_part, s.tref, s.dt, s.k, s.kp, s.kt, s.pop, s.active, s.growth};
    part.set_coalescent_prior_part(&coal);
    part.set_t_max_tip(s.t_max);
    part.set_ref_site_tables(s.cum, s.counts);
    part.set_calibrations(s.calibrations, s.leaves);
    part.set_incremental_calibration_targets(s.incremental);
    part.set_threshold_partition_constraint(s.cuts);
    part.validate_derived_quantities();
    auto initial_g = part.log_G_;
    auto initial_coal = part.log_augmented_coalescent_prior_;
    auto initial_cal = part.log_calibration_prior_;
    auto initial_nodes = std::vector<Node_index>{};
    require(part.find_calibration_targets(initial_nodes) && initial_nodes == part.save_calibration_nodes(),
            "Wrong initial calibration targets");
    auto max_lambda_error = 0.0;
    for (auto i : index_order_traversal(tree)) {
      max_lambda_error = std::max(max_lambda_error, std::abs(part.lambda_i_[i] - s.lambda[i]));
    }
    require(max_lambda_error < 1e-12 && s.missing == part.num_sites_missing_at_every_node_, "Stale site cache");
    require(std::abs(initial_g - s.log_g) < 1e-3 && std::abs(initial_coal - s.log_coal) < 1e-5
            && std::abs(initial_cal - s.log_cal) < 1e-8, "Stale posterior cache");
    part.lambda_i_ = s.lambda;
    part.log_calibration_prior_ = s.log_cal;
    auto x = s.x;
    auto p = tree.at(x).parent;
    auto sibling = tree.at(p).sibling_of(x);
    auto old_t = tree.at(p).t;
    auto t_x = tree.at(x).t;
    require(x != dest && sibling != dest && tree.at(dest).is_tip() && tree.at(sibling).is_tip()
            && p != tree.root && tree.at(dest).parent != k_no_node, "Expected distinct non-root terminal edges");
    auto& lambda = part.lambda_i_;
    auto& missing = part.num_sites_missing_at_every_node_;
    auto mu = lambda[tree.root] / (tree.num_sites() - missing[tree.root]);
    auto spr = Spr_move{tree, mu, true, *s.evo, lambda, *s.cum, missing};
    auto old = spr.analyze_graft(x);
    spr.peel_graft(old);
    auto miss = reconstruct_missing_sites_at(tree, x);
    auto study = [&](int edge, const Spr_graft& graft) {
      auto builder = Spr_study_builder{tree, x, t_x, miss};
      builder.max_muts_from_start = s.limit;
      builder.seed_fill_from(edge, 0, spr.summarize_closed_mutations(graft), true);
      return Spr_study{std::move(builder), lambda[x], 0.8, t_x, s.t_max};
    };
    auto forward = study(sibling, old);
    auto f = mass(forward, dest);
    require(f.total > 0.0, "No forward support");
    if (rep == -1) {
      out << seed << '\t' << s.step << '\t';
      check_word_support(forward, dest, out);
      return;
    }
    auto index = draw_region(forward, dest, f, gen);
    const auto& region = forward.candidate_regions.at(index);
    auto t = forward.pick_time_in_region(index, gen);
    auto qf = forward.log_alpha_in_region(index, t);
    auto lo = tree.at_parent_of(dest).t;
    require(t > lo && t < tree.at(dest).t && t < t_x, "Zero-length conditional draw");
    spr.move(x, dest, t);
    auto candidate = spr.propose_new_graft(x, gen);
    old.log_alpha_mut = spr.log_reverse_mutation_density(old, candidate);
    auto backward = study(dest, candidate);
    auto r = mass(backward, sibling);
    auto back_index = backward.find_region(sibling, old_t);
    require(back_index >= 0 && r.total > 0.0, "No reverse support");
    const auto& old_region = backward.candidate_regions[back_index];
    auto qr = backward.log_alpha_in_region(back_index, old_t);
    require(spr.count_min_mutations(candidate) == region.min_muts
            && spr.count_min_mutations(old) == old_region.min_muts, "Incorrect graft mismatch count");
    part.refresh_calibration_counts_after_regraft(p, sibling);
    auto dcal = part.calc_rebound_log_calibration_prior() - s.log_cal;
    auto dc = coal.calc_delta_partial_log_prior_after_displace_coalescence(old_t, t);
    part.refresh_clade_tips_after_regraft(p, sibling);
    auto allowed = part.threshold_partition_holds_after_regraft(p, sibling);
    auto nodes = std::vector<Node_index>{};
    auto mono = part.find_calibration_targets(nodes);
    auto status = not allowed ? "partition" : not mono ? "monophyly" :
        not std::isfinite(dcal) ? "age" : "feasible";
    auto native = (candidate.delta_log_G - candidate.log_alpha_mut)
        - (old.delta_log_G - old.log_alpha_mut) + qr - qf + dc + dcal;
    if (not allowed) { native = minus_inf; }
    auto pair = native + f.log_p(forward) - r.log_p(backward);
    auto conditional_density = [](const Candidate_region& a, const Mass& m) {
      return a.log_W_over_Wmax - m.peak - std::log(m.total) - std::log(a.t_max - a.t_min);
    };
    auto direct_pair = (candidate.delta_log_G - old.delta_log_G) + dc + dcal
        + (old.log_alpha_mut - candidate.log_alpha_mut) + conditional_density(old_region, r)
        - conditional_density(region, f);
    require(not std::isnan(native) && not std::isnan(pair), "Undefined acceptance ratio");
    require(not allowed || direct_pair == pair || std::abs(direct_pair - pair) < 1e-8, "Conditional MH sign");
    // Complete the independent trial even when it would be rejected, for a full-density check.
    spr.apply_graft(candidate);
    coal.coalescence_displaced(old_t, t);
    auto dg = part.calc_cur_log_G(part.calc_cur_lambda_i(*s.cum), s.counts) - initial_g;
    auto dc_full = coal.calc_partial_log_prior() - initial_coal;
    auto full_cal = mono ? 0.0 : minus_inf;
    if (mono) {
      for (auto i = 0; i < std::ssize(nodes); ++i) {
        full_cal += s.calibrations[i].log_density_at(tree.at(nodes[i]).t);
      }
    }
    auto cal_full = full_cal - initial_cal;
    require(cal_full == dcal || std::abs(cal_full - dcal) < 1e-8, "Rebound calibration differs");
    auto exact = Exact_coalescent_events{coalescent_event_times_of(tree)}.calc_log_prior(*s.sky);
    auto old_exact = Exact_coalescent_events{coalescent_event_times_of(s.tree)}.calc_log_prior(*s.sky);
    auto dg_error = dg - (candidate.delta_log_G - old.delta_log_G);
    require(std::abs(dg_error) < 1e-4 && std::abs(dc_full - dc) < 1e-6, "Full vs incremental disagreement");
    auto draw = absl::Uniform<double>(gen, 0.0, 1.0);
    auto la = std::min(0.0, native), lb = std::min(0.0, pair);
    out << seed << '\t' << s.step << '\t' << rep << '\t' << tree.at(x).name << '\t' << tree.at(sibling).name
        << '\t' << tree.at(dest).name << '\t' << old_t << '\t' << t << '\t' << lo << '\t' << forward.lambda_X
        << '\t' << std::ssize(forward.candidate_regions) << '\t' << f.regions << '\t' << f.underflows
        << '\t' << f.fp << '\t' << f.log_p(forward) << '\t' << std::ssize(backward.candidate_regions)
        << '\t' << r.regions << '\t' << r.underflows << '\t' << r.fp << '\t' << r.log_p(backward)
        << '\t' << index << '\t' << region.mut_idx << '\t' << region.t_min << '\t' << region.t_max
        << '\t' << region.min_muts << '\t' << old_region.min_muts
        << '\t' << spr.count_closed_mutations(candidate) << '\t' << spr.count_closed_mutations(old)
        << '\t' << qf << '\t' << qr << '\t' << candidate.log_alpha_mut << '\t' << old.log_alpha_mut
        << '\t' << candidate.delta_log_G << '\t' << old.delta_log_G << '\t' << dc << '\t' << dcal
        << '\t' << status << '\t' << native << '\t' << pair << '\t' << direct_pair << '\t' << la << '\t' << lb
        << '\t' << (draw < std::exp(la)) << '\t' << (draw < std::exp(lb))
        << '\t' << initial_g-s.log_g << '\t' << initial_coal-s.log_coal << '\t' << initial_cal-s.log_cal
        << '\t' << max_lambda_error << '\t' << dg_error << '\t' << dc_full-dc << '\t' << cal_full
        << '\t' << exact << '\t' << old_exact << '\t' << s.mask << "\tNA\n";
  }
};

auto experiment(int argc, char** argv) -> int {
  require(argc == 7, "Expected: state seed focal_tip source_tip target_tip repetitions");
  auto scope = Local_arena_scope{};
  auto s = Snapshot{argv[1]};
  auto support = std::string{argv[6]} == "--support";
  auto seed = std::stoi(argv[2]), reps = support ? 1 : std::stoi(argv[6]);
  require(seed >= 0 && reps > 0 && s.tree.at(s.x).name == argv[3], "Wrong seed, repetitions or focal tip");
  auto sibling = s.tree.at_parent_of(s.x).sibling_of(s.x);
  require(s.tree.at(sibling).name == argv[4], "Wrong source");
  auto dest = k_no_node;
  for (auto i : index_order_traversal(s.tree)) {
    if (s.tree.at(i).is_tip() && s.tree.at(i).name == argv[5]) {
      require(dest == k_no_node, "Repeated destination");
      dest = i;
    }
  }
  require(dest != k_no_node, "Missing destination");
  if (support) {
    std::cout << std::setprecision(17);
    Spr_experiment::run(s, seed, -1, dest, std::cout);
    return 0;
  }
  std::cout << std::setprecision(17)
            << "seed\tstep\trep\tx\tsource\ttarget\told_t\tt\tlo\tlambda_x\tf_regions\tf_count\tf_underflow"
            << "\tpf\tlog_pf\tr_regions\tr_count\tr_underflow\tpr\tlog_pr\tregion\tindex\tt_min\tt_max"
            << "\tmin_new\tmin_old\tclosed_new\tclosed_old\tqf\tqr\thf\thr\tg_new\tg_old\tcoal\tcal\tstatus"
            << "\tL_W\tL_pair\tdirect_pair\tlog_native\tlog_pair\tu_native\tu_pair\tinitial_g_error"
            << "\tinitial_coal_error\tinitial_cal_error\tlambda_error\tdg_error\tdc_error\tdcal_full"
            << "\texact_new\texact_old\tmask\tbatch_kept\n";
  for (auto rep = 0; rep < reps; ++rep) { Spr_experiment::run(s, seed, rep, dest, std::cout); }
  return 0;
}
}  // namespace delphy

int main(int argc, char** argv) {
  try {
    return delphy::experiment(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
