#include "spr_trace.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "subrun.h"

namespace delphy {

auto Spr_trace::plan_snapshots(const std::string& file, const std::string& trace_dir) -> void {
  auto input = std::ifstream{file};
  if (not input) { throw std::invalid_argument("Cannot open SPR snapshot plan"); }
  for (auto line = std::string{}; std::getline(input, line); ) {
    auto fields = std::istringstream{line};
    auto step = int64_t{};
    auto tip = std::string{}, extra = std::string{};
    if (fields >> step >> tip && tip == "*" && step > 0 && not (fields >> extra)
        && not snapshots_.contains(step) && pending_snapshots_.insert(step).second) {
      continue;
    }
    if (tip == "*" || step <= 0 || (fields >> extra) || not tips_.contains(tip)
        || not snapshots_.emplace(step, tip).second) {
      throw std::invalid_argument("Expected unique positive step and one known tip per line");
    }
  }
  if (snapshots_.empty() && pending_snapshots_.empty()) { throw std::invalid_argument("Empty SPR snapshot plan"); }
  snapshot_dir_ = trace_dir + "/snapshots";
  if (not std::filesystem::create_directory(snapshot_dir_)) {
    throw std::invalid_argument("Expected a fresh SPR snapshot directory");
  }
  rates_.exceptions(std::ios::badbit | std::ios::failbit);
  rates_.open(snapshot_dir_ + "/rates.tsv");
  rates_ << std::setprecision(17) << "step\tlambda_x\tf\tlength\n";
}

auto Spr_trace::snapshot(const Subrun& part, Node_index x) const -> void {
  auto it = snapshots_.find(step_);
  auto any_tip = it == snapshots_.end() && not pending_snapshots_.empty() && *pending_snapshots_.begin() <= step_;
  if (it == snapshots_.end() && not any_tip) { return; }
  if (any_tip) {
    while (not pending_snapshots_.empty() && *pending_snapshots_.begin() <= step_) {
      pending_snapshots_.erase(pending_snapshots_.begin());
    }
  }
  const auto& tree = part.tree_;
  const auto& evo = *part.evo_;
  const auto& coal = *part.coalescent_prior_part_;
  const auto* sky = dynamic_cast<const Skygrid_pop_model*>(coal.pop_model_.get());
  if ((not any_tip && tree.at(x).name != it->second) || not part.derived_quantities_valid_ || not part.includes_run_root_
      || not part.topology_moves_enabled_ || not sky) {
    throw std::runtime_error("SPR snapshot requires the planned tip, free topology, root part and Skygrid");
  }
  auto out = std::ofstream{};
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(snapshot_dir_ + "/" + std::to_string(step_) + ".state");
  auto list = [&](const auto& v) {
    out << ' ' << std::ssize(v);
    for (auto value : v) { out << ' ' << value; }
    out << '\n';
  };
  out << std::setprecision(17) << "SPR1 " << step_ << ' ' << x << ' ' << tree.root << ' ' << std::ssize(tree)
      << ' ' << tree.num_sites() << ' ' << part.t_max_tip_ << ' ' << part.local_move_mix_.spr1_wide_max_muts
      << ' ' << part.log_G_ << ' ' << part.log_augmented_coalescent_prior_ << ' ' << part.log_calibration_prior_
      << ' ' << state_ << ' ' << part.incremental_calibration_targets_ << '\n';
  out << "model " << evo.num_partitions() << '\n';
  for (const auto& m : evo.partition_evo_model) {
    out << "Q " << m.mu;
    for (auto a : k_all_real_seq_letters) { out << ' ' << m.pi_a[a]; }
    for (auto a : k_all_real_seq_letters) {
      for (auto b : k_all_real_seq_letters) { out << ' ' << m.q_ab[a][b]; }
    }
    out << '\n';
  }
  // A run jointly encodes the reference state, partition and relative rate.
  for (auto l = 0; l < tree.num_sites(); ) {
    auto r = l + 1;
    while (r < tree.num_sites() && tree.ref_sequence[l] == tree.ref_sequence[r]
           && evo.partition_for_site[l] == evo.partition_for_site[r] && evo.nu_l[l] == evo.nu_l[r]) {
      ++r;
    }
    out << "R " << r << ' ' << index_of(tree.ref_sequence[l]) << ' ' << evo.partition_for_site[l]
        << ' ' << evo.nu_l[l] << '\n';
    l = r;
  }
  out << "sky " << static_cast<int>(sky->type());
  list(sky->x());
  out << "gamma";
  list(sky->gamma());
  out << "grid " << coal.t_ref_ << ' ' << coal.t_step_ << ' ' << coal.cell_growth_ << ' ' << coal.includes_tree_root_ << '\n';
  out << "k"; list(coal.k_bar_p_);
  out << "kp"; list(coal.k_twiddle_bar_p_);
  out << "kt"; list(coal.k_twiddle_bar_);
  out << "pop"; list(coal.popsize_bar_);
  out << "active"; list(coal.num_active_parts_);
  out << "leaves"; list(part.leaf_sample_counts_);
  out << "constraint " << part.threshold_constraint_.has_value() << '\n';
  if (part.threshold_constraint_) {
    const auto& c = *part.threshold_constraint_;
    out << "cuts " << c.min_cut_tips << ' ' << c.max_cut_tips;
    list(c.tip_weights);
  }
  out << "calibrations " << std::ssize(part.calibrations_) << '\n';
  for (const auto& c : part.calibrations_) {
    const auto& p = c.prior;
    out << "cal " << c.node << ' ' << c.reference_t << ' ' << c.all_tips << ' ' << c.require_monophyly
        << ' ' << static_cast<int>(p.distribution) << ' ' << p.mean << ' ' << p.stddev << ' ' << p.median
        << ' ' << p.sigma << ' ' << p.youngest_age << ' ' << p.oldest_age;
    list(c.tips);
    out << "weights"; list(c.tip_weights);
  }
  for (auto v : index_order_traversal(tree)) {
    const auto& n = tree.at(v);
    out << "N " << v << ' ' << n.parent << ' ' << (n.is_tip() ? -1 : n.left_child())
        << ' ' << (n.is_tip() ? -1 : n.right_child()) << ' ' << n.t << ' ' << n.t_min << ' ' << n.t_max
        << ' ' << part.lambda_i_[v] << ' ' << part.num_sites_missing_at_every_node_[v]
        << ' ' << std::ssize(n.mutations) << ' ' << std::ssize(n.missations.intervals)
        << ' ' << std::ssize(n.missations.from_states) << ' ' << std::quoted(n.name) << '\n';
    for (const auto& m : n.mutations) {
      out << "M " << index_of(m.from) << ' ' << m.site << ' ' << index_of(m.to) << ' ' << m.t << '\n';
    }
    for (auto [l, r] : n.missations.intervals) { out << "I " << l << ' ' << r << '\n'; }
    for (auto [l, a] : n.missations.from_states) { out << "F " << l << ' ' << index_of(a) << '\n'; }
  }
  out << "end\n";
  out.close();
}

}  // namespace delphy
