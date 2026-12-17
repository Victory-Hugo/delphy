#include "spr_trace.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "absl/log/check.h"

#include "phylo_tree_calc.h"

namespace delphy {
namespace {
auto subset(const Tip_mask& a, const Tip_mask& b) -> bool {
  for (auto i = 0; i < std::ssize(a); ++i) {
    if (a[i] & ~b[i]) { return false; }
  }
  return true;
}

auto remove_set(Tip_mask a, const Tip_mask& b) -> Tip_mask {
  for (auto i = 0; i < std::ssize(a); ++i) { a[i] &= ~b[i]; }
  return a;
}

auto combine(Tip_mask& dst, const Tip_mask& a, const Tip_mask& b) -> void {
  for (auto i = 0; i < std::ssize(dst); ++i) { dst[i] = a[i] | b[i]; }
}

auto open_table(const std::filesystem::path& file) -> std::ofstream {
  auto out = std::ofstream{};
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(file, std::ios::binary);
  out << std::setprecision(17);
  return out;
}
}  // namespace

auto predict_spr_clade(const Tip_mask& c, const Tip_mask& x, const Tip_mask& d,
                       bool before, bool in_backbone, bool rest_in_backbone) -> bool {
  if (subset(c, x)) { return before; }
  if (subset(x, c)) { return rest_in_backbone && subset(d, remove_set(c, x)); }
  for (auto i = 0; i < std::ssize(c); ++i) {
    if (c[i] & x[i]) { return false; }
  }
  return in_backbone && (d == c || not subset(d, c));
}

Spr_trace::Spr_trace(const Phylo_tree& tree, const std::string& file, const std::string& directory) {
  auto names = std::vector<std::string>{};
  for (auto i : index_order_traversal(tree)) {
    if (tree.at(i).is_tip()) { names.push_back(tree.at(i).name); }
  }
  std::ranges::sort(names);
  words_ = (std::ssize(names) + 63) / 64;
  for (auto i = 0; i < std::ssize(names); ++i) {
    if (names[i].empty() || not tips_.emplace(names[i], i).second) {
      throw std::invalid_argument("SPR trace needs unique, nonempty tip IDs");
    }
  }
  auto input = std::ifstream{file};
  auto label = std::string{};
  auto bit = 1;
  for (auto line = std::string{}; std::getline(input, line); ) {
    auto fields = std::istringstream{line};
    auto role = std::string{};
    auto stride = 0;
    if (not (fields >> label >> role >> stride) || stride < 0 ||
        (role != "edge" && role != "track" && role != "probe") ||
        std::ranges::any_of(targets_, [&](const auto& t) { return t.label == label; })) {
      throw std::invalid_argument("Expected unique label, edge/track/probe, nonnegative stride and tip IDs");
    }
    auto mask = Tip_mask(words_);
    auto count = 0;
    for (auto name = std::string{}; fields >> name; ) {
      if (not tips_.contains(name)) { throw std::invalid_argument("Unknown SPR trace tip " + name); }
      auto i = tips_.at(name);
      auto b = uint64_t{1} << (i % 64);
      if (mask[i/64] & b) { throw std::invalid_argument("Duplicate SPR trace tip " + name); }
      mask[i/64] |= b;
      ++count;
    }
    if (count == 0 || (role == "edge" && count != 1) ||
        std::ranges::any_of(targets_, [&](const auto& t) { return t.set == mask; })) {
      throw std::invalid_argument("Expected distinct nonempty SPR trace sets and singleton edges");
    }
    auto flag = 0;
    if (role == "track") {
      if (bit >= (1 << 30)) { throw std::invalid_argument("At most 30 tracked clades"); }
      flags_.emplace(mask, flag = bit);
      bit *= 2;
    }
    targets_.push_back({label, std::move(mask), flag, stride, 0, role == "edge"});
  }
  if (not input.eof() || flags_.empty()) { throw std::invalid_argument("Cannot read tracked clades from " + file); }
  auto dir = std::filesystem::path{directory};
  if (not std::filesystem::create_directory(dir)) { throw std::invalid_argument("Use a new SPR trace directory"); }
  auto basis = open_table(dir / "tips.tsv");
  for (auto i = 0; i < std::ssize(names); ++i) { basis << i << '\t' << names[i] << '\n'; }
  dictionary_ = open_table(dir / "sets.tsv");
  auto map = open_table(dir / "targets.tsv");
  map << "label\tid\tflag\tstride\tedge\n";
  for (auto j = 0; j < std::ssize(targets_); ++j) {
    const auto& t = targets_[j];
    auto key = id(t.set);
    probe_.push_back(j);
    map << t.label << '\t' << key << '\t' << t.flag << '\t' << t.stride << '\t' << t.edge << '\n';
  }
  batches_ = open_table(dir / "batches.tsv");
  batches_ << "start\tend\tbefore\tproposed\tfinal\tkept\tlog_ratio\n";
  study_ = open_table(dir / "search.tsv");
  study_ << "step\tx\tsibling\tbefore\twide\tactual\tns\tregions\ttotal_weight\tedge\tvisited\tvalid\tunderflow"
            "\tweight\tp\tlog_p\tmin_cross\tmax_cross\tmin_muts\tevents\tmasked\tlo\thi\troot\tmissing_x"
            "\tmissing_d\tjoint_min\tsite_min\tgap\tstatus\n";
  flips_ = open_table(dir / "alternatives.tsv");
  flips_ << "step\twide\tlabel\tbefore\tbranches\tregions\tweight\tp\n";
  backward_ = open_table(dir / "reverse.tsv");
  backward_ << "step\tregions\ttarget_regions\ttarget_p\tminimum\tlo\thi\n";
  intervals_ = open_table(dir / "intervals.tsv");
  intervals_ << "step\twide\tedge\tindex\tlo\thi\tcrossed\tmin_muts\tobserved\tlog_weight\tweight\n";
  static_assert(sizeof(Spr_record) == 128 && std::numeric_limits<double>::is_iec559);
  for (auto j = 0; j < 3; ++j) {
    proposals_[j] = open_table(dir / std::array{"spr.bin", "slide.bin", "root.bin"}[j]);
  }
}

auto Spr_trace::id(const Tip_mask& mask) -> int {
  auto [it, fresh] = ids_.try_emplace(mask, static_cast<int>(std::ssize(ids_)));
  if (fresh) {
    dictionary_ << it->second << '\t' << std::hex << std::setfill('0');
    for (auto i = words_; i > 0; --i) { dictionary_ << std::setw(16) << mask[i-1]; }
    dictionary_ << std::dec << '\n';
  }
  return it->second;
}

auto Spr_trace::node_id(int node) -> int {
  auto& key = cached_ids_[node];
  if (key < 0) { key = id(sets_[node]); }
  return key;
}

auto Spr_trace::rebuild(const Phylo_tree& t, std::vector<Tip_mask>& masks) const -> int {
  masks.resize(std::ssize(t));
  auto flags = 0;
  for (auto v : post_order_traversal(t)) {
    auto& mask = masks[v];
    mask.resize(words_);
    const auto& n = t.at(v);
    if (n.is_tip()) {
      std::ranges::fill(mask, 0);
      auto i = tips_.at(n.name);
      mask[i / 64] = uint64_t{1} << (i % 64);
    } else {
      combine(mask, masks[n.left_child()], masks[n.right_child()]);
    }
    auto it = flags_.find(mask);
    if (it != flags_.end()) { flags |= it->second; }
  }
  return flags;
}

auto Spr_trace::read_state(const Phylo_tree& t) const -> int {
  auto masks = std::vector<Tip_mask>{};
  return rebuild(t, masks);
}

auto Spr_trace::begin(const Phylo_tree& global, const Phylo_tree& part, int64_t step) -> void {
  step_ = from_ = step;
  before_ = read_state(global);
  state_ = rebuild(part, sets_);
  cached_ids_.assign(std::ssize(part), -1);
  CHECK_EQ(before_, state_);
}

auto Spr_trace::reassembled(const Phylo_tree& tree) -> void {
  proposed_ = read_state(tree);
  CHECK_EQ(proposed_, state_);
}

auto Spr_trace::finish(const Phylo_tree& tree, int64_t end, bool accepted, double ratio) -> void {
  auto final = read_state(tree);
  CHECK_EQ(step_, end);
  CHECK_EQ(final, accepted ? proposed_ : before_);
  batches_ << from_ << '\t' << end << '\t' << before_ << '\t' << proposed_ << '\t' << final << '\t'
           << accepted << '\t' << ratio << '\n';
  for (auto& f : proposals_) { f.flush(); }
  for (auto f : {&dictionary_, &batches_, &study_, &flips_, &backward_, &intervals_}) { f->flush(); }
}

auto Spr_trace::moved(const Phylo_tree& tree, Node_index p, Node_index old_s) -> void {
  // XOR cancels transient masks if the two paths intersect.
  auto toggle = [&](const auto& mask) {
    auto it = flags_.find(mask);
    if (it != flags_.end()) { state_ ^= it->second; }
  };
  for (auto start : {p, tree.at(old_s).parent}) {
    for (auto i = start; i != k_no_node; i = tree.at(i).parent) {
      auto& mask = sets_[i];
      toggle(mask);
      combine(mask, sets_[tree.at(i).left_child()], sets_[tree.at(i).right_child()]);
      toggle(mask);
      cached_ids_[i] = -1;
    }
  }
}

auto Spr_trace::start(const Phylo_tree& tree, Node_index x, Trace_move move) -> void {
  row_ = {};
  row_.step = step_;
  row_.x = node_id(x);
  row_.sibling = row_.destination = -1;
  row_.before = row_.proposed = state_;
  move_ = move;
  x_ = x;
  d_ = s_ = k_no_node;
  paired_ = false;
  if (x == tree.root) { return; }
  auto p = tree.at(x).parent;
  s_ = tree.at(p).sibling_of(x);
  row_.sibling = node_id(s_);
  row_.old_time = tree.at(p).t;
  if ((move == Trace_move::narrow || move == Trace_move::wide) && row_.x < std::ssize(probe_)) {
    auto& t = targets_[probe_[row_.x]];
    paired_ = t.stride > 0 && t.seen++ % t.stride == 0;
  }
}

auto Spr_trace::selected(const Phylo_tree& tree, Node_index d, double time, int regions) -> void {
  d_ = d;
  row_.destination = subset(sets_[x_], sets_[d]) ? id(remove_set(sets_[d], sets_[x_])) : node_id(d);
  row_.new_time = time;
  row_.forward_regions = regions;
  CHECK_NE(d, tree.at(x_).parent);
}

auto Spr_trace::reverse(const Spr_study& backward, Node_index old_s, int region) -> void {
  row_.reverse_regions = std::ssize(backward.candidate_regions);
  if (not paired_) { return; }
  auto weight = 0.0;
  auto n = 0;
  for (const auto& r : backward.candidate_regions) {
    if (r.branch == old_s) { ++n; weight += r.W_over_Wmax; }
  }
  const auto& r = backward.candidate_regions.at(region);
  backward_ << step_ << '\t' << row_.reverse_regions << '\t' << n << '\t' << weight / backward.sum_W_over_Wmax
            << '\t' << r.min_muts << '\t' << r.t_min << '\t' << r.t_max << '\n';
}

auto Spr_trace::stop(Trace_result result) -> void {
  row_.code = 100 * static_cast<int>(move_) + static_cast<int>(result);
  auto index = move_ == Trace_move::slide ? 1 : move_ == Trace_move::root_history ? 2 : 0;
  proposals_[index].write(reinterpret_cast<const char*>(&row_), sizeof(row_));
}

auto Spr_trace::decide(const Phylo_tree& tree, bool accept, bool partition, bool monophyly,
                       double forward, double reverse, double new_history, double old_history,
                       double new_g, double old_g, double coal, double calibration, double mh) -> void {
  if (d_ != s_) { moved(tree, tree.at(x_).parent, s_); }
  if (paired_) { CHECK_EQ(state_, predicted_.at(d_)); }
  row_.proposed = state_;
  row_.forward = forward;
  row_.reverse = reverse;
  row_.new_history = new_history;
  row_.old_history = old_history;
  row_.new_g = new_g;
  row_.old_g = old_g;
  row_.coal = coal;
  row_.calibration = calibration;
  row_.mh = mh;
  stop(not partition ? Trace_result::partition : not monophyly ? Trace_result::monophyly :
       not std::isfinite(calibration) ? Trace_result::age : accept ? Trace_result::accepted : Trace_result::rejected);
}

auto Spr_trace::restored(const Phylo_tree& tree) -> void {
  if (d_ != s_) { moved(tree, tree.at(x_).parent, d_); }
  CHECK_EQ(state_, row_.before);
}

auto Spr_trace::predict(const Phylo_tree& tree) -> void {
  auto skeleton = std::vector<Tip_mask>(std::ssize(tree));
  auto p = tree.at(x_).parent;
  const auto& x = sets_[x_];
  for (auto v : index_order_traversal(tree)) {
    if (v != p && not subset(sets_[v], x)) { skeleton[v] = remove_set(sets_[v], x); }
  }
  predicted_.assign(std::ssize(tree), 0);
  for (const auto& t : targets_) {
    if (t.flag == 0) { continue; }
    auto present = std::ranges::find(skeleton, t.set) != skeleton.end();
    auto rest = remove_set(t.set, x);
    auto remaining = std::ranges::find(skeleton, rest) != skeleton.end();
    for (auto v : index_order_traversal(tree)) {
      if (not skeleton[v].empty() &&
          predict_spr_clade(t.set, x, skeleton[v], state_ & t.flag, present, remaining)) {
        predicted_[v] |= t.flag;
      }
    }
  }
}

auto Spr_trace::study(const Spr_study& actual, const Site_deltas& initial, const Scratch_interval_set& missing,
                      bool root_allowed, int wide_limit, int64_t actual_ns) -> void {
  auto scope = Local_arena_scope{};
  const auto& tree = *actual.tree;
  if (rates_.is_open()) {
    rates_ << step_ << '\t' << actual.lambda_X << '\t' << actual.annealing_factor << '\t'
           << tree.num_sites() - missing.num_sites() << '\n';
  }
  predict(tree);
  auto wide = move_ == Trace_move::wide;
  auto start_time = std::chrono::steady_clock::now();
  auto other = Spr_study_builder{tree, x_, actual.t_X, missing};
  other.max_muts_from_start = wide ? 1 : wide_limit;
  other.seed_fill_from(s_, 0, Site_deltas{initial}, root_allowed);
  auto shadow = Spr_study{std::move(other), actual.lambda_X, actual.annealing_factor, actual.t_X, actual.t_max_tip};
  auto elapsed = std::chrono::steady_clock::now() - start_time;
  summarize(actual, initial, missing, wide, true, actual_ns);
  summarize(shadow, initial, missing, not wide, false, std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
}

auto Spr_trace::summarize(const Spr_study& study, const Site_deltas& initial, const Scratch_interval_set& missing,
                          bool wide, bool actual, int64_t nanos) -> void {
  const auto& tree = *study.tree;
  auto weights = std::vector<double>(std::ssize(tree));
  auto counts = std::vector<int>(std::ssize(tree));
  for (const auto& r : study.candidate_regions) {
    ++counts[r.branch];
    weights[r.branch] += r.W_over_Wmax;
  }
  for (const auto& t : targets_) {
    if (t.flag == 0) { continue; }
    auto n = 0, branches = 0;
    auto w = 0.0;
    for (auto v : index_order_traversal(tree)) {
      if (counts[v] > 0 && ((predicted_[v] ^ state_) & t.flag)) {
        ++branches;
        n += counts[v];
        w += weights[v];
      }
    }
    flips_ << step_ << '\t' << wide << '\t' << t.label << '\t' << ((state_ & t.flag) != 0) << '\t'
           << branches << '\t' << n << '\t' << w << '\t' << w / study.sum_W_over_Wmax << '\n';
  }
  for (const auto& target : targets_) {
    if (not target.edge || subset(target.set, sets_[x_])) { continue; }
    auto d = static_cast<int>(std::ranges::find(sets_, target.set) - sets_.begin());
    CHECK_LT(d, std::ssize(tree));
    auto p = tree.at(x_).parent;
    auto top = tree.at(d == s_ ? p : d).parent;
    auto root = top == k_no_node;
    auto lo = root ? -std::numeric_limits<double>::infinity() : tree.at(top).t;
    auto hi = std::min(tree.at(d).t, study.t_X);
    auto dest_missing = reconstruct_missing_sites_at(tree, d);
    auto muts = Mutation_list<>{};
    if (d == s_ && not root) { muts = tree.at(p).mutations; }
    muts.insert(muts.end(), tree.at(d).mutations.begin(), tree.at(d).mutations.end());
    auto masked = std::ranges::count_if(muts, [&](const auto& m) { return missing.contains(m.site); });
    auto regions = std::vector<const Candidate_region*>{};
    for (const auto& r : study.candidate_regions) {
      if (r.branch == d) { regions.push_back(&r); }
    }
    std::ranges::sort(regions, {}, &Candidate_region::mut_idx);
    auto low_cross = -1, high_cross = -1, minimum = -1;
    auto valid = 0, underflow = 0;
    auto joint = -1, per_site = -1;
    auto log_weight = -std::numeric_limits<double>::infinity();
    auto deltas = Site_deltas{initial};
    auto crossed = 0;
    // Reconstruct the delta map at the start of the compressed destination
    // branch. Count effective events separately, including repeated hits.
    if (not regions.empty() && not root) {
      auto up = std::vector<int>{}, down = std::vector<int>{};
      for (auto u = p; u != k_no_node; u = tree.at(u).parent) { up.push_back(u); }
      for (auto u = top; u != k_no_node; u = tree.at(u).parent) { down.push_back(u); }
      while (not up.empty() && not down.empty() && up.back() == down.back()) {
        up.pop_back();
        down.pop_back();
      }
      for (auto v : up) {
        for (const auto& m : tree.at(v).mutations | std::views::reverse) {
          if (missing.contains(m.site)) { continue; }
          push_front_site_deltas(m, deltas);
          ++crossed;
        }
      }
      for (auto v : down | std::views::reverse) {
        for (const auto& m : tree.at(v).mutations) {
          if (missing.contains(m.site)) { continue; }
          pop_front_site_deltas(m, deltas);
          ++crossed;
        }
      }
    }
    auto i = 0;
    auto never_matched = std::vector<int>{};
    for (const auto* r : regions) {
      if (r->t_min >= r->t_max) { continue; }
      auto observed = -1;
      if (not root) {
        while (i < r->mut_idx) {
          const auto& m = muts.at(i);
          if (not missing.contains(m.site)) {
            pop_front_site_deltas(m, deltas);
            crossed += (d == s_ && i < std::ssize(tree.at(p).mutations)) ? -1 : 1;
          }
          ++i;
        }
        CHECK_EQ(std::ssize(deltas), r->min_muts);
        CHECK_GE(crossed, 0);
        if (not wide) { CHECK_LE(crossed, 1); }
        if (valid == 0 || crossed < low_cross) { low_cross = crossed; }
        high_cross = std::max(high_cross, crossed);
        observed = 0;
        for (const auto& [l, delta] : deltas) {
          if (dest_missing.contains(l)) { continue; }
          ++observed;
          if (valid == 0) { never_matched.push_back(l); }
        }
        std::erase_if(never_matched, [&](int l) { return not deltas.contains(l); });
        joint = valid == 0 ? observed : std::min(joint, observed);
        per_site = std::ssize(never_matched);
        CHECK_GE(joint, per_site);
      }
      minimum = valid == 0 ? r->min_muts : std::min(minimum, r->min_muts);
      ++valid;
      if (r->W_over_Wmax == 0.0) { ++underflow; }
      if (std::isfinite(r->log_W_over_Wmax)) {
        auto a = std::max(log_weight, r->log_W_over_Wmax);
        log_weight = a + std::log1p(std::exp(std::min(log_weight, r->log_W_over_Wmax) - a));
      }
      intervals_ << step_ << '\t' << wide << '\t' << target.label << '\t' << r->mut_idx << '\t'
                 << r->t_min << '\t' << r->t_max << '\t' << (root ? -1 : crossed) << '\t' << r->min_muts
                 << '\t' << observed << '\t' << r->log_W_over_Wmax << '\t' << r->W_over_Wmax << '\n';
    }
    auto prob = weights[d] / study.sum_W_over_Wmax;
    auto status = lo >= hi ? "time" : regions.empty() ? "unvisited" : valid == 0 ? "zero" :
        prob == 0.0 ? "underflow" : prob < 1e-6 ? "tiny" : "positive";
    study_ << step_ << '\t' << row_.x << '\t' << row_.sibling << '\t' << state_ << '\t' << wide << '\t'
           << actual << '\t' << nanos << '\t' << std::ssize(study.candidate_regions) << '\t'
           << study.sum_W_over_Wmax << '\t' << target.label << '\t' << std::ssize(regions) << '\t'
           << valid << '\t' << underflow << '\t' << weights[d] << '\t' << prob << '\t'
           << log_weight - std::log(study.sum_W_over_Wmax) << '\t' << low_cross << '\t' << high_cross
           << '\t' << minimum << '\t' << std::ssize(muts) << '\t' << masked << '\t' << lo << '\t' << hi
           << '\t' << root << '\t' << missing.num_sites() << '\t' << dest_missing.num_sites() << '\t'
           << joint << '\t' << per_site << '\t' << (joint < 0 ? -1 : joint - per_site) << '\t' << status << '\n';
  }
}

}  // namespace delphy
