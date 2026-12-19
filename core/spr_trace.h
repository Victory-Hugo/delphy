#ifndef DELPHY_SPR_TRACE_H_
#define DELPHY_SPR_TRACE_H_

#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"

#include "phylo_tree.h"
#include "site_deltas.h"
#include "spr_study.h"

namespace delphy {

class Subrun;

// A leaf set is indexed by the sorted, original tip names. An edge is identified
// by its descendants in the pruned tree, never by a persistent internal node ID.
using Tip_mask = std::vector<uint64_t>;
auto predict_spr_clade(const Tip_mask& c, const Tip_mask& x, const Tip_mask& d,
                       bool before, bool in_backbone, bool rest_in_backbone) -> bool;

enum class Trace_move : int { narrow, wide, slide, root_history };
enum class Trace_result : int {
  accepted, rejected, monophyly, age, partition, zero_length, missing, root_forbidden,
  invalid_time, no_edge, picked_root, fixed
};

struct Spr_record {
  int64_t step;
  int32_t x, sibling, destination, before, proposed, code, forward_regions, reverse_regions;
  double old_time, new_time, forward, reverse, new_history, old_history, new_g, old_g, coal, calibration, mh;
};

class Spr_trace {
 public:
  Spr_trace(const Phylo_tree& tree, const std::string& file, const std::string& directory);
  auto plan_snapshots(const std::string& file, const std::string& trace_dir) -> void;
  auto snapshot(const Subrun& part, Node_index x) const -> void;
  auto begin(const Phylo_tree& global, const Phylo_tree& part, int64_t step) -> void;
  auto reassembled(const Phylo_tree& tree) -> void;
  auto finish(const Phylo_tree& tree, int64_t end, bool accepted, double ratio) -> void;
  auto next() -> void { ++step_; }
  auto start(const Phylo_tree& tree, Node_index x, Trace_move move) -> void;
  auto paired() const -> bool { return paired_; }
  auto study(const Spr_study& actual, const Site_deltas& initial, const Scratch_interval_set& missing,
             bool root_allowed, int wide_limit, int64_t actual_ns) -> void;
  auto selected(const Phylo_tree& tree, Node_index d, double time, int regions = 0) -> void;
  auto reverse(const Spr_study& backward, Node_index old_s, int region) -> void;
  auto stop(Trace_result result) -> void;
  auto decide(const Phylo_tree& tree, bool accept, bool partition, bool monophyly,
              double forward, double reverse, double new_history, double old_history,
              double new_g, double old_g, double coal, double calibration, double mh) -> void;
  auto restored(const Phylo_tree& tree) -> void;
  auto moved(const Phylo_tree& tree, Node_index p, Node_index old_s) -> void;
  auto state() const -> int { return state_; }

 private:
  struct Target {
    std::string label;
    Tip_mask set;
    int flag = 0;
    int stride = 0;
    int seen = 0;
    bool edge = false;
  };
  std::map<int64_t, std::string> snapshots_;
  // Lower step bounds planned with the tip `*`: one capture at the first paired SPR at or after each bound.
  mutable std::set<int64_t> pending_snapshots_;
  std::string snapshot_dir_;
  std::ofstream rates_;
  std::vector<Target> targets_;
  absl::flat_hash_map<std::string, int> tips_;
  absl::flat_hash_map<Tip_mask, int> ids_;
  absl::flat_hash_map<Tip_mask, int> flags_;
  std::vector<int> probe_;
  std::vector<Tip_mask> sets_;
  std::vector<int> cached_ids_;
  int words_ = 0;
  int state_ = 0;
  int64_t step_ = 0;
  int64_t from_ = 0;
  int before_ = 0;
  int proposed_ = 0;
  int x_ = -1, s_ = -1, d_ = -1;
  bool paired_ = false;
  Spr_record row_{};
  Trace_move move_{};
  std::ofstream dictionary_, batches_, study_, flips_, backward_, intervals_;
  std::array<std::ofstream, 3> proposals_;
  std::vector<int> predicted_;
  auto id(const Tip_mask& mask) -> int;
  auto node_id(int node) -> int;
  auto rebuild(const Phylo_tree& t, std::vector<Tip_mask>& masks) const -> int;
  auto read_state(const Phylo_tree& t) const -> int;
  auto predict(const Phylo_tree& t) -> void;
  auto summarize(const Spr_study& study, const Site_deltas& initial, const Scratch_interval_set& missing,
                 bool wide, bool actual, int64_t nanos) -> void;
};

}  // namespace delphy

#endif
