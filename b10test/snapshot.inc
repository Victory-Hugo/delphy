#include "b10_patch.hpp"
#include "b10_core.hpp"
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


} // namespace

}  // namespace delphy
