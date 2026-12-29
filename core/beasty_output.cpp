#include "beasty_output.h"

#include <cmath>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

#include "phylo_tree_calc.h"
#include "io.h"
#include "newick.h"
#include "dates.h"

namespace delphy {

// Convert a time delta from days-since-epoch to linear years.
//
// Bare `/ 365` division ignores leap years, introducing a systematic
// error of ~1-2 days over multi-year spans.  This was detected by the
// WCSS tip-date uncertainty study (study 11), where mixing `/ 365`
// and `to_linear_year` in BEAST log output caused posterior tip
// calendar years to be systematically ~2 days too low.
//
// Use this for all time deltas in BEAST log output (rootHeight, etc.)
// instead of `(t_to - t_from) / 365.0`.
static auto delta_linear_years(double t_from, double t_to) -> double {
  return to_linear_year(t_to) - to_linear_year(t_from);
}

auto calc_ltt_quantile_ages(const Phylo_tree& tree) -> std::vector<double> {
  // Events from the youngest to the oldest; at equal times the samples come first, since a lineage must exist
  // before it is sampled
  auto events = std::vector<std::pair<double, int>>{};
  auto num_tips = 0;
  for (const auto& node : index_order_traversal(tree)) {
    auto is_tip = tree.at(node).is_tip();
    if (is_tip) { ++num_tips; }
    events.emplace_back(tree.at(node).t, is_tip ? 0 : 1);
  }
  std::ranges::sort(events, [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second; });
  // The reference of rootHeight: the latest tip time
  auto t_ref = -std::numeric_limits<double>::max();
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) { t_ref = std::max(t_ref, tree.at(node).t); }
  }
  auto ages = std::vector<double>(std::ssize(k_ltt_quantile_counts), std::numeric_limits<double>::quiet_NaN());
  auto lineages = 0;
  for (const auto& [t, is_coalescence] : events) {
    if (is_coalescence == 0) { ++lineages; continue; }
    --lineages;
    for (auto i = 0; i != std::ssize(k_ltt_quantile_counts); ++i) {
      auto k = k_ltt_quantile_counts[i];
      if (k < num_tips && lineages <= k && std::isnan(ages[i])) { ages[i] = delta_linear_years(t, t_ref); }
    }
  }
  return ages;
}

// Opaque implementer for each BEAST version
class Beasty_log_output_version_impl {
 public:
  virtual ~Beasty_log_output_version_impl() {}

  virtual auto output_headers(std::ostream& /*os*/, const Run& /*run*/) -> void {};
  virtual auto output_log(std::ostream& /*os*/, const Run& /*run*/) -> void {};
  virtual auto output_footers(std::ostream& /*os*/, const Run& /*run*/) -> void {};

  // Optional diagnostic columns, appended after every standard column; off by default
  bool log_coal_exact_delta = false;
  bool log_ltt_quantiles = false;

 protected:
  auto output_extra_headers(std::ostream& os) const -> void {
    if (log_coal_exact_delta) { os << "coalExactDelta\t"; }
    if (log_ltt_quantiles) {
      for (auto k : k_ltt_quantile_counts) { os << "lttAge" << k << "\t"; }
    }
  }
  auto output_extra_values(std::ostream& os, const Run& run) const -> void {
    if (log_coal_exact_delta) { os << absl::StreamFormat("%.9g\t", run.log_coal_exact_delta()); }
    if (log_ltt_quantiles) {
      for (auto age : calc_ltt_quantile_ages(run.tree())) { os << absl::StreamFormat("%.9g\t", age); }
    }
  }
};

// The name of a free exchangeability class: its members joined by an underscore, e.g. "AG_CT".
static auto exchangeability_class_name(const Exchangeability_grouping& grouping, int k) -> std::string {
  auto out = std::string{};
  for (auto index : grouping.members_of(k)) {
    if (not out.empty()) { out += '_'; }
    out += exchangeability_name(index);
  }
  return out;
}

// One column per free exchangeability.  The HKY85 grouping keeps the historical single `kappa`
// column, so the log of a default run is unchanged.
// FreeRate site rates: the weight and the rate of every category (nothing without FreeRate)
static auto output_freerate_headers(std::ostream& os, const Run& run) -> void {
  if (not run.freerate()) { return; }
  for (auto k = 1; k <= run.freerate()->num_categories(); ++k) { os << "freerate.weight" << k << "\t"; }
  for (auto k = 1; k <= run.freerate()->num_categories(); ++k) { os << "freerate.rate" << k << "\t"; }
}

static auto output_freerate_values(std::ostream& os, const Run& run) -> void {
  if (not run.freerate()) { return; }
  for (auto w : run.freerate()->w) { os << w << "\t"; }
  for (auto r : run.freerate()->r) { os << r << "\t"; }
}

// Relaxed clock: the dispersion and two summaries of the multipliers (nothing with a strict clock)
static auto output_relaxed_clock_headers(std::ostream& os, const Run& run) -> void {
  if (not run.relaxed_clock()) { return; }
  os << "relaxed.s\trelaxed.rhoMean\trelaxed.rhoCoefVar\t";
}

static auto output_relaxed_clock_values(std::ostream& os, const Run& run) -> void {
  if (not run.relaxed_clock()) { return; }
  auto summary = summarize_branch_rates(run.branch_rates(), run.tree().root);
  os << run.relaxed_clock()->s << "\t" << summary.mean << "\t" << summary.coefficient_of_variation << "\t";
}

static auto output_subst_model_headers(std::ostream& os, const Run& run) -> void {
  if (run.is_hky()) {
    os << "kappa\t";
    return;
  }
  const auto& grouping = run.subst_model().grouping;
  for (auto k = 0; k != grouping.num_classes(); ++k) {
    if (k == grouping.reference_class()) { continue; }
    os << "rate(" << exchangeability_class_name(grouping, k) << ")\t";
  }
}

static auto output_subst_model_values(std::ostream& os, const Run& run) -> void {
  if (run.is_hky()) {
    os << run.hky_kappa() << "\t";
    return;
  }
  const auto& model = run.subst_model();
  for (auto k = 0; k != model.grouping.num_classes(); ++k) {
    if (k == model.grouping.reference_class()) { continue; }
    os << model.class_rate[k] << "\t";
  }
}

static auto output_skygrid_headers(std::ostream& os, const Skygrid_pop_model& pop_model) -> void {
  // Even though we don't support BEAST2 XML input files with Skygrid, having the Skygrid results in the
  // log files in the same format as BEAST X produces them is still useful
  os << "skygrid.isloglinear\t"   // Not output by BEAST, but useful for downstream analysis of Delphy results
     << "skygrid.precision\t";     // tau
  for (auto k = 0; k != (pop_model.M()+1); ++k) {
    os << "skygrid.logPopSize" << (k+1) << "\t";
  }
  os << "skygrid.cutOff\t";        // K
}

static auto output_skygrid_results(std::ostream& os, const Run& run, const Skygrid_pop_model& pop_model) -> void {
  switch (pop_model.type()) {
    case Skygrid_pop_model::Type::k_staircase:  os << "0\t"; break;
    case Skygrid_pop_model::Type::k_log_linear: os << "1\t"; break;
    default:                                    os << "-1\t"; break;
  }
  os << run.skygrid_tau() << "\t";
  for (auto k = 0; k != (pop_model.M()+1); ++k) {
    // gamma = ln(N(t)), where N(t) is measured in days in Delphy, in years in BEAST (hence -ln(365.0) and (M-k))
    os << pop_model.gamma(pop_model.M() - k) - std::log(365.0) << "\t";
  }
  os << (pop_model.K() / 365.0) << "\t";         // years
}

// These output routines are shared between BEAST2 2.6.2 and 2.7.7
// (cf, "logger" sections in beasty_input.cpp's export_beast_2_6_2_input() and export_beast_2_7_7_input())
class Beasty_log_output_2_x_x : public Beasty_log_output_version_impl {
 public:
  virtual auto output_headers(std::ostream& os, const Run& run) -> void {
    const auto& tree = run.tree();
    
    if (not run.mpox_hack_enabled()) {
      // WARNING: Ensure this matches the logger output from export_beast_2_x_x_input (beasty_input.cpp)
      os << stamp_version_into_log_file{run};
      os << "Sample\t"
         << "numMuts\t"    // Not output by BEAST, but useful for downstream analysis of Delphy results
         << "posterior_for_Delphy\t"        // Not really BEAST's posterior
         << "likelihood_really_logG\t"      // Not really BEAST's likelihood
         << "prior_for_Delphy\t"            // Not really BEAST's prior
         << "treeLikelihood_really_logG\t"  // Not really BEAST's likelihood
         << "TreeHeight\t";
      if (run.mu_move_enabled()) {
        os << "clockRate\t";
      }
      if (run.alpha_move_enabled()) {
        os << "gammaShape\t";
      }
      output_freerate_headers(os, run);
      output_relaxed_clock_headers(os, run);
      output_subst_model_headers(os, run);
      os << "Coalescent\t";
      
      const auto& pop_model = run.pop_model();
      if (typeid(pop_model) == typeid(Exp_pop_model)) {
        if (run.final_pop_size_move_enabled()) {
          os << "ePopSize\t";
        }
        if (run.pop_growth_rate_move_enabled()) {
          os << "growthRate\t";
        }
        
      } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
        const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(run.pop_model());
        output_skygrid_headers(os, skygrid_pop_model);
        
      } else {
        std::cerr << "ERROR (output_headers): Unrecognized population model type " << typeid(pop_model).name() << '\n';
      }
      
      os << "freqParameter.1\t"
         << "freqParameter.2\t"
         << "freqParameter.3\t"
         << "freqParameter.4\t";
      
      for (const auto& node : index_order_traversal(tree)) {
        if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
          os << absl::StreamFormat("logP(mrca(tip-dist.%s))\t",
                                   tree.at(node).name);
          os << absl::StreamFormat("height(%s)\t",
                                   tree.at(node).name);
        }
      }
      // Only when age calibrations are in use, so that uncalibrated runs log exactly what they did before
      if (run.has_calibrations()) {
        os << "logP(calibrations)\t";
        for (const auto& c : run.calibrations().calibrations) {
          os << absl::StreamFormat("calAge(%s)\t", c.name);
        }
      }
      output_extra_headers(os);
      os << "\n";
    } else {
      os << "state\t"
         << "numMuts\t"
         << "posterior_for_Delphy\t"
         << "prior\t"
         << "likelihood_really_logG\t"
         << "treeModel.rootHeight\t"
         << "age(root)\t"
         << "treeLength\t";
      
      const auto& pop_model = run.pop_model();
      if (typeid(pop_model) == typeid(Exp_pop_model)) {
        os << "exponential.popSize\t"
           << "exponential.growthRate\t";
        
      } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
        const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(run.pop_model());
        output_skygrid_headers(os, skygrid_pop_model);
        
      } else {
        std::cerr << "ERROR (output_headers): Unrecognized population model type " << typeid(pop_model).name() << '\n';
      }
      
      os << "apobec3.clock.rate\t"
         << "non_apobec3.clock.rate\t"
         << "coalescent.all\t"
         << "\n";
    }
  }
    
  virtual auto output_log(std::ostream& os, const Run& run) -> void {
    const auto& tree = run.tree();
  
    // WARNING: Ensure this matches the logger output from export_beast_2_x_x_input (beasty_input.cpp)
  
    // BEAST2 seems to measure time backwards from the time of the latest tip
    auto beast_t0 = -std::numeric_limits<double>::max();
    for (const auto& node : index_order_traversal(tree)) {
      if (tree.at(node).is_tip()) {
        beast_t0 = std::max(beast_t0, tree.at(node).t);
      }
    }
    
    auto num_inner_nodes = (std::ssize(tree) - 1) / 2;
  
    // We don't incrementally update or cache the value of the priors other than log_coalescent_prior
    auto log_other_priors = run.calc_cur_log_other_priors();
    // Zero unless age calibrations are in use, so uncalibrated output is unchanged
    auto log_prior = run.calc_cur_log_coalescent_target() + log_other_priors + run.log_calibration_prior();
    
    if (not run.mpox_hack_enabled()) {
      // WARNING: Ensure this matches the logger output from export_beast_2_x_x_input (beasty_input.cpp)
    
      os << run.step() << "\t"
         << run.num_muts() << "\t"
         << log_prior + run.log_G() << "\t"
         << run.log_G() << "\t"  // log(G) instead of log_likelihood (which we don't calculate!)
         << log_prior << "\t"
         << run.log_G() << "\t"  // log(G) instead of log_likelihood (which we don't calculate!)
        
          // We measure time in days since 2020; ref BEAST run in years since time of latest tip
         << delta_linear_years(tree.at_root().t, beast_t0) << "\t";

      if (run.mu_move_enabled()) {
        os << (run.mu() * 365.0) << "\t";
      }
      if (run.alpha_move_enabled()) {
        os << run.alpha() << "\t";
      }
      output_freerate_values(os, run);
      output_relaxed_clock_values(os, run);
      output_subst_model_values(os, run);

      // Coalescent prior has units of (1/time)^(# coalescences)
      // We measure time in days since 2020; ref BEAST run in years since time of latest tip
      os << run.log_coalescent_prior() + num_inner_nodes * std::log(365.0) << "\t";

      const auto& pop_model = run.pop_model();
      if (typeid(pop_model) == typeid(Exp_pop_model)) {
        const auto& exp_pop_model = static_cast<const Exp_pop_model&>(run.pop_model());
        auto pop_growth_rate = exp_pop_model.growth_rate();

        if (run.final_pop_size_move_enabled()) {
          // We measure time in days since 2020; ref BEAST run in years since time of latest tip
          os << run.pop_model().pop_at_time(beast_t0)/365 << "\t";
        }

        if (run.pop_growth_rate_move_enabled()) {
          // We measure time in days since 2020; ref BEAST run in years since time of latest tip
          os << pop_growth_rate*365 << "\t";
        }

      } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
        const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(run.pop_model());
        output_skygrid_results(os, run, skygrid_pop_model);
      }

      os << run.hky_pi()[Real_seq_letter::A] << "\t"
         << run.hky_pi()[Real_seq_letter::C] << "\t"
         << run.hky_pi()[Real_seq_letter::G] << "\t"
         << run.hky_pi()[Real_seq_letter::T] << "\t";

      // Our BEAST2 XML config uses "real forward time" in years for the tip dates
      for (const auto& node : index_order_traversal(tree)) {
        if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
          
          // logP for a uniform distribution
          os << absl::StreamFormat("%g\t", -std::log(to_linear_year(tree.at(node).t_max) - to_linear_year(tree.at(node).t_min)))

              // height of node
             << absl::StreamFormat("%.5f\t", to_linear_year(tree.at(node).t));
        }
      }

      if (run.has_calibrations()) {
        os << absl::StreamFormat("%.6f\t", run.log_calibration_prior());
        const auto& nodes = run.calibration_nodes();
        for (auto i = 0; i != run.calibrations().size(); ++i) {
          const auto& c = run.calibrations().calibrations[i];
          os << absl::StreamFormat("%.4f\t", c.age_of(tree.at(nodes[i]).t));
        }
      }

      output_extra_values(os, run);
      os << "\n";
  
    } else {  // mpox_hack_enabled == true

      os << run.step() << "\t"
         << run.num_muts() << "\t"
         << run.log_posterior() << "\t"
         << log_prior << "\t"
         << run.log_G() << "\t"  // log(G) instead of log_likelihood (which we don't calculate!)
         << delta_linear_years(tree.at_root().t, beast_t0) << "\t"
         << to_linear_year(tree.at_root().t) << "\t"
         << calc_T(tree) / 365.0 << "\t";
    
      const auto& pop_model = run.pop_model();
      if (typeid(pop_model) == typeid(Exp_pop_model)) {
        const auto& exp_pop_model = static_cast<const Exp_pop_model&>(run.pop_model());
        auto pop_growth_rate = exp_pop_model.growth_rate();
      
        os 
            // We measure time in days since 2020; ref BEAST run in years since time of latest tip
            << run.pop_model().pop_at_time(beast_t0)/365 << "\t"
            // We measure time in days since 2020; ref BEAST run in years since time of latest tip
            << pop_growth_rate*365 << "\t";
      
      } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
        const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(run.pop_model());
        output_skygrid_results(os, run, skygrid_pop_model);
      }
    
      os << run.mpox_mu_star() * 365 << "\t"
         << run.mpox_mu() * 365 << "\t"
          // Coalescent prior has units of (1/time)^(# coalescences)
          // We measure time in days since 2020; ref BEAST run in years since time of latest tip
         << run.log_coalescent_prior() + num_inner_nodes * std::log(365.0) << "\t";
      os << "\n";
    }
  }
  
  virtual auto output_footers(std::ostream& /*os*/, const Run& /*run*/) -> void {
  }
};


class Beasty_log_output_X_10_5_0 : public Beasty_log_output_version_impl {
 public:
  virtual auto output_headers(std::ostream& os, const Run& run) -> void {
    const auto& tree = run.tree();
    const auto& pop_model = run.pop_model();
    
    // WARNING: Ensure this matches the logger output from export_beast_X_10_5_0_input (beasty_input.cpp)
    os << stamp_version_into_log_file{run};
    os << "state\t"
       << "numMuts\t"    // Not output by BEAST, but useful for downstream analysis of Delphy results
       << "posterior_for_Delphy\t"        // Not really BEAST's "joint"
       << "prior_for_Delphy\t"            // Not really BEAST's prior
       << "likelihood_really_logG\t"      // Not really BEAST's likelihood
       << "rootHeight\t"
       << "age(root)\t"
       << "treeLength\t";
      
    if (typeid(pop_model) == typeid(Exp_pop_model)) {
      if (run.final_pop_size_move_enabled()) {
        os << "exponential.popSize\t";
      }
      if (run.pop_growth_rate_move_enabled()) {
        os << "exponential.growthRate\t";
      }
        
    } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
      const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(run.pop_model());
      output_skygrid_headers(os, skygrid_pop_model);
        
    } else {
      std::cerr << "ERROR (output_headers): Unrecognized population model type " << typeid(pop_model).name() << '\n';
    }

    output_subst_model_headers(os, run);
    os << "frequencies1\t"
       << "frequencies2\t"
       << "frequencies3\t"
       << "frequencies4\t";
      
    if (run.alpha_move_enabled()) {
      os << "alpha\t";
    }
    output_freerate_headers(os, run);
    output_relaxed_clock_headers(os, run);
    if (not run.mpox_hack_enabled()) {
      if (run.mu_move_enabled()) {
        os << "clock.rate\t";
      }
      os << "meanRate\t";
    } else {
      // We don't produce BEAST-equivalent XML inputs when the mpox hack is on,
      // but putting these results in a log file facilitates downstream analysis of Delphy runs
      os << "apobec3.clock.rate\t"
         << "non_apobec3.clock.rate\t";
    }
    
    for (const auto& node : index_order_traversal(tree)) {
      if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
        os << absl::StreamFormat("age(%s)\t", tree.at(node).name);
      }
    }

    // Only when age calibrations are in use, so that uncalibrated runs log exactly what they did before.
    // `calAge(X)` is the age of the MRCA of calibration X's sample set, in years before that
    // calibration's own reference instant.
    if (run.has_calibrations()) {
      os << "logP(calibrations)\t";
      for (const auto& c : run.calibrations().calibrations) {
        os << absl::StreamFormat("calAge(%s)\t", c.name);
      }
    }

    // Only when site partitions are in use, so that single-partition runs log exactly what they did
    // before.  `partitionRate(X)` is the relative rate of partition X; the weighted mean of these is 1
    // by construction, and `clock.rate` times the rate is the partition's substitution rate.
    if (run.has_site_partitions()) {
      for (const auto& name : run.site_partition().names) {
        os << absl::StreamFormat("partitionRate(%s)\t", name);
      }
    }

    os << "treeLikelihood_really_logG\t"   // Not really BEAST's likelihood
       << "branchRates\t";

    if (typeid(pop_model) == typeid(Exp_pop_model)) {
      os << "coalescent\t";
    } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
      os << "skygrid\t";
    } else {
      std::cerr << "ERROR (output_headers): Unrecognized population model type " << typeid(pop_model).name() << '\n';
    }

    output_extra_headers(os);
    os << "\n";
  }
    
  virtual auto output_log(std::ostream& os, const Run& run) -> void {
    const auto& tree = run.tree();
    const auto& pop_model = run.pop_model();
  
    // WARNING: Ensure this matches the logger output from export_beast_input (beasty_input.cpp)
  
    // BEAST X measures time backwards from the time of the latest tip
    auto beast_t0 = -std::numeric_limits<double>::max();
    for (const auto& node : index_order_traversal(tree)) {
      if (tree.at(node).is_tip()) {
        beast_t0 = std::max(beast_t0, tree.at(node).t);
      }
    }
    
    auto num_inner_nodes = (std::ssize(tree) - 1) / 2;
  
    // We don't incrementally update or cache the value of the priors other than log_coalescent_prior
    auto log_other_priors = run.calc_cur_log_other_priors();
    // Zero unless age calibrations are in use, so uncalibrated output is unchanged
    auto log_prior = run.calc_cur_log_coalescent_target() + log_other_priors + run.log_calibration_prior();
    
    // WARNING: Ensure this matches the logger output from export_beast_X_10_5_0_input (beasty_input.cpp)
    
    os << run.step() << "\t"
       << run.num_muts() << "\t"
       << log_prior + run.log_G() << "\t"
       << log_prior << "\t"
       << run.log_G() << "\t"  // log(G) instead of log_likelihood (which we don't calculate!)
        
        // We measure time in days since 2020; ref BEAST run in years since time of latest tip
       << delta_linear_years(tree.at_root().t, beast_t0) << "\t"
       << to_linear_year(tree.at_root().t) << "\t"
       << calc_T(tree) / 365.0 << "\t";  // years
    
    if (typeid(pop_model) == typeid(Exp_pop_model)) {
      const auto& exp_pop_model = static_cast<const Exp_pop_model&>(run.pop_model());
      auto pop_growth_rate = exp_pop_model.growth_rate();
      
      if (run.final_pop_size_move_enabled()) {
        // We measure time in days since 2020; ref BEAST run in years since time of latest tip
        os << run.pop_model().pop_at_time(beast_t0)/365 << "\t";
      }
      
      if (run.pop_growth_rate_move_enabled()) {
        // We measure time in days since 2020; ref BEAST run in years since time of latest tip
        os << pop_growth_rate*365 << "\t";
      }
      
    } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
      const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(run.pop_model());
      output_skygrid_results(os, run, skygrid_pop_model);
    }
    
    output_subst_model_values(os, run);
    
    os << run.hky_pi()[Real_seq_letter::A] << "\t"
       << run.hky_pi()[Real_seq_letter::C] << "\t"
       << run.hky_pi()[Real_seq_letter::G] << "\t"
       << run.hky_pi()[Real_seq_letter::T] << "\t";
    
    if (run.alpha_move_enabled()) {
      os << run.alpha() << "\t";
    }
    output_freerate_values(os, run);
    output_relaxed_clock_values(os, run);
    if (not run.mpox_hack_enabled()) {
      if (run.mu_move_enabled()) {
        os << (run.mu() * 365.0) << "\t";
      }
      os << (run.mu() * 365.0) << "\t";  // "meanRate", but we only implement a strict clock for now
    } else {
      // We don't produce BEAST-equivalent XML inputs when the mpox hack is on,
      // but putting these results in a log file facilitates downstream analysis of Delphy runs
      os << run.mpox_mu_star() * 365 << "\t"
         << run.mpox_mu() * 365 << "\t";
    }
    
    for (const auto& node : index_order_traversal(tree)) {
      if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
        os << absl::StreamFormat("%g\t", delta_linear_years(tree.at(node).t, beast_t0));
      }
    }

    if (run.has_calibrations()) {
      os << absl::StreamFormat("%.6f\t", run.log_calibration_prior());
      const auto& nodes = run.calibration_nodes();
      for (auto i = 0; i != run.calibrations().size(); ++i) {
        os << absl::StreamFormat("%.4f\t", run.calibrations().calibrations[i].age_of(tree.at(nodes[i]).t));
      }
    }

    if (run.has_site_partitions()) {
      for (auto rate : run.site_partition_rates()) { os << absl::StreamFormat("%.6g\t", rate); }
    }

    os << run.log_G() << "\t"  // log(G) instead of log_likelihood (which we don't calculate!)
       << "0.0\t";             // "branchRates": no idea what this is about

    if (typeid(pop_model) == typeid(Exp_pop_model)) {
      // Coalescent prior has units of (1/time)^(# coalescences)
      // We measure time in days since 2020; ref BEAST run in years since time of latest tip
      os << run.log_coalescent_prior() + num_inner_nodes * std::log(365.0) << "\t";
      
    } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
      
      // Coalescent prior has units of (1/time)^(# coalescences)
      // We measure time in days since 2020; ref BEAST run in years since time of latest tip
      //
      auto gmrf_prior = run.calc_cur_skygrid_gmrf_prior();
      
      os << (run.log_coalescent_prior() + num_inner_nodes * std::log(365.0)
             + gmrf_prior) << "\t";
      
    } else {
      std::cerr << "ERROR (output_log): Unrecognized population model type " << typeid(pop_model).name() << '\n';
    }
      
    output_extra_values(os, run);
    os << "\n";
  }
  
  virtual auto output_footers(std::ostream& /*os*/, const Run& /*run*/) -> void {
  }
};

Beasty_log_output::Beasty_log_output(
    std::ostream* os,
    std::string beast_version,
    bool own_stream)
    : os_{os}, beast_version_{std::move(beast_version)}, own_stream_{own_stream} {
  if (beast_version_ == "2.6.2" || beast_version_ == "2.7.7") {
    impl_ = std::make_unique<Beasty_log_output_2_x_x>();
  } else if (beast_version_ == "X-10.5.0") {
    impl_ = std::make_unique<Beasty_log_output_X_10_5_0>();
  } else {
    std::cerr << "ERROR: BEAST output generation not currently supported for BEAST version '" << beast_version_ << "'\n";
    impl_ = std::make_unique<Beasty_log_output_version_impl>();  // No-op impl
  }
}

Beasty_log_output::~Beasty_log_output() {
  if (own_stream_) {
    delete os_;
  }
}

auto Beasty_log_output::set_log_coal_exact_delta(bool enabled) -> void {
  impl_->log_coal_exact_delta = enabled;
}

auto Beasty_log_output::set_log_ltt_quantiles(bool enabled) -> void {
  impl_->log_ltt_quantiles = enabled;
}

auto Beasty_log_output::output_headers(const Run& run) -> void {
  impl_->output_headers(*os_, run);
}

auto Beasty_log_output::output_log(const Run& run) -> void {
  impl_->output_log(*os_, run);
}

auto Beasty_log_output::output_footers(const Run& run) -> void {
  impl_->output_footers(*os_, run);
}

auto Beasty_log_output::flush() -> void {
  os_->flush();
}

Beasty_trees_output::Beasty_trees_output(
    std::ostream* os,
    std::string beast_version,
    bool own_stream)
    : os_{os}, beast_version_{std::move(beast_version)}, own_stream_{own_stream} {}

Beasty_trees_output::~Beasty_trees_output() {
  if (own_stream_) {
    delete os_;
  }
}

auto beasty_tip_indices(const Phylo_tree& tree) -> Node_vector<Node_index> {
  auto result = Node_vector<Node_index>(std::ssize(tree), k_no_node);
  auto next_tip = Node_index{1};
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) {
      result[node] = next_tip;
      ++next_tip;
    }
  }
  return result;
}

auto Beasty_trees_output::output_headers(const Run& run) -> void {
  const auto& tree = run.tree();
  auto num_tips = (std::ssize(tree) + 1) / 2;
  node_to_tip_ = beasty_tip_indices(tree);

  *os_ << "#NEXUS\n"
       << stamp_version_into_log_file{run}
       << "\n"
       << "Begin taxa;\n"
       << "    Dimensions ntax=" << num_tips << ";\n"
       << "        Taxlabels\n";
  
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) {
      *os_ << "            " << newick_label(tree.at(node).name) << "\n";
    }
  }

  *os_ << "            ;\n"
       << "End;\n"
       << "Begin trees;\n"
       << "    Translate\n";

  auto first_tip = true;
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) {
      if (first_tip) {
        first_tip = false;
      } else {
        *os_ << ",\n";
      }
      *os_ << absl::StrFormat("        %4d %s", node_to_tip_[node], newick_label(tree.at(node).name));
    }
  }
  *os_ << "\n";

  *os_ << ";\n";
}

auto Beasty_trees_output::output_tree(const Run& run) -> void {
  *os_ << "tree STATE_" << run.step() << " = ";
  write_beasty_newick_tree(run.tree(), node_to_tip_, significant_digits_, *os_, run.branch_rates());
  *os_ << "\n";
}

auto Beasty_trees_output::output_footers(const Run& /*run*/) -> void {
  *os_ << "End;";
}

auto Beasty_trees_output::flush() -> void {
  os_->flush();
}

auto Beasty_trees_output::set_significant_digits(int digits) -> void {
  CHECK_GE(digits, 1);
  CHECK_LE(digits, 17);  // 17 significant digits round-trip every IEEE 754 double
  significant_digits_ = digits;
}

auto Beasty_trees_output::output_newick_tree(const Phylo_tree& tree) -> void {
  write_beasty_newick_tree(tree, node_to_tip_, significant_digits_, *os_);
}

auto write_beasty_newick_tree(
    const Phylo_tree& tree,
    const Node_vector<Node_index>& node_to_tip,
    int significant_digits,
    std::ostream& os,
    std::span<const double> rho)
    -> void {
  //
  // BEAST X and BEAST2 differ slightly in tree output:
  //
  // - BEAST X marks the root node with [&R] while BEAST2 does not
  // - BEAST X annotates each state (before the equals sign) with lnP and joint values
  //   (e.g., `tree STATE_0 [&lnP=-10000,joint=-5000] = [&R] (...);`), BEAST2 does not
  // - BEAST X annotates each branch with a local rate (presumably to support
  //   branch-specific rates), while BEAST2 does not
  //
  // None of these differences is sufficient to warrant separate output routines
  // for each BEAST version.  We just output what BEAST2 does.  If it ever proves
  // necessary to differentiate the trees outputs, we'd implement *_impl delegates
  // per BEAST version as we do for the logs (the version is already passed in
  // and recorded in the Beasty_trees_output constructor).
  //
  for (const auto& [node, children_so_far] : traversal(tree)) {
    if (children_so_far == 0) {
      // Entering `node`
      if (tree.at(node).is_inner_node()) {
        os << "(";
      }
    }

    if (children_so_far > 0 && children_so_far < std::ssize(tree.at(node).children)) {
      // In between two children of an inner node
      os << ",";
    }

    if (children_so_far == std::ssize(tree.at(node).children)) {
      // Exiting `node`
      if (tree.at(node).is_inner_node()) {
        os << ")";
      }
      if (tree.at(node).is_tip()) {
        os << node_to_tip[node];
      }
      os << ":";

      auto t_parent = (node == tree.root ? tree.at_root().t : tree.at_parent_of(node).t);
      
      // Add mutations, if any, as branch attribute
      auto mutations = std::vector<std::string>{};
      for (const auto& m : tree.at(node).mutations) {
        mutations.push_back(absl::StrFormat(
            "%c%d%c,%.*g", to_char(m.from), m.site+1, to_char(m.to),
            significant_digits, (m.t - t_parent) / 365.0));  // years!
      }
      // With a relaxed clock every branch carries its rate multiplier; with a strict clock (an empty span) the
      // annotation is exactly what it has always been.
      auto annotations = std::vector<std::string>{};
      if (not mutations.empty()) {
        annotations.push_back(absl::StrFormat("mutations={%s}", absl::StrJoin(mutations, ",")));
      }
      if (not rho.empty() && node != tree.root) {
        annotations.push_back(absl::StrFormat("rate=%.*g", significant_digits, rho[node]));
      }
      if (not annotations.empty()) {
        os << "[&" << absl::StrJoin(annotations, ",") << "]";
      }
      
      // Days (internal) -> Years (output)
      os << absl::StrFormat("%.*g", significant_digits, (tree.at(node).t - t_parent) / 365.0);
    }
    
  }
  os << ";";
}

}  // namespace delphy
