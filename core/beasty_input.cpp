#include "beasty_input.h"

#include <absl/log/check.h>

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"

#include "calibration.h"
#include "dates.h"
#include "newick.h"
#include "phylo_tree_calc.h"
#include "io.h"

namespace delphy {

namespace {

// Nearest float that is not above / not below `t`.  A plain cast rounds to nearest, which at deep
// times can land several days away on the wrong side.
auto float_at_or_below(double t) -> float {
  auto f = static_cast<float>(t);
  while (static_cast<double>(f) > t) { f = std::nextafter(f, -std::numeric_limits<float>::max()); }
  return f;
}
auto float_at_or_above(double t) -> float {
  auto f = static_cast<float>(t);
  while (static_cast<double>(f) < t) { f = std::nextafter(f, +std::numeric_limits<float>::max()); }
  return f;
}

}  // namespace

auto newick_to_phylo_tree(const Newick_tree& ntree, const std::vector<std::string>& tip_names) -> Phylo_tree {
  // Newick tree had better be bifurcating!
  // And we need tip indices to line up across trees...
  auto nnode_to_pnode = Node_vector<Node_index>(std::ssize(ntree), k_no_node);
  auto num_tips = Node_index{(ntree.size() + 1) / 2};
  auto next_inner_node = num_tips;
  for (const auto& nnode : index_order_traversal(ntree)) {
    if (ntree.at(nnode).is_tip()) {
      auto tip_index = int{};
      CHECK(absl::SimpleAtoi(ntree.at(nnode).name, &tip_index));
      nnode_to_pnode.at(nnode) = tip_index - 1;  // tip_index is 1-based!
    } else {
      nnode_to_pnode.at(nnode) = next_inner_node;
      ++next_inner_node;
    }
  }
  
  auto ptree = Phylo_tree{ntree.size()};
  for (const auto& nnode : pre_order_traversal(ntree)) {
    auto pnode = nnode_to_pnode.at(nnode);
    if (nnode != ntree.root) {
      ptree.at(pnode).parent = nnode_to_pnode.at(ntree.at(nnode).parent);
    }
    if (ntree.at(nnode).children.empty()) {
      ptree.at(pnode).children = {};
    } else {
      const auto& children = ntree.at(nnode).children;
      CHECK(children.size() == 2);
      ptree.at(pnode).children = {nnode_to_pnode.at(children[0]), nnode_to_pnode.at(children[1])};
    }
    if (ntree.at(nnode).is_tip()) {
      auto tip_index = int{};
      CHECK(absl::SimpleAtoi(ntree.at(nnode).name, &tip_index));
      ptree.at(pnode).name = tip_names.at(tip_index);
    }
    if (nnode == ntree.root) {
      ptree.at(pnode).t = 0.0;  // root time at 0.0
      ptree.root = pnode;
    } else {
      ptree.at(pnode).t = ptree.at_parent_of(pnode).t + ntree.at(nnode).branch_length * 365.0;  // years to days
    }

    // A tree read back from a trees file has exactly known tip times: the file states them.  The
    // bounds are floats, so they are widened to the neighbouring representable values to keep
    // t_min <= t <= t_max exactly, which matters at deep times where the float spacing is days.
    if (ptree.at(pnode).is_tip()) {
      ptree.at(pnode).t_min = float_at_or_below(ptree.at(pnode).t);
      ptree.at(pnode).t_max = float_at_or_above(ptree.at(pnode).t);
    } else {
      ptree.at(pnode).t_min = -std::numeric_limits<float>::max();
      ptree.at(pnode).t_max = +std::numeric_limits<float>::max();
    }
  }
  assert_phylo_tree_integrity(ptree);
  return ptree;
}

namespace {

// Adapted slightly from https://stackoverflow.com/a/6500499
auto trim_nexus_line(const std::string& str) -> std::string_view {
  auto left_pos = str.find_first_not_of(" \t");
  auto right_pos = str.find_last_not_of(" \t");
  if (left_pos == std::string::npos || right_pos == std::string::npos) {
    return std::string_view{""};
  } else {
    return std::string_view{str}.substr(left_pos, right_pos-left_pos+1);
  }
}

// Returns the state number of a `tree STATE_n = ...` line.
auto parse_beasty_tree_state(const std::string& line) -> std::int64_t {
  CHECK(line.starts_with("tree STATE_")) << line.substr(0, 50);
  auto state_num_first_pos = std::strlen("tree STATE_");
  auto state_num_last_pos = line.find_first_not_of("0123456789", state_num_first_pos);
  CHECK_NE(state_num_last_pos, std::string::npos);
  auto state_sv = std::string_view{line}.substr(state_num_first_pos, state_num_last_pos-state_num_first_pos);
  auto state = std::int64_t{};
  CHECK(absl::SimpleAtoi(state_sv, &state)) << state_sv;
  return state;
}

// Reads the taxa block and translate table of a BEAST-format trees file, leaving the stream
// positioned at the first `tree ...` line.  Returns the tip names in translate-table order.
auto read_beasty_trees_header(std::istream& is) -> std::vector<std::string> {
  // This parser is *extremely* fragile and not very efficient, but good enough to parse
  // the trees produced by Beasty_trees_output and at least one actual BEAST run
  auto line = std::string{};
  CHECK(std::getline(is, line) && trim_nexus_line(line) == "#NEXUS");
  while (std::getline(is, line) && line[0] == '#') { continue; }
  CHECK(trim_nexus_line(line) == "");
  CHECK(std::getline(is, line) && trim_nexus_line(line) == "Begin taxa;");
  CHECK(std::getline(is, line) && trim_nexus_line(line).starts_with("Dimensions ntax="));
  auto ntax_sv = std::string_view{line.begin() + line.find('=')+1, line.begin() + line.find(';')};
  auto ntax = int{};
  CHECK(absl::SimpleAtoi(ntax_sv, &ntax));
  CHECK(std::getline(is, line) && trim_nexus_line(line) == "Taxlabels");

  auto tip_names = std::vector<std::string>{};
  for (auto tip_index = 0; tip_index != ntax; ++tip_index) {
    CHECK(std::getline(is, line));
    auto label = trim_nexus_line(line);
    // Labels are quoted when needed; files written before quoting was introduced hold them verbatim
    auto name = std::string{label};
    if (label.starts_with('\'')) {
      try { name = parse_newick_label(label); } catch (const std::runtime_error&) {}
    }
    tip_names.push_back(std::move(name));
  }

  CHECK(std::getline(is, line) && trim_nexus_line(line) == ";");
  CHECK(std::getline(is, line) && trim_nexus_line(line) == "End;");
  while (std::getline(is, line) && trim_nexus_line(line) == "") {
    ;
  }
  CHECK(trim_nexus_line(line) == "Begin trees;");
  CHECK(std::getline(is, line) && trim_nexus_line(line) == "Translate");
  // Skip names, we already have them
  for (auto tip_index = 0; tip_index != ntax; ++tip_index) {
    CHECK(std::getline(is, line));
  }
  CHECK(std::getline(is, line) && trim_nexus_line(line) == ";");
  return tip_names;
}

}  // namespace

Beasty_trees_stream::Beasty_trees_stream(std::istream& is) : is_{&is} {
  tip_names_ = read_beasty_trees_header(is);
}

auto Beasty_trees_stream::next(std::int64_t& state, Phylo_tree& tree) -> bool {
  if (done_) { return false; }
  // newick_to_phylo_tree() expects 1-based tip indices
  auto one_based_names = std::vector<std::string>{};
  one_based_names.reserve(tip_names_.size() + 1);
  one_based_names.push_back("Tip indices are 1-based, not 0-based!");
  one_based_names.insert(one_based_names.end(), tip_names_.begin(), tip_names_.end());

  auto line = std::string{};
  while (std::getline(*is_, line)) {
    if (line == "End;") { break; }
    auto this_state = parse_beasty_tree_state(line);

    if (this_state < min_state_) {
      if (verbose_) {
        std::cerr << absl::StreamFormat("Ignoring state %d < %d (burn-in)", this_state, min_state_) << std::endl;
      }
      continue;
    }
    if ((this_state % every_) != 0) {
      if (verbose_) {
        std::cerr << absl::StreamFormat("Ignoring state %d (not a multiple of %d)", this_state, every_)
                  << std::endl;
      }
      continue;
    }
    if (verbose_) {
      std::cerr << absl::StreamFormat("Reading state %d", this_state) << std::endl;
    }
    auto tree_ss = std::stringstream{line.substr(line.find(" = ") + 3)};
    auto parser = Newick_parser{tree_ss};
    tree = newick_to_phylo_tree(parser.parse_tree(), one_based_names);
    state = this_state;
    return true;
  }
  done_ = true;
  return false;
}

auto scan_beasty_tree_states(std::istream& is) -> std::vector<std::int64_t> {
  read_beasty_trees_header(is);
  auto result = std::vector<std::int64_t>{};
  auto line = std::string{};
  while (std::getline(is, line)) {
    if (line == "End;") { break; }
    result.push_back(parse_beasty_tree_state(line));
  }
  return result;
}

auto read_beasty_trees(
    std::istream& is,
    std::int64_t min_state,
    std::int64_t every)
    -> std::map<std::int64_t, Phylo_tree> {

  auto stream = Beasty_trees_stream{is};
  stream.set_min_state(min_state);
  stream.set_every(every);
  stream.set_verbose(true);

  auto result = std::map<std::int64_t, Phylo_tree>{};
  auto state = std::int64_t{};
  auto tree = Phylo_tree{};
  while (stream.next(state, tree)) {
    result.insert({state, std::move(tree)});
  }
  return result;
}

static auto output_beast2_sequences(const Run& run, std::ostream& os) -> void {
  // Shared between BEAST2 2.6.2 and 2.7.7 exporters
  const auto& tree = run.tree();
  
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) {
      os << absl::StreamFormat("    <sequence id=\"seq_%s\" spec=\"Sequence\" taxon=\"%s\" totalcount=\"4\" value=\"",
                               tree.at(node).name,
                               tree.at(node).name);
      
      auto seq = view_of_sequence_at(tree, node);
      auto missing_sites = reconstruct_missing_sites_at(tree, node);
      
      auto missing_it = missing_sites.begin();
      auto in_missing = false;
      
      for (auto l = Site_index{0}; l != tree.num_sites(); ++l) {
        if (missing_it != missing_sites.end()) {
          const auto& [mi_start, mi_end] = *missing_it;
          if (not in_missing && l == mi_start) {
            in_missing = true;
          } else if (in_missing && l == mi_end) {
            in_missing = false;
            ++missing_it;
          }
        }
        
        if (in_missing) {
          os << 'N';
        } else {
          os << to_char(seq[l]);
        }
      }
      
      os << "\"/>\n";
    }
  }
}

namespace {

// The BEAST2 templates below are fixed BEAUti2 output: HKY85 with a sampled kappa and sampled
// frequencies, a free topology, and no node age calibrations.  Nothing in them is derived from the
// run's substitution model or calibrations, so a run configured differently would get an XML file
// describing a different model.  Rather than emit that file, the two BEAST2 exporters refuse; the
// BEAST X exporter does read the configuration (see export_beast_X_10_5_0_input).
auto check_beast_2_supports(const Run& run, std::string_view version) -> void {
  auto problems = std::vector<std::string>{};
  const auto& model = run.subst_model();

  if (model.grouping != Exchangeability_grouping::from_code("010010")) {
    problems.push_back(absl::StrFormat(
        "the BEAST2 %s template writes HKY85 (code 010010), but the run uses the code %s",
        version, model.grouping.code()));
  }
  if (model.frequency_mode != Frequency_mode::estimated) {
    problems.push_back(absl::StrFormat(
        "the BEAST2 %s template samples the stationary frequencies, but the run holds them (%s)",
        version, to_string(model.frequency_mode)));
  }
  if (not run.subst_exchangeability_move_enabled()) {
    problems.push_back(absl::StrFormat(
        "the BEAST2 %s template samples kappa, but the run holds the exchangeabilities fixed", version));
  }
  if (not run.subst_frequencies_move_enabled()) {
    problems.push_back(absl::StrFormat(
        "the BEAST2 %s template samples the frequencies, but the run holds them fixed", version));
  }
  if (not run.topology_moves_enabled()) {
    problems.push_back(absl::StrFormat(
        "the BEAST2 %s template samples the topology, but the run holds it fixed", version));
  }
  if (run.has_calibrations()) {
    problems.push_back(absl::StrFormat(
        "the BEAST2 %s template carries no node age calibrations, but the run has %d",
        version, run.calibrations().size()));
  }

  if (not problems.empty()) {
    throw Beast_export_error(absl::StrFormat(
        "The run cannot be expressed as a BEAST2 %s input file:\n  - %s\nExport to BEAST X instead "
        "with --v0-out-beast-version X-10.5.0, which does follow the run's substitution model, "
        "topology setting and calibrations.",
        version, absl::StrJoin(problems, "\n  - ")));
  }
}

}  // namespace

static auto export_beast_2_6_2_input(
    const Run& run,
    std::ostream& os,
    int64_t chain_length,
    int64_t log_every,
    int64_t tree_every)
    -> void {
  
  const auto& tree = run.tree();

  if (run.mpox_hack_enabled()) {
    throw Beast_export_error(
        "BEAST2 input XML generation is not supported when the APOBEC3 treatment (mpox) is enabled");
  }
  check_beast_2_supports(run, "2.6.2");
  
  os << absl::StreamFormat("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"no\"?>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("<!-- \n")
     << stamp_version_into_log_file{run}
     << absl::StreamFormat("-->\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("<!-- BEAST2 v2.6.2 input file, modelled on run analyzed in \n")
     << absl::StreamFormat("     LeMieux et al, \"Phylogenetic analysis of SARS-CoV-2 in Boston highlights\n")
     << absl::StreamFormat("     the impact of superspreading events\", Science 371, 588 (2021)\n")
     << absl::StreamFormat("     (https://dx.doi.org/10.1126/science.abe3261) -->\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("<!-- This template is essentially what comes out of BEAUti2 after loading\n")
     << absl::StreamFormat("     the input FASTA file and choosing the appropriate:\n")
     << absl::StreamFormat("     * date format (yyyy-M-dd, after last '|')\n")
     << absl::StreamFormat("     * site model (Gamma site model with 0 or 4 gamma categories, HKY subst model)\n")
     << absl::StreamFormat("     * clock model (strict)\n")
     << absl::StreamFormat("     * population prior (Coalescent Exponential Population)\n")
     << absl::StreamFormat("     [leaving all parameters in their default settings] -->\n")
     << absl::StreamFormat("\n");
  
  os << absl::StreamFormat("<beast beautitemplate='Standard' beautistatus='' namespace=\"beast.core:beast.evolution.alignment:beast.evolution.tree.coalescent:beast.core.util:beast.evolution.nuc:beast.evolution.operators:beast.evolution.sitemodel:beast.evolution.substitutionmodel:beast.evolution.likelihood\" required=\"\" version=\"2.6\">\n")
     << absl::StreamFormat("\n");

  // Sequence data
  os << absl::StreamFormat("  <data\n")
     << absl::StreamFormat("   id=\"input_alignment\"\n")
     << absl::StreamFormat("   spec=\"Alignment\"\n")
     << absl::StreamFormat("   name=\"alignment\">\n");
  output_beast2_sequences(run, os);
  os << absl::StreamFormat("  </data>\n")
     << absl::StreamFormat("\n");

  // Name aliases
  os << absl::StreamFormat("  <map name=\"Uniform\" >beast.math.distributions.Uniform</map>\n")
     << absl::StreamFormat("  <map name=\"Exponential\" >beast.math.distributions.Exponential</map>\n")
     << absl::StreamFormat("  <map name=\"LogNormal\" >beast.math.distributions.LogNormalDistributionModel</map>\n")
     << absl::StreamFormat("  <map name=\"Normal\" >beast.math.distributions.Normal</map>\n")
     << absl::StreamFormat("  <map name=\"Beta\" >beast.math.distributions.Beta</map>\n")
     << absl::StreamFormat("  <map name=\"Gamma\" >beast.math.distributions.Gamma</map>\n")
     << absl::StreamFormat("  <map name=\"LaplaceDistribution\" >beast.math.distributions.LaplaceDistribution</map>\n")
     << absl::StreamFormat("  <map name=\"prior\" >beast.math.distributions.Prior</map>\n")
     << absl::StreamFormat("  <map name=\"InverseGamma\" >beast.math.distributions.InverseGamma</map>\n")
     << absl::StreamFormat("  <map name=\"OneOnX\" >beast.math.distributions.OneOnX</map>\n")
     << absl::StreamFormat("\n");

  os << absl::StreamFormat("  <run id=\"mcmc\" spec=\"MCMC\" chainLength=\"%d\">\n",
                           chain_length)
     << absl::StreamFormat("    <state id=\"state\" spec=\"State\" storeEvery=\"5000\">\n")
     << absl::StreamFormat("      <tree id=\"Tree.t:input_alignment\" spec=\"beast.evolution.tree.Tree\" name=\"stateNode\">\n")
     << absl::StreamFormat("        <trait id=\"dateTrait.t:input_alignment\" spec=\"beast.evolution.tree.TraitSet\" dateFormat=\"yyyy-M-dd\" traitname=\"date\" value=\"");
  auto first = true;
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) {
      if (first) {
        first = false;
      } else {
        os << absl::StreamFormat(",");
      }
      os << absl::StreamFormat("%s=%s",
                               tree.at(node).name,
                               to_iso_date(0.5*(tree.at(node).t_min + tree.at(node).t_max)));
    }
  }
  os << absl::StreamFormat("\">\n")
     << absl::StreamFormat("        <taxa id=\"TaxonSet.input_alignment\" spec=\"TaxonSet\">\n")
     << absl::StreamFormat("          <alignment idref=\"input_alignment\"/>\n")
     << absl::StreamFormat("        </taxa>\n")
     << absl::StreamFormat("      </trait>\n")
     << absl::StreamFormat("      <taxonset idref=\"TaxonSet.input_alignment\"/>\n")
     << absl::StreamFormat("    </tree>\n")
     << absl::StreamFormat("\n");

  // Parameter definitions and initial values
  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("    <parameter id=\"clockRate.c:input_alignment\" spec=\"parameter.RealParameter\" name=\"stateNode\">1.0</parameter>\n");
  }
  if (run.alpha_move_enabled()) {
    os << absl::StreamFormat("    <parameter id=\"gammaShape.s:input_alignment\" spec=\"parameter.RealParameter\" name=\"stateNode\">1.0</parameter>\n");
  }
  os << absl::StreamFormat("    <parameter id=\"kappa.s:input_alignment\" spec=\"parameter.RealParameter\" lower=\"0.0\" name=\"stateNode\">2.0</parameter>\n");
  if (run.final_pop_size_move_enabled()) {
    os << absl::StreamFormat("    <parameter id=\"ePopSize.t:input_alignment\" spec=\"parameter.RealParameter\" name=\"stateNode\">0.3</parameter>\n");
  }
  if (run.pop_growth_rate_move_enabled()) {
    os << absl::StreamFormat("    <parameter id=\"growthRate.t:input_alignment\" spec=\"parameter.RealParameter\"");
    if (std::isfinite(run.pop_g_min())) { os << absl::StreamFormat(" lower=\"%g\"", run.pop_g_min() * 365.0); }
    if (std::isfinite(run.pop_g_max())) { os << absl::StreamFormat(" upper=\"%g\"", run.pop_g_max() * 365.0); }
    os << absl::StreamFormat(" name=\"stateNode\">3.0E-4</parameter>\n");
  }
  os << absl::StreamFormat("    <parameter id=\"freqParameter.s:input_alignment\" spec=\"parameter.RealParameter\" dimension=\"4\" lower=\"0.0\" name=\"stateNode\" upper=\"1.0\">0.25</parameter>")
     << absl::StreamFormat("  </state>\n")
     << absl::StreamFormat("\n");

  // Initial tree
  os << absl::StreamFormat("  <init id=\"RandomTree.t:input_alignment\" spec=\"beast.evolution.tree.RandomTree\" estimate=\"false\" initial=\"@Tree.t:input_alignment\" taxa=\"@input_alignment\">\n")
     << absl::StreamFormat("    <populationModel id=\"ConstantPopulation0.t:input_alignment\" spec=\"ConstantPopulation\">\n")
     << absl::StreamFormat("      <parameter id=\"randomPopSize.t:input_alignment\" spec=\"parameter.RealParameter\" name=\"popSize\">1.0</parameter>\n")
     << absl::StreamFormat("    </populationModel>\n")
     << absl::StreamFormat("  </init>\n")
     << absl::StreamFormat("\n");

  // Posterior components
  os << absl::StreamFormat("  <distribution id=\"posterior\" spec=\"util.CompoundDistribution\">\n")
     << absl::StreamFormat("    <distribution id=\"prior\" spec=\"util.CompoundDistribution\">\n");
  
  os << absl::StreamFormat("      <distribution id=\"Coalescent.t:input_alignment\" spec=\"Coalescent\">\n");

  const auto& pop_model = run.pop_model();
  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(run.pop_model());
    auto final_pop_size = exp_pop_model.pop_at_t0();
    auto pop_growth_rate = exp_pop_model.growth_rate();
    
    os << absl::StreamFormat("        <populationModel id=\"ExponentialGrowth.t:input_alignment\" spec=\"ExponentialGrowth\" growthRate=\"%s\" popSize=\"%s\"/>\n",
                             
                             run.pop_growth_rate_move_enabled()
                             ? "@growthRate.t:input_alignment"                // infer vs...
                             : absl::StrFormat("%g", pop_growth_rate*365.0),  // ...fixed, per year!
                             
                             run.final_pop_size_move_enabled()
                             ? "@ePopSize.t:input_alignment"                 // infer vs...
                             : absl::StrFormat("%g", final_pop_size/365.0)   // ...fixed, per year!
                             
                             );
    
  } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
    // Make invalid XML tag on purpose to stop this BEAST2 XML file from running (with God knows what population model...)
    throw Beast_export_error(
        "BEAST2 does not implement a Skygrid model, so a Skygrid run has no BEAST2 input file.  "
        "Export to BEAST X instead with --v0-out-beast-version X-10.5.0");
    
  } else {
    throw Beast_export_error(absl::StrFormat(
        "BEAST2 input XML generation is not supported for the population model '%s'",
        typeid(pop_model).name()));
  }
  
  os << absl::StreamFormat("        <treeIntervals id=\"TreeIntervals.t:input_alignment\" spec=\"TreeIntervals\" tree=\"@Tree.t:input_alignment\"/>\n")
     << absl::StreamFormat("      </distribution>\n");

  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("      <prior id=\"ClockPrior.c:input_alignment\" name=\"distribution\" x=\"@clockRate.c:input_alignment\">\n");
    if (run.mu_prior_alpha() != 1.0 || run.mu_prior_beta() != 0.0) {
      os << absl::StreamFormat("        <Gamma id=\"Gamma.clockRate\" name=\"distr\" mode=\"ShapeRate\">\n")
         << absl::StreamFormat("          <parameter id=\"RealParameter.clockRate.alpha\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"alpha\">%g</parameter>\n",
                               run.mu_prior_alpha())
         << absl::StreamFormat("          <parameter id=\"RealParameter.clockRate.beta\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"beta\">%g</parameter>\n",
                               run.mu_prior_beta() / 365.0)
         << absl::StreamFormat("        </Gamma>\n");
    } else {
      os << absl::StreamFormat("        <Uniform id=\"Uniform.0\" name=\"distr\" upper=\"Infinity\"/>\n");
    }
    os << absl::StreamFormat("      </prior>\n");
  }

  if (run.final_pop_size_move_enabled()) {
    if (run.pop_inv_n0_prior_alpha() != 0.0 || run.pop_inv_n0_prior_beta() != 0.0) {
      os << absl::StreamFormat("      <prior id=\"ePopSizePrior.t:input_alignment\" name=\"distribution\" x=\"@ePopSize.t:input_alignment\">\n")
         << absl::StreamFormat("        <InverseGamma id=\"InverseGamma.popSize\" name=\"distr\">\n")
         << absl::StreamFormat("          <parameter id=\"RealParameter.popSize.alpha\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"alpha\">%g</parameter>\n",
                               run.pop_inv_n0_prior_alpha())
         << absl::StreamFormat("          <parameter id=\"RealParameter.popSize.beta\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"beta\">%g</parameter>\n",
                               run.pop_inv_n0_prior_beta() / 365.0)
         << absl::StreamFormat("        </InverseGamma>\n")
         << absl::StreamFormat("      </prior>\n");
    } else {
      os << absl::StreamFormat("      <prior id=\"ePopSizePrior.t:input_alignment\" name=\"distribution\" x=\"@ePopSize.t:input_alignment\">\n")
         << absl::StreamFormat("        <OneOnX id=\"OneOnX.1\" name=\"distr\"/>\n")
         << absl::StreamFormat("      </prior>\n");
    }
  }

  os << absl::StreamFormat("      <prior id=\"FrequenciesPrior.s:input_alignment\" name=\"distribution\" x=\"@freqParameter.s:input_alignment\">\n")
     << absl::StreamFormat("        <Uniform id=\"Uniform.3\" name=\"distr\"/>\n")
     << absl::StreamFormat("      </prior>\n");

  if (run.alpha_move_enabled()) {
    auto alpha_mean = 1.0;
    os << absl::StreamFormat("      <prior id=\"GammaShapePrior.s:input_alignment\" name=\"distribution\" x=\"@gammaShape.s:input_alignment\">\n")
       << absl::StreamFormat("        <Exponential id=\"Exponential.0\" name=\"distr\">\n")
       << absl::StreamFormat("          <parameter id=\"RealParameter.0\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"mean\">%g</parameter>\n",
                             alpha_mean)
       << absl::StreamFormat("        </Exponential>\n")
       << absl::StreamFormat("      </prior>\n");
  }

  if (run.pop_growth_rate_move_enabled()) {
    auto growth_rate_mu = run.pop_g_prior_mu() * 365.0;    // convert to per year
    auto growth_rate_scale = run.pop_g_prior_scale() * 365.0;  // convert to per year
    os << absl::StreamFormat("      <prior id=\"GrowthRatePrior.t:input_alignment\" name=\"distribution\" x=\"@growthRate.t:input_alignment\">\n")
       << absl::StreamFormat("        <LaplaceDistribution id=\"LaplaceDistribution.0\" name=\"distr\">\n")
       << absl::StreamFormat("          <parameter id=\"RealParameter.3\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"mu\">%g</parameter>\n",
                             growth_rate_mu)
       << absl::StreamFormat("          <parameter id=\"RealParameter.4\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"scale\">%g</parameter>\n",
                             growth_rate_scale)
       << absl::StreamFormat("        </LaplaceDistribution>\n")
       << absl::StreamFormat("      </prior>\n");
  }

  auto log_kappa_mu = 1.0;  // these defaults come from BEAUti2
  auto log_kappa_sigma = 1.25;  // these defaults come from BEAUti2
  os << absl::StreamFormat("      <prior id=\"KappaPrior.s:input_alignment\" name=\"distribution\" x=\"@kappa.s:input_alignment\">\n")
     << absl::StreamFormat("        <LogNormal id=\"LogNormalDistributionModel.0\" name=\"distr\">\n")
     << absl::StreamFormat("          <parameter id=\"RealParameter.1\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"M\">%g</parameter>\n",
                           log_kappa_mu)
     << absl::StreamFormat("          <parameter id=\"RealParameter.2\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"S\">%g</parameter>\n",
                           log_kappa_sigma)
     << absl::StreamFormat("        </LogNormal>\n")
     << absl::StreamFormat("      </prior>\n");

  // Tip-date sampling (prior)
  // See https://www.beast2.org/2015/06/09/sampling-tip-dates.html
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
      os << absl::StreamFormat("      <distribution id=\"tip-dist.%s\" spec=\"beast.math.distributions.MRCAPrior\" tipsonly=\"true\" tree=\"@Tree.t:input_alignment\">\n",
                               tree.at(node).name)
         << absl::StreamFormat("        <taxonset id=\"tip-taxonset.%s\" spec=\"TaxonSet\">\n",
                               tree.at(node).name)
         << absl::StreamFormat("          <taxon id=\"%s\" spec=\"Taxon\"/>\n",
                               tree.at(node).name)
         << absl::StreamFormat("        </taxonset>\n")
          
          // NOTE: %.5f formatting vs %g is essential to not lose precision
          // (counterexample: 2014-05-26, 2014-05-27 and 2014-05-28 all turn to 2014.4 under %g)
         << absl::StreamFormat("        <Uniform id=\"tip-uniform.%s\" name=\"distr\" lower=\"%.5f\" upper=\"%.5f\"/>\n",
                               tree.at(node).name,
                               to_linear_year(tree.at(node).t_min),
                               to_linear_year(tree.at(node).t_max))
         << absl::StreamFormat("      </distribution>\n");
    }
  }
  
  os << absl::StreamFormat("    </distribution>\n");

  os << absl::StreamFormat("    <distribution id=\"likelihood\" spec=\"util.CompoundDistribution\" useThreads=\"true\">\n")
     << absl::StreamFormat("      <distribution id=\"treeLikelihood.input_alignment\" spec=\"ThreadedTreeLikelihood\" data=\"@input_alignment\" tree=\"@Tree.t:input_alignment\">\n");
  if (run.alpha_move_enabled()) {
    os << absl::StreamFormat("        <siteModel id=\"SiteModel.s:input_alignment\" spec=\"SiteModel\" gammaCategoryCount=\"4\" shape=\"@gammaShape.s:input_alignment\">\n");
  } else {
    os << absl::StreamFormat("        <siteModel id=\"SiteModel.s:input_alignment\" spec=\"SiteModel\" gammaCategoryCount=\"0\">\n");
  }
  os << absl::StreamFormat("          <parameter id=\"mutationRate.s:input_alignment\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"mutationRate\">1.0</parameter>\n")  // Starting value
     << absl::StreamFormat("          <parameter id=\"proportionInvariant.s:input_alignment\" spec=\"parameter.RealParameter\" estimate=\"false\" lower=\"0.0\" name=\"proportionInvariant\" upper=\"1.0\">0.0</parameter>\n")
     << absl::StreamFormat("          <substModel id=\"hky.s:input_alignment\" spec=\"HKY\" kappa=\"@kappa.s:input_alignment\">\n")
     << absl::StreamFormat("            <frequencies id=\"estimatedFreqs.s:input_alignment\" spec=\"Frequencies\" frequencies=\"@freqParameter.s:input_alignment\"/>\n")
     << absl::StreamFormat("          </substModel>\n")
     << absl::StreamFormat("        </siteModel>\n")
     << absl::StreamFormat("        <branchRateModel id=\"StrictClock.c:input_alignment\" spec=\"beast.evolution.branchratemodel.StrictClockModel\" clock.rate=\"%s\"/>\n",
                           run.mu_move_enabled()
                           ? "@clockRate.c:input_alignment"          // infer vs...
                           : absl::StrFormat("%g", run.mu()*365.0))  // ...fixed, per year!
     << absl::StreamFormat("      </distribution>\n")  // treeLikelihood
     << absl::StreamFormat("    </distribution>\n")  // likelihood
     << absl::StreamFormat("  </distribution>\n")  // posterior
     << absl::StreamFormat("\n");

  // Operators
  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("  <operator id=\"StrictClockRateScaler.c:input_alignment\" spec=\"ScaleOperator\" parameter=\"@clockRate.c:input_alignment\" scaleFactor=\"0.75\" weight=\"3.0\"/>\n")
       << absl::StreamFormat("  <operator id=\"strictClockUpDownOperator.c:input_alignment\" spec=\"UpDownOperator\" scaleFactor=\"0.75\" weight=\"3.0\">\n")
       << absl::StreamFormat("    <up idref=\"clockRate.c:input_alignment\"/>\n")
       << absl::StreamFormat("    <down idref=\"Tree.t:input_alignment\"/>\n")
       << absl::StreamFormat("  </operator>\n");
  }

  if (run.alpha_move_enabled()) {
    os << absl::StreamFormat("  <operator id=\"gammaShapeScaler.s:input_alignment\" spec=\"ScaleOperator\" parameter=\"@gammaShape.s:input_alignment\" scaleFactor=\"0.5\" weight=\"0.1\"/>\n");
  }

  os << absl::StreamFormat("  <operator id=\"KappaScaler.s:input_alignment\" spec=\"ScaleOperator\" parameter=\"@kappa.s:input_alignment\" scaleFactor=\"0.5\" weight=\"0.1\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialTreeScaler.t:input_alignment\" spec=\"ScaleOperator\" scaleFactor=\"0.5\" tree=\"@Tree.t:input_alignment\" weight=\"3.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialTreeRootScaler.t:input_alignment\" spec=\"ScaleOperator\" rootOnly=\"true\" scaleFactor=\"0.5\" tree=\"@Tree.t:input_alignment\" weight=\"3.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialUniformOperator.t:input_alignment\" spec=\"Uniform\" tree=\"@Tree.t:input_alignment\" weight=\"30.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialSubtreeSlide.t:input_alignment\" spec=\"SubtreeSlide\" tree=\"@Tree.t:input_alignment\" weight=\"15.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialNarrow.t:input_alignment\" spec=\"Exchange\" tree=\"@Tree.t:input_alignment\" weight=\"15.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialWide.t:input_alignment\" spec=\"Exchange\" isNarrow=\"false\" tree=\"@Tree.t:input_alignment\" weight=\"3.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialWilsonBalding.t:input_alignment\" spec=\"WilsonBalding\" tree=\"@Tree.t:input_alignment\" weight=\"3.0\"/>\n");
  
  if (run.final_pop_size_move_enabled()) {
    os << absl::StreamFormat("  <operator id=\"ePopSizeScaler.t:input_alignment\" spec=\"ScaleOperator\" parameter=\"@ePopSize.t:input_alignment\" scaleFactor=\"0.75\" weight=\"3.0\"/>\n");
  }

  if (run.pop_growth_rate_move_enabled()) {
    os << absl::StreamFormat("  <operator id=\"GrowthRateRandomWalk.t:input_alignment\" spec=\"RealRandomWalkOperator\" parameter=\"@growthRate.t:input_alignment\" weight=\"3.0\" windowSize=\"1.0\"/>\n");
  }

  os << absl::StreamFormat("  <operator id=\"FrequenciesExchanger.s:input_alignment\" spec=\"DeltaExchangeOperator\" delta=\"0.01\" weight=\"0.1\">\n")
     << absl::StreamFormat("    <parameter idref=\"freqParameter.s:input_alignment\"/>\n")
     << absl::StreamFormat("  </operator>\n");

  // Tip-date sampling (operators)
  auto num_uncertain_tips = 0;
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
      ++num_uncertain_tips;
    }
  }
  if (num_uncertain_tips > 0) {
    auto tot_weight_tip_date_sampling = 10.0;
    auto per_tip_weight_tip_date_sampling = tot_weight_tip_date_sampling / num_uncertain_tips;
    auto max_tip_date_sampling_window_size = 1.0 / (tree.num_sites()*run.mu()*365.0);
    // ^^ max chosen so that a branch ending at a tip with a fixed number of mutations is rarely
    //    overstretched or overcompressed
    
    for (const auto& node : index_order_traversal(tree)) {
      if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
        auto window_size = std::min(max_tip_date_sampling_window_size,
                                    double{tree.at(node).t_max - tree.at(node).t_min} / 4);
        os << absl::StreamFormat("  <operator id=\"tip-operator.%s\" windowSize=\"%g\" spec=\"TipDatesRandomWalker\" taxonset=\"@tip-taxonset.%s\" tree=\"@Tree.t:input_alignment\" weight=\"%g\"/>\n",
                                 tree.at(node).name,
                                 window_size,
                                 tree.at(node).name,
                                 per_tip_weight_tip_date_sampling);
      }
    }
  }
  
  os << absl::StreamFormat("\n");

  // Loggers
  os << absl::StreamFormat("  <logger id=\"tracelog\" spec=\"Logger\" fileName=\"output.log\" logEvery=\"%d\" model=\"@posterior\">\n",
                           log_every)
     << absl::StreamFormat("    <log idref=\"posterior\"/>\n")
     << absl::StreamFormat("    <log idref=\"likelihood\"/>\n")
     << absl::StreamFormat("    <log idref=\"prior\"/>\n")
     << absl::StreamFormat("    <log idref=\"treeLikelihood.input_alignment\"/>\n")
     << absl::StreamFormat("    <log id=\"TreeHeight.t:input_alignment\" spec=\"beast.evolution.tree.TreeHeightLogger\" tree=\"@Tree.t:input_alignment\"/>\n");
  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("    <log idref=\"clockRate.c:input_alignment\"/>\n");
  }
  if (run.alpha_move_enabled()) {
    os << absl::StreamFormat("    <log idref=\"gammaShape.s:input_alignment\"/>\n");
  }
  os << absl::StreamFormat("    <log idref=\"kappa.s:input_alignment\"/>\n")
     << absl::StreamFormat("    <log idref=\"Coalescent.t:input_alignment\"/>\n");
  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    if (run.final_pop_size_move_enabled()) {
      os << absl::StreamFormat("    <log idref=\"ePopSize.t:input_alignment\"/>\n");
    }
    if (run.pop_growth_rate_move_enabled()) {
      os << absl::StreamFormat("    <log idref=\"growthRate.t:input_alignment\"/>\n");
    }
  }
  os << absl::StreamFormat("    <log idref=\"freqParameter.s:input_alignment\"/>\n");
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
      os << absl::StreamFormat("    <log idref=\"tip-dist.%s\"/>\n",
                               tree.at(node).name);
    }
  }
  os << absl::StreamFormat("  </logger>\n")
     << absl::StreamFormat("\n");
  
  os << absl::StreamFormat("  <logger id=\"screenlog\" spec=\"Logger\" logEvery=\"1000\">\n")
     << absl::StreamFormat("    <log idref=\"posterior\"/>\n")
     << absl::StreamFormat("    <log idref=\"likelihood\"/>\n")
     << absl::StreamFormat("    <log idref=\"prior\"/>\n")
     << absl::StreamFormat("  </logger>\n")
     << absl::StreamFormat("\n");

  os << absl::StreamFormat("  <logger id=\"treelog.t:input_alignment\" spec=\"Logger\" fileName=\"output.trees\" logEvery=\"%d\" mode=\"tree\">\n",
                           tree_every)
     << absl::StreamFormat("    <log id=\"TreeWithMetaDataLogger.t:input_alignment\" spec=\"beast.evolution.tree.TreeWithMetaDataLogger\" tree=\"@Tree.t:input_alignment\"/>\n")
     << absl::StreamFormat("  </logger>\n")
     << absl::StreamFormat("\n");
  
  os << absl::StreamFormat("  <operatorschedule id=\"OperatorSchedule\" spec=\"OperatorSchedule\"/>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("</run>\n")
     << absl::StreamFormat("</beast>\n");
}

static auto export_beast_2_7_7_input(
    const Run& run,
    std::ostream& os,
    int64_t chain_length,
    int64_t log_every,
    int64_t tree_every)
    -> void {
  
  const auto& tree = run.tree();

  if (run.mpox_hack_enabled()) {
    throw Beast_export_error(
        "BEAST2 input XML generation is not supported when the APOBEC3 treatment (mpox) is enabled");
  }
  check_beast_2_supports(run, "2.7.7");
  
  os << absl::StreamFormat("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"no\"?>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("<!-- \n")
     << stamp_version_into_log_file{run}
     << absl::StreamFormat("-->\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("<!-- BEAST2 v2.7.7 input file, modelled on run analyzed in \n")
     << absl::StreamFormat("     LeMieux et al, \"Phylogenetic analysis of SARS-CoV-2 in Boston highlights\n")
     << absl::StreamFormat("     the impact of superspreading events\", Science 371, 588 (2021)\n")
     << absl::StreamFormat("     (https://dx.doi.org/10.1126/science.abe3261) -->\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("<!-- This template is essentially what comes out of BEAUti2 after loading\n")
     << absl::StreamFormat("     the input FASTA file and choosing the appropriate:\n")
     << absl::StreamFormat("     * date format (yyyy-M-dd, after last '|')\n")
     << absl::StreamFormat("     * site model (Gamma site model with 0 or 4 gamma categories, HKY subst model)\n")
     << absl::StreamFormat("     * clock model (strict)\n")
     << absl::StreamFormat("     * population prior (Coalescent Exponential Population)\n")
     << absl::StreamFormat("     [leaving all parameters in their default settings] \n")
     << absl::StreamFormat("     * There are a few other subtle adjustments to match the BEAST2 2.6.2 default \n")
     << absl::StreamFormat("       posterior on which Delphy is based, e.g., \n")
     << absl::StreamFormat("       - no lower bound on gammaShape vs 0.1 in BEAST2 2.7.7\n")
     << absl::StreamFormat("       - exponential pop growth rate Laplace prior scale is 30.701135, not 0.5")
     << absl::StreamFormat("     -->\n")
     << absl::StreamFormat("\n");
  
  os << absl::StreamFormat("<beast beautitemplate='Standard' beautistatus='' namespace=\"beast.core:beast.evolution.alignment:beast.evolution.tree.coalescent:beast.core.util:beast.evolution.nuc:beast.evolution.operators:beast.evolution.sitemodel:beast.evolution.substitutionmodel:beast.base.evolution.alignment:beast.pkgmgmt:beast.base.core:beast.base.inference:beast.base.evolution.tree.coalescent:beast.pkgmgmt:beast.base.core:beast.base.inference.util:beast.evolution.nuc:beast.base.evolution.operator:beast.base.inference.operator:beast.base.evolution.sitemodel:beast.base.evolution.substitutionmodel:beast.base.evolution.likelihood\" required=\"BEAST.base v2.7.7\" version=\"2.7\">\n")
     << absl::StreamFormat("\n");

  // Sequence data
  os << absl::StreamFormat("  <data\n")
     << absl::StreamFormat("   id=\"input_alignment\"\n")
     << absl::StreamFormat("   spec=\"Alignment\"\n")
     << absl::StreamFormat("   name=\"alignment\">\n");
  output_beast2_sequences(run, os);
  os << absl::StreamFormat("  </data>\n")
     << absl::StreamFormat("\n");

  // Name aliases
  os << absl::StreamFormat("  <map name=\"Uniform\" >beast.base.inference.distribution.Uniform</map>\n")
     << absl::StreamFormat("  <map name=\"Exponential\" >beast.base.inference.distribution.Exponential</map>\n")
     << absl::StreamFormat("  <map name=\"LogNormal\" >beast.base.inference.distribution.LogNormalDistributionModel</map>\n")
     << absl::StreamFormat("  <map name=\"Normal\" >beast.base.inference.distribution.Normal</map>\n")
     << absl::StreamFormat("  <map name=\"Beta\" >beast.base.inference.distribution.Beta</map>\n")
     << absl::StreamFormat("  <map name=\"Gamma\" >beast.base.inference.distribution.Gamma</map>\n")
     << absl::StreamFormat("  <map name=\"LaplaceDistribution\" >beast.base.inference.distribution.LaplaceDistribution</map>\n")
     << absl::StreamFormat("  <map name=\"prior\" >beast.base.inference.distribution.Prior</map>\n")
     << absl::StreamFormat("  <map name=\"InverseGamma\" >beast.base.inference.distribution.InverseGamma</map>\n")
     << absl::StreamFormat("  <map name=\"OneOnX\" >beast.base.inference.distribution.OneOnX</map>\n")
     << absl::StreamFormat("\n");

  os << absl::StreamFormat("  <run id=\"mcmc\" spec=\"MCMC\" chainLength=\"%d\">\n",
                           chain_length)
     << absl::StreamFormat("    <state id=\"state\" spec=\"State\" storeEvery=\"5000\">\n")
     << absl::StreamFormat("      <tree id=\"Tree.t:input_alignment\" spec=\"beast.base.evolution.tree.Tree\" name=\"stateNode\">\n")
     << absl::StreamFormat("        <trait id=\"dateTrait.t:input_alignment\" spec=\"beast.base.evolution.tree.TraitSet\" dateFormat=\"yyyy-M-dd\" traitname=\"date\" value=\"");
  auto first = true;
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) {
      if (first) {
        first = false;
      } else {
        os << absl::StreamFormat(",");
      }
      os << absl::StreamFormat("%s=%s",
                               tree.at(node).name,
                               to_iso_date(0.5*(tree.at(node).t_min + tree.at(node).t_max)));
    }
  }
  os << absl::StreamFormat("\">\n")
     << absl::StreamFormat("        <taxa id=\"TaxonSet.input_alignment\" spec=\"TaxonSet\">\n")
     << absl::StreamFormat("          <alignment idref=\"input_alignment\"/>\n")
     << absl::StreamFormat("        </taxa>\n")
     << absl::StreamFormat("      </trait>\n")
     << absl::StreamFormat("      <taxonset idref=\"TaxonSet.input_alignment\"/>\n")
     << absl::StreamFormat("    </tree>\n")
     << absl::StreamFormat("\n");

  // Parameter definitions and initial values
  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("    <parameter id=\"clockRate.c:input_alignment\" spec=\"parameter.RealParameter\" lower=\"0.0\" name=\"stateNode\">1.0</parameter>\n");
  }
  if (run.alpha_move_enabled()) {
    // NOTE: BEAST2 2.6.2 didn't set a lower bound on gammaShape, and neither does Delphy.  BEAST2 2.7.7 by default sets a lower bound of 0.1
    os << absl::StreamFormat("    <parameter id=\"gammaShape.s:input_alignment\" spec=\"parameter.RealParameter\" name=\"stateNode\">1.0</parameter>\n");
  }
  os << absl::StreamFormat("    <parameter id=\"kappa.s:input_alignment\" spec=\"parameter.RealParameter\" lower=\"0.0\" name=\"stateNode\">2.0</parameter>\n");
  if (run.final_pop_size_move_enabled()) {
    os << absl::StreamFormat("    <parameter id=\"ePopSize.t:input_alignment\" spec=\"parameter.RealParameter\" lower=\"0.0\" name=\"stateNode\">0.3</parameter>\n");
  }
  if (run.pop_growth_rate_move_enabled()) {
    os << absl::StreamFormat("    <parameter id=\"growthRate.t:input_alignment\" spec=\"parameter.RealParameter\"");
    if (std::isfinite(run.pop_g_min())) { os << absl::StreamFormat(" lower=\"%g\"", run.pop_g_min() * 365.0); }
    if (std::isfinite(run.pop_g_max())) { os << absl::StreamFormat(" upper=\"%g\"", run.pop_g_max() * 365.0); }
    os << absl::StreamFormat(" name=\"stateNode\">3.0E-4</parameter>\n");
  }
  os << absl::StreamFormat("    <parameter id=\"freqParameter.s:input_alignment\" spec=\"parameter.RealParameter\" dimension=\"4\" lower=\"0.0\" name=\"stateNode\" upper=\"1.0\">0.25</parameter>")
     << absl::StreamFormat("  </state>\n")
     << absl::StreamFormat("\n");

  // Initial tree
  os << absl::StreamFormat("  <init id=\"RandomTree.t:input_alignment\" spec=\"RandomTree\" estimate=\"false\" initial=\"@Tree.t:input_alignment\" taxa=\"@input_alignment\">\n")
     << absl::StreamFormat("    <populationModel id=\"ConstantPopulation0.t:input_alignment\" spec=\"ConstantPopulation\">\n")
     << absl::StreamFormat("      <parameter id=\"randomPopSize.t:input_alignment\" spec=\"parameter.RealParameter\" name=\"popSize\">1.0</parameter>\n")
     << absl::StreamFormat("    </populationModel>\n")
     << absl::StreamFormat("  </init>\n")
     << absl::StreamFormat("\n");

  // Posterior components
  os << absl::StreamFormat("  <distribution id=\"posterior\" spec=\"CompoundDistribution\">\n")
     << absl::StreamFormat("    <distribution id=\"prior\" spec=\"CompoundDistribution\">\n");
  
  os << absl::StreamFormat("      <distribution id=\"Coalescent.t:input_alignment\" spec=\"Coalescent\">\n");

  const auto& pop_model = run.pop_model();
  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(run.pop_model());
    auto final_pop_size = exp_pop_model.pop_at_t0();
    auto pop_growth_rate = exp_pop_model.growth_rate();
    
    os << absl::StreamFormat("        <populationModel id=\"ExponentialGrowth.t:input_alignment\" spec=\"ExponentialGrowth\" growthRate=\"%s\" popSize=\"%s\"/>\n",
                             
                             run.pop_growth_rate_move_enabled()
                             ? "@growthRate.t:input_alignment"                // infer vs...
                             : absl::StrFormat("%g", pop_growth_rate*365.0),  // ...fixed, per year!
                             
                             run.final_pop_size_move_enabled()
                             ? "@ePopSize.t:input_alignment"                 // infer vs...
                             : absl::StrFormat("%g", final_pop_size/365.0)   // ...fixed, per year!
                             
                             );
    
  } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
    // Make invalid XML tag on purpose to stop this BEAST2 XML file from running (with God knows what population model...)
    throw Beast_export_error(
        "BEAST2 does not implement a Skygrid model, so a Skygrid run has no BEAST2 input file.  "
        "Export to BEAST X instead with --v0-out-beast-version X-10.5.0");
    
  } else {
    throw Beast_export_error(absl::StrFormat(
        "BEAST2 input XML generation is not supported for the population model '%s'",
        typeid(pop_model).name()));
  }
  
  os << absl::StreamFormat("        <treeIntervals id=\"TreeIntervals.t:input_alignment\" spec=\"beast.base.evolution.tree.TreeIntervals\" tree=\"@Tree.t:input_alignment\"/>\n")
     << absl::StreamFormat("      </distribution>\n");

  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("      <prior id=\"ClockPrior.c:input_alignment\" name=\"distribution\" x=\"@clockRate.c:input_alignment\">\n");
    if (run.mu_prior_alpha() != 1.0 || run.mu_prior_beta() != 0.0) {
      os << absl::StreamFormat("        <Gamma id=\"Gamma.clockRate\" name=\"distr\" mode=\"ShapeRate\">\n")
         << absl::StreamFormat("          <parameter id=\"RealParameter.clockRate.alpha\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"alpha\">%g</parameter>\n",
                               run.mu_prior_alpha())
         << absl::StreamFormat("          <parameter id=\"RealParameter.clockRate.beta\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"beta\">%g</parameter>\n",
                               run.mu_prior_beta() / 365.0)
         << absl::StreamFormat("        </Gamma>\n");
    } else {
      os << absl::StreamFormat("        <Uniform id=\"Uniform.0\" name=\"distr\" upper=\"Infinity\"/>\n");
    }
    os << absl::StreamFormat("      </prior>\n");
  }

  if (run.final_pop_size_move_enabled()) {
    if (run.pop_inv_n0_prior_alpha() != 0.0 || run.pop_inv_n0_prior_beta() != 0.0) {
      os << absl::StreamFormat("      <prior id=\"ePopSizePrior.t:input_alignment\" name=\"distribution\" x=\"@ePopSize.t:input_alignment\">\n")
         << absl::StreamFormat("        <InverseGamma id=\"InverseGamma.popSize\" name=\"distr\">\n")
         << absl::StreamFormat("          <parameter id=\"RealParameter.popSize.alpha\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"alpha\">%g</parameter>\n",
                               run.pop_inv_n0_prior_alpha())
         << absl::StreamFormat("          <parameter id=\"RealParameter.popSize.beta\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"beta\">%g</parameter>\n",
                               run.pop_inv_n0_prior_beta() / 365.0)
         << absl::StreamFormat("        </InverseGamma>\n")
         << absl::StreamFormat("      </prior>\n");
    } else {
      os << absl::StreamFormat("      <prior id=\"ePopSizePrior.t:input_alignment\" name=\"distribution\" x=\"@ePopSize.t:input_alignment\">\n")
         << absl::StreamFormat("        <OneOnX id=\"OneOnX.1\" name=\"distr\"/>\n")
         << absl::StreamFormat("      </prior>\n");
    }
  }

  os << absl::StreamFormat("      <prior id=\"FrequenciesPrior.s:input_alignment\" name=\"distribution\" x=\"@freqParameter.s:input_alignment\">\n")
     << absl::StreamFormat("        <distr id=\"Dirichlet.0\" spec=\"distribution.Dirichlet\">\n")
     << absl::StreamFormat("          <parameter id=\"RealParameter.5\" spec=\"parameter.RealParameter\" dimension=\"4\" estimate=\"false\" name=\"alpha\">4.0 4.0 4.0 4.0</parameter>\n")
     << absl::StreamFormat("        </distr>\n")
     << absl::StreamFormat("      </prior>\n");

  if (run.alpha_move_enabled()) {
    auto alpha_mean = 1.0;
    os << absl::StreamFormat("      <prior id=\"GammaShapePrior.s:input_alignment\" name=\"distribution\" x=\"@gammaShape.s:input_alignment\">\n")
       << absl::StreamFormat("        <Exponential id=\"Exponential.0\" name=\"distr\">\n")
       << absl::StreamFormat("          <parameter id=\"RealParameter.0\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"mean\">%g</parameter>\n",
                             alpha_mean)
       << absl::StreamFormat("        </Exponential>\n")
       << absl::StreamFormat("      </prior>\n");
  }

  if (run.pop_growth_rate_move_enabled()) {
    auto growth_rate_mu = run.pop_g_prior_mu() * 365.0;    // convert to per year
    auto growth_rate_scale = run.pop_g_prior_scale() * 365.0;  // convert to per year
    // Note: BEAUti2 2.7.7's default Laplace scale for growth rate is 0.5, not 30.701135.
    // We emit whatever value the user configured (default: 30.701135, matching BEAUti2 2.6.2).
    os << absl::StreamFormat("      <prior id=\"GrowthRatePrior.t:input_alignment\" name=\"distribution\" x=\"@growthRate.t:input_alignment\">\n")
       << absl::StreamFormat("        <LaplaceDistribution id=\"LaplaceDistribution.0\" name=\"distr\">\n")
       << absl::StreamFormat("          <parameter id=\"RealParameter.3\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"mu\">%g</parameter>\n",
                             growth_rate_mu)
       << absl::StreamFormat("          <parameter id=\"RealParameter.4\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"scale\">%g</parameter>\n",
                             growth_rate_scale)
       << absl::StreamFormat("        </LaplaceDistribution>\n")
       << absl::StreamFormat("      </prior>\n");
  }

  auto log_kappa_mu = 1.0;  // these defaults come from BEAUti2
  auto log_kappa_sigma = 1.25;  // these defaults come from BEAUti2
  os << absl::StreamFormat("      <prior id=\"KappaPrior.s:input_alignment\" name=\"distribution\" x=\"@kappa.s:input_alignment\">\n")
     << absl::StreamFormat("        <LogNormal id=\"LogNormalDistributionModel.0\" name=\"distr\">\n")
     << absl::StreamFormat("          <parameter id=\"RealParameter.1\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"M\">%g</parameter>\n",
                           log_kappa_mu)
     << absl::StreamFormat("          <parameter id=\"RealParameter.2\" spec=\"parameter.RealParameter\" estimate=\"false\" name=\"S\">%g</parameter>\n",
                           log_kappa_sigma)
     << absl::StreamFormat("        </LogNormal>\n")
     << absl::StreamFormat("      </prior>\n");

  // Tip-date sampling (prior)
  // See https://www.beast2.org/2015/06/09/sampling-tip-dates.html
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
      os << absl::StreamFormat("      <distribution id=\"tip-dist.%s\" spec=\"beast.base.evolution.tree.MRCAPrior\" tipsonly=\"true\" tree=\"@Tree.t:input_alignment\">\n",
                               tree.at(node).name)
         << absl::StreamFormat("        <taxonset id=\"tip-taxonset.%s\" spec=\"TaxonSet\">\n",
                               tree.at(node).name)
         << absl::StreamFormat("          <taxon id=\"%s\" spec=\"Taxon\"/>\n",
                               tree.at(node).name)
         << absl::StreamFormat("        </taxonset>\n")
          
          // NOTE: %.5f formatting vs %g is essential to not lose precision
          // (counterexample: 2014-05-26, 2014-05-27 and 2014-05-28 all turn to 2014.4 under %g)
         << absl::StreamFormat("        <Uniform id=\"tip-uniform.%s\" name=\"distr\" lower=\"%.5f\" upper=\"%.5f\"/>\n",
                               tree.at(node).name,
                               to_linear_year(tree.at(node).t_min),
                               to_linear_year(tree.at(node).t_max))
         << absl::StreamFormat("      </distribution>\n");
    }
  }
  
  os << absl::StreamFormat("    </distribution>\n");

  os << absl::StreamFormat("    <distribution id=\"likelihood\" spec=\"CompoundDistribution\" useThreads=\"true\">\n")
     << absl::StreamFormat("      <distribution id=\"treeLikelihood.input_alignment\" spec=\"ThreadedTreeLikelihood\" data=\"@input_alignment\" tree=\"@Tree.t:input_alignment\">\n");
  if (run.alpha_move_enabled()) {
    os << absl::StreamFormat("        <siteModel id=\"SiteModel.s:input_alignment\" spec=\"SiteModel\" gammaCategoryCount=\"4\" shape=\"@gammaShape.s:input_alignment\">\n");
  } else {
    os << absl::StreamFormat("        <siteModel id=\"SiteModel.s:input_alignment\" spec=\"SiteModel\" gammaCategoryCount=\"0\">\n");
  }
  os << absl::StreamFormat("          <parameter id=\"mutationRate.s:input_alignment\" spec=\"parameter.RealParameter\" estimate=\"false\" lower=\"0.0\" name=\"mutationRate\">1.0</parameter>\n")  // Starting value
     << absl::StreamFormat("          <parameter id=\"proportionInvariant.s:input_alignment\" spec=\"parameter.RealParameter\" estimate=\"false\" lower=\"0.0\" name=\"proportionInvariant\" upper=\"1.0\">0.0</parameter>\n")
     << absl::StreamFormat("          <substModel id=\"hky.s:input_alignment\" spec=\"HKY\" kappa=\"@kappa.s:input_alignment\">\n")
     << absl::StreamFormat("            <frequencies id=\"estimatedFreqs.s:input_alignment\" spec=\"Frequencies\" frequencies=\"@freqParameter.s:input_alignment\"/>\n")
     << absl::StreamFormat("          </substModel>\n")
     << absl::StreamFormat("        </siteModel>\n")
     << absl::StreamFormat("        <branchRateModel id=\"StrictClock.c:input_alignment\" spec=\"beast.base.evolution.branchratemodel.StrictClockModel\" clock.rate=\"%s\"/>\n",
                           run.mu_move_enabled()
                           ? "@clockRate.c:input_alignment"           // infer vs...
                           : absl::StrFormat("%g", run.mu()*365.0))   // ...fixed, per year!
     << absl::StreamFormat("      </distribution>\n")  // treeLikelihood
     << absl::StreamFormat("    </distribution>\n")  // likelihood
     << absl::StreamFormat("  </distribution>\n")  // posterior
     << absl::StreamFormat("\n");

  // Operators (these are quite different in BEAST2 2.7.7 vs 2.6.2, but they don't affect the posterior distribution
  // being sampled, so we use the 2.7.7 operators here (they're probably more efficient!)
  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("  <operator id=\"StrictClockRateScaler.c:input_alignment\" spec=\"AdaptableOperatorSampler\" weight=\"1.5\">\n")
       << absl::StreamFormat("    <parameter idref=\"clockRate.c:input_alignment\"/>\n")
       << absl::StreamFormat("    <operator id=\"AVMNOperator.input_alignment\" spec=\"kernel.AdaptableVarianceMultivariateNormalOperator\" allowNonsense=\"true\" beta=\"0.05\" burnin=\"400\" initial=\"800\" weight=\"0.1\">\n")
       << absl::StreamFormat("      <transformations id=\"AVMNSumTransform.input_alignment\" spec=\"operator.kernel.Transform$LogConstrainedSumTransform\">\n")
       << absl::StreamFormat("        <f idref=\"freqParameter.s:input_alignment\"/>\n")
       << absl::StreamFormat("      </transformations>\n")
       << absl::StreamFormat("      <transformations id=\"AVMNLogTransform.input_alignment\" spec=\"operator.kernel.Transform$LogTransform\">\n")
       << absl::StreamFormat("        <f idref=\"clockRate.c:input_alignment\"/>\n");
    if (run.alpha_move_enabled()) {
      os << absl::StreamFormat("        <f idref=\"gammaShape.s:input_alignment\"/>\n");
    }
    os << absl::StreamFormat("        <f idref=\"kappa.s:input_alignment\"/>\n")
       << absl::StreamFormat("      </transformations>\n")
       << absl::StreamFormat("      <transformations id=\"AVMNNoTransform.input_alignment\" spec=\"operator.kernel.Transform$NoTransform\">\n")
       << absl::StreamFormat("        <f idref=\"Tree.t:input_alignment\"/>\n")
       << absl::StreamFormat("      </transformations>\n")
       << absl::StreamFormat("    </operator>\n")
       << absl::StreamFormat("    <operator id=\"StrictClockRateScalerX.c:input_alignment\" spec=\"kernel.BactrianScaleOperator\" parameter=\"@clockRate.c:input_alignment\" upper=\"10.0\" weight=\"3.0\"/>\n")
       << absl::StreamFormat("  </operator>\n")
       << absl::StreamFormat("  <operator id=\"strictClockUpDownOperator.c:input_alignment\" spec=\"AdaptableOperatorSampler\" weight=\"1.5\">\n")
       << absl::StreamFormat("    <parameter idref=\"clockRate.c:input_alignment\"/>\n")
       << absl::StreamFormat("    <tree idref=\"Tree.t:input_alignment\"/>\n")
       << absl::StreamFormat("    <operator idref=\"AVMNOperator.input_alignment\"/>\n")
       << absl::StreamFormat("    <operator id=\"strictClockUpDownOperatorX.c:input_alignment\" spec=\"operator.kernel.BactrianUpDownOperator\" scaleFactor=\"0.75\" weight=\"3.0\">\n")
       << absl::StreamFormat("      <up idref=\"clockRate.c:input_alignment\"/>\n")
       << absl::StreamFormat("      <down idref=\"Tree.t:input_alignment\"/>\n")
       << absl::StreamFormat("    </operator>\n")
       << absl::StreamFormat("  </operator>\n");
  }

  if (run.alpha_move_enabled()) {
    os << absl::StreamFormat("  <operator id=\"gammaShapeScaler.s:input_alignment\" spec=\"AdaptableOperatorSampler\" weight=\"0.05\">\n")
       << absl::StreamFormat("    <parameter idref=\"gammaShape.s:input_alignment\"/>\n")
       << absl::StreamFormat("    <operator idref=\"AVMNOperator.input_alignment\"/>\n")
       << absl::StreamFormat("    <operator id=\"gammaShapeScalerX.s:input_alignment\" spec=\"kernel.BactrianScaleOperator\" parameter=\"@gammaShape.s:input_alignment\" scaleFactor=\"0.5\" upper=\"10.0\" weight=\"0.1\"/>\n")
       << absl::StreamFormat("  </operator>\n");
  }

  os << absl::StreamFormat("  <operator id=\"KappaScaler.s:input_alignment\" spec=\"AdaptableOperatorSampler\" weight=\"0.05\">\n")
     << absl::StreamFormat("    <parameter idref=\"kappa.s:input_alignment\"/>\n")
     << absl::StreamFormat("    <operator idref=\"AVMNOperator.input_alignment\"/>\n")
     << absl::StreamFormat("    <operator id=\"KappaScalerX.s:input_alignment\" spec=\"kernel.BactrianScaleOperator\" parameter=\"@kappa.s:input_alignment\" scaleFactor=\"0.1\" upper=\"10.0\" weight=\"0.1\"/>\n")
     << absl::StreamFormat("  </operator>\n");

  os << absl::StreamFormat("  <operator id=\"FrequenciesExchanger.s:input_alignment\" spec=\"AdaptableOperatorSampler\" weight=\"0.05\">\n")
     << absl::StreamFormat("    <parameter idref=\"freqParameter.s:input_alignment\"/>\n")
     << absl::StreamFormat("    <operator idref=\"AVMNOperator.input_alignment\"/>\n")
     << absl::StreamFormat("    <operator id=\"FrequenciesExchangerX.s:input_alignment\" spec=\"operator.kernel.BactrianDeltaExchangeOperator\" delta=\"0.01\" weight=\"0.1\">\n")
     << absl::StreamFormat("      <parameter idref=\"freqParameter.s:input_alignment\"/>\n")
     << absl::StreamFormat("    </operator>\n")
     << absl::StreamFormat("  </operator>\n");

  os << absl::StreamFormat("  <operator id=\"CoalescentExponentialBICEPSEpochTop.t:input_alignment\" spec=\"EpochFlexOperator\" scaleFactor=\"0.1\" tree=\"@Tree.t:input_alignment\" weight=\"2.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialBICEPSEpochAll.t:input_alignment\" spec=\"EpochFlexOperator\" fromOldestTipOnly=\"false\" scaleFactor=\"0.1\" tree=\"@Tree.t:input_alignment\" weight=\"2.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialBICEPSTreeFlex.t:input_alignment\" spec=\"TreeStretchOperator\" scaleFactor=\"0.01\" tree=\"@Tree.t:input_alignment\" weight=\"2.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialTreeRootScaler.t:input_alignment\" spec=\"kernel.BactrianScaleOperator\" rootOnly=\"true\" scaleFactor=\"0.1\" tree=\"@Tree.t:input_alignment\" upper=\"10.0\" weight=\"3.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialUniformOperator.t:input_alignment\" spec=\"kernel.BactrianNodeOperator\" tree=\"@Tree.t:input_alignment\" weight=\"30.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialSubtreeSlide.t:input_alignment\" spec=\"kernel.BactrianSubtreeSlide\" tree=\"@Tree.t:input_alignment\" weight=\"15.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialNarrow.t:input_alignment\" spec=\"Exchange\" tree=\"@Tree.t:input_alignment\" weight=\"15.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialWide.t:input_alignment\" spec=\"Exchange\" isNarrow=\"false\" tree=\"@Tree.t:input_alignment\" weight=\"3.0\"/>\n")
     << absl::StreamFormat("  <operator id=\"CoalescentExponentialWilsonBalding.t:input_alignment\" spec=\"WilsonBalding\" tree=\"@Tree.t:input_alignment\" weight=\"3.0\"/>\n");

  if (run.final_pop_size_move_enabled()) {
    os << absl::StreamFormat("  <operator id=\"ePopSizeScaler.t:input_alignment\" spec=\"kernel.BactrianScaleOperator\" parameter=\"@ePopSize.t:input_alignment\" upper=\"10.0\" weight=\"3.0\"/>\n");
  }

  if (run.pop_growth_rate_move_enabled()) {
    os << absl::StreamFormat("  <operator id=\"GrowthRateRandomWalk.t:input_alignment\" spec=\"operator.kernel.BactrianRandomWalkOperator\" parameter=\"@growthRate.t:input_alignment\" scaleFactor=\"0.1\" weight=\"3.0\"/>\n");
  }

  // Tip-date sampling (operators)
  auto num_uncertain_tips = 0;
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
      ++num_uncertain_tips;
    }
  }
  if (num_uncertain_tips > 0) {
    auto tot_weight_tip_date_sampling = 10.0;
    auto per_tip_weight_tip_date_sampling = tot_weight_tip_date_sampling / num_uncertain_tips;
    auto max_tip_date_sampling_window_size = 1.0 / (tree.num_sites()*run.mu()*365.0);
    // ^^ max chosen so that a branch ending at a tip with a fixed number of mutations is rarely
    //    overstretched or overcompressed
    
    for (const auto& node : index_order_traversal(tree)) {
      if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
        auto window_size = std::min(max_tip_date_sampling_window_size,
                                    double{tree.at(node).t_max - tree.at(node).t_min} / 4);
        os << absl::StreamFormat("  <operator id=\"tip-operator.%s\" windowSize=\"%g\" spec=\"TipDatesRandomWalker\" taxonset=\"@tip-taxonset.%s\" tree=\"@Tree.t:input_alignment\" weight=\"%g\"/>\n",
                                 tree.at(node).name,
                                 window_size,
                                 tree.at(node).name,
                                 per_tip_weight_tip_date_sampling);
      }
    }
  }
  
  os << absl::StreamFormat("\n");

  // Loggers
  // Labels and order purposely identical to that in export_beast_2_6_2_input so we can share output routines
  // between BEAST2 2.6.2 and 2.7.7
  os << absl::StreamFormat("  <logger id=\"tracelog\" spec=\"Logger\" fileName=\"output.log\" logEvery=\"%d\" model=\"@posterior\" sanitiseHeaders=\"true\">\n",
                           log_every)
     << absl::StreamFormat("    <log idref=\"posterior\"/>\n")
     << absl::StreamFormat("    <log idref=\"likelihood\"/>\n")
     << absl::StreamFormat("    <log idref=\"prior\"/>\n")
     << absl::StreamFormat("    <log idref=\"treeLikelihood.input_alignment\"/>\n")
     << absl::StreamFormat("    <log id=\"TreeHeight.t:input_alignment\" spec=\"beast.base.evolution.tree.TreeStatLogger\" tree=\"@Tree.t:input_alignment\"/>\n");
  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("    <log idref=\"clockRate.c:input_alignment\"/>\n");
  }
  if (run.alpha_move_enabled()) {
    os << absl::StreamFormat("    <log idref=\"gammaShape.s:input_alignment\"/>\n");
  }
  os << absl::StreamFormat("    <log idref=\"kappa.s:input_alignment\"/>\n")
     << absl::StreamFormat("    <log idref=\"Coalescent.t:input_alignment\"/>\n");
  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    if (run.final_pop_size_move_enabled()) {
      os << absl::StreamFormat("    <log idref=\"ePopSize.t:input_alignment\"/>\n");
    }
    if (run.pop_growth_rate_move_enabled()) {
      os << absl::StreamFormat("    <log idref=\"growthRate.t:input_alignment\"/>\n");
    }
  }
  os << absl::StreamFormat("    <log idref=\"freqParameter.s:input_alignment\"/>\n");
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
      os << absl::StreamFormat("    <log idref=\"tip-dist.%s\"/>\n",
                               tree.at(node).name);
    }
  }
  os << absl::StreamFormat("  </logger>\n")
     << absl::StreamFormat("\n");
  
  os << absl::StreamFormat("  <logger id=\"screenlog\" spec=\"Logger\" logEvery=\"1000\">\n")
     << absl::StreamFormat("    <log idref=\"posterior\"/>\n")
     << absl::StreamFormat("    <log idref=\"likelihood\"/>\n")
     << absl::StreamFormat("    <log idref=\"prior\"/>\n")
     << absl::StreamFormat("  </logger>\n")
     << absl::StreamFormat("\n");

  os << absl::StreamFormat("  <logger id=\"treelog.t:input_alignment\" spec=\"Logger\" fileName=\"output.trees\" logEvery=\"%d\" mode=\"tree\">\n",
                           tree_every)
     << absl::StreamFormat("    <log id=\"TreeWithMetaDataLogger.t:input_alignment\" spec=\"beast.base.evolution.TreeWithMetaDataLogger\" tree=\"@Tree.t:input_alignment\"/>\n")
     << absl::StreamFormat("  </logger>\n")
     << absl::StreamFormat("\n");
  
  os << absl::StreamFormat("  <operatorschedule id=\"OperatorSchedule\" spec=\"OperatorSchedule\"/>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("</run>\n")
     << absl::StreamFormat("</beast>\n");
}

static auto output_sequences_X_10_5(const Run& run, std::ostream& os) -> void {
  const auto& tree = run.tree();

  auto num_tips = Node_index{(tree.size() + 1) / 2};
  os << absl::StreamFormat("  <!-- The list of taxa to be analysed (can also include dates/ages).          -->\n")
     << absl::StreamFormat("  <!-- ntax=%-56d -->\n", num_tips);
  
  os << absl::StreamFormat("  <taxa id=\"taxa\">\n");
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) {
      os << absl::StreamFormat("    <taxon id=\"%s\">\n", tree.at(node).name);
      // NOTE: %.5f formatting vs %g is essential to not lose precision
      // (counterexample: 2014-05-26, 2014-05-27 and 2014-05-28 all turn to 2014.4 under %g)
      os << absl::StreamFormat("      <date value=\"%.5f\" direction=\"forwards\" units=\"years\"",  // Partial line
                               to_linear_year(tree.at(node).t_min));
      
      // Tip date uncertainty
      // NOTE: For uncertain tips, the "date" is the lower bound and "date + uncertainty" is the upper bound
      if (tree.at(node).t_min != tree.at(node).t_max) {
        os << absl::StreamFormat(" uncertainty=\"%.5f\"",
                                 to_linear_year(tree.at(node).t_max) - to_linear_year(tree.at(node).t_min));
      }
      
      os << absl::StreamFormat("/>\n");
      os << absl::StreamFormat("    </taxon>\n");
    }
  }
  os << absl::StreamFormat("  </taxa>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("\n");

  os << absl::StreamFormat("  <!-- The sequence alignment (each sequence refers to a taxon above).         -->\n")
     << absl::StreamFormat("  <!-- %-71s -->\n", absl::StrFormat("ntax = %d nchar = %d",
                                                                 num_tips, tree.num_sites()));
  os << absl::StreamFormat("  <alignment id=\"alignment\" dataType=\"nucleotide\">\n");
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) {
      os << absl::StreamFormat("    <sequence>\n");
      os << absl::StreamFormat("      <taxon idref=\"%s\"/>\n", tree.at(node).name);
      os << absl::StreamFormat("      ");  // No newline here
      
      auto seq = view_of_sequence_at(tree, node);
      auto missing_sites = reconstruct_missing_sites_at(tree, node);
      
      auto missing_it = missing_sites.begin();
      auto in_missing = false;
      
      for (auto l = Site_index{0}; l != tree.num_sites(); ++l) {
        if (missing_it != missing_sites.end()) {
          const auto& [mi_start, mi_end] = *missing_it;
          if (not in_missing && l == mi_start) {
            in_missing = true;
          } else if (in_missing && l == mi_end) {
            in_missing = false;
            ++missing_it;
          }
        }
        
        if (in_missing) {
          os << 'N';
        } else {
          os << to_char(seq[l]);
        }
      }

      os << absl::StreamFormat("\n");  // End sequence line
      os << absl::StreamFormat("    </sequence>\n");
    }
  }
  os << absl::StreamFormat("  </alignment>\n");
}

namespace {

// What the BEAST X substitution model section is built from.  Delphy's substitution model is a
// constrained reversible model (core/evo_subst_model.h): a partition of the six exchangeabilities into
// equality classes, with the class of G-T held at one, together with a frequency mode.  BEAST X has
// native elements only for the unconstrained model (`gtrModel`) and for the transition / transversion
// grouping (`HKYModel`); the other 201 groupings have no equivalent, and approximating one of them by
// a neighbouring model would change the likelihood, so they are refused instead.
enum class Beast_subst_model_kind { hky, gtr };

struct Beast_subst_model {
  Beast_subst_model_kind kind;
  // Element and parameter ids, so that the operator, prior and logger sections do not repeat them
  const char* model_element;  // "HKYModel" or "gtrModel"
  const char* model_id;       // "hky" or "gtr"
};

// The exchangeabilities, in the order A-C, A-G, A-T, C-G, C-T, G-T of the six-digit codes, that each
// BEAST X element names.  G-T carries the relative scale in both conventions and so has no element.
constexpr auto k_gtr_rate_elements = std::array<const char*, 5>{
    "rateAC", "rateAG", "rateAT", "rateCG", "rateCT"};
constexpr auto k_gtr_rate_ids = std::array<const char*, 5>{"ac", "ag", "at", "cg", "ct"};

auto identify_beast_subst_model(const Subst_model& model) -> Beast_subst_model {
  const auto hky = Exchangeability_grouping::from_code("010010");
  const auto gtr = Exchangeability_grouping::from_code("012345");
  if (model.grouping == hky) { return {Beast_subst_model_kind::hky, "HKYModel", "hky"}; }
  if (model.grouping == gtr) { return {Beast_subst_model_kind::gtr, "gtrModel", "gtr"}; }

  auto names = subst_model_names_of(model.grouping, model.frequency_mode);
  throw Beast_export_error(absl::StrFormat(
      "BEAST X has no element for the substitution model of the code %s%s.  Of the 203 exchangeability "
      "groupings it expresses only 010010 (HKY85, K80 and their aliases) with <HKYModel> and 012345 "
      "(GTR, SYM) with <gtrModel>.  Rerun with --v0-subst-model HKY85 or GTR to export a BEAST X input "
      "file, or drop --v0-out-beast-xml to run this model in Delphy only.  Delphy will not write an XML "
      "file for a different model than the run.",
      model.grouping.code(),
      names.empty() ? std::string{} : absl::StrFormat(" (%s)", absl::StrJoin(names, ", "))));
}

// The stationary frequencies in BEAST's A, C, G, T order.
auto beast_frequencies(const Subst_model& model) -> std::string {
  using enum Real_seq_letter;
  return absl::StrFormat("%.10g %.10g %.10g %.10g",
                         model.pi_a[A], model.pi_a[C], model.pi_a[G], model.pi_a[T]);
}

// Internal node age calibrations (core/calibration.h) as BEAST X priors on the height of the MRCA of a
// taxon set.
//
// Delphy measures a calibrated age in years back from the calibration's own reference instant, while
// BEAST measures a node height in years up from the most recent sample, so the two differ by the
// constant
//
//   offset = (t of the most recent sample - reference_t) / 365 years,
//
// and age = height - offset.  Both sides count a year as exactly 365 days here: Delphy's calibrations
// do so by definition (Calibration::k_days_per_year), and BEAST's time unit is the one the exported
// clock rate is in, which is run.mu() * 365.  Shifting a density by a constant is exact for all three
// supported shapes, so each becomes the same density on the height:
//
//   normal(mean, stddev)       -> normalPrior(mean + offset, stddev)
//   uniform[youngest, oldest]  -> uniformPrior(youngest + offset, oldest + offset)
//   lognormal(median, sigma)   -> logNormalPrior(mu = log(median), sigma, offset = offset)
//
// The Jacobian of the shift is one, so the exported posterior differs from Delphy's only by the
// normalization constant that BEAST's truncation adds, which cancels in every acceptance ratio.
struct Beast_calibration {
  const Calibration* calibration;
  std::string taxa_id;       // id of the <taxa> block listing the sample set
  std::string statistic_id;  // id of the <tmrcaStatistic> on that set
  std::vector<std::string> taxa;  // the sample ids, expanded for `taxa all`
  double offset_years;
  bool constrain_monophyly;
};

// Ages in Delphy's convention are not negative, and the reference instant of a calibration is normally
// older than every sample, which is what keeps the offset non-negative.  A reference instant younger
// than the most recent sample would need a negative offset, which BEAST's logNormalPrior does not take,
// so it is refused rather than clamped.
auto build_beast_calibrations(const Run& run, double beast_t0) -> std::vector<Beast_calibration> {
  const auto& tree = run.tree();
  const auto& set = run.calibrations();
  auto result = std::vector<Beast_calibration>{};
  auto problems = std::vector<std::string>{};

  auto all_tip_names = std::vector<std::string>{};
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) { all_tip_names.push_back(tree.at(node).name); }
  }

  for (const auto& calibration : set.calibrations) {
    auto offset_years = (beast_t0 - calibration.reference_t) / Calibration::k_days_per_year;
    if (not (offset_years >= 0.0)) {
      problems.push_back(absl::StrFormat(
          "calibration '%s' measures ages back from an instant %g years younger than the most recent "
          "sample, so its prior would need a negative offset on the node height, which BEAST X does not "
          "accept.  Move the calibration's reference year to an instant at or before the most recent "
          "sample",
          calibration.name, -offset_years));
      continue;
    }

    const auto& prior = calibration.prior;
    // The truncation the user asked for, not the support: a log-normal is defined only above the
    // calibration's reference instant, but that floor is not a truncation, and BEAST's
    // <logNormalPrior offset="..."> has the same one-sided support without any bound being stated.
    auto bounded_below = std::isfinite(prior.youngest_age);
    auto bounded_above = std::isfinite(prior.oldest_age);
    if (prior.distribution == Calibration_distribution::uniform) {
      if (not (bounded_below && bounded_above)) {
        problems.push_back(absl::StrFormat(
            "calibration '%s' is uniform over an unbounded range of ages (youngest %g, oldest %g "
            "years).  A <uniformPrior> needs both a lower and an upper bound, so this has no "
            "equivalent in BEAST X.  Give both bounds",
            calibration.name, prior.youngest_age, prior.oldest_age));
        continue;
      }
    } else if (bounded_below != bounded_above) {
      problems.push_back(absl::StrFormat(
          "calibration '%s' truncates its %s prior on only one side (youngest %g, oldest %g years).  "
          "BEAST X expresses a hard bound as a <uniformPrior>, which needs both a lower and an upper "
          "bound, so a one-sided truncation has no equivalent.  Give the other bound as well, or drop "
          "the one that is set",
          calibration.name, to_string(prior.distribution),
          prior.youngest_age, prior.oldest_age));
      continue;
    }

    result.push_back({
        .calibration = &calibration,
        .taxa_id = absl::StrFormat("calibration(%s)", calibration.name),
        // Not "age(...)": this statistic is the height of the node above the most recent sample,
        // which is the age Delphy's own calAge(...) column reports shifted by `offset_years`.  The id
        // "age(root)" is also already taken by the whole tree's tMRCA statistic.
        .statistic_id = absl::StrFormat("calHeight(%s)", calibration.name),
        .taxa = calibration.all_tips ? all_tip_names : calibration.taxa,
        .offset_years = offset_years,
        // Monophyly of every sample is true of any tree, so constraining it would only cost time.
        .constrain_monophyly = calibration.require_monophyly && not calibration.all_tips,
    });
  }

  if (not problems.empty()) { throw Beast_export_error(absl::StrJoin(problems, "\n")); }
  return result;
}

// The run's tree as Newick, with taxon names and branch lengths in years, for a fixed-topology export.
// BEAST's starting tree is otherwise a random coalescent simulation, and holding the topology of a
// random tree fixed is not the model Delphy ran.
// Written through one traversal, as api_export_mcc_tree() does, rather than by assembling a string per
// subtree: a ladder-shaped tree of many tips would otherwise copy its whole prefix at every level.
auto write_fixed_topology_newick(const Phylo_tree& tree, std::ostream& os) -> void {
  for (const auto& [node, children_so_far] : traversal(tree)) {
    const auto& n = tree.at(node);
    if (children_so_far == 0 && n.is_inner_node()) { os << "("; }
    if (0 < children_so_far && children_so_far < std::ssize(n.children)) { os << ","; }
    if (children_so_far == std::ssize(n.children)) {
      if (n.is_inner_node()) {
        os << ")";
      } else {
        // Quoted where it has to be, so that a name holding a delimiter still parses back to the name
        // BEAST matches against the <taxon> ids.
        os << newick_label(n.name);
      }
      if (node != tree.root) {
        os << absl::StreamFormat(
            ":%.10g", (n.t - tree.at_parent_of(node).t) / Calibration::k_days_per_year);
      }
    }
  }
  os << ";";
}

}  // namespace

static auto export_beast_X_10_5_0_input(
    const Run& run,
    std::ostream& os,
    int64_t chain_length,
    int64_t log_every,
    int64_t tree_every)
    -> void {

  const auto& tree = run.tree();

  if (run.mpox_hack_enabled()) {
    throw Beast_export_error(
        "BEAST input XML generation is not supported when the APOBEC3 treatment (mpox) is enabled");
  }

  // Gather basic info about tree
  auto num_tips = Node_index{(tree.size() + 1) / 2};

  auto beast_t0 = -std::numeric_limits<double>::max();  // t0 = time of latest tip
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip()) {
      beast_t0 = std::max(beast_t0, tree.at(node).t);
    }
  }
  const auto& pop_model = run.pop_model();

  // Everything that can make the configuration inexpressible is settled before a single tag is
  // written, so that a refusal never leaves a half-written file behind.
  const auto& subst_model = run.subst_model();
  auto beast_subst = identify_beast_subst_model(subst_model);
  auto calibrations = build_beast_calibrations(run, beast_t0);
  auto fixed_topology = not run.topology_moves_enabled();
  auto estimate_exchangeabilities = run.subst_exchangeability_move_enabled();
  auto estimate_frequencies = run.subst_frequencies_move_enabled()
      && subst_model.frequency_mode == Frequency_mode::estimated;

  auto has_tip_uncertainty = false;
  for (const auto& node : index_order_traversal(tree)) {
    if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
      has_tip_uncertainty = true;
      break;
    }
  }

  // Off we go!
  os << absl::StreamFormat("<?xml version=\"1.0\" standalone=\"yes\"?>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("<!-- \n")
     << stamp_version_into_log_file{run}
     << absl::StreamFormat("-->\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("<!-- BEAST X 10.5.0 input file, modelled on run analyzed in \n")
     << absl::StreamFormat("     LeMieux et al, \"Phylogenetic analysis of SARS-CoV-2 in Boston highlights\n")
     << absl::StreamFormat("     the impact of superspreading events\", Science 371, 588 (2021)\n")
     << absl::StreamFormat("     (https://dx.doi.org/10.1126/science.abe3261) -->\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("<!-- This template is essentially what comes out of BEAUti X after loading\n")
     << absl::StreamFormat("     the input FASTA file and choosing the appropriate:\n")
     << absl::StreamFormat("     * date format (yyyy-M-dd, after last '|')\n")
     << absl::StreamFormat("     * site model (Gamma site model with 0 or 4 gamma categories, %s subst model)\n",
                           beast_subst.kind == Beast_subst_model_kind::hky ? "HKY" : "GTR")
     << absl::StreamFormat("     * clock model (strict)\n")
     << absl::StreamFormat("     * population prior (Coalescent: Exponential Population or Coalescent: Hamiltonian Monte Carlo SkyGrid)\n")
     << absl::StreamFormat("     [leaving all parameters in their default settings] -->\n")
     << absl::StreamFormat("\n");
  
  os << absl::StreamFormat("<beast version=\"10.5.0-beta5\">\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("\n");

  // Sequence data
  output_sequences_X_10_5(run, os);
  os << absl::StreamFormat("\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("  <!-- The unique patterns from 1 to end                                       -->\n")
     << absl::StreamFormat("  <!-- npatterns=<DELPHY DOESN'T COUNT THESE>                                  -->\n")
     << absl::StreamFormat("  <patterns id=\"patterns\" from=\"1\" strip=\"false\">\n")
     << absl::StreamFormat("    <alignment idref=\"alignment\"/>\n")
     << absl::StreamFormat("  </patterns>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("\n");

  // The taxon sets the age calibrations are defined on.  A calibration names a stable set of sample
  // ids, never a node index, so the set is what crosses over to BEAST.
  if (not calibrations.empty()) {
    os << absl::StreamFormat("  <!-- The sample sets of the age calibrations                                -->\n");
    for (const auto& c : calibrations) {
      os << absl::StreamFormat("  <taxa id=\"%s\">\n", c.taxa_id);
      for (const auto& name : c.taxa) {
        os << absl::StreamFormat("    <taxon idref=\"%s\"/>\n", name);
      }
      os << absl::StreamFormat("  </taxa>\n");
    }
    os << absl::StreamFormat("\n")
       << absl::StreamFormat("\n");
  }

  // With the topology held fixed, the starting tree has to be the tree Delphy ran: BEAST's coalescent
  // simulator draws a random topology, and never changing a random topology is a different model.  The
  // node times still move; see the operator section.  The demographic model below is written either
  // way, because the coalescent likelihood refers to it.
  auto write_starting_tree = [&](const char* demographic_element, const char* demographic_id) {
    if (fixed_topology) {
      os << absl::StreamFormat("  <!-- The rooted topology of the Delphy run, held fixed below                 -->\n")
         << absl::StreamFormat("  <newick id=\"startingTree\" usingDates=\"true\" units=\"years\">\n")
         << absl::StreamFormat("    ");
      write_fixed_topology_newick(tree, os);
      os << absl::StreamFormat("\n")
         << absl::StreamFormat("  </newick>\n");
    } else {
      os << absl::StreamFormat("  <!-- Generate a random starting tree under the coalescent process            -->\n")
         << absl::StreamFormat("  <coalescentSimulator id=\"startingTree\">\n")
         << absl::StreamFormat("    <taxa idref=\"taxa\"/>\n")
         << absl::StreamFormat("    <%s idref=\"%s\"/>\n", demographic_element, demographic_id)
         << absl::StreamFormat("  </coalescentSimulator>\n");
    }
    os << absl::StreamFormat("\n")
       << absl::StreamFormat("\n");
  };

  // Starting tree initialized from a random coalescent simulation with constant-size or exponentially growing population
  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    const auto& exp_pop_model = static_cast<const Exp_pop_model&>(run.pop_model());
    auto final_pop_size = exp_pop_model.pop_at_t0();
    auto pop_growth_rate = exp_pop_model.growth_rate();
    
    os << absl::StreamFormat("  <!-- A prior assumption that the population size has grown exponentially     -->\n")
       << absl::StreamFormat("  <!-- throughout the time spanned by the genealogy.                           -->\n")
       << absl::StreamFormat("  <exponentialGrowth id=\"exponential\" units=\"years\">\n")
       << absl::StreamFormat("    <populationSize>\n")
       << absl::StreamFormat("      <parameter id=\"exponential.popSize\" value=\"%g\" lower=\"0.0\"/>\n",
                             run.final_pop_size_move_enabled()
                             ? 1.0                    // Will infer...
                             : final_pop_size/365.0)  // ... vs. fixed  (units: years)
       << absl::StreamFormat("    </populationSize>\n")
       << absl::StreamFormat("    <growthRate>\n")
       << absl::StreamFormat("      <parameter id=\"exponential.growthRate\" value=\"%g\"",
                             run.final_pop_size_move_enabled()
                             ? 0.0                    // Will infer...
                             : pop_growth_rate*365.0);  // ... vs. fixed  (units: e-foldings per year)
    if (std::isfinite(run.pop_g_min())) { os << absl::StreamFormat(" lower=\"%g\"", run.pop_g_min() * 365.0); }
    if (std::isfinite(run.pop_g_max())) { os << absl::StreamFormat(" upper=\"%g\"", run.pop_g_max() * 365.0); }
    os << absl::StreamFormat("/>\n")
       << absl::StreamFormat("    </growthRate>\n")
       << absl::StreamFormat("  </exponentialGrowth>\n")
       << absl::StreamFormat("\n")
       << absl::StreamFormat("\n");
    write_starting_tree("exponentialGrowth", "exponential");

  } else {
    os << absl::StreamFormat("  <!-- This is a simple constant population size coalescent model              -->\n")
       << absl::StreamFormat("  <!-- that is used to generate an initial tree for the chain.                 -->\n")
       << absl::StreamFormat("  <constantSize id=\"initialDemo\" units=\"years\">\n")
       << absl::StreamFormat("    <populationSize>\n")
       << absl::StreamFormat("      <parameter id=\"initialDemo.popSize\" value=\"100.0\"/>\n")
       << absl::StreamFormat("    </populationSize>\n")
       << absl::StreamFormat("  </constantSize>\n")
       << absl::StreamFormat("\n")
       << absl::StreamFormat("\n");
    write_starting_tree("constantSize", "initialDemo");
  }

  // Tree model and basic statistics
  os << absl::StreamFormat("  <!-- Generate a tree model                                                   -->\n")
     << absl::StreamFormat("  <treeModel id=\"treeModel\">\n")
     << absl::StreamFormat(fixed_topology ? "    <newick idref=\"startingTree\"/>\n"
                                          : "    <coalescentTree idref=\"startingTree\"/>\n")
     << absl::StreamFormat("    <rootHeight>\n")
     << absl::StreamFormat("      <parameter id=\"treeModel.rootHeight\"/>\n")
     << absl::StreamFormat("    </rootHeight>\n")
     << absl::StreamFormat("    <nodeHeights internalNodes=\"true\">\n")
     << absl::StreamFormat("      <parameter id=\"treeModel.internalNodeHeights\"/>\n")
     << absl::StreamFormat("    </nodeHeights>\n")
     << absl::StreamFormat("    <nodeHeights internalNodes=\"true\" rootNode=\"true\">\n")
     << absl::StreamFormat("      <parameter id=\"treeModel.allInternalNodeHeights\"/>\n")
     << absl::StreamFormat("    </nodeHeights>\n");

  if (has_tip_uncertainty) {
    os << absl::StreamFormat("\n");
    os << absl::StreamFormat("    <!-- START Tip date sampling                                                 -->\n");
    for (const auto& node : index_order_traversal(tree)) {
      if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
        os << absl::StreamFormat("    <leafHeight taxon=\"%s\">\n",
                                 tree.at(node).name)
           << absl::StreamFormat("      <parameter id=\"age(%s)\"/>\n",
                                 tree.at(node).name)
           << absl::StreamFormat("    </leafHeight>\n");
      }
    }
    os << absl::StreamFormat("\n");
    os << absl::StreamFormat("    <!-- END Tip date sampling                                                   -->\n");
    os << absl::StreamFormat("\n");
  }
  
  os << absl::StreamFormat("  </treeModel>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("  <!-- Statistic for height of the root of the tree                            -->\n")
     << absl::StreamFormat("  <treeHeightStatistic id=\"rootHeight\">\n")
     << absl::StreamFormat("    <treeModel idref=\"treeModel\"/>\n")
     << absl::StreamFormat("  </treeHeightStatistic>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("  <!-- Statistic for sum of the branch lengths of the tree (tree length)       -->\n")
     << absl::StreamFormat("  <treeLengthStatistic id=\"treeLength\">\n")
     << absl::StreamFormat("    <treeModel idref=\"treeModel\"/>\n")
     << absl::StreamFormat("  </treeLengthStatistic>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("  <!-- Statistic for time of most recent common ancestor of tree               -->\n")
     << absl::StreamFormat("  <tmrcaStatistic id=\"age(root)\" absolute=\"true\">\n")
     << absl::StreamFormat("    <treeModel idref=\"treeModel\"/>\n")
     << absl::StreamFormat("  </tmrcaStatistic>\n")
     << absl::StreamFormat("\n");

  // The age of each calibrated node.  `absolute="false"` makes the statistic the height of the MRCA
  // above the most recent sample, in years, which is what the priors below are shifted onto.
  for (const auto& c : calibrations) {
    os << absl::StreamFormat("  <!-- Age of the MRCA of the sample set of calibration '%s' -->\n",
                             c.calibration->name)
       << absl::StreamFormat("  <tmrcaStatistic id=\"%s\" absolute=\"false\">\n", c.statistic_id)
       << absl::StreamFormat("    <mrca>\n")
       << absl::StreamFormat("      <taxa idref=\"%s\"/>\n", c.taxa_id)
       << absl::StreamFormat("    </mrca>\n")
       << absl::StreamFormat("    <treeModel idref=\"treeModel\"/>\n")
       << absl::StreamFormat("  </tmrcaStatistic>\n");
    if (c.constrain_monophyly) {
      os << absl::StreamFormat("  <monophylyStatistic id=\"monophyly(%s)\">\n", c.calibration->name)
         << absl::StreamFormat("    <mrca>\n")
         << absl::StreamFormat("      <taxa idref=\"%s\"/>\n", c.taxa_id)
         << absl::StreamFormat("    </mrca>\n")
         << absl::StreamFormat("    <treeModel idref=\"treeModel\"/>\n")
         << absl::StreamFormat("  </monophylyStatistic>\n");
    }
    os << absl::StreamFormat("\n");
  }

  os << absl::StreamFormat("\n")
     << absl::StreamFormat("\n");

  // Skygrid flexible population curve
  if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
    const auto& skygrid_pop_model = static_cast<const Skygrid_pop_model&>(run.pop_model());

    if (skygrid_pop_model.type() != Skygrid_pop_model::Type::k_staircase) {
      std::cerr << "BEAST X only supports a staircase Skygrid model: the results of this BEAST run will not exactly match those of Delphy\n";
      os << absl::StreamFormat("  <!-- BEAST X only supports a staircase Skygrid model: the results of this BEAST run will not exactly match those of Delphy -->\n");
    }
    
    os << absl::StreamFormat("  <!-- Generate a gmrfSkyGridLikelihood for the Bayesian SkyGrid process       -->\n")
       << absl::StreamFormat("  <gmrfSkyGridLikelihood id=\"skygrid\">\n")
       << absl::StreamFormat("    <populationSizes>\n")
       << absl::StreamFormat("      \n")
       << absl::StreamFormat("      <!-- skygrid.logPopSize is in log units unlike other popSize                 -->\n")
       << absl::StreamFormat("      <parameter id=\"skygrid.logPopSize\" dimension=\"%d\" value=\"1.0\"/>\n",
                             skygrid_pop_model.M() + 1)
       << absl::StreamFormat("    </populationSizes>\n")
       << absl::StreamFormat("    <precisionParameter>\n")
       << absl::StreamFormat("      <parameter id=\"skygrid.precision\" value=\"%g\" lower=\"0.0\"/>\n",
                             run.skygrid_tau_move_enabled()
                             ? 0.1             // Will infer...
                             : run.skygrid_tau())   // ... vs. fixed (unitless)
       << absl::StreamFormat("    </precisionParameter>\n")
       << absl::StreamFormat("    <numGridPoints>\n")
       << absl::StreamFormat("      <parameter id=\"skygrid.numGridPoints\" value=\"%d\"/>\n",
                             skygrid_pop_model.M())
       << absl::StreamFormat("    </numGridPoints>\n")
       << absl::StreamFormat("    <cutOff>\n")
       << absl::StreamFormat("      <parameter id=\"skygrid.cutOff\" value=\"%g\"/>\n",
                             (beast_t0 - skygrid_pop_model.x(0)) / 365.0)
       << absl::StreamFormat("    </cutOff>\n")
       << absl::StreamFormat("    <populationTree>\n")
       << absl::StreamFormat("      <treeModel idref=\"treeModel\"/>\n")
       << absl::StreamFormat("    </populationTree>\n")
       << absl::StreamFormat("  </gmrfSkyGridLikelihood>\n");

    os << absl::StreamFormat("  <gammaPrior id=\"skygrid.precision.prior\" shape=\"%g\" scale=\"%g\" offset=\"0.0\">\n",
                             run.skygrid_tau_prior_alpha(),
                             1.0 / run.skygrid_tau_prior_beta())
       << absl::StreamFormat("    <parameter idref=\"skygrid.precision\"/>\n")
       << absl::StreamFormat("  </gammaPrior>\n")
       << absl::StreamFormat("  <gmrfSkyrideGradient id=\"gmrfGradientPop\" wrtParameter=\"logPopulationSizes\">\n")
       << absl::StreamFormat("    <gmrfSkyGridLikelihood idref=\"skygrid\"/>\n")
       << absl::StreamFormat("  </gmrfSkyrideGradient>\n")
       << absl::StreamFormat("  <compoundParameter id=\"skygrid.parameters\">\n");
    if (run.skygrid_tau_move_enabled()) {
      os << absl::StreamFormat("    <parameter idref=\"skygrid.precision\"/>\n");
    }
    os << absl::StreamFormat("    <parameter idref=\"skygrid.logPopSize\"/>\n")
       << absl::StreamFormat("  </compoundParameter>\n");
    if (run.skygrid_tau_move_enabled()) {
      os << absl::StreamFormat("  <gmrfSkyrideGradient id=\"gmrfGradientPrec\" wrtParameter=\"precision\">\n")
         << absl::StreamFormat("    <gmrfSkyGridLikelihood idref=\"skygrid\"/>\n")
         << absl::StreamFormat("  </gmrfSkyrideGradient>\n")
         << absl::StreamFormat("  <jointGradient id=\"joint.skygrid.precision\">\n")
         << absl::StreamFormat("    <gmrfSkyrideGradient idref=\"gmrfGradientPrec\"/>\n")
         << absl::StreamFormat("    <gradient>\n")
         << absl::StreamFormat("      <gammaPrior idref=\"skygrid.precision.prior\"/>\n")
         << absl::StreamFormat("      <parameter idref=\"skygrid.precision\"/>\n")
         << absl::StreamFormat("    </gradient>\n")
         << absl::StreamFormat("  </jointGradient>\n");
    }
    os << absl::StreamFormat("  <compoundGradient id=\"full.skygrid.gradient\">\n");
    if (run.skygrid_tau_move_enabled()) {
      os << absl::StreamFormat("    <jointGradient idref=\"joint.skygrid.precision\"/>\n");
    }
    os << absl::StreamFormat("    <gmrfSkyrideGradient idref=\"gmrfGradientPop\"/>\n")
       << absl::StreamFormat("  </compoundGradient>\n")
       << absl::StreamFormat("\n");
    
  } else if (typeid(pop_model) == typeid(Exp_pop_model)) {
    
    os << absl::StreamFormat("  <!-- Generate a coalescent likelihood                                        -->\n")
       << absl::StreamFormat("  <coalescentLikelihood id=\"coalescent\">\n")
       << absl::StreamFormat("    <model>\n")
       << absl::StreamFormat("      <exponentialGrowth idref=\"exponential\"/>\n")
       << absl::StreamFormat("    </model>\n")
       << absl::StreamFormat("    <populationTree>\n")
       << absl::StreamFormat("      <treeModel idref=\"treeModel\"/>\n")
       << absl::StreamFormat("    </populationTree>\n")
       << absl::StreamFormat("  </coalescentLikelihood>\n")
       << absl::StreamFormat("\n")
       << absl::StreamFormat("\n");
      
  } else {
    throw Beast_export_error(absl::StrFormat(
        "BEAST input XML generation is not supported for the population model '%s'",
        typeid(pop_model).name()));
  }

  // Mutation rates
  os << absl::StreamFormat("  <!-- The strict clock (Uniform rates across branches)                        -->\n")
     << absl::StreamFormat("  <strictClockBranchRates id=\"branchRates\">\n")
     << absl::StreamFormat("    <rate>\n")
     << absl::StreamFormat("      <parameter id=\"clock.rate\" value=\"%g\" lower=\"0.0\"/>\n",
                           run.mu_move_enabled()
                           ? 0.001             // Will infer...
                           : run.mu()*365.0)   // ... vs. fixed (units: mutations per site per year)
     << absl::StreamFormat("    </rate>\n")
     << absl::StreamFormat("  </strictClockBranchRates>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("  <rateStatistic id=\"meanRate\" name=\"meanRate\" mode=\"mean\" internal=\"true\" external=\"true\">\n")
     << absl::StreamFormat("    <treeModel idref=\"treeModel\"/>\n")
     << absl::StreamFormat("    <strictClockBranchRates idref=\"branchRates\"/>\n")
     << absl::StreamFormat("  </rateStatistic>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("\n");

  // Substitution model, as the run is actually configured: the grouping decides the element, the
  // relative exchangeabilities and the frequencies are the run's own values, and whether each of them
  // is sampled or held is what decides the operators and priors below.
  if (beast_subst.kind == Beast_subst_model_kind::hky) {
    os << absl::StreamFormat("  <!-- The HKY substitution model (Hasegawa, Kishino & Yano, 1985)             -->\n")
       << absl::StreamFormat("  <HKYModel id=\"hky\">\n")
       << absl::StreamFormat("    <frequencies>\n")
       << absl::StreamFormat("      <frequencyModel dataType=\"nucleotide\">\n")
       << absl::StreamFormat("        <frequencies>\n")
       << absl::StreamFormat("          <parameter id=\"frequencies\" value=\"%s\"/>\n",
                             beast_frequencies(subst_model))
       << absl::StreamFormat("        </frequencies>\n")
       << absl::StreamFormat("      </frequencyModel>\n")
       << absl::StreamFormat("    </frequencies>\n")
       << absl::StreamFormat("    <kappa>\n")
       << absl::StreamFormat("      <parameter id=\"kappa\" value=\"%.10g\" lower=\"0.0\"/>\n",
                             subst_model.exchangeability(1))  // A-G, the transition class
       << absl::StreamFormat("    </kappa>\n")
       << absl::StreamFormat("  </HKYModel>\n")
       << absl::StreamFormat("\n");
  } else {
    os << absl::StreamFormat("  <!-- The general time reversible substitution model, with the rate of G-T    -->\n")
       << absl::StreamFormat("  <!-- carrying the relative scale, as in Delphy                               -->\n")
       << absl::StreamFormat("  <gtrModel id=\"gtr\">\n")
       << absl::StreamFormat("    <frequencies>\n")
       << absl::StreamFormat("      <frequencyModel dataType=\"nucleotide\">\n")
       << absl::StreamFormat("        <frequencies>\n")
       << absl::StreamFormat("          <parameter id=\"frequencies\" value=\"%s\"/>\n",
                             beast_frequencies(subst_model))
       << absl::StreamFormat("        </frequencies>\n")
       << absl::StreamFormat("      </frequencyModel>\n")
       << absl::StreamFormat("    </frequencies>\n");
    for (auto i = 0; i != std::ssize(k_gtr_rate_elements); ++i) {
      os << absl::StreamFormat("    <%s>\n", k_gtr_rate_elements[i])
         << absl::StreamFormat("      <parameter id=\"%s\" value=\"%.10g\" lower=\"0.0\"/>\n",
                               k_gtr_rate_ids[i], subst_model.exchangeability(i))
         << absl::StreamFormat("    </%s>\n", k_gtr_rate_elements[i]);
    }
    os << absl::StreamFormat("  </gtrModel>\n")
       << absl::StreamFormat("\n");
  }


  // Site model
  os << absl::StreamFormat("  <!-- site model                                                              -->\n")
     << absl::StreamFormat("  <siteModel id=\"siteModel\">\n")
     << absl::StreamFormat("    <substitutionModel>\n")
     << absl::StreamFormat("      <%s idref=\"%s\"/>\n", beast_subst.model_element, beast_subst.model_id)
     << absl::StreamFormat("    </substitutionModel>\n");

  if (run.alpha_move_enabled()) {
    os << absl::StreamFormat("    <gammaShape gammaCategories=\"4\">\n")
       << absl::StreamFormat("      <parameter id=\"alpha\" value=\"1.0\" lower=\"0.0\"/>\n")
       << absl::StreamFormat("    </gammaShape>\n");
  }

  os << absl::StreamFormat("  </siteModel>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("  <!--                                                                         -->\n")
     << absl::StreamFormat("  <statistic id=\"mu\" name=\"mu\">\n")
     << absl::StreamFormat("    <siteModel idref=\"siteModel\"/>\n")
     << absl::StreamFormat("  </statistic>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("\n");
	

  // Tree likelihood
  os << absl::StreamFormat("  <!-- Likelihood for tree given sequence data                                 -->\n")
      // Below, useAmbiguities = false just means treating things like R and Y as N instead of A|G and C|T, respectively.
      // Missing data is still treated as you would expect.
      // See https://groups.google.com/g/beast-users/c/rWqz6FcTdKU/m/c20Q6djYAgAJ .
     << absl::StreamFormat("  <treeDataLikelihood id=\"treeLikelihood\" useAmbiguities=\"false\" usePreOrder=\"false\">\n")
     << absl::StreamFormat("    <partition>\n")
     << absl::StreamFormat("      <patterns idref=\"patterns\"/>\n")
     << absl::StreamFormat("      <siteModel idref=\"siteModel\"/>\n")
     << absl::StreamFormat("    </partition>\n")
     << absl::StreamFormat("    <treeModel idref=\"treeModel\"/>\n")
     << absl::StreamFormat("    <strictClockBranchRates idref=\"branchRates\"/>\n")
     << absl::StreamFormat("  </treeDataLikelihood>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("\n");
  
  // Operators
  os << absl::StreamFormat("  <!-- Define operators                                                        -->\n")
     << absl::StreamFormat("  <operators id=\"operators\" optimizationSchedule=\"log\">\n");

  // Only the parameters the run actually samples get an operator; one on a parameter the run holds
  // fixed would sample a model Delphy did not run.
  if (estimate_exchangeabilities) {
    if (beast_subst.kind == Beast_subst_model_kind::hky) {
      os << absl::StreamFormat("    <scaleOperator scaleFactor=\"0.75\" weight=\"1\">\n")
         << absl::StreamFormat("      <parameter idref=\"kappa\"/>\n")
         << absl::StreamFormat("    </scaleOperator>\n");
    } else {
      for (const auto* id : k_gtr_rate_ids) {
        os << absl::StreamFormat("    <scaleOperator scaleFactor=\"0.75\" weight=\"1\">\n")
           << absl::StreamFormat("      <parameter idref=\"%s\"/>\n", id)
           << absl::StreamFormat("    </scaleOperator>\n");
      }
    }
  }
  if (estimate_frequencies) {
    os << absl::StreamFormat("    <deltaExchange delta=\"0.01\" weight=\"1\">\n")
       << absl::StreamFormat("      <parameter idref=\"frequencies\"/>\n")
       << absl::StreamFormat("    </deltaExchange>\n");
  }

  if (run.alpha_move_enabled()) {
    os << absl::StreamFormat("    <scaleOperator scaleFactor=\"0.75\" weight=\"1\">\n")
       << absl::StreamFormat("      <parameter idref=\"alpha\"/>\n")
       << absl::StreamFormat("    </scaleOperator>\n");
  }
  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("    <scaleOperator scaleFactor=\"0.75\" weight=\"3\">\n")
       << absl::StreamFormat("      <parameter idref=\"clock.rate\"/>\n")
       << absl::StreamFormat("    </scaleOperator>\n")
       << absl::StreamFormat("    <upDownOperator scaleFactor=\"0.75\" weight=\"3\">\n")
       << absl::StreamFormat("      <up>\n")
       << absl::StreamFormat("        <parameter idref=\"treeModel.allInternalNodeHeights\"/>\n")
       << absl::StreamFormat("      </up>\n")
       << absl::StreamFormat("      <down>\n")
       << absl::StreamFormat("        <parameter idref=\"clock.rate\"/>\n")
       << absl::StreamFormat("      </down>\n")
       << absl::StreamFormat("    </upDownOperator>\n");
  }
  
  if (fixed_topology) {
    // subtreeLeap and fixedHeightSubtreePruneRegraft both change the rooted topology, so neither may
    // appear here.  What is left has to still move every node time, or the chain would not sample the
    // node ages that Delphy samples: the root height is scaled, and the remaining internal node heights
    // are drawn uniformly between their neighbours, which is what BEAUti generates for a fixed topology.
    os << absl::StreamFormat("    <!-- The topology is fixed: only node times and model parameters move      -->\n")
       << absl::StreamFormat("    <scaleOperator scaleFactor=\"0.75\" weight=\"3\">\n")
       << absl::StreamFormat("      <parameter idref=\"treeModel.rootHeight\"/>\n")
       << absl::StreamFormat("    </scaleOperator>\n")
       << absl::StreamFormat("    <uniformOperator weight=\"%d\">\n", num_tips)
       << absl::StreamFormat("      <parameter idref=\"treeModel.internalNodeHeights\"/>\n")
       << absl::StreamFormat("    </uniformOperator>\n");
  } else {
    os << absl::StreamFormat("    <subtreeLeap size=\"1.0\" weight=\"%d\">\n",
                             num_tips)
       << absl::StreamFormat("      <treeModel idref=\"treeModel\"/>\n")
       << absl::StreamFormat("    </subtreeLeap>\n")
       << absl::StreamFormat("    <fixedHeightSubtreePruneRegraft weight=\"%g\">\n",
                             num_tips / 10.0)
       << absl::StreamFormat("      <treeModel idref=\"treeModel\"/>\n")
       << absl::StreamFormat("    </fixedHeightSubtreePruneRegraft>\n");
  }

  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    if (run.final_pop_size_move_enabled()) {
      os << absl::StreamFormat("    <scaleOperator scaleFactor=\"0.75\" weight=\"3\">\n")
         << absl::StreamFormat("      <parameter idref=\"exponential.popSize\"/>\n")
         << absl::StreamFormat("    </scaleOperator>\n");
    }
    if (run.pop_growth_rate_move_enabled()) {
      os << absl::StreamFormat("    <randomWalkOperator windowSize=\"1.0\" weight=\"3\">\n")
         << absl::StreamFormat("      <parameter idref=\"exponential.growthRate\"/>\n")
         << absl::StreamFormat("    </randomWalkOperator>\n");
    }
    
  } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
    os << absl::StreamFormat("    <hamiltonianMonteCarloOperator weight=\"2\" nSteps=\"50\" stepSize=\"0.01\" mode=\"vanilla\" autoOptimize=\"true\" gradientCheckCount=\"0\" gradientCheckTolerance=\"0.1\" preconditioning=\"none\" preconditioningUpdateFrequency=\"100\">\n")
       << absl::StreamFormat("      <compoundGradient idref=\"full.skygrid.gradient\"/>\n")
       << absl::StreamFormat("      <compoundParameter idref=\"skygrid.parameters\"/>\n");
    if (run.skygrid_tau_move_enabled()) {
      os << absl::StreamFormat("      <signTransform start=\"1\" end=\"1\">\n")
         << absl::StreamFormat("        <compoundParameter idref=\"skygrid.parameters\"/>\n")
         << absl::StreamFormat("      </signTransform>\n");
    }
    os << absl::StreamFormat("    </hamiltonianMonteCarloOperator>\n");
    
  } else {
    throw Beast_export_error(absl::StrFormat(
        "BEAST input XML generation is not supported for the population model '%s'",
        typeid(pop_model).name()));
  }

  if (has_tip_uncertainty) {
    for (const auto& node : index_order_traversal(tree)) {
      if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
        os << absl::StreamFormat("    <uniformOperator weight=\"1\">\n")
           << absl::StreamFormat("      <parameter idref=\"age(%s)\"/>\n",
                                 tree.at(node).name)
           << absl::StreamFormat("    </uniformOperator>\n");
      }
    }
  }
  
  os << absl::StreamFormat("  </operators>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("\n");

  // MCMC
  os << absl::StreamFormat("  <!-- Define MCMC                                                             -->\n")
     << absl::StreamFormat("  <mcmc id=\"mcmc\" chainLength=\"%d\" autoOptimize=\"true\" operatorAnalysis=\"output.ops\">\n",
                           chain_length)
     << absl::StreamFormat("    <joint id=\"joint\">\n")
     << absl::StreamFormat("      <prior id=\"prior\">\n");
  
  // The log-normal prior on every free relative exchangeability, with the run's own parameters (the
  // defaults reproduce the prior Delphy has always put on HKY85's kappa).  A held exchangeability has
  // no prior here, because it is not a parameter of the exported chain.
  if (estimate_exchangeabilities) {
    auto sigma = run.subst_exchangeability_prior_sd();
    if (beast_subst.kind == Beast_subst_model_kind::hky) {
      os << absl::StreamFormat("        <logNormalPrior mu=\"%.10g\" sigma=\"%.10g\" offset=\"0.0\">\n",
                               run.subst_exchangeability_prior_log_mean_of(
                                   subst_model.grouping.class_of(1)),
                               sigma)
         << absl::StreamFormat("          <parameter idref=\"kappa\"/>\n")
         << absl::StreamFormat("        </logNormalPrior>\n");
    } else {
      for (auto i = 0; i != std::ssize(k_gtr_rate_ids); ++i) {
        os << absl::StreamFormat("        <logNormalPrior mu=\"%.10g\" sigma=\"%.10g\" offset=\"0.0\">\n",
                                 run.subst_exchangeability_prior_log_mean_of(
                                     subst_model.grouping.class_of(i)),
                                 sigma)
           << absl::StreamFormat("          <parameter idref=\"%s\"/>\n", k_gtr_rate_ids[i])
           << absl::StreamFormat("        </logNormalPrior>\n");
      }
    }
  }

  if (estimate_frequencies) {
    os << absl::StreamFormat("        <dirichletPrior alpha=\"1.0\" sumsTo=\"1.0\">\n")
       << absl::StreamFormat("          <parameter idref=\"frequencies\"/>\n")
       << absl::StreamFormat("        </dirichletPrior>\n");
  }

  // The age calibrations, as priors on the height statistics declared above.  See Beast_calibration
  // for the shift from Delphy's age convention onto BEAST's node height.
  for (const auto& c : calibrations) {
    const auto& prior = c.calibration->prior;
    auto shift = c.offset_years;
    os << absl::StreamFormat("        <!-- calibration '%s': %s on the age in years before %s -->\n",
                             c.calibration->name, to_string(prior.distribution),
                             to_iso_date(c.calibration->reference_t));
    switch (prior.distribution) {
      case Calibration_distribution::normal:
        os << absl::StreamFormat("        <normalPrior mean=\"%.10g\" stdev=\"%.10g\">\n",
                                 prior.mean + shift, prior.stddev)
           << absl::StreamFormat("          <statistic idref=\"%s\"/>\n", c.statistic_id)
           << absl::StreamFormat("        </normalPrior>\n");
        break;
      case Calibration_distribution::lognormal:
        // `mu` is the mean of the log, as in the prior on kappa above, so the median is exp(mu).
        os << absl::StreamFormat(
                  "        <logNormalPrior mu=\"%.10g\" sigma=\"%.10g\" offset=\"%.10g\">\n",
                  std::log(prior.median), prior.sigma, shift)
           << absl::StreamFormat("          <statistic idref=\"%s\"/>\n", c.statistic_id)
           << absl::StreamFormat("        </logNormalPrior>\n");
        break;
      case Calibration_distribution::uniform:
        break;  // the hard bounds below are the whole density
    }
    // Delphy truncates a normal or log-normal prior at its hard bounds without renormalizing, and the
    // support of a uniform prior is those same bounds.  A <uniformPrior> on the same statistic is the
    // same factor, up to the state-independent constant log(upper - lower) that cancels in every
    // acceptance ratio.
    if (std::isfinite(prior.youngest_age) && std::isfinite(prior.oldest_age)) {
      os << absl::StreamFormat("        <uniformPrior lower=\"%.10g\" upper=\"%.10g\">\n",
                               prior.youngest_age + shift, prior.oldest_age + shift)
         << absl::StreamFormat("          <statistic idref=\"%s\"/>\n", c.statistic_id)
         << absl::StreamFormat("        </uniformPrior>\n");
    }
    if (c.constrain_monophyly) {
      os << absl::StreamFormat("        <booleanLikelihood>\n")
         << absl::StreamFormat("          <monophylyStatistic idref=\"monophyly(%s)\"/>\n",
                               c.calibration->name)
         << absl::StreamFormat("        </booleanLikelihood>\n");
    }
  }

  if (run.alpha_move_enabled()) {
    auto alpha_mean = 1.0;
    os << absl::StreamFormat("        <exponentialPrior mean=\"%g\" offset=\"0.0\">\n",
                             alpha_mean)
       << absl::StreamFormat("          <parameter idref=\"alpha\"/>\n")
       << absl::StreamFormat("        </exponentialPrior>\n");
  }
  
  // No CTMC prior in Delphy

  if (run.mu_move_enabled() && (run.mu_prior_alpha() != 1.0 || run.mu_prior_beta() != 0.0)) {
    os << absl::StreamFormat("        <gammaPrior id=\"clock.rate.prior\" shape=\"%g\" scale=\"%g\" offset=\"0.0\">\n",
                             run.mu_prior_alpha(),
                             365.0 / run.mu_prior_beta())
       << absl::StreamFormat("          <parameter idref=\"clock.rate\"/>\n")
       << absl::StreamFormat("        </gammaPrior>\n");
  }

  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    
    if (run.final_pop_size_move_enabled()) {
      if (run.pop_inv_n0_prior_alpha() != 0.0 || run.pop_inv_n0_prior_beta() != 0.0) {
        os << absl::StreamFormat("        <invgammaPrior shape=\"%g\" scale=\"%g\" offset=\"0.0\">\n",
                                 run.pop_inv_n0_prior_alpha(),
                                 run.pop_inv_n0_prior_beta() / 365.0)
           << absl::StreamFormat("          <parameter idref=\"exponential.popSize\"/>\n")
           << absl::StreamFormat("        </invgammaPrior>\n");
      } else {
        os << absl::StreamFormat("        <oneOnXPrior>\n")
           << absl::StreamFormat("          <parameter idref=\"exponential.popSize\"/>\n")
           << absl::StreamFormat("        </oneOnXPrior>\n");
      }
    }

    if (run.pop_growth_rate_move_enabled()) {
      auto growth_rate_mu = run.pop_g_prior_mu() * 365.0;    // convert to per year
      auto growth_rate_scale = run.pop_g_prior_scale() * 365.0;  // convert to per year

      os << absl::StreamFormat("        <laplacePrior mean=\"%g\" scale=\"%g\">\n",
                               growth_rate_mu, growth_rate_scale)
         << absl::StreamFormat("          <parameter idref=\"exponential.growthRate\"/>\n")
         << absl::StreamFormat("        </laplacePrior>\n");
    }

    os << absl::StreamFormat("        <coalescentLikelihood idref=\"coalescent\"/>\n")
       << absl::StreamFormat("\n")
       << absl::StreamFormat("\n");
    
  } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
    os << absl::StreamFormat("        <gammaPrior idref=\"skygrid.precision.prior\"/>\n")
       << absl::StreamFormat("        <gmrfSkyGridLikelihood idref=\"skygrid\"/>\n");
    if (run.skygrid_inv_nbar_prior_alpha() != 0.0 || run.skygrid_inv_nbar_prior_beta() != 0.0) {
      os << absl::StreamFormat("        <!-- NOTE: Delphy uses an InvGamma(alpha=%g, beta=%g days) prior on N_bar = exp(mean(logPopSize)), -->\n",
                               run.skygrid_inv_nbar_prior_alpha(), run.skygrid_inv_nbar_prior_beta())
         << absl::StreamFormat("        <!-- but BEAST X does not support applying an exp() transform to a derived statistic. -->\n")
         << absl::StreamFormat("        <!-- This prior is NOT represented in this XML file. -->\n");
    }

  } else {
    throw Beast_export_error(absl::StrFormat(
        "BEAST input XML generation is not supported for the population model '%s'",
        typeid(pop_model).name()));
  }

  os << absl::StreamFormat("        <strictClockBranchRates idref=\"branchRates\"/>\n")
     << absl::StreamFormat("      </prior>\n")
     << absl::StreamFormat("      <likelihood id=\"likelihood\">\n")
     << absl::StreamFormat("        <treeDataLikelihood idref=\"treeLikelihood\"/>\n")
     << absl::StreamFormat("      </likelihood>\n")
     << absl::StreamFormat("    </joint>\n")
     << absl::StreamFormat("    <operators idref=\"operators\"/>\n")
     << absl::StreamFormat("\n");

  // Screen logger
  os << absl::StreamFormat("    <!-- write log to screen                                                     -->\n")
     << absl::StreamFormat("    <log id=\"screenLog\" logEvery=\"1000\">\n")
     << absl::StreamFormat("      <column label=\"Joint\" dp=\"4\" width=\"12\">\n")
     << absl::StreamFormat("        <joint idref=\"joint\"/>\n")
     << absl::StreamFormat("      </column>\n")
     << absl::StreamFormat("      <column label=\"Prior\" dp=\"4\" width=\"12\">\n")
     << absl::StreamFormat("        <prior idref=\"prior\"/>\n")
     << absl::StreamFormat("      </column>\n")
     << absl::StreamFormat("      <column label=\"Likelihood\" dp=\"4\" width=\"12\">\n")
     << absl::StreamFormat("        <likelihood idref=\"likelihood\"/>\n")
     << absl::StreamFormat("      </column>\n")
     << absl::StreamFormat("      <column label=\"age(root)\" sf=\"6\" width=\"12\">\n")
     << absl::StreamFormat("        <tmrcaStatistic idref=\"age(root)\"/>\n")
     << absl::StreamFormat("      </column>\n");

  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("      <column label=\"clock.rate\" sf=\"6\" width=\"12\">\n")
       << absl::StreamFormat("        <parameter idref=\"clock.rate\"/>\n")
       << absl::StreamFormat("      </column>\n");
  }
  
  os << absl::StreamFormat("    </log>\n")
     << absl::StreamFormat("\n");

  // Trace logger
  os << absl::StreamFormat("    <!-- write log to file                                                       -->\n")
     << absl::StreamFormat("    <log id=\"fileLog\" logEvery=\"%d\" fileName=\"output.log\" overwrite=\"false\">\n",
                           log_every)
     << absl::StreamFormat("      <joint idref=\"joint\"/>\n")
     << absl::StreamFormat("      <prior idref=\"prior\"/>\n")
     << absl::StreamFormat("      <likelihood idref=\"likelihood\"/>\n")
     << absl::StreamFormat("      <treeHeightStatistic idref=\"rootHeight\"/>\n")
     << absl::StreamFormat("      <tmrcaStatistic idref=\"age(root)\"/>\n")
     << absl::StreamFormat("      <treeLengthStatistic idref=\"treeLength\"/>\n");
  
  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    if (run.final_pop_size_move_enabled()) {
      os << absl::StreamFormat("      <parameter idref=\"exponential.popSize\"/>\n");
    }
    if (run.pop_growth_rate_move_enabled()) {
      os << absl::StreamFormat("      <parameter idref=\"exponential.growthRate\"/>\n");
    }
    
  } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
    os << absl::StreamFormat("      <parameter idref=\"skygrid.precision\"/>\n")
       << absl::StreamFormat("      <parameter idref=\"skygrid.logPopSize\"/>\n")
       << absl::StreamFormat("      <parameter idref=\"skygrid.cutOff\"/>\n");
    
  } else {
    throw Beast_export_error(absl::StrFormat(
        "BEAST input XML generation is not supported for the population model '%s'",
        typeid(pop_model).name()));
  }
  
  if (beast_subst.kind == Beast_subst_model_kind::hky) {
    os << absl::StreamFormat("      <parameter idref=\"kappa\"/>\n");
  } else {
    for (const auto* id : k_gtr_rate_ids) {
      os << absl::StreamFormat("      <parameter idref=\"%s\"/>\n", id);
    }
  }
  os << absl::StreamFormat("      <parameter idref=\"frequencies\"/>\n");

  for (const auto& c : calibrations) {
    os << absl::StreamFormat("      <tmrcaStatistic idref=\"%s\"/>\n", c.statistic_id);
  }

  if (run.alpha_move_enabled()) {
    os << absl::StreamFormat("      <parameter idref=\"alpha\"/>\n");
  }
  if (run.mu_move_enabled()) {
    os << absl::StreamFormat("      <parameter idref=\"clock.rate\"/>\n");
  }
  os << absl::StreamFormat("      <rateStatistic idref=\"meanRate\"/>\n");

  if (has_tip_uncertainty) {
    os << absl::StreamFormat("\n");
    os << absl::StreamFormat("      <!-- START Tip date sampling                                                 -->\n");
    for (const auto& node : index_order_traversal(tree)) {
      if (tree.at(node).is_tip() && tree.at(node).t_min != tree.at(node).t_max) {
        os << absl::StreamFormat("      <parameter idref=\"age(%s)\"/>\n",
                                 tree.at(node).name);
      }
    }
    os << absl::StreamFormat("\n")
       << absl::StreamFormat("      <!-- END Tip date sampling                                                   -->\n")
       << absl::StreamFormat("\n");
  }
  
  os << absl::StreamFormat("      <treeDataLikelihood idref=\"treeLikelihood\"/>\n")
     << absl::StreamFormat("      <strictClockBranchRates idref=\"branchRates\"/>\n");

  if (typeid(pop_model) == typeid(Exp_pop_model)) {
    os << absl::StreamFormat("      <coalescentLikelihood idref=\"coalescent\"/>\n");
    
  } else if (typeid(pop_model) == typeid(Skygrid_pop_model)) {
    os << absl::StreamFormat("      <gmrfSkyGridLikelihood idref=\"skygrid\"/>\n");
    
  } else {
    throw Beast_export_error(absl::StrFormat(
        "BEAST input XML generation is not supported for the population model '%s'",
        typeid(pop_model).name()));
  }
  
  os << absl::StreamFormat("    </log>\n")
     << absl::StreamFormat("\n");

  // Tree logger
  os << absl::StreamFormat("    <!-- write tree log to file                                                  -->\n")
     << absl::StreamFormat("    <logTree id=\"treeFileLog\" logEvery=\"%d\" nexusFormat=\"true\" fileName=\"output.trees\" sortTranslationTable=\"true\">\n",
                           tree_every)
     << absl::StreamFormat("      <treeModel idref=\"treeModel\"/>\n")
     << absl::StreamFormat("      <trait name=\"rate\" tag=\"rate\">\n")
     << absl::StreamFormat("        <strictClockBranchRates idref=\"branchRates\"/>\n")
     << absl::StreamFormat("      </trait>\n")
     << absl::StreamFormat("      <joint idref=\"joint\"/>\n")
     << absl::StreamFormat("    </logTree>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("    <!-- write state of Markov chain to checkpoint file                          -->\n")
     << absl::StreamFormat("    <logCheckpoint id=\"checkpointFileLog\" checkpointEvery=\"%d\" checkpointFinal=\"%d\" fileName=\"output.chkpt\" overwrite=\"false\"/>\n",
                           chain_length / 100, chain_length)
     << absl::StreamFormat("  </mcmc>\n")
     << absl::StreamFormat("\n")
     << absl::StreamFormat("  <report>\n")
     << absl::StreamFormat("    <property name=\"timer\">\n")
     << absl::StreamFormat("      <mcmc idref=\"mcmc\"/>\n")
     << absl::StreamFormat("    </property>\n")
     << absl::StreamFormat("  </report>\n")
     << absl::StreamFormat("\n");

  // That's it
  os << absl::StreamFormat("</beast>\n");
}

auto export_beast_input(
    const Run& run,
    std::string_view beast_version,
    std::ostream& os,
    int64_t chain_length,
    int64_t log_every,
    int64_t tree_every)
    -> void {

  if (beast_version == "2.6.2") {
    export_beast_2_6_2_input(run, os, chain_length, log_every, tree_every);
  } else if (beast_version == "2.7.7") {
    export_beast_2_7_7_input(run, os, chain_length, log_every, tree_every);
  } else if (beast_version == "X-10.5.0") {
    export_beast_X_10_5_0_input(run, os, chain_length, log_every, tree_every);
  } else {
    throw Beast_export_error(absl::StrFormat(
        "BEAST input XML generation is not supported for BEAST version '%s'; the supported versions are "
        "2.6.2, 2.7.7 and X-10.5.0",
        beast_version));
  }
}

}  // namespace delphy
