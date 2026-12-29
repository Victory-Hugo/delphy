#include "run_config.h"

#include <algorithm>
#include <fstream>
#include <istream>
#include <map>
#include <ostream>
#include <sstream>
#include <typeinfo>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/strip.h"

#include "dates.h"
#include "evo_subst_model.h"
#include "freerate.h"
#include "pop_model.h"
#include "run.h"

namespace delphy {

auto to_string(Config_section section) -> std::string_view {
  switch (section) {
    case Config_section::data: return "data";
    case Config_section::site_model: return "site_model";
    case Config_section::clock: return "clock";
    case Config_section::population: return "population";
    case Config_section::calibration: return "calibration";
    case Config_section::target: return "target";
    case Config_section::schedule: return "schedule";
    case Config_section::output: return "output";
  }
  throw std::logic_error("unknown configuration section");
}

auto config_section_from_string(std::string_view name) -> std::optional<Config_section> {
  for (auto section : k_all_config_sections) {
    if (to_string(section) == name) { return section; }
  }
  return std::nullopt;
}

namespace {

using enum Config_section;

// Units at the interface (the command line); internally times are days since 2020-01-01 and rates are per day
constexpr auto k_years = std::string_view{"years"};
constexpr auto k_per_year = std::string_view{"1/year"};
constexpr auto k_rate_per_year = std::string_view{"substitutions/site/year"};
constexpr auto k_pop_years = std::string_view{"years (Ne x generation time)"};
constexpr auto k_steps = std::string_view{"MCMC steps"};
constexpr auto k_date = std::string_view{"ISO date"};

const Config_option_info k_config_option_table[] = {
  // data: input data, observation semantics and the starting tree
  {"v0-in-fasta", data, ""},
  {"v0-in-maple", data, ""},
  {"v0-init", data, ""},
  {"v0-init-heuristic", data, ""},
  {"v0-init-random", data, ""},
  {"v0-in-tree", data, ""},
  {"v0-in-tree-branch-lengths", data, ""},
  {"v0-human-mode", data, ""},
  {"v0-human-reference-standard", data, ""},
  {"v0-human-expected-length", data, "sites"},
  {"v0-human-reference-fasta", data, ""},
  {"v0-human-reference-id", data, ""},
  {"v0-human-metadata", data, ""},
  {"v0-human-uniform-sample-date", data, k_date},
  {"v0-human-in-variants", data, ""},
  {"v0-human-mask-file", data, ""},
  {"v0-human-callable-file", data, ""},
  {"v0-human-sample-callable-file", data, ""},
  {"v0-human-snp-only-constant-sites", data, "sites"},
  {"v0-human-max-missing-fraction", data, "fraction of sites"},

  // site_model: substitution model, site rates and site partitions
  {"v0-subst-model", site_model, ""},
  {"v0-subst-initial-exchangeabilities", site_model, "relative to G-T"},
  {"v0-subst-frequencies", site_model, ""},
  {"v0-subst-fix-exchangeabilities", site_model, ""},
  {"v0-subst-fix-frequencies", site_model, ""},
  {"v0-subst-exchangeability-prior", site_model, "log scale"},
  {"v0-site-rate-heterogeneity", site_model, ""},
  {"v0-site-rate-model", site_model, ""},
  {"v0-freerate-categories", site_model, "categories"},
  {"v0-freerate-weight-prior-concentration", site_model, ""},
  {"v0-freerate-share-prior-concentration", site_model, ""},
  {"v0-site-partition-file", site_model, ""},
  {"v0-site-partition-initial-rates", site_model, "relative rate"},
  {"v0-site-partition-fix-rates", site_model, ""},
  {"v0-site-partition-rate-prior-concentration", site_model, ""},
  {"v0-mpox-hack", site_model, ""},

  // clock
  {"v0-fix-mutation-rate", clock, ""},
  {"v0-init-mutation-rate", clock, k_rate_per_year},
  {"v0-mu-prior-alpha", clock, ""},
  {"v0-mu-prior-beta", clock, k_years},
  {"v0-mu-prior-mean", clock, k_rate_per_year},
  {"v0-mu-prior-stddev", clock, k_rate_per_year},
  {"v0-relaxed-clock", clock, ""},
  {"v0-relaxed-clock-initial-dispersion", clock, ""},
  {"v0-relaxed-clock-s-prior-mean", clock, ""},
  {"v0-relaxed-clock-fix-dispersion", clock, ""},

  // population
  {"v0-pop-model", population, ""},
  {"v0-fix-final-pop-size", population, ""},
  {"v0-init-final-pop-size", population, k_pop_years},
  {"v0-fix-pop-growth-rate", population, ""},
  {"v0-init-pop-growth-rate", population, k_per_year},
  {"v0-pop-inv-n0-prior-alpha", population, ""},
  {"v0-pop-inv-n0-prior-beta", population, k_pop_years},
  {"v0-pop-n0-prior-mean", population, k_pop_years},
  {"v0-pop-n0-prior-stddev", population, k_pop_years},
  {"v0-pop-g-prior-mu", population, k_per_year},
  {"v0-pop-g-prior-scale", population, k_per_year},
  {"v0-pop-g-prior-exponential-with-mean", population, k_per_year},
  {"v0-pop-growth-rate-min", population, k_per_year},
  {"v0-pop-growth-rate-max", population, k_per_year},
  {"v0-pop-min-pop", population, k_pop_years},
  {"v0-skygrid-type", population, ""},
  {"v0-skygrid-num-parameters", population, ""},
  {"v0-skygrid-cutoff", population, k_years},
  {"v0-skygrid-first-knot-date", population, k_date},
  {"v0-skygrid-last-knot-date", population, k_date},
  {"v0-skygrid-infer-prior-smoothness", population, ""},
  {"v0-skygrid-prior-double-half-time", population, k_years},
  {"v0-skygrid-tau", population, ""},
  {"v0-skygrid-tau-prior-alpha", population, ""},
  {"v0-skygrid-tau-prior-beta", population, ""},
  {"v0-skygrid-disable-low-pop-barrier", population, ""},
  {"v0-skygrid-low-pop-barrier-loc", population, k_pop_years},
  {"v0-skygrid-low-pop-barrier-scale", population, "log population"},
  {"v0-skygrid-inv-nbar-prior-alpha", population, ""},
  {"v0-skygrid-inv-nbar-prior-beta", population, k_pop_years},
  {"v0-skygrid-nbar-prior-mean", population, k_pop_years},
  {"v0-skygrid-nbar-prior-stddev", population, k_pop_years},

  // calibration
  {"v0-calibration-file", calibration, ""},
  {"v0-allow-free-topology-calibration", calibration, ""},
  {"v0-full-calibration-target-search", calibration, ""},

  // target: coalescent density and its discretization
  {"v0-exact-coalescent-correction", target, ""},
  {"v0-target-coal-prior-cells", target, "cells"},
  {"v0-coal-prior-init-cells", target, "cells"},
  {"v0-coal-prior-grid-tolerance", target, "nats"},
  {"v0-coal-prior-max-cells", target, "cells"},
  {"v0-coal-prior-fixed-t-step", target, k_years},
  {"v0-coal-prior-cell-growth", target, "ratio"},

  // schedule: the sampler
  {"v0-steps", schedule, k_steps},
  {"v0-threads", schedule, ""},
  {"v0-seed", schedule, ""},
  {"v0-paranoid", schedule, ""},
  {"v0-fix-topology", schedule, ""},
  {"v0-local-move-weights", schedule, "relative weights"},
  {"v0-spr-wide-fraction", schedule, "fraction"},
  {"v0-spr-wide-max-muts", schedule, "mutations"},
  {"v0-spr-narrow-max-muts", schedule, "mutations"},
  {"v0-long-range-regraft-every", schedule, "batches"},
  {"v0-long-range-regraft-count", schedule, "proposals"},
  {"v0-long-range-regraft-seed", schedule, ""},
  {"v0-long-range-regraft-full-support", schedule, "probability"},
  {"v0-long-range-regraft-full-temperature", schedule, "mutations"},
  {"v0-long-range-regraft-cross-root", schedule, ""},
  {"v0-long-range-regraft-move-missing-boundaries", schedule, ""},
  {"v0-long-range-regraft-remap-calibrations", schedule, ""},
  {"v0-local-block-every", schedule, "batches"},
  {"v0-local-block-count", schedule, "proposals"},
  {"v0-local-block-seed", schedule, ""},
  {"v0-boundary-move-order", schedule, ""},
  {"v0-auto-tune-warmup-steps", schedule, k_steps},
  {"v0-skip-fixed-tip-moves", schedule, ""},
  {"v0-local-moves-per-node-per-global-move", schedule, "moves"},
  {"v0-pop-moves-per-global-move", schedule, "moves"},
  {"v0-pop-g-move-window", schedule, k_per_year},
  {"v0-root-displace-scale-factor", schedule, "factor"},
  {"v0-fast-global-step", schedule, ""},
  {"v0-skip-redundant-repartition", schedule, ""},
  {"v0-threshold-partition", schedule, ""},
  {"v0-threshold-partition-params", schedule, ""},
  {"v0-global-scale-move", schedule, ""},
  {"v0-global-scale-window", schedule, "log scale"},
  {"v0-global-scale-moves-per-global-move", schedule, "moves"},
  {"v0-global-warp-move", schedule, ""},
  {"v0-global-warp-window", schedule, "log scale"},
  {"v0-global-scale-batch", schedule, ""},
  {"v0-substitution-moves-every", schedule, "global steps"},
  {"v0-global-scale-refit-skygrid", schedule, ""},
  {"v0-global-scale-sweeps", schedule, "sweeps"},
  {"v0-ratio-root-move", schedule, ""},
  {"v0-ratio-anchor-calibrated", schedule, ""},
  {"v0-ratio-move-weight", schedule, "relative weight"},
  {"v0-ratio-move-window", schedule, "log scale"},
  {"v0-node-hmc-trajectories", schedule, "trajectories"},
  {"v0-node-hmc-dt-scale", schedule, "factor"},
  {"v0-node-hmc-steps", schedule, "leapfrog steps"},
  {"v0-count-rates", schedule, ""},
  {"v0-split-model", schedule, ""},
  {"v0-history-storage", schedule, ""},
  {"v0-history-gibbs-mode", schedule, ""},
  {"v0-history-gibbs", schedule, ""},
  {"v0-history-gibbs-weight", schedule, "relative weight"},
  {"v0-history-gibbs-sites", schedule, "sites"},
  {"v0-site-history-refreshes", schedule, "refreshes"},
  {"v0-site-history-refresh-mode", schedule, ""},
  {"v0-site-history-refresh-weights", schedule, ""},
  {"v0-site-history-refresh-uniform-fraction", schedule, "fraction"},
  {"v0-marginal-node-time-move", schedule, ""},
  {"v0-marginal-node-time-weight", schedule, "relative weight"},
  {"v0-marginal-node-time-window", schedule, "log scale"},

  // output: files, logging and diagnostics
  {"v0-out-log-file", output, ""},
  {"v0-log-every", output, k_steps},
  {"v0-out-trees-file", output, ""},
  {"v0-tree-every", output, k_steps},
  {"v0-out-trees-digits", output, "significant digits"},
  {"v0-out-delphy-file", output, ""},
  {"v0-out-delphy-metadata-file", output, ""},
  {"v0-delphy-snapshot-every", output, k_steps},
  {"v0-out-beast-xml", output, ""},
  {"v0-out-beast-version", output, ""},
  {"v0-human-audit-report", output, ""},
  {"v0-spr-trace", output, ""},
  {"v0-spr-targets", output, ""},
  {"v0-spr-snapshots", output, ""},
  {"v0-coal-prior-trace-retargets", output, ""},
  {"v0-log-ltt-quantiles", output, ""},
  {"v0-log-coal-exact-delta", output, ""},
  {"v0-history-profile", output, ""},
  {"v0-report-timing", output, ""},
  {"v0-report-mutation-flux", output, ""},
  {"v0-batch-aligned-output", output, ""},
};

const std::string_view k_config_meta_options[] = {
  "help", "h", "version", "dry-run", "n", "v0-config", "v0-print-config", "v0-write-config"};

auto section_rank(Config_section section) -> int {
  for (auto i = 0; i != std::ssize(k_all_config_sections); ++i) {
    if (k_all_config_sections[i] == section) { return i; }
  }
  return 0;
}

auto trim(std::string_view s) -> std::string_view {
  while (not s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) { s.remove_prefix(1); }
  while (not s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) { s.remove_suffix(1); }
  return s;
}

auto option_name_of_arg(std::string_view arg) -> std::optional<std::string> {
  if (arg.starts_with("--")) {
    arg.remove_prefix(2);
    auto eq = arg.find('=');
    return std::string{arg.substr(0, eq)};
  }
  if (arg.size() >= 2 && arg[0] == '-' && arg[1] != '-') {
    return std::string{arg.substr(1, 1)};
  }
  return std::nullopt;
}

}  // namespace

auto config_option_table() -> std::span<const Config_option_info> {
  return k_config_option_table;
}

auto find_config_option(std::string_view option) -> const Config_option_info* {
  static const auto index = [] {
    auto result = absl::flat_hash_map<std::string_view, const Config_option_info*>{};
    for (const auto& row : k_config_option_table) { result[row.option] = &row; }
    return result;
  }();
  auto it = index.find(option);
  return it == index.end() ? nullptr : it->second;
}

auto config_key_of(std::string_view option) -> std::string {
  absl::ConsumePrefix(&option, "v0-");
  return std::string{option};
}

auto is_config_meta_option(std::string_view option) -> bool {
  return std::ranges::find(k_config_meta_options, option) != std::end(k_config_meta_options);
}

auto check_config_option_table(std::span<const Cli_option_description> registered) -> void {
  auto problems = std::vector<std::string>{};
  auto seen = absl::flat_hash_set<std::string_view>{};
  for (const auto& opt : registered) {
    seen.insert(opt.option);
    if (not is_config_meta_option(opt.option) && find_config_option(opt.option) == nullptr) {
      problems.push_back(absl::StrFormat("option --%s has no configuration section", opt.option));
    }
  }
  for (const auto& row : k_config_option_table) {
    if (not seen.contains(row.option)) {
      problems.push_back(absl::StrFormat("configuration key %s names no command-line option", row.option));
    }
  }
  if (not problems.empty()) {
    throw Run_config_error{"Internal error in the run configuration table: " + absl::StrJoin(problems, "; ")};
  }
}

auto config_requirement_of(std::string_view help) -> std::optional<std::pair<std::string, std::string>> {
  if (not help.starts_with('[')) { return std::nullopt; }
  auto close = help.find(']');
  if (close == std::string_view::npos) { return std::nullopt; }
  auto inside = trim(help.substr(1, close - 1));
  if (absl::ConsumePrefix(&inside, "with ")) { inside = trim(inside); }
  if (inside.starts_with("--")) {
    inside.remove_prefix(2);
    auto end = inside.find_first_of(" ,]");
    return std::pair{std::string{inside.substr(0, end)}, std::string{}};
  }
  auto eq = inside.find("==");
  if (eq != std::string_view::npos) {
    auto lhs = trim(inside.substr(0, eq));
    auto rhs = trim(inside.substr(eq + 2));
    return std::pair{"v0-" + std::string{lhs}, std::string{rhs}};
  }
  return std::nullopt;
}

auto make_config_settings(const std::vector<std::pair<std::string, std::string>>& given)
    -> std::vector<Config_setting> {
  auto last_value = std::map<std::string, std::string>{};
  for (const auto& [option, value] : given) {
    if (is_config_meta_option(option)) { continue; }
    if (find_config_option(option) == nullptr) {
      throw Run_config_error{absl::StrFormat("option --%s has no configuration section", option)};
    }
    last_value[option] = value;
  }
  auto result = std::vector<Config_setting>{};
  for (const auto& [option, value] : last_value) {
    result.push_back({find_config_option(option)->section, config_key_of(option), value});
  }
  std::ranges::stable_sort(result, [](const auto& a, const auto& b) {
    return section_rank(a.section) < section_rank(b.section);
  });
  return result;
}

auto config_settings_to_args(std::span<const Config_setting> settings) -> std::vector<std::string> {
  auto result = std::vector<std::string>{};
  for (const auto& s : settings) {
    result.push_back(absl::StrFormat("--v0-%s=%s", s.key, s.value));
  }
  return result;
}

auto find_unmet_requirements(std::span<const Config_setting> settings,
                             std::span<const Cli_option_description> registered)
    -> std::vector<std::string> {
  auto value_of = absl::flat_hash_map<std::string, std::string>{};
  for (const auto& s : settings) { value_of["v0-" + s.key] = s.value; }
  auto desc_of = absl::flat_hash_map<std::string, const Cli_option_description*>{};
  for (const auto& opt : registered) { desc_of[opt.option] = &opt; }

  auto notes = std::vector<std::string>{};
  for (const auto& s : settings) {
    auto option = "v0-" + s.key;
    auto it = desc_of.find(option);
    if (it == desc_of.end()) { continue; }
    auto req = config_requirement_of(it->second->help);
    if (not req) { continue; }
    const auto& [needed, needed_value] = *req;
    auto needed_desc = desc_of.find(needed);
    if (needed_desc == desc_of.end()) { continue; }
    auto given = value_of.find(needed);
    auto effective = std::optional<std::string>{};
    if (given != value_of.end()) {
      effective = given->second;
    } else if (needed_desc->second->default_value) {
      effective = *needed_desc->second->default_value;
    }
    auto met = needed_value.empty()
        ? (effective && *effective != "false" && *effective != "0" && given != value_of.end())
        : (effective && *effective == needed_value);
    if (not met) {
      notes.push_back(needed_value.empty()
                      ? absl::StrFormat("--%s has no effect without --%s", option, needed)
                      : absl::StrFormat("--%s has no effect unless --%s is %s", option, needed, needed_value));
    }
  }
  return notes;
}

auto write_run_config(const Run_config& config, std::ostream& os) -> void {
  os << "# Delphy run configuration, format 1 (doc/extended/run_config.md)\n"
     << "# Plain sections: command-line options without the leading '--v0-'; values are passed to the parser\n"
     << "# unchanged.  [resolved.*] sections report the state the options resolved to and are ignored on input.\n";
  for (const auto& note : config.notes) {
    os << "# note: " << note << "\n";
  }
  for (auto section : k_all_config_sections) {
    auto any = std::ranges::any_of(config.settings, [&](const auto& s) { return s.section == section; });
    if (not any) { continue; }
    os << "\n[" << to_string(section) << "]\n";
    for (const auto& s : config.settings) {
      if (s.section != section) { continue; }
      const auto* row = find_config_option("v0-" + s.key);
      if (row != nullptr && not row->unit.empty()) {
        os << "# unit: " << row->unit << "\n";
      }
      os << s.key << " = " << s.value << "\n";
    }
  }
  for (auto section : k_all_config_sections) {
    auto any = std::ranges::any_of(config.resolved, [&](const auto& r) { return r.section == section; });
    if (not any) { continue; }
    os << "\n[resolved." << to_string(section) << "]\n";
    for (const auto& r : config.resolved) {
      if (r.section != section) { continue; }
      if (not r.unit.empty()) { os << "# unit: " << r.unit << "\n"; }
      os << r.key << " = " << r.value << "\n";
    }
  }
}

auto run_config_to_string(const Run_config& config) -> std::string {
  auto os = std::ostringstream{};
  write_run_config(config, os);
  return os.str();
}

auto read_run_config(std::istream& is) -> Run_config {
  auto result = Run_config{};
  auto line = std::string{};
  auto line_number = 0;
  auto current = std::optional<Config_section>{};
  auto in_resolved = false;
  auto in_any_section = false;
  auto seen = absl::flat_hash_set<std::string>{};
  auto fail = [&](const std::string& message) {
    throw Run_config_error{absl::StrFormat("run configuration, line %d: %s", line_number, message)};
  };
  while (std::getline(is, line)) {
    ++line_number;
    auto text = trim(line);
    if (text.empty() || text.front() == '#') { continue; }
    if (text.front() == '[') {
      if (text.back() != ']') { fail(absl::StrFormat("malformed section header '%s'", text)); }
      auto name = trim(text.substr(1, text.size() - 2));
      in_resolved = absl::ConsumePrefix(&name, "resolved.");
      auto section = config_section_from_string(name);
      if (not section) {
        auto names = std::vector<std::string>{};
        for (auto s : k_all_config_sections) { names.emplace_back(to_string(s)); }
        fail(absl::StrFormat("unknown section '%s' (expected one of %s, optionally prefixed by 'resolved.')",
                             name, absl::StrJoin(names, ", ")));
      }
      current = section;
      in_any_section = true;
      continue;
    }
    auto eq = text.find('=');
    if (eq == std::string_view::npos) { fail(absl::StrFormat("expected 'key = value', got '%s'", text)); }
    if (not in_any_section) { fail("a setting must follow a section header such as [schedule]"); }
    auto key = std::string{trim(text.substr(0, eq))};
    auto value = std::string{trim(text.substr(eq + 1))};
    if (key.empty()) { fail("empty key"); }
    if (in_resolved) { continue; }
    auto option = "v0-" + key;
    if (is_config_meta_option(option) || is_config_meta_option(key)) {
      fail(absl::StrFormat("'%s' cannot be set inside a configuration", key));
    }
    const auto* row = find_config_option(option);
    if (row == nullptr) {
      fail(absl::StrFormat("unknown key '%s' (keys are command-line options without the leading '--v0-')", key));
    }
    if (row->section != *current) {
      fail(absl::StrFormat("key '%s' belongs in section [%s], not [%s]",
                           key, to_string(row->section), to_string(*current)));
    }
    if (not seen.insert(key).second) { fail(absl::StrFormat("duplicate key '%s'", key)); }
    result.settings.push_back({row->section, key, value});
  }
  std::ranges::stable_sort(result.settings, [](const auto& a, const auto& b) {
    return section_rank(a.section) < section_rank(b.section);
  });
  return result;
}

auto expand_config_args(const std::vector<std::string>& args, std::vector<std::string>* notes)
    -> std::vector<std::string> {
  auto config_file = std::optional<std::string>{};
  auto rest = std::vector<std::string>{};
  for (auto i = 0; i != std::ssize(args); ++i) {
    const auto& arg = args[i];
    if (i > 0 && (arg == "--v0-config" || arg.starts_with("--v0-config="))) {
      if (config_file) { throw Run_config_error{"--v0-config may be given only once"}; }
      if (arg == "--v0-config") {
        if (i + 1 == std::ssize(args)) { throw Run_config_error{"--v0-config needs a file name"}; }
        config_file = args[++i];
      } else {
        config_file = arg.substr(std::string_view{"--v0-config="}.size());
      }
      continue;
    }
    rest.push_back(arg);
  }
  if (not config_file) { return args; }

  auto is = std::ifstream{*config_file};
  if (not is) { throw Run_config_error{absl::StrFormat("could not read run configuration %s", *config_file)}; }
  auto config = read_run_config(is);

  auto on_command_line = absl::flat_hash_set<std::string>{};
  for (auto i = 1; i < std::ssize(rest); ++i) {
    if (auto name = option_name_of_arg(rest[i])) { on_command_line.insert(*name); }
  }
  auto result = std::vector<std::string>{};
  if (not rest.empty()) { result.push_back(rest.front()); }
  for (const auto& s : config.settings) {
    auto option = "v0-" + s.key;
    if (on_command_line.contains(option)) {
      if (notes != nullptr) {
        notes->push_back(absl::StrFormat("--%s given on the command line replaces '%s = %s' of %s",
                                         option, s.key, s.value, *config_file));
      }
      continue;
    }
    result.push_back(absl::StrFormat("--%s=%s", option, s.value));
  }
  for (auto i = 1; i < std::ssize(rest); ++i) { result.push_back(rest[i]); }
  return result;
}

namespace {

auto fmt(double x) -> std::string { return absl::StrFormat("%.10g", x); }

auto on_off(bool b) -> std::string { return b ? "on" : "off"; }

}  // namespace

auto resolve_run_config(const Run& run) -> std::vector<Config_report_line> {
  auto r = std::vector<Config_report_line>{};
  auto add = [&](Config_section section, std::string key, std::string value, std::string unit = "") {
    r.push_back({section, std::move(key), std::move(value), std::move(unit)});
  };
  const auto& tree = run.tree();
  constexpr auto days_per_year = 365.0;

  // data
  add(data, "tips", absl::StrFormat("%d", (tree.size() + 1) / 2));
  add(data, "sites", absl::StrFormat("%d", tree.num_sites()), "sites, including restored constant sites");
  add(data, "latest_tip_time", absl::StrFormat("%s (%s)", fmt(run.t_max_tip()), to_iso_date(run.t_max_tip())),
      "days since 2020-01-01");

  // site_model
  if (run.mpox_hack_enabled()) {
    add(site_model, "substitution_model", "mpox APOBEC3 two-partition model");
  } else {
    const auto& sm = run.subst_model();
    auto names = subst_model_names_of(sm.grouping, sm.frequency_mode);
    add(site_model, "substitution_model",
        absl::StrFormat("%s (code %s), frequencies %s",
                        names.empty() ? std::string{"custom"} : std::string{names.front()},
                        sm.grouping.code(), to_string(sm.frequency_mode)));
    add(site_model, "exchangeabilities", subst_model_summary(sm) + (run.subst_exchangeability_move_enabled()
                                                                     ? "sampled" : "fixed"));
    add(site_model, "frequencies",
        absl::StrFormat("%s,%s,%s,%s (%s)", fmt(sm.pi_a[Real_seq_letter::A]), fmt(sm.pi_a[Real_seq_letter::C]),
                        fmt(sm.pi_a[Real_seq_letter::G]), fmt(sm.pi_a[Real_seq_letter::T]),
                        run.subst_frequencies_move_enabled() ? "sampled" : "fixed"));
  }
  if (run.freerate()) {
    add(site_model, "site_rates",
        absl::StrFormat("FreeRate, %d categories, weights and rates sampled (current %s)",
                        run.freerate()->num_categories(), freerate_to_string(*run.freerate())));
  } else if (run.alpha_move_enabled()) {
    add(site_model, "site_rates",
        absl::StrFormat("continuous Gamma(alpha, alpha) per site, alpha sampled (current %s)", fmt(run.alpha())));
  } else {
    add(site_model, "site_rates", "none (every site rate 1)");
  }
  {
    const auto& part = run.site_partition();
    auto items = std::vector<std::string>{};
    for (auto p = 0; p != part.num_partitions(); ++p) {
      items.push_back(absl::StrFormat("%s:%d:%s", part.names[p], part.num_observed_sites[p],
                                      fmt(run.site_partition_rates()[p])));
    }
    add(site_model, "site_partitions",
        absl::StrFormat("%d [%s] (%s)", part.num_partitions(), absl::StrJoin(items, " "),
                        part.num_partitions() > 1 && run.site_partition_rate_move_enabled() ? "rates sampled"
                                                                                             : "rates fixed"),
        "name:observed sites:relative rate");
  }

  // clock
  if (run.relaxed_clock()) {
    auto summary = summarize_branch_rates(run.branch_rates(), run.tree().root);
    add(clock, "model",
        absl::StrFormat("uncorrelated lognormal relaxed clock, dispersion %s (%s), exponential prior with mean %s;"
                        " current multipliers: mean %s, coefficient of variation %s",
                        fmt(run.relaxed_clock()->s),
                        run.relaxed_clock_dispersion_move_enabled() ? "sampled" : "fixed",
                        fmt(run.relaxed_clock()->s_prior_mean), fmt(summary.mean),
                        fmt(summary.coefficient_of_variation)));
  } else {
    add(clock, "model", "strict clock");
  }
  add(clock, "rate", absl::StrFormat("%s per day = %s per year (%s)", fmt(run.mu()), fmt(run.mu() * days_per_year),
                                     run.mu_move_enabled() ? "sampled" : "fixed"),
      "substitutions/site");
  add(clock, "rate_prior",
      run.mu_move_enabled()
      ? absl::StrFormat("Gamma(shape %s, rate %s per day = %s per year)", fmt(run.mu_prior_alpha()),
                        fmt(run.mu_prior_beta()), fmt(run.mu_prior_beta() / days_per_year))
      : std::string{"none (rate fixed)"});

  // population
  {
    const Pop_model& raw = run.pop_model();
    if (typeid(raw) == typeid(Exp_pop_model)) {
      const auto& exp_pop = static_cast<const Exp_pop_model&>(raw);
      add(population, "model", "exponential growth");
      add(population, "pop_at_t0",
          absl::StrFormat("%s days = %s years (%s)", fmt(exp_pop.pop_at_t0()), fmt(exp_pop.pop_at_t0() / days_per_year),
                          run.final_pop_size_move_enabled() ? "sampled" : "fixed"),
          "Ne x generation time");
      add(population, "t0", absl::StrFormat("%s (%s)", fmt(exp_pop.t0()), to_iso_date(exp_pop.t0())),
          "days since 2020-01-01");
      add(population, "growth_rate",
          absl::StrFormat("%s per day = %s per year (%s)", fmt(exp_pop.growth_rate()),
                          fmt(exp_pop.growth_rate() * days_per_year),
                          run.pop_growth_rate_move_enabled() ? "sampled" : "fixed"),
          "e-foldings");
      add(population, "min_pop", absl::StrFormat("%s days", fmt(exp_pop.min_pop())));
      add(population, "priors",
          absl::StrFormat("n0 ~ InvGamma(%s, %s days); g ~ Laplace(%s, %s per day) on [%s, %s]",
                          fmt(run.pop_inv_n0_prior_alpha()), fmt(run.pop_inv_n0_prior_beta()),
                          fmt(run.pop_g_prior_mu()), fmt(run.pop_g_prior_scale()),
                          fmt(run.pop_g_min()), fmt(run.pop_g_max())));
    } else if (typeid(raw) == typeid(Skygrid_pop_model)) {
      const auto& sky = static_cast<const Skygrid_pop_model&>(raw);
      add(population, "model",
          absl::StrFormat("Skygrid (%s), %d knots",
                          sky.type() == Skygrid_pop_model::Type::k_staircase ? "staircase" : "log-linear",
                          std::ssize(sky.x())));
      add(population, "knots", absl::StrFormat("%s (%s) to %s (%s)", fmt(sky.x_lo()), to_iso_date(sky.x_lo()),
                                               fmt(sky.x_hi()), to_iso_date(sky.x_hi())),
          "days since 2020-01-01");
      add(population, "tau", absl::StrFormat("%s (%s)", fmt(run.skygrid_tau()),
                                             run.skygrid_tau_move_enabled() ? "sampled" : "fixed"));
      add(population, "low_pop_barrier", on_off(run.skygrid_low_gamma_barrier_enabled()));
    } else {
      add(population, "model", absl::StrFormat("%s", typeid(raw).name()));
    }
  }

  // calibration
  {
    const auto& cals = run.calibrations();
    add(calibration, "count", absl::StrFormat("%d", cals.size()));
    for (const auto& cal : cals.calibrations) {
      add(calibration, "calibration." + cal.name,
          absl::StrFormat("%s, %s, support %s to %s years before %s",
                          cal.all_tips ? std::string{"all tips"} : absl::StrFormat("%d taxa", std::ssize(cal.taxa)),
                          cal.require_monophyly ? "monophyly required" : "monophyly not required",
                          fmt(cal.prior.support_youngest_age()), fmt(cal.prior.support_oldest_age()),
                          to_iso_date(cal.reference_t)));
    }
  }

  // target
  {
    auto terms = std::vector<std::string>{"sequence likelihood of the explicit mutation histories"};
    terms.push_back(run.exact_coalescent_correction() ? "exact Kingman coalescent" : "gridded coalescent");
    if (run.has_calibrations()) { terms.push_back("calibration densities"); }
    if (run.mu_move_enabled()) { terms.push_back("clock rate prior"); }
    terms.push_back("population priors");
    if (run.alpha_move_enabled()) { terms.push_back("Gamma site-rate prior"); }
    if (run.freerate()) { terms.push_back("FreeRate weight and rate-share prior with site categories"); }
    if (run.relaxed_clock()) { terms.push_back("lognormal branch-rate prior with its dispersion prior"); }
    if (run.site_partition().num_partitions() > 1) { terms.push_back("partition rate-share prior"); }
    if (not run.mpox_hack_enabled() && run.subst_model().grouping.num_classes() > 1) {
      terms.push_back("exchangeability prior");
    }
    add(target, "terms", absl::StrJoin(terms, " + "));
    add(target, "coalescent",
        run.exact_coalescent_correction()
        ? absl::StrFormat("exact Kingman density (grid cell %s days, growth %s, used inside batches only)",
                          fmt(run.coal_prior_fixed_t_step()), fmt(run.coal_prior_cell_growth()))
        : absl::StrFormat("gridded approximation, current cell %s days, target %d cells",
                          fmt(run.coalescent_prior_t_step()), run.target_coal_prior_cells()));
  }

  // schedule
  add(schedule, "topology", run.topology_moves_enabled() ? "free" : "fixed");
  add(schedule, "parts", absl::StrFormat("%d", run.num_parts()));
  add(schedule, "local_moves_per_global_move", absl::StrFormat("%d", run.local_moves_per_global_move()));
  add(schedule, "substitution_moves_every", absl::StrFormat("%d", run.evo_moves_every()), "global steps");
  {
    const auto& lr = run.long_range_regraft_settings();
    add(schedule, "long_range_regraft",
        lr.every > 0 ? absl::StrFormat("%d after every %d batches, full support %s", lr.count, lr.every,
                                       fmt(lr.full_support))
                     : std::string{"off"});
    const auto& lb = run.local_block_settings();
    add(schedule, "local_block",
        lb.every > 0 ? absl::StrFormat("%d after every %d batches", lb.count, lb.every) : std::string{"off"});
  }
  add(schedule, "global_scale_move", on_off(run.global_scale_move_enabled()));
  add(schedule, "global_warp_move", on_off(run.global_warp_move_enabled()));
  return r;
}

}  // namespace delphy
