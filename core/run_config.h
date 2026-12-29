#ifndef DELPHY_RUN_CONFIG_H_
#define DELPHY_RUN_CONFIG_H_

#include <iosfwd>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace delphy {

class Run;

// A run configuration is the set of command-line options of a run, grouped by what each option is
// responsible for, together with a report of the state that the options resolved to once the run was
// built (see doc/extended/run_config.md).  The text form is
//
//   # comment
//   [site_model]
//   subst-model = GTR+FO
//   [resolved.site_model]
//   substitution_model = GTR (code 012345), frequencies estimated
//
// The keys of the plain sections are the long command-line option names without the leading "v0-", and
// every value is passed to the command-line parser unchanged, so a configuration builds exactly the run
// that the equivalent command line builds.  The [resolved.*] sections are a report: they are written for
// inspection and skipped on input.

struct Run_config_error : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class Config_section {
  data,         // input data, observation semantics and the starting tree
  site_model,   // substitution model, site rates and site partitions
  clock,        // clock rate and its prior
  population,   // coalescent population curve and its priors
  calibration,  // node-age calibrations
  target,       // which coalescent density the sampler targets and how it is discretized
  schedule,     // sampler: steps, threads, seed, moves and their frequencies, fixed topology
  output        // files, logging and diagnostics; no effect on the sampled chain
};
inline constexpr Config_section k_all_config_sections[] = {
  Config_section::data, Config_section::site_model, Config_section::clock, Config_section::population,
  Config_section::calibration, Config_section::target, Config_section::schedule, Config_section::output};

auto to_string(Config_section section) -> std::string_view;
auto config_section_from_string(std::string_view name) -> std::optional<Config_section>;

// One row of the mapping between command-line options and configuration keys
struct Config_option_info {
  std::string_view option;  // long option name, e.g. "v0-subst-model"
  Config_section section;
  std::string_view unit;    // unit of a numeric value at the interface; empty when unitless or not numeric
};

// The mapping table, one row per configurable option, in section order
auto config_option_table() -> std::span<const Config_option_info>;

// The row of `option`, or nullptr if the option is not configurable (help, version, dry-run and the
// configuration options themselves)
auto find_config_option(std::string_view option) -> const Config_option_info*;

// Configuration key of an option ("v0-subst-model" -> "subst-model")
auto config_key_of(std::string_view option) -> std::string;

// Options that describe how a configuration is read or written; they never appear in one
auto is_config_meta_option(std::string_view option) -> bool;

// A registered command-line option, as needed to check the mapping table and the dependencies
struct Cli_option_description {
  std::string option;
  std::string help;
  std::optional<std::string> default_value;
};

// Throws Run_config_error naming every registered option that has no row in the mapping table, and every row
// whose option is not registered
auto check_config_option_table(std::span<const Cli_option_description> registered) -> void;

// The prerequisite stated at the start of an option's help text: "[--v0-foo]" or "[--v0-foo only]" ->
// ("v0-foo", ""), "[pop-model == skygrid]" -> ("v0-pop-model", "skygrid"); nullopt if there is none
auto config_requirement_of(std::string_view help) -> std::optional<std::pair<std::string, std::string>>;

struct Config_setting {
  Config_section section;
  std::string key;    // configuration key
  std::string value;  // value as given on the command line ("true" for a flag)
};

struct Config_report_line {
  Config_section section;
  std::string key;
  std::string value;
  std::string unit;
};

struct Run_config {
  std::vector<Config_setting> settings;      // requested options, sorted by section and key
  std::vector<Config_report_line> resolved;  // effective state; informational
  std::vector<std::string> notes;            // dependencies that are not met, overridden values
};

// Canonical settings of the given (option, value) pairs; a later value of the same option replaces an earlier one.
// Meta options are dropped.  Throws Run_config_error for an option without a row in the mapping table.
auto make_config_settings(const std::vector<std::pair<std::string, std::string>>& given)
    -> std::vector<Config_setting>;

// Command-line arguments that build the same run: "--v0-<key>=<value>" for every setting
auto config_settings_to_args(std::span<const Config_setting> settings) -> std::vector<std::string>;

// Notes on settings whose prerequisite (see config_requirement_of) is not met, so that they have no effect
auto find_unmet_requirements(std::span<const Config_setting> settings,
                             std::span<const Cli_option_description> registered)
    -> std::vector<std::string>;

auto write_run_config(const Run_config& config, std::ostream& os) -> void;
auto run_config_to_string(const Run_config& config) -> std::string;

// Reads the settings of a configuration; [resolved.*] sections are checked for syntax and skipped.  Throws
// Run_config_error with the line number on an unknown section, an unknown key, a key in the wrong section, a
// duplicate key or a line that is neither a comment, a section header nor "key = value".
auto read_run_config(std::istream& is) -> Run_config;

// Replaces "--v0-config FILE" (or "--v0-config=FILE") in a command line by the arguments of the configuration.  An
// option that also appears on the command line keeps its command-line value, and a note says so in `notes`.  The
// configuration's arguments come first, right after the program name.  Without --v0-config the arguments are
// returned unchanged.
auto expand_config_args(const std::vector<std::string>& args, std::vector<std::string>* notes = nullptr)
    -> std::vector<std::string>;

// Report of the state of a built run: what each model component resolved to, in interface units next to the
// internal ones, and which terms make up the target density
auto resolve_run_config(const Run& run) -> std::vector<Config_report_line>;

}  // namespace delphy

#endif // DELPHY_RUN_CONFIG_H_
