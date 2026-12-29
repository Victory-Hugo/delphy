#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "ctpl_stl.h"

#include "absl/container/flat_hash_set.h"

#include "pop_model.h"
#include "run.h"
#include "run_config.h"

namespace delphy {

namespace {

auto read_config_text(const std::string& text) -> Run_config {
  auto is = std::istringstream{text};
  return read_run_config(is);
}

auto find_line(const std::vector<Config_report_line>& lines, Config_section section, const std::string& key)
    -> const Config_report_line* {
  for (const auto& line : lines) {
    if (line.section == section && line.key == key) { return &line; }
  }
  return nullptr;
}

}  // namespace

TEST(Run_config_test, section_names_round_trip) {
  for (auto section : k_all_config_sections) {
    EXPECT_EQ(config_section_from_string(to_string(section)), section);
  }
  EXPECT_EQ(config_section_from_string("model"), std::nullopt);
}

TEST(Run_config_test, mapping_table_has_unique_v0_options_and_no_meta_options) {
  auto seen = absl::flat_hash_set<std::string_view>{};
  for (const auto& row : config_option_table()) {
    EXPECT_TRUE(row.option.starts_with("v0-")) << row.option;
    EXPECT_TRUE(seen.insert(row.option).second) << "duplicate " << row.option;
    EXPECT_FALSE(is_config_meta_option(row.option)) << row.option;
    EXPECT_EQ(find_config_option(row.option), &row);
  }
  EXPECT_EQ(find_config_option("v0-config"), nullptr);
  EXPECT_EQ(config_key_of("v0-subst-model"), "subst-model");
}

TEST(Run_config_test, table_check_reports_unmapped_and_unregistered_options) {
  auto registered = std::vector<Cli_option_description>{};
  for (const auto& row : config_option_table()) { registered.push_back({std::string{row.option}, "", {}}); }
  registered.push_back({"help", "", {}});
  registered.push_back({"v0-config", "", {}});
  EXPECT_NO_THROW(check_config_option_table(registered));

  auto with_new = registered;
  with_new.push_back({"v0-brand-new-option", "", {}});
  EXPECT_THROW(check_config_option_table(with_new), Run_config_error);

  auto without_one = registered;
  without_one.erase(without_one.begin());
  EXPECT_THROW(check_config_option_table(without_one), Run_config_error);
}

TEST(Run_config_test, history_and_model_controls_round_trip) {
  auto config = read_config_text(
      "[schedule]\nhistory-gibbs = true\nhistory-gibbs-mode = mix-both\nhistory-storage = cached\n"
      "split-model = true\ncount-rates = true\n[output]\nhistory-profile = counts\n");
  EXPECT_THAT(config_settings_to_args(config.settings),
              testing::ElementsAre("--v0-history-gibbs=true", "--v0-history-gibbs-mode=mix-both",
                                   "--v0-history-storage=cached", "--v0-split-model=true",
                                   "--v0-count-rates=true", "--v0-history-profile=counts"));
}

TEST(Run_config_test, settings_are_grouped_by_section_and_the_last_value_wins) {
  auto settings = make_config_settings({
      {"v0-steps", "1000"},
      {"v0-subst-model", "GTR"},
      {"dry-run", "true"},
      {"v0-in-fasta", "a.fasta"},
      {"v0-steps", "2000"},
      {"v0-fix-topology", "true"}});
  ASSERT_EQ(std::ssize(settings), 4);
  EXPECT_EQ(settings[0].section, Config_section::data);
  EXPECT_EQ(settings[0].key, "in-fasta");
  EXPECT_EQ(settings[1].section, Config_section::site_model);
  EXPECT_EQ(settings[1].value, "GTR");
  EXPECT_EQ(settings[2].section, Config_section::schedule);
  EXPECT_EQ(settings[2].key, "fix-topology");
  EXPECT_EQ(settings[3].key, "steps");
  EXPECT_EQ(settings[3].value, "2000");

  EXPECT_THAT(config_settings_to_args(settings),
              testing::ElementsAre("--v0-in-fasta=a.fasta", "--v0-subst-model=GTR",
                                   "--v0-fix-topology=true", "--v0-steps=2000"));

  EXPECT_THROW(make_config_settings({{"v0-no-such-option", "1"}}), Run_config_error);
}

TEST(Run_config_test, write_then_read_gives_the_same_settings_and_skips_the_report) {
  auto config = Run_config{};
  config.settings = make_config_settings({
      {"v0-in-fasta", "dir with space/a.fasta"},
      {"v0-init-mutation-rate", "1.25e-3"},
      {"v0-pop-model", "skygrid"},
      {"v0-calibration-file", "cal.txt"},
      {"v0-log-every", "100"},
      {"v0-local-move-weights", "7.5,7.5,15,1,1"}});
  config.resolved = {{Config_section::clock, "rate", "1e-5 per day", "substitutions/site"}};
  config.notes = {"something to know"};

  auto text = run_config_to_string(config);
  EXPECT_THAT(text, testing::HasSubstr("[resolved.clock]"));
  EXPECT_THAT(text, testing::HasSubstr("# unit: substitutions/site/year\ninit-mutation-rate = 1.25e-3"));
  EXPECT_THAT(text, testing::HasSubstr("# note: something to know"));

  auto back = read_config_text(text);
  ASSERT_EQ(std::ssize(back.settings), std::ssize(config.settings));
  for (auto i = 0; i != std::ssize(back.settings); ++i) {
    EXPECT_EQ(back.settings[i].section, config.settings[i].section);
    EXPECT_EQ(back.settings[i].key, config.settings[i].key);
    EXPECT_EQ(back.settings[i].value, config.settings[i].value);
  }
  EXPECT_TRUE(back.resolved.empty());
  EXPECT_EQ(run_config_to_string(back), run_config_to_string(Run_config{.settings = config.settings, .resolved = {}, .notes = {}}));
}

TEST(Run_config_test, invalid_files_are_rejected_with_the_line_and_the_reason) {
  auto expect_error = [](const std::string& text, const std::string& fragment) {
    try {
      read_config_text(text);
      ADD_FAILURE() << "accepted: " << text;
    } catch (const Run_config_error& e) {
      EXPECT_THAT(e.what(), testing::HasSubstr(fragment)) << text;
    }
  };
  expect_error("[models]\nsteps = 1\n", "unknown section 'models'");
  expect_error("[schedule]\nsteps 1\n", "line 2: expected 'key = value'");
  expect_error("steps = 1\n", "must follow a section header");
  expect_error("[schedule]\nno-such-thing = 1\n", "unknown key 'no-such-thing'");
  expect_error("[schedule]\nsubst-model = GTR\n", "belongs in section [site_model], not [schedule]");
  expect_error("[schedule]\nsteps = 1\n# x\nsteps = 2\n", "line 4: duplicate key 'steps'");
  expect_error("[schedule]\nconfig = other.cfg\n", "cannot be set inside a configuration");
  expect_error("[output]\nwrite-config = x\n", "cannot be set inside a configuration");
  expect_error("[schedule\n", "malformed section header");
  // Resolved sections may hold any key
  EXPECT_NO_THROW(read_config_text("[resolved.schedule]\nanything = at all\n"));
}

TEST(Run_config_test, requirements_are_read_from_the_help_text) {
  using P = std::pair<std::string, std::string>;
  EXPECT_EQ(config_requirement_of("[--v0-in-tree] Meaning of"), (P{"v0-in-tree", ""}));
  EXPECT_EQ(config_requirement_of("[--v0-site-partition-file only] Keep"), (P{"v0-site-partition-file", ""}));
  EXPECT_EQ(config_requirement_of("[with --v0-threshold-partition] a,b"), (P{"v0-threshold-partition", ""}));
  EXPECT_EQ(config_requirement_of("[pop-model == skygrid] Number"), (P{"v0-pop-model", "skygrid"}));
  EXPECT_EQ(config_requirement_of("[FASTA input] FASTA file"), std::nullopt);
  EXPECT_EQ(config_requirement_of("Plain help"), std::nullopt);

  auto registered = std::vector<Cli_option_description>{
    {"v0-pop-model", "Population model", "exponential"},
    {"v0-skygrid-num-parameters", "[pop-model == skygrid] Number", "50"},
    {"v0-init-final-pop-size", "[pop-model == exponential] Initial", "3.0"},
    {"v0-in-tree", "Tree", std::nullopt},
    {"v0-in-tree-branch-lengths", "[--v0-in-tree] Meaning", std::nullopt}};
  auto notes = find_unmet_requirements(
      make_config_settings({{"v0-skygrid-num-parameters", "20"}, {"v0-init-final-pop-size", "2"},
                            {"v0-in-tree-branch-lengths", "years"}}),
      registered);
  EXPECT_THAT(notes, testing::UnorderedElementsAre(
      "--v0-skygrid-num-parameters has no effect unless --v0-pop-model is skygrid",
      "--v0-in-tree-branch-lengths has no effect without --v0-in-tree"));

  EXPECT_THAT(find_unmet_requirements(
      make_config_settings({{"v0-pop-model", "skygrid"}, {"v0-skygrid-num-parameters", "20"},
                            {"v0-in-tree", "t.nwk"}, {"v0-in-tree-branch-lengths", "years"}}),
      registered), testing::IsEmpty());
}

TEST(Run_config_test, config_arguments_come_first_and_the_command_line_wins) {
  auto filename = std::string{"run_config_tests_tmp.cfg"};
  {
    auto os = std::ofstream{filename};
    os << "[data]\nin-fasta = a.fasta\n[schedule]\nsteps = 1000\nseed = 7\n[resolved.schedule]\nsteps = 1000\n";
  }
  auto notes = std::vector<std::string>{};
  auto args = expand_config_args({"delphy", "--v0-config", filename, "--v0-seed", "9", "-n"}, &notes);
  EXPECT_THAT(args, testing::ElementsAre("delphy", "--v0-in-fasta=a.fasta", "--v0-steps=1000", "--v0-seed", "9",
                                         "-n"));
  ASSERT_EQ(std::ssize(notes), 1);
  EXPECT_THAT(notes[0], testing::HasSubstr("--v0-seed given on the command line replaces 'seed = 7'"));

  EXPECT_THAT(expand_config_args({"delphy", "--v0-config=" + filename}),
              testing::ElementsAre("delphy", "--v0-in-fasta=a.fasta", "--v0-steps=1000", "--v0-seed=7"));
  EXPECT_THROW(expand_config_args({"delphy", "--v0-config", filename, "--v0-config", filename}),
               Run_config_error);
  EXPECT_THROW(expand_config_args({"delphy", "--v0-config"}), Run_config_error);
  std::remove(filename.c_str());
  EXPECT_THROW(expand_config_args({"delphy", "--v0-config", filename}), Run_config_error);

  // No configuration: unchanged
  EXPECT_THAT(expand_config_args({"delphy", "--v0-steps", "5"}), testing::ElementsAre("delphy", "--v0-steps", "5"));
}

TEST(Run_config_test, the_report_describes_the_built_run) {
  auto pool = ctpl::thread_pool{1};
  auto tree = Phylo_tree{3};
  tree.ref_sequence = Real_sequence(20, Real_seq_letter::A);
  for (auto i = 0; i != 2; ++i) {
    tree.at(i).t = tree.at(i).t_min = tree.at(i).t_max = 0.0;
    tree.at(i).parent = 2;
  }
  tree.at(2).children = {0, 1};
  tree.at(2).t = -100.0;
  tree.at(2).t_min = -1e30;
  tree.at(2).t_max = 1e30;
  tree.root = 2;
  auto run = delphy::Run{pool, std::mt19937{1}, 1, tree};
  run.set_mu(1e-5);
  run.set_pop_model(std::make_shared<Exp_pop_model>(0.0, 365.0, 0.0, 1.0));

  auto lines = resolve_run_config(run);
  const auto* tips = find_line(lines, Config_section::data, "tips");
  ASSERT_NE(tips, nullptr);
  EXPECT_EQ(tips->value, "2");
  const auto* rate = find_line(lines, Config_section::clock, "rate");
  ASSERT_NE(rate, nullptr);
  EXPECT_THAT(rate->value, testing::HasSubstr("1e-05 per day = 0.00365 per year"));
  const auto* pop = find_line(lines, Config_section::population, "pop_at_t0");
  ASSERT_NE(pop, nullptr);
  EXPECT_THAT(pop->value, testing::HasSubstr("365 days = 1 years"));
  const auto* site_rates = find_line(lines, Config_section::site_model, "site_rates");
  ASSERT_NE(site_rates, nullptr);
  EXPECT_THAT(site_rates->value, testing::HasSubstr("none"));
  run.set_alpha_move_enabled(true);
  auto gamma_lines = resolve_run_config(run);
  site_rates = find_line(gamma_lines, Config_section::site_model, "site_rates");
  ASSERT_NE(site_rates, nullptr);
  EXPECT_THAT(site_rates->value, testing::HasSubstr("continuous Gamma"));
  const auto* terms = find_line(lines, Config_section::target, "terms");
  ASSERT_NE(terms, nullptr);
  EXPECT_THAT(terms->value, testing::HasSubstr("gridded coalescent"));
}

}  // namespace delphy
