add_library(delphy_core
  # Source files in alphabetical order
  ancestral_tree_prober.cpp
  api.cpp  # See top of api.fbs for how to regenerate api_generated.h
  beasty_input.cpp
  beasty_output.cpp
  branch_rates.cpp
  calibration.cpp
  calibration_init.cpp
  clade_summary.cpp
  cmdline.cpp
  coalescent.cpp
  coalescent_grid.cpp
  exact_coalescent.cpp
  ctmc_bridge.cpp
  dates.cpp
  delphy_output.cpp
  evo_hky.cpp
  evo_model.cpp
  evo_subst_model.cpp
  external_tree.cpp
  freerate.cpp
  generic_tree_prober.cpp
  human_dates.cpp
  history_gibbs.cpp
  sparse_bridge.cpp
  sparse_history.cpp
  human_input.cpp
  incremental_mcc_tree.cpp
  io.cpp
  mcc_tree.cpp
  newick.cpp
  node_hmc.cpp
  phylo_tree.cpp
  phylo_tree_calc.cpp
  reference_rates.cpp
  pop_model.cpp
  skygrid_refit.cpp
  posterior_stats.cpp
  run.cpp
  run_config.cpp
  site_partition.cpp
  scalable_coalescent.cpp
  scratch_space.cpp
  sequence_utils.cpp
  site_deltas.cpp
  site_states_tree_prober.cpp
  spr_move.cpp
  spr_snapshot.cpp
  spr_study.cpp
  spr_trace.cpp
  subrun.cpp
  tree_editing.cpp
  tree_partitioning.cpp
  utree.cpp
  very_scalable_coalescent.cpp
  whole_tree_prober.cpp
  )

target_link_libraries(delphy_core
  common
  version
  Threads::Threads
  Eigen3::Eigen
  Boost::headers
  absl::check
  absl::flat_hash_map
  absl::log
  absl::log_initialize
  absl::random_random
  absl::random_bit_gen_ref
  absl::str_format
  absl::time
  Microsoft.GSL::GSL
  )
target_include_directories(delphy_core INTERFACE .)
target_include_directories(delphy_core PUBLIC ../third-party/flatbuffers/include)
target_include_directories(delphy_core PUBLIC ../third-party/ctpl)
target_include_directories(delphy_core PUBLIC ../third-party/cppcoro/include)
target_include_directories(delphy_core PUBLIC ../third-party/cxxopts/include)

# Uncomment to leave assembler intermediates around
#set_target_properties(delphy_core PROPERTIES COMPILE_FLAGS "-save-temps")
