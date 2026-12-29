project(tests)

add_executable(tests
  # Source files in alphabetical order
  ancestral_tree_prober_tests.cpp
  api_tests.cpp
  boundary_schedule_tests.cpp
  branch_rates_tests.cpp
  calibration_tests.cpp
  clade_summary_tests.cpp
  coalescent_grid_tests.cpp
  coalescent_tests.cpp
  ctmc_bridge_tests.cpp
  dates_tests.cpp
  distributions_tests.cpp
  evo_subst_model_tests.cpp
  exact_coalescent_correction_tests.cpp
  exact_free_topology_tests.cpp
  exact_skygrid_mcmc_tests.cpp
  exact_skygrid_tests.cpp
  external_tree_tests.cpp
  freerate_tests.cpp
  fast_global_step_tests.cpp
  float32_deep_time_tests.cpp
  free_topology_calibration_tests.cpp
  generic_tree_prober_tests.cpp
  global_scale_move_tests.cpp
  global_warp_move_tests.cpp
  history_gibbs_mcmc_tests.cpp
  history_gibbs_tests.cpp
  hky_reference_tests.cpp
  human_dates_tests.cpp
  human_input_tests.cpp
  human_observation_tests.cpp
  interval_set_tests.cpp
  io_tests.cpp
  joint_model_mcmc_tests.cpp
  kernel_balance_tests.cpp
  local_block_update_tests.cpp
  long_range_regraft_tests.cpp
  missation_map_tests.cpp
  newick_tests.cpp
  no_bit_gen_tests.cpp
  phylo_tree_calc_tests.cpp
  phylo_tree_tests.cpp
  pop_model_tests.cpp
  relaxed_clock_tests.cpp
  pop_moves_prior_recovery_tests.cpp
  posterior_stats_tests.cpp
  ratio_moves_tests.cpp
  local_ratio_move_tests.cpp
  node_hmc_tests.cpp
  ref_site_stats_tests.cpp
  run_config_tests.cpp
  run_diagnostics_tests.cpp
  safe_gamma_math_tests.cpp
  scalable_coalescent_tests.cpp
  scratch_space_tests.cpp
  sequence_overlay_tests.cpp
  sequence_tests.cpp
  sequence_utils_tests.cpp
  site_partition_tests.cpp
  site_rate_gamma_tests.cpp
  site_states_tree_prober_tests.cpp
  skygrid_acceptance_tests.cpp
  spr_move_tests.cpp
  spr_study_tests.cpp
  deterministic_abseil_containers_tests.cpp
  subst_model_mcmc_tests.cpp
  tests_main.cpp
  tree_editing_tests.cpp
  tree_integrity_tolerance_tests.cpp
  tree_tests.cpp
  utree_tests.cpp
  very_scalable_coalescent_tests.cpp
  whole_tree_prober_tests.cpp
  )

target_link_libraries(tests
  common
  delphy_core
  GTest::gtest
  GTest::gmock)

if(EMSCRIPTEN)
  target_link_options(tests PRIVATE
    ${WASM_LINKER_FLAGS}
    -sPTHREAD_POOL_SIZE=4
    # Without this, Emscripten's EXIT_RUNTIME defaults to false and the Node.js
    # process always exits with code 0, silently swallowing test failures.
    -sEXIT_RUNTIME=1
  )
  # Create a shell script wrapper so tests can be run as ./tests
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/tests"
    CONTENT "#!/bin/sh\ndir=$(dirname \"$0\")\nexec node \"$dir/$<TARGET_FILE_NAME:tests>\" \"$@\"\n"
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                     GROUP_READ GROUP_EXECUTE
                     WORLD_READ WORLD_EXECUTE
  )
endif()

# Uncomment to leave assembler intermediates around
#set_target_properties(tests PROPERTIES COMPILE_FLAGS "-save-temps")

# Small-tree verification of the long-range regraft and of the local block update against an independent reference
# (see lr_verify/lr_verify.cpp and lr_verify/block_verify.cpp).
# Not part of the unit-test executable because its statistical modes run for minutes to hours.
if(NOT EMSCRIPTEN)
  add_executable(lr_verify lr_verify/lr_verify.cpp)
  target_link_libraries(lr_verify common delphy_core)
  add_executable(lr_tree_check lr_verify/lr_tree_check.cpp)
  target_link_libraries(lr_tree_check common delphy_core)
  add_executable(lr_shortlist_audit lr_verify/lr_shortlist_audit.cpp)
  target_link_libraries(lr_shortlist_audit common delphy_core)
  add_executable(block_verify lr_verify/block_verify.cpp)
  target_link_libraries(block_verify common delphy_core)
  # One-step correspondence with the research version of the local block update (lr_verify/research_block)
  add_executable(block_research_step lr_verify/block_research_step.cpp)
  target_link_libraries(block_research_step common delphy_core)
endif()
