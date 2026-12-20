# The test-only translation unit keeps production targets and public headers untouched.
file(READ "${PROJECT_SOURCE_DIR}/core/run.cpp" impl)
string(REPLACE "step_ += steps_before_next_global_move;"
  "step_ += steps_before_next_global_move;
      extern auto b11_boundary(Run&) -> void;
      if (step_ == next_global_move_step_) { b11_boundary(*this); }" impl "${impl}")
string(REPLACE "if (log_ratio >= 0.0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_ratio)) {
    ++exact_batches_accepted_;"
  "extern auto b11_gate(const Run&, double, bool) -> bool;
  if (b11_gate(*this, log_ratio, log_ratio >= 0.0 || absl::Uniform(bitgen_, 0.0, 1.0) < std::exp(log_ratio))) {
    ++exact_batches_accepted_;" impl "${impl}")
if(NOT impl MATCHES "b11_boundary" OR NOT impl MATCHES "b11_gate")
  message(FATAL_ERROR "Missing B11 test hooks")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/hooked.cpp" "${impl}")
add_library(b11_main OBJECT EXCLUDE_FROM_ALL main.cpp)
target_link_libraries(b11_main PRIVATE delphy_core)
target_include_directories(b11_main PRIVATE "${PROJECT_SOURCE_DIR}/b10test")
add_executable(b11_live EXCLUDE_FROM_ALL "${CMAKE_CURRENT_BINARY_DIR}/hooked.cpp" $<TARGET_OBJECTS:b11_main>)
add_executable(b11_original EXCLUDE_FROM_ALL $<TARGET_OBJECTS:b11_main>)
foreach(target IN ITEMS b11_live b11_original)
  target_link_libraries(${target} PRIVATE delphy_core crypto)
endforeach()
add_executable(lr_smalltree EXCLUDE_FROM_ALL lr_smalltree.cpp)
target_link_libraries(lr_smalltree PRIVATE delphy_core)
