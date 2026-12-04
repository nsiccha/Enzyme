set(LLVM_LINK_COMPONENTS Support)
add_llvm_executable(EnzymeTypeTreeInsertionTest EXCLUDE_FROM_ALL tree_insertion.cpp)
target_include_directories(EnzymeTypeTreeInsertionTest
                           PRIVATE ${ENZYME_SOURCE_DIR}/Enzyme)
set_target_properties(
  EnzymeTypeTreeInsertionTest
  PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

# Run regression and unit tests
add_lit_testsuite(
  check-typeanalysis
  "Running enzyme regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${ENZYME_TEST_DEPS}
  EnzymeTypeTreeInsertionTest
  ARGS
  -v)

set_target_properties(check-typeanalysis PROPERTIES FOLDER "Tests")
