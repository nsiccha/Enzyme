# Run regression and unit tests
add_lit_testsuite(
  check-enzyme-runattributor
  "Running enzyme tests of the Attributor run before differentiation"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${ENZYME_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-enzyme-runattributor PROPERTIES FOLDER "Tests")
