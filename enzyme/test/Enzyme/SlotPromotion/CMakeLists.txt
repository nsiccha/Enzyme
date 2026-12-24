# Run regression and unit tests
add_lit_testsuite(
  check-enzyme-slotpromotion
  "Running enzyme stack slot promotion tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${ENZYME_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-enzyme-slotpromotion PROPERTIES FOLDER "Tests")
