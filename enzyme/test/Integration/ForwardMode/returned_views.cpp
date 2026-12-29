// RUN: %clang++ -std=c++11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -

#include "../returned_views.h"

template <typename... T> double __enzyme_fwddiff(void *, T...);

#define CHECK(f)                                                               \
  for (int i = 0; i < 2; i++) {                                                \
    double a[2] = {2, 3}, b[2] = {5, 7}, db[2] = {0, 0};                       \
    double da[2] = {i == 0 ? 1. : 0., i == 1 ? 1. : 0.};                       \
    Arrays p = {a, b, 2}, d = {da, db, 2};                                     \
    double slope = __enzyme_fwddiff((void *)through_##f, enzyme_dup, &p, &d,   \
                                    enzyme_const, 1);                          \
    printf("%s: %f\n", #f, slope);                                             \
    APPROX_EQ(slope, i ? 2. : 3., 1e-12);                                      \
  }

int main() {
  RETURNED_VIEW_CASES(CHECK)
  CHECK(weighted)
#ifdef __OPTIMIZE__
  // Without optimization, the called function does not show that the length is
  // no number with a derivative. The compiler stops with an error there.
  COMPUTED_LENGTH_CASES(CHECK)
#endif
  return 0;
}
