// RUN: %clang++ -std=c++11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -

#include "../returned_views.h"

template <typename... T> void __enzyme_autodiff(void *, T...);

// The product of 2 and 3 from the first array. The second one may be constant.
#define CHECK(f)                                                               \
  for (int constant = 0; constant < 2; constant++) {                           \
    double a[2] = {2, 3}, b[2] = {5, 7}, da[2] = {0, 0}, db[2] = {0, 0};       \
    Arrays p = {a, b, 2}, d = {da, constant ? b : db, 2};                      \
    __enzyme_autodiff((void *)through_##f, enzyme_dup, &p, &d, enzyme_const,   \
                      1);                                                      \
    printf("%s: %f %f\n", #f, da[0], da[1]);                                   \
    APPROX_EQ(da[0], 3., 1e-12);                                               \
    APPROX_EQ(da[1], 2., 1e-12);                                               \
    APPROX_EQ(b[0], 5., 1e-12);                                                \
    APPROX_EQ(db[0], 0., 1e-12);                                               \
  }

int main() {
  RETURNED_VIEW_CASES(CHECK)
  COMPUTED_LENGTH_CASES(CHECK)
#ifdef __OPTIMIZE__
  // Without optimization, the caller does not show that it only uses the number
  // as a length. The compiler stops with an error there, because the called
  // function cannot get a derivative of that number.
  CHECK(weighted)
#endif
  return 0;
}
