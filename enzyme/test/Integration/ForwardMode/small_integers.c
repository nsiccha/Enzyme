// RUN: %clang -std=c11 %O0TBAA %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 %O0TBAA %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -

#include "../small_integers.h"

void __enzyme_fwddiff(void *, ...);

#define CHECK(f, D1, D2)                                                       \
  do {                                                                         \
    double x[2] = {5, 3}, want = 0;                                            \
    f(x, &want);                                                               \
    for (int i = 0; i < 2; i++) {                                              \
      double dx[2] = {i == 0, i == 1}, y = 0, dy = 0;                          \
      __enzyme_fwddiff((void *)f, enzyme_dup, x, dx, enzyme_dup, &y, &dy);     \
      printf("%s: %f %f\n", #f, y, dy);                                        \
      APPROX_EQ(y, want, 1e-10 * fabs(want));                                  \
      APPROX_EQ(dy, (i == 0 ? (D1) : (D2)), 1e-10 * (1 + fabs(dy)));           \
    }                                                                          \
  } while (0)

int main() {
  SMALL_INTEGER_CASES(CHECK);
  return 0;
}
