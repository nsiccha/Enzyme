// RUN: %clang -std=c11 %O0TBAA %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 %O0TBAA %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -

#include "../small_integers.h"

extern int enzyme_width;
void __enzyme_fwddiff(void *, ...);

#define CHECK(f, D1, D2)                                                       \
  do {                                                                         \
    double x[2] = {5, 3}, d1[2] = {1, 0}, d2[2] = {0, 1};                      \
    double want = 0, y = 0, dy1 = 0, dy2 = 0;                                  \
    f(x, &want);                                                               \
    __enzyme_fwddiff((void *)f, enzyme_width, 2, enzyme_dup, x, d1, d2,        \
                     enzyme_dup, &y, &dy1, &dy2);                              \
    printf("%s: %f %f %f\n", #f, y, dy1, dy2);                                 \
    APPROX_EQ(y, want, 1e-10 * fabs(want));                                    \
    APPROX_EQ(dy1, (D1), 1e-10 * (1 + fabs(dy1)));                             \
    APPROX_EQ(dy2, (D2), 1e-10 * (1 + fabs(dy2)));                             \
  } while (0)

int main() {
  SMALL_INTEGER_CASES(CHECK);
  return 0;
}
