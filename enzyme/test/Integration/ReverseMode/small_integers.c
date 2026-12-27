// RUN: %clang -std=c11 %O0TBAA %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 %O0TBAA %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -

#include "../small_integers.h"

void __enzyme_autodiff(void *, ...);

#define CHECK(f, D1, D2)                                                       \
  do {                                                                         \
    double x[2] = {5, 3}, dx[2] = {0, 0}, want = 0, y = 0, dy = 1;             \
    f(x, &want);                                                               \
    __enzyme_autodiff((void *)f, enzyme_dup, x, dx, enzyme_dup, &y, &dy);      \
    printf("%s: %f %f %f\n", #f, y, dx[0], dx[1]);                             \
    APPROX_EQ(y, want, 1e-10 * fabs(want));                                    \
    APPROX_EQ(dx[0], (D1), 1e-10 * (1 + fabs(dx[0])));                         \
    APPROX_EQ(dx[1], (D2), 1e-10 * (1 + fabs(dx[1])));                         \
  } while (0)

int main() {
  SMALL_INTEGER_CASES(CHECK);
  return 0;
}
