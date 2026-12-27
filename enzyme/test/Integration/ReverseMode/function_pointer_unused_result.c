// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -

// A function that is called through a pointer takes a derivative of its result
// in reverse mode, also where the caller does not use the result.

#include "../test_utils.h"

extern int enzyme_dup;
void __enzyme_autodiff(void *, ...);

__attribute__((noinline)) static double square(double x) { return x * x; }

__attribute__((noinline)) static double scale(double *x, double factor) {
  x[0] *= factor;
  x[1] *= factor;
  return x[0] + 7 * x[1];
}

static void ignored(const double *restrict x, double *restrict y) {
  double (*volatile f)(double) = square;
  f(x[1]);
  *y = x[0] * x[1];
}

static void compared(const double *restrict x, double *restrict y) {
  double (*volatile f)(double) = square;
  *y = f(x[1]) > 1 ? x[0] * x[1] : x[0];
}

// The function matters for what it writes.
static void writes(const double *restrict x, double *restrict y) {
  double (*volatile f)(double *, double) = scale;
  double t[2] = {x[0], x[1]};
  f(t, x[1]);
  *y = t[0] * t[1];
}

#define CHECK(FN, D1, D2)                                                      \
  do {                                                                         \
    double x[2] = {5, 3}, dx[2] = {0, 0}, y = 0, dy = 1;                       \
    __enzyme_autodiff((void *)FN, enzyme_dup, x, dx, enzyme_dup, &y, &dy);     \
    APPROX_EQ(dx[0], D1, 1e-10);                                               \
    APPROX_EQ(dx[1], D2, 1e-10);                                               \
  } while (0)

int main(void) {
  CHECK(ignored, 3, 5);
  CHECK(compared, 3, 5);
  // y = x0 * x1^3
  CHECK(writes, 27, 135);
  return 0;
}
