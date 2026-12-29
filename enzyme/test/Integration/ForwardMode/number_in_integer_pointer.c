// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -

// A union of a number and an integer, passed as an integer to a function that is
// called through a pointer, and an integer that is one.

#include "../test_utils.h"

typedef union {
  double number;
  long integer;
} U;
extern double __enzyme_fwddiff(void *, double, double, double, double);

static double product(U u, U n, double x) { return u.number * x * n.integer; }
static double other(U u, U n, double x) { return 7 * u.number * x; }
static double (*const table[])(U, U, double) = {product, other};
static volatile int first = 0;

static __attribute__((noinline)) double pass_on(U u, U n, double x) {
  return table[first](u, n, x);
}

static double f(double a, double x) {
  U u, n;
  u.number = a;
  n.integer = first + 3;
  return pass_on(u, n, x);
}

int main() {
  APPROX_EQ(__enzyme_fwddiff((void *)f, 2, 1, 5, 0), 15.0, 1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)f, 2, 0, 5, 1), 6.0, 1e-10);
  return 0;
}
