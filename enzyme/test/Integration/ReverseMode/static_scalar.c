// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -

#include "../test_utils.h"

void __enzyme_autodiff(void *, ...);

static double w = 1;

static __attribute__((noinline)) double read_w(double *a) { return a[1] * w; }

static double f(double *a) {
  w = a[0] * a[0];
  return read_w(a);
}

int main(void) {
  double a[] = {2, 3}, da[] = {0, 0};
  __enzyme_autodiff((void *)f, enzyme_dup, a, da);
  TEST_EQ(da[0], 12);
  TEST_EQ(da[1], 4);
  return 0;
}
