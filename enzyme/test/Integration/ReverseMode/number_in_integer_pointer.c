// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O0 -DPOINTER %s -S -emit-llvm -o - | not %opt - %OPloadEnzyme %enzyme -S 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O1 -DPOINTER %s -S -emit-llvm -o - | not %opt - %OPloadEnzyme %enzyme -S 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O2 -DPOINTER %s -S -emit-llvm -o - | not %opt - %OPloadEnzyme %enzyme -S 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O3 -DPOINTER %s -S -emit-llvm -o - | not %opt - %OPloadEnzyme %enzyme -S 2>&1 | FileCheck %s

// A union of a number and an integer is passed as an integer. A function that is
// called through a pointer cannot hand the derivative of the number in it back.
// This is an error, and no longer a derivative of zero.

// CHECK: error: {{.*}}No derivative available for the number in an argument of a call through a pointer

#include "../test_utils.h"

typedef union {
  double number;
  long integer;
} U;
typedef struct {
  double a, x;
} Gradient;
extern Gradient __enzyme_autodiff(void *, double, double);

static double product(U u, double x) { return u.number * x; }
static double other(U u, double x) { return 7 * u.number * x; }
static double (*const table[])(U, double) = {product, other};
static volatile int first = 0;

#ifdef POINTER
#define CALL table[first]
#else
#define CALL product
#endif

static __attribute__((noinline)) double pass_on(U u, double x) {
  return CALL(u, x);
}

static double f(double a, double x) {
  U u;
  u.number = a;
  return pass_on(u, x);
}

int main() {
  Gradient d = __enzyme_autodiff((void *)f, 2, 5);
  APPROX_EQ(d.a, 5.0, 1e-10);
  APPROX_EQ(d.x, 2.0, 1e-10);
  return 0;
}
