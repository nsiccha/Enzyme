// RUN: %clang -std=c11 -O0 -DORDER=1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 -DORDER=1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O0 -DORDER=2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 -DORDER=2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O0 -DORDER=1 -DCHECKED %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 -DORDER=1 -DCHECKED %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O0 -DORDER=2 -DCHECKED %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 -DORDER=2 -DCHECKED %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -

#include <math.h>
#include <stdio.h>

#include "../test_utils.h"

// Two functions call through the same constant table. One passes a struct with
// an address that can be constant, so that the derivatives have to compare the
// addresses. The other never does. The first one that Enzyme meets must not
// decide for both.

extern int enzyme_dup;
extern int enzyme_const;
extern int enzyme_runtime_activity;

double __enzyme_fwddiff(void *, ...);
void __enzyme_autodiff(void *, ...);

#define NOINLINE __attribute__((noinline))

// Keeps the compiler from replacing the pointer by the function.
static volatile int first = 0;

NOINLINE static double *pick(double *a, double *b, int i) { return i ? a : b; }
NOINLINE static double *other(double *a, double *b, int i) { return i ? b : a; }
static double *(*const picks[])(double *, double *, int) = {pick, other};

typedef struct {
  double *data;
  long n;
} Box;
NOINLINE static double product(Box *x) { return x->data[0] * x->data[1]; }
NOINLINE static double twice(Box *x) { return 2 * x->data[0] * x->data[1]; }
static double (*const uses[])(Box *) = {product, twice};

NOINLINE static double mixed(double *a, double *b, int i) {
  Box x = {picks[first](a, b, i), 2};
  return a[0] * uses[first](&x);
}
NOINLINE static double plain(double *a) {
  Box x = {a, 2};
  return uses[first](&x);
}

#if ORDER == 1
static double f(double *a, double *b, int i) {
  return plain(a) + mixed(a, b, i);
}
#else
static double f(double *a, double *b, int i) {
  return mixed(a, b, i) + plain(a);
}
#endif

#ifdef CHECKED
#define ACTIVITY enzyme_runtime_activity,
#else
#define ACTIVITY
#endif

int main() {
  for (int i = 0; i < 2; i++) {
    double a[2] = {2, 3}, b[2] = {5, 7}, d[2] = {0, 0};
#ifdef FORWARD
    double s[2] = {1, 0}, t[2] = {0, 1};
    d[0] = __enzyme_fwddiff((void *)f, ACTIVITY enzyme_dup, a, s, enzyme_const,
                            b, enzyme_const, i);
    d[1] = __enzyme_fwddiff((void *)f, ACTIVITY enzyme_dup, a, t, enzyme_const,
                            b, enzyme_const, i);
#else
    __enzyme_autodiff((void *)f, ACTIVITY enzyme_dup, a, d, enzyme_const, b,
                      enzyme_const, i);
#endif
    APPROX_EQ(d[0], i ? 15 : 38, 1e-10);
    APPROX_EQ(d[1], i ? 6 : 2, 1e-10);
    APPROX_EQ(b[0], 5, 1e-10);
    APPROX_EQ(b[1], 7, 1e-10);
  }
}
