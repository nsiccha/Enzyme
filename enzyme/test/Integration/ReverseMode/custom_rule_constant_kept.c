// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 >/dev/null | FileCheck %s
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 >/dev/null | FileCheck %s
// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>/dev/null | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>/dev/null | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>/dev/null | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>/dev/null | %lli -
// RUN: %clang -std=c11 -O0 -DLENGTH %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LENGTH
// RUN: %clang -std=c11 -O2 -DLENGTH %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=LENGTH

// The first part of a rule compares the shadow with the argument, and keeps the
// answer for the second part. That one writes only if the two are different.
// Enzyme cannot see what the kept value means, so it only warns.

// CHECK: warning: {{.*}}The custom rule of squares is used where parameter 1{{( \(x\))?}} points to constant memory.

// With LENGTH, the rule keeps a length and never compares the addresses. The
// loop over it is no such check.

// LENGTH: Cannot use the custom rule of squares where parameter 1{{( \(x\))?}} points to constant memory. {{.*}}It writes there without a check, which would change the constant memory

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../test_utils.h"

extern int enzyme_dup;
extern int enzyme_out;
extern int enzyme_const;
double __enzyme_autodiff(void *, ...);

__attribute__((noinline)) static void squares(const double *x, double *y,
                                              double c) {
  y[0] = c * x[0] * x[0];
  y[1] = c * x[1] * x[1];
}

#ifdef LENGTH
static volatile size_t length = 2;
typedef struct {
  size_t n;
  double x[2];
} Tape;

static Tape *squares_augment(const double *x, double *dx, double *y, double *dy,
                             double c) {
  Tape *t = (Tape *)malloc(sizeof(Tape));
  t->n = length;
  t->x[0] = x[0];
  t->x[1] = x[1];
  squares(x, y, c);
  return t;
}
static double squares_reverse(const double *x, double *dx, double *y,
                              double *dy, double c, Tape *t) {
  double dc = 0;
  for (size_t i = 0; i < t->n; i++) {
    dc += dy[i] * t->x[i] * t->x[i];
    dx[i] += 2 * c * t->x[i] * dy[i];
    dy[i] = 0;
  }
  free(t);
  return dc;
}
#else
typedef struct {
  double x0, x1;
  int same;
} Tape;

static Tape *squares_augment(const double *x, double *dx, double *y, double *dy,
                             double c) {
  Tape *t = (Tape *)malloc(sizeof(Tape));
  t->x0 = x[0];
  t->x1 = x[1];
  t->same = dx == x;
  squares(x, y, c);
  return t;
}
static double squares_reverse(const double *x, double *dx, double *y,
                              double *dy, double c, Tape *t) {
  double dc = dy[0] * t->x0 * t->x0 + dy[1] * t->x1 * t->x1;
  if (!t->same) {
    dx[0] += 2 * c * t->x0 * dy[0];
    dx[1] += 2 * c * t->x1 * dy[1];
  }
  dy[0] = dy[1] = 0;
  free(t);
  return dc;
}
#endif

void *__enzyme_register_gradient_squares[] = {
    (void *)squares, (void *)squares_augment, (void *)squares_reverse};

static double use(const double *x, double c) {
  double y[2];
  squares(x, y, c);
  return y[0] * 3 + y[1];
}

int main() {
  double x[2] = {2, 3}, dx[2] = {0, 0};
  double dc = __enzyme_autodiff((void *)use, enzyme_const, x, enzyme_out, 5.0);
  APPROX_EQ(dc, 21, 1e-10);
  APPROX_EQ(x[0], 2, 1e-10);
  APPROX_EQ(x[1], 3, 1e-10);
  dc = __enzyme_autodiff((void *)use, enzyme_dup, x, dx, enzyme_out, 5.0);
  APPROX_EQ(dc, 21, 1e-10);
  APPROX_EQ(dx[0], 60, 1e-10);
  APPROX_EQ(dx[1], 30, 1e-10);
}
