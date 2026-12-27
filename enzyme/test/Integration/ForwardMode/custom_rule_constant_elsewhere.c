// RUN: %clang -std=c11 -O2 -DELSEWHERE %s -S -emit-llvm -o %t.ll
// RUN: %clang -std=c11 -O0 -DCOMPARES %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -extra-module=%t.ll -
// RUN: %clang -std=c11 -O2 -DCOMPARES %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -extra-module=%t.ll -
// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli -extra-module=%t.ll - | FileCheck %s
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli -extra-module=%t.ll - | FileCheck %s
// RUN: %clang -std=c11 -O2 -DWIDTH %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli -extra-module=%t.ll - | FileCheck %s

#include "../test_utils.h"

// A function that another file defines can only be differentiated by its rule.
// Called through a pointer, the rule gets a constant argument as its own
// shadow. It has to compare the two, or the program stops.

// CHECK: Enzyme: scaled, which has a custom rule, is called where parameter 2{{( \(w\))?}} points to constant memory.
// CHECK-SAME: It reads from there without a check

extern int enzyme_width;
extern int enzyme_dup;
extern int enzyme_const;

double scaled(double x, const double *w);
double scaled7(double x, const double *w);

#ifdef ELSEWHERE
double scaled(double x, const double *w) { return x * *w; }
double scaled7(double x, const double *w) { return 7 * x * *w; }
#else

typedef struct {
  double value, d;
} Res;

typedef struct {
  double d1, d2;
} Two;

double __enzyme_fwddiff(void *, ...);
Two __enzyme_fwddiff2(void *, ...);

static Res forward(double x, double dx, const double *w, const double *dw) {
  Res res = {x * *w, dx * *w};
#ifdef COMPARES
  if (dw != w)
#endif
    res.d += x * *dw;
  return res;
}
static Res forward7(double x, double dx, const double *w, const double *dw) {
  Res res = forward(7 * x, 7 * dx, w, dw);
  return res;
}
void *__enzyme_register_derivative_scaled[] = {(void *)scaled, (void *)forward};
void *__enzyme_register_derivative_scaled7[] = {(void *)scaled7,
                                                (void *)forward7};

typedef double Scaled(double, const double *);
static Scaled *const table[] = {scaled, scaled7};
static volatile int first = 0;
static double f(double x, const double *w) { return table[first](x, w); }

int main() {
  double w = 3, dw = 1;
#ifdef WIDTH
  __enzyme_fwddiff2((void *)f, enzyme_width, 2, enzyme_dup, 2.0, 1.0, 10.0,
                    enzyme_const, &w);
#else
  APPROX_EQ(
      __enzyme_fwddiff((void *)f, enzyme_dup, 2.0, 1.0, enzyme_dup, &w, &dw), 5,
      1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)f, enzyme_dup, 2.0, 1.0, enzyme_const, &w),
            3, 1e-10);
#endif
  return 0;
}
#endif
