// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s

#include "../test_utils.h"

// Forward uses a rule where an argument is a literal zero or null. It has no
// shadow of constant memory to give the rule. Then it differentiates the
// function itself and says so.

// CHECK: warning: {{.*}}The custom rule of weighted for forward mode is not used where parameter 2{{( \(w\))?}} points to constant memory
// CHECK-NOT: is not used where

extern int enzyme_width;
extern int enzyme_dup;
extern int enzyme_const;

typedef struct {
  double value, d;
} Res;

typedef struct {
  double d1, d2;
} Two;

double __enzyme_fwddiff(void *, ...);
Two __enzyme_fwddiff2(void *, ...);

// The rules give 100 times the derivative, which shows that they are used.

__attribute__((noinline)) static double power(double x, int n) {
  double res = 1;
  for (int i = 0; i <= n; i++)
    res *= x;
  return res;
}

static Res power_forward(double x, double dx, int n, int dn) {
  Res res = {power(x, n), 100 * dx * (n + 1) * power(x, n - 1)};
  return res;
}

void *__enzyme_register_derivative_power[] = {(void *)power,
                                              (void *)power_forward};

__attribute__((noinline)) static double clip(double x, double lower) {
  return x < lower ? lower : x;
}

static Res clip_forward(double x, double dx, double lower, double dlower) {
  Res res = {clip(x, lower), 100 * dx + dlower};
  return res;
}

void *__enzyme_register_derivative_clip[] = {(void *)clip,
                                             (void *)clip_forward};

__attribute__((noinline)) static double weighted(double x, const double *w) {
  return w ? x * *w : x;
}

static Res weighted_forward(double x, double dx, const double *w,
                            const double *dw) {
  Res res = {weighted(x, w), 100 * weighted(dx, w)};
  return res;
}

void *__enzyme_register_derivative_weighted[] = {(void *)weighted,
                                                 (void *)weighted_forward};

static double power0(double x) { return power(x, 0); }
static double power1(double x) { return power(x, 1); }
static double clip0(double x) { return clip(x, 0.0); }
static double clip1(double x) { return clip(x, 1.0); }
static double weighted_null(double x) { return weighted(x, 0); }
static double weighted_by(double x, const double *w) { return weighted(x, w); }

int main() {
  APPROX_EQ(__enzyme_fwddiff((void *)power0, enzyme_dup, 2.0, 1.0), 100, 1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)power1, enzyme_dup, 2.0, 1.0), 400, 1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)clip0, enzyme_dup, -2.0, 1.0), 100, 1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)clip1, enzyme_dup, -2.0, 1.0), 100, 1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)weighted_null, enzyme_dup, 2.0, 1.0), 100,
            1e-10);

  // The rule is called once for each derivative.
  Two both = __enzyme_fwddiff2((void *)clip0, enzyme_width, 2, enzyme_dup, -2.0,
                               1.0, 10.0);
  APPROX_EQ(both.d1, 100, 1e-10);
  APPROX_EQ(both.d2, 1000, 1e-10);
  both = __enzyme_fwddiff2((void *)weighted_null, enzyme_width, 2, enzyme_dup,
                           2.0, 1.0, 10.0);
  APPROX_EQ(both.d1, 100, 1e-10);
  APPROX_EQ(both.d2, 1000, 1e-10);

  double w = 3;
  APPROX_EQ(__enzyme_fwddiff((void *)weighted_by, enzyme_dup, 2.0, 1.0,
                             enzyme_const, &w),
            3, 1e-10);
  APPROX_EQ(w, 3, 1e-10);
  return 0;
}
