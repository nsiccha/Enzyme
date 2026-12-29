// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 -DWIDTH=2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 -DKNOWN %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=KNOWN
// RUN: %clang -std=c11 -O2 -DKNOWN %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=KNOWN
// RUN: %clang -std=c11 -O0 -DLOADED %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli - | FileCheck %s --check-prefix=LOADED
// RUN: %clang -std=c11 -O1 -DLOADED %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli - | FileCheck %s --check-prefix=LOADED
// RUN: %clang -std=c11 -O2 -DLOADED %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli - | FileCheck %s --check-prefix=LOADED
// RUN: %clang -std=c11 -O3 -DLOADED %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli - | FileCheck %s --check-prefix=LOADED
// RUN: %clang -std=c11 -O2 -DLOADED -DWIDTH=2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli - | FileCheck %s --check-prefix=LOADED

// C passes a union of a number and an integer as an integer. A function that is
// called through a pointer cannot give back the derivative of the number:
// neither the caller nor the function knows the other. The caller refuses if it
// knows that the integer holds a number (KNOWN). If it does not, the called
// function stops when the derivative would be lost (LOADED). It must never come
// out as zero. Integers, addresses in integers and constant numbers work.

#include "../test_utils.h"
#include <stdint.h>
#include <string.h>

#ifndef WIDTH
#define WIDTH 1
#endif
#define NOINLINE __attribute__((noinline)) static

typedef union {
  double d;
  long l;
} Union;
static volatile int chosen = 0;

NOINLINE double number(Union u, double x) { return u.d * x; }
NOINLINE double number7(Union u, double x) { return 7 * u.d * x; }
static double (*const numbers[])(Union, double) = {number, number7};
NOINLINE double integer(long n, double x) { return n * x; }
NOINLINE double integer7(long n, double x) { return 7 * n * x; }
static double (*const integers[])(long, double) = {integer, integer7};
NOINLINE double address(uintptr_t p, double x) { return *(double *)p * x; }
NOINLINE double address7(uintptr_t p, double x) { return *(double *)p * x * 7; }
static double (*const addresses[])(uintptr_t, double) = {address, address7};

static double direct(Union *a, double *x) { return number(a[0], x[0]); }
static double constant_number(Union *a, double *x) {
  return numbers[chosen](a[0], x[0]);
}
static double unused(Union *a, double *x) {
  return 0 * numbers[chosen](a[0], 1) + 5 * x[0];
}
static double through_integer(long *n, double *x) {
  return integers[chosen](n[0], x[0]);
}
static double through_address(double *y, double *x) {
  return addresses[chosen]((uintptr_t)y, x[0]);
}
static double known(double *y, double *x) {
  Union u;
  u.d = y[0];
  return numbers[chosen](u, x[0]);
}

extern int enzyme_width;
void __enzyme_autodiff(void *, ...);

int main() {
  double x = 5, dx[2] = {0, 0}, y = 2, dy[2] = {0, 0};
  Union a = {.d = 2}, da[2] = {{.d = 0}, {.d = 0}};
  long n = 2, dn = 0;
#if WIDTH == 2
#define BOTH(d) &d[0], &d[1]
#define SAME(d) &d, &d
#else
#define BOTH(d) &d[0]
#define SAME(d) &d
#endif
#define VALUES(f, A, ...)                                                      \
  __enzyme_autodiff((void *)f, enzyme_width, WIDTH, A, __VA_ARGS__,            \
                    enzyme_dup, &x, BOTH(dx))
#if defined(KNOWN)
  // KNOWN: No derivative available for the number in an argument of a call
  VALUES(known, enzyme_dup, &y, BOTH(dy));
#elif defined(LOADED)
  // LOADED: The derivative of the number in an integer argument would be lost
  // LOADED-NOT: not reached
  VALUES(constant_number, enzyme_dup, &a, BOTH(da));
  printf("not reached\n");
#else
  VALUES(direct, enzyme_dup, &a, BOTH(da));
  APPROX_EQ(da[0].d, 5., 1e-12);
  APPROX_EQ(dx[0], 2., 1e-12);
  VALUES(constant_number, enzyme_const, &a);
  APPROX_EQ(dx[0], 4., 1e-12);
  VALUES(unused, enzyme_dup, &a, BOTH(da));
  APPROX_EQ(dx[0], 9., 1e-12);
  VALUES(through_integer, enzyme_dup, &n, SAME(dn));
  APPROX_EQ(dx[0], 11., 1e-12);
  VALUES(through_address, enzyme_dup, &y, BOTH(dy));
  APPROX_EQ(dx[0], 13., 1e-12);
  APPROX_EQ(dy[0], 5., 1e-12);
  APPROX_EQ(dx[WIDTH - 1], dx[0], 1e-12);
#endif
  return 0;
}
