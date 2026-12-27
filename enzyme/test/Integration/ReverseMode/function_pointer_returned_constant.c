// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -

#include <math.h>
#include <stdio.h>

#include "../test_utils.h"

// A function that is called through a pointer returns one of two addresses, of
// which one is constant. Only the running program can tell which. The constant
// memory has no derivative, and must not change.

extern int enzyme_width;
extern int enzyme_dup;
extern int enzyme_const;

typedef struct {
  double d1, d2;
} Two;

double __enzyme_fwddiff(void *, ...);
Two __enzyme_fwddiff2(void *, ...);
void __enzyme_autodiff(void *, ...);

#define NOINLINE __attribute__((noinline))

// Keeps the compiler from replacing the pointer by the function.
static volatile int first = 0;

NOINLINE static double *pick(double *a, double *b, int i) { return i ? a : b; }
NOINLINE static double *other(double *a, double *b, int i) { return i ? b : a; }
typedef double *Pick(double *, double *, int);
static Pick *const picks[] = {pick, other};

// Used where it is returned.
static double direct(double *a, double *b, int i) {
  double *r = picks[first](a, b, i);
  return a[0] * r[0] * r[1];
}

// Returned once more, by a function that is called by its name.
NOINLINE static double *choose(double *a, double *b, int i) {
  return picks[first](a, b, i);
}
static double returned(double *a, double *b, int i) {
  double *r = choose(a, b, i);
  return a[0] * r[0] * r[1];
}

// Passed on.
NOINLINE static double product(double *p) { return p[0] * p[1]; }
static double passed(double *a, double *b, int i) {
  return a[0] * product(picks[first](a, b, i));
}

// In a struct that is returned in memory.
typedef struct {
  double *data;
  long n, m, k;
} View;
NOINLINE static View view(double *a, double *b, int i) {
  return (View){i ? a : b, 1, 2, 3};
}
NOINLINE static View otherView(double *a, double *b, int i) {
  return (View){i ? b : a, 1, 2, 3};
}
typedef View GetView(double *, double *, int);
static GetView *const views[] = {view, otherView};
static double viewed(double *a, double *b, int i) {
  View v = views[first](a, b, i);
  return a[0] * v.data[0] * v.data[1];
}

// The value is a[0] * r[0] * r[1], where r is a or b.
#ifdef FORWARD
#define CHECK(f, i)                                                            \
  {                                                                            \
    double a[2] = {2, 3}, b[2] = {5, 7}, s[2] = {1, 0}, t[2] = {0, 1};         \
    APPROX_EQ(__enzyme_fwddiff((void *)f, enzyme_dup, a, s, enzyme_const, b,   \
                               enzyme_const, i),                               \
              i ? 12 : 35, 1e-10);                                             \
    APPROX_EQ(__enzyme_fwddiff((void *)f, enzyme_dup, a, t, enzyme_const, b,   \
                               enzyme_const, i),                               \
              i ? 4 : 0, 1e-10);                                               \
    Two r = __enzyme_fwddiff2((void *)f, enzyme_width, 2, enzyme_dup, a, s, t, \
                              enzyme_const, b, enzyme_const, i);               \
    APPROX_EQ(r.d1, i ? 12 : 35, 1e-10);                                       \
    APPROX_EQ(r.d2, i ? 4 : 0, 1e-10);                                         \
  }
#else
#define CHECK(f, i)                                                            \
  {                                                                            \
    double a[2] = {2, 3}, b[2] = {5, 7}, d[3][2] = {{0}};                      \
    __enzyme_autodiff((void *)f, enzyme_dup, a, d[0], enzyme_const, b,         \
                      enzyme_const, i);                                        \
    __enzyme_autodiff((void *)f, enzyme_width, 2, enzyme_dup, a, d[1], d[2],   \
                      enzyme_const, b, enzyme_const, i);                       \
    for (int j = 0; j < 3; j++) {                                              \
      APPROX_EQ(d[j][0], i ? 12 : 35, 1e-10);                                  \
      APPROX_EQ(d[j][1], i ? 4 : 0, 1e-10);                                    \
    }                                                                          \
    APPROX_EQ(b[0], 5, 1e-10);                                                 \
    APPROX_EQ(b[1], 7, 1e-10);                                                 \
  }
#endif

int main() {
  CHECK(direct, 0);
  CHECK(direct, 1);
  CHECK(returned, 0);
  CHECK(returned, 1);
  CHECK(passed, 0);
  CHECK(passed, 1);
  CHECK(viewed, 0);
  CHECK(viewed, 1);
}
