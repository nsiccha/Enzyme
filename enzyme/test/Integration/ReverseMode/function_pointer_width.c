// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-inline=1 -S | %lli -

#include "../test_utils.h"

#include <math.h>

// Functions that are called through a pointer, differentiated in Reverse with
// two and with three derivatives at once and with one, in the same program. The
// code that calls them passes all shadows of an argument together.

void __enzyme_autodiff(void *, ...);

typedef struct {
  double a, b;
} Pair;

typedef struct {
  double a, b, c;
} Triple;

__attribute__((noinline)) static double square(double x) { return x * x; }
__attribute__((noinline)) static double cube(double x) { return x * x * x; }
__attribute__((noinline)) static float squaref(float x) { return x * x; }
__attribute__((noinline)) static int sign(double x) { return x < 0 ? -1 : 1; }
__attribute__((noinline)) static _Bool positive(double x) { return x > 0; }

__attribute__((noinline)) static double *scale_second(double *p) {
  p[1] *= 3;
  return p + 1;
}

__attribute__((noinline)) static Pair product_and_sum(double x, double y) {
  Pair r = {x * y, x + y};
  return r;
}

__attribute__((noinline)) static Triple three(double x, double y) {
  Triple r = {x * y, x + y, x * x};
  return r;
}

__attribute__((noinline)) static void store_square(double *p, double x) {
  *p = x * x;
}

__attribute__((noinline)) static double norm(double *p, int n) {
  double s = 0;
  for (int i = 0; i < n; i++)
    s += p[i] * p[i];
  return sqrt(s);
}

// Each reads its pointer from a volatile variable, so no optimization can call
// the function directly.

static void value(const double *restrict x, double *restrict y) {
  double (*volatile f)(double) = square;
  *y = f(x[0]);
}

static void value_used_twice(const double *restrict x, double *restrict y) {
  double (*volatile f)(double) = square;
  double v = f(x[0]);
  *y = v * x[1] + v * v;
}

static void in_a_loop(const double *restrict x, double *restrict y) {
  double (*volatile f[2])(double) = {square, cube};
  double v = x[0];
  for (int i = 0; i < 3; i++)
    v = f[i % 2](v) * 0.5;
  *y = v;
}

static void returns_float(const double *restrict x, double *restrict y) {
  float (*volatile f)(float) = squaref;
  *y = f((float)x[0]) * x[1];
}

static void returns_pointer(const double *restrict x, double *restrict y) {
  double *(*volatile f)(double *) = scale_second;
  double t[2] = {x[0], x[1]};
  *y = *f(t) * x[0];
}

static void returns_pair(const double *restrict x, double *restrict y) {
  Pair (*volatile f)(double, double) = product_and_sum;
  Pair r = f(x[0], x[1]);
  *y = r.a * r.b;
}

static void returns_triple(const double *restrict x, double *restrict y) {
  Triple (*volatile f)(double, double) = three;
  Triple r = f(x[0], x[1]);
  *y = r.a * r.b + r.c;
}

static void returns_nothing(const double *restrict x, double *restrict y) {
  void (*volatile f)(double *, double) = store_square;
  double t;
  f(&t, x[0]);
  *y = t * x[1];
}

static void returns_int(const double *restrict x, double *restrict y) {
  int (*volatile f)(double) = sign;
  *y = f(x[0]) * x[1];
}

static void returns_bool(const double *restrict x, double *restrict y) {
  _Bool (*volatile f)(double) = positive;
  *y = f(x[0]) ? x[1] * x[0] : x[1];
}

static void result_unused(const double *restrict x, double *restrict y) {
  double (*volatile f)(double) = square;
  f(x[1]);
  *y = x[0] * x[1];
}

static void takes_array(const double *restrict x, double *restrict y) {
  double (*volatile f)(double *, int) = norm;
  double t[2] = {x[0], x[1]};
  *y = f(t, 2) * x[0];
}

extern int enzyme_width;

// The expected derivatives with respect to x[0] and x[1]
#define CLOSE(d, scale)                                                        \
  APPROX_EQ(d[0], scale *D1, 1e-10 * (1 + fabs(d[0])));                        \
  APPROX_EQ(d[1], scale *D2, 1e-10 * (1 + fabs(d[1])))

#define ONE(f)                                                                 \
  do {                                                                         \
    double x[2] = {5, 3}, a[2] = {0, 0}, y = 0, dy = 1;                        \
    __enzyme_autodiff((void *)f, enzyme_dup, x, a, enzyme_dup, &y, &dy);       \
    CLOSE(a, 1);                                                               \
  } while (0)

#define TWO(f)                                                                 \
  do {                                                                         \
    double x[2] = {5, 3}, a[2] = {0, 0}, b[2] = {0, 0};                        \
    double want = 0, y = 0, dy1 = 1, dy2 = 2;                                  \
    f(x, &want);                                                               \
    __enzyme_autodiff((void *)f, enzyme_width, 2, enzyme_dup, x, a, b,         \
                      enzyme_dup, &y, &dy1, &dy2);                             \
    printf("%s: %f %f %f\n", #f, y, a[0], a[1]);                               \
    APPROX_EQ(y, want, 1e-10 * fabs(want));                                    \
    CLOSE(a, 1);                                                               \
    CLOSE(b, 2);                                                               \
  } while (0)

#define THREE(f)                                                               \
  do {                                                                         \
    double x[2] = {5, 3}, a[2] = {0, 0}, b[2] = {0, 0}, c[2] = {0, 0};         \
    double y = 0, dy1 = 1, dy2 = -2, dy3 = 0.5;                                \
    __enzyme_autodiff((void *)f, enzyme_width, 3, enzyme_dup, x, a, b, c,      \
                      enzyme_dup, &y, &dy1, &dy2, &dy3);                       \
    CLOSE(a, 1);                                                               \
    CLOSE(b, -2);                                                              \
    CLOSE(c, 0.5);                                                             \
  } while (0)

#define CHECK(f, d1, d2)                                                       \
  do {                                                                         \
    const double D1 = d1, D2 = d2;                                             \
    TWO(f);                                                                    \
    ONE(f);                                                                    \
    THREE(f);                                                                  \
  } while (0)

int main() {
  CHECK(value, 10, 0);
  CHECK(value_used_twice, 30 + 500, 25);
  {
    // v -> v^2 / 2 -> v^3 / 2 -> v^2 / 2 gives x^12 / 512.
    const double D1 = 12 * pow(5, 11) / 512, D2 = 0;
    TWO(in_a_loop);
  }
  CHECK(returns_float, 30, 25);
  CHECK(returns_pointer, 9, 15);
  CHECK(returns_pair, 15 + 24, 15 + 40);
  CHECK(returns_triple, 15 + 24 + 10, 15 + 40);
  CHECK(returns_nothing, 30, 25);
  CHECK(returns_int, 0, 1);
  CHECK(returns_bool, 3, 5);
  CHECK(result_unused, 3, 5);
  CHECK(takes_array, sqrt(34) + 25 / sqrt(34), 15 / sqrt(34));
  return 0;
}
