// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -

#include "../test_utils.h"

// Where a function is called through a pointer, only the caller knows which
// arguments are constant. It passes those as their own shadows.

extern int enzyme_width;
extern int enzyme_dup;
extern int enzyme_const;

typedef struct {
  double d1, d2;
} Two;

double __enzyme_fwddiff(void *, ...);
Two __enzyme_fwddiff2(void *, ...);

#define NOINLINE __attribute__((noinline))

// Keeps the compiler from replacing the pointer by the function.
static volatile int first = 0;

// The constant argument is only read.
NOINLINE static double dot(const double *x, const double *w, int n) {
  double res = 0;
  for (int i = 0; i < n; i++)
    res += x[i] * w[i];
  return res;
}
NOINLINE static double dot7(const double *x, const double *w, int n) {
  return 7 * dot(x, w, n);
}
typedef double Dot(const double *, const double *, int);
static Dot *const dots[] = {dot, dot7};
static double callDot(const double *x, const double *w, int n) {
  return dots[first](x, w, n);
}

// A constant array on the stack.
NOINLINE static double poly(double x, const double *c) {
  return c[0] + x * (c[1] + x * c[2]);
}
NOINLINE static double poly7(double x, const double *c) {
  return 7 * poly(x, c);
}
typedef double Poly(double, const double *);
static Poly *const polys[] = {poly, poly7};
static double callPoly(double x) {
  double c[3] = {1, 2, 3};
  return polys[first](x, c);
}

// Calls itself through a pointer: x^4 * w[0] * w[1] for n = 2.
typedef double Power(double, double *, int, void *);
NOINLINE static double power(double x, double *w, int n, void *self) {
  return n == 0 ? x : w[n - 1] * ((Power *)self)(x * x, w, n - 1, self);
}
NOINLINE static double power7(double x, double *w, int n, void *self) {
  return 7 * power(x, w, n, self);
}
static Power *const powers[] = {power, power7};
static double callPower(double x, double *w) {
  return powers[first](x, w, 2, (void *)power);
}

// Hands the arguments on, directly and through a pointer, and changes x.
NOINLINE static double inner(double *x, double *w) {
  *x = *x * *w;
  return *x * *w;
}
NOINLINE static double inner7(double *x, double *w) { return 7 * inner(x, w); }
typedef double Outer(double *, double *);
static Outer *const inners[] = {inner, inner7};
NOINLINE static double outer(double *x, double *w) {
  return inner(x, w) + inners[first](x, w);
}
NOINLINE static double outer7(double *x, double *w) { return 7 * outer(x, w); }
static Outer *const outers[] = {outer, outer7};
static double callOuter(double *x, double *w) { return outers[first](x, w); }

// A constant struct with a pointer to numbers.
typedef struct {
  double *data;
  int n;
  double scale;
} View;
NOINLINE static double sum(double x, View *v) {
  double res = 0;
  for (int i = 0; i < v->n; i++)
    res += x * v->data[i] * v->scale;
  return res;
}
NOINLINE static double sum7(double x, View *v) { return 7 * sum(x, v); }
typedef double Sum(double, View *);
static Sum *const sums[] = {sum, sum7};
static double callSum(double x, View *v) { return sums[first](x, v); }

// Constant structs that are passed by value, in memory on x86-64.
typedef struct {
  double a, b, c, d;
} Numbers;
NOINLINE static double numbers(double x, Numbers p) {
  p.a *= x;
  return p.a * p.d;
}
NOINLINE static double numbers7(double x, Numbers p) {
  return 7 * numbers(x, p);
}
typedef double UseNumbers(double, Numbers);
static UseNumbers *const useNumbers[] = {numbers, numbers7};
static double callNumbers(double x, Numbers *p) {
  return useNumbers[first](x, *p);
}
typedef struct {
  double *w;
  double k, l, m;
} Mixed;
NOINLINE static double mixed(double x, Mixed p) { return x * p.w[0] * p.k; }
NOINLINE static double mixed7(double x, Mixed p) { return 7 * mixed(x, p); }
typedef double UseMixed(double, Mixed);
static UseMixed *const useMixed[] = {mixed, mixed7};
static double callMixed(double x, Mixed *p) { return useMixed[first](x, *p); }
// The function reached through a pointer passes them on.
NOINLINE static double both(double x, Numbers *p, Mixed *q) {
  return numbers(x, *p) + mixed(x, *q);
}
NOINLINE static double both7(double x, Numbers *p, Mixed *q) {
  return 7 * both(x, p, q);
}
typedef double Both(double, Numbers *, Mixed *);
static Both *const boths[] = {both, both7};
static double callBoth(double x, Numbers *p, Mixed *q) {
  return boths[first](x, p, q);
}

// Nothing is behind a null pointer.
NOINLINE static double maybe(double x, double *w) { return w ? x * *w : 5 * x; }
NOINLINE static double maybe7(double x, double *w) { return 7 * maybe(x, w); }
typedef double Maybe(double, double *);
static Maybe *const maybes[] = {maybe, maybe7};
static double callMaybe(double x, double *w) { return maybes[first](x, w); }

static double x[3] = {1, 2, 3}, w[3] = {4, 5, 6};
static View v = {w, 3, 2};
static Numbers p = {2, 3, 4, 5};
static Mixed q = {w, 2, 8, 9};

// The derivatives must not change what is constant.
static void unchanged() {
  for (int i = 0; i < 3; i++) {
    APPROX_EQ(x[i], i + 1, 1e-10);
    APPROX_EQ(w[i], i + 4, 1e-10);
  }
  APPROX_EQ(v.scale, 2, 1e-10);
  APPROX_EQ(p.a, 2, 1e-10);
  APPROX_EQ(p.d, 5, 1e-10);
  APPROX_EQ(q.k, 2, 1e-10);
}

int main() {
  double one[3] = {1, 1, 1}, ten[3] = {10, 10, 10};
  Two two;
  APPROX_EQ(__enzyme_fwddiff((void *)callDot, enzyme_dup, x, one, enzyme_const,
                             w, enzyme_const, 3),
            15, 1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)callDot, enzyme_const, x, enzyme_dup, w,
                             one, enzyme_const, 3),
            6, 1e-10);
  // Both have a shadow.
  APPROX_EQ(__enzyme_fwddiff((void *)callDot, enzyme_dup, x, one, enzyme_dup, w,
                             ten, enzyme_const, 3),
            75, 1e-10);
  two = __enzyme_fwddiff2((void *)callDot, enzyme_width, 2, enzyme_dup, x, one,
                          ten, enzyme_const, w, enzyme_const, 3);
  APPROX_EQ(two.d1, 15, 1e-10);
  APPROX_EQ(two.d2, 150, 1e-10);

  APPROX_EQ(__enzyme_fwddiff((void *)callPoly, enzyme_dup, 2.0, 1.0), 14,
            1e-10);

  // 4 * x^3 * w[0] * w[1]
  APPROX_EQ(__enzyme_fwddiff((void *)callPower, enzyme_dup, 2.0, 1.0,
                             enzyme_const, w),
            640, 1e-10);
  two = __enzyme_fwddiff2((void *)callPower, enzyme_width, 2, enzyme_dup, 2.0,
                          1.0, 10.0, enzyme_const, w);
  APPROX_EQ(two.d1, 640, 1e-10);
  APPROX_EQ(two.d2, 6400, 1e-10);

  {
    // x * w * w + x * w * w * w
    double y = 2, d = 1;
    APPROX_EQ(__enzyme_fwddiff((void *)callOuter, enzyme_dup, &y, &d,
                               enzyme_const, w),
              80, 1e-10);
    APPROX_EQ(y, 32, 1e-10);
    APPROX_EQ(d, 16, 1e-10);
  }

  APPROX_EQ(
      __enzyme_fwddiff((void *)callSum, enzyme_dup, 2.0, 1.0, enzyme_const, &v),
      30, 1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)callNumbers, enzyme_dup, 2.0, 1.0,
                             enzyme_const, &p),
            10, 1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)callMixed, enzyme_dup, 2.0, 1.0,
                             enzyme_const, &q),
            8, 1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)callBoth, enzyme_dup, 2.0, 1.0,
                             enzyme_const, &p, enzyme_const, &q),
            18, 1e-10);
  two = __enzyme_fwddiff2((void *)callBoth, enzyme_width, 2, enzyme_dup, 2.0,
                          1.0, 10.0, enzyme_const, &p, enzyme_const, &q);
  APPROX_EQ(two.d1, 18, 1e-10);
  APPROX_EQ(two.d2, 180, 1e-10);
  {
    Numbers dp = {1, 0, 0, 0};
    Mixed dq = {(double[3]){0, 0, 0}, 1, 0, 0};
    APPROX_EQ(__enzyme_fwddiff((void *)callBoth, enzyme_dup, 2.0, 0.0,
                               enzyme_dup, &p, &dp, enzyme_dup, &q, &dq),
              18, 1e-10);
  }

  APPROX_EQ(__enzyme_fwddiff((void *)callMaybe, enzyme_dup, 2.0, 1.0,
                             enzyme_const, (double *)0),
            5, 1e-10);
  APPROX_EQ(__enzyme_fwddiff((void *)callMaybe, enzyme_dup, 2.0, 1.0,
                             enzyme_const, w),
            4, 1e-10);
  unchanged();
}
