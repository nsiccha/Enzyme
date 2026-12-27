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
extern int enzyme_out;

typedef struct {
  double d1, d2;
} Two;

double __enzyme_autodiff(void *, ...);
Two __enzyme_autodiff2(void *, ...);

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

// Only a function that writes to memory.
NOINLINE static void scale(double *out, const double *x, const double *w,
                           int n) {
  for (int i = 0; i < n; i++)
    out[i] = x[i] * w[i] * w[i];
}
NOINLINE static void scale7(double *out, const double *x, const double *w,
                            int n) {
  scale(out, x, w, n);
  out[0] *= 7;
}
typedef void Scale(double *, const double *, const double *, int);
static Scale *const scales[] = {scale, scale7};
static double callScale(const double *x, const double *w, int n) {
  double out[3], res = 0;
  scales[first](out, x, w, n);
  for (int i = 0; i < n; i++)
    res += out[i] * out[i];
  return res;
}

// Returns one of two addresses.
NOINLINE static double *pick(double *a, double *b, int i) { return i ? a : b; }
NOINLINE static double *other(double *a, double *b, int i) { return i ? b : a; }
typedef double *Pick(double *, double *, int);
static Pick *const picks[] = {pick, other};
static double callPick(double *a, double *b, int i) {
  return 2 * *picks[first](a, b, i);
}

int main() {
  {
    double d[3] = {0, 0, 0}, e[3] = {0, 0, 0};
    __enzyme_autodiff((void *)callDot, enzyme_dup, x, d, enzyme_const, w,
                      enzyme_const, 3);
    unchanged();
    __enzyme_autodiff((void *)callDot, enzyme_const, x, enzyme_dup, w, e,
                      enzyme_const, 3);
    unchanged();
    for (int i = 0; i < 3; i++) {
      APPROX_EQ(d[i], w[i], 1e-10);
      APPROX_EQ(e[i], x[i], 1e-10);
    }
    // Both have a shadow.
    __enzyme_autodiff((void *)callDot, enzyme_dup, x, d, enzyme_dup, w, e,
                      enzyme_const, 3);
    for (int i = 0; i < 3; i++) {
      APPROX_EQ(d[i], 2 * w[i], 1e-10);
      APPROX_EQ(e[i], 2 * x[i], 1e-10);
    }
  }
  {
    double d[3] = {0, 0, 0}, e[3] = {0, 0, 0};
    __enzyme_autodiff((void *)callDot, enzyme_width, 2, enzyme_dup, x, d, e,
                      enzyme_const, w, enzyme_const, 3);
    unchanged();
    for (int i = 0; i < 3; i++) {
      APPROX_EQ(d[i], w[i], 1e-10);
      APPROX_EQ(e[i], w[i], 1e-10);
    }
  }
  {
    double d[3] = {0, 0, 0}, e[3] = {0, 0, 0};
    __enzyme_autodiff((void *)callScale, enzyme_dup, x, d, enzyme_const, w,
                      enzyme_const, 3);
    __enzyme_autodiff((void *)callScale, enzyme_const, x, enzyme_dup, w, e,
                      enzyme_const, 3);
    unchanged();
    for (int i = 0; i < 3; i++) {
      APPROX_EQ(d[i], 2 * x[i] * w[i] * w[i] * w[i] * w[i], 1e-10);
      APPROX_EQ(e[i], 4 * x[i] * x[i] * w[i] * w[i] * w[i], 1e-10);
    }
  }

  APPROX_EQ(__enzyme_autodiff((void *)callPoly, enzyme_out, 2.0), 14, 1e-10);

  // 4 * x^3 * w[0] * w[1]
  APPROX_EQ(
      __enzyme_autodiff((void *)callPower, enzyme_out, 2.0, enzyme_const, w),
      640, 1e-10);
  Two powers2 = __enzyme_autodiff2((void *)callPower, enzyme_width, 2,
                                   enzyme_out, 2.0, enzyme_const, w);
  APPROX_EQ(powers2.d1, 640, 1e-10);
  APPROX_EQ(powers2.d2, 640, 1e-10);
  unchanged();

  {
    // x * w * w + x * w * w * w
    double y = 2, d = 0;
    __enzyme_autodiff((void *)callOuter, enzyme_dup, &y, &d, enzyme_const, w);
    APPROX_EQ(d, 80, 1e-10);
    unchanged();
  }

  APPROX_EQ(
      __enzyme_autodiff((void *)callSum, enzyme_out, 2.0, enzyme_const, &v), 30,
      1e-10);
  unchanged();

  APPROX_EQ(
      __enzyme_autodiff((void *)callNumbers, enzyme_out, 2.0, enzyme_const, &p),
      10, 1e-10);
  APPROX_EQ(
      __enzyme_autodiff((void *)callMixed, enzyme_out, 2.0, enzyme_const, &q),
      8, 1e-10);
  APPROX_EQ(__enzyme_autodiff((void *)callBoth, enzyme_out, 2.0, enzyme_const,
                              &p, enzyme_const, &q),
            18, 1e-10);
  Two both2 = __enzyme_autodiff2((void *)callBoth, enzyme_width, 2, enzyme_out,
                                 2.0, enzyme_const, &p, enzyme_const, &q);
  APPROX_EQ(both2.d1, 18, 1e-10);
  APPROX_EQ(both2.d2, 18, 1e-10);
  unchanged();
  {
    Numbers dp = {0, 0, 0, 0};
    Mixed dq = {(double[3]){0, 0, 0}, 0, 0, 0};
    __enzyme_autodiff((void *)callBoth, enzyme_out, 2.0, enzyme_dup, &p, &dp,
                      enzyme_dup, &q, &dq);
    APPROX_EQ(dp.a, 10, 1e-10);
    APPROX_EQ(dp.d, 4, 1e-10);
    APPROX_EQ(dq.k, 8, 1e-10);
    APPROX_EQ(dq.w[0], 4, 1e-10);
    unchanged();
  }

  APPROX_EQ(__enzyme_autodiff((void *)callMaybe, enzyme_out, 2.0, enzyme_const,
                              (double *)0),
            5, 1e-10);
  APPROX_EQ(
      __enzyme_autodiff((void *)callMaybe, enzyme_out, 2.0, enzyme_const, w), 4,
      1e-10);
  unchanged();

  {
    double d[3] = {0, 0, 0};
    __enzyme_autodiff((void *)callPick, enzyme_dup, x, d, enzyme_const, w,
                      enzyme_const, 1);
    APPROX_EQ(d[0], 2, 1e-10);
    __enzyme_autodiff((void *)callPick, enzyme_dup, x, d, enzyme_const, w,
                      enzyme_const, 0);
    APPROX_EQ(d[0], 2, 1e-10);
    unchanged();
  }
}
