#ifndef SMALL_INTEGERS_H
#define SMALL_INTEGERS_H

#include "test_utils.h"

#include <math.h>
#include <string.h>

// Functions that are called through a pointer and take or return a char or a
// bool. Such an integer holds no derivative, so none is passed with it. The
// code that calls the pointer and the function that it holds must agree on
// that.

typedef struct {
  char n;
  double v;
} Tagged;

typedef struct {
  _Bool square;
  signed char shift;
  double data[2];
} Options;

__attribute__((noinline)) static void power(char n, const double *x,
                                            double *y) {
  double r = 1;
  for (int i = 0; i < n; i++)
    r *= *x;
  *y = r;
}

__attribute__((noinline)) static void choose(_Bool first, const double *x,
                                             double *y) {
  *y = first ? x[0] * x[0] : x[1];
}

__attribute__((noinline)) static double mixed(double s, _Bool flag,
                                              const double *x, short k,
                                              signed char c, int i,
                                              unsigned char u, double *y) {
  y[0] = flag ? s * x[i] : s;
  return s * k + x[1] * c + x[0] * u;
}

__attribute__((noinline)) static double scale(char n, double x) {
  return n * x * x;
}

__attribute__((noinline)) static double offset(char n, double x) {
  return n + 2 * x;
}

__attribute__((noinline)) static double tagged(Tagged t) {
  return t.n * t.v * t.v;
}

__attribute__((noinline)) static double options(const Options *o) {
  double v = o->data[0] * o->shift;
  return o->square ? v * v : v;
}

__attribute__((noinline)) static char digit(const double *x) {
  return (char)x[1];
}

__attribute__((noinline)) static _Bool positive(double x) { return x > 0; }

// Nothing here says what the byte is.
__attribute__((noinline)) static char pass(const char *p) { return *p; }

// Each reads its pointer from a volatile variable, so no optimization can call
// the function directly.

static void takes_char(const double *restrict x, double *restrict y) {
  void (*volatile f)(char, const double *, double *) = power;
  f(3, x, y);
}

static void takes_bool(const double *restrict x, double *restrict y) {
  void (*volatile f)(_Bool, const double *, double *) = choose;
  double a, b;
  f(1, x, &a);
  f(0, x, &b);
  *y = a * b;
}

static void takes_many(const double *restrict x, double *restrict y) {
  double (*volatile f)(double, _Bool, const double *, short, signed char, int,
                       unsigned char, double *) = mixed;
  double t;
  double r = f(x[0], 1, x, 300, -2, 1, 200, &t);
  *y = r + t;
}

static void in_a_loop(const double *restrict x, double *restrict y) {
  double (*volatile f[2])(char, double) = {scale, offset};
  double v = x[0];
  for (char i = 0; i < 4; i++)
    v = f[i % 2]((char)(i + 1), v) * 0.125;
  *y = v;
}

static void takes_tagged(const double *restrict x, double *restrict y) {
  double (*volatile f)(Tagged) = tagged;
  Tagged t = {(char)x[1], x[0]};
  *y = f(t);
}

static void takes_options(const double *restrict x, double *restrict y) {
  double (*volatile f)(const Options *) = options;
  Options o = {1, -3, {x[0], x[1]}};
  *y = f(&o);
}

static void reads_options(const double *restrict x, double *restrict y) {
  void (*volatile f)(char, const double *, double *) = power;
  Options o = {1, 2, {x[0], x[1]}};
  f(o.shift, o.data, y);
}

static void returns_char(const double *restrict x, double *restrict y) {
  char (*volatile f)(const double *) = digit;
  *y = x[0] * f(x);
}

static void returns_bool(const double *restrict x, double *restrict y) {
  _Bool (*volatile f)(double) = positive;
  *y = f(x[0]) ? x[1] * x[0] : x[1];
}

static void returns_byte(const double *restrict x, double *restrict y) {
  char (*volatile f)(const char *) = pass;
  char from[2], to[2];
  from[0] = 0;
  from[1] = 1;
  for (int i = 0; i < 2; i++)
    to[i] = f(from + i);
  *y = x[(int)to[1]] * x[(int)to[0]];
}

static void returns_option(const double *restrict x, double *restrict y) {
  char (*volatile f)(const char *) = pass;
  Options o = {1, 2, {x[0], x[1]}};
  *y = o.data[0] * f((const char *)&o.shift);
}

// The function, and its derivatives at 5 and 3.
#define SMALL_INTEGER_CASES(CHECK)                                             \
  CHECK(takes_char, 75, 0);                                                    \
  CHECK(takes_bool, 30, 25);                                                   \
  CHECK(takes_many, 300 + 200 + 3, -2 + 5);                                    \
  CHECK(in_a_loop, 0.0604248046875, 0);                                        \
  CHECK(takes_tagged, 30, 0);                                                  \
  CHECK(takes_options, 90, 0);                                                 \
  CHECK(reads_options, 10, 0);                                                 \
  CHECK(returns_char, 3, 0);                                                   \
  CHECK(returns_bool, 3, 5);                                                   \
  CHECK(returns_byte, 3, 5);                                                   \
  CHECK(returns_option, 2, 0)

#endif
