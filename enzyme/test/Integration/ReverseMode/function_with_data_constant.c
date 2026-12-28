// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -

#include <math.h>
#include <stdio.h>

#include "../test_utils.h"

// Structs in global variables that hold a function and also a number, or the
// address of one. A function that is called through a pointer gives back one of
// two addresses, of which one is constant.

extern int enzyme_dup;
extern int enzyme_const;

double __enzyme_fwddiff(void *, ...);
void __enzyme_autodiff(void *, ...);

#define NOINLINE __attribute__((noinline))

// Keeps the compiler from replacing the pointer by the function.
static volatile int first = 0;

NOINLINE static double *pick(double *a, double *b, int i) { return i ? a : b; }
NOINLINE static double *other(double *a, double *b, int i) { return i ? b : a; }
static double *(*const picks[])(double *, double *, int) = {pick, other};

NOINLINE static double square(double x) { return x * x; }

// One function writes the number and another reads it. Only the derivative of
// the second has to compare addresses. Both have to use the same shadow.
struct Model {
  double (*function)(double);
  double weight;
} model = {square, 1};
NOINLINE static double weighted(double *a, double *b, int i) {
  double *r = picks[first](a, b, i);
  return r[0] * r[1] * model.weight;
}
static double number(double *a, double *b, int i) {
  model.weight = a[0];
  return weighted(a, b, i);
}

// The other way round.
NOINLINE static void setWeight(double *a, double *b, int i) {
  double *r = picks[first](a, b, i);
  model.weight = r[0] * r[1];
}
static double numberFrom(double *a, double *b, int i) {
  setWeight(a, b, i);
  return a[0] * model.weight;
}

// The constant address comes from a constant struct that also has a function.
static const double table[2] = {5, 7};
typedef struct {
  double (*function)(double);
  const double *data;
} Config;
static const Config config = {square, table};
NOINLINE static const double *data(const double *a, const Config *c, int i,
                                   int offset) {
  return (i ? a : c->data) + offset;
}
NOINLINE static const double *otherData(const double *a, const Config *c, int i,
                                        int offset) {
  return (i ? c->data : a) + offset;
}
static const double *(*const datas[])(const double *, const Config *, int,
                                      int) = {data, otherData};
static double configured(double *a, double *b, int i) {
  const double *r = datas[first](a, &config, i, first);
  return a[0] * r[0] * r[1];
}

// The value is a[0] * r[0] * r[1], where r is a or {5, 7}.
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
  }
#else
#define CHECK(f, i)                                                            \
  {                                                                            \
    double a[2] = {2, 3}, b[2] = {5, 7}, d[2] = {0, 0};                        \
    __enzyme_autodiff((void *)f, enzyme_dup, a, d, enzyme_const, b,            \
                      enzyme_const, i);                                        \
    APPROX_EQ(d[0], i ? 12 : 35, 1e-10);                                       \
    APPROX_EQ(d[1], i ? 4 : 0, 1e-10);                                         \
    APPROX_EQ(b[0], 5, 1e-10);                                                 \
    APPROX_EQ(b[1], 7, 1e-10);                                                 \
  }
#endif

int main() {
  CHECK(number, 0);
  CHECK(number, 1);
  CHECK(numberFrom, 0);
  CHECK(numberFrom, 1);
  CHECK(configured, 0);
  CHECK(configured, 1);
}
