// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -

#include <math.h>
#include <stdio.h>

#include "../test_utils.h"

// A function that is called through a pointer copies one of two structs, of
// which one is constant. A struct with nothing but a pointer is copied as an
// integer. Without optimization, Enzyme cannot deduce what is copied, and says
// so.

extern int enzyme_dup;
extern int enzyme_const;

double __enzyme_fwddiff(void *, ...);
void __enzyme_autodiff(void *, ...);

#define NOINLINE __attribute__((noinline))

// Keeps the compiler from replacing the pointer by the function.
static volatile int first = 0;

typedef struct {
  double *data;
} Ref;

NOINLINE static void copy(const Ref *a, const Ref *b, int i, Ref *to) {
  *to = i ? *a : *b;
}
NOINLINE static void copyOther(const Ref *a, const Ref *b, int i, Ref *to) {
  *to = i ? *b : *a;
}
static void (*const copies[])(const Ref *, const Ref *, int,
                              Ref *) = {copy, copyOther};
static double copied(Ref *a, Ref *b, int i) {
  Ref r;
  copies[first](a, b, i, &r);
  return a->data[0] * r.data[0] * r.data[1];
}

// By a function that is called by its name.
NOINLINE static void copyThrough(const Ref *a, const Ref *b, int i, Ref *to) {
  copies[first](a, b, i, to);
}
static double copiedThrough(Ref *a, Ref *b, int i) {
  Ref r;
  copyThrough(a, b, i, &r);
  return a->data[0] * r.data[0] * r.data[1];
}

// Over another one.
NOINLINE static void replace(Ref *to, const Ref *b, int i) {
  if (!i)
    *to = *b;
}
NOINLINE static void replaceOther(Ref *to, const Ref *b, int i) {
  if (i)
    *to = *b;
}
static void (*const replaces[])(Ref *, const Ref *, int) = {replace,
                                                            replaceOther};
static double replaced(Ref *a, Ref *b, int i) {
  Ref r = *a;
  replaces[first](&r, b, i);
  return a->data[0] * r.data[0] * r.data[1];
}

// The value is a[0] * r[0] * r[1], where r is a or b.
#ifdef FORWARD
#define CHECK(f, i)                                                            \
  {                                                                            \
    double a[2] = {2, 3}, b[2] = {5, 7}, s[2] = {1, 0}, t[2] = {0, 1};         \
    Ref x = {a}, y = {b}, dx = {s}, ex = {t};                                  \
    APPROX_EQ(__enzyme_fwddiff((void *)f, enzyme_dup, &x, &dx, enzyme_const,   \
                               &y, enzyme_const, i),                           \
              i ? 12 : 35, 1e-10);                                             \
    APPROX_EQ(__enzyme_fwddiff((void *)f, enzyme_dup, &x, &ex, enzyme_const,   \
                               &y, enzyme_const, i),                           \
              i ? 4 : 0, 1e-10);                                               \
  }
#else
#define CHECK(f, i)                                                            \
  {                                                                            \
    double a[2] = {2, 3}, b[2] = {5, 7}, d[2] = {0, 0};                        \
    Ref x = {a}, y = {b}, dx = {d};                                            \
    __enzyme_autodiff((void *)f, enzyme_dup, &x, &dx, enzyme_const, &y,        \
                      enzyme_const, i);                                        \
    APPROX_EQ(d[0], i ? 12 : 35, 1e-10);                                       \
    APPROX_EQ(d[1], i ? 4 : 0, 1e-10);                                         \
    APPROX_EQ(b[0], 5, 1e-10);                                                 \
    APPROX_EQ(b[1], 7, 1e-10);                                                 \
  }
#endif

int main() {
  CHECK(copied, 0);
  CHECK(copied, 1);
  CHECK(copiedThrough, 0);
  CHECK(copiedThrough, 1);
  CHECK(replaced, 0);
  CHECK(replaced, 1);
}
