// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O0 -DREVERSE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 -DREVERSE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -

#include "../test_utils.h"

// One program differentiates calls through tables of functions in Forward and in
// Reverse, with one and with two derivatives. The shadow of a table holds
// derivatives of its functions, so each of the four needs a shadow of its own.

extern int enzyme_width;
void __enzyme_fwddiff(void *, ...);
void __enzyme_autodiff(void *, ...);

__attribute__((noinline)) static void square(double *t) { *t *= *t; }
__attribute__((noinline)) static void twice(double *t) { *t *= 2; }

typedef void (*update)(double *);
static const update fixed[2] = {square, twice};
static update local[2] = {square, twice};
update visible[2] = {square, twice};
static const double factor[2] = {10, 2};

__attribute__((noinline)) static void through_fixed(const double *restrict x,
                                                    double *restrict y, int i) {
  double t = *x;
  fixed[i](&t);
  *y = t;
}

// Another function that uses the same table
__attribute__((noinline)) static void
through_fixed_again(const double *restrict x, double *restrict y, int i) {
  double t = *x + 1;
  fixed[i](&t);
  *y = t;
}

__attribute__((noinline)) static void through_local(const double *restrict x,
                                                    double *restrict y, int i) {
  double t = *x;
  local[i](&t);
  *y = t;
}

__attribute__((noinline)) static void
through_visible(const double *restrict x, double *restrict y, int i) {
  double t = *x;
  visible[i](&t);
  *y = t;
}

// A table of numbers, whose shadow holds nothing that depends on the mode
__attribute__((noinline)) static void numbers(const double *restrict x,
                                              double *restrict y, int i) {
  *y = *x * factor[i];
}

#define FORWARD(f, i, want)                                                    \
  do {                                                                         \
    double x = 5, d = 1, y = 0, dy = 0;                                        \
    __enzyme_fwddiff((void *)f, enzyme_dup, &x, &d, enzyme_dup, &y, &dy,       \
                     enzyme_const, i);                                         \
    APPROX_EQ(dy, want, 1e-10);                                                \
  } while (0)

#define REVERSE(f, i, want)                                                    \
  do {                                                                         \
    double x = 5, d = 0, y = 0, dy = 1;                                        \
    __enzyme_autodiff((void *)f, enzyme_dup, &x, &d, enzyme_dup, &y, &dy,      \
                      enzyme_const, i);                                        \
    APPROX_EQ(d, want, 1e-10);                                                 \
  } while (0)

#define FORWARD2(f, i, want)                                                   \
  do {                                                                         \
    double x = 5, d1 = 1, d2 = 2, y = 0, dy1 = 0, dy2 = 0;                     \
    __enzyme_fwddiff((void *)f, enzyme_width, 2, enzyme_dup, &x, &d1, &d2,     \
                     enzyme_dup, &y, &dy1, &dy2, enzyme_const, i);             \
    APPROX_EQ(dy1, want, 1e-10);                                               \
    APPROX_EQ(dy2, 2 * want, 1e-10);                                           \
  } while (0)

#define REVERSE2(f, i, want)                                                   \
  do {                                                                         \
    double x = 5, d1 = 0, d2 = 0, y = 0, dy1 = 1, dy2 = 2;                     \
    __enzyme_autodiff((void *)f, enzyme_width, 2, enzyme_dup, &x, &d1, &d2,    \
                      enzyme_dup, &y, &dy1, &dy2, enzyme_const, i);            \
    APPROX_EQ(d1, want, 1e-10);                                                \
    APPROX_EQ(d2, 2 * want, 1e-10);                                            \
  } while (0)

#ifdef REVERSE_FIRST
#define ALL(f, i, want)                                                        \
  REVERSE2(f, i, want);                                                        \
  REVERSE(f, i, want);                                                         \
  FORWARD(f, i, want);                                                         \
  FORWARD2(f, i, want)
#else
#define ALL(f, i, want)                                                        \
  FORWARD(f, i, want);                                                         \
  FORWARD2(f, i, want);                                                        \
  REVERSE(f, i, want);                                                         \
  REVERSE2(f, i, want)
#endif

int main() {
  for (volatile int i = 0; i < 2; i++) {
    ALL(through_fixed, i, (i ? 2 : 10));
    ALL(through_fixed_again, i, (i ? 2 : 12));
    ALL(through_local, i, (i ? 2 : 10));
    ALL(through_visible, i, (i ? 2 : 10));
    ALL(numbers, i, (i ? 2 : 10));
  }
  return 0;
}
