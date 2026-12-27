// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O0 -DREVERSE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 -DREVERSE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 -DREVERSE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -

#include "../test_utils.h"

// From -O1 on, LLVM stores a constant table of addresses as distances from the
// table. Forward called a function through a null pointer then, and Reverse
// could not find the shadow.

extern int enzyme_width;
void __enzyme_fwddiff(void *, ...);
void __enzyme_autodiff(void *, ...);

__attribute__((noinline)) static void square(double *t) { *t *= *t; }
__attribute__((noinline)) static void twice(double *t) { *t *= 2; }

struct step {
  double scale;
  void (*run)(double *);
};
static const struct step first = {3, square}, second = {4, twice};
static const struct step *const steps[2] = {&first, &second};

static const double low[2] = {10, 2}, high[2] = {30, 6};
static const double *const numbers[2] = {low, high};

__attribute__((noinline)) static void run_step(const double *restrict x,
                                               double *restrict y, int i) {
  double t = *x;
  steps[i]->run(&t);
  *y = t;
}

__attribute__((noinline)) static void run_scaled(const double *restrict x,
                                                 double *restrict y, int i) {
  double t = *x;
  steps[i]->run(&t);
  *y = t * steps[i]->scale;
}

__attribute__((noinline)) static void read_numbers(const double *restrict x,
                                                   double *restrict y, int i) {
  *y = *x * numbers[i][1 - i];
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
    ALL(run_step, i, (i ? 2 : 10));
    ALL(run_scaled, i, (i ? 8 : 30));
    ALL(read_numbers, i, (i ? 30 : 2));
  }
  return 0;
}
