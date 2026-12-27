// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O0 -DREVERSE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 -DREVERSE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 -DREVERSE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -

#include "../test_utils.h"

// Forward reads the shadow of a global as the direction in which the global
// changes, and Reverse adds the derivative to it. If both use one buffer,
// Forward is wrong after Reverse ran.

extern int enzyme_width;
void __enzyme_fwddiff(void *, ...);
void __enzyme_autodiff(void *, ...);

static const double fixed[2] = {10, 2};
static double local[2] = {10, 2};
static struct {
  int count;
  double factor[2];
} settings = {1, {10, 2}};

// Keep the compiler from turning the variables into constants.
__attribute__((noinline)) static void set(volatile double *v) {
  local[0] = v[0];
  local[1] = v[1];
  settings.factor[0] = v[0];
  settings.factor[1] = v[1];
  settings.count = 1;
}

__attribute__((noinline)) static void read_fixed(const double *restrict x,
                                                 double *restrict y, int i) {
  *y = *x * fixed[i];
}

__attribute__((noinline)) static void read_local(const double *restrict x,
                                                 double *restrict y, int i) {
  *y = *x * local[i];
}

// Another function that uses the same variable
__attribute__((noinline)) static void
read_local_again(const double *restrict x, double *restrict y, int i) {
  *y = *x * local[i] + local[1 - i];
}

__attribute__((noinline)) static void read_struct(const double *restrict x,
                                                  double *restrict y, int i) {
  *y = *x * settings.factor[i] * settings.count;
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
  volatile double values[2] = {10, 2};
  set(values);
  for (volatile int i = 0; i < 2; i++) {
    ALL(read_fixed, i, (i ? 2 : 10));
    ALL(read_local, i, (i ? 2 : 10));
    ALL(read_local_again, i, (i ? 2 : 10));
    ALL(read_struct, i, (i ? 2 : 10));
  }
  return 0;
}
