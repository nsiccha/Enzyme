// RUN: %clang++ -std=c++11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang++ -std=c++11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang++ -std=c++11 -O0 -DREVERSE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang++ -std=c++11 -O2 -DREVERSE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -

#include "../test_utils.h"

// One program differentiates calls of a virtual method in Forward and in
// Reverse. A shadow of a vtable holds derivatives for one of them.

template <typename... T> void __enzyme_fwddiff(void *, T...);
template <typename... T> void __enzyme_autodiff(void *, T...);

struct Law {
  virtual double at(double x) const = 0;
};

struct Square : Law {
  __attribute__((noinline)) double at(double x) const override { return x * x; }
};

struct Twice : Law {
  __attribute__((noinline)) double at(double x) const override { return 2 * x; }
};

__attribute__((noinline)) static void f(const double *__restrict x,
                                        double *__restrict y, int i) {
  Square square;
  Twice twice;
  const Law *law = i ? static_cast<const Law *>(&twice) : &square;
  *y = law->at(*x);
}

static double forward(int i) {
  double x = 5, d = 1, y = 0, dy = 0;
  __enzyme_fwddiff((void *)f, enzyme_dup, &x, &d, enzyme_dup, &y, &dy,
                   enzyme_const, i);
  return dy;
}

static double reverse(int i) {
  double x = 5, d = 0, y = 0, dy = 1;
  __enzyme_autodiff((void *)f, enzyme_dup, &x, &d, enzyme_dup, &y, &dy,
                    enzyme_const, i);
  return d;
}

int main() {
  for (volatile int i = 0; i < 2; i++) {
    double want = i ? 2 : 10;
#ifdef REVERSE_FIRST
    APPROX_EQ(reverse(i), want, 1e-10);
    APPROX_EQ(forward(i), want, 1e-10);
#else
    APPROX_EQ(forward(i), want, 1e-10);
    APPROX_EQ(reverse(i), want, 1e-10);
#endif
  }
  return 0;
}
