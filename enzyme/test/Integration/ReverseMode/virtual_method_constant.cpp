// RUN: %clang++ -std=c++11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang++ -std=c++11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang++ -std=c++11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang++ -std=c++11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -

#include "../test_utils.h"

// A virtual method gets a constant array. Only its caller knows that it is
// constant, and passes the array as its own shadow.

extern int enzyme_width;

template <typename T, typename... Args> T __enzyme_autodiff(void *, Args...);
template <typename T, typename... Args> T __enzyme_fwddiff(void *, Args...);

struct Two {
  double d1, d2;
};

struct Model {
  virtual double at(double x, const double *w) const = 0;
};

struct Linear : Model {
  __attribute__((noinline)) double at(double x,
                                      const double *w) const override {
    return x * w[0];
  }
};

struct Quadratic : Model {
  __attribute__((noinline)) double at(double x,
                                      const double *w) const override {
    return x * x * w[1];
  }
};

__attribute__((noinline)) static double f(double x, const double *w, int i) {
  Linear linear;
  Quadratic quadratic;
  const Model *model = i ? static_cast<const Model *>(&quadratic) : &linear;
  return model->at(x, w);
}

int main() {
  double w[2] = {3, 4};
  for (volatile int i = 0; i < 2; i++) {
    double want = i ? 2 * 5 * 4 : 3;
    APPROX_EQ(__enzyme_autodiff<double>((void *)f, enzyme_out, 5.0,
                                        enzyme_const, w, enzyme_const, (int)i),
              want, 1e-10);
    APPROX_EQ(__enzyme_fwddiff<double>((void *)f, enzyme_dup, 5.0, 1.0,
                                       enzyme_const, w, enzyme_const, (int)i),
              want, 1e-10);
    Two two =
        __enzyme_autodiff<Two>((void *)f, enzyme_width, 2, enzyme_out, 5.0,
                               enzyme_const, w, enzyme_const, (int)i);
    APPROX_EQ(two.d1, want, 1e-10);
    APPROX_EQ(two.d2, want, 1e-10);
    two =
        __enzyme_fwddiff<Two>((void *)f, enzyme_width, 2, enzyme_dup, 5.0, 1.0,
                              10.0, enzyme_const, w, enzyme_const, (int)i);
    APPROX_EQ(two.d1, want, 1e-10);
    APPROX_EQ(two.d2, 10 * want, 1e-10);
    APPROX_EQ(w[0], 3, 1e-10);
    APPROX_EQ(w[1], 4, 1e-10);
  }
  return 0;
}
