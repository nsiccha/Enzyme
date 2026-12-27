// RUN: %clang++ -std=c++11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang++ -std=c++11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -

#include "../test_utils.h"

#include <math.h>

// Virtual methods that return a value: each call goes through a pointer.

template <typename... T> void __enzyme_fwddiff(void *, T...);

struct Shape {
  double a;
  Shape(double a) : a(a) {}
  virtual double area(double s) const = 0;
};

struct Square : Shape {
  using Shape::Shape;
  __attribute__((noinline)) double area(double s) const override {
    return a * a * s;
  }
};

struct Disc : Shape {
  using Shape::Shape;
  __attribute__((noinline)) double area(double s) const override {
    return 3 * a * a * s * s;
  }
};

__attribute__((noinline)) static double area(const Shape &shape, double s) {
  return shape.area(s);
}

static void squared_area(const double *__restrict x, double *__restrict y) {
  Square square(x[0]);
  Disc disc(x[0]);
  double v = x[0] > 4 ? area(square, x[1]) : area(disc, x[1]);
  *y = v * v;
}

int main() {
  for (int k = 0; k < 2; k++) {
    double x[2] = {k == 0 ? 5.0 : 2.0, 3};
    // The area is a^2 s or 3 a^2 s^2.
    double v = k == 0 ? 75 : 108;
    double want[2] = {4 * v * v / x[0], (k == 0 ? 2 : 4) * v * v / x[1]};
    for (int i = 0; i < 2; i++) {
      double dx[2] = {i == 0 ? 1.0 : 0.0, i == 1 ? 1.0 : 0.0}, y = 0, dy = 0;
      __enzyme_fwddiff((void *)squared_area, enzyme_dup, x, dx, enzyme_dup, &y,
                       &dy);
      printf("%f %f\n", y, dy);
      APPROX_EQ(y, v * v, 1e-10 * v * v);
      APPROX_EQ(dy, want[i], 1e-10 * want[i]);
    }
  }
  return 0;
}
