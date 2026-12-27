// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang++ -x c++ -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang++ -x c++ -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 -DWRONG=FloatDouble %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="enzyme" -S 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O1 -DWRONG=Floats3 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="enzyme" -S 2>&1 | FileCheck %s

#include "../test_utils.h"

// Reverse returns the derivatives of numbers as a struct. The C ABI returns a
// small one in registers, as another type than the struct: on x86-64 two floats
// as one vector.

extern int enzyme_width;
extern int enzyme_out;

typedef struct {
  float a, b;
} Floats2;
typedef struct {
  float a, b, c;
} Floats3;
typedef struct {
  double a;
  float b;
} DoubleFloat;
typedef struct {
  float a;
  double b;
} FloatDouble;
typedef struct {
  double a, b;
} Doubles2;
typedef struct {
  float a[2], b[2];
} FloatPairs;
typedef struct {
  double a[3], b[3];
} DoubleTriples;

__attribute__((noinline)) static float product(float x, float y) {
  return x * y;
}
__attribute__((noinline)) static float product3(float x, float y, float z) {
  return x * y * z;
}
__attribute__((noinline)) static double mixed(double x, float y) {
  return x * y;
}
__attribute__((noinline)) static double doubles(double x, double y) {
  return x * y;
}
__attribute__((noinline)) static double square(double x) { return x * x; }

#ifdef WRONG

// The program declares another struct than that of the derivatives.
// CHECK: Cannot cast return type of gradient { float, float }
WRONG __enzyme_autodiff_wrong(void *, float, float);
double wrong(float x, float y) {
  return __enzyme_autodiff_wrong((void *)product, x, y).b;
}

#else

Floats2 __enzyme_autodiff_floats2(void *, float, float);
Floats3 __enzyme_autodiff_floats3(void *, float, float, float);
DoubleFloat __enzyme_autodiff_mixed(void *, double, float);
Doubles2 __enzyme_autodiff_doubles2(void *, double, double);
Doubles2 __enzyme_autodiff_width2(void *, int, int, int, double);
FloatPairs __enzyme_autodiff_float_pairs(void *, int, int, int, float, int,
                                         float);
DoubleTriples __enzyme_autodiff_width3(void *, int, int, int, double, int,
                                       double);

int main() {
  {
    Floats2 d = __enzyme_autodiff_floats2((void *)product, 2, 5);
    APPROX_EQ(d.a, 5, 1e-6);
    APPROX_EQ(d.b, 2, 1e-6);
  }
  {
    Floats3 d = __enzyme_autodiff_floats3((void *)product3, 2, 5, 3);
    APPROX_EQ(d.a, 15, 1e-6);
    APPROX_EQ(d.b, 6, 1e-6);
    APPROX_EQ(d.c, 10, 1e-6);
  }
  {
    DoubleFloat d = __enzyme_autodiff_mixed((void *)mixed, 2, 5);
    APPROX_EQ(d.a, 5, 1e-6);
    APPROX_EQ(d.b, 2, 1e-6);
  }
  {
    Doubles2 d = __enzyme_autodiff_doubles2((void *)doubles, 2, 5);
    APPROX_EQ(d.a, 5, 1e-6);
    APPROX_EQ(d.b, 2, 1e-6);
  }
  {
    Doubles2 d = __enzyme_autodiff_width2((void *)square, enzyme_width, 2,
                                          enzyme_out, 3);
    APPROX_EQ(d.a, 6, 1e-6);
    APPROX_EQ(d.b, 6, 1e-6);
  }
  {
    FloatPairs d = __enzyme_autodiff_float_pairs(
        (void *)product, enzyme_width, 2, enzyme_out, 2, enzyme_out, 5);
    for (int i = 0; i < 2; i++) {
      APPROX_EQ(d.a[i], 5, 1e-6);
      APPROX_EQ(d.b[i], 2, 1e-6);
    }
  }
  {
    DoubleTriples d = __enzyme_autodiff_width3(
        (void *)doubles, enzyme_width, 3, enzyme_out, 2, enzyme_out, 5);
    for (int i = 0; i < 3; i++) {
      APPROX_EQ(d.a[i], 5, 1e-6);
      APPROX_EQ(d.b[i], 2, 1e-6);
    }
  }
  return 0;
}

#endif
