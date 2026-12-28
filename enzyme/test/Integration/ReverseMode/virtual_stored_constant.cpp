// RUN: %clang++ -std=c++11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang++ -std=c++11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang++ -std=c++11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -
// RUN: %clang++ -std=c++11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="enzyme" -S | %lli -

#include <math.h>
#include <stdio.h>

#include "../test_utils.h"

// A virtual method keeps one of two addresses in the object, of which one is
// constant. Only the running program can tell which.

extern int enzyme_dup;
extern int enzyme_const;

template <typename... T> void __enzyme_autodiff(void *, T...);

#define NOINLINE __attribute__((noinline))

// Keeps the compiler from replacing the virtual call by the method.
static volatile int first = 0;

struct Model {
  double *data = nullptr;
  virtual void use(double *a, double *b, int i) { data = i ? a : b; }
  virtual double *get() { return data; }
};
struct Other : Model {
  void use(double *a, double *b, int i) override { data = i ? b : a; }
  double *get() override { return data + 1; }
};

NOINLINE static double field(Model *m, double *a, double *b, int i) {
  m->use(a, b, i);
  double *r = m->data;
  return a[0] * r[0] * r[1];
}
NOINLINE static double getter(Model *m, double *a, double *b, int i) {
  m->use(a, b, i);
  double *r = m->get();
  return a[0] * r[0] * r[1];
}

static double useField(double *a, double *b, int i) {
  Model m;
  Other o;
  return field(first ? &o : &m, a, b, i);
}
static double useGetter(double *a, double *b, int i) {
  Model m;
  Other o;
  return getter(first ? &o : &m, a, b, i);
}

int main() {
  for (int i = 0; i < 2; i++) {
    double a[2] = {2, 3}, b[2] = {5, 7}, d[2][2] = {{0, 0}, {0, 0}};
    __enzyme_autodiff((void *)useField, enzyme_dup, a, d[0], enzyme_const, b,
                      enzyme_const, i);
    __enzyme_autodiff((void *)useGetter, enzyme_dup, a, d[1], enzyme_const, b,
                      enzyme_const, i);
    for (int j = 0; j < 2; j++) {
      APPROX_EQ(d[j][0], i ? 12 : 35, 1e-10);
      APPROX_EQ(d[j][1], i ? 4 : 0, 1e-10);
    }
    APPROX_EQ(b[0], 5, 1e-10);
    APPROX_EQ(b[1], 7, 1e-10);
  }
}
