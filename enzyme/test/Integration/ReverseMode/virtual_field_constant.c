// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -

#include "../test_utils.h"

void __enzyme_autodiff(void *, ...);
void *__enzyme_virtualreverse(void *);

typedef struct Model {
  double *data;
  void (*use)(struct Model *, double *, double *, int);
  double (*eval)(struct Model *, double *);
} Model;

static __attribute__((noinline)) void use(Model *m, double *a, double *b,
                                          int active) {
  m->data = active ? a : b;
}

static __attribute__((noinline)) double eval(Model *m, double *a) {
  return a[0] * m->data[0] * m->data[1];
}

static double f(Model *m, double *a, double *b, int active) {
  m->use(m, a, b, active);
  return m->eval(m, a);
}

int main(void) {
  for (int active = 1; active >= 0; --active) {
    double a[] = {2, 3}, b[] = {5, 7}, da[] = {0, 0};
    double x[] = {1, 1}, dx[] = {0, 0};
    Model m = {x, use, eval};
    Model dm = {dx, __enzyme_virtualreverse((void *)use),
                __enzyme_virtualreverse((void *)eval)};
    __enzyme_autodiff((void *)f, enzyme_dup, &m, &dm, enzyme_dup, a,
                      da, enzyme_const, b, enzyme_const, active);
    TEST_EQ(da[0], active ? 12 : 35);
    TEST_EQ(da[1], active ? 4 : 0);
    TEST_EQ(b[0], 5);
    TEST_EQ(b[1], 7);
  }
  return 0;
}
