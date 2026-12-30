// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -

#include "../test_utils.h"

void __enzyme_autodiff(void *, ...);

// On x86-64 the first two records travel as i64. Keep both calls so that
// the derivative must get back through the same argument twice.
typedef struct {
  float x;
  int n;
} FloatInt;

typedef struct {
  int n;
  float x;
} IntFloat;

typedef struct {
  float x, z;
} FloatPair;

#define DEFINE_CALLS(T, expr)                                                  \
  static __attribute__((noinline)) double inner_##T(T s, double y) {           \
    return expr;                                                               \
  }                                                                            \
  static __attribute__((noinline)) double mid_##T(T s, double y) {             \
    return inner_##T(s, y);                                                    \
  }                                                                            \
  static double f_##T(T *s, double *y) { return mid_##T(*s, *y); }

DEFINE_CALLS(FloatInt, s.n > 2 ? s.x * y : 0)
DEFINE_CALLS(IntFloat, s.n > 2 ? s.x * y : 0)
DEFINE_CALLS(FloatPair, s.x * y + s.z * y * y)

int main(void) {
  double y = 3, dy = 0;
  FloatInt a = {2, 3}, da = {0};
  __enzyme_autodiff((void *)f_FloatInt, enzyme_dup, &a, &da, enzyme_dup, &y, &dy);
  TEST_EQ(da.x, 3);
  TEST_EQ(dy, 2);

  dy = 0;
  IntFloat b = {3, 2}, db = {0};
  __enzyme_autodiff((void *)f_IntFloat, enzyme_dup, &b, &db, enzyme_dup, &y, &dy);
  TEST_EQ(db.x, 3);
  TEST_EQ(dy, 2);

  dy = 0;
  FloatPair c = {2, 5}, dc = {0};
  __enzyme_autodiff((void *)f_FloatPair, enzyme_dup, &c, &dc, enzyme_dup, &y, &dy);
  TEST_EQ(dc.x, 3);
  TEST_EQ(dc.z, 9);
  TEST_EQ(dy, 32);
  return 0;
}
