// RUN: %clang -std=c11 -O1 -DWIDE_FIRST %s -S -emit-llvm -o %t.ll
// RUN: not %opt %t.ll %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -disable-output 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O1 -DEXTERNAL %s -S -emit-llvm -o %t.ll
// RUN: not %opt %t.ll %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -disable-output 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O1 -DSEED -DWIDE_FIRST %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 -DSEED -DTAKE_ADDRESS %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 -DSEED -DEXTERNAL %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S -o %t.ll
// RUN: %clang -std=c11 -O1 -DDEFINITIONS %s %t.ll -o %t.exe && %t.exe

// CHECK: Forward and Reverse share the shadow of global variable "factors" at width 1 in a program also using width 2

// A global which other files can name has a scalar shadow. It must not be
// the first lane of a wider derivative, whichever derivative comes first.
// Without an explicit scalar seed, Reverse would leave 5 in that shadow
// and Forward would return 35 instead of 10.
#ifdef EXTERNAL
extern double factors[2];
#ifdef SEED
extern double factors_shadow[2];
#endif
#else
double factors[2] = {10, 2};
#if defined(SEED) || defined(DEFINITIONS)
double factors_shadow[2] = {0, 0};
#endif
#endif

#ifdef TAKE_ADDRESS
// A pointer to the array must not make the two modes share their wide lanes.
double *escape = factors;
#endif

#ifndef DEFINITIONS
#include "../test_utils.h"

extern int enzyme_width;
void __enzyme_fwddiff(void *, ...);
void __enzyme_autodiff(void *, ...);

__attribute__((noinline)) static void scale(const double *restrict x,
                                            double *restrict y, int i) {
  *y = *x * factors[i];
}

static void wide(int i, double want) {
  double x = 5, d = 0, e = 0, y = 0, dy = 1, ey = 2;
  __enzyme_autodiff((void *)scale, enzyme_width, 2, enzyme_dup, &x, &d, &e,
                    enzyme_dup, &y, &dy, &ey, enzyme_const, i);
  TEST_EQ(d, want);
  TEST_EQ(e, 2 * want);
  d = 1;
  e = 2;
  dy = ey = 0;
  __enzyme_fwddiff((void *)scale, enzyme_width, 2, enzyme_dup, &x, &d, &e,
                   enzyme_dup, &y, &dy, &ey, enzyme_const, i);
  TEST_EQ(dy, want);
  TEST_EQ(ey, 2 * want);
}

static void scalar(int i, double want) {
  double x = 5, d = 0, y = 0, dy = 1;
  __enzyme_autodiff((void *)scale, enzyme_dup, &x, &d, enzyme_dup, &y, &dy,
                    enzyme_const, i);
  TEST_EQ(d, want);
#ifdef SEED
  TEST_EQ(factors_shadow[i], 5);
  factors_shadow[i] = 3;
  want += 15;
#endif
  dy = 0;
  d = 1;
  __enzyme_fwddiff((void *)scale, enzyme_dup, &x, &d, enzyme_dup, &y, &dy,
                   enzyme_const, i);
  TEST_EQ(dy, want);
}

int main(void) {
  for (volatile int i = 0; i < 2; i++) {
    double want = i ? 2 : 10;
#ifdef WIDE_FIRST
    wide(i, want);
    scalar(i, want);
#else
    scalar(i, want);
    wide(i, want);
#endif
#ifdef SEED
    TEST_EQ(factors_shadow[i], 3);
#endif
  }
  return 0;
}
#endif
