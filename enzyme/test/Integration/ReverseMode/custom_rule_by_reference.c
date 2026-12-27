// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 -DSPLIT %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SPLIT
// RUN: %clang -std=c11 -O1 -DTAPE %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=TAPE

#include "../test_utils.h"

// A rule can take a parameter by reference that the function takes by value:
// "byref_<n>" says so of parameter n of the rule.

extern int enzyme_width;
extern int enzyme_dup;
extern int enzyme_out;

double __enzyme_autodiff(void *, ...);

static int calls = 0;

// A number, and the derivative of the result.
__attribute__((noinline)) static double square(double x) { return x * x; }

static double square_augment(const double *x) {
  calls++;
  return *x * *x;
}

static double square_reverse(const double *x, const double *dres) {
  return 2 * *x * *dres;
}

void *__enzyme_register_gradient_square[] = {
    (void *)square, (void *)square_augment, (void *)square_reverse,
    (void *)"byref_0", (void *)"byref_1"};

// A struct that the C ABI passes in memory. It has a shadow.
typedef struct {
  double a, b, c, d;
} Big;

__attribute__((noinline)) static double norm(Big x, double *first) {
  *first = x.a;
  return x.a * x.b + x.c * x.d;
}

static double norm_augment(const Big *x, Big *dx, double *first,
                           double *dfirst) {
  calls++;
  *first = x->a;
  return x->a * x->b + x->c * x->d;
}

static void add_norm(const Big *x, Big *dx, double *dfirst, double dres) {
  dx->a += dres * x->b + *dfirst;
  dx->b += dres * x->a;
  dx->c += dres * x->d;
  dx->d += dres * x->c;
  *dfirst = 0;
}

static void norm_reverse(const Big *x, Big *dx, double *first, double *dfirst,
                         double dres) {
  add_norm(x, dx, dfirst, dres);
}

void *__enzyme_register_gradient_norm[] = {
    (void *)norm, (void *)norm_augment, (void *)norm_reverse,
    (void *)"byref_0"};

static double norm_augment2(const Big *x, Big *dx1, Big *dx2, double *first,
                            double *dfirst1, double *dfirst2) {
  return norm_augment(x, dx1, first, dfirst1);
}

static void norm_reverse2(const Big *x, Big *dx1, Big *dx2, double *first,
                          double *dfirst1, double *dfirst2, double dres1,
                          double dres2) {
  add_norm(x, dx1, dfirst1, dres1);
  add_norm(x, dx2, dfirst2, dres2);
}

void *__enzyme_register_gradient_norm2[] = {
    (void *)norm, (void *)norm_augment2, (void *)norm_reverse2,
    (void *)"byref_0", (void *)"width_2"};

#ifdef SPLIT
// The C ABI of x86-64 passes this struct as two parameters.
// SPLIT: Cannot use pair_augment as a custom rule of pair that takes parameter 0 by reference ("byref_0"): it has 1 parameters and needs 2. Take a struct by value, as the function does
typedef struct {
  double a, b;
} Pair;
__attribute__((noinline)) static double pair(Pair x) { return x.a * x.b; }
static double pair_augment(const Pair *x) { return x->a * x->b; }
static Pair pair_reverse(const Pair *x, double dres) {
  Pair res = {dres * x->b, dres * x->a};
  return res;
}
void *__enzyme_register_gradient_pair[] = {
    (void *)pair, (void *)pair_augment, (void *)pair_reverse,
    (void *)"byref_0"};
double use_pair(double x) {
  Pair p = {x, x};
  return pair(p);
}
double dpair(double x) {
  return __enzyme_autodiff((void *)use_pair, enzyme_out, x);
}
#endif

#ifdef TAPE
// TAPE: Cannot use cube_reverse as a custom rule of cube that takes parameter 2 by reference ("byref_2"): parameter 2 belongs to the tape, which cannot be taken by reference
typedef struct {
  double tape, res;
} Cube;
__attribute__((noinline)) static double cube(double x) { return x * x * x; }
static Cube cube_augment(double x) {
  Cube res = {x * x, x * x * x};
  return res;
}
static double cube_reverse(double x, double dres, const double *tape) {
  return 3 * *tape * dres;
}
void *__enzyme_register_gradient_cube[] = {
    (void *)cube, (void *)cube_augment, (void *)cube_reverse,
    (void *)"byref_2"};
double dcube(double x) {
  return __enzyme_autodiff((void *)cube, enzyme_out, x);
}
#endif

static double use_square(double x) { return 3 * square(x); }

static void use_norm(double *x, double *out) {
  Big big = {x[0], x[1], x[0], x[1]};
  double first;
  double res = norm(big, &first);
  *out = res * first;
}

int main() {
  APPROX_EQ(__enzyme_autodiff((void *)use_square, enzyme_out, 5.0), 30, 1e-10);
  APPROX_EQ(calls, 1, 1e-10);
  {
    double x[2] = {2, 5}, dx[2] = {0, 0}, out = 0, dout = 1;
    __enzyme_autodiff((void *)use_norm, enzyme_dup, x, dx, enzyme_dup, &out,
                      &dout);
    APPROX_EQ(out, 40, 1e-10);
    APPROX_EQ(dx[0], 40, 1e-10);
    APPROX_EQ(dx[1], 8, 1e-10);
    APPROX_EQ(calls, 2, 1e-10);
  }
  {
    double x[2] = {2, 5}, dx1[2] = {0, 0}, dx2[2] = {0, 0};
    double out = 0, dout1 = 1, dout2 = 10;
    __enzyme_autodiff((void *)use_norm, enzyme_width, 2, enzyme_dup, x, dx1,
                      dx2, enzyme_dup, &out, &dout1, &dout2);
    APPROX_EQ(out, 40, 1e-10);
    APPROX_EQ(dx1[0], 40, 1e-10);
    APPROX_EQ(dx1[1], 8, 1e-10);
    APPROX_EQ(dx2[0], 400, 1e-10);
    APPROX_EQ(dx2[1], 80, 1e-10);
    APPROX_EQ(calls, 3, 1e-10);
  }
  return 0;
}
