// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -

#include "../test_utils.h"

// Forward rules that are registered for several shadows at once, with
// "width_<n>" behind the functions. Such a rule is called once with all shadows.

extern int enzyme_width;
extern int enzyme_dup;
extern int enzyme_const;
void __enzyme_fwddiff(void *, ...);

typedef struct {
  double x[2];
} Two;

typedef struct {
  double result, shadows[2];
} Doubles;

typedef struct {
  float result, shadows[2];
} Floats;

int calls;

// Overwrites its input: a second call would square it again.
__attribute__((noinline)) static void square(double *x) { *x = *x * *x; }

static void square_forward(double *x, double *dx) {
  *dx *= 2 * *x;
  *x = *x * *x;
}

static void square_forward2(double *x, double *dx1, double *dx2) {
  calls++;
  *dx1 *= 2 * *x;
  *dx2 *= 2 * *x;
  *x = *x * *x;
}

void *__enzyme_register_derivative_square[] = {(void *)square,
                                               (void *)square_forward};
void *__enzyme_register_derivative_square2[] = {
    (void *)square, (void *)square_forward2, (void *)"width_2"};

__attribute__((noinline)) static double product(double x, double y) {
  return x * y;
}

static Doubles product_forward2(double x, double dx1, double dx2, double y,
                                double dy1, double dy2) {
  calls++;
  Doubles res = {x * y, {dx1 * y + x * dy1, dx2 * y + x * dy2}};
  return res;
}

void *__enzyme_register_derivative_product[] = {
    (void *)product, (void *)product_forward2, (void *)"width_2"};

__attribute__((noinline)) static float cube(float x) { return x * x * x; }

static Floats cube_forward2(float x, float dx1, float dx2) {
  calls++;
  Floats res = {x * x * x, {3 * x * x * dx1, 3 * x * x * dx2}};
  return res;
}

void *__enzyme_register_derivative_cube[] = {
    (void *)cube, (void *)cube_forward2, (void *)"width_2"};

// Returns an integer, which has no derivative.
typedef struct {
  int result, shadows[2];
} Ints;

__attribute__((noinline)) static int triple(double *x) {
  x[0] *= 3;
  return 2;
}

static Ints triple_forward2(double *x, double *dx1, double *dx2) {
  calls++;
  x[0] *= 3;
  dx1[0] *= 3;
  dx2[0] *= 3;
  Ints res = {2, {2, 2}};
  return res;
}

void *__enzyme_register_derivative_triple[] = {
    (void *)triple, (void *)triple_forward2, (void *)"width_2"};

// Returns an address, and takes an integer.
typedef struct {
  double *result, *shadows[2];
} Addresses;

__attribute__((noinline)) static double *element(double *x, int i) {
  return x + i;
}

static Addresses element_forward2(double *x, double *dx1, double *dx2, int i,
                                  int i1, int i2) {
  calls++;
  Addresses res = {x + i, {dx1 + i1, dx2 + i2}};
  return res;
}

void *__enzyme_register_derivative_element[] = {
    (void *)element, (void *)element_forward2, (void *)"width_2"};

typedef struct {
  double (*product)(double, double);
  void (*square)(double *);
} Functions;

static void use_triple(double *x, double *res) {
  int n = triple(x);
  *res = n * x[0] * *element(x, 1);
}
static void use_pointers(Functions *fs, double *x, double *res) {
  fs->product = product;
  fs->square = square;
  __asm__ volatile("" : : : "memory");
  *res = fs->product(x[0], x[1]);
  fs->square(res);
}
static void use_square(double *x) { square(x); }
static double use_product(double x, double y) { return product(x, y); }
static void use_product_result(double *x, double *res) {
  double p = product(x[0], x[1]);
  *res = p * p;
}
static double use_cube(double x) { return cube((float)x); }

int main() {
  {
    double x = 3, dx1 = 1, dx2 = 10;
    __enzyme_fwddiff((void *)use_square, enzyme_width, 2, enzyme_dup, &x, &dx1,
                     &dx2);
    APPROX_EQ(x, 9, 1e-10);
    APPROX_EQ(dx1, 6, 1e-10);
    APPROX_EQ(dx2, 60, 1e-10);
    APPROX_EQ(calls, 1, 1e-10);
    // One shadow still uses the rule for one.
    x = 3;
    dx1 = 1;
    __enzyme_fwddiff((void *)use_square, enzyme_dup, &x, &dx1);
    APPROX_EQ(x, 9, 1e-10);
    APPROX_EQ(dx1, 6, 1e-10);
    APPROX_EQ(calls, 1, 1e-10);
  }
  {
    Two d = ((Two(*)(void *, ...))__enzyme_fwddiff)(
        (void *)use_product, enzyme_width, 2, enzyme_dup, 2.0, 1.0, 0.0,
        enzyme_dup, 5.0, 0.0, 1.0);
    APPROX_EQ(d.x[0], 5, 1e-10);
    APPROX_EQ(d.x[1], 2, 1e-10);
    APPROX_EQ(calls, 2, 1e-10);
    d = ((Two(*)(void *, ...))__enzyme_fwddiff)(
        (void *)use_product, enzyme_width, 2, enzyme_dup, 2.0, 1.0, 10.0,
        enzyme_const, 5.0);
    APPROX_EQ(d.x[0], 5, 1e-10);
    APPROX_EQ(d.x[1], 50, 1e-10);
    APPROX_EQ(calls, 3, 1e-10);
  }
  {
    double x[2] = {2, 5}, dx1[2] = {1, 0}, dx2[2] = {0, 1};
    double res = 0, dres1 = 0, dres2 = 0;
    __enzyme_fwddiff((void *)use_product_result, enzyme_width, 2, enzyme_dup, x,
                     dx1, dx2, enzyme_dup, &res, &dres1, &dres2);
    APPROX_EQ(res, 100, 1e-10);
    APPROX_EQ(dres1, 100, 1e-10);
    APPROX_EQ(dres2, 40, 1e-10);
    APPROX_EQ(calls, 4, 1e-10);
  }
  {
    Two d = ((Two(*)(void *, ...))__enzyme_fwddiff)(
        (void *)use_cube, enzyme_width, 2, enzyme_dup, 2.0, 1.0, 10.0);
    APPROX_EQ(d.x[0], 12, 1e-5);
    APPROX_EQ(d.x[1], 120, 1e-4);
    APPROX_EQ(calls, 5, 1e-10);
  }
  {
    double x[2] = {2, 5}, dx1[2] = {1, 0}, dx2[2] = {0, 1};
    double res = 0, dres1 = 0, dres2 = 0;
    __enzyme_fwddiff((void *)use_triple, enzyme_width, 2, enzyme_dup, x, dx1,
                     dx2, enzyme_dup, &res, &dres1, &dres2);
    APPROX_EQ(res, 60, 1e-10);
    APPROX_EQ(dres1, 30, 1e-10);
    APPROX_EQ(dres2, 12, 1e-10);
    APPROX_EQ(calls, 7, 1e-10);
  }
  {
    Functions fs, dfs1, dfs2;
    double x[2] = {2, 5}, dx1[2] = {1, 0}, dx2[2] = {0, 1};
    double res = 0, dres1 = 0, dres2 = 0;
    __enzyme_fwddiff((void *)use_pointers, enzyme_width, 2, enzyme_dup, &fs,
                     &dfs1, &dfs2, enzyme_dup, x, dx1, dx2, enzyme_dup, &res,
                     &dres1, &dres2);
    APPROX_EQ(res, 100, 1e-10);
    APPROX_EQ(dres1, 100, 1e-10);
    APPROX_EQ(dres2, 40, 1e-10);
    APPROX_EQ(calls, 9, 1e-10);
  }
  return 0;
}
