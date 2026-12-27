// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -

#include "../test_utils.h"

#include <stdlib.h>

// Rules that are registered for several shadows at once, with "width_<n>" behind
// the functions. Such a rule is called once with all shadows.

extern int enzyme_width;
extern int enzyme_dup;
extern int enzyme_const;
extern int enzyme_out;
void __enzyme_autodiff(void *, ...);

typedef struct {
  double x[3], y[3];
} TwoThrees;

typedef struct {
  float x[2];
} TwoFloats;

typedef struct {
  void *saved;
  double *result;
  double *shadows[2];
} Made;

int calls;

// Overwrites its input: a second call would square it again.
__attribute__((noinline)) static void square(double *x) { *x = *x * *x; }

static void *square_augment(double *x, double *dx) {
  double *saved = (double *)malloc(sizeof(double));
  *saved = *x;
  *x = *x * *x;
  return saved;
}

static void square_reverse(double *x, double *dx, void *saved) {
  *dx *= 2 * *(double *)saved;
  free(saved);
}

static void *square_augment2(double *x, double *dx1, double *dx2) {
  calls++;
  return square_augment(x, dx1);
}

static void square_reverse2(double *x, double *dx1, double *dx2, void *saved) {
  *dx1 *= 2 * *(double *)saved;
  *dx2 *= 2 * *(double *)saved;
  free(saved);
}

void *__enzyme_register_gradient_square[] = {
    (void *)square, (void *)square_augment, (void *)square_reverse};
void *__enzyme_register_gradient_square2[] = {
    (void *)square, (void *)square_augment2, (void *)square_reverse2,
    (void *)"width_2"};

// Numbers, whose gradients the rule returns: those of x, then those of y.
__attribute__((noinline)) static double product(double x, double y) {
  return x * y;
}

typedef struct {
  double saved, result;
} Product;

static Product product_augment3(double x, double y) {
  calls++;
  Product res = {y, x * y};
  return res;
}

static TwoThrees product_reverse3(double x, double y, double d1, double d2,
                                  double d3, double saved) {
  TwoThrees res = {{d1 * saved, d2 * saved, d3 * saved},
                   {d1 * x, d2 * x, d3 * x}};
  return res;
}

void *__enzyme_register_gradient_product[] = {
    (void *)product, (void *)product_augment3, (void *)product_reverse3,
    (void *)"width_3"};

// The gradients come back in one register.
__attribute__((noinline)) static float cube(float x) { return x * x * x; }

static float cube_augment2(float x) {
  calls++;
  return x * x * x;
}

static TwoFloats cube_reverse2(float x, float d1, float d2) {
  TwoFloats res = {{d1 * 3 * x * x, d2 * 3 * x * x}};
  return res;
}

void *__enzyme_register_gradient_cube[] = {
    (void *)cube, (void *)cube_augment2, (void *)cube_reverse2,
    (void *)"width_2"};

// Returns an object, of which each shadow has its own.
__attribute__((noinline)) static double *make(double *x, int n) {
  double *res = (double *)malloc(n * sizeof(double));
  for (int i = 0; i < n; i++)
    res[i] = x[i] * x[i];
  return res;
}

static Made make_augment2(double *x, double *dx1, double *dx2, int n, int n1,
                          int n2) {
  calls++;
  double *shadows = (double *)calloc(2 * n, sizeof(double));
  Made res = {shadows, make(x, n), {shadows, shadows + n}};
  return res;
}

static void make_reverse2(double *x, double *dx1, double *dx2, int n, int n1,
                          int n2, void *saved) {
  double *shadows = (double *)saved;
  for (int i = 0; i < n; i++) {
    dx1[i] += 2 * x[i] * shadows[i];
    dx2[i] += 2 * x[i] * shadows[n + i];
  }
  free(saved);
}

void *__enzyme_register_gradient_make[] = {
    (void *)make, (void *)make_augment2, (void *)make_reverse2,
    (void *)"width_2"};

// One of the pointers is constant.
__attribute__((noinline)) static void scale(double *x, double *by) {
  *x = *x * *by;
}

static void *scale_augment2(double *x, double *dx1, double *dx2, double *by,
                            double *dby1, double *dby2) {
  calls++;
  // The shadows of a constant are the constant.
  APPROX_EQ(*dby1, *by, 1e-10);
  APPROX_EQ(*dby2, *by, 1e-10);
  *x = *x * *by;
  return 0;
}

static void scale_reverse2(double *x, double *dx1, double *dx2, double *by,
                           double *dby1, double *dby2, void *saved) {
  *dx1 *= *by;
  *dx2 *= *by;
}

void *__enzyme_register_gradient_scale[] = {
    (void *)scale, (void *)scale_augment2, (void *)scale_reverse2,
    (void *)"width_2"};

// Its tape is a struct, which the passes return and take in different ways.
__attribute__((noinline)) static double sum(double x, double y) {
  return x * y + x;
}

typedef struct {
  double dx, dy, unused;
} Partials;

typedef struct {
  Partials saved;
  double result;
} Sum;

typedef struct {
  double x[2], y[2];
} TwoTwos;

static Sum sum_augment2(double x, double y) {
  calls++;
  Sum res = {{y + 1, x, 0}, x * y + x};
  return res;
}

static TwoTwos sum_reverse2(double x, double y, double d1, double d2,
                            Partials saved) {
  TwoTwos res = {{d1 * saved.dx, d2 * saved.dx}, {d1 * saved.dy, d2 * saved.dy}};
  return res;
}

void *__enzyme_register_gradient_sum[] = {
    (void *)sum, (void *)sum_augment2, (void *)sum_reverse2, (void *)"width_2"};

typedef struct {
  double (*sum)(double, double);
  void (*square)(double *);
} Functions;

static void use_sum(double *x, double *res) { *res = sum(x[0], x[1]); }
static void use_pointers(Functions *fs, double *x, double *res) {
  fs->sum = sum;
  fs->square = square;
  __asm__ volatile("" : : : "memory");
  *res = fs->sum(x[0], x[1]);
  fs->square(res);
}
static void use_square(double *x) { square(x); }
static double use_product(double x, double y) { return product(x, y); }
static double use_product_constant(double x, double y) {
  return product(x, y) * x;
}
static void use_cube(double *x, double *res) { *res = cube((float)*x); }
static double use_make(double *x) {
  double *made = make(x, 2);
  double res = made[0] * made[1];
  free(made);
  return res;
}
static void use_scale(double *x, double *by) { scale(x, by); }

int main() {
  {
    double x = 3, dx1 = 1, dx2 = 10;
    __enzyme_autodiff((void *)use_square, enzyme_width, 2, enzyme_dup, &x, &dx1,
                      &dx2);
    APPROX_EQ(x, 9, 1e-10);
    APPROX_EQ(dx1, 6, 1e-10);
    APPROX_EQ(dx2, 60, 1e-10);
    APPROX_EQ(calls, 1, 1e-10);
    // One shadow still uses the rule for one.
    x = 3;
    dx1 = 1;
    __enzyme_autodiff((void *)use_square, enzyme_dup, &x, &dx1);
    APPROX_EQ(x, 9, 1e-10);
    APPROX_EQ(dx1, 6, 1e-10);
    APPROX_EQ(calls, 1, 1e-10);
  }
  {
    TwoThrees d = ((TwoThrees(*)(void *, ...))__enzyme_autodiff)(
        (void *)use_product, enzyme_width, 3, enzyme_out, 2.0, enzyme_out, 5.0);
    for (int i = 0; i < 3; i++) {
      APPROX_EQ(d.x[i], 5, 1e-10);
      APPROX_EQ(d.y[i], 2, 1e-10);
    }
    APPROX_EQ(calls, 2, 1e-10);
  }
  {
    typedef struct {
      double x[3];
    } Three;
    Three d = ((Three(*)(void *, ...))__enzyme_autodiff)(
        (void *)use_product_constant, enzyme_width, 3, enzyme_out, 2.0,
        enzyme_const, 5.0);
    for (int i = 0; i < 3; i++)
      APPROX_EQ(d.x[i], 20, 1e-10);
    APPROX_EQ(calls, 3, 1e-10);
  }
  {
    double x = 2, dx1 = 0, dx2 = 0, res = 0, dres1 = 1, dres2 = 10;
    __enzyme_autodiff((void *)use_cube, enzyme_width, 2, enzyme_dup, &x, &dx1,
                      &dx2, enzyme_dup, &res, &dres1, &dres2);
    APPROX_EQ(res, 8, 1e-5);
    APPROX_EQ(dx1, 12, 1e-5);
    APPROX_EQ(dx2, 120, 1e-4);
    APPROX_EQ(calls, 4, 1e-10);
  }
  {
    double x[2] = {2, 3}, dx1[2] = {0, 0}, dx2[2] = {100, 0};
    __enzyme_autodiff((void *)use_make, enzyme_width, 2, enzyme_dup, x, dx1,
                      dx2);
    APPROX_EQ(dx1[0], 36, 1e-10);
    APPROX_EQ(dx1[1], 24, 1e-10);
    APPROX_EQ(dx2[0], 136, 1e-10);
    APPROX_EQ(dx2[1], 24, 1e-10);
    APPROX_EQ(calls, 5, 1e-10);
  }
  {
    double x = 3, dx1 = 1, dx2 = 10, by = 7;
    __enzyme_autodiff((void *)use_scale, enzyme_width, 2, enzyme_dup, &x, &dx1,
                      &dx2, enzyme_const, &by);
    APPROX_EQ(x, 21, 1e-10);
    APPROX_EQ(dx1, 7, 1e-10);
    APPROX_EQ(dx2, 70, 1e-10);
    APPROX_EQ(calls, 6, 1e-10);
  }
  {
    double x[2] = {2, 4}, dx1[2] = {0, 0}, dx2[2] = {0, 0};
    double res = 0, dres1 = 1, dres2 = 10;
    __enzyme_autodiff((void *)use_sum, enzyme_width, 2, enzyme_dup, x, dx1, dx2,
                      enzyme_dup, &res, &dres1, &dres2);
    APPROX_EQ(res, 10, 1e-10);
    APPROX_EQ(dx1[0], 5, 1e-10);
    APPROX_EQ(dx1[1], 2, 1e-10);
    APPROX_EQ(dx2[0], 50, 1e-10);
    APPROX_EQ(dx2[1], 20, 1e-10);
    APPROX_EQ(calls, 7, 1e-10);
  }
  {
    Functions fs, dfs1, dfs2;
    double x[2] = {2, 4}, dx1[2] = {0, 0}, dx2[2] = {0, 0};
    double res = 0, dres1 = 1, dres2 = 10;
    __enzyme_autodiff((void *)use_pointers, enzyme_width, 2, enzyme_dup, &fs,
                      &dfs1, &dfs2, enzyme_dup, x, dx1, dx2, enzyme_dup, &res,
                      &dres1, &dres2);
    APPROX_EQ(res, 100, 1e-10);
    APPROX_EQ(dx1[0], 100, 1e-10);
    APPROX_EQ(dx1[1], 40, 1e-10);
    APPROX_EQ(dx2[0], 1000, 1e-10);
    APPROX_EQ(dx2[1], 400, 1e-10);
    APPROX_EQ(calls, 9, 1e-10);
  }
  return 0;
}
