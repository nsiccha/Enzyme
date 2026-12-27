// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | %lli -

#include "../test_utils.h"

// A constant argument has no shadow, so that a rule gets the argument itself.
// These rules compare the two addresses before they use the shadow.

extern int enzyme_width;
extern int enzyme_dup;
extern int enzyme_out;
extern int enzyme_const;

typedef struct {
  double d1, d2;
} Two;

double __enzyme_autodiff(void *, ...);
Two __enzyme_autodiff2(void *, ...);

// The check is around the statement.
__attribute__((noinline)) static double scaled(double x, double *w, int n) {
  double res = 0;
  for (int i = 0; i < n; i++)
    res += x * w[i];
  return res;
}

static double scaled_augment(double x, double *w, double *dw, int n, int dn) {
  return scaled(x, w, n);
}

static double scaled_reverse(double x, double *w, double *dw, int n, int dn,
                             double dres) {
  double dx = 0;
  for (int i = 0; i < n; i++) {
    dx += dres * w[i];
    if (dw != w)
      dw[i] += dres * x;
  }
  return dx;
}

void *__enzyme_register_gradient_scaled[] = {
    (void *)scaled, (void *)scaled_augment, (void *)scaled_reverse};

// The function writes to its argument, and so does the rule, also after it has
// found that the argument is constant.
__attribute__((noinline)) static double store(double x, double *out) {
  *out = 2 * x;
  return 3 * x;
}

static double store_augment(double x, double *out, double *dout) {
  if (dout == out) {
    *out = 2 * x;
    return 3 * x;
  }
  *out = 2 * x;
  *dout = 0;
  return 3 * x;
}

static double store_reverse(double x, double *out, double *dout, double dres) {
  int active = dout != out;
  double dx = 3 * dres;
  if (active) {
    dx += 2 * *dout;
    *dout = 0;
  }
  return dx;
}

void *__enzyme_register_gradient_store[] = {
    (void *)store, (void *)store_augment, (void *)store_reverse};

// The shadow of a struct holds the shadows of its pointers.
typedef struct {
  double *data;
  int n;
} Vector;

__attribute__((noinline)) static double total(double x, Vector *v) {
  double res = 0;
  for (int i = 0; i < v->n; i++)
    res += x * v->data[i];
  return res;
}

static double total_augment(double x, Vector *v, Vector *dv) {
  return total(x, v);
}

static double total_reverse(double x, Vector *v, Vector *dv, double dres) {
  double dx = 0;
  for (int i = 0; i < v->n; i++) {
    if (dv->data != v->data)
      dv->data[i] += dres * x;
    dx += dres * v->data[i];
  }
  return dx;
}

void *__enzyme_register_gradient_total[] = {
    (void *)total, (void *)total_augment, (void *)total_reverse};

// An argument that can be null.
__attribute__((noinline)) static double optional(double x, double *w) {
  return w ? x * *w : x;
}

static double optional_augment(double x, double *w, double *dw) {
  return optional(x, w);
}

static double optional_reverse(double x, double *w, double *dw, double dres) {
  if (!w)
    return dres;
  if (dw)
    *dw += dres * x;
  return dres * *w;
}

void *__enzyme_register_gradient_optional[] = {
    (void *)optional, (void *)optional_augment, (void *)optional_reverse};

// A rule that takes all shadows at once.
static double scaled_augment2(double x, double *w, double *dw1, double *dw2,
                              int n, int dn1, int dn2) {
  return scaled(x, w, n);
}

static Two scaled_reverse2(double x, double *w, double *dw1, double *dw2, int n,
                           int dn1, int dn2, double dres1, double dres2) {
  Two dx = {0, 0};
  for (int i = 0; i < n; i++) {
    dx.d1 += dres1 * w[i];
    dx.d2 += dres2 * w[i];
    if (dw1 != w) {
      dw1[i] += dres1 * x;
      dw2[i] += dres2 * x;
    }
  }
  return dx;
}

void *__enzyme_register_gradient_scaled2[] = {
    (void *)scaled, (void *)scaled_augment2, (void *)scaled_reverse2,
    (void *)"width_2"};

static double use_scaled(double x, double *w) { return scaled(x, w, 2); }
static double use_store(double x, double *out) { return store(x, out); }
static double use_total(double x, Vector *v) { return total(x, v); }
static double use_null(double x) { return optional(x, 0); }

// The same, called through pointers.
static double (*volatile scaled_pointer)(double, double *, int) = scaled;
static double (*volatile store_pointer)(double, double *) = store;
static double use_pointers(double x, double *w, double *out) {
  return scaled_pointer(x, w, 2) + store_pointer(x, out);
}

int main() {
  double w[2] = {3, 4}, dw[2] = {0, 0}, out = 1;
  APPROX_EQ(
      __enzyme_autodiff((void *)use_scaled, enzyme_out, 2.0, enzyme_const, w),
      7, 1e-10);
  APPROX_EQ(
      __enzyme_autodiff((void *)use_scaled, enzyme_out, 2.0, enzyme_dup, w, dw),
      7, 1e-10);
  APPROX_EQ(dw[0], 2, 1e-10);
  APPROX_EQ(dw[1], 2, 1e-10);

  APPROX_EQ(
      __enzyme_autodiff((void *)use_store, enzyme_out, 2.0, enzyme_const, &out),
      3, 1e-10);
  APPROX_EQ(out, 4, 1e-10);

  Vector v = {w, 2};
  APPROX_EQ(
      __enzyme_autodiff((void *)use_total, enzyme_out, 2.0, enzyme_const, &v),
      7, 1e-10);

  APPROX_EQ(__enzyme_autodiff((void *)use_null, enzyme_out, 2.0), 1, 1e-10);

  Two both = __enzyme_autodiff2((void *)use_scaled, enzyme_width, 2, enzyme_out,
                                2.0, enzyme_const, w);
  APPROX_EQ(both.d1, 7, 1e-10);
  APPROX_EQ(both.d2, 7, 1e-10);

  out = 1;
  APPROX_EQ(__enzyme_autodiff((void *)use_pointers, enzyme_out, 2.0,
                              enzyme_const, w, enzyme_const, &out),
            10, 1e-10);
  APPROX_EQ(out, 4, 1e-10);

  // No rule has changed what is constant.
  APPROX_EQ(w[0], 3, 1e-10);
  APPROX_EQ(w[1], 4, 1e-10);
  return 0;
}
