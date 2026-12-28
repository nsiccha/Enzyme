// RUN: %clang -std=c11 -O0 -DCASE=1 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O2 -DCASE=1 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O0 -DCASE=2 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O2 -DCASE=2 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O0 -DCASE=3 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O2 -DCASE=3 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O0 -DCASE=4 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: %clang -std=c11 -O2 -DCASE=4 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: %clang -std=c11 -O0 -DCASE=5 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O2 -DCASE=5 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O0 -DCASE=6 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O2 -DCASE=6 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O0 -DCASE=7 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: %clang -std=c11 -O2 -DCASE=7 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: %clang -std=c11 -O0 -DCASE=8 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: %clang -std=c11 -O2 -DCASE=8 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: %clang -std=c11 -O0 -DCASE=9 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=RIGHT
// RUN: %clang -std=c11 -O2 -DCASE=9 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=RIGHT
// RUN: %clang -std=c11 -O0 -DCASE=10 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=RIGHT
// RUN: %clang -std=c11 -O2 -DCASE=10 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=RIGHT
// RUN: %clang -std=c11 -O0 -DCASE=11 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=RIGHT
// RUN: %clang -std=c11 -O2 -DCASE=11 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=RIGHT
// RUN: %clang -std=c11 -O0 -DCASE=12 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O2 -DCASE=12 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES

// These rules compare an address in a shadow with the one in the argument, but
// still write to constant memory.

// WRITES: Cannot use the custom rule of total where parameter 2{{( \(v\))?}} points to constant memory. {{.*}}It writes there without a check, which would change the constant memory
// UNKNOWN: warning: {{.*}}The custom rule of total is used where parameter 2{{( \(v\))?}} points to constant memory.

// Cases 9 to 11 are right.
// RIGHT-NOT: The custom rule of total is used
// RIGHT: define {{.*}}@diffeuse

extern int enzyme_out;
extern int enzyme_const;
double __enzyme_autodiff(void *, ...);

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

// Changes v->data between the two loads that a rule compares.
double scratch[2];
static Vector *volatile slot;

static double total_reverse(double x, Vector *v, Vector *dv, double dres) {
  double dx = 0;
#if CASE == 1 // The check is the wrong way round.
  for (int i = 0; i < v->n; i++) {
    dx += dres * v->data[i];
    if (dv->data == v->data)
      dv->data[i] += dres * x;
  }
#elif CASE == 2 // Writes something else where the two are the same.
  for (int i = 0; i < v->n; i++) {
    dx += dres * v->data[i];
    dv->data[i] = dv->data == v->data ? 0 : dv->data[i] + dres * x;
  }
#elif CASE == 3 // The check decides what to write, but not whether.
  for (int i = 0; i < v->n; i++) {
    dx += dres * v->data[i];
    dv->data[i] = (dv->data == v->data ? 2 : 1) * dres * x;
  }
#elif CASE == 4 // Clears the constant memory, or gives it its value back.
  double *g = dv->data;
  for (int i = 0; i < v->n; i++)
    dx += dres * v->data[i];
  if (g == v->data)
    g[0] = 0;
#elif CASE == 5 // The wrong way round, with the address of the struct.
  for (int i = 0; i < v->n; i++) {
    dx += dres * v->data[i];
    if (dv == v)
      dv->data[i] += dres * x;
  }
#elif CASE == 6 // Like 3, with the address of the struct.
  double k = dres * x;
  if (dv != v)
    k *= 1.5;
  for (int i = 0; i < v->n; i++) {
    dx += dres * v->data[i];
    dv->data[i] += k;
  }
#elif CASE == 7 // The field changes before the check.
  double *g = dv->data, *old = v->data;
  scratch[0] = old[0];
  scratch[1] = old[1];
  slot->data = scratch;
  for (int i = 0; i < v->n; i++) {
    dx += dres * v->data[i];
    g[i] = g == v->data ? g[i] : dres * x;
  }
  v->data = old;
#elif CASE == 8 // The same with a branch.
  double *g = dv->data, *old = v->data;
  scratch[0] = old[0];
  scratch[1] = old[1];
  slot->data = scratch;
  for (int i = 0; i < v->n; i++) {
    dx += dres * v->data[i];
    if (g != v->data)
      g[i] += dres * x;
  }
  v->data = old;
#elif CASE == 9 // Checks the field.
  for (int i = 0; i < v->n; i++) {
    dx += dres * v->data[i];
    if (dv->data != v->data)
      dv->data[i] += dres * x;
  }
#elif CASE == 10 // Reads the argument in both cases, and writes in one.
  if (dv->data == v->data) {
    for (int i = 0; i < v->n; i++)
      dx += dres * v->data[i];
  } else {
    for (int i = 0; i < v->n; i++) {
      dx += dres * v->data[i];
      dv->data[i] += dres * x;
    }
  }
#elif CASE == 11 // Gives the argument its value back where the two are the same.
  if (dv->data == v->data) {
    for (int i = 0; i < v->n; i++)
      dx += dres * v->data[i];
    v->data[0] = scratch[0];
  } else {
    for (int i = 0; i < v->n; i++) {
      dx += dres * v->data[i];
      dv->data[i] += dres * x;
    }
    v->data[0] = scratch[0];
  }
#elif CASE == 12 // Copies derivatives to where the two are the same.
  double t[2] = {dres * x, dres * x};
  dx += dres * (v->data[0] + v->data[1]);
  if (dv->data == v->data)
    __builtin_memcpy(dv->data, t, sizeof(t));
#endif
  return dx;
}

void *__enzyme_register_gradient_total[] = {
    (void *)total, (void *)total_augment, (void *)total_reverse};

static double use(double x, Vector *v) { return total(x, v); }

int main() {
  double w[2] = {3, 4};
  Vector v = {w, 2};
  slot = &v;
  __enzyme_autodiff((void *)use, enzyme_out, 2.0, enzyme_const, &v);
  return 0;
}
