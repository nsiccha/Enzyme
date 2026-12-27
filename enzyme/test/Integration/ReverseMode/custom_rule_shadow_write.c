// RUN: %clang -std=c11 -O0 -DCLEAR %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O1 -DCLEAR %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O2 -DCLEAR %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O3 -DCLEAR %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O0 -DFILL %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s
// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=QUIET --implicit-check-not="floating-point shadow"
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=QUIET --implicit-check-not="floating-point shadow"

// The augmented pass must leave the output seed for the reverse pass.
// CHECK: warning: {{.*}}augmented forward pass scaled_augment of the custom rule for scaled writes to the floating-point shadow of parameter 2
// CHECK-NOT: floating-point shadow
// CHECK: define {{.*}}@differentiate
// QUIET: define {{.*}}@differentiate

extern int enzyme_dup;
void __enzyme_autodiff(void *, ...);

__attribute__((noinline)) static void scaled(const double *x, double *out) {
  *out = 3.0 * *x;
}

static void *scaled_augment(const double *x, double *dx, double *out,
                            double *dout) {
  *out = 3.0 * *x;
#ifdef CLEAR
  *dout = 0.0;
#elif defined(FILL)
  __builtin_memset(dout, 0, sizeof(*dout));
#endif
  return 0;
}

static void scaled_reverse(const double *x, double *dx, double *out,
                           double *dout, void *tape) {
  *dx += 3.0 * *dout;
  *dout = 0.0;
}

__attribute__((used)) void *__enzyme_register_gradient_scaled[] = {
    (void *)scaled, (void *)scaled_augment, (void *)scaled_reverse};

static void apply(const double *x, double *out) { scaled(x, out); }

void differentiate(double *x, double *dx, double *out, double *dout) {
  __enzyme_autodiff((void *)apply, enzyme_dup, x, dx, enzyme_dup, out, dout);
}
