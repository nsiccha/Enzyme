// RUN: %clang -std=c11 -O1 -DWIDTH=3 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=THREE
// RUN: %clang -std=c11 -O1 -DWIDTH=1 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=ONE
// RUN: %clang -std=c11 -O1 -DWIDTH=2 -DSHORT %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SHORT
// RUN: %clang -std=c11 -O1 -DWIDTH=2 -DOTHER %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=OTHER

// A rule that is registered only for two shadows at once, and one that does not
// have the parameters for them.

extern int enzyme_width;
extern int enzyme_dup;
void __enzyme_autodiff(void *, ...);

__attribute__((noinline)) static void square(double *x) { *x = *x * *x; }

#if defined(SHORT)
static void square_augment2(double *x, double *dx) { *x = *x * *x; }
#elif defined(OTHER)
static void square_augment2(double *x, double *dx1, double dx2) {
  *x = *x * *x;
}
#else
static void square_augment2(double *x, double *dx1, double *dx2) {
  *x = *x * *x;
}
#endif

static void square_reverse2(double *x, double *dx1, double *dx2) {
  *dx1 = 0;
  *dx2 = 0;
}

void *__enzyme_register_gradient_square2[] = {
    (void *)square, (void *)square_augment2, (void *)square_reverse2,
    (void *)"width_2"};

static void use_square(double *x) { square(x); }

// THREE: No custom rule of square for 3 shadows: it is registered only for 2 shadows at once ("width_<n>")
// ONE: No custom rule of square for 1 shadow: it is registered only for 2 shadows at once ("width_<n>")
// SHORT: Cannot use square_augment2 as a custom rule of square for 2 shadows at once ("width_2"): it has 2 parameters and needs 3
// OTHER: Cannot use square_augment2 as a custom rule of square for 2 shadows at once ("width_2"): its parameter 3 has type double instead of ptr

void df(double *x, double *dx) {
#if WIDTH == 1
  __enzyme_autodiff((void *)use_square, enzyme_dup, x, dx);
#elif WIDTH == 2
  __enzyme_autodiff((void *)use_square, enzyme_width, 2, enzyme_dup, x, dx, dx);
#else
  __enzyme_autodiff((void *)use_square, enzyme_width, 3, enzyme_dup, x, dx, dx,
                    dx);
#endif
}
