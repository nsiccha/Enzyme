// RUN: %clang -std=c11 -O0 -DWRITES %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O2 -g -DWRITES %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefixes=WRITES,LINE
// RUN: %clang -std=c11 -O0 -g -DWRITES -DWIDTH=2 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefixes=WRITES,LINE
// RUN: %clang -std=c11 -O2 -DWRITES -DWIDTH=2 %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=WRITES
// RUN: %clang -std=c11 -O0 -DREADS %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=READS
// RUN: %clang -std=c11 -O2 -DREADS %s -S -emit-llvm -o - | not %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=READS
// RUN: %clang -std=c11 -O0 -DHIDDEN %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=HIDDEN
// RUN: %clang -std=c11 -O2 -DHIDDEN %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=HIDDEN
// RUN: %clang -std=c11 -O0 -DELSEWHERE %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=ELSEWHERE
// RUN: %clang -std=c11 -O2 -DELSEWHERE %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=ELSEWHERE
// RUN: %clang -std=c11 -O0 -DWRITES -DPOINTER %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli - | FileCheck %s --check-prefix=POINTER
// RUN: %clang -std=c11 -O2 -DWRITES -DPOINTER %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli - | FileCheck %s --check-prefix=POINTER
// RUN: %clang -std=c11 -O2 -DWRITES -DPOINTER -DWIDTH=2 %s -S -emit-llvm -o - | %opt - %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | not %lli - | FileCheck %s --check-prefix=POINTER

// These rules use the shadow of a constant argument without a comparison that
// shows that it is the argument itself.

extern int enzyme_width;
extern int enzyme_out;
extern int enzyme_const;

#ifdef WIDTH
typedef struct {
  double d[WIDTH];
} Res;
#define WIDE enzyme_width, WIDTH,
#else
typedef double Res;
#define WIDE
#endif
Res __enzyme_autodiff(void *, ...);

double scaled(double x, double *w);
double scaled_reverse(double x, double *w, double *dw, double dres);
void keep(double *dw);

// WRITES: Cannot use the custom rule of scaled where parameter 2{{( \(w\))?}} points to constant memory. Constant memory has no derivative, so the reverse pass scaled_reverse gets the address of {{w|the argument}} itself as {{dw|parameter 3}}. It writes there without a check, which would change the constant memory
// LINE-SAME: ({{.*}}custom_rule_constant_errors.c:[[#@LINE+12]])
// READS: Cannot use the custom rule of scaled where parameter 2{{( \(w\))?}} points to constant memory. Constant memory has no derivative, so the reverse pass scaled_reverse gets the address of {{w|the argument}} itself as {{dw|parameter 3}}. It reads from there without a check, which would take the constant values for derivatives. Let it compare the two addresses first
// HIDDEN: warning: {{.*}}The custom rule of scaled is used where parameter 2{{( \(w\))?}} points to constant memory. Constant memory has no derivative, so the reverse pass scaled_reverse gets the address of {{w|the argument}} itself as {{dw|parameter 3}}. Enzyme cannot see whether it uses that as a derivative, because it passes the address to keep. It has to compare the two addresses first
// ELSEWHERE: warning: {{.*}}The custom rule of scaled is used where parameter 2{{( \(w\))?}} points to constant memory. Constant memory has no derivative, so the reverse pass scaled_reverse gets the address of {{w|the argument}} itself as {{dw|parameter 3}}. Enzyme cannot see whether it uses that as a derivative, because it is defined elsewhere. It has to compare the two addresses first
// POINTER: Enzyme: scaled, which has a custom rule, is called where parameter 2{{( \(w\))?}} points to constant memory.
// POINTER-NOT: result

__attribute__((noinline)) double scaled(double x, double *w) { return x * *w; }
double scaled_augment(double x, double *w, double *dw) { return x * *w; }
#ifndef ELSEWHERE
double scaled_reverse(double x, double *w, double *dw, double dres) {
#ifdef WRITES
  *dw += dres * x;
#elif defined(READS)
  return dres * *w + *dw;
#else
  keep(dw);
#endif
  return dres * *w;
}
#endif

void *__enzyme_register_gradient_scaled[] = {
    (void *)scaled, (void *)scaled_augment, (void *)scaled_reverse};

int printf(const char *, ...);

#ifdef POINTER
double (*volatile pointer)(double, double *) = scaled;
double use(double x, double *w) { return pointer(x, w); }
#else
double use(double x, double *w) { return scaled(x, w); }
#endif

int main() {
  double w = 3;
  __enzyme_autodiff((void *)use, WIDE enzyme_out, 2.0, enzyme_const, &w);
  printf("result %g\n", w);
  return 0;
}
