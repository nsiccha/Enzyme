// Mismatched activity is a correctness concern, so it is reported as an
// ordinary diagnostic rather than requiring the user to pass -Rpass=enzyme.
//
// Here the pointer leads to data of an enzyme_const argument. Without runtime
// activity the only derivative storage Enzyme has for it is that data, so
// continuing would write derivatives into it: it is an error.

// RUN: %clang -std=c11 -g -O1 %s -S -emit-llvm -o /dev/null %loadClangEnzyme -Xclang -verify=refused -mllvm -enzyme-postopt=0
// RUN: %clang -std=c11 -g -O2 %s -S -emit-llvm -o /dev/null %loadClangEnzyme -Xclang -verify=refused -mllvm -enzyme-postopt=0
// RUN: if [ %llvmver -ge 12 ]; then %clang -std=c11 -g -O1 %s -S -emit-llvm -o /dev/null %newLoadClangEnzyme -Xclang -verify=refused -mllvm -enzyme-postopt=0; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -std=c11 -g -O2 %s -S -emit-llvm -o /dev/null %newLoadClangEnzyme -Xclang -verify=refused -mllvm -enzyme-postopt=0; fi

// -enzyme-mixed-activity-error=0 gives the warning that mismatches of other
// pointers get, and compilation succeeds.

// RUN: %clang -std=c11 -g -O1 %s -S -emit-llvm -o /dev/null %loadClangEnzyme -Xclang -verify -mllvm -enzyme-postopt=0 -mllvm -enzyme-mixed-activity-error=0
// RUN: %clang -std=c11 -g -O2 %s -S -emit-llvm -o /dev/null %loadClangEnzyme -Xclang -verify -mllvm -enzyme-postopt=0 -mllvm -enzyme-mixed-activity-error=0
// RUN: if [ %llvmver -ge 12 ]; then %clang -std=c11 -g -O1 %s -S -emit-llvm -o /dev/null %newLoadClangEnzyme -Xclang -verify -mllvm -enzyme-postopt=0 -mllvm -enzyme-mixed-activity-error=0; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -std=c11 -g -O2 %s -S -emit-llvm -o /dev/null %newLoadClangEnzyme -Xclang -verify -mllvm -enzyme-postopt=0 -mllvm -enzyme-mixed-activity-error=0; fi

// RUN: %clang -std=c11 -g -O2 %s -S -emit-llvm -o /dev/null %loadClangEnzyme -mllvm -enzyme-postopt=0 -mllvm -enzyme-mixed-activity-error=0 2>&1 | FileCheck %s
// CHECK: warning: Enzyme: Mismatched activity
// CHECK-SAME: enzyme_runtime_activity

extern void __enzyme_autodiff(void *, ...);
extern int enzyme_const, enzyme_dup;

struct Container {
  double *data;
};

void f(struct Container *c, double *q) {
  c->data = q; // expected-warning-re {{Enzyme: Mismatched activity for:{{.*}}enzyme_runtime_activity{{.*}}}}
  // refused-error-re@-1 {{Enzyme: Mismatched activity for:{{.*}}data of an enzyme_const argument{{.*}}}}
}

void run(struct Container *c, struct Container *dc, double *q) {
  __enzyme_autodiff((void *)f, enzyme_dup, c, dc, enzyme_const, q);
}
