; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S 2>&1 | FileCheck %s; fi

; The shadow of a pointer to a function holds the augmented and the reverse
; function in split mode, and no forward one. So such a call has no derivative
; in forward split mode.

@square_pointer = private unnamed_addr constant [1 x ptr] [ptr @square]

define double @square(double %x) {
entry:
  %mul = fmul fast double %x, %x
  ret double %mul
}

define double @apply(double %x, i64 %i) {
entry:
  %slot = getelementptr inbounds [1 x ptr], ptr @square_pointer, i64 0, i64 %i
  %f = load ptr, ptr %slot, align 8
  %v = call double %f(double %x)
  ret double %v
}

define double @derivative(double %x) {
entry:
  %d = call double (...) @__enzyme_fwdsplit(ptr @apply, double %x, double 1.0, i64 0, ptr null)
  ret double %d
}

declare double @__enzyme_fwdsplit(...)

; CHECK: Forward split mode cannot differentiate a call through a function pointer:   %v = call double %f(double %x)
