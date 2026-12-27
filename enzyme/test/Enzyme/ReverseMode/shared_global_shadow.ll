; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o /dev/null 2>&1 | FileCheck %s; fi

; Other files can use the shadow of a visible variable, so Forward and Reverse
; share it. Reverse adds to it and Forward reads the sum as the direction in
; which the variable changes. The compiler warns, once for each variable, unless
; the program has a shadow of its own.

@visible = global [2 x double] [double 1.000000e+01, double 2.000000e+00]
@named = global [2 x double] [double 1.000000e+01, double 2.000000e+00]
@named_shadow = external global [2 x double]
@count = global i64 3

define double @reads_visible(double %x, i64 %i) {
entry:
  %p = getelementptr inbounds [2 x double], ptr @visible, i64 0, i64 %i
  %v = load double, ptr %p, align 8
  %m = fmul double %x, %v
  ret double %m
}

define double @reads_named(double %x, i64 %i) {
entry:
  %p = getelementptr inbounds [2 x double], ptr @named, i64 0, i64 %i
  %v = load double, ptr %p, align 8
  %m = fmul double %x, %v
  ret double %m
}

define double @reads_count(double %x, i64 %i) {
entry:
  %n = load i64, ptr @count, align 8
  %v = sitofp i64 %n to double
  %m = fmul double %x, %v
  ret double %m
}

define void @derivatives(double %x, i64 %i) {
entry:
  %r1 = call double (...) @__enzyme_autodiff(ptr @reads_visible, double %x, i64 %i)
  %f1 = call double (...) @__enzyme_fwddiff(ptr @reads_visible, double %x, double 1.0, i64 %i)
  %r2 = call double (...) @__enzyme_autodiff(ptr @reads_named, double %x, i64 %i)
  %f2 = call double (...) @__enzyme_fwddiff(ptr @reads_named, double %x, double 1.0, i64 %i)
  %r3 = call double (...) @__enzyme_autodiff(ptr @reads_count, double %x, i64 %i)
  %f3 = call double (...) @__enzyme_fwddiff(ptr @reads_count, double %x, double 1.0, i64 %i)
  ret void
}

declare double @__enzyme_autodiff(...)
declare double @__enzyme_fwddiff(...)

; CHECK-NOT: use one buffer
; CHECK: warning: {{.*}}Forward and Reverse use one buffer for the derivative of the global variable "visible"
; CHECK-SAME: declare it const or static, or declare "visible_shadow"
; CHECK-NOT: use one buffer
