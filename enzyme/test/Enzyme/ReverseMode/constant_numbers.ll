; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; A number in constant memory has no derivative, also where another file holds
; its value. Reverse stored one in a shadow that it made constant as well.

@table = external constant [2 x double]

; The program says itself where the derivatives of this one are.
@given = external constant [2 x double], !enzyme_shadow !0
@dgiven = external global [2 x double]

define double @f(double %x, i64 %i) {
entry:
  %p = getelementptr inbounds [2 x double], ptr @table, i64 0, i64 %i
  %v = load double, ptr %p, align 8
  %m = fmul double %x, %v
  ret double %m
}

define double @g(double %x, i64 %i) {
entry:
  %p = getelementptr inbounds [2 x double], ptr @given, i64 0, i64 %i
  %v = load double, ptr %p, align 8
  %m = fmul double %x, %v
  ret double %m
}

define double @df(double %x, i64 %i) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, double %x, i64 %i)
  ret double %r
}

define double @dg(double %x, i64 %i) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @g, double %x, i64 %i)
  ret double %r
}

declare double @__enzyme_autodiff(...)

!0 = !{ptr @dgiven}

; CHECK-NOT: @table_shadow

; CHECK: define internal { double } @diffef(double %x, i64 %i, double %differeturn)
; CHECK-NOT: store double {{.*}}@table
; CHECK: ret { double }

; CHECK: define internal { double } @diffeg(double %x, i64 %i, double %differeturn)
; CHECK: getelementptr inbounds [2 x double], ptr @dgiven
; CHECK: ret { double }
