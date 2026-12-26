; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify,function(mem2reg,instsimplify,simplifycfg)" -S %s -o %t
; RUN: %FileCheck %s < %t
; RUN: %lli %t
; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -enzyme-fast-math-flags=0 -passes="enzyme,verify,function(mem2reg,instsimplify,simplifycfg),default<O2>" -S %s -o %t.strict
; RUN: %lli %t.strict
;
; The primal division rounds to float. Its incoming adjoint can underflow
; or overflow in float even though the final derivative fits.
; CHECK-LABEL: define double @term(
; CHECK: fdiv float
; CHECK: fpext float
; CHECK-LABEL: define internal {{.*}}@diffeterm(
; CHECK-NOT: fptrunc
; CHECK: fpext float {{.*}} to double
; CHECK-NOT: fptrunc
; CHECK: fdiv {{.*}}double
; CHECK: fptrunc double {{.*}} to float

declare float @__enzyme_autodiff(...)

define double @term(float %q, float %sigma, double %weight) {
  %div = fdiv float %q, %sigma
  %wide = fpext float %div to double
  %ret = fmul double %wide, %weight
  ret double %ret
}

define float @slope(float %q, float %sigma, double %weight) noinline {
  %grad = call float (...) @__enzyme_autodiff(double (float, float, double)* @term, float %q, metadata !"enzyme_const", float %sigma, metadata !"enzyme_const", double %weight)
  ret float %grad
}

define i1 @check(double %scale, double %weight) {
  %sigma = fptrunc double %scale to float
  %actual = call float @slope(float 2.0, float %sigma, double %weight)
  %denom = fpext float %sigma to double
  %quotient = fdiv double %weight, %denom
  %expected = fptrunc double %quotient to float
  %ok = fcmp oeq float %actual, %expected
  ret i1 %ok
}

define i32 @main() {
  %small = call i1 @check(double 1.0e-30, double 1.0e-60)
  %large = call i1 @check(double 1.0e30, double 1.0e60)
  %subnormal = call i1 @check(double 1.0e-30, double 1.0e-45)
  %ordinary = call i1 @check(double 4.0, double 2.0)
  %a = and i1 %small, %large
  %b = and i1 %subnormal, %ordinary
  %ok = and i1 %a, %b
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}
