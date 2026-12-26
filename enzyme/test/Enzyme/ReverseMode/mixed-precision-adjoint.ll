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
; CHECK: %[[DENOM:.+]] = fpext {{.*}}float %sigma to double
; CHECK-NOT: fptrunc
; CHECK: %[[QUOTIENT:.+]] = fdiv {{.*}}double {{.*}}, %[[DENOM]]
; CHECK: fptrunc {{.*}}double %[[QUOTIENT]] to float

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

; Each component of the output adjoint is too small for float (2^-200).
; Multiplication by 2^100 brings both back into range before the call
; boundary, where the vector must again have float elements.
declare <2 x float> @__enzyme_autodiff_v2f32(...)

define double @product(<2 x float> %x) {
  %scaled = fmul <2 x float> %x, <float 0x4630000000000000, float 0x4630000000000000>
  %wide = fpext <2 x float> %scaled to <2 x double>
  %a = extractelement <2 x double> %wide, i32 0
  %b = extractelement <2 x double> %wide, i32 1
  %diff = fsub double %a, %b
  %result = fmul double %diff, 0x3370000000000000
  ret double %result
}

define i32 @main() {
  %small = call i1 @check(double 1.0e-30, double 1.0e-60)
  %large = call i1 @check(double 1.0e30, double 1.0e60)
  %subnormal = call i1 @check(double 1.0e-30, double 1.0e-45)
  %ordinary = call i1 @check(double 4.0, double 2.0)
  %a = and i1 %small, %large
  %b = and i1 %subnormal, %ordinary
  %scalars = and i1 %a, %b
  %grad = call <2 x float> (...) @__enzyme_autodiff_v2f32(double (<2 x float>)* @product, <2 x float> <float 1.0, float 2.0>)
  %matches = fcmp oeq <2 x float> %grad, <float 0x39B0000000000000, float 0xB9B0000000000000>
  %first = extractelement <2 x i1> %matches, i32 0
  %second = extractelement <2 x i1> %matches, i32 1
  %vector = and i1 %first, %second
  %ok = and i1 %scalars, %vector
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}
