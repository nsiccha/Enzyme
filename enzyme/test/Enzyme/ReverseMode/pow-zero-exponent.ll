; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,simplifycfg)" -S %s -o %t
; RUN: %FileCheck %s < %t
; RUN: %lli %t
; RUN: %opt -passes="default<O2>" -S %t -o %t.opt
; RUN: %lli %t.opt
;
; x^0 == 1 for every x, so the partial of pow(x, y) in its base x is zero when
; the exponent y is zero, as powi's rule already has it. The formula
; y * pow(x, y - 1) gives 0 * pow(0, -1) = 0 * Inf = NaN at x == 0, and NaN at
; a NaN base, where pow(NaN, 0) is 1. Survival weights (1 - p)^k with k = 0, 1,
; 2, ... reach this at p == 1. A nonzero exponent keeps its derivative, and the
; exponent's own partial is unchanged. A libm pow call reaches the same rule.

; CHECK-LABEL: define internal {{.*}} @diffetester(double %x, double %y, double %differeturn)
; CHECK: %[[yzero:.+]] = fcmp {{(.* )?}}oeq double %y, 0.000000e+00
; CHECK: select {{(.* )?}}i1 %[[yzero]], double 0.000000e+00, double
; CHECK: }

%pair = type { double, double }

declare double @__enzyme_autodiff(i8*, ...)
declare %pair @__enzyme_autodiff2(i8*, ...)
declare float @__enzyme_autodiff32(i8*, ...)
declare double @llvm.pow.f64(double, double)
declare float @llvm.pow.f32(float, float)
declare double @llvm.log.f64(double)
declare double @llvm.fabs.f64(double)
declare double @pow(double, double) #0

define double @tester(double %x, double %y) {
  %p = call double @llvm.pow.f64(double %x, double %y)
  ret double %p
}

define float @tester32(float %x, float %y) {
  %p = call float @llvm.pow.f32(float %x, float %y)
  ret float %p
}

define double @testerlibm(double %x, double %y) {
  %p = call double @pow(double %x, double %y) #0
  ret double %p
}

; d/dx with y constant
define double @dx(double %x, double %y) noinline {
  %g = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double)* @tester to i8*), double %x, metadata !"enzyme_const", double %y)
  ret double %g
}

; d/dx and d/dy
define %pair @dxy(double %x, double %y) noinline {
  %g = call %pair (i8*, ...) @__enzyme_autodiff2(i8* bitcast (double (double, double)* @tester to i8*), double %x, double %y)
  ret %pair %g
}

define float @dx32(float %x, float %y) noinline {
  %g = call float (i8*, ...) @__enzyme_autodiff32(i8* bitcast (float (float, float)* @tester32 to i8*), float %x, metadata !"enzyme_const", float %y)
  ret float %g
}

define double @dxlibm(double %x, double %y) noinline {
  %g = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double)* @testerlibm to i8*), double %x, metadata !"enzyme_const", double %y)
  ret double %g
}

define i1 @is(double %v, double %want) {
  %ok = fcmp oeq double %v, %want
  ret i1 %ok
}

define i32 @main() {
  ; zero exponent: zero at a zero base (either sign of the exponent) and at a NaN base
  %a0 = call double @dx(double 0.0, double 0.0)
  %k0 = call i1 @is(double %a0, double 0.0)
  %a1 = call double @dx(double 0.0, double -0.0)
  %k1 = call i1 @is(double %a1, double 0.0)
  %a2 = call double @dx(double 0x7FF8000000000000, double 0.0)
  %k2 = call i1 @is(double %a2, double 0.0)
  %a3 = call double @dx(double 2.0, double 0.0)
  %k3 = call i1 @is(double %a3, double 0.0)
  ; nonzero exponents keep their derivative: 1 * 0^0 = 1, 3 * 2^2 = 12, 2 * 0^1 = 0
  %a4 = call double @dx(double 0.0, double 1.0)
  %k4 = call i1 @is(double %a4, double 1.0)
  %a5 = call double @dx(double 2.0, double 3.0)
  %k5 = call i1 @is(double %a5, double 12.0)
  %a6 = call double @dx(double 0.0, double 2.0)
  %k6 = call i1 @is(double %a6, double 0.0)
  ; both active: the exponent's partial is unchanged (0 at a zero base, 8 log 2 at 2^3)
  %b0 = call %pair @dxy(double 0.0, double 0.0)
  %b0x = extractvalue %pair %b0, 0
  %b0y = extractvalue %pair %b0, 1
  %k7 = call i1 @is(double %b0x, double 0.0)
  %k8 = call i1 @is(double %b0y, double 0.0)
  %b1 = call %pair @dxy(double 2.0, double 3.0)
  %b1x = extractvalue %pair %b1, 0
  %b1y = extractvalue %pair %b1, 1
  %k9 = call i1 @is(double %b1x, double 12.0)
  %l2 = call double @llvm.log.f64(double 2.0)
  %w = fmul double %l2, 8.0
  %e = fsub double %b1y, %w
  %ae = call double @llvm.fabs.f64(double %e)
  %k10 = fcmp olt double %ae, 1.0e-12
  ; Float32
  %c0 = call float @dx32(float 0.0, float 0.0)
  %k11 = fcmp oeq float %c0, 0.0
  %c1 = call float @dx32(float 0.0, float 1.0)
  %k12 = fcmp oeq float %c1, 1.0
  ; libm pow
  %d0 = call double @dxlibm(double 0.0, double 0.0)
  %k13 = call i1 @is(double %d0, double 0.0)
  %d1 = call double @dxlibm(double 2.0, double 3.0)
  %k14 = call i1 @is(double %d1, double 12.0)

  %m0 = and i1 %k0, %k1
  %m1 = and i1 %m0, %k2
  %m2 = and i1 %m1, %k3
  %m3 = and i1 %m2, %k4
  %m4 = and i1 %m3, %k5
  %m5 = and i1 %m4, %k6
  %m6 = and i1 %m5, %k7
  %m7 = and i1 %m6, %k8
  %m8 = and i1 %m7, %k9
  %m9 = and i1 %m8, %k10
  %m10 = and i1 %m9, %k11
  %m11 = and i1 %m10, %k12
  %m12 = and i1 %m11, %k13
  %m13 = and i1 %m12, %k14
  %rc = select i1 %m13, i32 0, i32 1
  ret i32 %rc
}

attributes #0 = { nounwind memory(none) willreturn }
