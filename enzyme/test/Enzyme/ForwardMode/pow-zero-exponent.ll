; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(instsimplify)" -S %s -o %t
; RUN: %FileCheck %s < %t
; RUN: %lli %t
; RUN: %opt -passes="default<O2>" -S %t -o %t.opt
; RUN: %lli %t.opt
;
; Forward counterpart of ReverseMode/pow-zero-exponent.ll: the tangent of
; pow(x, y) from x is zero when the exponent y is zero, also at x == 0, where
; y * pow(x, y - 1) gives 0 * Inf = NaN, and at a NaN x.

; CHECK-LABEL: define internal {{.*}} @fwddiffetester(double %x, double %"x'", double %y)
; CHECK: %[[yzero:.+]] = fcmp {{(.* )?}}oeq double %y, 0.000000e+00
; CHECK: select {{(.* )?}}i1 %[[yzero]], double 0.000000e+00, double
; CHECK: }

declare double @__enzyme_fwddiff(i8*, ...)
declare float @__enzyme_fwddiff32(i8*, ...)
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

; tangent from x alone
define double @tx(double %x, double %y) noinline {
  %g = call double (i8*, ...) @__enzyme_fwddiff(i8* bitcast (double (double, double)* @tester to i8*), double %x, double 1.0, metadata !"enzyme_const", double %y)
  ret double %g
}

; tangent from x and y, each with tangent 1
define double @txy(double %x, double %y) noinline {
  %g = call double (i8*, ...) @__enzyme_fwddiff(i8* bitcast (double (double, double)* @tester to i8*), double %x, double 1.0, double %y, double 1.0)
  ret double %g
}

define float @tx32(float %x, float %y) noinline {
  %g = call float (i8*, ...) @__enzyme_fwddiff32(i8* bitcast (float (float, float)* @tester32 to i8*), float %x, float 1.0, metadata !"enzyme_const", float %y)
  ret float %g
}

define double @txlibm(double %x, double %y) noinline {
  %g = call double (i8*, ...) @__enzyme_fwddiff(i8* bitcast (double (double, double)* @testerlibm to i8*), double %x, double 1.0, metadata !"enzyme_const", double %y)
  ret double %g
}

define i1 @is(double %v, double %want) {
  %ok = fcmp oeq double %v, %want
  ret i1 %ok
}

define i32 @main() {
  ; zero exponent: zero at a zero base (either sign of the exponent) and at a NaN base
  %a0 = call double @tx(double 0.0, double 0.0)
  %k0 = call i1 @is(double %a0, double 0.0)
  %a1 = call double @tx(double 0.0, double -0.0)
  %k1 = call i1 @is(double %a1, double 0.0)
  %a2 = call double @tx(double 0x7FF8000000000000, double 0.0)
  %k2 = call i1 @is(double %a2, double 0.0)
  %a3 = call double @tx(double 2.0, double 0.0)
  %k3 = call i1 @is(double %a3, double 0.0)
  ; nonzero exponents keep their derivative: 1 * 0^0 = 1, 3 * 2^2 = 12, 2 * 0^1 = 0
  %a4 = call double @tx(double 0.0, double 1.0)
  %k4 = call i1 @is(double %a4, double 1.0)
  %a5 = call double @tx(double 2.0, double 3.0)
  %k5 = call i1 @is(double %a5, double 12.0)
  %a6 = call double @tx(double 0.0, double 2.0)
  %k6 = call i1 @is(double %a6, double 0.0)
  ; both tangents: 0 + 0 at the origin, 12 + 8 log 2 at 2^3
  %b0 = call double @txy(double 0.0, double 0.0)
  %k7 = call i1 @is(double %b0, double 0.0)
  %b1 = call double @txy(double 2.0, double 3.0)
  %l2 = call double @llvm.log.f64(double 2.0)
  %w8 = fmul double %l2, 8.0
  %w = fadd double %w8, 12.0
  %e = fsub double %b1, %w
  %ae = call double @llvm.fabs.f64(double %e)
  %k8 = fcmp olt double %ae, 1.0e-12
  ; Float32
  %c0 = call float @tx32(float 0.0, float 0.0)
  %k9 = fcmp oeq float %c0, 0.0
  %c1 = call float @tx32(float 0.0, float 1.0)
  %k10 = fcmp oeq float %c1, 1.0
  ; libm pow
  %d0 = call double @txlibm(double 0.0, double 0.0)
  %k11 = call i1 @is(double %d0, double 0.0)
  %d1 = call double @txlibm(double 2.0, double 3.0)
  %k12 = call i1 @is(double %d1, double 12.0)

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
  %rc = select i1 %m11, i32 0, i32 1
  ret i32 %rc
}

attributes #0 = { nounwind memory(none) willreturn }
