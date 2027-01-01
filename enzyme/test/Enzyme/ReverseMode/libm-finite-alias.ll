; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg,adce)" -S | FileCheck %s; fi

; glibc exports a libm function f also as __f_finite, and a lookup of the address of f
; can give that name. Julia 1.10 reaches C's fmod that way. The rule of f applies.

declare double @__fmod_finite(double, double)
declare float @__remainderf_finite(float, float)

define double @fmod_(double %x, double %y) {
entry:
  %r = call double @__fmod_finite(double %x, double %y)
  ret double %r
}

define float @remainder_(float %x, float %y) {
entry:
  %r = call float @__remainderf_finite(float %x, float %y)
  ret float %r
}

define [2 x double] @dfmod(double %x, double %y) {
entry:
  %r = call [2 x double] (...) @__enzyme_autodiff.d(ptr @fmod_, double %x, double %y)
  ret [2 x double] %r
}

define [2 x float] @dremainder(float %x, float %y) {
entry:
  %r = call [2 x float] (...) @__enzyme_autodiff.f(ptr @remainder_, float %x, float %y)
  ret [2 x float] %r
}

define double @ffmod(double %x, double %y) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @fmod_, double %x, double 1.0, double %y, double 1.0)
  ret double %r
}

declare [2 x double] @__enzyme_autodiff.d(...)
declare [2 x float] @__enzyme_autodiff.f(...)
declare double @__enzyme_fwddiff(...)

; CHECK: define internal { double, double } @diffefmod_(
; CHECK:   %[[r:.+]] = call fast double @__fmod_finite(double %x, double %y)
; CHECK:   %[[s:.+]] = fsub fast double %x, %[[r]]
; CHECK:   %[[q:.+]] = fdiv fast double %[[s]], %y
; CHECK:   call fast double @llvm.round.f64(double %[[q]])

; CHECK: define internal { float, float } @differemainder_(
; CHECK:   %[[r:.+]] = call fast float @__remainderf_finite(float %x, float %y)
; CHECK:   %[[s:.+]] = fsub fast float %x, %[[r]]
; CHECK:   %[[q:.+]] = fdiv fast float %[[s]], %y
; CHECK:   call fast float @llvm.round.f32(float %[[q]])

; CHECK: define internal double @fwddiffefmod_(
; CHECK:   %[[r:.+]] = call fast double @__fmod_finite(double %x, double %y)
; CHECK:   call fast double @llvm.round.f64(
