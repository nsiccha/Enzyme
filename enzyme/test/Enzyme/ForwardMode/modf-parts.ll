; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s

; The derivative of the fractional part times the integer part needs the integer
; part, which modf stores in memory.

declare double @modf(double, double*)

define double @both(double %x) {
entry:
  %ip = alloca double, align 8
  %frac = call double @modf(double %x, double* %ip)
  %int = load double, double* %ip, align 8
  %res = fmul double %frac, %int
  ret double %res
}

; The memory held a number with a derivative before.
define double @reused(double %x) {
entry:
  %ip = alloca double, align 8
  %sq = fmul double %x, %x
  store double %sq, double* %ip, align 8
  %before = load double, double* %ip, align 8
  %frac = call double @modf(double %x, double* %ip)
  %int = load double, double* %ip, align 8
  %prod = fmul double %frac, %int
  %res = fadd double %prod, %before
  ret double %res
}

; The memory is that of the caller, and has a derivative.
define double @inplace(double* %a) {
entry:
  %x = load double, double* %a, align 8
  %frac = call double @modf(double %x, double* %a)
  ret double %frac
}

declare double @__enzyme_fwddiff(i8*, ...)

define double @dboth(double %x) {
entry:
  %r = call double (i8*, ...) @__enzyme_fwddiff(i8* bitcast (double (double)* @both to i8*), double %x, double 1.0)
  ret double %r
}

define double @dreused(double %x) {
entry:
  %r = call double (i8*, ...) @__enzyme_fwddiff(i8* bitcast (double (double)* @reused to i8*), double %x, double 1.0)
  ret double %r
}

define double @dinplace(double* %a, double* %da) {
entry:
  %r = call double (i8*, ...) @__enzyme_fwddiff(i8* bitcast (double (double*)* @inplace to i8*), double* %a, double* %da)
  ret double %r
}

; CHECK: define internal double @fwddiffeboth(double %x, double %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %ip = alloca double, align 8
; CHECK-NEXT:   %frac = call double @modf(double %x, double* writeonly %ip)
; CHECK-NEXT:   %int = load double, double* %ip, align 8
; CHECK-NEXT:   %[[V0:.+]] = fmul fast double %"x'", %int
; CHECK-NEXT:   ret double %[[V0]]
; CHECK-NEXT: }

; CHECK: define internal double @fwddiffereused(double %x, double %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %integral_part = alloca double, align 8
; CHECK-NEXT:   %[[V0:.+]] = fmul fast double %"x'", %x
; CHECK-NEXT:   %[[V1:.+]] = fmul fast double %"x'", %x
; CHECK-NEXT:   %[[V2:.+]] = fadd fast double %[[V0]], %[[V1]]
; CHECK-NEXT:   %frac = call double @modf(double %x, double* writeonly %integral_part)
; CHECK-NEXT:   %[[V3:.+]] = load double, double* %integral_part, align 8
; CHECK-NEXT:   %[[V4:.+]] = fmul fast double %"x'", %[[V3]]
; CHECK-NEXT:   %[[V5:.+]] = fadd fast double %[[V4]], %[[V2]]
; CHECK-NEXT:   ret double %[[V5]]
; CHECK-NEXT: }

; CHECK: define internal double @fwddiffeinplace(double* %a, double* %"a'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %integral_part = alloca double, align 8
; CHECK-NEXT:   %"x'ipl" = load double, double* %"a'", align 8
; CHECK-NEXT:   %x = load double, double* %a, align 8
; CHECK-NEXT:   %frac = call double @modf(double %x, double* writeonly %integral_part)
; CHECK-NEXT:   %[[V0:.+]] = load double, double* %integral_part, align 8
; CHECK-NEXT:   store double 0.000000e+00, double* %"a'", align 8
; CHECK-NEXT:   store double %[[V0]], double* %a, align 8
; CHECK-NEXT:   ret double %"x'ipl"
; CHECK-NEXT: }
