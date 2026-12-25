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

declare double @__enzyme_autodiff(i8*, ...)

define double @dboth(double %x) {
entry:
  %r = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double)* @both to i8*), double %x)
  ret double %r
}

define double @dreused(double %x) {
entry:
  %r = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double)* @reused to i8*), double %x)
  ret double %r
}

define double @dinplace(double* %a, double* %da) {
entry:
  %r = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double*)* @inplace to i8*), double* %a, double* %da)
  ret double %r
}

; CHECK: define internal { double } @diffeboth(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %ip = alloca double, align 8
; CHECK-NEXT:   %frac = call double @modf(double %x, double* writeonly %ip)
; CHECK-NEXT:   %int = load double, double* %ip, align 8
; CHECK-NEXT:   %[[V0:.+]] = fmul fast double %differeturn, %int
; CHECK-NEXT:   %[[V1:.+]] = insertvalue { double } {{(undef|poison)}}, double %[[V0]], 0
; CHECK-NEXT:   ret { double } %[[V1]]
; CHECK-NEXT: }

; CHECK: define internal { double } @differeused(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %integral_part = alloca double, align 8
; CHECK-NEXT:   %frac = call double @modf(double %x, double* writeonly %integral_part)
; CHECK-NEXT:   %[[V0:.+]] = load double, double* %integral_part, align 8
; CHECK-NEXT:   %[[V1:.+]] = fmul fast double %differeturn, %[[V0]]
; CHECK-NEXT:   %[[V2:.+]] = fmul fast double %differeturn, %x
; CHECK-NEXT:   %[[V3:.+]] = fadd fast double %[[V1]], %[[V2]]
; CHECK-NEXT:   %[[V4:.+]] = fmul fast double %differeturn, %x
; CHECK-NEXT:   %[[V5:.+]] = fadd fast double %[[V3]], %[[V4]]
; CHECK-NEXT:   %[[V6:.+]] = insertvalue { double } {{(undef|poison)}}, double %[[V5]], 0
; CHECK-NEXT:   ret { double } %[[V6]]
; CHECK-NEXT: }

; CHECK: define internal void @diffeinplace(double* %a, double* %"a'", double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %integral_part = alloca double, align 8
; CHECK-NEXT:   %x = load double, double* %a, align 8
; CHECK-NEXT:   %frac = call double @modf(double %x, double* writeonly %integral_part)
; CHECK-NEXT:   %[[V0:.+]] = load double, double* %integral_part, align 8
; CHECK-NEXT:   store double %[[V0]], double* %a, align 8
; CHECK-NEXT:   store double 0.000000e+00, double* %"a'", align 8
; CHECK-NEXT:   %[[V1:.+]] = load double, double* %"a'", align 8
; CHECK-NEXT:   %[[V2:.+]] = fadd fast double %[[V1]], %differeturn
; CHECK-NEXT:   store double %[[V2]], double* %"a'", align 8
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
