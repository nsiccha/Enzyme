; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,default<O2>" -S | FileCheck %s; fi

; 1 / 0.1 rounds to 10, but the remainder of 1 and 0.1 is 1 - 9 * 0.1, so the
; derivative with respect to the divisor is -9. 0.25 / 0.1 rounds to 2.5, but
; the exact quotient is below 2.5, so the nearest whole number is 2.

define double @frem_(double %x, double %y) {
  %r = frem double %x, %y
  ret double %r
}

define double @fmod_(double %x, double %y) {
  %r = call double @fmod(double %x, double %y)
  ret double %r
}

define float @fmodf_(float %x, float %y) {
  %r = call float @fmodf(float %x, float %y)
  ret float %r
}

define double @remainder_(double %x, double %y) {
  %r = call double @remainder(double %x, double %y)
  ret double %r
}

; CHECK-LABEL: define {{.*}}double @dfrem(
; CHECK: ret double -9.000000e+00
define double @dfrem() {
  %d = call { double, double } (...) @__enzyme_autodiff(ptr @frem_, double 1.0, double 1.000000e-01)
  %dy = extractvalue { double, double } %d, 1
  ret double %dy
}

; CHECK-LABEL: define {{.*}}double @dfrem_negative(
; CHECK: ret double 9.000000e+00
define double @dfrem_negative() {
  %d = call { double, double } (...) @__enzyme_autodiff(ptr @frem_, double -1.0, double 1.000000e-01)
  %dy = extractvalue { double, double } %d, 1
  ret double %dy
}

; CHECK-LABEL: define {{.*}}double @dfmod(
; CHECK: ret double -9.000000e+00
define double @dfmod() {
  %d = call { double, double } (...) @__enzyme_autodiff(ptr @fmod_, double 1.0, double 1.000000e-01)
  %dy = extractvalue { double, double } %d, 1
  ret double %dy
}

; CHECK-LABEL: define {{.*}}float @dfmodf(
; CHECK: ret float -9.000000e+00
define float @dfmodf() {
  %d = call { float, float } (...) @__enzyme_autodiff_f(ptr @fmodf_, float 1.0, float 0x3FB99999A0000000)
  %dy = extractvalue { float, float } %d, 1
  ret float %dy
}

; CHECK-LABEL: define {{.*}}double @dremainder(
; CHECK: ret double -2.000000e+00
define double @dremainder() {
  %d = call { double, double } (...) @__enzyme_autodiff(ptr @remainder_, double 2.500000e-01, double 1.000000e-01)
  %dy = extractvalue { double, double } %d, 1
  ret double %dy
}

declare double @fmod(double, double)
declare float @fmodf(float, float)
declare double @remainder(double, double)
declare { double, double } @__enzyme_autodiff(...)
declare { float, float } @__enzyme_autodiff_f(...)
