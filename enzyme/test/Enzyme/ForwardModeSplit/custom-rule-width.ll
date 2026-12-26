; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s; fi

; A split forward rule for one shadow, used for two (enzyme_width): each call
; of its derivative gets the tape that the augmented pass returned for the same
; shadow.

@__enzyme_register_splitderivative_mul = global [3 x ptr] [ptr @mul, ptr @mul_aug, ptr @mul_err]

declare ptr @malloc(i64)

define internal double @mul(double %x, double %y) noinline {
entry:
  %r = fmul double %x, %y
  ret double %r
}

define internal { ptr, double, double } @mul_aug(double %x, double %y) {
entry:
  %t = call noalias ptr @malloc(i64 16)
  store double %x, ptr %t
  %t1 = getelementptr inbounds double, ptr %t, i64 1
  store double %y, ptr %t1
  %r = fmul double %x, %y
  %a = insertvalue { ptr, double, double } undef, ptr %t, 0
  %b = insertvalue { ptr, double, double } %a, double %r, 1
  ret { ptr, double, double } %b
}

define internal { double, double } @mul_err(double %x, double %dx, double %y, double %dy, ptr %t) {
entry:
  %t0 = load double, ptr %t
  %t1p = getelementptr inbounds double, ptr %t, i64 1
  %t1 = load double, ptr %t1p
  %p = fmul double %t0, %t1
  %d0 = fmul double %dx, %t1
  %d1 = fmul double %dy, %t0
  %d = fadd double %d0, %d1
  %a = insertvalue { double, double } undef, double %p, 0
  %b = insertvalue { double, double } %a, double %d, 1
  ret { double, double } %b
}

define double @f(double %x) {
entry:
  %m = call double @mul(double %x, double %x)
  %r = fmul double %m, %m
  ret double %r
}

define [2 x double] @caller(double %x, double %dx, double %dx2) {
entry:
  %c = call [2 x double] (ptr, ...) @__enzyme_fwdsplit(ptr @f, metadata !"enzyme_width", i64 2, double %x, double %dx, double %dx2, ptr null)
  ret [2 x double] %c
}

declare [2 x double] @__enzyme_fwdsplit(ptr, ...)

; CHECK: define internal { [2 x ptr], double, [2 x double] } @batchaugment_mul(double %0, double %1)

; CHECK: define internal { double, [2 x double] } @batchderivative_mul(double %0, [2 x double] %1, double %2, [2 x double] %3, [2 x ptr] %4)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[x0:.+]] = extractvalue [2 x double] %1, 0
; CHECK-NEXT:   %[[y0:.+]] = extractvalue [2 x double] %3, 0
; CHECK-NEXT:   %[[t0:.+]] = extractvalue [2 x ptr] %4, 0
; CHECK-NEXT:   call { double, double } @mul_err(double %0, double %[[x0]], double %2, double %[[y0]], ptr{{.*}} %[[t0]])
; CHECK:        %[[x1:.+]] = extractvalue [2 x double] %1, 1
; CHECK-NEXT:   %[[y1:.+]] = extractvalue [2 x double] %3, 1
; CHECK-NEXT:   %[[t1:.+]] = extractvalue [2 x ptr] %4, 1
; CHECK-NEXT:   call { double, double } @mul_err(double %0, double %[[x1]], double %2, double %[[y1]], ptr{{.*}} %[[t1]])
