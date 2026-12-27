; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s; fi

; A split forward rule that is registered for two shadows at once ("width_2").
; There is one tape for both.

@width = private unnamed_addr constant [8 x i8] c"width_2\00"
@__enzyme_register_splitderivative_mul = global [4 x ptr] [ptr @mul, ptr @mul_aug, ptr @mul_err, ptr @width]

declare ptr @malloc(i64)

define internal double @mul(double %x, double %y) noinline {
entry:
  %r = fmul double %x, %y
  ret double %r
}

define internal { ptr, double, double, double } @mul_aug(double %x, double %y) {
entry:
  %t = call noalias ptr @malloc(i64 16)
  store double %x, ptr %t
  %t1 = getelementptr inbounds double, ptr %t, i64 1
  store double %y, ptr %t1
  %r = fmul double %x, %y
  %a = insertvalue { ptr, double, double, double } undef, ptr %t, 0
  %b = insertvalue { ptr, double, double, double } %a, double %r, 1
  ret { ptr, double, double, double } %b
}

; The C ABI returns three doubles in memory.
define internal void @mul_err(ptr sret({ double, double, double }) %out, double %x, double %dx1, double %dx2, double %y, double %dy1, double %dy2, ptr %t) {
entry:
  %t0 = load double, ptr %t
  %t1p = getelementptr inbounds double, ptr %t, i64 1
  %t1 = load double, ptr %t1p
  %p = fmul double %t0, %t1
  %x1 = fmul double %dx1, %t1
  %y1 = fmul double %dy1, %t0
  %d1 = fadd double %x1, %y1
  %x2 = fmul double %dx2, %t1
  %y2 = fmul double %dy2, %t0
  %d2 = fadd double %x2, %y2
  store double %p, ptr %out
  %out1 = getelementptr inbounds double, ptr %out, i64 1
  store double %d1, ptr %out1
  %out2 = getelementptr inbounds double, ptr %out, i64 2
  store double %d2, ptr %out2
  ret void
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

; CHECK: define {{.*}}{ ptr, double, [2 x double] } @allshadows_mul_aug(double %[[x:.+]], double %[[y:.+]])
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[aug:.+]] = call { ptr, double, double, double } @mul_aug(double %[[x]], double %[[y]])

; CHECK: define {{.*}}{ double, [2 x double] } @allshadows_mul_err(double %[[a:[^, )]+]], [2 x double] %[[da:[^, )]+]], double %[[b:[^, )]+]], [2 x double] %[[db:[^, )]+]], ptr {{.*}}%[[tape:[^, )]+]])
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[out:.+]] = alloca { double, double, double }
; CHECK-NEXT:   %[[x1:.+]] = extractvalue [2 x double] %[[da]], 0
; CHECK-NEXT:   %[[x2:.+]] = extractvalue [2 x double] %[[da]], 1
; CHECK-NEXT:   %[[y1:.+]] = extractvalue [2 x double] %[[db]], 0
; CHECK-NEXT:   %[[y2:.+]] = extractvalue [2 x double] %[[db]], 1
; CHECK-NEXT:   call void @mul_err(ptr sret({ double, double, double }) %[[out]], double %[[a]], double %[[x1]], double %[[x2]], double %[[b]], double %[[y1]], double %[[y2]], ptr %[[tape]])
; CHECK-NEXT:   %[[res:.+]] = load { double, [2 x double] }, ptr %[[out]]
; CHECK-NEXT:   ret { double, [2 x double] } %[[res]]

; CHECK: define internal {{.*}}@augmented_f(
; CHECK: call { ptr, double, [2 x double] } @allshadows_mul_aug(double %x, double %x)

; CHECK: define internal [2 x double] @fwddiffe2f(
; CHECK: %[[tape:.+]] = extractvalue { ptr, double } %{{.+}}, 0
; CHECK: call { double, [2 x double] } @allshadows_mul_err(double %x, [2 x double] %"x'", double %x, [2 x double] %"x'", ptr %[[tape]])
