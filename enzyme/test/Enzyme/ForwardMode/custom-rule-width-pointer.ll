; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,verify" -S | %lli - | FileCheck %s; fi

; A function with a custom rule that is called through a pointer, with two
; shadows (enzyme_width). Enzyme calls the rule once per shadow, as in a direct
; call.

@__enzyme_register_derivative_square = global [2 x ptr] [ptr @square, ptr @square_fwd]

@fmt = private unnamed_addr constant [13 x i8] c"%g | %g | %g\00"

define internal void @square(ptr noalias %x, ptr noalias %y) noinline {
  %a = load double, ptr %x
  %r = fmul double %a, %a
  store double %r, ptr %y
  ret void
}

; Twice the derivative, to tell it from the one that Enzyme makes.
define internal void @square_fwd(ptr noalias %x, ptr noalias %dx, ptr noalias %y, ptr noalias %dy) noinline {
  %a = load double, ptr %x
  %r = fmul double %a, %a
  store double %r, ptr %y
  %d = load double, ptr %dx
  %m = fmul double %a, %d
  %t = fmul double %m, 4.000000e+00
  store double %t, ptr %dy
  ret void
}

define internal void @f(ptr noalias %x, ptr noalias %slot, ptr noalias %y) noinline {
  store ptr @square, ptr %slot, !tbaa !0
  %f = load volatile ptr, ptr %slot, !tbaa !0
  call void %f(ptr %x, ptr %y)
  ret void
}

declare void @__enzyme_fwddiff(...)
declare i32 @printf(ptr, ...)

define i32 @main() {
  %x = alloca double
  %x1 = alloca double
  %x2 = alloca double
  %slot = alloca ptr
  %slot1 = alloca ptr
  %slot2 = alloca ptr
  %y = alloca double
  %y1 = alloca double
  %y2 = alloca double
  store double 5.0, ptr %x
  store double 1.0, ptr %x1
  store double 3.0, ptr %x2
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_width", i32 2, metadata !"enzyme_dup", ptr %x, ptr %x1, ptr %x2, metadata !"enzyme_dup", ptr %slot, ptr %slot1, ptr %slot2, metadata !"enzyme_dup", ptr %y, ptr %y1, ptr %y2)
  %r = load double, ptr %y
  %r1 = load double, ptr %y1
  %r2 = load double, ptr %y2
  %p = call i32 (ptr, ...) @printf(ptr @fmt, double %r, double %r1, double %r2)
  ret i32 0
}

!0 = !{!1, !1, i64 0}
!1 = !{!"any pointer", !2, i64 0}
!2 = !{!"tbaa root"}

; CHECK: 25 | 20 | 60
