; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-julia-addr-load -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; Julia's jtbaa_const describes an immutable value during the callee. The
; caller constructs successive values in the same slot. A callee's tag must
; not exempt the caller's later stores from the overwritten-argument check.
; The tag's optional immutable bit is already cleared here, as when a Julia
; function is prepared for inlining; its access type is still jtbaa_const.
;
; body(x, n) = x^2 * n * (n + 1) / 2. At x = 2 and n = 3 its derivative is 24.
; CHECK: 24.000000 0.000000

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [7 x i8] c"%f %f\0A\00"

define internal double @read_value(ptr nocapture readonly %p, double %x) noinline {
entry:
  %v = load double, ptr %p, align 8, !tbaa !3
  %r = fmul double %v, %x
  ret double %r
}

define double @body(double %x, i64 %n) {
entry:
  %slot = alloca double, align 8
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %exit, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %value = phi double [ %x, %entry ], [ %value.next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %sum.next, %loop ]
  store double %value, ptr %slot, align 8, !tbaa !5
  %r = call double @read_value(ptr %slot, double %x)
  %sum.next = fadd double %sum, %r
  %value.next = fadd double %value, %x
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  %result = phi double [ 0.0, %entry ], [ %sum.next, %loop ]
  ret double %result
}

declare double @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr, ...)

define i32 @main() {
entry:
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @body, double 2.0, metadata !"enzyme_const", i64 3)
  %z = call double (ptr, ...) @__enzyme_autodiff(ptr @body, double 2.0, metadata !"enzyme_const", i64 0)
  %p = call i32 (ptr, ...) @printf(ptr @.str, double %d, double %z)
  ret i32 0
}

!0 = !{!"jtbaa"}
!1 = !{!"jtbaa_value", !0, i64 0}
!2 = !{!"jtbaa_const", !0, i64 0}
!3 = !{!2, !2, i64 0, i64 0}
!4 = !{!"jtbaa_stack", !1, i64 0}
!5 = !{!4, !4, i64 0}
