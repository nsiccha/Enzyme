; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S 2>&1 | FileCheck %s; fi

; An integer that holds numbers of two types, half and float, has no single type
; for its derivative. This is an error. It used to be a failed assertion, or,
; without assertions, a sum of the bits of the float as those of two halves.

; CHECK: error: {{.*}}Cannot deduce adding type (cast) of{{.*}}trunc i64 %s to i16

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare double @__enzyme_autodiff(...)

define double @pick(ptr noalias %x, ptr noalias %y, i1 %c) {
  %a = load i64, ptr %x, !enzyme_type !0
  %b = load i64, ptr %y, !enzyme_type !0
  %s = select i1 %c, i64 %a, i64 %b
  %u = lshr i64 %s, 32
  %t = trunc i64 %u to i32
  %f = bitcast i32 %t to float
  %h = trunc i64 %s to i16
  %g = bitcast i16 %h to half
  %e = fpext float %f to double
  %d = fpext half %g to double
  %p = fmul double %e, %d
  ret double %p
}

define double @caller(ptr %x, ptr %dx, ptr %y, ptr %dy, i1 %c) {
  %r = call double (...) @__enzyme_autodiff(ptr @pick, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i1 %c)
  ret double %r
}

!0 = !{!"Unknown", i32 0, !1, i32 2, !2, i32 3, !2, i32 4, !3}
!1 = !{!"Float@half"}
!2 = !{!"Integer"}
!3 = !{!"Float@float"}
