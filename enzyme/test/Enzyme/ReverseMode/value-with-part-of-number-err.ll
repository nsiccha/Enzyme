; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S 2>&1 | FileCheck %s; fi

; The vector holds a half and a float. The float is put together from its two
; halves, so each adjoint is only a part of its derivative. These cannot be
; added. The sum of their bits as those of halves was a wrong derivative.

; CHECK: error: {{.*}}Cannot add to a part of a number, or to a part of a vector with numbers of several types:   %l = extractelement <4 x half> %v, i64 2

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare double @__enzyme_autodiff(...)

define double @f(ptr noalias %x) {
  %v = load <4 x half>, ptr %x, align 8, !enzyme_type !0
  %l = extractelement <4 x half> %v, i64 2
  %h = extractelement <4 x half> %v, i64 3
  %a = insertelement <2 x half> poison, half %l, i64 0
  %b = insertelement <2 x half> %a, half %h, i64 1
  %c = bitcast <2 x half> %b to float
  %d = fpext float %c to double
  %p = fmul double %d, %d
  ret double %p
}

define double @caller(ptr %x, ptr %dx) {
  %r = call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

!0 = !{!"Unknown", i32 0, !1, i32 2, !2, i32 3, !2, i32 4, !3}
!1 = !{!"Float@half"}
!2 = !{!"Integer"}
!3 = !{!"Float@float"}
