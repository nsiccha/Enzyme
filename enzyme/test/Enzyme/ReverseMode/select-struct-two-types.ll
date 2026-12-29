; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-loose-types -passes="enzyme" -S | %lli - | FileCheck %s; fi

; A whole value with numbers of two types: each field gets its own derivative.
; It used to end the process with a failed assertion.

; CHECK: 5.000 2.000 0.000 0.000
; CHECK: 0.000 0.000 7.000 4.000

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
%two = type { float, double }
@fmt = private constant [22 x i8] c"%.3f %.3f %.3f %.3f \0A\00"
@x = global %two { float 2.0, double 5.0 }
@y = global %two { float 4.0, double 7.0 }
@dx = global %two zeroinitializer
@dy = global %two zeroinitializer

declare i32 @printf(ptr, ...)
declare double @__enzyme_autodiff(...)

define internal %two @choose(ptr noalias %x, ptr noalias %y, i1 %c) noinline {
  %a = load %two, ptr %x, !enzyme_truetype !0
  %b = load %two, ptr %y, !enzyme_truetype !0
  %s = select i1 %c, %two %a, %two %b
  ret %two %s
}

define double @pick(ptr noalias %x, ptr noalias %y, i1 %c) noinline {
  %s = call %two @choose(ptr %x, ptr %y, i1 %c)
  %f = extractvalue %two %s, 0
  %d = extractvalue %two %s, 1
  %e = fpext float %f to double
  %p = fmul double %e, %d
  ret double %p
}

define void @both(i1 %c) {
  store %two zeroinitializer, ptr @dx
  store %two zeroinitializer, ptr @dy
  %r = call double (...) @__enzyme_autodiff(ptr @pick, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_dup", ptr @y, ptr @dy, metadata !"enzyme_const", i1 %c)
  %xf = load float, ptr @dx
  %yf = load float, ptr @dy
  %xd = load double, ptr getelementptr (%two, ptr @dx, i64 0, i32 1)
  %yd = load double, ptr getelementptr (%two, ptr @dy, i64 0, i32 1)
  %xe = fpext float %xf to double
  %ye = fpext float %yf to double
  call i32 (ptr, ...) @printf(ptr @fmt, double %xe, double %xd, double %ye, double %yd)
  ret void
}

define i32 @main() {
  call void @both(i1 true)
  call void @both(i1 false)
  ret i32 0
}

!0 = !{!"Float@float", i64 0, !"Float@double", i64 8}
