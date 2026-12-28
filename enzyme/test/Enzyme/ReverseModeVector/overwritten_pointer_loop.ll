; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; Each iteration of the loop %L reads the pointer %tb from a slot, overwrites
; the slot, and hands the pointer to the next iteration. The reverse pass must
; keep the shadow of %tb from the forward pass, with two shadows as with one:
; the slot of the shadow then holds another pointer. The load is in a block of
; its own, so its shadow exists before the shadow of %ta is made. The result is
; nine times the first number.

; CHECK: 9.000 0.000 0.000 0.000 0.000 9.000 0.000 0.000 0.000 0.000

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@fmt = private constant [6 x i8] c"%.3f \00"
@d = global [5 x double] [double 1.5, double 2.5, double 0.0, double 0.0, double 0.0]
@dd = global [10 x double] zeroinitializer
@slots = global [2 x ptr] [ptr @d, ptr getelementptr (double, ptr @d, i64 1)]
@dslots1 = global [2 x ptr] [ptr @dd, ptr getelementptr (double, ptr @dd, i64 1)]
@dslots2 = global [2 x ptr] [ptr getelementptr (double, ptr @dd, i64 5), ptr getelementptr (double, ptr @dd, i64 6)]

declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

define double @f(ptr noalias %slots, ptr noalias %new, i64 %n) noinline {
entry:
  %a = load ptr, ptr %slots
  %b = getelementptr inbounds ptr, ptr %slots, i64 1
  br label %L

L:
  %i = phi i64 [ 0, %entry ], [ %i1, %M ]
  %ta = phi ptr [ %a, %entry ], [ %tb, %M ]
  %tb = load ptr, ptr %b
  br label %M

M:
  store ptr %tb, ptr %slots
  %x = load double, ptr %ta
  %y = fmul double %x, 3.0
  %p = getelementptr inbounds double, ptr %new, i64 %i
  store double %y, ptr %p
  store ptr %p, ptr %b
  %i1 = add nuw nsw i64 %i, 1
  %e = icmp eq i64 %i1, %n
  br i1 %e, label %exit, label %L

exit:
  %r = load double, ptr %p
  ret double %r
}

define i32 @main() {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @slots, ptr @dslots1, ptr @dslots2, metadata !"enzyme_dup", ptr getelementptr (double, ptr @d, i64 2), ptr getelementptr (double, ptr @dd, i64 2), ptr getelementptr (double, ptr @dd, i64 7), metadata !"enzyme_const", i64 3)
  br label %p

p:
  %i = phi i64 [ 0, %0 ], [ %i1, %p ]
  %q = getelementptr double, ptr @dd, i64 %i
  %v = load double, ptr %q
  call i32 (ptr, ...) @printf(ptr @fmt, double %v)
  %i1 = add i64 %i, 1
  %e = icmp eq i64 %i1, 10
  br i1 %e, label %x, label %p

x:
  ret i32 0
}
