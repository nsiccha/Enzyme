; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; A pointer that the loop %L carries is used after both %L and the loop %P
; around it. The reverse pass finds it again from the last indices of all three
; loops: in the last iteration of %P the count %k is 1, and the last but one
; iteration of %L ran %I twice. That leads to the second number.

; CHECK: 0.000 4.000 0.000 0.000 0.000

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@fmt = private constant [6 x i8] c"%.3f \00"
@d = global [5 x double] [double 1.0, double 2.0, double 3.0, double 4.0, double 5.0]
@dd = global [5 x double] zeroinitializer
@xs = global [5 x ptr] [ptr @d, ptr getelementptr (double, ptr @d, i64 1), ptr getelementptr (double, ptr @d, i64 2), ptr getelementptr (double, ptr @d, i64 3), ptr getelementptr (double, ptr @d, i64 4)]
@dxs = global [5 x ptr] [ptr @dd, ptr getelementptr (double, ptr @dd, i64 1), ptr getelementptr (double, ptr @dd, i64 2), ptr getelementptr (double, ptr @dd, i64 3), ptr getelementptr (double, ptr @dd, i64 4)]
@n = global [3 x i64] [i64 2, i64 3, i64 1]

declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

define double @f(ptr noalias %xs, ptr noalias %n, i64 %m, i64 %q, i1 %c) noinline {
entry:
  br i1 %c, label %P, label %none

P:
  %p = phi i64 [ 0, %entry ], [ %p1, %Pend ]
  %np = getelementptr inbounds i64, ptr %n, i64 %p
  %k = load i64, ptr %np
  store i64 1, ptr %np ; so %k must be cached
  %v0 = load ptr, ptr %xs
  br label %L

L:
  %i = phi i64 [ 0, %P ], [ %i1, %latch ]
  %v = phi ptr [ %v0, %P ], [ %w, %latch ]
  %last = add i64 %k, %i
  br label %I

I:
  %j = phi i64 [ 0, %L ], [ %j1, %I ]
  %j1 = add nuw nsw i64 %j, 1
  %d = icmp eq i64 %j1, %last
  br i1 %d, label %latch, label %I

latch:
  %wp = getelementptr inbounds ptr, ptr %xs, i64 %j
  %w = load ptr, ptr %wp
  %i1 = add nuw nsw i64 %i, 1
  %e = icmp eq i64 %i1, %m
  br i1 %e, label %Pend, label %L

Pend:
  %p1 = add nuw nsw i64 %p, 1
  %g = icmp eq i64 %p1, %q
  br i1 %g, label %exit, label %P

exit:
  %x = load double, ptr %v ; without a phi for the loops
  %s = fmul double %x, %x
  ret double %s

none:
  ret double 0.0
}

define i32 @main() {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr @xs, ptr @dxs, metadata !"enzyme_const", ptr @n, metadata !"enzyme_const", i64 3, metadata !"enzyme_const", i64 3, metadata !"enzyme_const", i1 true)
  br label %p

p:
  %i = phi i64 [ 0, %0 ], [ %i1, %p ]
  %q = getelementptr double, ptr @dd, i64 %i
  %v = load double, ptr %q
  call i32 (ptr, ...) @printf(ptr @fmt, double %v)
  %i1 = add i64 %i, 1
  %e = icmp eq i64 %i1, 5
  br i1 %e, label %x, label %p

x:
  ret i32 0
}
