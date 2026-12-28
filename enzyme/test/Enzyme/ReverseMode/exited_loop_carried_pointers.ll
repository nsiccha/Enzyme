; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; Both the loop %L and the loop %I inside it carry a pointer, and the one of %L is
; used after the loop. The reverse pass finds it again from the first iteration of
; %L, in which %I ran four times, and not twice as in the last one.

; CHECK: 0.000 0.000 0.000 8.000 0.000

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@fmt = private constant [6 x i8] c"%.3f \00"
@d = global [5 x double] [double 1.0, double 2.0, double 3.0, double 4.0, double 5.0]
@dd = global [5 x double] zeroinitializer
@xs = global [5 x ptr] [ptr @d, ptr getelementptr (double, ptr @d, i64 1), ptr getelementptr (double, ptr @d, i64 2), ptr getelementptr (double, ptr @d, i64 3), ptr getelementptr (double, ptr @d, i64 4)]
@dxs = global [5 x ptr] [ptr @dd, ptr getelementptr (double, ptr @dd, i64 1), ptr getelementptr (double, ptr @dd, i64 2), ptr getelementptr (double, ptr @dd, i64 3), ptr getelementptr (double, ptr @dd, i64 4)]
@n = global [2 x i64] [i64 4, i64 2]

declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

define double @f(ptr noalias %xs, ptr noalias %n, i64 %m, i1 %c) noinline {
entry:
  br i1 %c, label %pre, label %none

pre:
  %v0 = load ptr, ptr %xs
  br label %L

L:
  %i = phi i64 [ 0, %pre ], [ %i1, %latch ]
  %v = phi ptr [ %v0, %pre ], [ %g, %latch ]
  %np = getelementptr inbounds i64, ptr %n, i64 %i
  %k = load i64, ptr %np
  store i64 1, ptr %np ; so %k must be cached
  br label %I

I:
  %j = phi i64 [ 0, %L ], [ %j1, %I ]
  %u = phi ptr [ %v0, %L ], [ %w, %I ]
  %wp = getelementptr inbounds ptr, ptr %xs, i64 %j
  %w = load ptr, ptr %wp
  %j1 = add nuw nsw i64 %j, 1
  %d = icmp eq i64 %j1, %k
  br i1 %d, label %latch, label %I

latch:
  %g = getelementptr inbounds double, ptr %u, i64 1
  %i1 = add nuw nsw i64 %i, 1
  %e = icmp eq i64 %i1, %m
  br i1 %e, label %exit, label %L

exit:
  %x = load double, ptr %v
  %s = fmul double %x, %x
  ret double %s

none:
  ret double 0.0
}

define i32 @main() {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr @xs, ptr @dxs, metadata !"enzyme_const", ptr @n, metadata !"enzyme_const", i64 2, metadata !"enzyme_const", i1 true)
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
