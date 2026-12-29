; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(instcombine)" -S | FileCheck %s --check-prefix=KEPT; fi

; The inner loop %I reads the pointer %p, which only the outer loop %O changes.
; The reverse pass needs its shadow once for each round of %O. With two shadows
; as with one, the forward pass must not keep it for each round of %I, too. The
; numbers that the function squares need a place for each round of both loops.

; CHECK: 4.000 8.000 12.000 16.000 10.000 12.000 14.000 16.000 8.000 16.000 24.000 32.000 20.000 24.000 28.000 32.000

; KEPT: define internal void @diffe2f(
; KEPT: %[[BOTH:.+]] = mul nuw nsw i64 {{%m, %n|%n, %m}}
; KEPT: %mallocsize{{.*}} = shl nuw nsw i64 %[[BOTH]], 3
; KEPT: %mallocsize{{.*}} = shl nuw nsw i64 %n, 3
; KEPT: %mallocsize{{.*}} = shl nuw nsw i64 %n, 3
; KEPT: @malloc(
; KEPT-NOT: @malloc(
; KEPT: ret void

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@fmt = private constant [6 x i8] c"%.3f \00"
@a = global [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0]
@b = global [4 x double] [double 5.0, double 6.0, double 7.0, double 8.0]
@s = global [2 x ptr] [ptr @a, ptr @b]
@o = global double 0.0
@da0 = global [4 x double] zeroinitializer
@db0 = global [4 x double] zeroinitializer
@ds0 = global [2 x ptr] [ptr @da0, ptr @db0]
@do0 = global double 1.0
@da1 = global [4 x double] zeroinitializer
@db1 = global [4 x double] zeroinitializer
@ds1 = global [2 x ptr] [ptr @da1, ptr @db1]
@do1 = global double 2.0
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)
define void @f(ptr noalias %s, i64 %n, i64 %m, ptr noalias %out) noinline {
entry:
  %s1 = getelementptr inbounds ptr, ptr %s, i64 1
  br label %O
O:
  %i = phi i64 [ 0, %entry ], [ %i1, %OE ]
  %oacc = phi double [ 0.0, %entry ], [ %acc1, %OE ]
  br label %I
I:
  %j = phi i64 [ 0, %O ], [ %j1, %U ]
  %acc = phi double [ %oacc, %O ], [ %acc1, %U ]
  %p = load ptr, ptr %s
  br label %U
U:
  %g = getelementptr inbounds double, ptr %p, i64 %j
  %x = load double, ptr %g
  %x2 = fmul double %x, %x
  %acc1 = fadd double %acc, %x2
  %j1 = add nuw nsw i64 %j, 1
  %je = icmp eq i64 %j1, %m
  br i1 %je, label %OE, label %I
OE:
  %p2 = load ptr, ptr %s
  %q = load ptr, ptr %s1
  store ptr %q, ptr %s
  store ptr %p2, ptr %s1
  %i1 = add nuw nsw i64 %i, 1
  %ie = icmp eq i64 %i1, %n
  br i1 %ie, label %exit, label %O
exit:
  store double %acc1, ptr %out
  ret void
}
define i32 @main() {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @s, ptr @ds0, ptr @ds1, metadata !"enzyme_const", i64 3, metadata !"enzyme_const", i64 4, metadata !"enzyme_dup", ptr @o, ptr @do0, ptr @do1)
  %v0a0 = load double, ptr getelementptr (double, ptr @da0, i64 0)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0a0)
  %v0a1 = load double, ptr getelementptr (double, ptr @da0, i64 1)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0a1)
  %v0a2 = load double, ptr getelementptr (double, ptr @da0, i64 2)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0a2)
  %v0a3 = load double, ptr getelementptr (double, ptr @da0, i64 3)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0a3)
  %v0b0 = load double, ptr getelementptr (double, ptr @db0, i64 0)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0b0)
  %v0b1 = load double, ptr getelementptr (double, ptr @db0, i64 1)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0b1)
  %v0b2 = load double, ptr getelementptr (double, ptr @db0, i64 2)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0b2)
  %v0b3 = load double, ptr getelementptr (double, ptr @db0, i64 3)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0b3)
  %v1a0 = load double, ptr getelementptr (double, ptr @da1, i64 0)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v1a0)
  %v1a1 = load double, ptr getelementptr (double, ptr @da1, i64 1)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v1a1)
  %v1a2 = load double, ptr getelementptr (double, ptr @da1, i64 2)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v1a2)
  %v1a3 = load double, ptr getelementptr (double, ptr @da1, i64 3)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v1a3)
  %v1b0 = load double, ptr getelementptr (double, ptr @db1, i64 0)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v1b0)
  %v1b1 = load double, ptr getelementptr (double, ptr @db1, i64 1)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v1b1)
  %v1b2 = load double, ptr getelementptr (double, ptr @db1, i64 2)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v1b2)
  %v1b3 = load double, ptr getelementptr (double, ptr @db1, i64 3)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v1b3)
  ret i32 0
}
