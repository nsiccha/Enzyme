; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s --check-prefix=LOOP; fi

; The reverse pass runs the loop that fills a buffer again, also for the shadow
; of the buffer. Each pointer or integer goes to the element of the new loop's
; round. All went to one element, the one of the reverse pass' own counter, and
; the shadow pointers in the others were not set: a wrong result or a crash.

; CHECK: pointers: 4 6 8 0
; CHECK-NEXT: integers: 14 0 0 0

; LOOP-LABEL: define internal void @diffepointers(
; LOOP: remat_round_fill:
; LOOP-NEXT: [[I:%.+]] = phi i64
; LOOP: [[TO:%.+]] = getelementptr inbounds [4 x ptr], ptr %"buffer'ipa", i64 0, i64 [[I]]
; LOOP: store ptr %{{.+}}, ptr [[TO]], align 8
; LOOP-LABEL: define internal void @diffeintegers(
; LOOP: remat_round_fill:
; LOOP-NEXT: [[J:%.+]] = phi i64
; LOOP: [[AT:%.+]] = getelementptr inbounds [4 x { i64, double }], ptr %"buffer'ipa", i64 0, i64 [[J]]
; LOOP: store i64 [[J]], ptr [[AT]], align 8

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@rounds = internal global i64 3
@pointers.text = private constant [23 x i8] c"pointers: %g %g %g %g\0A\00"
@integers.text = private constant [23 x i8] c"integers: %g %g %g %g\0A\00"

declare i32 @printf(ptr, ...)
declare void @llvm.lifetime.start.p0(i64, ptr nocapture)
declare void @llvm.lifetime.end.p0(i64, ptr nocapture)
declare void @__enzyme_autodiff(...)

define internal double @pointers(ptr noalias %x) noinline {
entry:
  %buffer = alloca [4 x ptr], align 16
  %n = load i64, ptr @rounds, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %use ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %use ]
  call void @llvm.lifetime.start.p0(i64 32, ptr %buffer)
  br label %fill

fill:
  %q = phi i64 [ 0, %round ], [ %q.next, %fill ]
  %to = getelementptr inbounds [4 x ptr], ptr %buffer, i64 0, i64 %q
  %from = getelementptr inbounds double, ptr %x, i64 %q
  store ptr %from, ptr %to, align 8
  %q.next = add nuw nsw i64 %q, 1
  %filled = icmp eq i64 %q.next, 4
  br i1 %filled, label %use, label %fill

use:
  %k = and i64 %t, 3
  %slot = getelementptr inbounds [4 x ptr], ptr %buffer, i64 0, i64 %k
  %p = load ptr, ptr %slot, align 8
  %v = load double, ptr %p, align 8
  %vv = fmul double %v, %v
  %r.next = fadd double %r, %vv
  call void @llvm.lifetime.end.p0(i64 32, ptr %buffer)
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  ret double %r.next
}

define internal double @integers(ptr noalias %x) noinline {
entry:
  %buffer = alloca [4 x { i64, double }], align 16
  %n = load i64, ptr @rounds, align 8
  %a = load double, ptr %x, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %use ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %use ]
  call void @llvm.lifetime.start.p0(i64 64, ptr %buffer)
  br label %fill

fill:
  %q = phi i64 [ 0, %round ], [ %q.next, %fill ]
  %to = getelementptr inbounds [4 x { i64, double }], ptr %buffer, i64 0, i64 %q
  store i64 %q, ptr %to, align 8
  %number = getelementptr inbounds [4 x { i64, double }], ptr %buffer, i64 0, i64 %q, i32 1
  store double %a, ptr %number, align 8
  %q.next = add nuw nsw i64 %q, 1
  %filled = icmp eq i64 %q.next, 4
  br i1 %filled, label %use, label %fill

use:
  %k = add nuw nsw i64 %t, 1
  %slot = getelementptr inbounds [4 x { i64, double }], ptr %buffer, i64 0, i64 %k
  %i = load i64, ptr %slot, align 8
  %slot.number = getelementptr inbounds [4 x { i64, double }], ptr %buffer, i64 0, i64 %k, i32 1
  %v = load double, ptr %slot.number, align 8
  %c = sitofp i64 %i to double
  %cc = fmul double %c, %c
  %w = fmul double %v, %cc
  %r.next = fadd double %r, %w
  call void @llvm.lifetime.end.p0(i64 64, ptr %buffer)
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  ret double %r.next
}

define i32 @main() {
  %x = alloca [4 x double], align 16
  %dx = alloca [4 x double], align 16
  %p0 = getelementptr inbounds double, ptr %dx, i64 0
  %p1 = getelementptr inbounds double, ptr %dx, i64 1
  %p2 = getelementptr inbounds double, ptr %dx, i64 2
  %p3 = getelementptr inbounds double, ptr %dx, i64 3
  store [4 x double] [double 2.0, double 3.0, double 4.0, double 5.0], ptr %x, align 16
  store [4 x double] zeroinitializer, ptr %dx, align 16
  call void (...) @__enzyme_autodiff(ptr @pointers, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %pointers.0 = load double, ptr %p0, align 8
  %pointers.1 = load double, ptr %p1, align 8
  %pointers.2 = load double, ptr %p2, align 8
  %pointers.3 = load double, ptr %p3, align 8
  call i32 (ptr, ...) @printf(ptr @pointers.text, double %pointers.0, double %pointers.1, double %pointers.2, double %pointers.3)
  store [4 x double] zeroinitializer, ptr %dx, align 16
  call void (...) @__enzyme_autodiff(ptr @integers, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %integers.0 = load double, ptr %p0, align 8
  %integers.1 = load double, ptr %p1, align 8
  %integers.2 = load double, ptr %p2, align 8
  %integers.3 = load double, ptr %p3, align 8
  call i32 (ptr, ...) @printf(ptr @integers.text, double %integers.0, double %integers.1, double %integers.2, double %integers.3)
  ret i32 0
}
