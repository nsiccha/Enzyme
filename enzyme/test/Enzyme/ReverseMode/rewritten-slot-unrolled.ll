; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; Julia 1.12 passes the inline references of an immutable struct to a call
; through a slot of pointers that it fills right before the call. Once LLVM
; unrolls a loop around the call, the slot is refilled after the first call by
; another store of the same value into the same field, which cannot change
; what the first call read: the reader keeps no cache of its inputs. When the
; refill stores another pointer (@g), the first call's reader caches what it
; read.

declare void @__enzyme_autodiff(...)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1)

define internal double @sqdist_same(ptr nocapture readonly %ref, double %m) {
entry:
  %arr = load ptr, ptr %ref
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret double %acc.next
}

define internal double @sqdist_other(ptr nocapture readonly %ref, double %m) {
entry:
  %arr = load ptr, ptr %ref
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret double %acc.next
}

; Two fields, both refilled with what they held before each call.
define double @f(ptr %arr, ptr %b, double %m) {
entry:
  %slot = alloca [2 x ptr], align 8
  %field1 = getelementptr inbounds i8, ptr %slot, i64 8
  call void @llvm.memset.p0.i64(ptr %slot, i8 0, i64 16, i1 false)
  store ptr %arr, ptr %slot
  store ptr %b, ptr %field1
  %r1 = call double @sqdist_same(ptr nocapture readonly %slot, double %m)
  store ptr %arr, ptr %slot
  store ptr %b, ptr %field1
  %r2 = call double @sqdist_same(ptr nocapture readonly %slot, double %m)
  %s = fadd double %r1, %r2
  ret double %s
}

; The refill stores another array into the field the reader reads.
define double @g(ptr %arr, ptr %b, double %m) {
entry:
  %slot = alloca [2 x ptr], align 8
  %field1 = getelementptr inbounds i8, ptr %slot, i64 8
  call void @llvm.memset.p0.i64(ptr %slot, i8 0, i64 16, i1 false)
  store ptr %arr, ptr %slot
  store ptr %b, ptr %field1
  %r1 = call double @sqdist_other(ptr nocapture readonly %slot, double %m)
  store ptr %b, ptr %slot
  store ptr %b, ptr %field1
  %r2 = call double @sqdist_other(ptr nocapture readonly %slot, double %m)
  %s = fadd double %r1, %r2
  ret double %s
}

define void @test(ptr %arr, ptr %b, double %m) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %arr, metadata !"enzyme_const", ptr %b, double %m)
  call void (...) @__enzyme_autodiff(ptr @g, metadata !"enzyme_const", ptr %arr, metadata !"enzyme_const", ptr %b, double %m)
  ret void
}

; @f's first call keeps nothing on a tape: its augmented call returns void and
; its reverse pass rereads the pointer the slot holds.
; CHECK-LABEL: define internal { double } @diffef(
; CHECK:   call void @augmented_sqdist_same(ptr nocapture readonly %slot, double %m)
; CHECK:   call { double } @diffesqdist_same(ptr nocapture readonly %slot, double %m, double %differeturn)
; CHECK:   call { double } @diffesqdist_same.{{[0-9]+}}(ptr nocapture readonly %slot, double %m, double %differeturn)
; CHECK: define internal void @augmented_sqdist_same(ptr nocapture readonly %ref, double %m)

; @g's first call keeps the pointer it read on a tape.
; CHECK-LABEL: define internal { double } @diffeg(
; CHECK:   %r1_augmented = call ptr @augmented_sqdist_other(ptr nocapture readonly %slot, double %m)
; CHECK:   call { double } @diffesqdist_other.{{[0-9]+}}(ptr nocapture readonly %slot, double %m, double %differeturn, ptr %r1_augmented)
; CHECK: define internal ptr @augmented_sqdist_other(ptr nocapture readonly %ref, double %m)
