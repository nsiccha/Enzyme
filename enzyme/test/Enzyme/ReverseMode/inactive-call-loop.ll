; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; Two inactive calls that allocate use each other's result in a loop. Whether the
; reverse of one is needed depends on the other, which must not be asked without
; end.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare noalias ptr @malloc(i64)

define internal ptr @step(ptr nocapture readonly %p) {
entry:
  %q = call ptr @malloc(i64 8)
  %v = load double, ptr %p, align 8
  %m = fmul double %v, 2.000000e+00
  store double %m, ptr %q, align 8
  ret ptr %q
}

define internal ptr @back(ptr nocapture readonly %p) {
entry:
  %q = call ptr @malloc(i64 8)
  %v = load double, ptr %p, align 8
  %m = fmul double %v, 5.000000e-01
  store double %m, ptr %q, align 8
  ret ptr %q
}

define double @marked(ptr %x) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %j, %loop ]
  %p = phi ptr [ %x, %entry ], [ %b, %loop ]
  %a = call ptr @step(ptr %p) "enzyme_inactive_inst"
  %b = call ptr @back(ptr %a) "enzyme_inactive_inst"
  %j = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %j, 3
  br i1 %c, label %exit, label %loop

exit:
  %u = load double, ptr %x, align 8
  %r = fmul double %u, %u
  ret double %r
}

define double @inactive(ptr %x) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %j, %loop ]
  %p = phi ptr [ %x, %entry ], [ %b, %loop ]
  %q = phi ptr [ %x, %entry ], [ %a, %loop ]
  %a = call ptr @step(ptr %p) "enzyme_inactive"
  %b = call ptr @back(ptr %q) "enzyme_inactive"
  %j = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %j, 3
  br i1 %c, label %exit, label %loop

exit:
  %u = load double, ptr %x, align 8
  %r = fmul double %u, %u
  ret double %r
}

declare double @__enzyme_autodiff(...)

define void @test(ptr %x, ptr %dx) {
entry:
  %a = call double (...) @__enzyme_autodiff(ptr @marked, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %b = call double (...) @__enzyme_autodiff(ptr @inactive, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK: define internal void @diffemarked(
; CHECK: ret void
; CHECK: define internal void @diffeinactive(
; CHECK: ret void
