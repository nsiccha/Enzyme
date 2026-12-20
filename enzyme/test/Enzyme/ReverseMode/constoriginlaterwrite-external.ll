; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-external-derivative-attributes -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; A separately compiled derivative (external-derivative.ll) takes every
; constant argument of its function as a root of constant origin, as the
; derivative autodiff calls does. The first call passes @distance a pointer
; into the checked input, so its provider's derivative serves it. The second
; passes the inactive %header, which points to storage that the memset writes
; through a differentiable pointer after the call. Enzyme differentiates
; @distance itself for that call and keeps the value it read.

declare noalias nonnull ptr @malloc(i64)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare double @__enzyme_autodiff(...)

define internal double @distance(ptr nocapture readonly %a, double %m) #0 {
  %p = load ptr, ptr %a
  %x = load double, ptr %p
  %d = fsub double %x, %m
  %sq = fmul double %d, %d
  ret double %sq
}

define double @loss(ptr nocapture readonly %arg, double %m) {
entry:
  %n = load i64, ptr %arg
  %argq = getelementptr i8, ptr %arg, i64 8
  %r0 = call double @distance(ptr %argq, double %m)
  %skip = icmp eq i64 %n, 0
  br i1 %skip, label %merge, label %alloc

alloc:
  %buf = call noalias ptr @malloc(i64 16)
  %bufslot = getelementptr i8, ptr %buf, i64 8
  %dst = call noalias ptr @malloc(i64 %n)
  store ptr %dst, ptr %bufslot
  br label %merge

merge:
  %owner = phi ptr [ %buf, %alloc ], [ null, %entry ]
  br i1 %skip, label %ret, label %work

work:
  %pp = getelementptr i8, ptr %owner, i64 8
  %p = load ptr, ptr %pp
  %header = call noalias ptr @malloc(i64 16)
  store ptr %p, ptr %header
  %slot = getelementptr i8, ptr %header, i64 8
  store ptr %owner, ptr %slot
  store double 3.0, ptr %p
  %r = call double @distance(ptr %header, double %m)
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 %n, i1 false)
  %y = load double, ptr %p
  %z = fadd double %y, %r
  %w = fadd double %z, %r0
  ret double %w

ret:
  ret double %r0
}

define double @probe(ptr %x, double %m) {
  %dm = call double (...) @__enzyme_autodiff(ptr @loss, metadata !"enzyme_const", ptr %x, double %m)
  ret double %dm
}

declare double @distance_augmented(ptr, double)
declare { double } @distance_reverse(ptr, double, double)

attributes #0 = { noinline nounwind readonly "enzyme_external_derivative" "enzyme_external_augmented"="distance_augmented" "enzyme_external_returns"="return" "enzyme_external_reverse"="distance_reverse" }

!llvm.module.flags = !{!0}
!0 = !{i32 2, !"enzyme_const_args_disjoint", i32 1}

; CHECK-LABEL: define internal { double } @diffeloss(
; CHECK: call {{.*}}double @distance_augmented(ptr %argq, double %m)
; CHECK-NOT: @distance_augmented(ptr %header
; CHECK: call {{.*}}double @augmented_distance(ptr %header, double %m)
; CHECK: call { double } @diffedistance(ptr %header, double %m,
; CHECK: call { double } @distance_reverse(ptr %argq, double %m,
; CHECK-LABEL: define internal double @augmented_distance(
; CHECK: %d = fsub double %x, %m
; CHECK: ret double %d
; CHECK-LABEL: define internal { double } @diffedistance(
; CHECK-NOT: load double
; CHECK: ret { double }
