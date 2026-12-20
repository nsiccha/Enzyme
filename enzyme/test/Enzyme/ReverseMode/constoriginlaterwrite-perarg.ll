; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; As in constoriginlaterwrite-local.ll, but @distance reaches the checked
; input's doubles through a pointer it loads from %orig. Only %header lacks a
; constant origin, so only the value read through it needs to be saved. The
; data behind %arg is covered by the disjointness check and can be read again
; in the reverse pass, and the bytes of %header itself do not change.

declare noalias nonnull ptr @malloc(i64)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare double @__enzyme_autodiff(...)

define internal double @distance(ptr nocapture readonly %a, ptr nocapture readonly %orig, double %m) noinline nounwind readonly {
  %p = load ptr, ptr %a
  %x = load double, ptr %p
  %d = fsub double %x, %m
  %sq = fmul double %d, %d
  %qp = getelementptr i8, ptr %orig, i64 8
  %q = load ptr, ptr %qp
  %c = load double, ptr %q
  %e = fsub double %c, %m
  %sq2 = fmul double %e, %e
  %result = fadd double %sq, %sq2
  ret double %result
}

define internal double @pass(ptr nocapture readonly %a, ptr nocapture readonly %orig, double %m) noinline nounwind readonly {
  %r = call double @distance(ptr %a, ptr %orig, double %m)
  ret double %r
}

define double @loss(ptr nocapture readonly %arg, double %m) {
entry:
  %n = load i64, ptr %arg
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
  %r = call double @pass(ptr %header, ptr %arg, double %m)
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 %n, i1 false)
  %y = load double, ptr %p
  %z = fadd double %y, %r
  ret double %z

ret:
  ret double 0.0
}

define double @probe(ptr %x, double %m) {
  %dm = call double (...) @__enzyme_autodiff(ptr @loss, metadata !"enzyme_const", ptr %x, double %m)
  ret double %dm
}

!llvm.module.flags = !{!0}
!0 = !{i32 2, !"enzyme_const_args_disjoint", i32 1}

; CHECK-LABEL: define internal double @augmented_distance(
; CHECK: %d = fsub double %x, %m
; CHECK: ret double %d
; CHECK-LABEL: define internal double @augmented_pass(
; CHECK: call {{.*}}double @augmented_distance(
; CHECK-LABEL: define internal { double } @diffedistance(
; CHECK-NOT: load double, ptr %p
; CHECK: load ptr, ptr %qp
; CHECK: ret { double }
