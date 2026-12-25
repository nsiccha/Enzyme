; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; A slot of roots that holds a pointer of constant origin beside an active one,
; as Julia 1.12 passes a tuple holding a constant struct beside an active
; array. @mid receives the slot as one active argument. It copies the first
; field into a slot of its own for @reader, then writes a double through the
; second field. From @loss the first field holds a pointer loaded from the
; checked input %arg, so what @reader reads through it can be read again in
; the reverse pass. From @loss_local it holds %h, a buffer of @loss_local that
; the disjointness check does not cover, so @reader must save what it read.
; @mid squares the double it reads back, so its derivative needs that double
; before the reverse pass of @reader, which keeps the two passes apart.

declare noalias nonnull ptr @malloc(i64)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare double @__enzyme_autodiff(...)

define internal double @reader(ptr nocapture readonly %local, double %m) noinline nounwind readonly {
  %p = load ptr, ptr %local
  %x = load double, ptr %p
  %d = fsub double %x, %m
  %sq = fmul double %d, %d
  ret double %sq
}

define internal double @mid(ptr nocapture readonly %roots, double %m) noinline nounwind {
  %a = load ptr, ptr %roots, !enzyme_inactive !1
  %yp = getelementptr inbounds i8, ptr %roots, i64 8
  %y = load ptr, ptr %yp
  %local = alloca [1 x ptr], align 8
  store ptr %a, ptr %local
  %r = call double @reader(ptr nocapture readonly %local, double %m)
  store double %r, ptr %y
  %v = load double, ptr %y
  %v2 = fmul double %v, %v
  ret double %v2
}

define double @loss(ptr nocapture readonly %arg, ptr %y, double %m) {
  %roots = alloca [2 x ptr], align 8
  call void @llvm.memset.p0.i64(ptr %roots, i8 0, i64 16, i1 false)
  %a = load ptr, ptr %arg
  store ptr %a, ptr %roots
  %f1 = getelementptr inbounds i8, ptr %roots, i64 8
  store ptr %y, ptr %f1
  %r = call double @mid(ptr nocapture readonly %roots, double %m)
  ret double %r
}

define double @loss_local(ptr nocapture readonly %arg, ptr %y, double %m) {
  %h = call noalias ptr @malloc(i64 8)
  store double 3.0, ptr %h
  %roots = alloca [2 x ptr], align 8
  call void @llvm.memset.p0.i64(ptr %roots, i8 0, i64 16, i1 false)
  store ptr %h, ptr %roots
  %f1 = getelementptr inbounds i8, ptr %roots, i64 8
  store ptr %y, ptr %f1
  %r = call double @mid(ptr nocapture readonly %roots, double %m)
  ret double %r
}

define double @probe(ptr %x, ptr %y, ptr %dy, double %m) {
  %dm = call double (...) @__enzyme_autodiff(ptr @loss, metadata !"enzyme_const", ptr %x, metadata !"enzyme_dup", ptr %y, ptr %dy, double %m)
  ret double %dm
}

define double @probe_local(ptr %x, ptr %y, ptr %dy, double %m) {
  %dm = call double (...) @__enzyme_autodiff(ptr @loss_local, metadata !"enzyme_const", ptr %x, metadata !"enzyme_dup", ptr %y, ptr %dy, double %m)
  ret double %dm
}

!llvm.module.flags = !{!0}
!0 = !{i32 2, !"enzyme_const_args_disjoint", i32 1}
!1 = !{}

; From @loss, @reader saves nothing, and its reverse pass reads %x again.
; CHECK-LABEL: define internal double @augmented_reader{{(\.constplaces)?}}(ptr nocapture readonly %local, double %m)
; CHECK-NEXT: %p = load ptr, ptr %local
; CHECK-NEXT: %x = load double, ptr %p
; CHECK-NEXT: %d = fsub double %x, %m
; CHECK-NEXT: %sq = fmul double %d, %d
; CHECK-NEXT: ret double %sq
; CHECK-LABEL: define internal { double } @differeader{{(\.constplaces)?}}(ptr nocapture readonly %local, double %m, double %differeturn)
; CHECK: %x = load double, ptr %p

; From @loss_local, @reader saves %d for its reverse pass.
; CHECK-LABEL: define internal { double, double } @augmented_reader.{{[0-9]+}}(ptr nocapture readonly %local, double %m)
; CHECK: store double %d
; CHECK-LABEL: define internal { double } @differeader.{{[0-9]+}}(ptr nocapture readonly %local, double %m, double %differeturn, double %d)
; CHECK-NOT: load double
; CHECK: ret { double }
