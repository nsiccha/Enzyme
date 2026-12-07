; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=true -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s

; Enzyme.jl marks the module of a derivative that a later derivative
; differentiates again with enzyme_no_tape_arena. That derivative keeps malloc
; and free, which the outer differentiation knows, and no pool is emitted.

target triple = "x86_64-unknown-linux-gnu"

define double @sumsq_clear(ptr %x, i64 %n) {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %empty.exit, label %loop
empty.exit:
  ret double 0.0
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %acc, %loop ]
  %xp = getelementptr double, ptr %x, i64 %i
  %v = load double, ptr %xp
  %sq = fmul double %v, %v
  %acc = fadd double %sq, %sum
  store double 0.0, ptr %xp
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %exit
exit:
  ret double %acc
}

declare void @__enzyme_autodiff(...)
define void @gradient(ptr %x, ptr %dx, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @sumsq_clear, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n)
  ret void
}

!llvm.module.flags = !{!0}
!0 = !{i32 2, !"enzyme_no_tape_arena", i32 1}

; CHECK-NOT: __enzyme_pool1
; CHECK-LABEL: define internal void @diffesumsq_clear(
; CHECK: %[[CACHE:[^ ]+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK: tail call void @free(ptr nonnull %[[CACHE]])
; CHECK-NOT: __enzyme_pool1
