; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=true -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s

; A loop whose trip count is known only when it exits caches its values in a
; buffer that grows by realloc. With -enzyme-pool-allocations the buffer, its
; growth and its free all go through the pool.

target triple = "x86_64-unknown-linux-gnu"

define double @sum_until(ptr %x) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %sum = phi double [ 0.0, %entry ], [ %acc, %body ]
  %xp = getelementptr double, ptr %x, i64 %i
  %v = load double, ptr %xp
  %stop = fcmp olt double %v, 0.0
  br i1 %stop, label %exit, label %body
body:
  %sq = fmul double %v, %v
  %acc = fadd double %sq, %sum
  store double 0.0, ptr %xp
  %next = add nuw i64 %i, 1
  br label %loop
exit:
  ret double %sum
}

declare void @__enzyme_autodiff(...)
define void @gradient(ptr %x, ptr %dx) {
  call void (...) @__enzyme_autodiff(ptr @sum_until, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK-LABEL: define internal void @diffesum_until(
; CHECK-NOT: @malloc(
; CHECK-NOT: @realloc(
; CHECK: call {{.*}}ptr @__enzyme_pool1_alloc(i64
; CHECK: call ptr @__enzyme_pool1_realloc(ptr
; CHECK: call void @__enzyme_pool1_free(ptr
; CHECK-NOT: @free(
; CHECK: {{^}}}

; A block that is large enough already stays; a larger one is a new block
; that gets the old contents, and the old block goes back to the pool.
; CHECK-LABEL: define linkonce_odr hidden noalias ptr @__enzyme_pool1_realloc(ptr {{.*}}%0, i64 %1)
; CHECK: call ptr @__enzyme_pool1_alloc(i64 %1)
; CHECK: %usable = call i64 @malloc_usable_size(ptr %0)
; CHECK: call ptr @__enzyme_pool1_alloc(i64 %1)
; CHECK: call void @llvm.memcpy
; CHECK: call void @__enzyme_pool1_free(ptr %0)
