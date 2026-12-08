; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefixes=ALL,OFF
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefixes=ALL,LINUX

; A program written for the caller's pool builds without it: the marker
; binds nothing, and __enzyme_pool_create and __enzyme_pool_destroy are
; defined still. With the option alone, the per-thread pool of a Linux module
; serves the derivative.

target triple = "x86_64-unknown-linux-gnu"

declare ptr @malloc(i64)
declare void @free(ptr)

define double @square_sum(ptr %x, i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %buf = call ptr @malloc(i64 %bytes)
  br label %fill
fill:
  %i = phi i64 [ 0, %entry ], [ %inext, %fill ]
  %xp = getelementptr double, ptr %x, i64 %i
  %v = load double, ptr %xp
  %y = fmul double %v, %v
  %bp = getelementptr double, ptr %buf, i64 %i
  store double %y, ptr %bp
  %inext = add nuw i64 %i, 1
  %more = icmp ult i64 %inext, %n
  br i1 %more, label %fill, label %reduce
reduce:
  %j = phi i64 [ 0, %fill ], [ %jnext, %reduce ]
  %sum = phi double [ 0.0, %fill ], [ %acc, %reduce ]
  %bq = getelementptr double, ptr %buf, i64 %j
  %w = load double, ptr %bq
  %w2 = fmul double %w, %w
  %acc = fadd double %w2, %sum
  %jnext = add nuw i64 %j, 1
  %jmore = icmp ult i64 %jnext, %n
  br i1 %jmore, label %reduce, label %exit
exit:
  call void @free(ptr %buf)
  ret double %acc
}

declare ptr @__enzyme_pool_create()
declare void @__enzyme_pool_destroy(ptr)
declare void @__enzyme_autodiff(...)

define void @gradients(ptr %x, ptr %dx, i64 %n) {
  %pool = call ptr @__enzyme_pool_create()
  call void (...) @__enzyme_autodiff(ptr @square_sum, metadata !"enzyme_pool", ptr %pool, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n)
  call void @__enzyme_pool_destroy(ptr %pool)
  ret void
}

; ALL-NOT: __enzyme_pool2
; ALL-LABEL: define weak_odr ptr @__enzyme_pool_create()
; ALL: call ptr @calloc(i64 1, i64 520)
; ALL-LABEL: define weak_odr void @__enzyme_pool_destroy(ptr

; ALL-LABEL: define void @gradients(
; ALL-NEXT: %pool = call ptr @__enzyme_pool_create()
; ALL-NEXT: call void @diffesquare_sum(
; ALL-NEXT: call void @__enzyme_pool_destroy(ptr %pool)

; ALL-LABEL: define internal void @diffesquare_sum(
; OFF: call noalias nonnull ptr @malloc(i64 %bytes)
; OFF-NOT: __enzyme_pool
; LINUX: call noalias nonnull ptr @__enzyme_pool1_alloc(i64 %bytes)
; ALL-NOT: __enzyme_pool2
