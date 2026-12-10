; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefixes=ALL,OFF
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefixes=ALL,OFF

; A program written for the caller's pool builds without it: the marker
; binds nothing, and __enzyme_pool_create and __enzyme_pool_destroy are
; defined still. The option alone also keeps malloc on a 32-bit Linux module; it
; does not opt into the caller pool.

target datalayout = "e-m:e-p:32:32-i64:64-n8:16:32-S128"

target triple = "i386-unknown-linux-gnu"

declare ptr @malloc(i32)
declare void @free(ptr)

define double @square_sum(ptr %x, i32 %n) {
entry:
  %bytes = shl i32 %n, 3
  %buf = call ptr @malloc(i32 %bytes)
  br label %fill
fill:
  %i = phi i32 [ 0, %entry ], [ %inext, %fill ]
  %xp = getelementptr double, ptr %x, i32 %i
  %v = load double, ptr %xp
  %y = fmul double %v, %v
  %bp = getelementptr double, ptr %buf, i32 %i
  store double %y, ptr %bp
  %inext = add nuw i32 %i, 1
  %more = icmp ult i32 %inext, %n
  br i1 %more, label %fill, label %reduce
reduce:
  %j = phi i32 [ 0, %fill ], [ %jnext, %reduce ]
  %sum = phi double [ 0.0, %fill ], [ %acc, %reduce ]
  %bq = getelementptr double, ptr %buf, i32 %j
  %w = load double, ptr %bq
  %w2 = fmul double %w, %w
  %acc = fadd double %w2, %sum
  %jnext = add nuw i32 %j, 1
  %jmore = icmp ult i32 %jnext, %n
  br i1 %jmore, label %reduce, label %exit
exit:
  call void @free(ptr %buf)
  ret double %acc
}

declare ptr @__enzyme_pool_create()
declare void @__enzyme_pool_destroy(ptr)
declare void @__enzyme_autodiff(...)

define void @gradients(ptr %x, ptr %dx, i32 %n) {
  %pool = call ptr @__enzyme_pool_create()
  call void (...) @__enzyme_autodiff(ptr @square_sum, metadata !"enzyme_pool", ptr %pool, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 %n)
  call void @__enzyme_pool_destroy(ptr %pool)
  ret void
}

; ALL-NOT: __enzyme_pool2
; ALL-LABEL: define weak_odr ptr @__enzyme_pool_create()
; ALL: call ptr @calloc(i32 1, i32 260)
; ALL-LABEL: define weak_odr void @__enzyme_pool_destroy(ptr

; ALL-LABEL: define void @gradients(
; ALL-NEXT: %pool = call ptr @__enzyme_pool_create()
; ALL-NEXT: call void @diffesquare_sum(
; ALL-NEXT: call void @__enzyme_pool_destroy(ptr %pool)

; ALL-LABEL: define internal void @diffesquare_sum(
; OFF: call noalias nonnull ptr @malloc(i32 %bytes)
; OFF-NOT: __enzyme_pool
; ALL-NOT: __enzyme_pool2
