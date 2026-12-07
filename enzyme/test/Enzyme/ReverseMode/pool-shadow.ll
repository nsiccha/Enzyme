; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=true -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s

; The program's own allocation keeps malloc and free; its shadow, which the
; derivative allocates and frees, and the derivative's cache come from the pool.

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

declare void @__enzyme_autodiff(...)
define void @gradient(ptr %x, ptr %dx, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @square_sum, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n)
  ret void
}

; CHECK-LABEL: define internal void @diffesquare_sum(
; CHECK: %"buf'mi" = call noalias nonnull ptr @__enzyme_pool1_alloc(i64 %bytes)
; CHECK: %buf = call ptr @malloc(i64 %bytes)
; CHECK: call void @__enzyme_pool1_free(ptr nonnull %"buf'mi")
; CHECK: call void @free(ptr %buf)
; CHECK: ret void
