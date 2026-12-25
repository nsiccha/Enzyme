; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=caller -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s

; A split derivative whose reverse pass keeps its memory (enzyme_nofree): the
; program frees what the derivative hands it with free. So the shadow of the
; allocation the program hands back through an argument keeps malloc, as does
; the tape, while the augmented pass cannot know whether its reverse pass
; frees them. The shadow of the buffer the program frees on every path, which
; no call outlives, comes from the pool, as does the loop's cache.

target triple = "aarch64-unknown-linux-gnu"

declare ptr @malloc(i64)
declare void @free(ptr)

define double @keep_square(ptr %x, ptr %out, i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %buf = call ptr @malloc(i64 %bytes)
  %kept = call ptr @malloc(i64 8)
  br label %fill
fill:
  %i = phi i64 [ 0, %entry ], [ %inext, %fill ]
  %sum = phi double [ 0.0, %entry ], [ %acc, %fill ]
  %xp = getelementptr double, ptr %x, i64 %i
  %v = load double, ptr %xp
  %bp = getelementptr double, ptr %buf, i64 %i
  store double %v, ptr %bp
  %w = load double, ptr %bp
  %y = fmul double %w, %w
  %acc = fadd double %y, %sum
  %inext = add nuw i64 %i, 1
  %more = icmp ult i64 %inext, %n
  br i1 %more, label %fill, label %exit
exit:
  store double %acc, ptr %kept
  store ptr %kept, ptr %out
  call void @free(ptr %buf)
  ret double %acc
}

declare { ptr, double } @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define void @gradient(ptr %pool, ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %n) {
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @keep_square, metadata !"enzyme_pool", ptr %pool, metadata !"enzyme_nofree", metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, i64 %n)
  %tape = extractvalue { ptr, double } %aug, 0
  call void (ptr, ...) @__enzyme_reverse(ptr @keep_square, metadata !"enzyme_pool", ptr %pool, metadata !"enzyme_nofree", metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, i64 %n, double 1.000000e+00, ptr %tape)
  ret void
}

; CHECK-LABEL: define internal { ptr, double } @augmented_keep_square(
; CHECK: %{{[^ ]+}} = {{(tail )?}}call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK: %[[KEPTSHADOW:[^ ]+]] = call noalias nonnull {{.*}}ptr @malloc(i64 8)
; CHECK: %kept = call noalias nonnull {{.*}}ptr @malloc(i64 8)
; CHECK: {{(tail )?}}call noalias nonnull ptr @__enzyme_pool2_alloc(i64 %mallocsize)
; CHECK: store ptr %[[KEPTSHADOW]], ptr %"out'"
; CHECK-NOT: @__enzyme_pool2_free(
; CHECK: {{^}}}

; The reverse pass frees the shadow of the buffer, which it allocated itself,
; and nothing that the program or the augmented pass handed it.
; CHECK-LABEL: define internal void @diffekeep_square(
; CHECK: %[[BUFSHADOW:[^ ]+]] = call noalias nonnull ptr @__enzyme_pool2_alloc(i64 %bytes)
; CHECK-NOT: free(
; CHECK: call void @__enzyme_pool2_free(ptr nonnull %[[BUFSHADOW]])
; CHECK-NOT: free(
; CHECK: {{^}}}
