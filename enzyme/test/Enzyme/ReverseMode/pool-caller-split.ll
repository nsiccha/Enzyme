; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=caller -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s

; A split derivative. Each pass binds the pool its call was given. The cache
; the augmented pass keeps for the reverse pass comes from the pool and goes
; back to it; the shadow of the program's buffer, which only the reverse pass
; needs, too. The tape the program receives keeps malloc and free, as the
; program frees it where the reverse pass is asked to keep its memory. On COFF
; the pointer to the bound pool is one linkonce_odr symbol in a comdat.

target triple = "x86_64-pc-windows-gnu"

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

declare { ptr, double } @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define void @gradient(ptr %pool, ptr %x, ptr %dx, i64 %n) {
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @square_sum, metadata !"enzyme_pool", ptr %pool, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n)
  %tape = extractvalue { ptr, double } %aug, 0
  call void (ptr, ...) @__enzyme_reverse(ptr @square_sum, metadata !"enzyme_pool", ptr %pool, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n, double 1.000000e+00, ptr %tape)
  ret void
}

; CHECK: $__enzyme_pool2_current = comdat any
; CHECK: @__enzyme_pool2_current = linkonce_odr thread_local global ptr null, comdat, align 8

; CHECK-LABEL: define void @gradient(
; CHECK-NEXT: %[[PREV1:[^ ]+]] = call ptr @__enzyme_pool2_swap(ptr %pool)
; CHECK-NEXT: call { ptr, double } @augmented_square_sum(
; CHECK-NEXT: call ptr @__enzyme_pool2_swap(ptr %[[PREV1]])
; CHECK-NEXT: %tape = extractvalue
; CHECK-NEXT: %[[PREV2:[^ ]+]] = call ptr @__enzyme_pool2_swap(ptr %pool)
; CHECK-NEXT: call void @diffesquare_sum(
; CHECK-NEXT: call ptr @__enzyme_pool2_swap(ptr %[[PREV2]])

; CHECK-LABEL: define internal { ptr, double } @augmented_square_sum(
; CHECK: %[[TAPE:[^ ]+]] = {{(tail )?}}call noalias nonnull {{.*}}ptr @malloc(i64 8)
; CHECK: %[[CACHE:[^ ]+]] = {{(tail )?}}call noalias nonnull ptr @__enzyme_pool2_alloc(i64 %mallocsize)
; CHECK: store ptr %[[CACHE]], ptr %[[TAPE]]
; CHECK-NOT: @__enzyme_pool2_free(
; CHECK: {{^}}}

; CHECK-LABEL: define internal void @diffesquare_sum(
; CHECK: %truetape = load ptr, ptr %tapeArg
; CHECK: call void @free(ptr nonnull %tapeArg)
; CHECK: %[[SHADOW:[^ ]+]] = call noalias nonnull ptr @__enzyme_pool2_alloc(i64 %bytes)
; CHECK: call void @__enzyme_pool2_free(ptr nonnull %[[SHADOW]])
; CHECK: call void @__enzyme_pool2_free(ptr nonnull %truetape)
; CHECK: {{^}}}

; CHECK: define weak_odr ptr @__enzyme_pool_create() {{.*}}comdat
; CHECK: define weak_odr void @__enzyme_pool_destroy(ptr %0) {{.*}}comdat
