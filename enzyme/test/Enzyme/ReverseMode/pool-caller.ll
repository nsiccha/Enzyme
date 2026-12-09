; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=caller -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --implicit-check-not=malloc_usable_size --implicit-check-not=__cxa_thread_atexit_impl --implicit-check-not=__enzyme_pool1

; With -enzyme-pool-allocations=caller the derivative of a call given
; `enzyme_pool, pool` takes the memory it owns from that pool, on any target:
; the program's own allocation keeps malloc and free, its shadow and the
; derivative's cache come from the pool, which the call binds for its length.
; The module declares the pool's interface, which Enzyme defines. The cache
; holds what the fill loop read from x, which square_sum overwrites at its end
; (x[0]); its stores into the buffer it allocated cannot overwrite x.

target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx14.0.0"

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
  store double 0.0, ptr %x
  call void @free(ptr %buf)
  ret double %acc
}

declare ptr @__enzyme_pool_create()
declare void @__enzyme_pool_destroy(ptr)
declare void @__enzyme_autodiff(...)

define void @gradient(ptr %pool, ptr %x, ptr %dx, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @square_sum, metadata !"enzyme_pool", ptr %pool, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n)
  ret void
}

define void @gradients(ptr %x, ptr %dx, i64 %n) {
  %pool = call ptr @__enzyme_pool_create()
  call void @gradient(ptr %pool, ptr %x, ptr %dx, i64 %n)
  call void @gradient(ptr %pool, ptr %x, ptr %dx, i64 %n)
  call void @__enzyme_pool_destroy(ptr %pool)
  ret void
}

; One pointer per thread names the pool of the running derivative call. A
; common symbol: the modules of a program share it.
; CHECK: @__enzyme_pool2_current = common thread_local global ptr null, align 8

; CHECK-LABEL: define weak_odr ptr @__enzyme_pool_create()
; CHECK: call ptr @calloc(i64 1, i64 520)

; Destroying a pool frees every block of its 64 lists, then the pool.
; CHECK-LABEL: define weak_odr void @__enzyme_pool_destroy(ptr
; CHECK: %[[LINK:[^ ]+]] = getelementptr inbounds i8, ptr %[[BLOCK:[^ ,]+]], i64 8
; CHECK: call void @free(ptr %[[BLOCK]])
; CHECK: icmp eq i64 %{{.*}}, 64
; CHECK: call void @free(ptr %0)

; The call binds the pool it was given for its length, and restores the
; pool bound before it.
; CHECK-LABEL: define void @gradient(
; CHECK-NEXT: %[[PREV:[^ ]+]] = call ptr @__enzyme_pool2_swap(ptr %pool)
; CHECK-NEXT: call void @diffesquare_sum(
; CHECK-NEXT: call ptr @__enzyme_pool2_swap(ptr %[[PREV]])
; CHECK-NEXT: ret void

; The shadow of the program's buffer and the loop's cache come from the pool;
; the buffer itself keeps malloc and free.
; CHECK-LABEL: define internal void @diffesquare_sum(
; CHECK: %[[SHADOW:[^ ]+]] = call noalias nonnull ptr @__enzyme_pool2_alloc(i64 %bytes)
; CHECK: %[[BUF:[^ ]+]] = call ptr @malloc(i64 %bytes)
; CHECK: %[[CACHE:[^ ]+]] = {{(tail )?}}call noalias nonnull ptr @__enzyme_pool2_alloc(i64 %mallocsize)
; CHECK: call void @__enzyme_pool2_free(ptr nonnull %[[SHADOW]])
; CHECK: call void @free(ptr %[[BUF]])
; CHECK: call void @__enzyme_pool2_free(ptr nonnull %[[CACHE]])
; CHECK: {{^}}}

; The only code besides the pool's that touches the pointer counts, as the
; pool's functions do, as touching only memory of the pool's own.
; CHECK-LABEL: define internal ptr @__enzyme_pool2_swap(
; CHECK-SAME: ptr %0) #[[SWAP:[0-9]+]]
; CHECK-NEXT: entry:
; CHECK-NEXT: %previous = load ptr, ptr @__enzyme_pool2_current, align 8
; CHECK-NEXT: store ptr %0, ptr @__enzyme_pool2_current, align 8
; CHECK-NEXT: ret ptr %previous

; A request and the 16-byte header take the smallest power of two that holds
; them, from the bound pool's list of that class or from malloc; a block
; malloc returns gets the header that names its class.
; CHECK-LABEL: define internal noalias ptr @__enzyme_pool2_alloc(i64 %0)
; CHECK: %total = add i64 %0, 16
; CHECK: %[[POOL:[^ ]+]] = load ptr, ptr @__enzyme_pool2_current, align 8
; CHECK: %raw = call ptr @malloc(i64 %size)
; CHECK: xor i64 %class{{[0-9]*}}, 5003070898000187503
; CHECK: store i64 {{.*}}, ptr %raw, align 8
; CHECK: getelementptr inbounds i8, ptr %raw, i64 16

; A block of a class joins its list unless no pool is bound or the pool is
; full; a block without the header goes to free as it is.
; CHECK-LABEL: define internal void @__enzyme_pool2_free(ptr allocptr %0)
; CHECK: %raw = getelementptr i8, ptr %0, i64 -16
; CHECK: %class = xor i64 %{{.*}}, 5003070898000187503
; CHECK: load ptr, ptr @__enzyme_pool2_current, align 8
; CHECK: store ptr %raw, ptr
; CHECK: call void @free(ptr %raw)
; CHECK: call void @free(ptr %0)

; CHECK: attributes #[[SWAP]] = { {{.*}}optnone{{.*}}memory(inaccessiblemem: readwrite){{.*}}"enzyme_inactive"
