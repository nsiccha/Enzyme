; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=true -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=OFF
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=true -mtriple=x86_64-apple-macosx -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=OFF
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=true -enzyme-pool-thread-bytes=3145728 -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=LIMIT
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=true -enzyme-caller-owned-tapes=true -enzyme-arena-combined-caches=true -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=ARENA

; With -enzyme-pool-allocations the cache a derivative allocates and frees on
; every call comes from a per-thread pool that the pass emits into the module
; and that keeps freed blocks for the next call. Without the option, or on a
; target the pool's runtime does not support, the derivative keeps malloc and
; free.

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

; CHECK: @__enzyme_pool1_state = linkonce_odr thread_local global ptr null, comdat, align 8

; CHECK-LABEL: define internal void @diffesumsq_clear(
; CHECK-NOT: @malloc(
; CHECK: %[[CACHE:[^ ]+]] = tail call noalias nonnull ptr @__enzyme_pool1_alloc(i64 %mallocsize)
; CHECK-NOT: @free(
; CHECK: tail call void @__enzyme_pool1_free(ptr nonnull %[[CACHE]])
; CHECK-NOT: @free(
; CHECK: {{^}}}

; A request rounds up to its power-of-two class, popped from the thread's
; list for that class; a request above the largest class (the limit, 64 MiB by
; default) is a block of its own.
; CHECK-LABEL: define linkonce_odr hidden noalias ptr @__enzyme_pool1_alloc(i64 %0)
; CHECK: icmp ugt i64 %0, 67108864
; CHECK: load ptr, ptr @__enzyme_pool1_state, align 8
; CHECK: call ptr @malloc(i64 %size)
; CHECK: call ptr @malloc(i64 %0)

; A freed block joins the list of the class its usable size fills, unless it
; is too small, above the largest class, or the thread already keeps the limit.
; CHECK-LABEL: define linkonce_odr hidden void @__enzyme_pool1_free(ptr {{.*}}%0)
; CHECK: %usable = call i64 @malloc_usable_size(ptr %0)
; CHECK: icmp ult i64 %usable, 16
; CHECK: icmp ugt i64 %usable, 67108864
; CHECK: icmp ugt i64 %{{.*}}, 26
; CHECK: load ptr, ptr @__enzyme_pool1_state, align 8
; CHECK: call ptr @__enzyme_pool1_init()
; CHECK: icmp ugt i64 %{{.*}}, 67108864
; CHECK: call void @free(ptr %0)

; A thread's pool is created at its first free and released at its exit; a
; thread without __cxa_thread_atexit_impl keeps malloc and free.
; CHECK-LABEL: define linkonce_odr hidden ptr @__enzyme_pool1_init()
; CHECK: icmp eq {{\(?}}ptr @__cxa_thread_atexit_impl, {{(ptr )?}}null
; CHECK: call ptr @calloc(i64 1, i64 520)
; CHECK: call i32 @__cxa_thread_atexit_impl(ptr @__enzyme_pool1_release, ptr %{{.*}}, ptr @__enzyme_pool1_release)
; CHECK: store ptr inttoptr (i64 1 to ptr), ptr @__enzyme_pool1_state, align 8

; CHECK-LABEL: define linkonce_odr hidden void @__enzyme_pool1_release(ptr %0)
; CHECK: call void @free(ptr %{{.*}})
; CHECK: store ptr inttoptr (i64 1 to ptr), ptr @__enzyme_pool1_state, align 8
; CHECK: call void @free(ptr %0)

; CHECK: declare extern_weak i32 @__cxa_thread_atexit_impl(ptr, ptr, ptr)

; OFF-NOT: __enzyme_pool1
; OFF-LABEL: define internal void @diffesumsq_clear(
; OFF: %[[CACHE:[^ ]+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; OFF: tail call void @free(ptr nonnull %[[CACHE]])
; OFF-NOT: __enzyme_pool1

; A limit that is not a power of two: requests above 2 MiB, the largest
; class within 3 MiB, are blocks of their own, and the thread keeps 3 MiB.
; LIMIT-LABEL: define linkonce_odr hidden noalias ptr @__enzyme_pool1_alloc(i64 %0)
; LIMIT: icmp ugt i64 %0, 2097152
; LIMIT-LABEL: define linkonce_odr hidden void @__enzyme_pool1_free(ptr {{.*}}%0)
; LIMIT: icmp ugt i64 %usable, 3145728
; LIMIT: icmp ugt i64 %{{.*}}, 21
; LIMIT: icmp ugt i64 %{{.*}}, 3145728

; With the tape arena the cache comes from the arena, whose chunks come from
; the pool.
; ARENA-LABEL: define internal void @diffesumsq_clear(
; ARENA-NOT: @malloc(
; ARENA-NOT: @free(
; ARENA: {{^}}}
; ARENA-LABEL: define internal noalias nonnull ptr @__enzyme_caller_tape_reserve(
; ARENA: call noalias ptr @__enzyme_pool1_alloc(
; ARENA-LABEL: define internal void @__enzyme_caller_tape_release(
; ARENA: call void @__enzyme_pool1_free(
