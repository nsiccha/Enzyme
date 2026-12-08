; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=caller -enzyme-pool-thread-bytes=1000 -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=caller -enzyme-pool-trap-foreign -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=TRAP

; The runtime of the caller's pool asks the C library for malloc and free
; alone, and realloc for a block that is not the pool's, on any target. A
; block starts with a 16-byte header that names its class; the derivative gets
; the address after it. A loop whose trip count is known only when it exits
; caches its values in a buffer that grows through the pool's realloc. With a
; limit of 1000 bytes, the largest class is 512 bytes (2^9): a request above
; 496 is a block of its own, which records its size. With
; -enzyme-pool-trap-foreign, a block without the header traps.

target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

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
define void @gradient(ptr %pool, ptr %x, ptr %dx) {
  call void (...) @__enzyme_autodiff(ptr @sum_until, metadata !"enzyme_pool", ptr %pool, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK-LABEL: define internal void @diffesum_until(
; CHECK: call noalias nonnull ptr @__enzyme_pool2_alloc(i64 128)
; CHECK: call ptr @__enzyme_pool2_realloc(ptr
; CHECK: call void @__enzyme_pool2_free(ptr
; CHECK-NOT: @malloc(
; CHECK-NOT: @free(
; CHECK: {{^}}}

; CHECK-LABEL: define internal noalias ptr @__enzyme_pool2_alloc(i64 %0)
; CHECK: icmp ugt i64 %0, 496
; CHECK: call ptr @malloc(i64 %size)
; CHECK: icmp ugt i64 %0, -17
; CHECK: %[[TOTAL:[^ ]+]] = add i64 %0, 16
; CHECK: %[[LARGE:[^ ]+]] = call ptr @malloc(i64 %[[TOTAL]])
; CHECK: store i64 5003070898000187439, ptr %[[LARGE]], align 8
; CHECK: store i64 %[[TOTAL]], ptr

; A block that already holds the request stays; a larger one is a new block
; that gets the old contents, and the old block goes back to the pool.
; CHECK-LABEL: define internal noalias ptr @__enzyme_pool2_realloc(ptr allocptr %0, i64 %1)
; CHECK: %capacity = phi i64
; CHECK: icmp ule i64 %1, %capacity
; CHECK: call ptr @__enzyme_pool2_alloc(i64 %1)
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 1 %{{.*}}, ptr align 1 %0, i64 %capacity, i1 false)
; CHECK: call void @__enzyme_pool2_free(ptr %0)
; CHECK: call ptr @realloc(ptr %0, i64 %1)

; CHECK-LABEL: define internal void @__enzyme_pool2_free(ptr allocptr %0)
; CHECK: icmp ugt i64 %class, 9
; CHECK: icmp ugt i64 %{{.*}}, 1000
; CHECK: call void @free(ptr %raw)
; CHECK: call void @free(ptr %0)
; CHECK-NOT: malloc_usable_size
; CHECK-NOT: __cxa_thread_atexit_impl

; TRAP-LABEL: define internal noalias ptr @__enzyme_pool2_realloc(
; TRAP-NOT: @realloc(
; TRAP: foreign:
; TRAP-NEXT: call void @llvm.trap()
; TRAP-NEXT: unreachable
; TRAP-LABEL: define internal void @__enzyme_pool2_free(
; TRAP: call void @free(ptr %raw)
; TRAP: foreign:
; TRAP-NEXT: call void @llvm.trap()
; TRAP-NEXT: unreachable
