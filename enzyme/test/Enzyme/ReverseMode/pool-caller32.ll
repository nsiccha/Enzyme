; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=caller -enzyme-pool-thread-bytes=1000 -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=caller -enzyme-pool-trap-foreign -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=TRAP
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=caller -enzyme-pool-thread-bytes=18446744073709551615 -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=LIMIT

; A caller pool also works with a 32-bit size_t. All libc signatures, the
; class arithmetic, byte count and overflow checks must follow that width.
; The header stays padded to 16 bytes, preserving malloc alignment. The
; state holds 64 four-byte pointers followed by a four-byte count (260 bytes).

target datalayout = "e-m:e-p:32:32-i64:64-n32:64-S128"
target triple = "wasm32-unknown-wasi"

declare ptr @__enzyme_pool_create()
declare void @__enzyme_pool_destroy(ptr)

define double @sum_until(ptr %x) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %sum = phi double [ 0.0, %entry ], [ %acc, %body ]
  %xp = getelementptr double, ptr %x, i32 %i
  %v = load double, ptr %xp
  %stop = fcmp olt double %v, 0.0
  br i1 %stop, label %exit, label %body
body:
  %sq = fmul double %v, %v
  %acc = fadd double %sq, %sum
  store double 0.0, ptr %xp
  %next = add nuw i32 %i, 1
  br label %loop
exit:
  ret double %sum
}

declare void @__enzyme_autodiff(...)
define void @gradient(ptr %pool, ptr %x, ptr %dx) {
  call void (...) @__enzyme_autodiff(ptr @sum_until, metadata !"enzyme_pool", ptr %pool, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; WebAssembly cannot emit common symbols. Its thread-local binding is shared
; across modules through a linkonce_odr COMDAT definition instead.
; CHECK: @__enzyme_pool2_current = linkonce_odr thread_local global ptr null, comdat, align 4
; CHECK-LABEL: define weak_odr ptr @__enzyme_pool_create()
; CHECK: call ptr @calloc(i32 1, i32 260)
; CHECK-LABEL: define weak_odr void @__enzyme_pool_destroy(ptr
; CHECK: getelementptr inbounds i8, ptr %{{.*}}, i32 4
; CHECK: call void @free(ptr

; CHECK-LABEL: define internal void @diffesum_until(
; CHECK: call noalias nonnull ptr @__enzyme_pool2_alloc(i32 128)
; CHECK: call ptr @__enzyme_pool2_realloc(ptr
; CHECK: call void @__enzyme_pool2_free(ptr
; CHECK-NOT: @malloc(
; CHECK-NOT: @free(
; CHECK: {{^}}}

; CHECK-LABEL: define internal noalias ptr @__enzyme_pool2_alloc(i32 %0)
; CHECK: icmp ugt i32 %0, 496
; CHECK: call ptr @malloc(i32 %size)
; CHECK: icmp ugt i32 %0, -17
; CHECK: %[[TOTAL:[^ ]+]] = add i32 %0, 16
; CHECK: %[[LARGE:[^ ]+]] = call ptr @malloc(i32 %[[TOTAL]])
; CHECK: store i32 1835356239, ptr %[[LARGE]], align 4
; CHECK: store i32 %[[TOTAL]], ptr

; The runtime defines calloc even when this particular derivative uses only
; malloc and realloc. Multiplication must be checked before truncation, using
; the target's size_t width.
; CHECK-LABEL: define internal noalias ptr @__enzyme_pool2_calloc(i32 %0, i32 %1)
; CHECK: call { i32, i1 } @llvm.umul.with.overflow.i32(i32 %0, i32 %1)

; A block that already holds the request stays; a larger one is a new block
; that gets the old contents, and the old block goes back to the pool.
; CHECK-LABEL: define internal noalias ptr @__enzyme_pool2_realloc(ptr allocptr %0, i32 %1)
; CHECK: %capacity = phi i32
; CHECK: icmp ule i32 %1, %capacity
; CHECK: call ptr @__enzyme_pool2_alloc(i32 %1)
; CHECK: call void @llvm.memcpy.p0.p0.i32(ptr align 1 %{{.*}}, ptr align 1 %0, i32 %capacity, i1 false)
; CHECK: call void @__enzyme_pool2_free(ptr %0)
; CHECK: call ptr @realloc(ptr %0, i32 %1)

; CHECK-LABEL: define internal void @__enzyme_pool2_free(ptr allocptr %0)
; CHECK: icmp ugt i32 %class, 9
; CHECK: icmp ugt i32 %{{.*}}, 1000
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

; A limit larger than the address space cannot produce a shift by 32 or wrap
; the byte count into a small value. The largest class is 2^31 bytes.
; LIMIT-LABEL: define internal noalias ptr @__enzyme_pool2_alloc(i32 %0)
; LIMIT: icmp ugt i32 %0, 2147483632
; LIMIT: shl i32 1, %class
; LIMIT-LABEL: define internal void @__enzyme_pool2_free(ptr
; LIMIT: icmp ugt i32 %class, 31
; LIMIT: %[[BEFORE:.*]] = load i32, ptr
; LIMIT: %[[KEPT:.*]] = add i32 %[[BEFORE]],
; LIMIT: icmp ult i32 %[[KEPT]], %[[BEFORE]]
