; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pool-allocations=caller -enzyme-detect-readthrow=0 -passes="enzyme" -S | FileCheck %s

; Enzyme's BLAS rules size the caches of a BLAS call with 32-bit integers by
; that integer. With malloc already declared with a 64-bit size, as C code
; that calls it declares it, the cache is a call of that malloc with an i32
; size, which getCalledFunction does not resolve. Its free goes to the
; caller's pool, which takes only its own blocks, so the cache must come from
; the pool too, with its size widened.

target triple = "x86_64-unknown-linux-gnu"

declare void @dgemm_(ptr nocapture readonly, ptr nocapture readonly, ptr nocapture readonly, ptr nocapture readonly, ptr nocapture readonly, ptr nocapture readonly, ptr, ptr nocapture readonly, ptr, ptr nocapture readonly, ptr nocapture readonly, ptr, ptr nocapture readonly, i64, i64)

define void @f(ptr %C, ptr %A, ptr %B) {
entry:
  %transa = alloca i8, align 1
  %transb = alloca i8, align 1
  %m = alloca i32, align 16
  %n = alloca i32, align 16
  %k = alloca i32, align 16
  %alpha = alloca double, align 16
  %lda = alloca i32, align 16
  %ldb = alloca i32, align 16
  %beta = alloca double, align 16
  %ldc = alloca i32, align 16
  store i8 78, ptr %transa, align 1
  store i8 78, ptr %transb, align 1
  store i32 4, ptr %m, align 16
  store i32 4, ptr %n, align 16
  store i32 8, ptr %k, align 16
  store double 1.000000e+00, ptr %alpha, align 16
  store i32 4, ptr %lda, align 16
  store i32 8, ptr %ldb, align 16
  store double 0.000000e+00, ptr %beta, align 16
  store i32 4, ptr %ldc, align 16
  call void @dgemm_(ptr %transa, ptr %transb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  store double 0.000000e+00, ptr %A, align 8
  ret void
}

declare void @__enzyme_autodiff(...)

declare noalias ptr @malloc(i64)

define void @active(ptr %C, ptr %dC, ptr %A, ptr %dA, ptr %B, ptr %dB) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_dup", ptr %B, ptr %dB)
  ret void
}

; On LLVM 16 the cache's call already passes the size widened; on LLVM 21 it
; passed the i32 size, and the cache stayed malloc before the lowering saw
; through the call.
; CHECK-LABEL: define internal void @diffef(
; CHECK: %[[SIZEA:[^ ]+]] = zext i32 %mallocsize to i64
; CHECK-NEXT: %[[CACHEA:[^ ]+]] = {{(tail )?}}call noalias nonnull ptr @__enzyme_pool2_alloc(i64 %[[SIZEA]])
; CHECK: %[[CACHEB:[^ ]+]] = {{(tail )?}}call noalias nonnull ptr @__enzyme_pool2_alloc(i64
; CHECK-NOT: @malloc(i32
; CHECK: call void @__enzyme_pool2_free(ptr nonnull %[[CACHEA]])
; CHECK: call void @__enzyme_pool2_free(ptr nonnull %[[CACHEB]])
; CHECK: {{^}}}
