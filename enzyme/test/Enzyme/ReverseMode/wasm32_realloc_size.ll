; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Regression for the size argument of the realloc that grows a reverse-pass
; cache, the companion of wasm32_malloc_size.ll.
;
; The loop below may leave early, so it has no trip count, and the
; augmented pass grows its cache with realloc as the iteration count passes
; powers of two (__enzyme_exponentialallocation). realloc takes size_t, which
; is i32 on wasm32 (and on i686 or armv7), like malloc. Declaring it
; realloc(ptr, i64) mismatched the C library's realloc(ptr, i32): wasm-ld
; warned "function signature mismatch: realloc" and replaced every call with
; a trap. The size is now computed in i64 as before, saturated at SIZE_MAX
; (a size past it cannot be allocated, so realloc refuses it instead of
; getting a wrapped small size) and truncated to i32.

target datalayout = "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-i128:128-n32:64-S128-ni:1:10:20"
target triple = "wasm32-unknown-unknown"

define double @f(double* %x, i64 %n) {
entry:
  %pos = icmp sgt i64 %n, 0
  br i1 %pos, label %loop, label %exit

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  %i32 = trunc i64 %i to i32
  %p = getelementptr inbounds double, double* %x, i32 %i32
  %v = load double, double* %p, align 8
  %m = fmul double %s, %v
  %s.next = call double @sin(double %m)
  %big = fcmp ogt double %s.next, 1.000000e+01
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  %leave = or i1 %big, %done
  br i1 %leave, label %exit, label %loop

exit:
  %r = phi double [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  ret double %r
}

declare double @sin(double)

define void @df(double* %x, double* %dx, i64 %n) {
entry:
  %r = call double (...) @__enzyme_autodiff(double (double*, i64)* @f, metadata !"enzyme_dup", double* %x, double* %dx, metadata !"enzyme_const", i64 %n)
  ret void
}

declare double @__enzyme_autodiff(...)

; CHECK-NOT: @realloc({{.*}}, i64
; CHECK: define internal {{.*}} @__enzyme_exponentialallocation(
; CHECK: %[[sat:.+]] = select i1 %{{.+}}, i64 4294967295, i64 %[[next:.+]]
; CHECK-NEXT: %[[size:.+]] = trunc i64 %[[sat]] to i32
; CHECK-NEXT: call {{.*}} @realloc({{.*}} %ptr, i32 %[[size]])
; CHECK-NOT: @realloc({{.*}}, i64
; CHECK: declare {{.*}} @realloc({{.*}}, i32)
