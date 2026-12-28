; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; Like inactive-call-argument-shadow.ll, with the augmented primal and the
; reverse in functions of their own. The argument of @scaled is loaded from
; memory that is overwritten before the function returns, and nothing else in
; the reverse needs its shadow: the tape must hold it.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare noalias ptr @malloc(i64)

define internal ptr @scaled(ptr %x) {
entry:
  %r = call ptr @malloc(i64 8)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, 2.000000e+00
  store double %m, ptr %r, align 8
  ret ptr %r
}

define void @f(ptr %a, ptr %xx, ptr %y) {
entry:
  %w = call ptr @malloc(i64 8)
  %e = call ptr @malloc(i64 16)
  store ptr %e, ptr %w, align 8
  %x = load ptr, ptr %xx, align 8
  %p = call ptr @scaled(ptr %x)
  %d = load ptr, ptr %w, align 8
  %d1 = getelementptr inbounds ptr, ptr %d, i64 1
  store ptr %p, ptr %d1, align 8
  store ptr %y, ptr %xx, align 8
  %u = load double, ptr %a, align 8
  %v = load double, ptr %y, align 8
  %r = fmul double %u, %v
  store double %r, ptr %y, align 8
  ret void
}

declare ptr @__enzyme_augmentfwd(...)

declare void @__enzyme_reverse(...)

define void @test(ptr %a, ptr %xx, ptr %dxx, ptr %y, ptr %dy) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_const", ptr %a, metadata !"enzyme_dup", ptr %xx, ptr %dxx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  call void (...) @__enzyme_reverse(ptr @f, metadata !"enzyme_const", ptr %a, metadata !"enzyme_dup", ptr %xx, ptr %dxx, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %tape)
  ret void
}

; CHECK: define internal ptr @augmented_f(
; CHECK: %"x'ipl" = load ptr, ptr %"xx'"
; CHECK: store ptr %"x'ipl", ptr %
; CHECK: define internal void @diffef(
; CHECK-NOT: call void @diffescaled(ptr %{{.*}}, ptr undef
; CHECK: call void @diffescaled(ptr %{{.*}}, ptr %"x'{{.*}}", { ptr, ptr } %{{.*}})
; CHECK: ret void
