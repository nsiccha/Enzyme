; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The call is marked as an inactive instruction, although the numbers it returns
; are used. Its reverse adds to the shadow of x, so it gets that shadow, as in
; inactive-call-argument-shadow.ll. The tangent flows through the call in forward
; mode, too.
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

define void @f(ptr %x, ptr %y) {
entry:
  %p = call ptr @scaled(ptr %x), !enzyme_inactive_inst !0
  %v = load double, ptr %p, align 8
  %vy = load double, ptr %y, align 8
  %m = fmul double %v, %vy
  store double %m, ptr %y, align 8
  ret void
}

declare void @__enzyme_autodiff(...)

define void @test(ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

!0 = !{}

; CHECK: define internal void @diffef(
; CHECK: call void @diffescaled(ptr %x, ptr %"x'", { ptr, ptr } %{{.*}})
; CHECK: ret void
